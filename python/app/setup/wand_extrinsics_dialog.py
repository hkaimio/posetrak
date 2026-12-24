# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Qt review dialog for detached wand-extrinsics candidates."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from pathlib import Path

import numpy as np
import yaml
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QImage, QPixmap, QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.setup.job_runner import confirm_stop_and_close
from app.setup.solutions_dialog import SupportView
from app.ui.numeric_input import NumericLineEdit, parse_decimal
from posetrak.calibration.wand_extrinsics import (
    WandAnalysisCancelled,
    WandCalibrationRefusal,
    _validate_solve_range,
    GOOD_HELD_OUT_PX,
    analyze_wand_capture,
    quality_text,
)
from posetrak.analysis.wand_targets import same_wand
from posetrak.calibration.fiducial_markers import load_marker_body_yaml
from posetrak.calibration.wand_ground_frame import floor_check_coverage, validate_ground_reference
from posetrak.calibration.wand_positions import analyze_wand_positions
from posetrak.data.wand import BODY_PATH as STANDARD_WAND_BODY
from app.setup.extrinsics_solver import write_extrinsics_to_db
from posetrak.db.calibrations import CalibrationOrigin, local_time
from posetrak.db.manage_marker_body import (
    copy_marker_body_to_session, import_marker_body_str, read_marker_body_file)
from posetrak.sync.qualification_text import SUPPORT_WORDS, support_word
from app.ui.calibration_panel import use_with_question
from posetrak.db.calibrations import replaces_another
from posetrak.db.wand_candidates import ApplyRefused, apply_wand_candidate, store_wand_candidate
from posetrak.db.db import resolve_path
from posetrak.db.wand_analysis import timing_target


_USED = "The capture uses these camera positions now."
_SYNC_FORMAT_LABELS = {
    "legacy-anchors": "Anchor-based sync",
    "policy-time-map-v2": "Optical sync",
    "policy-recording-map-v1": "Recording sync",
}

_EXCLUSION_LABELS = {
    "unsupported_timing": "No timing",
    **{f"{kind}_timing_excluded": f"Timing is only “{words}”" for kind, words in SUPPORT_WORDS.items()},
    "run_too_short_after_guard": "Run is too short after the timing guard",
    "selected_frame_missing_target_marker": "Selected frame is missing target markers",
    "operator_excluded_stop": "Stop excluded by operator",
    "wrong_source_identity": "Source video identity does not match",
    "wrong_camera_identity": "Camera identity does not match",
    "invalid_frame_period": "Camera frame rate is unavailable",
    "representative_outside_stationary_run": "Selected time is outside the stationary run",
    "frame_selection_outside_guard": "Selected frame is outside the timing guard",
    "pts_reset_or_nonmonotonic_time": "Video timestamps reset or are non-monotonic",
}


def _sync_display_name(sync_format: str) -> str:
    return _SYNC_FORMAT_LABELS.get(sync_format, "Synchronization")


def _support_summary(support_mix) -> str:
    if not isinstance(support_mix, dict):
        support_mix = dict(support_mix)
    parts = [f"{int(count)} {support_word(kind)}"
             for kind, count in sorted(support_mix.items()) if int(count) > 0]
    return ", ".join(parts) if parts else "no timed frames"


def _exclusion_label(reason: str) -> str:
    return _EXCLUSION_LABELS.get(reason, reason.replace("_", " "))


def _format_exclusion_counts(counts) -> str:
    if not counts:
        return "none"
    run_reasons = {
        "unsupported_timing", "run_too_short_after_guard", "wrong_source_identity",
        "wrong_camera_identity", "invalid_frame_period", "representative_outside_stationary_run",
        "frame_selection_outside_guard", "pts_reset_or_nonmonotonic_time",
    }
    parts = []
    for reason, raw_count in sorted(counts.items()):
        count = int(raw_count)
        if count <= 0:
            continue
        unit = "camera run" if reason in run_reasons else "stop"
        if count != 1:
            unit += "s"
        parts.append(f"{count} {unit} - {_exclusion_label(reason)}")
    return "; ".join(parts) or "none"


def _floor_stop_confirmation_text(proposal: dict) -> str:
    return (
        f"Was the wand placed flat on a level floor for "
        f"{proposal['start_s']:.2f}-{proposal['end_s']:.2f} s? "
        "The T-shaped body axes must lie horizontal.\n\n"
        "Confirming means you attest that this physical placement and the selected body's "
        "measured join-to-floor offset apply. The video cannot determine a rigid whole-wand "
        "tilt relative to gravity."
    )


def _db_path(conn: sqlite3.Connection) -> str:
    return next(row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main")


def _read_only(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row  # the analysis service reads columns by name
    return conn


class WandExtrinsicsWorker(QThread):
    """Owns read-only SQLite connections while the video service runs."""

    progress = Signal(str)
    completed = Signal(object)
    refused = Signal(str, object, object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, session_path, registry_path, capture_id, sync_config_id,
                 body_id, tape_baselines, excluded_stops, ground_stop, parent=None, *,
                 camera_labels=None, start_s=None, end_s=None, scan_cache=None):
        super().__init__(parent)
        self._args = (session_path, registry_path, capture_id, sync_config_id,
                      body_id, tape_baselines, excluded_stops, ground_stop)
        self._scope = dict(camera_labels=camera_labels, start_s=start_s, end_s=end_s,
                           scan_cache=scan_cache)
        self._cancel_event = threading.Event()

    def cancel(self):
        self._cancel_event.set()

    def run(self):
        session_path, registry_path, capture_id, sync_id, body_id, tape, excluded, ground_stop = self._args
        session = registry = None
        try:
            session, registry = _read_only(session_path), _read_only(registry_path)

            def report(message):
                self.progress.emit(message)
                if self._cancel_event.is_set():
                    raise WandAnalysisCancelled("Wand analysis was cancelled.")

            analysis = analyze_wand_capture(
                session, registry, capture_id=capture_id, sync_config_id=sync_id,
                marker_body_definition_id=body_id, tape_baselines_m=tape,
                excluded_stops=excluded, ground_stop=ground_stop,
                cancel_event=self._cancel_event, progress=report, **self._scope,
            )
            self.completed.emit(analysis)
        except WandAnalysisCancelled:
            self.cancelled.emit()
        except WandCalibrationRefusal as exc:
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.refused.emit(str(exc), exc.eligible_poses, exc.exclusions)
        except Exception as exc:  # noqa: BLE001 -- the UI displays actionable diagnostics
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if session is not None:
                session.close()
            if registry is not None:
                registry.close()


class _PositionsWorker(QThread):
    """The solve from a few resting positions of the wand and the scene markers."""

    progress = Signal(str)
    completed = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, session_path, registry_path, parent=None, **inputs):
        super().__init__(parent)
        self._paths, self._inputs = (session_path, registry_path), inputs
        self._cancel_event = threading.Event()

    def cancel(self):
        self._cancel_event.set()

    def run(self):
        session = registry = None
        try:
            session, registry = (_read_only(path) for path in self._paths)
            self.completed.emit(analyze_wand_positions(
                session, registry, cancel_event=self._cancel_event,
                progress=self.progress.emit, **self._inputs))
        except Exception as exc:  # noqa: BLE001 -- the UI displays actionable diagnostics
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))
        finally:
            for conn in (session, registry):
                if conn is not None:
                    conn.close()


def _positions_text(solve) -> str:
    anchor = solve.rests[solve.anchor]
    lines = [f"Wand resting positions: {len(solve.rests)}; the floor and the scale are from "
             f"{anchor.start_s:.1f}-{anchor.end_s:.1f} s."]
    lines.append("Scene markers used: " + (", ".join(solve.scene_markers) or "none"))
    lines.append("Mean reprojection error per camera:")
    lines += [f"  {label}: {error:.1f} px" for label, error in sorted(solve.fit_px.items())]
    if not solve.floor_check:
        lines.append("Warning: no second wand position was available to check that the floor "
                     "position lay flat.")
    for index, tilt, height in solve.floor_check:
        rest = solve.rests[index]
        lines.append(f"Floor check, wand at {rest.start_s:.1f}-{rest.end_s:.1f} s: tilted "
                     f"{tilt:.1f} deg, {height * 1000:+.0f} mm from the floor")
        if tilt > 2 or abs(height) > 0.02:
            lines.append("  Warning: this position and the floor position disagree. Check that "
                         "the wand lay flat on a level floor in both.")
    return "\n".join(lines)


def _positions_quality(solve) -> tuple[bool, str]:
    """As :func:`quality_text`, for a solve from a few positions, which holds none of them out."""
    worst = max(solve.fit_px, key=solve.fit_px.get)
    numbers = f"largest mean error {solve.fit_px[worst]:.1f} px ({worst})"
    if solve.fit_px[worst] > GOOD_HELD_OUT_PX:
        return False, (f"Not good enough: {numbers}. Check that the chosen wand is the one in the videos, "
                       f"then try another range, or untick {worst}.")
    if any(tilt > 2 or abs(height) > 0.02 for _, tilt, height in solve.floor_check):
        return False, (f"Not good enough: {numbers}, but the wand positions disagree about the floor. "
                       "Give a range in which the wand lies flat on the floor.")
    return True, f"Good: {numbers}" + ("." if solve.floor_check else "; the floor could not be checked.")


class _PreviewWorker(QThread):
    ready = Signal(object)

    def __init__(self, proposal, source_videos, parent=None):
        super().__init__(parent)
        self._proposal = proposal
        self._source_videos = source_videos

    def run(self):
        import av
        import cv2

        from posetrak.analysis.native_video import frame_rotation, rotate

        previews = {}
        for label, frame in self._proposal.get("per_camera", {}).items():
            source = self._source_videos.get(label)
            if source is None or "native_pts" not in frame:
                continue
            try:
                with av.open(source["path"]) as container:
                    stream = container.streams.video[0]
                    stream.thread_type = "NONE"
                    container.seek(int(frame["native_pts"]), stream=stream, backward=True, any_frame=False)
                    image = None
                    for decoded in container.decode(stream):
                        if decoded.pts == int(frame["native_pts"]):
                            image = rotate(decoded.to_ndarray(format="rgb24"),
                                           frame_rotation(container, stream, decoded, source["path"]))
                            break
                        if decoded.pts is not None and decoded.pts > int(frame["native_pts"]):
                            break
                    if image is None:
                        continue
                    height, width = image.shape[:2]
                    scale = min(1.0, 360 / max(width, height))
                    if scale < 1.0:
                        image = cv2.resize(image, (round(width * scale), round(height * scale)))
                    previews[label] = image.copy()
            except (OSError, ValueError, RuntimeError):
                continue
        self.ready.emit(previews)


_APPLY_REFUSALS = {
    "provisional_intrinsics": (
        "Not applied: these cameras use provisional intrinsics (a lens calibration that is not "
        "verified). Apply again and tick “I accept applying with provisional intrinsics”."),
    "other_calibration": (
        "Not applied: this capture already has camera positions from another calibration, which "
        "a wand result cannot replace yet. The current positions stay in use."),
}


def apply_refusal_text(error) -> str:
    """What to tell the user when a candidate could not be applied."""
    if isinstance(error, ApplyRefused):
        return _APPLY_REFUSALS[error.code]
    return str(error)


_NO_FLOOR_HEIGHT = "this wand body has no measured height above the floor"
_CHOOSE_ANOTHER_BODY = "choose a wand body revision that has one"


def _floor_text(diagnostics: dict, offset_recorded: bool = True) -> str:
    """Why the result is not aligned to the floor and what to do; "" if nothing is known.

    Without a recorded floor offset no floor stop can be confirmed, whatever else the
    analysis reports.
    """
    ground = diagnostics.get("ground_frame", {})
    reason = ground.get("reason")
    if reason == "missing_or_invalid_measured_floor_offset" or (
            not offset_recorded and ground.get("status") in ("not-produced", "refused")):
        return (f"{_NO_FLOOR_HEIGHT.capitalize()}. To set the floor, "
                f"{_CHOOSE_ANOTHER_BODY}")
    if reason in ("too_few_reference_corners", "reference_pose_quality"):
        detail = str(ground.get("message", reason)).rstrip(".")
        return f"This floor stop cannot be used ({detail}). Choose another proposed floor stop"
    if ground.get("status") in ("not-produced", "refused"):
        if diagnostics.get("ground_stop_proposal", {}).get("proposals"):
            return ("To set the floor, choose a moment when the wand lay flat on the floor and "
                    "press “Confirm this floor stop and re-solve”")
        return ("No moment with the wand held still on the floor was found. To set the floor, "
                "analyse a range in which the wand lies flat and still")
    return _exclusion_label(str(ground.get("message", reason))) if reason else ""


TIMING_NOTE = "The 15 ms timing guard is provisional; no independent timing bound was measured."


class WandApplyConfirmationDialog(QDialog):
    """Explicit apply confirmation that names the candidate's provisional inputs."""

    def __init__(self, *, provisional_intrinsics: bool, provisional_timing: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Apply wand extrinsics candidate")
        self.allow_provisional = False
        flags = []
        if provisional_intrinsics:
            flags.append("Intrinsics are provisional (apply requires explicit acceptance).")
        else:
            flags.append("Intrinsics are not marked provisional.")
        if provisional_timing:
            flags.append(TIMING_NOTE)
        else:
            flags.append("The timing guard is not marked provisional.")
        self._provisional_intrinsics = provisional_intrinsics
        self._status = QLabel("\n".join(flags))
        self._status.setWordWrap(True)
        self._status.setToolTip(
            "Provisional intrinsics have not passed final calibration review. The provisional "
            "15 ms timing guard is an engineering assumption, not an independently measured bound."
        )
        self._accept_provisional = QCheckBox("I accept applying with provisional intrinsics")
        self._accept_provisional.setToolTip(
            "Checking this permits applying even though the selected camera intrinsics are marked provisional."
        )
        self._accept_provisional.setVisible(provisional_intrinsics)
        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Cancel
        )
        apply_button = self._buttons.button(QDialogButtonBox.StandardButton.Apply)
        apply_button.setEnabled(not provisional_intrinsics)
        self._accept_provisional.toggled.connect(apply_button.setEnabled)
        # Apply has the apply role, which does not emit the box's accepted signal.
        apply_button.clicked.connect(self._accept)
        self._buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self._status)
        layout.addWidget(self._accept_provisional)
        layout.addWidget(self._buttons)

    def _accept(self):
        self.allow_provisional = self._provisional_intrinsics and self._accept_provisional.isChecked()
        self.accept()


class WandExtrinsicsDialog(QDialog):
    """Run, review, store and explicitly apply a wand extrinsics candidate."""

    def __init__(self, conn: sqlite3.Connection, registry_conn: sqlite3.Connection | None,
                 session_id: str, capture_ids: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibrate from wand video")
        self.setMinimumSize(900, 500)
        self.resize(1100, 900)
        self._conn, self._registry_conn = conn, registry_conn
        self._session_id = session_id
        self._capture_ids = list(capture_ids)
        self._worker: WandExtrinsicsWorker | None = None
        self._preview_worker: _PreviewWorker | None = None
        self._analysis = None
        self._candidate_id: str | None = None
        self._excluded_stops: dict[int, str] = {}
        self._ground_stop: str | None = None
        self._source_videos = {}
        self._camera_checks: list[QCheckBox] = []
        self._scans = {}  # what was read from the videos, for solving again with other stops
        self._run_scope = None  # capture, cameras and range of the latest run
        self._close_requested = False  # close once the cancelled analysis has ended

        self._capture = QComboBox()
        self._sync = QComboBox()
        self._body = QComboBox()
        self._run_button = QPushButton("Run wand analysis")
        self._positions_button = QPushButton("Solve from a few wand positions…")
        self._positions_button.setToolTip(
            "For a take where the wand only rests in a few places (fewer than ten): uses those "
            "positions and the scene markers that never move. Give the range of shared time that "
            "holds them, with the wand lying flat on the floor.")
        self._positions_button.clicked.connect(self._run_positions)
        self._save_positions_button = QPushButton("Save calibration and use…")
        self._save_positions_button.clicked.connect(self._save_positions)
        self._save_positions_button.setEnabled(False)
        self._positions = None  # (solve, label -> camera instance, capture id, (start, end))
        self._body_status = QLabel("Choose a wand.")
        self._body_status.setWordWrap(True)
        self._body_note = QLabel()
        self._body_note.setWordWrap(True)
        self._body_file_button = QPushButton("Open wand file…")
        self._body_file_button.setToolTip(
            "Adds a wand from its marker body file (.yaml) to the wands this computer knows.")
        self._body_file_button.clicked.connect(self._open_body_file)
        self._body_file_button.setEnabled(registry_conn is not None)
        body_row = QHBoxLayout()
        body_row.addWidget(self._body, 1)
        body_row.addWidget(self._body_file_button)
        self._tape = QLineEdit()
        self._tape.setPlaceholderText("Optional: camera-a/camera-b=2.50; camera-a/camera-c=3.10")
        self._start_edit, self._end_edit = NumericLineEdit(), NumericLineEdit()
        range_row = QHBoxLayout()
        for text, edit in (("From", self._start_edit), ("To (excluded)", self._end_edit)):
            edit.setPlaceholderText("whole capture")
            edit.editingFinished.connect(self._show_support)
            range_row.addWidget(QLabel(text))
            range_row.addWidget(edit)
        self._camera_row = QHBoxLayout()
        self._support_labels: dict[str, str] = {}  # capture_videos.id -> camera label
        self._support = SupportView(conn, self._support_labels)

        for capture_id in self._capture_ids:
            row = conn.execute("SELECT label FROM captures WHERE id=?", (capture_id,)).fetchone()
            label = (row[0] if row and row[0] else capture_id[:12])
            self._capture.addItem(f"{label} ({capture_id[:8]})", capture_id)
        self._capture.currentIndexChanged.connect(self._refresh_capture_inputs)
        self._sync.currentIndexChanged.connect(self._update_run_enabled)
        self._body.currentIndexChanged.connect(self._refresh_body_status)

        form = QFormLayout()
        form.addRow("Capture", self._capture)
        form.addRow("Selected timing", self._sync)
        form.addRow("Solve range (shared s)", range_row)
        form.addRow("Cameras", self._camera_row)
        form.addRow("Wand", body_row)
        form.addRow("", self._body_note)
        form.addRow("Floor reference", self._body_status)
        form.addRow("Tape baselines", self._tape)

        self._run_button.clicked.connect(self._run_analysis)
        self._cancel_button = QPushButton("Cancel")
        self._cancel_button.clicked.connect(self._cancel_analysis)
        self._cancel_button.setEnabled(False)
        self._status = QLabel("Select the capture’s selected timing and a wand.")
        self._status.setWordWrap(True)
        self._quality = QLabel()
        self._quality.setWordWrap(True)
        self._load_bodies()
        self._refresh_capture_inputs()
        self._busy = QProgressBar()
        self._busy.setRange(0, 1)
        self._busy.setVisible(False)

        self._proposals = QComboBox()
        self._proposals.currentIndexChanged.connect(self._proposal_changed)
        self._confirm_ground_button = QPushButton("Confirm this floor stop and re-solve")
        self._confirm_ground_button.setToolTip(
            "Confirm only if the wand was placed flat on a level floor for the full interval, "
            "the T-shaped body axes were horizontal, and the selected body's measured "
            "join-to-floor offset applies. Video cannot verify the wand's absolute tilt."
        )
        self._confirm_ground_button.clicked.connect(self._confirm_ground_stop)
        self._confirm_ground_button.setEnabled(False)
        self._confirm_reason = QLabel(
            f"Confirming a floor stop is unavailable: {_NO_FLOOR_HEIGHT}. To set the floor, "
            f"{_CHOOSE_ANOTHER_BODY}."
        )
        self._confirm_reason.setWordWrap(True)
        self._body.currentIndexChanged.connect(self._update_confirm_enabled)
        self._proposal_note = QLabel("No floor-reference proposal has been reviewed.")
        self._proposal_note.setWordWrap(True)
        self._previews = QWidget()
        self._preview_layout = QHBoxLayout(self._previews)
        self._preview_layout.setContentsMargins(0, 0, 0, 0)
        self._preview_area = QScrollArea()
        self._preview_area.setWidgetResizable(True)
        self._preview_area.setWidget(self._previews)
        self._preview_area.setMinimumHeight(280)  # a landscape preview with its camera label

        self._update_confirm_enabled()

        self._stops = QTableWidget(0, 6)
        self._stops.setHorizontalHeaderLabels(
            ["Stop", "Time (s)", "Cameras", "Support", "Residual (px)", "Status / reason"]
        )
        self._stops.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._stops.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._stops.horizontalHeader().setStretchLastSection(True)
        self._exclusion_reason = QLineEdit()
        self._exclusion_reason.setPlaceholderText("Reason required, e.g. marker 53 was occluded")
        self._exclude_button = QPushButton("Exclude selected stop and re-solve")
        self._exclude_button.clicked.connect(self._exclude_selected_stop)
        self._exclude_button.setEnabled(False)
        self._summary = QPlainTextEdit()
        self._summary.setReadOnly(True)
        self._summary.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self._summary.setMinimumHeight(150)

        self._store_button = QPushButton("Save result")
        self._store_button.clicked.connect(self._store_candidate)
        self._store_button.setEnabled(False)
        self._apply_button = QPushButton("Use for this capture…")
        self._apply_button.clicked.connect(self._apply_candidate)
        self._apply_button.setEnabled(False)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.reject)

        action_row = QHBoxLayout()
        action_row.addWidget(self._run_button)
        action_row.addWidget(self._positions_button)
        action_row.addWidget(self._save_positions_button)
        action_row.addWidget(self._cancel_button)
        action_row.addStretch()
        action_row.addWidget(self._store_button)
        action_row.addWidget(self._apply_button)
        action_row.addWidget(close_button)
        proposal_row = QHBoxLayout()
        proposal_row.addWidget(self._proposals, 1)
        proposal_row.addWidget(self._confirm_ground_button)
        exclusion_row = QHBoxLayout()
        exclusion_row.addWidget(self._exclusion_reason, 1)
        exclusion_row.addWidget(self._exclude_button)

        self._stops.setMinimumHeight(200)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addLayout(form)
        layout.addWidget(self._support)
        layout.addLayout(action_row)
        layout.addWidget(self._busy)
        layout.addWidget(self._quality)
        layout.addWidget(self._status)
        layout.addWidget(QLabel("Floor-reference proposals, earliest first (confirmation is required)"))
        layout.addLayout(proposal_row)
        layout.addWidget(self._confirm_reason)
        layout.addWidget(self._proposal_note)
        layout.addWidget(self._preview_area)
        layout.addWidget(QLabel("Stops and residual review"))
        layout.addWidget(self._stops, 1)
        layout.addLayout(exclusion_row)
        layout.addWidget(self._summary)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        QVBoxLayout(self).addWidget(scroll)
        # Return in a text field must not start an analysis or an apply.
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

    def _solve_range(self):
        """(start, end) in shared s; None for a blank field, NaN for unreadable text."""
        return tuple(edit.value() if edit.text().strip() else None
                     for edit in (self._start_edit, self._end_edit))

    def _chosen_cameras(self):
        return tuple(check.property("camera") for check in self._camera_checks if check.isChecked())

    def _scope(self):
        return self._capture.currentData(), self._chosen_cameras(), self._solve_range()

    def _show_support(self):
        def selection(_timing):
            start, end = self._solve_range()
            _validate_solve_range(start, end)
            return None if start is None else (start, end)

        self._support.show_config(self._sync.currentData(), selection)

    def _load_cameras(self):
        """One box per camera; those the sync config has a clock for start ticked. A clock from the
        wand's code alone is too loose for the solve, and the camera would stop it after the scan."""
        while self._camera_row.count():
            widget = self._camera_row.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()
        sync_id = self._sync.currentData()
        timing = self._support.timing(sync_id) if sync_id else None
        self._camera_checks = []
        for label, source in sorted(self._source_videos.items()):
            check = QCheckBox(label)
            check.setProperty("camera", label)
            # An unreadable config ticks everything, so that a run shows the service refusal.
            camera = timing.get(source["video_id"]) if isinstance(timing, dict) else None
            coarse = camera is not None and camera.level == "coarse"
            check.setChecked(not isinstance(timing, dict) or (camera is not None and not coarse))
            if coarse:
                check.setEnabled(False)
                check.setText(f"{label} (wand code only)")
                check.setToolTip("The timing of this camera is too loose to place it from the wand.")
            check.toggled.connect(self._update_run_enabled)
            self._camera_row.addWidget(check)
            self._camera_checks.append(check)
        self._camera_row.addStretch()

    def _open_body_file(self):
        path = QFileDialog.getOpenFileName(self, "Open wand file", "", "Wand (*.yaml *.yml)")[0]
        if not path:
            return
        try:
            body = read_marker_body_file(Path(path))
            if not load_marker_body_yaml(body.yaml_content, rig_id=None).marker_corners:
                raise ValueError("The file describes no ArUco markers.")
            import_marker_body_str(
                self._registry_conn, body.yaml_content, name=body.name, source=Path(path).name)
        except Exception as error:  # noqa: BLE001 -- whatever a file that is no wand raises
            self._status.setText(f"{Path(path).name} was not added: {error}")
            return
        self._load_bodies()
        self._body.setCurrentIndex(self._body.findData(body.id))
        self._status.setText(f"{body.name} was added to the wands of this computer.")

    def _timed_with(self, text, target) -> bool:
        try:
            return same_wand(load_marker_body_yaml(text, rig_id=None).marker_corners, target)
        except Exception:  # noqa: BLE001 -- a revision that cannot be read is listed, never chosen
            return False

    def _load_bodies(self):
        """List the wands of the session, the registry and the application, newest first. The one the
        capture was timed with is chosen, else the first that has a floor height."""
        self._body.clear()
        old_factory = self._conn.row_factory
        self._conn.row_factory = sqlite3.Row
        try:
            rows = self._conn.execute(
                "SELECT id,name,yaml_content,created_at FROM marker_body_definitions ORDER BY created_at DESC,id"
            ).fetchall()
        finally:
            self._conn.row_factory = old_factory
        have = {row["id"] for row in rows}
        offered = [tuple(row) for row in rows]
        if self._registry_conn is not None:
            offered += [
                tuple(row) for row in self._registry_conn.execute(
                    "SELECT id,name,yaml_content,created_at FROM marker_body_definitions "
                    "ORDER BY created_at DESC,id") if row[0] not in have]
        standard = STANDARD_WAND_BODY.read_text(encoding="utf-8")
        key = hashlib.sha256(standard.encode("utf-8")).hexdigest()
        if key not in {row[0] for row in offered}:
            offered.append((key, "Standard T-wand", standard, None))
        capture_id = self._capture.currentData()
        target = timing_target(self._conn, capture_id) if capture_id else None
        best = None  # (timed with it, has a floor height), index
        for body_id, name, text, created in offered:
            try:
                validate_ground_reference((yaml.safe_load(text) or {}).get("ground_reference"))
                floor = True
            except Exception:  # display revisions with missing or incomplete metadata too
                floor = False
            rank = (target is not None and self._timed_with(text, target), floor)
            if best is None or rank > best[0]:
                best = rank, self._body.count()
            added = "built in" if body_id == key else local_time(created)[:10]
            self._body.addItem(f"{name or body_id[:12]} · {added} · "
                               f"{'floor height known' if floor else 'no floor height'}"
                               f"{' · used for the timing' if rank[0] else ''}", body_id)
            self._body.setItemData(self._body.count() - 1, text, Qt.ItemDataRole.UserRole + 1)
        self._body.setCurrentIndex(best[1])
        unknown = target is not None and not target.get("static") and not best[0][0]
        self._body_note.setText(
            f"The timing was made with the wand {target.get('id')}, which is not in this list. "
            "Add it with “Open wand file…”." if unknown else "")
        self._body_note.setVisible(unknown)
        self._refresh_body_status()

    def _refresh_capture_inputs(self, *_):
        self._sync.clear()
        capture_id = self._capture.currentData()
        if capture_id:
            row = self._conn.execute(
                "SELECT s.sync_config_id,c.format FROM capture_sync_selections s "
                "JOIN sync_configs c ON c.id=s.sync_config_id WHERE s.capture_id=?",
                (capture_id,),
            ).fetchone()
            if row:
                display = f"{_sync_display_name(row[1])} ({row[0][:8]})"
                self._sync.addItem(display, row[0])
        self._source_videos = {}
        if capture_id:
            for row in self._conn.execute(
                "SELECT ci.label,cv.id,cv.file_path FROM capture_videos cv "
                "JOIN camera_instances ci ON ci.id=cv.camera_instance_id "
                "WHERE cv.shot_id=?", (capture_id,),
            ).fetchall():
                video_path = row[2]
                if self._registry_conn is not None:
                    try:
                        video_path = str(resolve_path(video_path, self._registry_conn))
                    except (OSError, ValueError, sqlite3.Error):
                        pass
                self._source_videos[row[0]] = {"video_id": row[1], "path": video_path}
        self._support_labels.clear()
        self._support_labels.update(
            {source["video_id"]: label for label, source in self._source_videos.items()})
        self._load_cameras()
        self._show_support()
        if not capture_id:
            self._status.setText("Choose a capture to load its selected timing.")
        elif not self._sync.count():
            self._status.setText(
                "This capture has no selected timing. Close this window and, in the Timing "
                "step of the capture page, select one under “Details…” or find one from the "
                "wand.")
        elif self._registry_conn is None:
            self._status.setText("The camera registry is not available. Restart PoseTrak.")
        self._update_run_enabled()

    def _refresh_body_status(self, *_):
        payload_text = self._body.currentData(Qt.ItemDataRole.UserRole + 1)
        if not payload_text:
            self._body_status.setText("Choose a wand.")
            return
        try:
            import yaml
            payload = yaml.safe_load(payload_text) or {}
            reference = validate_ground_reference(payload.get("ground_reference"))
            self._body_status.setText(
                f"Measured floor offset: {reference.join_to_floor_m:.4f} m "
                f"± {reference.uncertainty_m:.4f} m ({reference.method})"
            )
        except Exception as exc:
            self._body_status.setText(
                f"This wand body cannot set the floor ({exc}). To align the result to the floor, "
                "choose another revision.")

    def _floor_offset_recorded(self) -> bool:
        try:
            import yaml
            payload = yaml.safe_load(self._body.currentData(Qt.ItemDataRole.UserRole + 1) or "")
            validate_ground_reference((payload or {}).get("ground_reference"))
        except Exception:  # noqa: BLE001 -- _refresh_body_status shows the cause
            return False
        return True

    def _update_confirm_enabled(self, *_):
        recorded = self._floor_offset_recorded()
        self._confirm_reason.setVisible(not recorded)
        self._confirm_ground_button.setEnabled(
            recorded and self._analysis is not None and self._proposals.currentData() is not None)

    def _update_run_enabled(self, *_):
        ready = bool(
            self._capture.currentData() and self._sync.currentData() and self._body.currentData()
            and self._registry_conn is not None
            # No ticked camera would reach the service as "every camera".
            and self._chosen_cameras()
        ) and not (self._worker and self._worker.isRunning())
        self._run_button.setEnabled(ready)
        self._positions_button.setEnabled(ready)

    def _keep_body_in_session(self):
        """The analyses read the body from the session; copy a registry or built-in one in."""
        key = self._body.currentData()
        if self._conn.execute(
                "SELECT 1 FROM marker_body_definitions WHERE id=?", (key,)).fetchone():
            return
        text = self._body.currentData(Qt.ItemDataRole.UserRole + 1)
        if self._registry_conn.execute(
                "SELECT 1 FROM marker_body_definitions WHERE id=?", (key,)).fetchone():
            copy_marker_body_to_session(self._registry_conn, self._conn, key)
        else:
            import_marker_body_str(self._conn, text, name="Standard T-wand", source="built in")
        self._conn.commit()

    def _run_positions(self):
        capture_id, sync_id = self._capture.currentData(), self._sync.currentData()
        _, cameras, (start_s, end_s) = self._scope()
        if start_s is None or end_s is None or not start_s < end_s:
            self._status.setText(
                "Give “From” and “To” of the part of the take where the wand rests, "
                "in shared seconds.")
            return
        self._keep_body_in_session()
        self._positions = None
        self._save_positions_button.setEnabled(False)
        self._quality.clear()
        self._summary.clear()
        self._worker = _PositionsWorker(
            _db_path(self._conn), _db_path(self._registry_conn), self,
            capture_id=capture_id, sync_config_id=sync_id,
            body_yaml=self._body.currentData(Qt.ItemDataRole.UserRole + 1),
            start_s=start_s, end_s=end_s, camera_labels=cameras)
        self._worker.progress.connect(self._status.setText)
        self._worker.completed.connect(
            lambda result: self._on_positions(*result, capture_id, (start_s, end_s)))
        self._worker.failed.connect(
            lambda message: self._status.setText(f"No camera positions: {message}"))
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.finished.connect(self._worker_finished)
        self._status.setText("Starting…")
        self._cancel_button.setEnabled(True)
        self._busy.setRange(0, 0)
        self._busy.setVisible(True)
        self._worker.start()
        self._update_run_enabled()

    def _on_positions(self, solve, instances, capture_id, span):
        if self._close_requested:
            return
        self._positions = (solve, instances, capture_id, span)
        self._summary.setPlainText(_positions_text(solve))
        self._show_quality(*_positions_quality(solve))
        self._status.setText(
            "Camera positions solved; review the summary. Intrinsics are provisional. "
            "Nothing written.")
        self._save_positions_button.setEnabled(True)

    def _save_positions(self):
        solve, instances, capture_id, (start_s, end_s) = self._positions
        session_id = self._conn.execute(
            "SELECT session_id FROM captures WHERE id=?", (capture_id,)).fetchone()[0]
        key = write_extrinsics_to_db(
            solve.calibration, self._conn, session_id, instances, method="wand-positions",
            origin=CalibrationOrigin(capture_id, start_s, end_s, floor=True, provisional=True),
            fit_px=solve.fit_px)
        self._save_positions_button.setEnabled(False)
        used = use_with_question(self, self._conn, capture_id, key, made_here=True)
        self._status.setText(
            f"Saved calibration {key[:8]}" +
            ("; the capture uses it." if used else "; the capture does not use it."))

    def _parse_tape_baselines(self):
        values = {}
        for item in self._tape.text().split(";"):
            item = item.strip()
            if not item:
                continue
            try:
                pair, value_text = item.split("=", 1)
                labels = pair.split("/")
                value = parse_decimal(value_text)
            except (ValueError, TypeError) as exc:
                raise ValueError("Use camera-a/camera-b=distance in metres, separated by semicolons.") from exc
            if len(labels) != 2 or labels[0] == labels[1] or not np.isfinite(value) or value <= 0:
                raise ValueError("Tape baselines need two different cameras and a positive finite distance.")
            values["/".join(sorted(labels))] = value
        return values

    def _run_analysis(self, *, ground_stop=None):
        if self._worker is not None and self._worker.isRunning():
            return
        if self._body.currentData() and self._registry_conn is not None:
            self._keep_body_in_session()
        capture_id, sync_id, body_id = self._capture.currentData(), self._sync.currentData(), self._body.currentData()
        if not (capture_id and sync_id and body_id and self._registry_conn is not None):
            self._status.setText("Capture, selected timing, marker-body revision, and registry are required.")
            return
        try:
            tape = self._parse_tape_baselines()
        except ValueError as exc:
            self._status.setText(str(exc))
            return
        scope = self._scope()
        if self._run_scope not in (None, scope):
            self._excluded_stops.clear()  # stop numbers belong to one range and camera set
        self._run_scope = scope
        _, cameras, (start_s, end_s) = scope
        self._analysis = None
        self._candidate_id = None
        self._ground_stop = ground_stop
        self._quality.clear()
        self._store_button.setEnabled(False)
        self._apply_button.setEnabled(False)
        self._run_button.setEnabled(False)
        self._cancel_button.setEnabled(True)
        self._busy.setRange(0, 0)
        self._busy.setVisible(True)
        self._status.setText("Starting wand analysis…")
        self._summary.clear()
        self._worker = WandExtrinsicsWorker(
            _db_path(self._conn), _db_path(self._registry_conn), capture_id, sync_id,
            body_id, tape, dict(self._excluded_stops), ground_stop, self,
            camera_labels=cameras, start_s=start_s, end_s=end_s, scan_cache=self._scans,
        )
        self._worker.progress.connect(self._status.setText)
        self._worker.completed.connect(self._on_analysis)
        self._worker.refused.connect(self._on_refused)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.finished.connect(self._worker_finished)
        self._worker.start()

    def _cancel_analysis(self):
        if self._worker is not None:
            self._worker.cancel()
            self._status.setText("Cancelling at the next service checkpoint…")

    def _worker_finished(self):
        self._busy.setVisible(False)
        self._cancel_button.setEnabled(False)
        self._update_run_enabled()
        if self._close_requested:
            self._worker.wait()
            self.reject()

    def _on_cancelled(self):
        self._status.setText("Wand analysis cancelled. Nothing was written.")

    def _on_refused(self, message, eligible, exclusions):
        self._analysis = None
        if "usable poses" in message or "stationary interval" in message:
            message += (". If the wand only rests in a few places, give their time range and use "
                        "“Solve from a few wand positions…”.")
        self._status.setText(f"Refused: {message}")
        self._summary.setPlainText(
            f"Eligible stops before refusal: {len(eligible)} stops\n"
            f"Exclusions: {_format_exclusion_counts(exclusions)}"
        )

    def _on_failed(self, message):
        self._analysis = None
        self._status.setText(f"Could not run wand analysis: {message}")

    def _on_analysis(self, analysis):
        if self._close_requested:
            return
        self._analysis = analysis
        self._candidate_id = None
        self._render_analysis(analysis)
        self._store_button.setEnabled(True)
        self._apply_button.setEnabled(True)

    def _proposal_changed(self, *_):
        index = self._proposals.currentIndex()
        proposal = self._proposals.itemData(index) if index >= 0 else None
        self._update_confirm_enabled()
        if proposal is None:
            self._clear_previews()
            return
        self._proposal_note.setText(
            f"Interval: {proposal['start_s']:.3f}-{proposal['end_s']:.3f} s; "
            f"{len(proposal['cameras'])} cameras; frames: {_support_summary(proposal['support_mix'])}; "
            f"pair spread: {proposal['pair_spread_ms']:.2f} ms."
        )
        if self._preview_worker is not None and self._preview_worker.isRunning():
            return
        self._preview_worker = _PreviewWorker(proposal, self._source_videos, self)
        self._preview_worker.ready.connect(self._show_previews)
        self._preview_worker.start()

    def _confirm_ground_stop(self):
        proposal = self._proposals.currentData()
        if not proposal:
            return
        answer = QMessageBox.question(
            self, "Confirm floor-reference stop", _floor_stop_confirmation_text(proposal),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Yes and self._review_is_current():
            self._run_analysis(ground_stop=str(proposal["index"]))

    def _review_is_current(self):
        """Whether stop numbers of the shown review still apply to the entered inputs."""
        if self._run_scope in (None, self._scope()):
            return True
        self._status.setText(
            "The solve range or cameras changed after this review; run the analysis again first.")
        return False

    def _clear_previews(self):
        while self._preview_layout.count():
            item = self._preview_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _show_previews(self, previews):
        self._clear_previews()
        for label, image in sorted(previews.items()):
            h, w = image.shape[:2]
            qimage = QImage(image.data, w, h, image.strides[0], QImage.Format.Format_RGB888).copy()
            panel = QWidget()
            box = QVBoxLayout(panel)
            box.addWidget(QLabel(label))
            view = QLabel()
            view.setAlignment(Qt.AlignmentFlag.AlignCenter)
            view.setPixmap(QPixmap.fromImage(qimage))
            box.addWidget(view)
            self._preview_layout.addWidget(panel)
        self._preview_layout.addStretch(1)

    def _render_analysis(self, analysis):
        diagnostics = analysis.diagnostics
        proposal = diagnostics.get("ground_stop_proposal", {})
        self._proposals.blockSignals(True)
        self._proposals.clear()
        for row in proposal.get("proposals", []):
            self._proposals.addItem(
                f"Proposal {row['index']}: {row['start_s']:.2f}-{row['end_s']:.2f} s - "
                f"{len(row['cameras'])} cameras", row,
            )
        self._proposals.blockSignals(False)
        if proposal.get("proposals"):
            self._proposal_changed()
        else:
            self._proposal_note.setText(
                f"No floor stop proposed: {_exclusion_label(str(proposal.get('refusal_reason', 'unknown reason')))}"
            )
            self._confirm_ground_button.setEnabled(False)
            self._clear_previews()
        self._fill_stop_table(analysis)
        good, text = quality_text(analysis.selected.diagnostics)
        if diagnostics.get("coordinate_frame") != "wand-ground":
            text += (" The floor is not set yet: confirm below when the wand lay flat on it."
                     if proposal.get("proposals") and self._floor_offset_recorded() else " The floor is not set.")
        self._show_quality(good, text)
        self._summary.setPlainText(self._format_summary(analysis))
        frame = diagnostics.get("coordinate_frame", "camera-origin")
        coordinate_label = "Ground-aligned coordinates" if frame == "wand-ground" else "Camera-origin coordinates"
        floor = _floor_text(diagnostics, self._floor_offset_recorded())
        suffix =f" Floor alignment is unavailable. {floor}." \
            if frame != "wand-ground" and floor else ""
        provisional = "provisional" if analysis.selected.provisional else "not provisional"
        guard_source = str(diagnostics.get("guard_source", "timing bound unavailable"))
        timing = "provisional 15 ms guard; no independent physical timing bound was measured" \
            if "provisional" in guard_source.lower() else "timing guard available"
        floor_check = diagnostics.get("ground_frame", {}).get("floor_check")
        if floor_check:
            if floor_check.get("warning"):
                suffix += f" Warning: {floor_check['warning']}"
            suffix += f" {floor_check_coverage(floor_check)}"
        self._status.setText(
            f"Candidate review: {coordinate_label}.{suffix} Intrinsics: {provisional}; "
            f"timing: {timing}. Nothing written."
        )
        self._status.setToolTip(
            "Provisional intrinsics have not passed final camera calibration review. "
            "The timing guard is a 15 ms engineering assumption; its physical accuracy "
            "has not been independently measured."
        )

    def _show_quality(self, good, text):
        self._quality.setText(text)
        self._quality.setStyleSheet(f"font-weight: bold; color: {'#17692f' if good else '#8a5300'}")

    def _fill_stop_table(self, analysis):
        diag = analysis.selected.diagnostics
        residuals = {}
        primary = diag.get("splits", [{}])[0]
        for row in primary.get("fit_observation_diagnostics", []):
            residuals[row["pose_id"]] = row
        for row in primary.get("held_out", {}).get("per_pose", []):
            residuals[row["pose_id"]] = row
        records = analysis.diagnostics.get("stop_records", [])
        run_exclusions = analysis.diagnostics.get("camera_run_exclusions", [])
        self._stops.setRowCount(len(records) + len(run_exclusions))
        for row_index, record in enumerate(records):
            idx = int(record["stop_index"])
            time_s = record.get("representative_s", 0.0)
            camera_residuals = residuals.get(idx, {}).get("corner_errors_by_camera", {})
            finite = [m["p95_px"] for m in camera_residuals.values() if m.get("p95_px") is not None]
            residual_text = "—" if not finite else f"{max(finite):.2f} px p95"
            values = [str(idx), f"{time_s:.3f}", ", ".join(record.get("cameras", [])),
                      _support_summary(record.get("support_mix", {})), residual_text,
                      _exclusion_label(record.get("excluded_reason")) if record.get("excluded_reason")
                      else ("Used" if record.get("used") else "Not used")]
            for column, value in enumerate(values):
                self._stops.setItem(row_index, column, QTableWidgetItem(value))
            if record.get("operator_excluded"):
                for column in range(self._stops.columnCount()):
                    self._stops.item(row_index, column).setForeground(Qt.GlobalColor.darkRed)
        for offset, item in enumerate(run_exclusions, len(records)):
            frame_range = item.get("frame_range", [])
            range_text = "-".join(str(value) for value in frame_range) if len(frame_range) == 2 else "unknown"
            values = ["—", "—", item.get("camera", "unknown"), "—", "—",
                      f"Excluded frames {range_text}: {_exclusion_label(item.get('reason', 'unspecified'))}"]
            for column, value in enumerate(values):
                self._stops.setItem(offset, column, QTableWidgetItem(value))
                self._stops.item(offset, column).setForeground(Qt.GlobalColor.darkRed)
        self._exclude_button.setEnabled(bool(records))

    def _format_summary(self, analysis):
        diag = analysis.selected.diagnostics
        primary = diag.get("splits", [{}])[0]
        held = primary.get("held_out", {})
        start_s, end_s = analysis.start_s, analysis.end_s
        range_text = "whole take" if start_s is None else f"[{start_s:g}, {end_s:g}) s"
        lines = [f"Solve range: {range_text}", "Held-out reprojection p95:"]
        for label, metrics in sorted(held.get("reprojection_px", {}).items()):
            p95 = metrics.get("p95")
            lines.append(
                f"  {label}: {'n/a' if p95 is None else f'{p95:.2f} px'} "
                f"({metrics.get('n', 0)} observations)"
            )
        rigid_p95_m = held.get("rigid_shape_rms_m", {}).get("p95")
        rigid_text = "n/a" if rigid_p95_m is None else f"{rigid_p95_m * 1000:.2f} mm"
        lines.append(f"Rigid-shape p95: {rigid_text}")
        lines.append("Pair baselines:")
        for pair, distance in sorted(primary.get("baselines_m", {}).items()):
            tape = diag.get("tape_comparison", {}).get(pair)
            if tape:
                lines.append(f"  {pair}: {distance:.3f} m; tape {tape['tape_m']:.3f} m; "
                             f"difference {tape['difference_m']:+.3f} m")
            else:
                lines.append(f"  {pair}: {distance:.3f} m")
        lines.append(f"Stop exclusions: {_format_exclusion_counts(analysis.diagnostics.get('exclusion_counts', {}))}")
        intrinsics_status = "provisional" if analysis.selected.provisional else "not provisional"
        lines.append(f"Intrinsics: {intrinsics_status}")
        lines.append("Timing: provisional 15 ms guard; no independent physical timing bound was measured")
        ground = analysis.diagnostics.get("ground_frame", {})
        lines.append("Coordinate frame: ground-aligned" if analysis.diagnostics.get("coordinate_frame") == "wand-ground"
                     else "Coordinate frame: camera-origin")
        if ground.get("status") == "ready":
            floor_check = ground.get("floor_check")
            if floor_check:
                if floor_check.get("warning"):
                    lines.append(f"Warning: {floor_check['warning']}")
                lines.append(floor_check_coverage(floor_check))
            lines.append("Camera heights / optical-axis tilts:")
            for camera in ground.get("cameras", []):
                lines.append(f"  {camera['camera']}: {camera['height_m']:.3f} m / "
                             f"{camera['optical_axis_tilt_deg']:.2f} deg")
        else:
            floor = _floor_text(analysis.diagnostics, self._floor_offset_recorded())
            lines.append(f"Ground alignment: unavailable. {floor}." if floor
                         else "Ground alignment: unavailable")
        if self._candidate_id:
            lines.append(f"Stored candidate: {self._candidate_id}")
        return "\n".join(lines)

    def _exclude_selected_stop(self):
        row = self._stops.currentRow()
        if row < 0:
            self._status.setText("Select a stop to exclude.")
            return
        reason = self._exclusion_reason.text().strip()
        if not reason:
            self._status.setText("Enter a reason before excluding a stop.")
            return
        if not self._review_is_current():
            return
        stop_index = int(self._stops.item(row, 0).text())
        self._excluded_stops[stop_index] = reason
        self._ground_stop = None
        self._store_button.setEnabled(False)
        self._run_analysis(ground_stop=None)

    def _store_candidate(self):
        if self._analysis is None:
            return
        capture_id = self._analysis.capture_id
        row = self._conn.execute("SELECT session_id FROM captures WHERE id=?", (capture_id,)).fetchone()
        if row is None:
            self._status.setText("Capture disappeared; candidate was not stored.")
            return
        diagnostics = dict(self._analysis.diagnostics)
        diagnostics["solver"] = self._analysis.selected.diagnostics
        diagnostics["stops"] = self._analysis.selected.diagnostics["stops"]
        try:
            self._candidate_id = store_wand_candidate(
                self._conn, session_id=row[0], capture_id=capture_id,
                sync_config_id=self._analysis.sync_config_id,
                marker_body_definition_id=self._analysis.marker_body_id,
                calibration=self._analysis.candidate_calibration or self._analysis.selected.calibration,
                camera_instance_ids=self._analysis.camera_instance_ids,
                diagnostics=diagnostics, provisional=self._analysis.selected.provisional,
                start_s=self._analysis.start_s, end_s=self._analysis.end_s,
            )
        except (ValueError, sqlite3.Error) as exc:
            self._status.setText(f"The result was not saved: {exc}")
            return
        self._status.setText("Saved in the session. The capture does not use it yet.")
        self._store_button.setEnabled(False)
        self._apply_button.setEnabled(True)
        self._summary.setPlainText(self._format_summary(self._analysis))

    def _apply_candidate(self):
        if self._candidate_id is None:
            self._store_candidate()
        if self._candidate_id is None or self._analysis is None:
            return
        guard = self._analysis.diagnostics.get("guard_source", "unknown")
        capture_id = self._analysis.capture_id
        if replaces_another(self._conn, capture_id, self._candidate_id):
            if use_with_question(self, self._conn, capture_id, self._candidate_id,
                                 note=TIMING_NOTE if "provisional" in guard.lower() else ""):
                self._status.setText(_USED)
                self._apply_button.setEnabled(False)
            return
        dialog = WandApplyConfirmationDialog(
            provisional_intrinsics=self._analysis.selected.provisional,
            provisional_timing="provisional" in guard.lower(), parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            capture_id = apply_wand_candidate(
                self._conn, self._candidate_id, allow_provisional=dialog.allow_provisional,
            )
        except (ValueError, sqlite3.Error) as exc:
            self._status.setText(apply_refusal_text(exc))
            return
        self._status.setText(_USED)
        self._apply_button.setEnabled(False)

    def done(self, result):
        """Every way of closing ends here. During a run it asks first, then cancels the run;
        the dialog closes when the worker has ended."""
        if self._worker is not None and self._worker.isRunning():
            if self._close_requested or not confirm_stop_and_close(self):
                return
            if self._worker.isRunning():  # it may have ended while the question was open
                self._close_requested = True
                self._cancel_analysis()
                return
        if self._preview_worker is not None:
            self._preview_worker.wait()
        super().done(result)

    def closeEvent(self, event):  # noqa: N802
        super().closeEvent(event)  # a visible dialog is closed through done()
        if event.isAccepted() and self._preview_worker is not None:
            self._preview_worker.wait()  # a dialog never shown does not reach done()
