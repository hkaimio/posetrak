# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""stitcher_panel.py — Embeddable stitcher + assignment widget for a detection run.

Used by TrialPanel in the unified shell.  Exposes is_dirty / apply() for
prompt-on-leave and the Apply button.

Uses FilmstripStitcherWidget as its timeline.  FrameViewWidget and
PersonPreviewWidget are not used here; crop preview is handled by the
SegmentCropPanel on the right side of the splitter.

On a run timed by a policy time map, frame numbers are native ordinals of that
map: times come from PolicyFrames, the crop shown is the one stored for exactly
the frame under the cursor, and the map's support kind is shown as information.
The panel then also offers automatic assignment and lists the frames per camera
of the finalised sequences.
"""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import groupby

import numpy as np
from PySide6.QtCore import QByteArray, Qt, Signal
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.pose.finalise import TrackAssignment, conf_scale_for_model, finalise_to_db
from app.pose.filmstrip_stitcher import (
    FilmstripStitcherWidget,
    ROW_H_DEFAULT,
    ROW_H_MIN,
    ROW_H_MAX,
)
from app.pose.person_preview import draw_skeleton_qt
from app.setup.db_context import SyncPoint, SyncTable
from app.setup.policy_detection_view import skeleton_edges
from posetrak.db.detection_producers import policy_run_span, run_sequence_cameras
from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.trial_sync import cameras_with_extrinsics
from posetrak.sync.policy_frames import PolicyFrames, require_detection_sources
from posetrak.sync.qualification_text import MANUAL_REASON, MANUAL_WORD, support_word


@dataclass
class _Selection:
    """Tracks the currently selected segment and optional sub-range within it."""
    svid: str
    tid: int
    seg_first: int      # segment identifier in _assignments / get_spans()
    sel_first: int      # selected frame range start (== seg_first for full-bar click)
    sel_last: int       # selected frame range end   (== seg_last  for full-bar click)


def _load_sync_table(session: sqlite3.Connection, sync_config_id: str) -> SyncTable:
    """Load legacy anchors or a policy-bearing native timeline."""
    from posetrak.db.sync_lookup import load_sync_table
    return load_sync_table(session, sync_config_id)


@contextmanager
def _wait_cursor():
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


class SegmentCropPanel(QWidget):
    """Displays the person crop for the frame currently under the mouse cursor.

    Reads ``frame_cache_entries`` (JPEG crop) and ``detection_keypoints``
    (float32 blob) from the DB and draws the skeleton overlay using
    ``draw_skeleton_on_crop`` before displaying in a QLabel.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._conn = conn
        self._run_id = run_id
        self._frames: PolicyFrames | None = None
        self._labels: dict[str, str] = {}
        self._draw_options: dict = {}

        self.setMinimumWidth(160)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._image_label.setMinimumSize(140, 120)
        self._image_label.setStyleSheet("background: #1a1a1a;")

        self._info_label = QLabel()
        self._info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._info_label.setStyleSheet("font-size: 9px; color: #888;")
        self._info_label.setMaximumHeight(16)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        layout.addWidget(self._image_label, stretch=1)
        layout.addWidget(self._info_label)

        self._show_empty()

    def use_policy(self, frames: PolicyFrames, labels: dict[str, str], pose_model: str) -> None:
        """Show exact native frames of a policy-timed run, with their time and support."""
        self._frames = frames
        self._labels = labels
        self._draw_options = {"edges": skeleton_edges(pose_model)}
        self._info_label.setWordWrap(True)
        self._info_label.setMaximumHeight(48)

    def _show_empty(self, msg: str = "Hover over a bar") -> None:
        self._image_label.clear()
        self._image_label.setText(msg)
        self._image_label.setStyleSheet("background: #1a1a1a; color: #555;")
        self._info_label.setText("")

    def show_frame(
        self,
        svid: str,
        tid: int,
        frame_idx: int,
        person_name: str | None = None,
    ) -> None:
        """Load and display the crop for (svid, tid, frame_idx) with skeleton overlay.

        The JPEG is decoded directly into a QPixmap; keypoints are then drawn
        on top using QPainter (no OpenCV round-trip needed).
        """
        # Fetch the closest cached crop (±3 frames for tolerance); a native
        # ordinal is shown only with its own crop.
        tolerance = 3 if self._frames is None else 0
        row = self._conn.execute(
            "SELECT image_data, height_px, src_x, src_y, src_h "
            "FROM frame_cache_entries "
            "WHERE shot_video_id = ? AND cache_type = 'person_crop' "
            "  AND track_id = ? AND detection_run_id = ? "
            "  AND frame_idx BETWEEN ? AND ? "
            "ORDER BY ABS(frame_idx - ?) LIMIT 1",
            (svid, tid, self._run_id,
             frame_idx - tolerance, frame_idx + tolerance, frame_idx),
        ).fetchone()

        if row is None:
            self._show_empty("No crop available" if self._frames is None
                             else f"No crop for frame {frame_idx}")
            return

        # Decode JPEG directly to QPixmap — no OpenCV / numpy needed for the image
        pix = QPixmap()
        if not pix.loadFromData(QByteArray(bytes(row["image_data"]))) or pix.isNull():
            self._show_empty("Decode failed")
            return

        # src_h: height of the source crop region in original frame space.
        # The JPEG may be downscaled; scale = jpeg_h / src_h converts from frame
        # space to JPEG-pixel space.  After display scaling the combined factor is
        # simply disp_h / src_h.
        src_x = float(row["src_x"] or 0.0)
        src_y = float(row["src_y"] or 0.0)
        src_h = float(row["src_h"] or pix.height())

        # Scale to fit label while keeping aspect ratio
        label_size = self._image_label.size()
        if label_size.width() > 4 and label_size.height() > 4:
            pix = pix.scaled(
                label_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )

        # Uniform scale from original-frame-crop coords to displayed pixels
        total_scale = pix.height() / src_h if src_h > 0 else 1.0

        # Fetch keypoints for this exact frame and overlay with QPainter
        kp_row = self._conn.execute(
            "SELECT keypoints FROM detection_keypoints "
            "WHERE detection_run_id = ? AND shot_video_id = ? "
            "  AND track_id = ? AND video_frame = ? AND region_type = 'full_body'",
            (self._run_id, svid, tid, frame_idx),
        ).fetchone()

        if kp_row is not None and kp_row["keypoints"]:
            kp_bytes = bytes(kp_row["keypoints"])
            n = len(kp_bytes) // (3 * 4)   # float32, 3 values per keypoint
            kp = np.frombuffer(kp_bytes, dtype=np.float32).reshape(n, 3)
            painter = QPainter(pix)
            draw_skeleton_qt(painter, kp, src_x, src_y, total_scale, **self._draw_options)
            painter.end()

        self._image_label.setPixmap(pix)
        self._image_label.setStyleSheet("background: #1a1a1a;")
        person_str = f" · {person_name}" if person_name else ""
        if self._frames is None:
            self._info_label.setText(f"{svid[:8]} t{tid} f{frame_idx}{person_str}")
            return
        estimate = self._frames.time_of_ordinal(svid, frame_idx)
        timing = (f"{estimate.time_s:.3f} s · {support_word(estimate.support_kind, estimate.reason)}" if estimate.usable
                  else f"no time: {estimate.reason}")
        self._info_label.setText(
            f"{self._labels.get(svid, svid)} t{tid} f{frame_idx}{person_str}\n{timing}")


# ---------------------------------------------------------------------------
# StitcherPanel
# ---------------------------------------------------------------------------

class StitcherPanel(QWidget):
    """Filmstrip timeline + assignment panel for one detection run.

    Layout: splitter with FilmstripStitcherWidget on the left and
    SegmentCropPanel on the right.  Above the splitter is a header row
    with the view-mode selector; below is the status bar and assign group.

    Signals
    -------
    applied:
        Emitted after a successful Apply (finalise).
    dirty_changed(bool):
        Emitted when the dirty state changes.
    """

    applied = Signal()
    dirty_changed = Signal(bool)

    def __init__(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        parent: QWidget | None = None,
    ) -> None:
        # Loaded before any widget exists: a policy run that cannot be used
        # raises ValueError, with the reason, and leaves nothing behind.
        span = policy_run_span(conn, run_id)
        frames = None
        if span is not None:
            frames = PolicyFrames(SyncConfigRepository(conn).load_policy(span.config_id))
            require_detection_sources(conn, run_id, frames)

        super().__init__(parent)
        self._conn = conn
        self._run_id = run_id
        self._span = span
        self._frames: PolicyFrames | None = frames   # set for a policy-timed run
        self._shot_id: str | None = None
        self._sync_config_id: str | None = None

        # svid → camera info for status bar frame numbers
        self._camera_info: dict[str, dict] = {}   # svid → {label, fps, ...}

        self._assignments: dict[tuple[str, int, int], str] = {}
        self._last_applied: dict[tuple[str, int, int], str] = {}

        self._selection: _Selection | None = None

        self._build_ui()
        self._load_run()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_dirty(self) -> bool:
        return self._assignments != self._last_applied

    def apply(self) -> bool:
        """Finalise assignments to DB.  Returns True on success."""
        if not self._run_id:
            QMessageBox.warning(self, "Warning", "No detection run loaded.")
            return False
        if not self._assignments:
            QMessageBox.warning(self, "Warning", "No track assignments defined.")
            return False
        if not self._shot_id or not self._sync_config_id:
            QMessageBox.warning(self, "Warning", "Run metadata missing.")
            return False

        # Check for unresolved overlap conflicts
        conflicts = self._compute_conflicts()
        if conflicts:
            ans = QMessageBox.question(
                self, "Unresolved conflicts",
                f"{len(conflicts)} overlap conflict(s) remain.\n"
                "Same person is assigned to overlapping time ranges in the same camera.\n"
                "Apply anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return False

        spans = self._stitcher.get_spans()
        assignment_list = []
        for (svid, tid, seg_first), person_name in self._assignments.items():
            seg_range = spans.get((svid, tid, seg_first))
            if seg_range is None:
                continue
            first_frame, last_frame = seg_range
            assignment_list.append(TrackAssignment(
                shot_video_id=svid,
                track_id=tid,
                person_name=person_name,
                first_frame=first_frame,
                last_frame=last_frame,
            ))

        if not assignment_list:
            QMessageBox.warning(self, "Warning", "No valid assignments found.")
            return False

        if not self._confirm_final_save():
            return False

        run_row = self._conn.execute(
            "SELECT pose_model FROM detection_runs WHERE id=?", (self._run_id,)
        ).fetchone()
        pose_model = run_row["pose_model"] if run_row else ""

        try:
            with _wait_cursor():
                seq_ids = finalise_to_db(
                    session=self._conn,
                    detection_run_id=self._run_id,
                    shot_id=self._shot_id,
                    sync_config_id=self._sync_config_id,
                    assignments=assignment_list,
                    pose_model=pose_model,
                    confidence_scale=conf_scale_for_model(pose_model),
                )
        except Exception as e:
            self._conn.rollback()
            QMessageBox.critical(self, "Apply Error", str(e))
            return False

        was_dirty = self.is_dirty
        self._last_applied = dict(self._assignments)
        if was_dirty:
            self.dirty_changed.emit(False)
        summary = self._refresh_sequence_summary()
        self.applied.emit()
        QMessageBox.information(
            self, "Applied",
            f"Created {len(seq_ids)} person sequence(s):\n" + "\n".join(seq_ids)
            + (f"\n\n{summary}" if summary else ""),
        )
        return True

    def _confirm_final_save(self) -> bool:
        """Ask before the one save that cannot be changed: the first one on a policy time map.

        A legacy run can be saved again until its sequences are tracked or edited, and a
        finalised policy run is refused by the save itself, so neither is asked about.
        """
        if self._frames is None or self._conn.execute(
            "SELECT 1 FROM pose_observation_sequences WHERE detection_run_id = ? LIMIT 1",
            (self._run_id,),
        ).fetchone():
            return True
        return QMessageBox.question(
            self, "Confirm persons",
            "This is final: on wand timing the persons of this detection run cannot be "
            "changed afterwards.\n\nTo change them later, run detection again on the trial "
            "and assign persons on that new run.\n\nConfirm persons now?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) == QMessageBox.StandardButton.Yes

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)

        # --- Header row: view mode selector ---
        header_row = QHBoxLayout()
        header_row.addWidget(QLabel("View:"))
        self._view_combo = QComboBox()
        self._view_combo.addItem("By Camera", userData="detection")
        self._view_combo.addItem("By Person", userData="person")
        self._view_combo.currentIndexChanged.connect(self._on_view_mode_changed)
        header_row.addWidget(self._view_combo)
        # stretches `detect assign` asks to check; shown only when its report exists
        self._check_combo = QComboBox()
        self._check_combo.setMinimumWidth(320)
        self._check_combo.activated.connect(self._on_check_chosen)
        self._check_combo.hide()
        header_row.addWidget(self._check_combo)
        header_row.addStretch()
        root.addLayout(header_row)

        # --- Splitter: filmstrip on left, crop preview on right ---
        self._stitcher = FilmstripStitcherWidget(row_h=ROW_H_DEFAULT)
        self._stitcher.segment_selected.connect(self._on_segment_selected)
        self._stitcher.assignment_changed.connect(self._on_assignment_changed)
        self._stitcher.time_hovered.connect(self._on_time_hovered)
        self._stitcher.bar_hovered.connect(self._on_bar_hovered)

        self._crop_panel = SegmentCropPanel(self._conn, self._run_id)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._stitcher)
        splitter.addWidget(self._crop_panel)
        splitter.setSizes([700, 200])
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        root.addWidget(splitter, stretch=1)

        # Status bar
        self._status_label = QLabel("")
        self._status_label.setStyleSheet("font-size: 10px; color: #444; padding: 1px 4px;")
        self._status_label.setMaximumHeight(18)
        root.addWidget(self._status_label)

        # Assignment controls
        assign_group = QGroupBox("Selected track")
        assign_layout = QVBoxLayout(assign_group)

        self._selected_label = QLabel("None selected")
        assign_layout.addWidget(self._selected_label)

        person_row = QHBoxLayout()
        person_row.addWidget(QLabel("Person:"))
        self._person_combo = QComboBox()
        self._person_combo.setEditable(True)
        self._person_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self._person_combo.setMinimumWidth(120)
        person_row.addWidget(self._person_combo, 1)
        self._add_person_btn = QPushButton("+Add")
        self._add_person_btn.clicked.connect(self._on_add_person)
        person_row.addWidget(self._add_person_btn)
        assign_layout.addLayout(person_row)

        btn_row = QHBoxLayout()
        self._assign_btn = QPushButton("Assign")
        self._assign_btn.clicked.connect(self._on_assign)
        btn_row.addWidget(self._assign_btn)

        self._auto_btn = QPushButton("Auto-assign (1 person)")
        self._auto_btn.setToolTip(
            "Finds one person's track segments in all cameras automatically. "
            "Nothing is stored until “Confirm persons”."
        )
        self._auto_btn.clicked.connect(self._on_auto_assign)
        self._auto_btn.hide()
        btn_row.addWidget(self._auto_btn)

        self._conflict_label = QLabel("")
        self._conflict_label.setStyleSheet("color: #c00; font-size: 10px;")
        btn_row.addWidget(self._conflict_label)
        btn_row.addStretch()

        self._apply_btn = QPushButton("Confirm persons")
        self._apply_btn.setToolTip(
            "Finalise person assignments and create person sequences (Ctrl+S)"
        )
        self._apply_btn.clicked.connect(self.apply)
        # No shortcut of its own for Ctrl+S: the window's File > Save calls apply(), and a
        # second binding would make the key ambiguous, so that neither runs.
        btn_row.addWidget(self._apply_btn)
        assign_layout.addLayout(btn_row)

        root.addWidget(assign_group)

        self._sequence_label = QLabel()
        self._sequence_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._sequence_label.setWordWrap(True)
        self._sequence_label.hide()
        root.addWidget(self._sequence_label)

    # ------------------------------------------------------------------
    # Run loading
    # ------------------------------------------------------------------

    def _load_run(self) -> None:
        run_row = self._conn.execute(
            "SELECT shot_id, sync_config_id FROM detection_runs WHERE id = ?",
            (self._run_id,),
        ).fetchone()
        if run_row is None:
            return
        self._shot_id = run_row["shot_id"]
        self._sync_config_id = run_row["sync_config_id"]

        if self._frames is not None:
            sync_table = self._frames
        else:
            sync_table = (
                _load_sync_table(self._conn, self._sync_config_id)
                if self._sync_config_id else None
            )
        self._stitcher.set_sync_table(sync_table)

        # Load camera info for status bar
        if self._shot_id:
            for r in self._conn.execute(
                "SELECT sv.id, sv.actual_fps, "
                "       COALESCE(ci.label, sv.camera_instance_id) AS label "
                "FROM capture_videos sv "
                "LEFT JOIN camera_instances ci ON ci.id = sv.camera_instance_id "
                "WHERE sv.shot_id = ?",
                (self._shot_id,),
            ):
                self._camera_info[r["id"]] = {
                    "label": r["label"],
                    "fps": float(r["actual_fps"] or 30.0),
                }

        self._populate_known_persons()
        self._load_check_list()
        self._stitcher.load_run(self._conn, self._run_id)
        self._restore_assignments()
        self._last_applied = dict(self._assignments)
        if self._frames is not None:
            labels = {svid: info["label"] for svid, info in self._camera_info.items()}
            self._crop_panel.use_policy(self._frames, labels, self._span.pose_model)
            self._auto_btn.show()
            self._apply_btn.setToolTip(
                "Finalise person assignments and create person sequences (Ctrl+S). "
                "On wand timing a run can be finalised only once.")
            # The first inverse lookup of a camera builds its table (seconds); do it
            # while opening, not on the first mouse move over the timeline.
            for svid in labels:
                self._frames.lookup(self._span.start_s, svid)
            self._refresh_sequence_summary()

    def _load_check_list(self) -> None:
        """List the stretches the report of `detect assign` asks to check (contacts, hand-overs, splits, ...)."""
        from posetrak.detection.assign_run import load_report

        db = self._database_path()
        self._show_checks(load_report(db, self._run_id) if db else None)

    def _show_checks(self, report: dict | None) -> None:
        self._check_combo.clear()
        if not report or not report["checks"]:
            self._check_combo.hide()
            return
        self._check_combo.addItem(f"To check ({len(report['checks'])})")
        for c in sorted(report["checks"], key=lambda c: c["t0"]):
            self._check_combo.addItem(
                f"{c['t0']:8.2f}-{c['t1']:.2f} s  {c['kind']}  {', '.join(c['persons'])}", userData=c["t0"])
        self._check_combo.show()

    def _database_path(self) -> str:
        return next((r[2] for r in self._conn.execute("PRAGMA database_list") if r[1] == "main"), "")

    def _on_check_chosen(self, index: int) -> None:
        t0 = self._check_combo.itemData(index)
        if t0 is not None:
            self._stitcher.set_current_time(float(t0))
            self._on_time_hovered(float(t0))

    def _populate_known_persons(self) -> None:
        """Offer this capture's already-defined capture_persons (config-
        improvements design doc, "Person model") in the person combo up
        front, not just names already assigned in the currently loaded run
        -- mirrors PoseExtractionWindow's own _populate_known_persons()
        (app/pose/main.py) for this embedded panel, which has its own
        separate person combo/stitcher pair rather than sharing that
        window's."""
        if not self._shot_id:
            return
        from posetrak.db.manage_person import list_persons

        try:
            names = [p["name"] for p in list_persons(self._conn, self._shot_id)]
        except sqlite3.Error:
            return
        for name in names:
            if self._person_combo.findText(name) < 0:
                self._person_combo.addItem(name)
        if names:
            self._refresh_persons()

    def _restore_assignments(self) -> None:
        rows = self._conn.execute(
            "SELECT shot_video_id, track_id, person_name, first_frame, last_frame "
            "FROM detection_track_assignments "
            "WHERE detection_run_id = ? "
            "ORDER BY shot_video_id, track_id, first_frame",
            (self._run_id,),
        ).fetchall()
        self._show_rows([tuple(r) for r in rows])

    def _show_rows(self, rows) -> None:
        """Show ``(video, track, person, first, last)`` rows, ordered by first frame
        within a track, on unsplit bars."""
        by_track: dict[tuple[str, int], list] = defaultdict(list)
        for svid, tid, *row in rows:
            by_track[(svid, tid)].append(row)

        for (svid, tid), track_rows in by_track.items():
            spans = self._stitcher.get_spans()
            seg_first = next(
                (sf for (s, t, sf) in spans if s == svid and t == tid), None
            )
            if seg_first is None:
                continue
            cur_sf = seg_first
            for person_name, row_first, row_last in track_rows:

                # Gap before this assigned row — split to leave it unassigned
                if row_first > cur_sf:
                    self._stitcher.split_segment(svid, tid, cur_sf, row_first)
                    cur_sf = row_first

                # Find where the current segment ends
                spans = self._stitcher.get_spans()
                seg_end = spans.get((svid, tid, cur_sf))
                if seg_end is None:
                    cur_sf = row_last + 1
                    continue

                # Split after this row if segment extends beyond row_last
                if row_last < seg_end[1]:
                    self._stitcher.split_segment(svid, tid, cur_sf, row_last + 1)

                self._apply_assignment(svid, tid, cur_sf, person_name)
                cur_sf = row_last + 1

    # ------------------------------------------------------------------
    # Automatic assignment and finalised sequences (policy-timed runs)
    # ------------------------------------------------------------------

    def _on_auto_assign(self) -> None:
        from posetrak.detection.assign_run import (
            AssignError, AssignmentsExist, assign_run, format_report, report_path, save_report,
        )

        if self._assignments and self.is_dirty and QMessageBox.question(
            self, "Replace assignments",
            "Replace the unsaved assignments in the editor with automatic ones?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            with _wait_cursor():
                # Refuses a run that already has stored assignment rows.
                result = assign_run(self._conn, self._run_id, persons=1)
        except (AssignError, ValueError) as error:
            reason = ("this detection run already has stored assignments, which auto-assign does "
                      "not overwrite" if isinstance(error, AssignmentsExist) else str(error))
            QMessageBox.warning(
                self, "Auto-assign",
                f"Auto-assign refused: {reason}.\n\nAssign manually instead: select a track "
                "segment, choose the person and press “Assign”.")
            return
        if not result.rows:
            QMessageBox.information(self, "Auto-assign", "No track segment could be assigned.")
            return

        self._selection = None
        self._selected_label.setText("None selected")
        self._assignments.clear()
        self._stitcher.load_run(self._conn, self._run_id)
        self._show_rows(sorted(
            ((r.svid, r.tid, r.person, r.first, r.last) for r in result.rows),
            key=lambda row: (row[0], row[1], row[3])))
        self._refresh_conflicts()
        self._stitcher.refresh_person_view()
        self._emit_dirty()
        db = self._database_path()
        if db:
            save_report(result, report_path(db, self._run_id))
        self._show_checks(result.report)

        labels = {svid: info["label"] for svid, info in self._camera_info.items()}
        per_camera = "\n".join(
            f"  {label}: {sum(r.svid == svid for r in result.rows)} segments"
            for svid, label in sorted(labels.items(), key=lambda item: item[1]))
        box = QMessageBox(self)
        box.setWindowTitle("Auto-assign")
        box.setText(
            f"Assigned {len(result.rows)} track segments to "
            f"{', '.join(p['name'] for p in result.persons)}.\n{per_camera}\n\n"
            "Not saved yet: correct the bars, then press “Confirm persons”.")
        box.setDetailedText(format_report(result, labels))
        box.exec()

    def _refresh_sequence_summary(self) -> str:
        """Show and return the frames per camera of the run's sequences ("" on legacy timing)."""
        if self._frames is None:
            return ""
        placed = cameras_with_extrinsics(self._conn, self._shot_id)
        lines = []
        sequences = run_sequence_cameras(self._conn, self._run_id)
        for sequence_id, group in groupby(sequences, key=lambda c: c.sequence_id):
            cameras = {c.video_id: c for c in group}
            person = next(iter(cameras.values())).person_name
            lines.append(f"Sequence {sequence_id[:8]} · {person} · frames per camera:")
            for video_id, info in sorted(self._camera_info.items(), key=lambda item: item[1]["label"]):
                camera = cameras.get(video_id)
                if camera is None:
                    lines.append(f"    {info['label']}: no observations")
                    continue
                times = [self._frames.time_of_ordinal(video_id, n) for n in camera.ordinals]
                manual = any(str(t.reason) == MANUAL_REASON for t in times)
                long_gap = sum(t.support_kind == "unqualified" for t in times)
                line = (f"    {info['label']}: {len(times)} frames "
                        f"({MANUAL_WORD if manual else f'{long_gap} with their time estimated over a long gap'})")
                if camera.camera_id not in placed:
                    line += " · no extrinsics: the tracker refuses a sequence with this camera"
                lines.append(line)
        if lines:
            lines.append("This run is finalised. To change the assignments, run detection again.")
        text = "\n".join(lines)
        self._sequence_label.setText(text)
        self._sequence_label.setVisible(bool(text))
        return text

    # ------------------------------------------------------------------
    # View mode
    # ------------------------------------------------------------------

    def _on_view_mode_changed(self, index: int) -> None:
        mode = self._view_combo.itemData(index)
        self._stitcher.set_view_mode(mode)

    # ------------------------------------------------------------------
    # Status bar
    # ------------------------------------------------------------------

    def _on_time_hovered(self, global_s: float) -> None:
        if not self._camera_info or self._stitcher._sync_table is None:
            mm, ss = divmod(global_s, 60)
            self._status_label.setText(f"t = {int(mm):02d}:{ss:06.3f}")
            return
        mm, ss = divmod(global_s, 60)
        parts = [f"t = {int(mm):02d}:{ss:06.3f}"]
        for svid, info in sorted(self._camera_info.items(), key=lambda x: x[1]["label"]):
            frame = self._stitcher._sync_table.lookup(global_s, svid)
            if frame is None:
                continue
            part = f"{info['label']}: {frame}"
            if self._frames is not None:
                estimate = self._frames.time_of_ordinal(svid, frame)
                part += f" ({support_word(estimate.support_kind, estimate.reason)})"
            parts.append(part)
        self._status_label.setText("  |  ".join(parts))

    # ------------------------------------------------------------------
    # Signal handlers
    # ------------------------------------------------------------------

    def _on_bar_hovered(
        self, svid: str, tid: int, seg_first: int, frame_idx: int
    ) -> None:
        """Forward bar-hover events to the side crop panel."""
        person_name = self._assignments.get((svid, tid, seg_first))
        self._crop_panel.show_frame(svid, tid, frame_idx, person_name)

    def _on_segment_selected(
        self,
        svid: str,
        tid: int,
        seg_first: int,
        seg_last: int,
        sel_first: int,
        sel_last: int,
    ) -> None:
        self._selection = _Selection(svid, tid, seg_first, sel_first, sel_last)
        is_partial = (sel_first != seg_first or sel_last != seg_last)
        camera = (f"video: {svid[:8]}" if self._frames is None
                  else f"camera: {self._camera_info[svid]['label']}")
        if is_partial:
            self._selected_label.setText(
                f"{camera}  track: {tid}  "
                f"selection: {sel_first}–{sel_last}"
            )
        else:
            self._selected_label.setText(
                f"{camera}  track: {tid}  "
                f"frames: {seg_first}–{seg_last}"
            )
        # Pre-fill combo with current assignment
        person_name = self._assignments.get((svid, tid, seg_first))
        if person_name and self._person_combo.findText(person_name) >= 0:
            self._person_combo.setCurrentText(person_name)
        # Show first frame of selection in crop panel
        self._crop_panel.show_frame(svid, tid, sel_first, person_name)

    def _on_assignment_changed(
        self, svid: str, tid: int, seg_first: int, person_name: object
    ) -> None:
        if person_name:
            self._do_assign(svid, tid, seg_first, str(person_name))
        else:
            self._detach(svid, tid, seg_first)

    # ------------------------------------------------------------------
    # Assignment with auto-split and auto-merge
    # ------------------------------------------------------------------

    def _on_add_person(self) -> None:
        name, ok = QInputDialog.getText(self, "Add Person", "Person name:")
        if ok and name.strip():
            name = name.strip()
            if self._person_combo.findText(name) < 0:
                self._person_combo.addItem(name)
            self._person_combo.setCurrentText(name)
            self._refresh_persons()

    def _on_assign(self) -> None:
        if self._selection is None:
            QMessageBox.information(self, "No track selected", "Click a track segment first.")
            return
        name = self._person_combo.currentText().strip()
        if not name:
            QMessageBox.warning(self, "No name", "Enter a person name.")
            return
        self._do_assign(
            self._selection.svid,
            self._selection.tid,
            self._selection.seg_first,
            name,
        )

    def _do_assign(self, svid: str, tid: int, seg_first: int, name: str) -> None:
        """Assign *name* to the current selection within the segment.

        If the selection is a sub-range, auto-splits the segment at the
        selection boundaries.  Runs auto-merge after the assignment so that
        adjacent segments with the same person collapse into one.
        """
        # Determine sel_first / sel_last from active selection
        if (
            self._selection is not None
            and self._selection.svid == svid
            and self._selection.tid == tid
            and self._selection.seg_first == seg_first
        ):
            sel_first = self._selection.sel_first
            sel_last = self._selection.sel_last
        else:
            spans = self._stitcher.get_spans()
            seg_range = spans.get((svid, tid, seg_first))
            if seg_range is None:
                return
            sel_first, sel_last = seg_range

        spans = self._stitcher.get_spans()
        seg_range = spans.get((svid, tid, seg_first))
        if seg_range is None:
            return
        cur_first, cur_last = seg_range

        sel_first = max(sel_first, cur_first)
        sel_last = min(sel_last, cur_last)

        # Split left edge if selection starts inside the segment.
        # The widget propagates the original assignment to both halves via
        # segment_ops.split(); we mirror that into self._assignments here.
        target_sf = seg_first
        if sel_first > cur_first:
            orig = self._assignments.get((svid, tid, cur_first))
            self._stitcher.split_segment(svid, tid, cur_first, sel_first)
            if orig is not None:
                # Right half [sel_first, ...] inherits original assignment
                self._assignments[(svid, tid, sel_first)] = orig
            target_sf = sel_first

        # Split right edge if selection ends inside the segment.
        spans = self._stitcher.get_spans()
        target_range = spans.get((svid, tid, target_sf))
        if target_range and sel_last < target_range[1]:
            orig = self._assignments.get((svid, tid, target_sf))
            self._stitcher.split_segment(svid, tid, target_sf, sel_last + 1)
            if orig is not None:
                # Right half [sel_last+1, ...] inherits the assignment
                self._assignments[(svid, tid, sel_last + 1)] = orig

        self._apply_assignment(svid, tid, target_sf, name)
        self._auto_merge(svid, tid)
        self._refresh_conflicts(svid)
        # Rebuild by-person layout to reflect the changed assignment grouping
        self._stitcher.refresh_person_view()

    def _detach(self, svid: str, tid: int, seg_first: int) -> None:
        """Remove the person assignment for the active sub-range (or full bar).

        If the user dragged a sub-range selection before detaching, only that
        portion is detached; the rest of the bar retains its original assignment.
        Mirrors the same split logic used by _do_assign().
        """
        spans = self._stitcher.get_spans()
        seg_range = spans.get((svid, tid, seg_first))
        if seg_range is None:
            self._emit_dirty()
            return
        cur_first, cur_last = seg_range

        # Determine which frame range to detach
        if (
            self._selection is not None
            and self._selection.svid == svid
            and self._selection.tid == tid
            and self._selection.seg_first == seg_first
        ):
            sel_first = self._selection.sel_first
            sel_last = self._selection.sel_last
        else:
            sel_first, sel_last = cur_first, cur_last

        sel_first = max(sel_first, cur_first)
        sel_last = min(sel_last, cur_last)

        # Left split: carve off [cur_first, sel_first-1]
        target_sf = seg_first
        if sel_first > cur_first:
            orig = self._assignments.get((svid, tid, cur_first))
            self._stitcher.split_segment(svid, tid, cur_first, sel_first)
            if orig is not None:
                self._assignments[(svid, tid, sel_first)] = orig
            target_sf = sel_first

        # Right split: carve off [sel_last+1, cur_last]
        spans = self._stitcher.get_spans()
        target_range = spans.get((svid, tid, target_sf))
        if target_range is not None and sel_last < target_range[1]:
            orig = self._assignments.get((svid, tid, target_sf))
            self._stitcher.split_segment(svid, tid, target_sf, sel_last + 1)
            if orig is not None:
                self._assignments[(svid, tid, sel_last + 1)] = orig

        # Detach only the target range
        self._assignments.pop((svid, tid, target_sf), None)
        self._stitcher.set_segment_assignment(svid, tid, target_sf, None)

        self._auto_merge(svid, tid)
        self._refresh_conflicts(svid)
        self._stitcher.refresh_person_view()
        self._emit_dirty()

    def _apply_assignment(self, svid: str, tid: int, seg_first: int, name: str) -> None:
        self._assignments[(svid, tid, seg_first)] = name
        self._stitcher.set_segment_assignment(svid, tid, seg_first, name)
        if self._person_combo.findText(name) < 0:
            self._person_combo.addItem(name)
        self._refresh_persons()
        self._emit_dirty()

    def _auto_merge(self, svid: str, tid: int) -> None:
        """Merge adjacent segments that share the same assignment (or both None)."""
        changed = True
        while changed:
            changed = False
            spans = self._stitcher.get_spans()
            track_segs = sorted(
                [(sf, sl) for (s, t, sf), (_, sl) in spans.items()
                 if s == svid and t == tid],
                key=lambda x: x[0],
            )
            for i in range(len(track_segs) - 1):
                sf1, sl1 = track_segs[i]
                sf2, sl2 = track_segs[i + 1]
                if sf2 != sl1 + 1:
                    continue
                a1 = self._assignments.get((svid, tid, sf1))
                a2 = self._assignments.get((svid, tid, sf2))
                if a1 == a2:
                    self._stitcher.merge_segments(svid, tid, sf1, sf2)
                    self._assignments.pop((svid, tid, sf2), None)
                    # Update selection if it was pointing at the merged-away segment
                    if (self._selection and
                            self._selection.svid == svid and
                            self._selection.tid == tid and
                            self._selection.seg_first == sf2):
                        self._selection = _Selection(svid, tid, sf1, sf1,
                                                     self._stitcher.get_spans().get(
                                                         (svid, tid, sf1), (sf1, sf1)
                                                     )[1])
                    changed = True
                    break

    # ------------------------------------------------------------------
    # Conflict detection
    # ------------------------------------------------------------------

    def _compute_conflicts(
        self,
    ) -> dict[tuple[str, int, int], list[tuple[int, int]]]:
        """Return per-bar conflict frame ranges.

        For each bar whose time range overlaps another bar assigned to the same
        person in the same camera, returns the exact overlapping frame ranges
        within that bar (using SyncTable lookup or linear interpolation).
        """
        time_spans = self._stitcher.get_time_spans()
        frame_spans = self._stitcher.get_spans()
        sync_table = self._stitcher._sync_table

        by_person_cam: dict[tuple[str, str], list] = defaultdict(list)
        for key, person in self._assignments.items():
            ts = time_spans.get(key)
            if ts is None:
                continue
            svid = key[0]
            by_person_cam[(person, svid)].append((ts[0], ts[1], key))

        def _t_to_frame(
            t: float,
            svid: str,
            seg_first: int,
            seg_last: int,
            seg_t0: float,
            seg_t1: float,
        ) -> int:
            if sync_table is not None:
                f = sync_table.lookup(t, svid)
                if f is not None:
                    return max(seg_first, min(seg_last, f))
            span = max(1e-6, seg_t1 - seg_t0)
            frac = (t - seg_t0) / span
            return max(seg_first, min(seg_last,
                       seg_first + round(frac * (seg_last - seg_first))))

        conflict_ranges: dict[tuple[str, int, int], list[tuple[int, int]]] = {}

        for intervals in by_person_cam.values():
            intervals.sort()
            for i, (t0a, t1a, ka) in enumerate(intervals):
                for t0b, t1b, kb in intervals[i + 1:]:
                    if t0b >= t1a:
                        break
                    t_over_s = max(t0a, t0b)
                    t_over_e = min(t1a, t1b)
                    for key, seg_t0, seg_t1 in [(ka, t0a, t1a), (kb, t0b, t1b)]:
                        svid = key[0]
                        fs = frame_spans.get(key)
                        if fs is None:
                            continue
                        seg_first, seg_last = fs
                        f_s = _t_to_frame(t_over_s, svid, seg_first, seg_last,
                                          seg_t0, seg_t1)
                        f_e = _t_to_frame(t_over_e, svid, seg_first, seg_last,
                                          seg_t0, seg_t1)
                        if f_e >= f_s:
                            conflict_ranges.setdefault(key, []).append((f_s, f_e))

        # Merge overlapping ranges within each bar
        for key in conflict_ranges:
            sorted_r = sorted(conflict_ranges[key])
            merged: list[list[int]] = []
            for r in sorted_r:
                if merged and r[0] <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], r[1])
                else:
                    merged.append([r[0], r[1]])
            conflict_ranges[key] = [(r[0], r[1]) for r in merged]

        return conflict_ranges

    def _refresh_conflicts(self, _svid: str | None = None) -> None:
        conflict_ranges = self._compute_conflicts()
        self._stitcher.set_conflict_segments(conflict_ranges)
        n = len(conflict_ranges)
        if n:
            self._conflict_label.setText(f"⚠ {n} conflict(s)")
        else:
            self._conflict_label.setText("")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _refresh_persons(self) -> None:
        persons = [
            self._person_combo.itemText(i)
            for i in range(self._person_combo.count())
        ]
        self._stitcher.set_known_persons(persons)

    def _emit_dirty(self) -> None:
        self.dirty_changed.emit(self.is_dirty)
