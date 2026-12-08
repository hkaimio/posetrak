# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""run_detection_dialog.py — Modal dialog to configure and launch a detection run.

Opens from CapturePanel (creates a new trial) or TrialPanel (uses an existing
trial).  On success it links the new detection_run to the trial and emits
detection_finished(trial_id, run_id) so the caller can refresh the session tree.
"""
from __future__ import annotations

import datetime
import sqlite3
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
    QGridLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QSpinBox, QVBoxLayout,
    QWidget,
)

from app.ui.numeric_input import DecimalSpinBox, IntSpinBox
from posetrak.db.db import generate_id
from posetrak.db.detection_producers import prepare_marker_job
from posetrak.db.manage_person import person_detection_refusal
from posetrak.db.seg_revisions import FrameIdentity, capture_segmentations, identity_refusal
from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.trial_sync import (
    TimingChoiceRequired, cameras_with_extrinsics, capture_camera_labels, default_trial_timing, timing_name,
    trial_effective_config,
)
from posetrak.detection.pose_model_choice import POSE_MODELS


def _pinned_policy_config(conn: sqlite3.Connection, trial_id: str, capture_id: str) -> str | None:
    """The trial's pinned config if its timing is a policy map, else None."""
    config_id = trial_effective_config(conn, trial_id)
    if config_id is None:
        return None
    formats = {c.config_id: c.format for c in SyncConfigRepository(conn).list_capture_configs(capture_id)}
    return config_id if formats.get(config_id, "").startswith("policy-") else None


class RunDetectionDialog(QDialog):
    """Configure model, time range, and (optionally) trial name; run detection in background.

    When *trial_id* is provided the dialog runs detection against an existing
    trial; no new trial row is created.  When *trial_id* is None a new trial row
    is created after detection completes (legacy path from CapturePanel).

    A trial pinned to a policy time map runs on exactly that config and the
    trial's own range: both are shown but cannot be changed, only
    segmentations numbered by native frame ordinal can supply boxes, and each
    camera of the config is listed with its own progress and whether the
    capture's extrinsics place it.
    """

    detection_finished = Signal(str, str)  # trial_id, run_id

    def __init__(
        self,
        conn: sqlite3.Connection,
        session_path: Path,
        capture_id: str | None = None,
        time_start_s: float | None = None,
        time_end_s: float | None = None,
        trial_id: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Run Detection")
        self.setMinimumWidth(520)
        self._conn = conn
        self._session_path = session_path
        self._trial_id = trial_id
        self._job = None
        self._is_marker_run = False
        self._is_dot_run = False
        self._dot_started: float | None = None
        self._dot_done: dict[str, tuple[int, int]] = {}
        self._dot_stopping = False

        if trial_id is not None:
            trial = conn.execute(
                "SELECT capture_id, time_start_s, time_end_s FROM trials WHERE id = ?",
                (trial_id,),
            ).fetchone()
            if trial:
                capture_id = capture_id or trial["capture_id"]
                if time_start_s is None:
                    time_start_s = trial["time_start_s"]
                if time_end_s is None:
                    time_end_s = trial["time_end_s"]

        self._capture_id = capture_id
        self._policy_config: str | None = None
        self._policy_range: tuple[float, float] | None = None
        self._policy_refused = False
        if trial_id is not None:
            self._policy_config = _pinned_policy_config(conn, trial_id, capture_id)
        if self._policy_config is not None:
            time_start_s, time_end_s = trial["time_start_s"], trial["time_end_s"]
            if time_start_s is not None and time_end_s is not None:
                self._policy_range = (time_start_s, time_end_s)
        self._build_ui(time_start_s, time_end_s)

    # ------------------------------------------------------------------

    def _build_ui(self, time_start_s: float | None, time_end_s: float | None) -> None:
        layout = QVBoxLayout(self)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        # Trial name — only shown when creating a new trial
        if self._trial_id is None:
            trial_count = self._conn.execute(
                "SELECT COUNT(*) FROM trials WHERE capture_id = ?", (self._capture_id,)
            ).fetchone()[0]
            self._trial_name = QLineEdit(f"Trial {trial_count + 1}")
            form.addRow("Trial name:", self._trial_name)
        else:
            self._trial_name = None

        # What to detect: people (pose) or reflective dots. The person fields below are hidden for dots.
        self._type_combo = QComboBox()
        self._type_combo.addItem("People (pose)", "pose")
        self._type_combo.addItem("Reflective dots", "dots")
        self._type_combo.setToolTip(
            "People: pose detection of the persons in the pictures. Reflective dots: bright spots of the markers "
            "worn or fixed on a person or prop, as 'detect run --type dots' finds them.")
        form.addRow("Detect:", self._type_combo)

        # Sync config
        self._sync_combo = QComboBox()
        for config in SyncConfigRepository(self._conn).list_capture_configs(self._capture_id):
            self._sync_combo.addItem(config.name, config.config_id)
            self._sync_combo.setItemData(self._sync_combo.count() - 1, config.config_id, Qt.ItemDataRole.ToolTipRole)
        try:
            preferred = (trial_effective_config(self._conn, self._trial_id) if self._trial_id else None)                 or default_trial_timing(self._conn, self._capture_id)
        except TimingChoiceRequired:
            preferred = None  # several timings and none selected: the user chooses, nothing is preselected
            self._sync_combo.setCurrentIndex(-1)
        if preferred is not None and self._sync_combo.findData(preferred) >= 0:
            self._sync_combo.setCurrentIndex(self._sync_combo.findData(preferred))
        if self._policy_config is not None:
            self._sync_combo.clear()
            self._sync_combo.addItem(f"{timing_name(self._conn, self._policy_config)} · pinned to this trial", self._policy_config)
            self._sync_combo.setToolTip(self._policy_config)
        form.addRow("Sync config:", self._sync_combo)

        # Time range
        self._start_spin = DecimalSpinBox()
        self._start_spin.setRange(0.0, 100_000.0)
        self._start_spin.setDecimals(2)
        self._start_spin.setSuffix(" s")
        self._start_spin.setValue(time_start_s if time_start_s is not None else 0.0)

        self._end_spin = DecimalSpinBox()
        self._end_spin.setRange(0.0, 100_000.0)
        self._end_spin.setDecimals(2)
        self._end_spin.setSuffix(" s")
        self._end_spin.setValue(time_end_s if time_end_s is not None else 0.0)
        if self._policy_config is not None:
            # Display only: the run takes the trial's stored values, unrounded.
            for spin, value in ((self._start_spin, time_start_s), (self._end_spin, time_end_s)):
                spin.setDecimals(3)
                spin.setValue(value if value is not None else 0.0)

        time_row = QHBoxLayout()
        time_row.addWidget(self._start_spin)
        time_row.addWidget(QLabel("to"))
        time_row.addWidget(self._end_spin)
        time_widget = self._make_row_widget(time_row)
        form.addRow("Time range:", time_widget)

        # Run for: a person (pose detection, the default) or one of this
        # capture's tracked objects (marker detection instead -- design
        # doc §7.1). Both the combo and its accompanying
        # marker-only fields are only built when the capture actually has
        # at least one object, same "don't show it if it can't apply" rule
        # the bbox-source combo below already follows -- object mode is
        # simply impossible otherwise, so there is nothing to disable-not-
        # hide here (unlike detector/pose-model, which the bbox combo can
        # toggle away from without objects being involved at all).
        from posetrak.db.manage_capture_object import list_capture_objects

        objects = list_capture_objects(self._conn, self._capture_id)
        self._object_combo: QComboBox | None = None
        self._marker_perimeter_spin: QDoubleSpinBox | None = None
        self._marker_frame_step_spin: QSpinBox | None = None
        self._marker_row_widget: QWidget | None = None
        if objects:
            self._object_combo = QComboBox()
            self._object_combo.addItem("Person (pose)", None)
            for obj in objects:
                self._object_combo.addItem(obj["name"], obj["id"])
            self._object_combo.setToolTip(
                "Choose one of this capture's tracked objects to run marker "
                "detection instead of pose detection -- the fields below "
                "switch to match."
            )
            self._object_combo.currentIndexChanged.connect(self._on_object_source_changed)
            form.addRow("Run for:", self._object_combo)

            # Marker-detection-only fields -- dictionary/marker ids come
            # from the chosen object's own marker body definition, so
            # there is nothing to pick here beyond the detector's own
            # tuning. Disabled (not hidden) until an object is chosen,
            # matching the bbox-source combo's own convention below.
            self._marker_perimeter_spin = DecimalSpinBox()
            self._marker_perimeter_spin.setRange(0.001, 1.0)
            self._marker_perimeter_spin.setDecimals(3)
            self._marker_perimeter_spin.setSingleStep(0.005)
            self._marker_perimeter_spin.setValue(0.01)
            self._marker_perimeter_spin.setToolTip(
                "cv2.aruco's minMarkerPerimeterRate -- lower catches smaller/"
                "farther markers but risks false positives. The cv2 default "
                "(0.03) misses room-distance markers in 4K frames; 0.01 is a "
                "better starting point for this project's typical setups."
            )
            self._marker_frame_step_spin = IntSpinBox()
            self._marker_frame_step_spin.setRange(1, 100)
            self._marker_frame_step_spin.setValue(1)
            self._marker_frame_step_spin.setSuffix(" frame(s)")
            marker_row = QHBoxLayout()
            marker_row.addWidget(QLabel("Perimeter rate:"))
            marker_row.addWidget(self._marker_perimeter_spin)
            marker_row.addWidget(QLabel("Frame step:"))
            marker_row.addWidget(self._marker_frame_step_spin)
            self._marker_row_widget = self._make_row_widget(marker_row)
            form.addRow("Marker detector:", self._marker_row_widget)
            self._marker_perimeter_spin.setEnabled(False)
            self._marker_frame_step_spin.setEnabled(False)

        # Bbox source: YOLO (default, always available) or an existing
        # segmentation covering this capture, if any -- gap 2 of
        # docs/roadmap/features/segmentation-reuse/segmentation-reuse-design.md.
        # Only shown when at least one usable segmentation exists, so the
        # common case (YOLO-only) has no such row. Usable masks are numbered
        # like the frames the run reads: video indexes on legacy timing,
        # native ordinals on wand timing.
        identity = FrameIdentity.VIDEO_INDEX if self._policy_config is None else FrameIdentity.NATIVE_ORDINAL
        all_seg_runs = capture_segmentations(self._conn, self._capture_id)
        seg_runs, no_person = [], []
        self._no_person_note: QLabel | None = None
        for r in all_seg_runs:
            if r.identity != identity:
                continue
            if refusal := person_detection_refusal(self._conn, r.run_id):
                no_person.append(f"Segmentation — {r.created_at[:19].replace('T', ' ')}: {refusal}.")
            else:
                seg_runs.append(r)
        self._other_seg_runs = [r.run_id for r in all_seg_runs if r.identity != identity]
        self._bbox_source_combo: QComboBox | None = None
        if seg_runs:
            from posetrak.db.manage_person import persons_ordered_for_seg_run
            self._bbox_source_combo = QComboBox()
            self._bbox_source_combo.addItem("YOLO detection", None)
            # Default to the most recent segmentation that fully covers the
            # range being detected here, rather than always defaulting to
            # YOLO: a masks-based segmentation gives tighter crops and needs
            # no manual track-to-person stitching afterward, so there's no
            # reason to prefer YOLO when a segmentation already has us
            # covered. A segmentation that only covers *part* of this range
            # is left unselected (picking it silently would leave the
            # uncovered frames without any bboxes at all); with no known
            # range (time_start_s/time_end_s not given -- e.g. a brand new
            # trial before Mark Start/End) there's nothing to check against,
            # so it's left on YOLO too.
            default_index = 0
            for r in seg_runs:
                persons = [
                    n for n in persons_ordered_for_seg_run(self._conn, r.run_id) if n
                ]
                who = ", ".join(persons) if persons else "unlabeled"
                created = r.created_at[:19].replace("T", " ")
                self._bbox_source_combo.addItem(
                    f"Segmentation ({who}) — {created}", r.run_id
                )
                if (
                    default_index == 0
                    and time_start_s is not None
                    and time_end_s is not None
                    and r.time_start_s <= time_start_s
                    and r.time_end_s >= time_end_s
                ):
                    default_index = self._bbox_source_combo.count() - 1
            self._bbox_source_combo.setCurrentIndex(default_index)
            self._bbox_source_combo.setToolTip(
                "Source bboxes from an existing Cutie segmentation instead of "
                "running YOLO -- masks give tighter, more accurate crops, and "
                "results are finalised automatically (no manual track-to-person "
                "stitching needed, since a segmentation's labels are already "
                "stable per-person identities). Defaults to the most recent "
                "segmentation that fully covers this time range, if any."
            )
            self._bbox_source_combo.currentIndexChanged.connect(self._on_bbox_source_changed)
            form.addRow("Bbox source:", self._bbox_source_combo)
        if no_person:
            note = QLabel("\n".join(["Not offered for person detection:", *no_person]))
            note.setWordWrap(True)
            form.addRow("", note)
            self._no_person_note = note

        # Model selection
        self._detector_combo = QComboBox()
        self._detector_combo.addItems(["yolox-x", "yolox-m", "yolox-tiny"])
        form.addRow("Detector:", self._detector_combo)

        self._pose_combo = QComboBox()
        self._pose_combo.addItems(POSE_MODELS)       # the recommended SOMA-77 first, hence preselected
        self._pose_combo.setToolTip(
            "soma77-vitpose-h is NVIDIA's GEM-X 2D model; its weights are downloaded after you accept their "
            "licences. Without them RTMPose-133 is used."
        )
        form.addRow("Pose model:", self._pose_combo)

        self._conf_spin = DecimalSpinBox()
        self._conf_spin.setRange(0.01, 1.0)
        self._conf_spin.setSingleStep(0.05)
        self._conf_spin.setValue(0.3)
        form.addRow("Confidence:", self._conf_spin)

        self._refine_hands_check = QCheckBox("Refine hands")
        self._refine_hands_check.setChecked(True)
        self._refine_hands_check.setToolTip(
            "Re-detect each tracked wrist's hand in a tight crop (rtmlib.Hand) on the "
            "frame already decoded and add the refined finger keypoints. Without it a "
            "SOMA-77 run tracks no finger pose."
        )
        form.addRow("", self._refine_hands_check)

        if self._bbox_source_combo is not None:
            # setCurrentIndex() above (when defaulting to a segmentation)
            # doesn't fire currentIndexChanged (not connected yet at that
            # point), so sync the detector/confidence fields' enabled state
            # by hand now that they exist -- without this, defaulting to a
            # segmentation would leave the YOLO-only fields incorrectly
            # enabled until the user touched the combo themselves.
            self._on_bbox_source_changed(self._bbox_source_combo.currentIndex())

        layout.addLayout(form)
        self._form = form
        self._build_dot_section(layout, identity)

        self._camera_rows: dict[str, tuple[QProgressBar, QLabel]] = {}
        self._policy_box = QWidget()
        policy_layout = QVBoxLayout(self._policy_box)
        policy_layout.setContentsMargins(0, 0, 0, 0)
        if self._policy_config is not None:
            self._build_policy_section(policy_layout)
        layout.addWidget(self._policy_box)

        # Set once by DetectionJob.device_notice if the run falls back to
        # CPU (no GPU / no torch); stays visible for the whole run, unlike
        # _frame_label which gets overwritten by the next progress update.
        self._device_warning_label = QLabel("")
        self._device_warning_label.setStyleSheet("color: #b36b00; font-weight: bold;")
        self._device_warning_label.setWordWrap(True)
        self._device_warning_label.hide()
        layout.addWidget(self._device_warning_label)

        # What a run with mask boxes did not cover (DetectionJob.summary).
        self._summary_label = QLabel("")
        self._summary_label.setWordWrap(True)
        self._summary_label.hide()
        layout.addWidget(self._summary_label)

        # Progress
        self._frame_bar = QProgressBar()
        self._frame_bar.setRange(0, 100)
        self._frame_label = QLabel("")
        frame_row = QHBoxLayout()
        frame_row.setContentsMargins(0, 0, 0, 0)
        frame_row.addWidget(QLabel("Frames:"))
        frame_row.addWidget(self._frame_bar, 1)
        frame_row.addWidget(self._frame_label)
        self._frame_row = self._make_row_widget(frame_row)
        layout.addWidget(self._frame_row)

        self._cam_bar = QProgressBar()
        self._cam_bar.setRange(0, 100)
        self._cam_label = QLabel("")
        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Cameras:"))
        cam_row.addWidget(self._cam_bar, 1)
        cam_row.addWidget(self._cam_label)
        layout.addLayout(cam_row)

        # Buttons
        btn_row = QHBoxLayout()
        self._run_btn = QPushButton("Run Detection")
        self._run_btn.setDefault(True)
        self._run_btn.clicked.connect(self._on_run)
        btn_row.addWidget(self._run_btn)
        self._close_btn = QPushButton("Cancel")
        self._close_btn.clicked.connect(self.reject)
        btn_row.addWidget(self._close_btn)
        layout.addLayout(btn_row)

        if not self._sync_combo.count():
            self._run_btn.setEnabled(False)
            self._run_btn.setToolTip("No sync config — set one up first")
        if self._policy_config is not None:
            self._lock_policy_controls()
        self._type_combo.currentIndexChanged.connect(self._on_type_changed)
        self._on_type_changed()

    def _build_policy_section(self, layout: QVBoxLayout) -> None:
        """Add the camera list of a policy run, and the reason if the run is refused."""
        refusal, rows = None, []
        if self._policy_range is None:
            refusal = "This trial has no time range."
        try:
            job = prepare_marker_job(self._conn, self._capture_id, self._policy_config)
        except ValueError as error:
            refusal = str(error)
        else:
            labels = capture_camera_labels(self._conn, self._capture_id)
            placed = cameras_with_extrinsics(self._conn, self._capture_id)
            rows = sorted((labels[s.video_id], s.camera_id in placed) for s in job.sources)

        if self._other_seg_runs:
            reasons = [identity_refusal(self._conn, run_id, FrameIdentity.NATIVE_ORDINAL)
                       for run_id in self._other_seg_runs]
            note = QLabel("\n".join(["Not offered as bbox source:", *reasons]))
            note.setWordWrap(True)
            layout.addWidget(note)

        if rows:
            layout.addWidget(QLabel("Cameras taking part:"))
            grid = QGridLayout()
            for row, (label, has_extrinsics) in enumerate(rows):
                name = QLabel(label if has_extrinsics else f"{label} — 2D only (no extrinsics)")
                bar = QProgressBar()
                bar.setRange(0, 100)
                bar.setValue(0)
                state = QLabel("")
                state.setMinimumWidth(190)
                state.setWordWrap(True)
                grid.addWidget(name, row, 0)
                grid.addWidget(bar, row, 1)
                grid.addWidget(state, row, 2)
                self._camera_rows[label] = (bar, state)
            grid.setColumnStretch(1, 1)
            layout.addLayout(grid)
        if refusal is not None:
            self._policy_refused = True
            message = QLabel(f"Detection cannot run on this trial. {refusal}")
            message.setWordWrap(True)
            layout.addWidget(message)

    def _lock_policy_controls(self) -> None:
        """Disable what the pinned trial decides."""
        for widget in (self._sync_combo, self._start_spin, self._end_spin):
            widget.setEnabled(False)
        if self._policy_refused:
            self._run_btn.setEnabled(False)

    def reject(self) -> None:
        if self._is_dot_run and self._job is not None and self._job.isRunning():
            self._stop_dot_run()
            return
        # Leaving the dialog can destroy the job's thread, and a policy run is long enough for Esc to hit one.
        if self._policy_config is not None and self._job is not None and self._job.isRunning():
            return
        super().reject()

    @staticmethod
    def _make_row_widget(layout: QHBoxLayout):
        w = QWidget()
        w.setLayout(layout)
        return w

    # ------------------------------------------------------------------

    def _on_bbox_source_changed(self, _index: int) -> None:
        """Detector/confidence are YOLO-only -- disable them (not hide, so
        the layout doesn't jump) when an existing segmentation is chosen."""
        is_yolo = self._bbox_source_combo.currentData() is None
        self._detector_combo.setEnabled(is_yolo)
        self._conf_spin.setEnabled(is_yolo)

    def _on_object_source_changed(self, _index: int) -> None:
        """Choosing an object switches the dialog to marker-detection mode
        (design §7.1): every person-only field (bbox source,
        detector, pose model, confidence, refine hands) is disabled and
        the marker-only fields are enabled, and vice versa -- same
        disable-not-hide convention as _on_bbox_source_changed above."""
        is_object_mode = self._object_combo.currentData() is not None
        self._marker_perimeter_spin.setEnabled(is_object_mode)
        self._marker_frame_step_spin.setEnabled(is_object_mode)
        self._pose_combo.setEnabled(not is_object_mode)
        self._refine_hands_check.setEnabled(not is_object_mode)
        if self._bbox_source_combo is not None:
            self._bbox_source_combo.setEnabled(not is_object_mode)
            # Reconciles detector/confidence with YOLO-vs-segmentation when
            # returning to person mode; harmlessly overridden again just
            # below when entering object mode.
            self._on_bbox_source_changed(self._bbox_source_combo.currentIndex())
        else:
            self._detector_combo.setEnabled(not is_object_mode)
            self._conf_spin.setEnabled(not is_object_mode)
        if is_object_mode:
            self._detector_combo.setEnabled(False)
            self._conf_spin.setEnabled(False)

    def _controls_enabled(self, enabled: bool) -> None:
        for w in [
            self._sync_combo,
            self._start_spin, self._end_spin,
            self._detector_combo, self._pose_combo, self._conf_spin,
            self._refine_hands_check, self._run_btn, self._close_btn, self._type_combo,
        ]:
            w.setEnabled(enabled)
        self._dot_panel.lock(not enabled)
        for w in (self._check_btn, self._replace_box, *self._attach_boxes):
            w.setEnabled(enabled)
        if self._trial_name is not None:
            self._trial_name.setEnabled(enabled)
        if self._bbox_source_combo is not None:
            self._bbox_source_combo.setEnabled(enabled)
            if enabled:
                self._on_bbox_source_changed(self._bbox_source_combo.currentIndex())
        if self._object_combo is not None:
            self._object_combo.setEnabled(enabled)
            if enabled:
                self._on_object_source_changed(self._object_combo.currentIndex())
        if enabled and self._policy_config is not None:
            self._lock_policy_controls()

    def _on_run(self) -> None:
        sync_id = self._sync_combo.currentData()
        if not sync_id:
            QMessageBox.warning(self, "Missing sync", "No sync config selected.")
            return
        start_s = self._start_spin.value()
        end_s = self._end_spin.value()
        if self._policy_range is not None:
            start_s, end_s = self._policy_range
        if end_s <= start_s:
            QMessageBox.warning(self, "Invalid range", "End time must be after start time.")
            return

        object_id = self._object_combo.currentData() if self._object_combo else None
        self._is_marker_run = False
        if self._type_combo.currentData() == "dots":
            self._run_dots(sync_id, start_s, end_s)
            return

        self._controls_enabled(False)
        self._frame_bar.setValue(0)
        self._cam_bar.setValue(0)
        self._cam_label.setText("Starting…")
        self._device_warning_label.hide()
        self._device_warning_label.setText("")
        self._summary_label.hide()
        for bar, state in self._camera_rows.values():
            bar.setValue(0)
            # A marker run reports no per-camera progress; the frame bar shows it.
            state.setText("waiting" if object_id is None else "")
        self._frame_row.setVisible(self._policy_config is None or object_id is not None)

        if object_id is not None:
            self._run_marker_detection(object_id, sync_id, start_s, end_s)
            return

        from app.pose.pose_model_gui import prepare_pose_model

        pose_model, _reason = prepare_pose_model(self, self._pose_combo.currentText())
        seg_run_id = self._bbox_source_combo.currentData() if self._bbox_source_combo else None

        from app.pose.main import DetectionJob
        self._job = DetectionJob(
            session_path=str(self._session_path),
            shot_id=self._capture_id,
            sync_config_id=sync_id,
            time_start_s=start_s,
            time_end_s=end_s,
            detector_name=self._detector_combo.currentText(),
            pose_model_name=pose_model,
            detector_conf=self._conf_spin.value(),
            refine_hands=self._refine_hands_check.isChecked(),
            seg_run_id=seg_run_id,
            policy_trial_id=self._trial_id if self._policy_config is not None else None,
        )
        self._job.preparing.connect(self._on_preparing)
        self._job.camera_frames.connect(self._on_camera_frames)
        self._job.progress.connect(self._on_progress)
        self._job.camera_progress.connect(self._on_camera_progress)
        self._job.device_notice.connect(self._on_device_notice)
        self._job.summary.connect(self._on_summary)
        self._job.finished.connect(self._on_finished)
        self._job.error.connect(self._on_error)
        self._job.start()

    # ------------------------------------------------------------------
    # Marker detection for a tracked object (design §7.1)
    # ------------------------------------------------------------------

    def _run_marker_detection(
        self, object_id: str, sync_id: str, start_s: float, end_s: float,
    ) -> None:
        from app.pose.main import MarkerDetectionJob
        self._is_marker_run = True
        self._job = MarkerDetectionJob(
            session_path=str(self._session_path),
            capture_object_id=object_id,
            sync_config_id=sync_id,
            time_start_s=start_s,
            time_end_s=end_s,
            min_marker_perimeter_rate=self._marker_perimeter_spin.value(),
            frame_step=self._marker_frame_step_spin.value(),
        )
        self._job.progress.connect(self._on_progress)
        self._job.camera_progress.connect(self._on_camera_progress)
        self._job.finished.connect(self._on_finished)
        self._job.error.connect(self._on_error)
        self._job.start()

    def _on_progress(self, pct: int, msg: str) -> None:
        self._frame_bar.setValue(pct)
        self._frame_label.setText(msg)

    def _on_preparing(self, label: str, text: str) -> None:
        if label in self._camera_rows:
            self._camera_rows[label][1].setText(text)

    def _on_camera_frames(self, label: str, done: int, total: int) -> None:
        if label in self._camera_rows:
            bar, state = self._camera_rows[label]
            bar.setValue(int(done / max(total, 1) * 100))
            state.setText("done" if done >= total else f"{done}/{total} frames")

    def _on_device_notice(self, msg: str) -> None:
        self._device_warning_label.setText(f"⚠ {msg}")
        self._device_warning_label.show()

    def _on_summary(self, msg: str) -> None:
        self._summary_label.setText(msg)
        self._summary_label.show()

    def _on_camera_progress(self, done: int, total: int) -> None:
        self._cam_bar.setValue(int(done / max(total, 1) * 100))
        self._cam_label.setText(f"{done}/{total}")

    def _on_finished(self, run_id: str) -> None:
        self._frame_bar.setValue(100)
        self._cam_bar.setValue(100)
        self._cam_label.setText("Done")
        trial_id = self._link_to_trial(run_id)

        if self._is_marker_run:
            # An object has no track-to-person stitching decision to make
            # first -- finalisation is the only step, so it happens automatically right here
            # rather than waiting on a manual "Finalise" action that,
            # unlike the person workflow, has nothing left to decide.
            from app.pose.finalise import finalise_object_to_db
            try:
                finalise_object_to_db(self._conn, run_id)
            except (ValueError, RuntimeError) as exc:
                QMessageBox.critical(
                    self, "Finalise failed",
                    f"Marker detection finished, but finalising it into an object "
                    f"sequence failed:\n\n{exc}\n\nThe raw detection run is still "
                    "available; open it again to retry.",
                )

        self.detection_finished.emit(trial_id, run_id)
        self._finish_buttons()

    def _finish_buttons(self) -> None:
        self._close_btn.setEnabled(True)
        self._close_btn.setText("Close")
        self._close_btn.clicked.disconnect()
        self._close_btn.clicked.connect(self.accept)

    def _link_to_trial(self, run_id: str) -> str:
        """Record the run on the dialog's trial, making the trial first when the dialog was opened without one."""
        if self._trial_id is None:
            # Create a new trial and link the detection run to it
            trial_id = generate_id()
            name = self._trial_name.text().strip() if self._trial_name else "Trial"
            name = name or "Trial"
            self._conn.execute(
                "INSERT INTO trials (id, capture_id, name, time_start_s, time_end_s) "
                "VALUES (?, ?, ?, ?, ?)",
                (trial_id, self._capture_id, name,
                 self._start_spin.value(), self._end_spin.value()),
            )
        else:
            trial_id = self._trial_id

        self._conn.execute(
            "UPDATE detection_runs SET trial_id = ? WHERE id = ?",
            (trial_id, run_id),
        )
        self._conn.commit()
        return trial_id

    def _on_error(self, msg: str) -> None:
        self._controls_enabled(True)
        self._cam_label.setText("Error")
        QMessageBox.critical(self, "Detection Error", msg)

    # ------------------------------------------------------------------
    # Reflective dots
    # ------------------------------------------------------------------

    def _build_dot_section(self, layout: QVBoxLayout, identity: FrameIdentity) -> None:
        """The dot settings, the sequences the run is attached to, and the frame check; shown for the type "Reflective dots"."""
        from app.pose.dot_settings_panel import DotSettingsPanel

        self._dot_box = QWidget()
        box = QVBoxLayout(self._dot_box)
        box.setContentsMargins(0, 0, 0, 0)
        self._dot_panel = DotSettingsPanel(self._conn, self._capture_id, identity)
        box.addWidget(self._dot_panel)
        self._attach_group = QGroupBox("When the run ends, attach its dots to these sequences")
        self._attach_layout = QVBoxLayout(self._attach_group)
        self._attach_boxes: list[QCheckBox] = []
        self._replace_box = QCheckBox("Replace dots the sequence already has for these cameras")
        self._replace_box.setToolTip("Without it a sequence that has dots for a camera is left as it is. Refused for a "
                                     "sequence that has tracking results or manual edits.")
        box.addWidget(self._attach_group)
        self._check_btn = QPushButton("Check frame…")
        self._check_btn.setToolTip(
            "Run the detector with these settings on one frame of each camera, store nothing, and show what it "
            "accepts and rejects. A click on a picture says why there is or is not a dot there.")
        self._check_btn.clicked.connect(self._on_check_frame)
        check_row = QHBoxLayout()
        check_row.addWidget(self._check_btn)
        check_row.addStretch()
        box.addLayout(check_row)
        self._check_dialog = None
        self._carry_panel: QWidget | None = None
        layout.addWidget(self._dot_box)

        for signal in (self._sync_combo.currentIndexChanged, self._start_spin.valueChanged, self._end_spin.valueChanged):
            signal.connect(lambda *_: self._refresh_dot_info())
        self._dot_panel.changed.connect(self._refresh_dot_info)

    def _refresh_dot_info(self) -> None:
        """The estimate of the run's time and the sequences it can be attached to, for the range and timing chosen."""
        from app.pose.dot_detection import person_sequences

        start, end = self._range()
        self._dot_panel.show_estimate(self._conn, self._capture_id, start, end)
        keep = {b.property("sequence"): b.isChecked() for b in self._attach_boxes}
        while self._attach_layout.count():
            item = self._attach_layout.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not self._replace_box:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
            elif widget is not None:
                widget.hide()
        self._attach_boxes = []
        sync_id = self._sync_combo.currentData()
        found = person_sequences(self._conn, self._capture_id, sync_id, start, end) if sync_id else []
        for seq in found:
            box = QCheckBox(f"{seq['person']} — {seq['model'] or 'pose'}, {seq['start']:g}–{seq['end']:g} s")
            box.setProperty("sequence", seq["id"])
            box.setChecked(keep.get(seq["id"], True))
            self._attach_layout.addWidget(box)
            self._attach_boxes.append(box)
        if not found:
            self._attach_layout.addWidget(QLabel("No person sequence of this capture and timing meets the range; "
                                                 "the run is left unattached."))
        else:
            self._replace_box.show()
            self._attach_layout.addWidget(self._replace_box)

    def _range(self) -> tuple[float, float]:
        return self._policy_range or (self._start_spin.value(), self._end_spin.value())

    def _on_type_changed(self) -> None:
        dots = self._type_combo.currentData() == "dots"
        for widget in (self._object_combo, self._marker_row_widget, self._bbox_source_combo, self._detector_combo,
                       self._pose_combo, self._conf_spin, self._refine_hands_check, self._no_person_note):
            if widget is not None:
                self._form.setRowVisible(widget, not dots)
        self._dot_box.setVisible(dots)
        self._policy_box.setVisible(not dots)
        self._frame_row.setVisible(dots or self._policy_config is None)
        if dots:
            self._refresh_dot_info()

    def _dot_inputs(self) -> tuple[dict, list[str]] | None:
        """The panel's options and cameras, or None after telling the person what is wrong."""
        try:
            options = self._dot_panel.options()
        except ValueError as error:
            QMessageBox.warning(self, "Dot settings", str(error))
            return None
        cameras = self._dot_panel.labels()
        if not cameras:
            QMessageBox.warning(self, "Dot settings", "Tick at least one camera.")
            return None
        return options, cameras

    def _on_check_frame(self) -> None:
        from app.pose.dot_detection import CheckFrameDialog

        inputs = self._dot_inputs()
        sync_id = self._sync_combo.currentData()
        if inputs is None or not sync_id:
            return
        start, end = self._range()
        if end <= start:
            QMessageBox.warning(self, "Invalid range", "End time must be after start time.")
            return
        self._check_dialog = CheckFrameDialog(
            str(self._session_path), self._capture_id, sync_id, start, end, inputs[1], inputs[0], start, parent=self)
        self._check_dialog.show()

    def _set_close(self, text: str, slot) -> None:
        self._close_btn.setText(text)
        try:
            self._close_btn.clicked.disconnect()
        except (RuntimeError, TypeError):
            pass
        self._close_btn.clicked.connect(slot)

    def _run_dots(self, sync_id: str, start_s: float, end_s: float) -> None:
        import time

        from app.pose.dot_detection import DotRunJob

        inputs = self._dot_inputs()
        if inputs is None:
            return
        options, cameras = inputs
        self._is_dot_run, self._dot_stopping = True, False
        self._dot_done = {}
        self._dot_started = time.monotonic()
        self._controls_enabled(False)
        self._dot_panel.reset_progress()
        self._frame_bar.setValue(0)
        self._cam_bar.setValue(0)
        self._cam_label.setText("Starting…")
        self._summary_label.hide()
        self._frame_label.setText("")
        sequences = [b.property("sequence") for b in self._attach_boxes if b.isChecked()]
        self._job = DotRunJob(
            str(self._session_path), self._capture_id, sync_id, start_s, end_s, cameras, options,
            trial_id=self._trial_id, sequences=sequences, replace=self._replace_box.isChecked())
        self._job.camera_frames.connect(self._on_dot_frames)
        self._job.preparing.connect(self._dot_panel.set_state)
        self._job.progress.connect(self._on_camera_progress_text)
        self._job.attached.connect(self._on_summary)
        self._job.stopped.connect(self._on_dot_stopped)
        self._job.finished.connect(self._on_dot_finished)
        self._job.error.connect(self._on_dot_error)
        self._close_btn.setEnabled(True)
        self._set_close("Stop", self._stop_dot_run)
        self._job.start()

    def _on_camera_progress_text(self, _pct: int, text: str) -> None:
        self._cam_label.setText(text)

    def _on_dot_frames(self, label: str, done: int, total: int) -> None:
        import time

        self._dot_panel.set_frames(label, done, total)
        self._dot_done[label] = (done, total)
        cameras = max(len(self._dot_panel.labels()), 1)
        share = sum(d / max(t, 1) for d, t in self._dot_done.values()) / cameras
        self._frame_bar.setValue(int(100 * share))
        elapsed = time.monotonic() - self._dot_started
        if share > 0.02:
            self._frame_label.setText(f"{elapsed:.0f} s, about {elapsed * (1 - share) / share:.0f} s left")

    def _stop_dot_run(self) -> None:
        if self._job is not None and self._job.isRunning() and not self._dot_stopping:
            self._dot_stopping = True
            self._job.cancel()
            self._close_btn.setEnabled(False)
            self._cam_label.setText("Stopping…")

    def _reset_after_dot_run(self) -> None:
        self._is_dot_run = False
        self._controls_enabled(True)
        self._set_close("Cancel", self.reject)

    def _on_dot_stopped(self, run_id: str) -> None:
        self._reset_after_dot_run()
        self._cam_label.setText("Stopped")
        self._summary_label.setText(f"Stopped. The unfinished run {run_id[:8]} stays in the session marked as failed; "
                                    "nothing was attached.")
        self._summary_label.show()

    def _on_dot_error(self, message: str) -> None:
        self._reset_after_dot_run()
        self._cam_label.setText("Error")
        QMessageBox.critical(self, "Detection Error", message)

    def _on_dot_finished(self, run_id: str) -> None:
        from app.pose.dot_detection import CarryPanel, runs_with_decisions

        self._frame_bar.setValue(100)
        self._cam_bar.setValue(100)
        self._cam_label.setText("Done")
        trial_id = self._link_to_trial(run_id)
        self.detection_finished.emit(trial_id, run_id)
        self._is_dot_run = False
        self._finish_buttons()
        earlier = runs_with_decisions(self._conn, trial_id, run_id)
        if self._carry_panel is not None:
            self._carry_panel.deleteLater()
        if earlier:
            self._carry_panel = CarryPanel(str(self._session_path), trial_id, run_id, earlier)
        else:
            self._carry_panel = QLabel("No earlier dot run of this trial has decisions to carry over.")
        self.layout().insertWidget(self.layout().count() - 1, self._carry_panel)
