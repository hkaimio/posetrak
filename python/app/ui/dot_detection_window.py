# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""dot_detection_window.py — detect reflective dots: settings, a live check of the frame under the playhead, the run.

One tool window on the shell (:class:`app.ui.tool_shell.ToolWindow`). The settings are those of
``detect run --type dots`` (:mod:`posetrak.detection.dot_run`); a value is set for all cameras and a camera may
have its own. Any change checks the playhead frame again 300 ms later on a worker thread, the large camera first.
A run is the command's run (:class:`app.pose.dot_detection.DotRunJob`) and goes to the trial's timing, which the
window only shows. After the run, keeping an earlier review (or a run with none to keep) is followed by the run's
dot proposals, made as the dot view's "Make dot proposals" makes them, for the subjects the run's dots went to.
"""
from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QToolButton, QToolTip, QVBoxLayout, QWidget,
)

from app.fine_timing import FineTiming, SkipButton
from app.pose.dot_detection import (
    CARRY_QUESTION, AttachItem, CarryPanel, DotCheckWorker, DotRunJob, attach_line, attach_plan,
)
from app.ui.tool_frames import ToolFrames
from app.ui.numeric_input import DecimalSpinBox, IntSpinBox
from app.ui.tool_shell import BAND_COLOURS, Band, ToolWindow
from posetrak.markers.carry import earlier_runs, uncarried_review
from posetrak.db.seg_revisions import FrameIdentity, capture_segmentations
from posetrak.db.sync_repository import resolve_config_id
from posetrak.db.trial_sync import (
    TimingChoiceRequired, choose_trial_timing, timing_name, trial_timing, trial_work_timings,
)
from posetrak.detection.dot_run import DOT_DEFAULTS, estimate_text, estimated_seconds, measured_speeds

CHECK_DELAY_MS = 300            # after the last change of a setting, the playhead or the range
HOVER_DELAY_MS = 400            # the pointer rests this long over a detail before the detector is asked
SPEEDS_KEY = "dot_detection/speeds"
BACKGROUNDS = (
    ("none", "none", "Nothing is vetoed; the threshold applies to raw brightness."),
    ("blacklist", "blacklist", "A dot on a bright background is vetoed."),
    ("subtract", "subtract", "The threshold applies to the difference from the background."),
)
# (label, option, kind, per camera, minimum, maximum, decimals, suffix, tooltip)
FIELDS = (
    ("Threshold", "dot_threshold", int, True, 1, 255, 0, "", "Pixels at least this bright can belong to a dot."),
    ("Min. size", "dot_min_area", float, True, 0.0, 10_000.0, 1, " px²", "Smallest accepted blob area."),
    ("Max. size", "dot_max_area", float, True, 1.0, 100_000.0, 0, " px²", "Largest accepted blob area."),
    ("Veto", "dot_blacklist_frac", float, True, 0.0, 1.0, 2, "", "How loosely a bright background vetoes a dot; higher vetoes fewer."),
    ("Saturation", "dot_max_saturation", float, True, 0.0, 255.0, 0, "", "Highest colour saturation of a dot; 255 is off."),
    ("Veto radius", "dot_blacklist_radius_px", int, False, 1, 100, 0, " px", "How far around a dot the background is compared."),
    ("Samples", "dot_bg_sample_count", int, False, 2, 500, 0, "", "Frames sampled for each camera's background."),
    ("Mask margin", "dot_mask_margin_px", float, False, 0.0, 500.0, 0, " px", "The masks are grown by this much."),
)
# legend classes: (name shown, reason in the detector's words or None for accepted, colour)
CLASSES = (
    ("dots", None, "#40ff80"), ("too small", "too_small", "#ff9a2e"), ("too large", "too_large", "#b36bff"),
    ("not round", "shape", "#ffe040"), ("too coloured", "saturation", "#ff5fd2"), ("background", "background", "#ff4040"),
)
HIDDEN_AT_START = {"too small"}
NO_BACKGROUND = "No background yet"


def _settings() -> QSettings:
    """The application's settings; tests replace this."""
    from app.ui.main_window import _SETTINGS_APP, _SETTINGS_ORG
    return QSettings(_SETTINGS_ORG, _SETTINGS_APP)


def stored_speeds() -> dict[str, float]:
    """The speeds measured on this computer's earlier runs (:func:`posetrak.detection.dot_run.measured_speeds`)."""
    try:
        return {k: float(v) for k, v in json.loads(_settings().value(SPEEDS_KEY, "{}")).items()}
    except (ValueError, TypeError, AttributeError):
        return {}


def store_speeds(speeds: dict[str, float]) -> None:
    _settings().setValue(SPEEDS_KEY, json.dumps(speeds))


class _Field(QWidget):
    """A number with a reset button; shown in bold when it differs from the value for all cameras."""

    changed = Signal()

    def __init__(self, spec: tuple) -> None:
        super().__init__()
        _label, self.option, kind, self.per_camera, low, high, decimals, suffix, tip = spec
        self.box = IntSpinBox() if kind is int else DecimalSpinBox()
        self.box.setRange(low, high)
        if kind is not int:
            self.box.setDecimals(decimals)
            self.box.setSingleStep(0.05 if high <= 1.0 else 1.0)
        if suffix:
            self.box.setSuffix(suffix)
        self.box.setToolTip(tip)
        self.reset = QToolButton()
        self.reset.setText("↺")
        self.reset.setToolTip("Use the value for all cameras")
        self.reset.hide()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.box, 1)
        row.addWidget(self.reset)
        self.box.valueChanged.connect(lambda _v: self.changed.emit())

    def show_value(self, value: float, differs: bool) -> None:
        self.box.blockSignals(True)
        self.box.setValue(value)
        self.box.blockSignals(False)
        font = self.box.font()
        font.setBold(differs)
        self.box.setFont(font)
        self.reset.setVisible(differs)


class DotDetectionWindow(ToolWindow):
    """Detect dots in a trial's range with a live check of the frame under the playhead."""

    run_finished = Signal(str)          # run id, once it is stored and attached
    proposals_made = Signal(str)        # run id, once its dot proposals are stored

    def __init__(self, conn: sqlite3.Connection, session_path: str | Path, trial_id: str,
                 parent: QWidget | None = None) -> None:
        super().__init__("Detect dots", parent)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self._conn, self._session_path, self._trial_id = conn, str(session_path), trial_id
        trial = conn.execute("SELECT capture_id, time_start_s, time_end_s FROM trials WHERE id = ?",
                             (trial_id,)).fetchone()
        self._capture_id = trial["capture_id"]
        self._trial_range = (trial["time_start_s"], trial["time_end_s"])
        self._cameras = [r[0] for r in conn.execute(
            "SELECT COALESCE(ci.label, cv.id) FROM capture_videos cv LEFT JOIN camera_instances ci "
            "ON ci.id = cv.camera_instance_id WHERE cv.shot_id = ? ORDER BY 1", (self._capture_id,))]
        self._fps = {r[0]: r[1] or 30.0 for r in conn.execute(
            "SELECT COALESCE(ci.label, cv.id), cv.actual_fps FROM capture_videos cv LEFT JOIN camera_instances ci "
            "ON ci.id = cv.camera_instance_id WHERE cv.shot_id = ?", (self._capture_id,))}
        self._sync_id, self._blocked = self._timing()
        self.values: dict[str, float] = {f[1]: DOT_DEFAULTS[f[1]] for f in FIELDS}
        self.own: dict[str, dict[str, float]] = {}          # camera label -> option -> its own value
        self._generation = 0
        self._pictures: dict[str, dict] = {}
        self._hover: tuple | None = None
        self._hover_seq = 0                  # counts pointer moves; an answer shows only if none came since
        self._hover_asked = 0
        self._job: DotRunJob | None = None
        self._worker: DotCheckWorker | None = None
        self.frames = ToolFrames(session_path, self._capture_id, self)      # the plain pictures: the dot view's service
        self.frames.picture.connect(self._on_plain)
        self.frames.failed.connect(self._on_plain_failed)
        self._carry_panel: CarryPanel | None = None
        self._carry_dialog: QDialog | None = None
        self._dot_view = None
        self.auto_propose = True             # make the run's dot proposals after Keep or with nothing to keep
        self._run_attach: list[AttachItem] = []         # where the last run's dots were to go
        self._carry_run: str | None = None
        self._propose_job = None
        self._fine_timing = FineTiming()
        self._fine_timing.waiting.connect(self._show_fine_timing)
        self.run_bar.layout().insertWidget(1, SkipButton(self._fine_timing, "Go on with quick timing"))
        self._propose_for: tuple[str, str] = ("", "")   # run id, status line before the proposals
        self._reconfigure = False
        self._ended_line = False             # the status line still says how the last run ended
        self._check_timer = self._timer(self._check_now)
        self._hover_timer = self._timer(self._ask_hover, HOVER_DELAY_MS)
        self._build_settings(conn)
        self.set_cameras(self._cameras)
        self.legend.set_classes(self._legend_classes({}), set(HIDDEN_AT_START))
        self.legend.changed.connect(self._redraw)
        self.time.range_changed.connect(lambda *_: self._changed(True))
        self.time.playhead_moved.connect(lambda _t: self._changed(False))
        self.stage.query.connect(self._on_query)
        self.stage.focus_changed.connect(self._focus_changed_here)
        self.run_requested.connect(self._run_or_stop)
        self.run_button.setText("Run")
        self.fps = self._fps
        if self._blocked:
            self._status(self._blocked, error=True)
            self.run_button.setEnabled(False)
            self._add_timing_choice()

    # --- opening -------------------------------------------------------------------------------

    def open_with(self, t0: float | None = None, t1: float | None = None, playhead: float | None = None,
                  camera: str | None = None, limits: tuple[float, float] | None = None) -> None:
        """Show the window on a range, a playhead and a camera (the dot view's); the trial's range by default."""
        t0 = self._trial_range[0] if t0 is None else t0
        t1 = self._trial_range[1] if t1 is None else t1
        end = max((r[0] or 0.0) / (r[1] or 30.0) for r in self._conn.execute(
            "SELECT last_video_frame, actual_fps FROM capture_videos WHERE shot_id = ?", (self._capture_id,))) \
            if self._cameras else t1
        super().open_with(t0, t1, t0 if playhead is None else playhead, camera, limits or (0.0, max(end, t1)))
        self.frames.use(self._sync_id)
        self._start_worker()
        self._show_bands()
        self._show_trials()
        self._changed(False)
        self._refresh_attach()
        self._show_estimate()

    def _show_bands(self) -> None:
        """Name what the capture already has under the time strip: the dots of its complete dot runs and the pose
        of its tracking runs, so the range can be chosen against them."""
        from posetrak.markers import coverage

        try:
            dots = coverage.dot_candidates(self._conn, self._capture_id, self._sync_id)
            subjects = [r[0] for r in self._conn.execute(
                "SELECT id FROM capture_subjects WHERE capture_id=? AND deleted=0", (self._capture_id,))]
            poses = [c for sid in subjects for c in coverage.pose_candidates(self._conn, self._capture_id, sid)]
        except sqlite3.Error:
            return
        bands = [("dots", [sp for c in dots for sp in c.spans]), ("pose", [sp for c in poses for sp in c.spans])]
        self.time.set_bands([Band(n, coverage.merge(sp), BAND_COLOURS[n]) for n, sp in bands if sp])

    def _show_trials(self) -> None:
        """The marks and the Range choice: the capture's trials as they are."""
        rows = self._conn.execute("SELECT id, name, time_start_s, time_end_s FROM trials WHERE capture_id=?"
                                  " ORDER BY time_start_s", (self._capture_id,)).fetchall()
        rows = [r for r in rows if r["time_start_s"] is not None and r["time_end_s"] is not None]
        self.time.set_marks([(r["name"] or "trial", r["time_start_s"], r["time_end_s"]) for r in rows])
        self.time.set_choices([(f"{r['name'] or 'trial'} {r['time_start_s']:g}–{r['time_end_s']:g} s",
                                (r["time_start_s"], r["time_end_s"]), True) for r in rows])

    def _timing(self) -> tuple[str | None, str]:
        """(the timing the run uses, why there is none): the trial's timing, see ``trial_timing``."""
        try:
            config = trial_timing(self._conn, self._trial_id)
        except TimingChoiceRequired as error:
            return None, str(error)
        if config is None:
            return None, "This capture has no timing"
        self.settings.addRow(QLabel(f"Timing: {timing_name(self._conn, config)}"))
        return resolve_config_id(self._conn, config), ""

    def _add_timing_choice(self) -> None:
        """The one way out of runs on different timings: choose which timing the trial is on."""
        work = trial_work_timings(self._conn, self._trial_id)
        if len(work) < 2:
            return
        self.timing_choice, self.timing_button = QComboBox(), QPushButton("Use this timing")
        for config, runs in work.items():
            self.timing_choice.addItem(f"{timing_name(self._conn, config)}: {', '.join(runs)}", config)
        self.timing_button.clicked.connect(self._choose_timing)
        row = QHBoxLayout()
        row.addWidget(self.timing_choice, 1)
        row.addWidget(self.timing_button)
        self.settings.addRow(row)

    def _choose_timing(self) -> None:
        choose_trial_timing(self._conn, self._trial_id, self.timing_choice.currentData())
        self._sync_id, self._blocked = self._timing()
        self.timing_choice.hide()
        self.timing_button.hide()
        self._status("")
        self.run_button.setEnabled(not self._blocked)
        self.frames.use(self._sync_id)
        self._check_timer.start()

    def _status(self, text: str, error: bool = False) -> None:
        self.set_status(text, error)
        self.status.setToolTip("")

    def _timer(self, slot: Callable, delay: int = CHECK_DELAY_MS) -> QTimer:
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(delay)
        timer.timeout.connect(slot)
        return timer

    # --- the settings column -------------------------------------------------------------------

    def _build_settings(self, conn: sqlite3.Connection) -> None:
        self.add_group("Detection")
        self.edit = QComboBox()
        self.edit.addItem("All cameras", None)
        for label in self._cameras:
            self.edit.addItem(label, label)
        self.edit.currentIndexChanged.connect(self._edit_chosen)
        self.settings.addRow("Edit", self.edit)
        self.fields: dict[str, _Field] = {}
        for spec in FIELDS[:5]:
            self._add_field(spec)
        self.add_group("Background")
        self.background = QComboBox()
        for key, text, tip in BACKGROUNDS:
            self.background.addItem(text, key)
            self.background.setItemData(self.background.count() - 1, tip, Qt.ToolTipRole)
        self.background.setCurrentIndex(1)
        self.background.currentIndexChanged.connect(self._background_changed)
        self.settings.addRow("Background", self.background)
        for spec in FIELDS[5:7]:
            self._add_field(spec)
        self.mask = QComboBox()
        self.mask.addItem("none", None)
        for run in capture_segmentations(conn, self._capture_id):
            if run.identity == FrameIdentity.VIDEO_INDEX:
                self.mask.addItem(run.name or "Segmentation", run.run_id)
        self.mask.setToolTip("Samples for the background are taken only where no subject is masked.")
        self.mask.currentIndexChanged.connect(self._background_changed)
        self.settings.addRow("Mask", self.mask)
        self._add_field(FIELDS[7])
        self.add_group("Cameras")
        self.use = {}
        holder = QWidget()
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        for label in self._cameras:
            box = QCheckBox(label)
            box.setChecked(True)
            box.toggled.connect(self._cameras_toggled)
            column.addWidget(box)
            self.use[label] = box
        self.settings.addRow("Cameras", holder)
        self._attach_holder = QWidget()
        self._attach_column = QVBoxLayout(self._attach_holder)
        self._attach_column.setContentsMargins(0, 0, 0, 0)
        self.settings.addRow(self._attach_holder)
        self.replace: dict[str, QCheckBox] = {}
        self._attach_items: list[AttachItem] = []
        self._background_changed()

    def _add_field(self, spec: tuple) -> None:
        field = _Field(spec)
        field.box.setValue(DOT_DEFAULTS[spec[1]])
        field.changed.connect(lambda f=field: self._field_edited(f))
        field.reset.clicked.connect(lambda _=False, f=field: self._field_reset(f))
        self.fields[spec[1]] = field
        self.settings.addRow(spec[0], field)

    def current_camera(self) -> str | None:
        """The camera the settings column edits; None: all cameras."""
        return self.edit.currentData()

    def _value_for(self, camera: str | None, option: str) -> float:
        return self.own.get(camera, {}).get(option, self.values[option]) if camera else self.values[option]

    def _show_values(self) -> None:
        """Fill the fields for the camera being edited: its own value in bold with a reset where it has one."""
        camera = self.current_camera()
        for option, field in self.fields.items():
            own = camera is not None and option in self.own.get(camera, {})
            field.setEnabled(camera is None or field.per_camera)
            field.show_value(self._value_for(camera, option), own)
        for label, view in self.stage.views.items():
            view.override = bool(self.own.get(label))
            view.update()

    def _field_edited(self, field: _Field) -> None:
        camera, value = self.current_camera(), field.box.value()
        if camera is None:
            self.values[field.option] = value
        elif value == self.values[field.option]:
            self.own.get(camera, {}).pop(field.option, None)
        else:
            self.own.setdefault(camera, {})[field.option] = value
        self._show_values()
        self._changed(True)

    def _field_reset(self, field: _Field) -> None:
        self.own.get(self.current_camera(), {}).pop(field.option, None)
        self._show_values()
        self._changed(True)

    def _edit_chosen(self) -> None:
        camera = self.current_camera()
        if camera is not None:
            self.stage.set_focus(camera)
        self._show_values()

    def _focus_changed_here(self, camera: str) -> None:
        """The large camera was chosen on the stage: the settings column follows it when it edits a camera."""
        if self.current_camera() is not None and camera != self.current_camera():
            self.edit.setCurrentIndex(self.edit.findData(camera))
        self._update_legend()
        self._changed(False)

    def _background_changed(self) -> None:
        mode = self.background.currentData()
        for option, on in (("dot_blacklist_frac", mode == "blacklist"), ("dot_blacklist_radius_px", mode == "blacklist"),
                           ("dot_bg_sample_count", mode != "none"), ("dot_mask_margin_px", mode != "none")):
            self.fields[option].setEnabled(on)
        self.mask.setEnabled(mode != "none")
        self._changed(True)
        self._show_estimate()

    def _cameras_toggled(self) -> None:
        self.set_cameras(self.cameras())
        self._show_values()
        self._pictures = {}
        self._changed(True)
        self._show_estimate()

    def cameras(self) -> list[str]:
        """The cameras ticked, in label order."""
        return [label for label in self._cameras if self.use[label].isChecked()]

    def options(self) -> dict[str, object]:
        """The dot options of the run, as ``detect run --type dots`` takes them."""
        mode = self.background.currentData()
        out: dict[str, object] = {
            **{o: v for o, v in self.values.items()},
            "dot_background_mode": "blacklist" if mode == "blacklist" else "subtract",
            "dot_bg_subtract": mode == "subtract",
            "dot_mask_segmentation": self.mask.currentData() if mode != "none" else None,
        }
        cameras = set(self.cameras())
        for _label, option, *_rest in (f for f in FIELDS if f[3]):
            out[option + "_by_camera"] = tuple(
                f"{camera}={self.own[camera][option]:g}" for camera in self._cameras
                if camera in cameras and option in self.own.get(camera, {}))
        return out

    # --- the live check ------------------------------------------------------------------------

    def _start_worker(self) -> None:
        if self._worker is not None or self._sync_id is None or not self.cameras():
            return
        start, end = self.time.range
        self._worker = DotCheckWorker(self._session_path, self._capture_id, self._sync_id, start, end,
                                      self.cameras(), self.options())
        self._worker.picture.connect(self._on_picture)
        self._worker.verdict.connect(self._on_verdict)
        self._worker.failed.connect(self._on_failed)
        self._worker.busy.connect(self._on_busy)
        self._worker.working.connect(self._on_working)
        self._worker.start()

    def _changed(self, settings: bool) -> None:
        """A setting, the range or the playhead changed: the pictures are stale until the check after a pause."""
        self._reconfigure = self._reconfigure or settings
        self._ended_line = False
        for view in self.stage.views.values():
            view.dimmed = view.image is not None
            view.set_busy("Checking…" if view.image is not None else "Loading frame…")
        self._check_timer.start()
        self.frames.show(self.time.playhead, self._order())
        if settings:
            self._show_estimate()
            self._refresh_attach()

    def _order(self) -> list[str]:
        """The cameras to check, the large one first."""
        cameras = self.cameras()
        return sorted(cameras, key=lambda c: c != self.stage.focus)

    def _check_now(self) -> None:
        if self._worker is None or self._running() or not self.cameras():
            return
        start, end = self.time.range
        if end <= start:
            return
        if self._reconfigure:
            self._reconfigure = False
            self._worker.configure(start, end, self.cameras(), self.options())
        self._generation += 1
        self._worker.check(self.time.playhead, self._order(), self._generation)

    def _on_plain(self, label: str, frame: int, image) -> None:
        """The plain picture of a frame, from the frame service, until the check of that frame arrives. A check
        already shown for the same frame stays."""
        view = self.stage.views.get(label)
        held = self._pictures.get(label)
        if view is None or (held is not None and held["frame"] == frame):
            return
        self._pictures.pop(label, None)
        view.overlay = None
        view.dimmed = True
        view.set_busy("Checking…")
        self.stage.set_image(label, image, False)

    def _on_plain_failed(self, _label: str, message: str) -> None:
        self.say(message.splitlines()[0][:120])

    def _on_picture(self, result: dict) -> None:
        if result["generation"] < self._generation:
            return
        label = result["label"]
        if label not in self.stage.views:
            return
        self._pictures[label] = result
        view = self.stage.views[label]
        view.set_busy("" if result["background"] else NO_BACKGROUND)
        view.overlay = lambda p, to_widget, label=label, view=view: self._draw_blobs(p, to_widget, label, view)
        self.stage.set_image(label, result["image"], False)
        if label == self.stage.focus:
            self._update_legend()

    def _scale(self, label: str) -> float:
        """Frame pixels per pixel of the picture shown (the picture is narrower than a 4K frame)."""
        result = self._pictures[label]
        return result["size"][0] / result["image"].width()

    def _draw_blobs(self, p: QPainter, to_widget: Callable, label: str, view) -> None:
        result, k, hidden = self._pictures[label], self._scale(label), self.legend.hidden
        radius = 5 if view.thumbnail else 10
        p.setBrush(Qt.NoBrush)
        for name, reason, colour in CLASSES:
            if name in hidden:
                continue
            if reason is None:
                points, style = [(x, y) for x, y, _a in result["accepted"]], Qt.SolidLine
            else:
                points, style = [(x, y) for x, y, why, _v in result["rejected"] if why == reason], Qt.DashLine
            p.setPen(QPen(QColor(colour), 2, style))
            for x, y in points:
                p.drawEllipse(to_widget(x / k, y / k), radius, radius)

    def _legend_classes(self, counts: dict[str, int]) -> list[tuple[str, str, int]]:
        return [(name, colour, counts.get(name, 0)) for name, _reason, colour in CLASSES]

    def _update_legend(self) -> None:
        """Counts of the large camera's frame."""
        result = self._pictures.get(self.stage.focus)
        counts = {}
        if result is not None:
            counts["dots"] = len(result["accepted"])
            for name, reason, _c in CLASSES[1:]:
                counts[name] = sum(1 for _x, _y, why, _v in result["rejected"] if why == reason)
        self.legend.set_classes(self._legend_classes(counts))

    def _redraw(self) -> None:
        for view in self.stage.views.values():
            view.update()

    def _on_busy(self, text: str) -> None:
        if not self._running() and not self._ended_line:
            self._show_ready(text)

    def _on_failed(self, message: str) -> None:
        self._status(f"Cannot check: {message.splitlines()[0][:50]}", error=True)
        self.status.setToolTip(message)

    # --- why not detected ----------------------------------------------------------------------

    def _on_working(self, label: str, what: str, share: float) -> None:
        """What the worker does for a camera, over its picture: the frame, the detection, the background."""
        if not label:
            for view in self.stage.views.values():
                if view.busy_text != NO_BACKGROUND:
                    view.set_busy("")
                    view.dimmed = False
            return
        view = self.stage.views.get(label)
        if view is None:
            return
        view.dimmed = view.dimmed or what == "background"
        view.set_busy({"frame": "Loading frame…", "check": "Checking…",
                       "file": f"Checking video file {100 * share:.0f} %",
                       "background": "Background" + (f" {100 * share:.0f} %" if share >= 0 else "…")}[what])

    def _on_query(self, camera: str, x: float, y: float, radius: float) -> None:
        """The pointer moved: the answer shown goes away, and the detector is asked once the pointer rests."""
        QToolTip.hideText()
        self._hover_seq += 1
        if camera in self._pictures:
            self._hover = (camera, x, y, radius)
            self._hover_timer.start()

    def _ask_hover(self) -> None:
        if self._hover is None or self._worker is None:
            return
        camera, x, y, radius = self._hover
        picture = self._pictures.get(camera)
        if picture is None:
            return
        k = self._scale(camera)
        self._hover_asked = self._hover_seq
        self._worker.why(camera, picture["frame"], (x * k, y * k), radius=radius * k)

    def _on_verdict(self, result: dict) -> None:
        line, details = result["why"]
        self.say(line)
        self.why.setToolTip(details)
        if self._hover_asked == self._hover_seq and self.stage.underMouse():
            QToolTip.showText(QCursor.pos(), line, self.stage)

    # --- estimate and where the dots go --------------------------------------------------------

    def _estimate_text(self) -> str:
        cameras = self.cameras()
        start, end = self.time.range
        if not cameras or end <= start:
            return ""
        seconds = estimated_seconds(self._conn, self._capture_id, cameras, start, end,
                                    self.background.currentData() != "none", stored_speeds())
        return estimate_text(seconds)

    def _why_not(self) -> str:
        """Why Run is off and what to do, or an empty text."""
        start, end = self.time.range
        if not self.cameras():
            return "No camera is selected."
        if end <= start:
            return "The range ends before it starts. Drag its handles or type the times."
        return ""

    def _show_ready(self, busy: str = "") -> None:
        """The status line of an idle window: what the checker is doing, else why Run is off (red), else Ready
        with the time the run takes."""
        reason = self._why_not()
        self.run_button.setEnabled(not reason and not self._blocked)
        if reason:
            self._status(reason, error=True)
            return
        estimate = self._estimate_text()
        self._status(busy or (f"Ready · {estimate}" if estimate else "Ready"))

    def _show_estimate(self) -> None:
        if not self._running() and not self._blocked and not self._ended_line:
            self._show_ready()

    def _refresh_attach(self) -> None:
        """The line before Run that says where the dots go, for the range and the timing."""
        if self._sync_id is None or self._running():
            return
        start, end = self.time.range
        keep = {s for s, box in self.replace.items() if box.isChecked()}
        while self._attach_column.count():
            item = self._attach_column.takeAt(0)
            if (widget := item.widget()) is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        self.replace = {}
        self._attach_items = attach_plan(self._conn, self._capture_id, self._sync_id, start, end)
        for item in self._attach_items or [None]:
            row, holder = QHBoxLayout(), QWidget()
            row.setContentsMargins(0, 0, 0, 0)
            line = QLabel(attach_line(item))
            line.setWordWrap(True)
            row.addWidget(line, 1)
            if item is not None and item.state == "has_dots":
                box = QCheckBox("replace")
                box.setChecked(item.sequence in keep)
                self.replace[item.sequence] = box
                row.addWidget(box)
            holder.setLayout(row)
            self._attach_column.addWidget(holder)

    # --- the run -------------------------------------------------------------------------------

    def _running(self) -> bool:
        return self._job is not None and self._job.isRunning()

    def _run_or_stop(self) -> None:
        if self._running():
            self._job.cancel()
            self.run_button.setEnabled(False)
            self._status("Stopping…")
            return
        cameras, (start, end) = self.cameras(), self.time.range
        if self._why_not():
            self._show_ready()
            return
        self._check_timer.stop()
        self._t0, self._first_frame, self._frames = time.monotonic(), None, {}
        self._uses_background = self.background.currentData() != "none"
        self._done_text = ""
        self.side.setEnabled(False)
        self.run_button.setText("Stop")
        self._status("")
        for view in self.stage.views.values():
            view.progress = 0.0
        replace = frozenset(s for s, box in self.replace.items() if box.isChecked())
        self._run_attach = list(self._attach_items or [])
        self._job = DotRunJob(self._session_path, self._capture_id, self._sync_id, start, end, cameras,
                              self.options(), trial_id=self._trial_id, attach=self._attach_items, replace=replace)
        self._job.camera_frames.connect(self._on_frames)
        self._job.preparing.connect(lambda _label, _text: self._on_preparing())
        self._job.attached.connect(self._on_attached)
        self._job.stopped.connect(self._on_stopped)
        self._job.finished.connect(self._on_finished)
        self._job.error.connect(self._on_error)
        self.progress.start()
        self._job.start()

    def _on_preparing(self) -> None:
        self.progress.set_done(self._share(), f"preparing backgrounds {len(self._frames)}/{len(self.cameras())}")

    def _share(self) -> float:
        cameras = max(len(self.cameras()), 1)
        return sum(d / max(t, 1) for d, t in self._frames.values()) / cameras

    def _on_frames(self, label: str, done: int, total: int) -> None:
        if self._first_frame is None:
            self._first_frame = time.monotonic()
        self._frames[label] = (done, total)
        if label in self.stage.views:
            self.stage.views[label].progress = done / max(total, 1)
            self.stage.views[label].update()
        self.progress.set_done(self._share(), f"preparing backgrounds {len(self._frames)}/{len(self.cameras())}")

    def _on_attached(self, text: str) -> None:
        self._done_text, _, reasons = text.partition("\n")
        self._reasons = reasons

    def _after_run(self) -> None:
        self.progress.stop()
        self.side.setEnabled(True)
        self.run_button.setText("Run")
        self.run_button.setEnabled(not self._blocked)
        for view in self.stage.views.values():
            view.progress = None
            view.update()
        self._job = None

    def _on_finished(self, run_id: str) -> None:
        self._remember_speed()
        self._after_run()
        self._status(self._done_text or "Done")
        self.status.setToolTip(getattr(self, "_reasons", ""))
        self._refresh_attach()
        self._ended_line = True
        self.run_finished.emit(run_id)
        self._offer_carry(run_id)
        self._check_timer.start()

    def _offer_carry(self, run_id: str) -> None:
        """Where an earlier reviewed run overlaps the new one, the carry panel takes the place of the run bar."""
        try:
            earlier = earlier_runs(self._conn, self._trial_id, run_id)
        except (ValueError, KeyError, sqlite3.Error):
            return
        if not earlier:
            try:
                note = uncarried_review(self._conn, self._trial_id, run_id)
            except (ValueError, KeyError, TypeError, sqlite3.Error):
                return
            if note:
                self._status(note)
            self._propose(run_id)
            return
        self._carry_run = run_id
        panel = self._carry_panel = CarryPanel(self._session_path, self._trial_id, run_id, earlier,
                                               openable=lambda: self._has_proposals(run_id))
        panel.finished.connect(self._end_carry)
        panel.working.connect(self._carry_working)
        panel.store_failed.connect(self._carry_failed)
        panel.show_tracklet.connect(lambda cam, tid, frame: self._show_tracklet(run_id, cam, tid, frame))
        dialog = self._carry_dialog = QDialog(self)
        dialog.setWindowTitle(CARRY_QUESTION)
        dialog.setMinimumWidth(480)
        QVBoxLayout(dialog).addWidget(panel)
        dialog.rejected.connect(lambda: self._end_carry(""))      # closing the dialog is Skip
        dialog.show()

    def _carry_working(self, text: str) -> None:
        """Keep was pressed: the dialog goes away and the main window shows the work."""
        if self._carry_dialog is not None:
            self._carry_dialog.hide()
        self._status(text)
        self.progress.start()

    def _carry_failed(self, text: str) -> None:
        self.progress.stop()
        self._status(text, error=True)
        if self._carry_dialog is not None:
            self._carry_dialog.show()

    def _end_carry(self, text: str) -> None:
        self.progress.stop()
        dialog, self._carry_dialog = self._carry_dialog, None
        if dialog is not None:
            dialog.hide()
            dialog.deleteLater()
        self._carry_panel = None
        if text:                        # Keep stored the decisions; Skip and closing say nothing
            self._status(text)
            if self._carry_run is not None:
                self._propose(self._carry_run)

    def _has_proposals(self, run_id: str) -> bool:
        return self._conn.execute("SELECT 1 FROM dot_assignment_proposals WHERE detection_run_id = ? LIMIT 1",
                                  (run_id,)).fetchone() is not None

    def _propose(self, run_id: str) -> None:
        """Make the run's dot proposals on a worker, as "Make dot proposals" does, for the subjects of the sequences
        the run's dots were to go to; the status line shows the work. Nothing where those subjects have no placement
        set or tracking run over the dots."""
        from app.ui.dot_view import _proposal_jobs, proposal_inputs
        from app.ui.marker_windows import JobThread
        from posetrak.db.manage_subject import subject_id_for_sequence
        from posetrak.markers.proposals import propose_from_sets

        if not self.auto_propose or self._propose_job is not None:
            return
        subjects = {subject_id_for_sequence(self._conn, item.sequence) for item in self._run_attach} - {None}
        if not subjects:
            return
        try:
            inputs, why = proposal_inputs(self._conn, self._capture_id, run_id, subjects)
        except (ValueError, KeyError, sqlite3.Error) as error:
            inputs, why = None, str(error)
        before = self.status.text()
        if inputs is None:
            if why:
                self._status(f"{before} · no dot proposals made: {why}" if before else f"No dot proposals made: {why}")
            return

        fine_timing = self._fine_timing

        def job(conn, _progress, cancelled):
            fine_timing.of_dots(conn, inputs["detection_run"], inputs["t0"], inputs["t1"], cancelled)
            return len(propose_from_sets(conn, inputs["set_ids"], inputs["detection_run"], inputs["pose_runs"],
                                         inputs["t0"], inputs["t1"])[1])

        self._propose_job = thread = JobThread(Path(self._session_path), job)
        _proposal_jobs.add(thread)
        thread.finished.connect(lambda: _proposal_jobs.discard(thread))
        self._propose_for = (run_id, before)
        thread.done.connect(self._proposed)
        thread.failed.connect(self._propose_failed)
        self._status(f"{before} · making dot proposals…" if before else "Making dot proposals…")
        self.progress.start()
        thread.start()

    def _show_fine_timing(self, text: str, _share: float) -> None:
        if self._propose_job is not None:
            before = self._propose_for[1]
            text = text or "making dot proposals…"
            self._status(f"{before} · {text}" if before else text[0].upper() + text[1:])

    def _proposed(self, n: int) -> None:
        run_id, before = self._propose_for
        self._propose_job = None
        self.progress.stop()
        self._status(f"{before} · {n} dot proposals made" if before else f"{n} dot proposals made")
        self.proposals_made.emit(run_id)

    def _propose_failed(self, message: str) -> None:
        before = self._propose_for[1]
        self._propose_job = None
        self.progress.stop()
        self._status(f"No dot proposals made: {message}", error=True)
        self.status.setToolTip(before)

    def _show_tracklet(self, run_id: str, camera_id: str, tracklet_id: int, frame: int) -> None:
        """Open the dot view of the new run at a tracklet."""
        from app.ui.dot_view import DotView, data_for, warm_clock

        try:
            if self._dot_view is None:
                data = data_for(self._conn, self._trial_id, run_id)
                warm_clock(data)
                self._dot_view = DotView(data)
            data = self._dot_view.data
            t = data.tracklets[camera_id][tracklet_id]
        except (ValueError, KeyError, OSError, sqlite3.Error) as error:
            self._carry_panel.counts.setText(f"The dot view cannot be opened: {error}")
            return
        self._dot_view.show()
        self._dot_view.raise_()
        self._dot_view.go_to(t, (t.first_frame, t.last_frame), frame)

    def _remember_speed(self) -> None:
        if self._first_frame is None:
            return
        now = time.monotonic()
        store_speeds(measured_speeds(
            stored_speeds(), wall_s=now - self._t0, prepare_s=self._first_frame - self._t0,
            frames=sum(t for _d, t in self._frames.values()), cameras=len(self._frames),
            uses_background=self._uses_background))

    def _on_stopped(self, _run_id: str) -> None:
        self._after_run()
        self._status("Stopped · nothing was added")
        self._ended_line = True
        self._check_timer.start()

    def _on_error(self, message: str) -> None:
        self._after_run()
        self._status(f"Failed: {message.splitlines()[0][:50]}", error=True)
        self.status.setToolTip(message)

    def closeEvent(self, e) -> None:
        if self._running():
            self._job.cancel()          # the thread must finish before the window goes
            e.ignore()
            return
        if self._propose_job is not None:
            self._propose_job.cancel()  # nobody waits for the fine timing now; proposals being made are finished
        self.frames.close()
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        if self._dot_view is not None:
            self._dot_view.shutdown()
            self._dot_view.close()
        super().closeEvent(e)


def open_dot_detection(conn: sqlite3.Connection, session_path: str | Path, trial_id: str, parent: QWidget | None = None,
                       time_range: tuple[float, float] | None = None, playhead: float | None = None,
                       camera: str | None = None) -> DotDetectionWindow:
    """Open the window on a trial: on the trial's range, or on the range, playhead and camera of the dot view."""
    window = DotDetectionWindow(conn, session_path, trial_id, parent)
    t0, t1 = time_range or (None, None)
    window.open_with(t0, t1, playhead, camera)
    return window
