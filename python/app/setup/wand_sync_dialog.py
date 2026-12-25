# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Find the timing of a capture from its beacon or wand.

The page of the window says what is used, how far each camera is and what came of it; files, settings and
numbers are behind "Details". The dialog builds the inputs of the wand analysis service from the session
database and a wand target file, and runs the service as a background job on its
own database connection. The service stores a candidate configuration, which becomes
the capture's timing if it needs no decision and no person has chosen another one.
"""

import datetime
from html import escape
from pathlib import Path
import re
import sqlite3

import psutil
from PySide6.QtCore import QElapsedTimer, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QMenu, QProgressBar, QScrollArea, QSpinBox, QTableWidgetItem, QVBoxLayout, QWidget,
)

from app.setup.job_runner import BackgroundJob, confirm_stop_and_close
from app.setup.solutions_dialog import SolutionsDialog, SupportView, _button, _label, _table, camera_names
from app.setup.video_hash import HashStatus, VideoHashRow, hash_text, video_hasher
from app.ui.capture_steps import set_primary
from app.ui.content_panels import _CollapsibleBox
from posetrak.analysis import wand_demonstrator, whole_fallback
from posetrak.analysis.wand_demonstrator import check_windows
from posetrak.analysis.wand_capture import MEMORY_SHARE, worker_memory_bytes, workers_for_memory
from posetrak.analysis.wand_first_pass import first_pass_dir
from posetrak.analysis import wand_targets
from posetrak.data.wand import TARGET_PATH
from posetrak.db.capture_status import TimingKind, timing_status
from posetrak.db.manual_sync import dealt_with
from posetrak.db.wand_analysis import (
    list_wand_videos, select_ready_timing, selected_wand_config_id, timing_request, wand_qualification,
)
from posetrak.sync.qualification_text import (
    LEFT_OUT_WORD, MANUAL_WORD, aside_words, camera_problem, explain, level_lines, problem_words, state_word,
)

_WORKERS = 3  # camera files decoded at once when memory allows; the service default
# Analysis time of one camera file as a multiple of its duration.
_REAL_TIME_FACTOR = (2.5, 4)
_QUICK_S = (20, 60)  # time to read a few stretches of a camera file, whatever its length
_COLUMNS = ("Camera", "Progress", "File", "Frames", "Duration", "Size", "Mode check", "Problem")
_PROGRESS = _COLUMNS.index("Progress")
_STAGES = {
    "authenticate": "Checking the source files (the file being hashed is finished before "
                    "a cancel takes effect)…",
    "reuse_analysis": "Using the stored analysis of the same inputs…",
    "decode": "Decoding the videos…",
    "clock_validation": "Validating the clocks…",
    "qualify": "Qualifying…",
    "store": "Storing (the source files are hashed again)…",
    "complete": "Done.",
}
_MARKS = {"ok": "✓", "warn": "⚠"}
# Text colours that can be read on a light and on a dark window.
_TONES = {False: {"ok": "#17692f", "warn": "#8a5300"}, True: {"ok": "#6fce8c", "warn": "#f0b052"}}


def estimated_minutes(durations_s, workers=_WORKERS, quick=0):
    """(low, high) wall time, in minutes, of reading files of these durations whole and *quick* others quickly."""
    works = ([factor * d for d in durations_s] + [each] * quick for factor, each in zip(_REAL_TIME_FACTOR, _QUICK_S))
    return tuple(max(max(work), sum(work) / workers) / 60 for work in works)


def _available_memory():
    """Bytes of memory free for a new job now."""
    return psutil.virtual_memory().available


def _sizes(videos):
    return [(v.camera_model["width"], v.camera_model["height"]) for v in videos]


def _skipped_text(note):
    return f"Earlier analysis {note['sync_config_id']} not compared: {note['reason']}"


def _target_name(session_path, target):
    """(what it is, its name, when it was surveyed) of a target, as the window shows them; the last may be ""."""
    about = wand_targets.describe_target(session_path, target)
    day = about["surveyed"] and datetime.datetime.fromisoformat(about["surveyed"])
    # The date in an id is shown as such.
    name = re.sub(r"-\d{8}(-\d{6})?(?=-|$)", "", str(about["id"] or "unknown"))
    return ("beacon" if about["beacon"] else "wand", "T-wand" if name.startswith("t-wand") else name,
            f"surveyed {day.day} {day:%b %Y}" if day and about["beacon"] else "")


class _CameraRow:
    """The widgets of one video in the list of cameras: a tick before the start, a bar while it is read."""

    def __init__(self, grid, name):
        self.tick = QCheckBox(name.replace("&", "&&"))
        self.name = QLabel(f"<b>{escape(name)}</b>")
        self.text = _label()
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(10)
        row = grid.rowCount()
        for widget, column in ((self.tick, 0), (self.name, 0), (self.text, 1), (self.bar, 2)):
            grid.addWidget(widget, row, column)

    def remove(self):
        for widget in (self.tick, self.name, self.text, self.bar):
            widget.hide()
            widget.deleteLater()


class _AnalysisJob(BackgroundJob):
    event = Signal(object)  # one progress event of the service

    def __init__(self, session_path, capture_id, inputs, output, workers, parent=None):
        super().__init__(parent)
        self._workers = workers
        self._session_path = session_path
        self._capture_id = capture_id
        self._inputs = inputs
        self.output = output

    def run(self):
        request, sources = self._inputs
        # The user opened this session and asked for the write.
        with wand_demonstrator.connect(self._session_path) as conn:
            result = whole_fallback.analyze(
                conn, self._capture_id, request=request, sources=sources,
                output=self.output, workers=self._workers,
                cancelled=self.isInterruptionRequested, progress=self.event.emit,
                first_pass_dir=first_pass_dir(self._session_path))
            key = result["sync_config_id"]
            try:
                select_ready_timing(conn, self._capture_id, key, wand_qualification(conn, key).bundle,
                                    selected_by="daemon")
            except (ValueError, OSError, sqlite3.Error) as error:  # the timing is stored all the same
                result["selection_error"] = str(error)
            result["selected_sync_config_id"] = selected_wand_config_id(conn, self._capture_id)
        self.finished.emit(result)


class _TagSearchJob(BackgroundJob):
    """Search a few frames of each video for ArUco tags, to choose the target by them."""

    def __init__(self, paths, dictionaries, parent=None):
        super().__init__(parent)
        self._paths, self._dictionaries = paths, dictionaries

    def run(self):
        self.finished.emit(wand_targets.capture_tag_ids(self._paths, self._dictionaries))


class CreateWandSyncDialog(QDialog):
    def __init__(self, conn, session_path, capture_id, camera_labels, parent=None):
        """*camera_labels* maps capture_videos.id to the camera's display label."""
        super().__init__(parent)
        self.setWindowTitle("Timing")
        self.resize(720, 480)
        self._conn = conn
        self._session_path = Path(session_path)
        self._capture_id = capture_id
        self._labels = camera_labels
        self._videos = list_wand_videos(conn, capture_id)
        self._dealt = dealt_with(conn, capture_id)  # camera id -> "manual sync" or "left out"
        self._target = None  # (target, options) of the chosen file
        self._static = False  # the chosen target stays still: cameras need their mode's readout
        self._job = None
        self._tag_search = None  # the running search for tags that chooses the target
        self._plan, self._plan_of = {}, None  # how each video will be timed (readings), and for which inputs
        self._cancelled = False  # a cancel was requested for the running job
        self._close_requested = False
        self._first_pass = {}  # table row -> what happens to its first pass
        self._decoding = set()  # table rows whose decoder reported its frame count
        self._reused_analysis = False
        self._phase = "choose"  # then "run" while an analysis runs and "done" when it has a result
        self._rows = {}  # video id -> its _CameraRow
        self._problems = {}  # video id -> why it cannot be read, in a few words; "" when it can
        self._read = {}  # video id -> (passes over the video done, percent of the present one, passes in all)
        self._running = ()  # ids of the videos of the last analysis
        self._outcome = {}  # video id -> (words, tone) of the last result
        self._estimate = ""  # how long the chosen videos take

        page = QWidget()
        layout = QVBoxLayout(page)
        self.headline = _label()
        font = self.headline.font()
        font.setPointSize(font.pointSize() + 3)
        self.headline.setFont(font)
        layout.addWidget(self.headline)
        row = QHBoxLayout()
        self.using_label = QLabel()
        row.addWidget(self.using_label)
        self.change_button = _button("Change…", lambda: None)
        menu = QMenu(self.change_button)
        menu.aboutToShow.connect(self._fill_change_menu)
        self.change_button.setMenu(menu)
        row.addWidget(self.change_button)
        row.addStretch()
        layout.addLayout(row)
        self.unseen_label = _label()
        self.unseen_label.hide()
        layout.addWidget(self.unseen_label)
        cameras = QFrame()
        cameras.setObjectName("cameras")
        cameras.setStyleSheet("QFrame#cameras { background: palette(base); border: 1px solid palette(mid); "
                              "border-radius: 5px; }")
        self._grid = QGridLayout(cameras)
        self._grid.setHorizontalSpacing(16)
        layout.addWidget(cameras)
        self._page_check = QVBoxLayout()  # holds the file check when it needs the user
        layout.addLayout(self._page_check)
        self.message_label = _label()
        layout.addWidget(self.message_label)
        row = QHBoxLayout()
        self.note_label = _label()
        row.addWidget(self.note_label, 1)
        self.again_button = _button("Time again…", self._choose_again)
        self.start_button = _button("Start", self._start)
        self.cancel_button = _button("Stop", self._cancel)
        self.select_button = _button("Use this timing…", self._select_result)
        set_primary(self.start_button, True)
        set_primary(self.select_button, True)
        self.select_button.hide()
        for button in (self.again_button, self.start_button, self.cancel_button, self.select_button):
            row.addWidget(button)
        layout.addLayout(row)

        self.details = _CollapsibleBox("Details", expanded=False)
        layout.addWidget(self.details)
        form = QFormLayout()
        self.details.inner_layout().addLayout(form)
        row = QHBoxLayout()
        self.target_edit = QLineEdit()
        self.target_edit.setPlaceholderText("beacon, wand or decode request (.json)")
        self.target_edit.editingFinished.connect(self._load_target)
        row.addWidget(self.target_edit, 1)
        self.browse_button = _button("Browse…", self._browse_target)
        row.addWidget(self.browse_button)
        form.addRow("Beacon or wand file", row)
        self.choice_label = _label()
        form.addRow("", self.choice_label)
        self.target_label = _label()
        form.addRow("", self.target_label)
        self.video_table = _table(list(_COLUMNS))
        self.video_table.setFixedHeight(150)
        form.addRow("Files", self.video_table)
        self._details_check = QVBoxLayout()
        form.addRow("", self._details_check)
        self.hash_row = VideoHashRow(conn, capture_id, camera_labels, parent=page)
        self.windows_spin = QSpinBox()
        self.windows_spin.setRange(0, 200)
        self.windows_spin.setFixedWidth(150)  # its size hint does not follow the text for 0
        self.windows_spin.setToolTip(
            "Stretches of 6 s held out to compare the cameras' clocks. Automatic follows the "
            "length of the videos. Raise it when the result says the cameras do not share "
            "enough check footage; more windows take more time and memory.")
        self.windows_spin.valueChanged.connect(lambda _: self._update())
        form.addRow("Check windows per camera", self.windows_spin)
        self.whole_check = QCheckBox("Read whole videos")
        self.whole_check.setToolTip("Every frame of each ticked camera, instead of a few stretches of those without timing.")
        self.whole_check.toggled.connect(self._update)
        form.addRow("", self.whole_check)
        self.output_edit = QLineEdit()
        form.addRow("Results are kept in", self.output_edit)
        self.work_label = _label()
        form.addRow("Work", self.work_label)
        self.status = _label()
        form.addRow("Last run", self.status)
        for label in (self.choice_label, self.target_label, self.work_label, self.status):
            label.setMinimumWidth(480)  # the form keeps room for the lines of a wrapped text at its least width
        self.support = SupportView(conn, camera_labels)
        self.support.hide()
        self.details.inner_layout().addWidget(self.support)
        layout.addStretch()
        self._new_output()
        self._fill_videos()
        self._show_state()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        outer = QVBoxLayout(self)
        outer.addWidget(scroll)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

        self._clock = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._show_elapsed)
        video_hasher().changed.connect(self._refresh_videos)
        self._choose_target()

    # -- inputs ----------------------------------------------------------

    def _choose_target(self):
        """Fill in the bundled T-wand target, then, when the session stores surveyed beacon
        targets, search the videos for tags and fill in the beacon whose tags are seen."""
        self.target_edit.setText(str(TARGET_PATH))
        self._load_target()
        stored = wand_targets.stored_targets(self._session_path)
        self._own_request = timing_request(self._conn, self._capture_id)
        if not stored and self._own_request:
            choice = wand_targets.choose_target(self._session_path, (), self._own_request)
            self.target_edit.setText(str(choice.path))
            self._load_target()
            self.choice_label.setText(f"Target: {choice.reason}.")
            return
        if not stored:
            self.choice_label.setText(
                "Target: the bundled T-wand (the session has no surveyed beacon target).")
            return
        self.using_label.setText("Looking for the beacon in the videos…")
        self.choice_label.setText("Looking for the markers of the session's surveyed beacon "
                                  "targets in the capture…")
        self._tag_search = _TagSearchJob(
            [v.path for v in self._videos], {t.get("dictionary") for _, t in stored}, self)
        self._tag_search.finished.connect(self._on_tags_found)
        self._tag_search.error.connect(self._on_tag_search_failed)
        self._tag_search.start()
        self._update()

    def _end_tag_search(self):
        """Forget the finished search; False when the dialog has stopped waiting for it."""
        if self._tag_search is None:
            return False
        self._tag_search.wait()
        self._tag_search = None
        self._load_target()
        return True

    def _on_tags_found(self, seen):
        if not self._end_tag_search():
            return
        choice = wand_targets.choose_target(self._session_path, seen, self._own_request)
        if self.target_edit.text().strip() == str(TARGET_PATH):  # not changed meanwhile
            self.target_edit.setText(str(choice.path))
            self._load_target()
            self.choice_label.setText(f"Target chosen from the markers seen in the capture: "
                                      f"{choice.reason}.")
        else:
            self.choice_label.setText(f"Tags seen in the capture suggest the {choice.reason}; "
                                      "the target you entered is kept.")
        target = self._target and self._target[0]
        if target and not {m.get("id") for m in target.get("markers", [])} & set(seen):
            self._show_unseen("None of its markers were seen in a few pictures of the videos.")

    def _on_tag_search_failed(self, message):
        if not self._end_tag_search():
            return
        self.choice_label.setText(f"Tag search failed ({message}); the bundled T-wand target "
                                  "is filled in.")
        self._show_unseen("The videos could not be searched for a beacon.")

    def _show_unseen(self, text):
        self.unseen_label.setText(self._marked("warn", text) if text else "")
        self.unseen_label.setVisible(bool(text))

    def _fill_change_menu(self):
        """Offer the session's beacons, the wand that comes with the application, and a file."""
        menu = self.change_button.menu()
        menu.clear()
        known = [*wand_targets.stored_targets(self._session_path),
                 (TARGET_PATH, wand_demonstrator.read_target(TARGET_PATH)[0])]
        for path, target in known:
            text = " ".join(filter(None, _target_name(self._session_path, target)))
            menu.addAction(text.replace("&", "&&")).triggered.connect(
                lambda _checked=False, path=path: self._use_target(path))
        menu.addAction("From a file…").triggered.connect(self._browse_target)

    def _use_target(self, path):
        self.target_edit.setText(str(path))
        self.choice_label.setText("Chosen manually.")
        self._show_unseen("")
        self._load_target()

    def _marked(self, tone, text=""):
        """The mark of a tone, and *text* in its colour, as rich text; the plain text without a tone."""
        dark = self.palette().window().color().lightness() < 128
        colour = _TONES[dark].get(tone)
        return f"<span style='color:{colour}'>{_MARKS[tone]} {escape(text)}</span>" if colour else escape(text)

    def _show_headline(self, text, tone=""):
        self.headline.setText(self._marked(tone) + escape(text))

    def _show_timed(self, levels):
        """The headline of a timing that can be used, green only when no camera with a video is left to deal with:
        each is timed, has a manual sync or is left out."""
        cameras = {v.camera_id: self._labels.get(v.video_id, v.camera_id) for v in self._videos}
        rest = [c for c in cameras if levels.get(c, "none") == "none"]
        timed, dealt = len(cameras) - len(rest), [self._dealt.get(c) for c in rest]
        aside = aside_words(dealt.count(MANUAL_WORD),
                            [cameras[c] for c, word in zip(rest, dealt) if word == LEFT_OUT_WORD])
        if None in dealt:
            self._show_headline(f"{timed} of {len(cameras)} cameras timed{aside}", "warn")
        else:
            self._show_headline(f"Ready · {timed} of {len(cameras)} cameras{aside}", "ok")

    def _show_state(self):
        """The headline before a run: the timing that the capture has."""
        status = timing_status(self._conn, self._capture_id)
        try:
            record = wand_qualification(self._conn, status.config_id) if status.kind is TimingKind.WAND else None
        except ValueError:
            record = None
        if record and status.selected and record.camera_levels:
            self._show_timed(record.camera_levels)
        else:
            self._show_headline({TimingKind.NONE: "Not timed yet", TimingKind.MANUAL: "Manual sync"}.get(
                status.kind, status.words or "The timing cannot be read"))

    def _fill_videos(self):
        self.video_table.setRowCount(len(self._videos))
        for key in self._rows.keys() - {v.video_id for v in self._videos}:
            self._rows.pop(key).remove()
        names = {v.video_id: self._labels.get(v.video_id, v.camera_id) for v in self._videos}
        for key in sorted(names.keys() - self._rows.keys(), key=names.get):
            self._rows[key] = _CameraRow(self._grid, names[key])
            self._rows[key].tick.toggled.connect(self._update)
        for r, video in enumerate(self._videos):
            path, key = Path(video.path), video.video_id
            problems = wand_demonstrator.source_problems(video, self._static)
            if not video.sha256:
                at = problems.index(wand_demonstrator.NO_HASH)
                problems[at] = hash_text(video_hasher().state(self._conn, key))
            duration = video.duration_s
            cells = (
                names[key],
                "",
                path.name,
                str(video.last_frame - video.first_frame + 1),
                "unknown" if duration is None else f"{duration:.1f} s",
                f"{path.stat().st_size / 1e9:.2f} GB" if path.is_file() else "unknown",
                video.verify_status or "unknown",
                "; ".join(filter(None, [*problems, wand_demonstrator.source_note(video)])),
            )
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(video.path if _COLUMNS[c] == "File" else text)
                self.video_table.setItem(r, c, item)
            tick = self._rows[key].tick
            tick.blockSignals(True)
            if problems or self._problems.get(key, "new"):  # else the user's tick stays
                tick.setChecked(not problems and self._dealt.get(video.camera_id) != LEFT_OUT_WORD)
            tick.setEnabled(not problems)
            tick.blockSignals(False)
            self._problems[key] = "; ".join(
                "no readout for its mode" if p == wand_demonstrator.no_readout_text(video) else p for p in problems)
            self._rows[key].text.setToolTip("; ".join(problems))
        self._show_rows()

    def _show_rows(self):
        """Every camera as it is now: its length or problem, how far it is read, or what came of it."""
        running = self._phase == "run"
        self._grid.setColumnStretch(1, not running)
        self._grid.setColumnStretch(2, running)
        for video in self._videos:
            key, row = video.video_id, self._rows[video.video_id]
            row.tick.setVisible(self._phase == "choose")
            row.name.setVisible(self._phase != "choose")
            row.bar.setVisible(running and key in self._running)
            row.bar.setValue(self._percent(key))
            if self._phase == "choose":
                duration = video.duration_s
                text, tone = ((self._dealt[video.camera_id], "") if video.camera_id in self._dealt else
                              (self._problems[key], "warn") if self._problems[key] else
                              ("timed", "") if self._plan.get(key) == "timed" else
                              ("" if duration is None else f"{duration:.0f} s", ""))
            elif self._phase == "done":
                text, tone = self._outcome.get(key, ("not timed: not chosen", "warn"))
            elif key not in self._running:
                text, tone = "not chosen", ""
            else:
                percent = self._percent(key)
                text, tone = ("waiting" if key not in self._read else "done" if percent == 100 else f"{percent} %"), ""
            row.text.setText(self._marked(tone, text))

    def _percent(self, key):
        """How much of a video is read, over all passes."""
        passes, percent, of = self._read.get(key, (0, 0, 1))
        return min(100, (100 * passes + percent) // of)

    def _refresh_videos(self):
        """Show the videos as they are now, keeping the user's ticks and the progress."""
        if self._job is not None:
            return  # the table shows the running analysis; refreshed when it ends
        table = self.video_table
        progress = {v.video_id: table.item(r, _PROGRESS).text() for r, v in enumerate(self._videos)}
        self._videos = list_wand_videos(self._conn, self._capture_id)
        self._dealt = dealt_with(self._conn, self._capture_id)
        self._fill_videos()
        for r, video in enumerate(self._videos):
            table.item(r, _PROGRESS).setText(progress.get(video.video_id, ""))
        self._update()

    def chosen_videos(self):
        return [video for video in self._videos if self._rows[video.video_id].tick.isChecked()]

    def _browse_target(self):
        path = QFileDialog.getOpenFileName(
            self, "Beacon or wand file", self.target_edit.text(), "JSON (*.json)")[0]
        if path:
            self._use_target(path)

    def _load_target(self):
        path = self.target_edit.text().strip()
        self._target = None
        static = False
        text = ""
        if path:
            try:
                self._target = wand_demonstrator.read_target(path)
                target, options = self._target
                static = wand_demonstrator.is_static(target)
                text = (f"Target: {target.get('id') or 'unknown'}; dictionary "
                        f"{target.get('dictionary') or 'unknown'}; "
                        f"{len(target.get('markers', []))} markers, "
                        f"{len(target.get('banks', []))} LED banks; provenance: "
                        f"{target.get('provenance') or 'unknown'}; decoder options: "
                        f"{options or 'defaults'}")
            except (OSError, ValueError, TypeError, AttributeError) as error:
                self._target = None
                text = str(error)
        if static:
            missing = sorted({(v.mode_id or "?")[:8] for v in self._videos
                              if v.camera_model is not None and v.readout is None})
            if missing:
                text += (f"\nWARNING: camera mode(s) {', '.join(missing)} have no readout, so their "
                         "cameras get no timing. Set it with: posetrak sync readout set "
                         "(or keep it from a moving-wand analysis: posetrak sync readout keep).")
        self.target_label.setText(text)
        if self._tag_search is None:
            what, name, surveyed = _target_name(self._session_path, self._target[0]) if self._target else ("", "", "")
            self.using_label.setText(f"Using {what}: <b>{escape(name)}</b> {surveyed}" if self._target else
                                     self._marked("warn", "No beacon or wand: the file cannot be read."))
        if static != self._static:
            self._static = static
            self._refresh_videos()  # the cameras' problems depend on it
        self._update()

    def _new_output(self):
        self.output_edit.setText(str(wand_demonstrator.default_output(self._session_path)))

    def _update(self):
        idle = self._job is None
        chosen = self.chosen_videos()
        self._look_up_plan()
        plans = [self._plan.get(v.video_id, "whole") for v in chosen]
        durations = [v.duration_s for v, plan in zip(chosen, plans) if plan == "whole"]
        quick = plans.count("quick")
        self.windows_spin.setSpecialValueText(f"automatic ({check_windows(durations)})")
        workers, self._estimate = 0, ""
        note = "No camera chosen."
        self.work_label.setText("")
        if chosen:
            workers = workers_for_memory(_sizes(chosen), _available_memory(), _WORKERS)
            if None not in durations and (durations or quick):
                low, high = (max(1, round(m)) for m in estimated_minutes(durations, max(workers, 1), quick))
                self._estimate = f"about {low}–{high} min" if low < high else f"about {low} min"
            memory = self._memory_text(chosen, workers)
            self.work_label.setText(
                f"{quick} camera(s) quickly, {len(durations)} whole "
                f"({'unknown' if None in durations else f'{sum(durations) / 60:.1f} min'} of video), "
                f"up to {max(workers, 1)} file(s) at once. {memory}")
            note = memory if not workers else f"{self._estimate.capitalize()}." if self._estimate else ""
        states = [video_hasher().state(self._conn, v.video_id) for v in self._videos if not v.sha256]
        checked_soon = all(s and s.status in (HashStatus.QUEUED, HashStatus.CHECKING, HashStatus.DONE) for s in states)
        (self._details_check if checked_soon else self._page_check).addWidget(self.hash_row)
        if self._phase == "choose":
            self.note_label.setText(note)
        self.message_label.setVisible(bool(self.message_label.text()))
        self.start_button.setEnabled(bool(idle and workers and self._target and self._tag_search is None))
        for button, phase in ((self.start_button, "choose"), (self.cancel_button, "run"), (self.again_button, "done")):
            button.setVisible(self._phase == phase)
        self.change_button.setVisible(self._phase == "choose")
        self.change_button.setEnabled(self._tag_search is None)
        for widget in (self.target_edit, self.browse_button, self.output_edit, self.windows_spin):
            widget.setEnabled(self._phase == "choose")
        self.whole_check.setEnabled(self._phase == "choose" and self._static)  # a moving wand needs whole videos

    def _inputs(self, videos):
        return dict(videos=videos, target_path=self.target_edit.text().strip(),
                    validation_windows=self.windows_spin.value() or None, quick=not self.whole_check.isChecked())

    def _look_up_plan(self):
        """Look up again how the cameras will be timed, when something that it depends on has changed."""
        inputs = self._inputs([v for v in self._videos if not self._problems[v.video_id]])
        if self._phase != "choose" or self._tag_search or inputs == self._plan_of:
            return
        self._plan, self._plan_of = {}, inputs
        if self._static and self._target and inputs["videos"]:
            try:
                self._plan = whole_fallback.readings(self._conn, self._capture_id, *wand_demonstrator.default_inputs(
                    self._conn, self._capture_id, **inputs))
            except (OSError, ValueError):
                pass  # the start says what is wrong
        self._show_rows()

    @staticmethod
    def _memory_text(chosen, workers):
        """What the free memory allows, in words; empty when it allows the usual workers."""
        free = _available_memory() / 2**30
        if not workers:
            need = max(worker_memory_bytes(w, h) for w, h in _sizes(chosen)) / MEMORY_SHARE
            return (f"Not enough free memory: one file needs about {need / 2**30:.1f} GiB, "
                    f"{free:.1f} GiB is free. Close other programs to start. ")
        if workers < min(_WORKERS, len(chosen)):
            return (f"Only {workers} file(s) at once fit in the free memory ({free:.1f} GiB), "
                    "so this takes longer; closing other programs allows more. ")
        return ""

    # -- job -------------------------------------------------------------

    def _start(self):
        self._load_target()  # the file as it is now
        if self._target is None:
            return
        output = self.output_edit.text().strip()
        if not output:
            self._refuse("Say under Details where the results are kept.")
            return
        chosen = self.chosen_videos()
        try:
            inputs = wand_demonstrator.default_inputs(
                self._conn, self._capture_id, **self._inputs(chosen))
        except (OSError, ValueError) as error:
            self._refuse(str(error))
            return
        # The memory free now, not when the dialog last looked.
        workers = workers_for_memory(_sizes(chosen), _available_memory(), _WORKERS)
        if not workers:
            self._update()  # says so
            return
        for r in range(len(self._videos)):
            self.video_table.item(r, _PROGRESS).setText("")
        self.support.hide()
        self.select_button.hide()
        self._cancelled = False
        self._first_pass, self._reused_analysis, self._decoding = {}, False, set()
        self._phase, self._read, self._running = "run", {}, tuple(v.video_id for v in chosen)
        self.message_label.setText("")
        self._show_unseen("")
        self._job = _AnalysisJob(
            self._session_path, self._capture_id, inputs, Path(output), workers, self)
        self._job.event.connect(self._on_event)
        self._job.finished.connect(self._on_done)
        self._job.error.connect(self._on_failed)
        self.status.setText("Starting…")
        self._clock.start()
        self._timer.start()
        self._show_elapsed()
        self._show_progress()
        self._update()
        self._job.start()

    def _refuse(self, text):
        self.message_label.setText(self._marked("warn", text))
        self._update()

    def _choose_again(self):
        """Back to the cameras and the beacon, for another run."""
        self._phase, self._plan_of = "choose", None
        self.message_label.setText("")
        self.select_button.hide()
        self._show_rows()
        self._update()

    def _show_progress(self):
        share = sum(map(self._percent, self._running)) // max(1, len(self._running))
        self._show_headline("Stopping…" if self._cancelled else f"Timing… {share} %")
        self._show_rows()

    def _show_elapsed(self):
        minutes, seconds = divmod(self._clock.elapsed() // 1000, 60)
        self.note_label.setText(f"{minutes}:{seconds:02d}" + (f" of {self._estimate}" if self._estimate else ""))

    def _on_event(self, event):
        stage = event.get("stage")
        self._reused_analysis |= stage == "reuse_analysis"
        if stage == "skipped_analysis":
            self.status.setText(_skipped_text(event))
            return
        row = next((r for r, v in enumerate(self._videos)
                    if v.video_id == event.get("video_id")), None)
        if row is None:
            if stage in _STAGES and not self._cancelled:
                self.status.setText(_STAGES[stage])
            return
        passes, before, of = self._read.get(event["video_id"], (0, 0, 2))
        of, percent = event.get("passes", of), event.get("percent")
        if stage == "whole_instead":
            passes, before, of = 0, 0, 2
        elif stage == "finished":
            passes, before = of, 0
        elif percent is not None:
            passes, before = passes + (percent < before), percent  # less than before: the next pass
        self._read[event["video_id"]] = passes, before, of
        self._show_progress()
        if stage in ("first_pass", "frame_index", "whole_instead"):
            # The frame list note follows the first-pass one.
            earlier = self._first_pass.get(row) if stage == "frame_index" else None
            self._first_pass[row] = f"{earlier}; {event['message']}" if earlier else event["message"]
            self.video_table.item(row, _PROGRESS).setText(self._first_pass[row])
            return
        text = str(stage)
        if stage == "decode" and event.get("percent") is not None:
            self._decoding.add(row)  # the decoder's own count replaces the scan's estimate
        if stage == "scan" and row in self._decoding:
            return
        if stage == "scan" and "ordinal" in event:
            frames = self._videos[row].last_frame + 1
            text = f"scanning {min(100, 100 * (event['ordinal'] + 1) // frames)} %"
        elif stage == "decode" and event.get("percent") is not None:
            text = f"decoding {event['percent']} %"
        elif stage == "tracking" and "frames" in event:
            text = f"tracking, {event['frames']} frames"
        elif stage == "clock_validation":
            text = "checking the clock"
        elif stage == "finished":
            text = f"finished: {event.get('status', 'unknown')}"
        if row in self._first_pass:
            text = f"{self._first_pass[row]}; {text}"
        self.video_table.item(row, _PROGRESS).setText(text)

    def _cancel(self):
        if self._job is not None:
            self._cancelled = True
            self._job.requestInterruption()
            self.status.setText("Cancelling…")
            self._show_progress()

    def _end_job(self, phase):
        self._phase = phase
        self._job.wait()
        self._job = None
        self._timer.stop()
        self._new_output()
        self._refresh_videos()

    def _on_done(self, result):
        key, qualification = result["sync_config_id"], result["qualification"]
        reasons, left_out = qualification["reasons"], result.get("left_out", {})
        levels = {c: v.get("level", "fine") for c, v in result["cameras"].items()}
        usable = qualification["status"] in ("ready", "partial")
        self._dealt = dealt_with(self._conn, self._capture_id)
        self._outcome = {v.video_id: self._camera_words(v.camera_id, levels, left_out, reasons, usable)
                         for v in self._videos if v.video_id in self._running or v.camera_id in self._dealt}
        self._end_job("done")
        names = camera_names(self._conn)
        lines = [
            f"An identical analysis is already stored as {key}; nothing new was added."
            if result["reused"] else f"Stored timing configuration {key}.",
            f"Qualification: {state_word(qualification['status'])}.",
            *level_lines(levels, names),
            *explain(reasons, names),
            *(f"{names.get(c, c)} is left out: {why}" for c, why in left_out.items()),
        ]
        if self._reused_analysis:
            lines.append("The stored analysis of the same inputs was used; "
                         "the videos were not analysed again.")
        if result.get("selection_error"):
            lines.append(f"Not taken into use: {result['selection_error']}")
        lines += [_skipped_text(note) for note in result.get("skipped_analyses", ())]
        self.status.setText("\n".join(lines))
        if usable:
            self._show_timed(levels)
        else:
            self._show_headline("This timing cannot be used", "warn")
        advice = wand_demonstrator.summary_advice(self._conn, result) or (
            "" if usable else " ".join(explain(reasons, names)))
        self.message_label.setText(escape(" ".join(filter(None, [
            advice.replace("on the computer (posetrak sync analyze --whole)", "(Details, Read whole videos)")
            if self._static else advice.replace("beacon", "wand"),
            "Nothing has changed since the last time, so the result is the same." if result["reused"] else ""]))))
        in_use = result["selected_sync_config_id"] == key
        self._stored_config = key
        self.select_button.setVisible(usable and not in_use)
        self.note_label.setText("The capture uses this timing." if in_use else
                                "The capture does not use this timing" + (" yet." if usable else "."))
        self._update()
        self.support.show_config(key, lambda _timing: None)
        self.support.show()
        self._finish_close()

    def _camera_words(self, camera, levels, left_out, reasons, usable):
        """(words, tone) of what came of a camera."""
        level = levels.get(camera, "none")
        if level == "none" and camera in self._dealt:
            return self._dealt[camera], ""
        why = left_out.get(camera) or problem_words(
            camera_problem(reasons, camera, analysed=True, left_out=()), 1, self._static).removeprefix("it ")
        if camera in left_out or level == "none":
            return "not timed" + (f": {why}" if why else ""), "warn"
        if not usable:
            return (why, "warn") if why else ("read", "")
        return ("timed roughly, to about 5–10 ms" if level == "coarse" else "timed"), ""

    def _select_result(self):
        """Open the stored timings at the one just made; selecting asks there for what it leaves open."""
        dialog = SolutionsDialog(self._conn, self._session_path, self._capture_id, self._labels, parent=self)
        dialog._reload_configs(highlight=self._stored_config)
        dialog.exec()
        if selected_wand_config_id(self._conn, self._capture_id) == self._stored_config:
            self.select_button.hide()
            self.note_label.setText("The capture uses this timing.")

    def _on_failed(self, message):
        output = self._job.output
        self._end_job("choose")
        text = f"Cancelled. {message}" if self._cancelled else message
        self._show_headline("Stopped" if self._cancelled else "Not timed", "warn")
        self.message_label.setText("Cameras that were done are not read again." if self._cancelled else
                                   self._marked("warn", message))
        self._update()
        if output.exists():
            text += f"\nPartial files may remain in {output}"
        self.status.setText(text)
        self._finish_close()

    def _finish_close(self):
        if self._close_requested:
            self.reject()

    def done(self, result):
        """Closing during a run asks first, then cancels it; the dialog closes when the job
        has ended."""
        if self._tag_search is not None:  # a few frames per video: wait for it
            self._tag_search.wait()
            self._tag_search = None  # its queued result is then ignored
        if self._job is not None:
            if self._close_requested or not confirm_stop_and_close(self):
                return
            if self._job is not None:  # it may have ended while the question was open
                self._close_requested = True
                self._cancel()
                return
        super().done(result)
