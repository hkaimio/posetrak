# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Create a wand timing solution for a capture.

The dialog builds the inputs of the wand analysis service from the session
database and a wand target file, and runs the service as a background job on its
own database connection. The service stores a candidate configuration; it never
selects one for the capture.
"""

from pathlib import Path

import psutil
from PySide6.QtCore import QElapsedTimer, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QProgressBar,
    QScrollArea, QSpinBox, QTableWidgetItem, QVBoxLayout, QWidget,
)

from app.setup.job_runner import BackgroundJob, confirm_stop_and_close
from app.setup.solutions_dialog import SolutionsDialog, SupportView, _button, _label, _table, camera_names
from app.setup.video_hash import HashStatus, VideoHashRow, hash_text, video_hasher
from posetrak.analysis import wand_demonstrator
from posetrak.analysis.wand_demonstrator import check_windows
from posetrak.analysis.wand_capture import MEMORY_SHARE, worker_memory_bytes, workers_for_memory
from posetrak.analysis.wand_first_pass import first_pass_dir
from posetrak.analysis import wand_targets
from posetrak.data.wand import TARGET_PATH
from posetrak.db.wand_analysis import list_wand_videos, renew_selection, selected_wand_config_id, timing_request
from posetrak.sync.qualification_text import explain, level_lines, state_word

_WORKERS = 3  # camera files decoded at once when memory allows; the service default
# Analysis time of one camera file as a multiple of its duration.
_REAL_TIME_FACTOR = (2.5, 4)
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


def estimated_minutes(durations_s, workers=_WORKERS):
    """(low, high) wall time of analyzing files of these durations, in minutes."""
    work = max(max(durations_s), sum(durations_s) / workers)
    return tuple(factor * work / 60 for factor in _REAL_TIME_FACTOR)


def _available_memory():
    """Bytes of memory free for a new job now."""
    return psutil.virtual_memory().available


def _sizes(videos):
    return [(v.camera_model["width"], v.camera_model["height"]) for v in videos]


def _skipped_text(note):
    return f"Earlier analysis {note['sync_config_id']} not compared: {note['reason']}"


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
            result = wand_demonstrator.analyze(
                conn, self._capture_id, request=request, sources=sources,
                output=self.output, workers=self._workers,
                cancelled=self.isInterruptionRequested, progress=self.event.emit,
                first_pass_dir=first_pass_dir(self._session_path))
            renew_selection(conn, self._capture_id, result["sync_config_id"])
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
        self.setWindowTitle("Create wand sync")
        self.resize(1100, 800)
        self._conn = conn
        self._session_path = Path(session_path)
        self._capture_id = capture_id
        self._labels = camera_labels
        self._videos = list_wand_videos(conn, capture_id)
        self._target = None  # (target, options) of the chosen file
        self._static = False  # the chosen target stays still: cameras need their mode's readout
        self._job = None
        self._tag_search = None  # the running search for tags that chooses the target
        self._cancelled = False  # a cancel was requested for the running job
        self._close_requested = False
        self._first_pass = {}  # table row -> what happens to its first pass
        self._decoding = set()  # table rows whose decoder reported its frame count
        self._reused_analysis = False

        page = QWidget()
        layout = QVBoxLayout(page)
        row = QHBoxLayout()
        self.target_edit = QLineEdit()
        self.target_edit.setPlaceholderText("wand target or decode request (.json)")
        self.target_edit.editingFinished.connect(self._load_target)
        row.addWidget(QLabel("Wand target"))
        row.addWidget(self.target_edit, 1)
        self.browse_button = _button("Browse…", self._browse_target)
        row.addWidget(self.browse_button)
        layout.addLayout(row)
        self.choice_label = _label()
        layout.addWidget(self.choice_label)
        self.target_label = _label()
        layout.addWidget(self.target_label)

        row = QHBoxLayout()
        row.addWidget(QLabel("Check windows per camera"))
        self.windows_spin = QSpinBox()
        self.windows_spin.setRange(0, 200)
        self.windows_spin.setToolTip(
            "Stretches of 6 s held out to compare the cameras' clocks. Automatic follows the "
            "length of the videos. Raise it when the result says the cameras do not share "
            "enough check footage; more windows take more time and memory.")
        self.windows_spin.valueChanged.connect(lambda _: self._update())
        row.addWidget(self.windows_spin)
        row.addStretch()
        layout.addLayout(row)

        layout.addWidget(QLabel(
            "Cameras to analyze. Each file is read completely; a time range cannot be chosen."))
        self.video_table = _table(list(_COLUMNS))
        self.video_table.horizontalHeader().setStretchLastSection(True)
        self.video_table.setFixedHeight(180)
        self._fill_videos()
        self.video_table.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.video_table)
        layout.addWidget(VideoHashRow(conn, capture_id, camera_labels, parent=page))

        row = QHBoxLayout()
        self.output_edit = QLineEdit()
        row.addWidget(QLabel("Analysis directory (new)"))
        row.addWidget(self.output_edit, 1)
        layout.addLayout(row)
        self._new_output()
        self.notice_label = _label()
        layout.addWidget(self.notice_label)

        row = QHBoxLayout()
        self.start_button = _button("Start analysis", self._start)
        self.cancel_button = _button("Cancel analysis", self._cancel)
        row.addWidget(self.start_button)
        row.addWidget(self.cancel_button)
        layout.addLayout(row)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.hide()
        layout.addWidget(self.busy)
        self.elapsed_label = _label()
        layout.addWidget(self.elapsed_label)
        self.status = _label()
        layout.addWidget(self.status)
        self.select_button = _button("Use this timing…", self._select_result)
        self.select_button.hide()
        layout.addWidget(self.select_button)
        self.support = SupportView(conn, camera_labels)
        self.support.hide()
        layout.addWidget(self.support)
        layout.addStretch()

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
        self._update()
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

    def _on_tag_search_failed(self, message):
        if not self._end_tag_search():
            return
        self.choice_label.setText(f"Tag search failed ({message}); the bundled T-wand target "
                                  "is filled in.")

    def _fill_videos(self):
        self.video_table.setRowCount(len(self._videos))
        for r, video in enumerate(self._videos):
            path = Path(video.path)
            problems = wand_demonstrator.source_problems(video, self._static)
            if not video.sha256:
                at = problems.index(wand_demonstrator.NO_HASH)
                problems[at] = hash_text(video_hasher().state(self._conn, video.video_id))
            duration = video.duration_s
            cells = (
                self._labels.get(video.video_id, video.camera_id),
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
            first = self.video_table.item(r, 0)
            if problems:
                first.setFlags(Qt.ItemFlag.ItemIsSelectable)
                first.setCheckState(Qt.CheckState.Unchecked)
            else:
                first.setFlags(first.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                first.setCheckState(Qt.CheckState.Checked)

    def _refresh_videos(self):
        """Show the videos as they are now, keeping the user's ticks and the progress."""
        if self._job is not None:
            return  # the table shows the running analysis; refreshed when it ends
        table = self.video_table
        unticked, progress = set(), {}
        for r, video in enumerate(self._videos):
            first = table.item(r, 0)
            usable = first.flags() & Qt.ItemFlag.ItemIsEnabled
            if usable and first.checkState() == Qt.CheckState.Unchecked:
                unticked.add(video.video_id)
            progress[video.video_id] = table.item(r, _PROGRESS).text()
        self._videos = list_wand_videos(self._conn, self._capture_id)
        table.blockSignals(True)
        self._fill_videos()
        for r, video in enumerate(self._videos):
            if video.video_id in unticked:
                table.item(r, 0).setCheckState(Qt.CheckState.Unchecked)
            table.item(r, _PROGRESS).setText(progress.get(video.video_id, ""))
        table.blockSignals(False)
        self._update()

    def chosen_videos(self):
        return [video for r, video in enumerate(self._videos)
                if self.video_table.item(r, 0).checkState() == Qt.CheckState.Checked]

    def _browse_target(self):
        path = QFileDialog.getOpenFileName(
            self, "Wand target", self.target_edit.text(), "JSON (*.json)")[0]
        if path:
            self.target_edit.setText(path)
            self._load_target()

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
            text += ("\nStatic target: each camera's readout comes from its camera mode; "
                     "a static target cannot fit it.")
            if missing:
                text += (f"\nWARNING: camera mode(s) {', '.join(missing)} have no readout, so their "
                         "cameras get no timing. Set it with: posetrak sync readout set "
                         "(or keep it from a moving-wand analysis: posetrak sync readout keep).")
        self.target_label.setText(text)
        if static != self._static:
            self._static = static
            self._refresh_videos()  # the cameras' problems depend on it
        self._update()

    def _new_output(self):
        self.output_edit.setText(str(wand_demonstrator.default_output(self._session_path)))

    def _on_item_changed(self, item):
        if item.column() == 0:
            self._update()

    def _update(self):
        idle = self._job is None
        chosen = self.chosen_videos()
        durations = [v.duration_s for v in chosen]
        self.windows_spin.setSpecialValueText(f"automatic ({check_windows(durations)})")
        if not chosen:
            text = "No camera chosen."
        else:
            workers = workers_for_memory(_sizes(chosen), _available_memory(), _WORKERS)
            if None in durations:
                time_text = "Estimated time unknown."
                total = "unknown"
            else:
                low, high = estimated_minutes(durations, max(workers, 1))
                total = f"{sum(durations) / 60:.1f} min"
                time_text = (
                    f"Estimated time {low:.0f}–{high:.0f} min ({_REAL_TIME_FACTOR[0]:g}–"
                    f"{_REAL_TIME_FACTOR[1]:g} × real time per file, up to {max(workers, 1)} "
                    "at once).")
            text = (f"Heavy job: decodes {len(chosen)} file(s) completely, {total} of video. "
                    f"{time_text} {self._memory_text(chosen, workers)}"
                    "Do not run another video job at the same time.")
        states = [video_hasher().state(self._conn, v.video_id)
                  for v in self._videos if not v.sha256]
        checking = sum(bool(s) and s.status in (HashStatus.QUEUED, HashStatus.CHECKING)
                       for s in states)
        if checking:
            text += f" {checking} file(s) are still being checked and are not included yet."
        self.notice_label.setText(text)
        self.start_button.setEnabled(bool(idle and chosen and self._target
                                          and self._tag_search is None))
        if chosen and not workers_for_memory(_sizes(chosen), _available_memory(), _WORKERS):
            self.start_button.setEnabled(False)
        self.cancel_button.setEnabled(not idle)
        for widget in (self.target_edit, self.browse_button, self.output_edit, self.video_table,
                       self.windows_spin):
            widget.setEnabled(idle)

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
            self.status.setText("Give a new analysis directory.")
            return
        chosen = self.chosen_videos()
        try:
            inputs = wand_demonstrator.default_inputs(
                self._conn, self._capture_id, videos=chosen,
                target_path=self.target_edit.text().strip(),
                validation_windows=self.windows_spin.value() or None)
        except (OSError, ValueError) as error:
            self.status.setText(str(error))
            return
        # The memory free now, not when the dialog last looked.
        workers = workers_for_memory(_sizes(chosen), _available_memory(), _WORKERS)
        if not workers:
            self.status.setText(self._memory_text(chosen, workers).strip())
            self._update()
            return
        for r in range(len(self._videos)):
            self.video_table.item(r, _PROGRESS).setText("")
        self.support.hide()
        self.select_button.hide()
        self._cancelled = False
        self._first_pass, self._reused_analysis, self._decoding = {}, False, set()
        self._job = _AnalysisJob(
            self._session_path, self._capture_id, inputs, Path(output), workers, self)
        self._job.event.connect(self._on_event)
        self._job.finished.connect(self._on_done)
        self._job.error.connect(self._on_failed)
        self.status.setText("Starting…")
        self.busy.show()
        self._clock.start()
        self._timer.start()
        self._show_elapsed()
        self._update()
        self._job.start()

    def _show_elapsed(self):
        minutes, seconds = divmod(self._clock.elapsed() // 1000, 60)
        self.elapsed_label.setText(f"Elapsed {minutes}:{seconds:02d}")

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
        if stage in ("first_pass", "frame_index"):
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

    def _end_job(self):
        self._job.wait()
        self._job = None
        self._timer.stop()
        self._show_elapsed()
        self.busy.hide()
        self._new_output()
        self._refresh_videos()

    def _on_done(self, result):
        self._end_job()
        key = result["sync_config_id"]
        qualification = result["qualification"]
        lines = [
            f"An identical analysis is already stored as {key}; nothing new was added."
            if result["reused"] else f"Stored timing configuration {key}.",
            f"Qualification: {state_word(qualification['status'])}.",
            *level_lines(qualification.get("camera_levels"), camera_names(self._conn)),
            *explain(qualification["reasons"], camera_names(self._conn)),
        ]
        names = camera_names(self._conn)
        lines += [f"{names.get(c, c)} is left out: {why}" for c, why in result.get("left_out", {}).items()]
        if self._reused_analysis:
            lines.append("The stored analysis of the same inputs was used; "
                         "the videos were not analysed again.")
        lines += [_skipped_text(note) for note in result.get("skipped_analyses", ())]
        selected = result["selected_sync_config_id"]
        if selected == key:
            lines.append("This configuration is the capture's selection.")
        else:
            lines.append(
                "The analysis does not select it. The capture's selection is "
                f"{selected or 'none'}. To use this one, press “Use this timing…”, read its "
                "notes and press Select there.")
        self._stored_config = key
        self.select_button.setVisible(selected != key)
        self.status.setText("\n".join(lines))
        self.support.show_config(key, lambda _timing: None)
        self.support.show()
        self._finish_close()

    def _select_result(self):
        """Open the stored timings at the one just made; selecting asks there for what it leaves open."""
        dialog = SolutionsDialog(self._conn, self._session_path, self._capture_id, self._labels, parent=self)
        dialog._reload_configs(highlight=self._stored_config)
        dialog.exec()
        if selected_wand_config_id(self._conn, self._capture_id) == self._stored_config:
            self.select_button.hide()
            self.status.setText("The capture uses this timing now. Close this window to go on.")

    def _on_failed(self, message):
        output = self._job.output
        self._end_job()
        text = f"Cancelled; nothing was stored. {message}" if self._cancelled else message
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
