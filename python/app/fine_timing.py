# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Fine timing of a range from the windows: work that needs it waits for it on its own worker thread, and the
window says how far it is."""
from __future__ import annotations

import sqlite3
import threading

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from posetrak.db.sync_repository import finest_timing
from posetrak.db.trial_sync import default_trial_timing, timing_name, trial_effective_config
from posetrak.db.video_hashes import database_path


class FineTiming(QObject):
    """Times a range finely on the calling worker thread and tells the window how many cameras are done.

    It belongs to a window but has no parent, so that a job which outlives the window can still use it.
    """

    waiting = Signal(str, float)  # "Fine timing… 3 of 5 cameras" and the share done, 0..1; "" when it is over

    def __init__(self) -> None:
        super().__init__()
        self._skip = threading.Event()

    def skip(self) -> None:
        """End the wait in progress; the work goes on with the timing measured before it."""
        self._skip.set()

    def timing(self, conn, capture_id, start_s, end_s, config_id, *, cancelled=lambda: False, say=lambda text: None):
        """The timing to work with on a range, after timing the range finely.

        Args:
            conn: The worker's own connection to the session.
            capture_id: ``captures.id``.
            start_s: Start of the range in seconds; None leaves the timing as it is.
            end_s: Its end.
            config_id: The timing the work would use otherwise; None for a capture without one.
            cancelled: Whether the work was cancelled.
            say: Receives lines of text for the user.

        Returns:
            ``sync_configs.id``: the version with all fine stretches measured so far; None without a timing.

        Raises:
            InterruptedError: If cancelled; what was read is kept.
        """
        from posetrak.analysis.fine_timing import MANUAL, NO_CLOCK, NO_VIDEO, NOT_READ, range_timing, timing_for_work

        self._skip.clear()
        if None in (start_s, end_s, config_id):
            return finest_timing(conn, config_id)
        try:
            cameras = range_timing(conn, capture_id, start_s, end_s, config_id=config_id).cameras
        except Exception:  # timing_for_work meets the same and says what is wrong
            cameras = ()
        total = sum(c.state not in (NO_CLOCK, NO_VIDEO, MANUAL) for c in cameras)
        left = {c.video_id: 0.0 for c in cameras if c.state == NOT_READ}  # video -> share of it that is read

        def show():
            done = total - len(left)
            self.waiting.emit(f"Fine timing… {done} of {total} cameras", (done + sum(left.values())) / max(total, 1))

        def progress(event):
            left[event["video_id"]] = event["blocks_done"] / event["blocks"]
            if event["blocks_done"] >= event["blocks"]:
                del left[event["video_id"]]
            show()

        if left:
            show()
        try:
            return timing_for_work(conn, capture_id, start_s, end_s, config_id, say=say, progress=progress,
                                   cancelled=lambda: self._skip.is_set() or cancelled())
        except InterruptedError:
            if cancelled():
                raise
            say("Fine timing was not waited for; the timing measured before is used.")
            return finest_timing(conn, config_id)
        finally:
            self.waiting.emit("", 1.0)

    def of_dots(self, conn, detection_run, start_s, end_s, cancelled):
        """Time a range of a dot detection run finely; what reads the run's timing afterwards uses it.

        Args:
            conn: The worker's own connection to the session.
            detection_run: ``detection_runs.id``.
            start_s: Start of the range in seconds.
            end_s: Its end.
            cancelled: Whether the work was cancelled.

        Raises:
            InterruptedError: If cancelled; what was read is kept.
        """
        capture_id, config_id = conn.execute("SELECT shot_id, sync_config_id FROM detection_runs WHERE id = ?",
                                             (detection_run,)).fetchone()
        self.timing(conn, capture_id, start_s, end_s, config_id, cancelled=cancelled)


def _trial(conn, trial_id):
    """(name, capture id, start, end, timing) of a trial; the timing is its own, else the capture's.

    Raises:
        ValueError: If the capture has several timings and none is selected.
    """
    name, capture_id, start_s, end_s = conn.execute(
        "SELECT COALESCE(name, 'Trial'), capture_id, time_start_s, time_end_s FROM trials WHERE id = ?",
        (trial_id,)).fetchone()
    return name, capture_id, start_s, end_s, (
        trial_effective_config(conn, trial_id) or default_trial_timing(conn, capture_id))


class FineTimingJob(QObject):
    """Times ranges finely in the background, one at a time, for all pages of a window."""

    changed = Signal(str)  # what is read and how far it is, or what it ended with
    ended = Signal(bool)  # after the last ``changed``: whether it went to its end

    def __init__(self) -> None:
        super().__init__()
        self.capture_id: str | None = None  # of the range read last
        self.text = ""  # as sent by ``changed``
        self._name, self._thread = "", None
        self._timing = FineTiming()
        self._timing.waiting.connect(self._show)

    @property
    def busy(self) -> bool:
        """Whether a range is being read."""
        return self._thread is not None

    def trial_refusal(self, conn, trial_id: str) -> str:
        """Why a trial cannot be timed finely now, in a few words; "" if it can."""
        from posetrak.analysis.fine_timing import FINE, MANUAL, NO_CLOCK, NO_VIDEO, NOT_READ, OUTSIDE, range_timing

        if self.busy:
            return "another one is running"
        try:
            _, capture_id, start_s, end_s, config_id = _trial(conn, trial_id)
            if None in (start_s, end_s):
                return "the trial has no range"
            timing = range_timing(conn, capture_id, start_s, end_s, config_id=config_id)
        except (ValueError, OSError, ImportError, sqlite3.Error):
            # Not such a timing, its files or the decoder are not here, or its rows are damaged: the trial's menu
            # must open all the same.
            return "no timing that can be made fine"
        states = {c.state for c in timing.cameras} - {NO_CLOCK, NO_VIDEO, MANUAL}
        if NOT_READ in states:
            return ""
        return "no timing in its range" if not states else "already fine" if states <= {FINE, OUTSIDE} else "already read"

    def start_trial(self, conn, trial_id: str) -> None:
        """Time the range of a trial finely."""
        name, *what = _trial(conn, trial_id)
        self.start(database_path(conn), *what, name)

    def start(self, session_path, capture_id: str, start_s: float, end_s: float, config_id: str, name: str) -> None:
        """Time a range finely; nothing happens while another one is read.

        Args:
            session_path: The session's file, for the worker's own connection.
            capture_id: ``captures.id``.
            start_s: Start of the range in seconds.
            end_s: Its end.
            config_id: The timing to make fine.
            name: What the range is called in the progress text.
        """
        from app.ui.marker_windows import JobThread

        if self.busy:
            return
        timing, said = self._timing, []

        def job(conn, _progress, cancelled):
            timing.timing(conn, capture_id, start_s, end_s, config_id, cancelled=cancelled, say=said.append)
            return " ".join(said)

        self.capture_id, self._name = capture_id, name
        self._thread = JobThread(session_path, job)
        self._thread.done.connect(self._done)
        self._thread.failed.connect(self._failed)
        self._thread.cancelled_.connect(self._cancelled)
        self._show("", 0.0)
        self._thread.start()

    def _say(self, text: str) -> None:
        self.text = text
        self.changed.emit(text)

    def _show(self, text: str, _share: float) -> None:
        if self.busy and not self._thread.cancelling:
            self._say(f"Fine timing for {self._name}" + (f": {text.removeprefix('Fine timing… ')}" if text else "…"))

    def stop(self) -> None:
        """Stop the reading; what was read is kept."""
        if self.busy:
            self._thread.cancel()
            self._say("Stopping…")

    def _end(self, text: str, whole: bool) -> None:
        if self.busy:  # not after ``shutdown``
            self._thread.wait()
            self._thread = None
            self._say(text)
            self.ended.emit(whole)

    def _done(self, text: str) -> None:
        self._end(text, True)

    def _failed(self, text: str) -> None:
        self._end(f"Fine timing failed: {text}", False)

    def _cancelled(self) -> None:
        self._end("Stopped. What was read is kept.", False)

    def shutdown(self) -> None:
        """Stop the reading, if any, and wait for its end; nothing more is sent."""
        if self.busy:
            self._thread.cancel()
            self._thread.wait()
            self._thread = None
            self.text = ""


class SkipButton(QPushButton):
    """[Track now with quick timing]: shown while work waits for fine timing, and ends the wait."""

    def __init__(self, fine: FineTiming, text: str) -> None:
        super().__init__(text)
        self.setToolTip("Do not wait for the fine timing of this range; use the timing measured so far.")
        self._fine = fine
        self.hide()
        self.clicked.connect(self._pressed)
        fine.waiting.connect(self._waiting)

    def _pressed(self) -> None:
        self.setEnabled(False)
        self._fine.skip()

    def _waiting(self, text: str, _share: float) -> None:
        if not text or self.isHidden():
            self.setEnabled(True)
        self.setVisible(bool(text))


class RunTiming(QWidget):
    """The timing a finished tracking run was made with, and [Track again] where a finer one can be had."""

    track_again = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.label, self.button = QLabel("—"), QPushButton("Track again")
        self.label.setWordWrap(True)
        self.button.setToolTip("Track again with the range timed finely. This run stays as it is.")
        self.button.clicked.connect(self.track_again)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.label, 1)
        row.addWidget(self.button)
        self.button.hide()

    def show_run(self, conn, run_id: str | None) -> None:
        """Show the timing of a run.

        Args:
            conn: The session.
            run_id: ``tracking_runs.id``; None shows nothing.
        """
        from posetrak.analysis.fine_timing import timing_of_run

        text, tip, better = "—", "", False
        config = run_id and conn.execute("SELECT sync_config_id FROM tracking_runs WHERE id = ?", (run_id,)).fetchone()[0]
        if config:
            text = timing_name(conn, config)
            try:
                made, better = timing_of_run(conn, run_id)
            except (ValueError, OSError, ImportError):  # not a timing that can be fine, or its files are not here
                pass
            else:
                tip = "\n".join([text, *(f"{c.camera}: {c.words}" for c in made.cameras)])
                quick = made.words == "Timing: quick"
                text = "Made with quick timing" if quick else made.words.removeprefix("Timing: ")
        self.label.setText(text)
        self.label.setToolTip(tip)
        self.button.setVisible(better)
