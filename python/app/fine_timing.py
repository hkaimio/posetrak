# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Fine timing of a range from the windows: work that needs it waits for it on its own worker thread, and the
window says how far it is."""
from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from posetrak.db.sync_repository import finest_timing
from posetrak.db.trial_sync import timing_name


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
        from posetrak.analysis.fine_timing import NO_CLOCK, NO_VIDEO, NOT_READ, range_timing, timing_for_work

        self._skip.clear()
        if None in (start_s, end_s, config_id):
            return finest_timing(conn, config_id)
        try:
            cameras = range_timing(conn, capture_id, start_s, end_s, config_id=config_id).cameras
        except Exception:  # timing_for_work meets the same and says what is wrong
            cameras = ()
        total = sum(c.state not in (NO_CLOCK, NO_VIDEO) for c in cameras)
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
