# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Fine timing of a range from the windows: work that needs it waits for it on its own worker thread, and the
window says how far it is."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from posetrak.db.sync_repository import finest_timing


class FineTiming(QObject):
    """Times a range finely on the calling worker thread and tells the window how many cameras are done.

    It belongs to a window but has no parent, so that a job which outlives the window can still use it.
    """

    waiting = Signal(str, float)  # "Fine timing… 3 of 5 cameras" and the share done, 0..1; "" when it is over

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
                                   cancelled=cancelled)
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
