# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The band under the capture view's time bar that shows where the cameras are timed finely."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QPushButton, QStyle, QToolTip, QVBoxLayout, QWidget

from app.fine_timing import FineTiming

_LANE_PX = 4  # height of one camera's line
_FINE, _WHOLE, _QUICK = QColor("#40b070"), QColor("#afd7b9"), QColor("#c4c4c4")
_AROUND_S = 1.0  # what the pointer shows outside every trial: this much on each side of it


class _Lanes(QWidget):
    """One line per camera, as long as the time bar above it: green where it is timed finely, light green elsewhere
    if its whole video was read."""

    def __init__(self, band: TimingBand) -> None:
        super().__init__(band)
        self._band = band
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.DefaultContextMenu)

    def _x(self, time_s: float) -> float:
        """Where the time bar's handle is at a time."""
        slider = self._band.slider
        handle = slider.style().pixelMetric(QStyle.PixelMetric.PM_SliderLength, None, slider)
        low, high = slider.minimum() / 1000, slider.maximum() / 1000
        left = self.mapFromGlobal(slider.mapToGlobal(QPoint(0, 0))).x() + handle / 2
        share = (min(max(time_s, low), high) - low) / max(high - low, 1e-9)
        return left + share * (slider.width() - handle)

    def time_at(self, x: float) -> float:
        """The time at a place on the band, in seconds."""
        low, high = self._band.slider.minimum() / 1000, self._band.slider.maximum() / 1000
        start, end = self._x(low), self._x(high)
        return low + (high - low) * min(max((x - start) / max(end - start, 1e-9), 0.0), 1.0)

    def paintEvent(self, _event) -> None:
        slider = self._band.slider
        if slider is None or slider.maximum() <= slider.minimum():
            return
        painter = QPainter(self)
        ends = slider.minimum() / 1000, slider.maximum() / 1000
        for lane, camera in enumerate(self._band.cameras):
            for spans, colour in (([ends], _WHOLE if camera in self._band.whole else _QUICK), (self._band.fine.get(camera, ()), _FINE)):
                for a, b in spans:
                    x = self._x(a)
                    painter.fillRect(QRectF(x, lane * _LANE_PX, max(self._x(b) - x, 1), _LANE_PX - 1), colour)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            QToolTip.showText(event.globalPos(), self._band.words_at(self.time_at(event.pos().x())), self)
            return True
        return super().event(event)

    def contextMenuEvent(self, event) -> None:
        self._band.menu(self.time_at(event.pos().x())).exec(event.globalPos())


class TimingBand(QWidget):
    """Where a capture's cameras are timed finely, and "Fine timing for this range". Hidden for a timing that
    cannot be made fine in ranges."""

    timed = Signal()  # a range was timed finely: the view can take the finer timing

    def __init__(self, conn, session_path, capture_id: str, marked) -> None:
        """
        Args:
            conn: The session.
            session_path: Its file, for the connection of the worker.
            capture_id: ``captures.id``.
            marked: Called for the range marked in the view, ``(start, end)`` in seconds, or None.
        """
        super().__init__()
        self._conn, self._session_path, self._capture_id, self._marked = conn, session_path, capture_id, marked
        self.slider = None
        self.cameras: list[str] = []
        self.whole: set[str] = set()  # the cameras whose whole video was read
        self.fine: dict[str, list[tuple[float, float]]] = {}
        self._config_id: str | None = None
        self._job = None
        self._words = ""
        self._timing = FineTiming()
        self._timing.waiting.connect(self._show_waiting)
        self.lanes, self.status, self.stop_button = _Lanes(self), QLabel(), QPushButton("Stop")
        self.stop_button.clicked.connect(self._stop)
        self.stop_button.hide()
        self.status.hide()
        row = QHBoxLayout()
        row.setContentsMargins(6, 0, 6, 0)
        row.addWidget(self.status, 1)
        row.addWidget(self.stop_button)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)
        root.addWidget(self.lanes)
        root.addLayout(row)
        self.hide()

    def show_view(self, slider, config_id: str | None) -> None:
        """Follow the time bar of a view.

        Args:
            slider: The view's time bar, in milliseconds.
            config_id: The timing the view shows; None hides the band.
        """
        self.slider, self._config_id = slider, config_id
        slider.installEventFilter(self)
        self.refresh()

    def eventFilter(self, watched, event) -> bool:
        if watched is self.slider and event.type() == QEvent.Type.Paint:
            self.lanes.update()  # the bar gets its range when its view has loaded
        return False

    def refresh(self) -> None:
        """Read again where the timing is fine."""
        from posetrak.analysis.fine_timing import fine_stretches

        now = self._range(0.0, 1.0) if self._config_id else None
        self.cameras = [c.camera for c in now.cameras] if now else []
        self.whole = {c.camera for c in now.cameras if c.whole} if now else set()
        self.fine = fine_stretches(self._conn, self._capture_id, self._config_id) if now else {}
        self.lanes.setFixedHeight(max(1, len(self.cameras) * _LANE_PX))
        self.setVisible(now is not None)
        self.lanes.update()

    def _range(self, start_s: float, end_s: float):
        """The ``RangeTiming`` of a range; None for a timing that cannot be made fine."""
        from posetrak.analysis.fine_timing import range_timing

        try:
            return range_timing(self._conn, self._capture_id, start_s, end_s, config_id=self._config_id)
        except (ValueError, OSError, ImportError):  # not such a timing, or its files or the decoder are not here
            return None

    def _trial_at(self, time_s: float):
        """(name, start, end) of the shortest trial at a time, or None."""
        return self._conn.execute(
            "SELECT COALESCE(name, 'Trial'), time_start_s, time_end_s FROM trials WHERE capture_id = ? AND"
            " time_start_s <= ? AND time_end_s >= ? ORDER BY time_end_s - time_start_s LIMIT 1",
            (self._capture_id, time_s, time_s)).fetchone()

    def words_at(self, time_s: float) -> str:
        """The state of every camera in the trial at a time, or just around it."""
        trial = self._trial_at(time_s)
        name, start, end = trial or ("", max(0.0, time_s - _AROUND_S), time_s + _AROUND_S)
        timing = self._range(start, end)
        if timing is None:
            return ""
        return "\n".join([f"{name} · {start:.1f}–{end:.1f} s".removeprefix(" · "),
                          *(f"{c.camera}: {timing.words_of(c)}" for c in timing.cameras)])

    def menu(self, time_s: float) -> QMenu:
        """The menu at a time: fine timing for the marked range, else for the trial there."""
        menu = QMenu(self)
        trial = self._trial_at(time_s)
        wanted = self._marked() or (tuple(trial)[1:] if trial else None)
        action = menu.addAction(f"Fine timing for this range ({wanted[0]:.1f}–{wanted[1]:.1f} s)" if wanted else
                                "Fine timing for this range (mark a range, or point at a trial)")
        action.setEnabled(wanted is not None and self._job is None)
        action.triggered.connect(lambda: self.time_range(*wanted))
        return menu

    def time_range(self, start_s: float, end_s: float) -> None:
        """Time a range finely in the background."""
        from app.ui.marker_windows import JobThread

        capture_id, config_id, timing, said = self._capture_id, self._config_id, self._timing, []

        def job(conn, _progress, cancelled):
            timing.timing(conn, capture_id, start_s, end_s, config_id, cancelled=cancelled, say=said.append)
            return " ".join(said)

        self._job = JobThread(self._session_path, job)
        self._job.done.connect(self._done)
        self._job.failed.connect(self._ended)
        self._job.cancelled_.connect(self._cancelled)
        self._words = f"Fine timing for {start_s:.1f}–{end_s:.1f} s"
        self._show_waiting("", 0.0)
        self.stop_button.setEnabled(True)
        self.stop_button.show()
        self._job.start()

    def _show_waiting(self, text: str, _share: float) -> None:
        if self._job is not None and not self._job.cancelling:
            self.status.setText(f"{self._words}: {text.removeprefix('Fine timing… ')}" if text else f"{self._words}…")
            self.status.show()

    def _stop(self) -> None:
        self.stop_button.setEnabled(False)
        self.status.setText("Stopping…")
        self._job.cancel()

    def _ended(self, text: str) -> None:
        self._job.wait()
        self._job = None
        self.stop_button.hide()
        self.status.setText(text)
        self.refresh()

    def _cancelled(self) -> None:
        self._ended("Stopped. What was read is kept.")

    def _done(self, text: str) -> None:
        self._ended(text)
        self.timed.emit()

    def shutdown(self) -> None:
        """Stop the reading, if any; what was read is kept."""
        if self._job is not None:
            self._job.cancel()
            self._job.wait()
            self._job = None
