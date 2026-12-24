# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""MultiVideoScrubber — grid of CameraCell widgets for multi-camera scrubbing.

Supports two navigation modes:

- **Synced mode** (a ``SyncTable`` is loaded): ``←``/``→`` advance the
  reference camera's timestamp; all other cameras follow via
  ``SyncTable.lookup()``.
- **Independent mode** (no sync table, or user has focused a specific cell):
  keyboard controls advance only the focused cell.

``Space`` toggles play/pause.  ``Home``/``End`` jump to the first/last frame.

Each picture carries its camera's name and frame number.  With shared time there
is one time slider, and each picture has a bar showing which part of the whole
range its camera recorded; a slider under each picture is shown only without
shared time or on request.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
    QWidget,
)

# Resolution of the global time slider (ticks per second).
_GLOBAL_SLIDER_TICKS_PER_S = 1000

from app.setup.camera_cell import CameraCell
from app.setup.db_context import SyncTable
from app.setup.frame_cache import CacheKey, CacheType, FrameCache
from app.setup.overlay import Overlay


@dataclass
class CellInfo:
    """Configuration for one camera cell in the scrubber.

    Parameters
    ----------
    shot_video_id:
        Session-DB ``shot_videos.id`` — used as the key into ``FrameCache``
        and ``SyncTable``.
    file_path:
        Path to the video file on disk.
    total_frames:
        Total frame count of the video.
    fps:
        Actual recorded frames per second.
    label:
        Short human-readable camera label shown in the placeholder.
    """
    shot_video_id: str
    file_path: str
    total_frames: int
    fps: float
    label: str = ""


class _FrameDecoder(QThread):
    """Background thread that decodes video frames without blocking the UI.

    Callers post requests via ``request(cell_idx, frame_idx)``.  When many
    requests arrive for the same cell before the previous one completes, only
    the latest is decoded (stale intermediate frames are discarded).
    """

    #: Emitted on the main thread once a frame is ready.
    frame_ready = Signal(int, int, object)  # cell_idx, frame_idx, ndarray

    def __init__(self, cells_info: list, cache, parent=None) -> None:
        super().__init__(parent)
        self._cells_info = cells_info
        self._cache = cache
        self._pending: dict[int, int] = {}
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop = False

    def request(self, cell_idx: int, frame_idx: int) -> None:
        """Queue a decode request; supersedes any earlier request for the same cell."""
        with self._lock:
            self._pending[cell_idx] = frame_idx
        self._wakeup.set()

    def shutdown(self) -> None:
        """Stop the thread and wait for it to finish (up to 3 s)."""
        self._stop = True
        self._wakeup.set()
        self.wait(3000)

    def run(self) -> None:
        while not self._stop:
            self._wakeup.wait()
            if self._stop:
                break
            self._wakeup.clear()
            with self._lock:
                batch = dict(self._pending)
                self._pending.clear()
            for cell_idx, frame_idx in batch.items():
                if self._stop:
                    break
                info = self._cells_info[cell_idx]
                frame_idx = max(0, min(frame_idx, info.total_frames - 1))
                try:
                    img = self._cache.get(
                        CacheKey(
                            shot_video_id=info.shot_video_id,
                            frame_idx=frame_idx,
                            cache_type=CacheType.FULL_FRAME,
                        ),
                        file_path=info.file_path,
                    )
                    self.frame_ready.emit(cell_idx, frame_idx, img)
                except Exception:  # noqa: BLE001
                    pass


def opening_time(spans: list[tuple[float, float]]) -> float:
    """The first time at which every camera has a picture, or, if there is none,
    the first time with the most pictures. *spans* are the (start, end) of each camera."""
    return max((start for start, _ in spans),
               key=lambda t: (sum(a <= t <= b for a, b in spans), -t))


class MultiVideoScrubber(QWidget):
    """Grid of ``CameraCell`` widgets for multi-camera video scrubbing.

    Parameters
    ----------
    cells_info:
        One ``CellInfo`` per camera; determines grid size and video sources.
    cache:
        ``FrameCache`` instance used to serve decoded frames.
    parent:
        Parent widget.
    """

    #: Emitted whenever any cell's frame changes: (cell_idx, frame_idx).
    frame_changed = Signal(int, int)

    #: Names, frames and footage bars on the pictures. Without it each picture has
    #: its slider and a text line under it.
    on_pictures = True

    def __init__(
        self,
        cells_info: list[CellInfo],
        cache: FrameCache,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._cells_info = cells_info
        self._cache = cache
        self._sync_table: SyncTable | None = None
        self._focused_cell: int = 0
        self._current_frames: list[int] = [0] * len(cells_info)
        self._current_timestamp: float = 0.0
        # With shared time: each camera's (start, end) in it, None where unknown.
        self._spans: list[tuple[float, float] | None] = [None] * len(cells_info)
        self._own_sliders = False

        # Play/pause timer
        self._playing = False
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_play_tick)

        # Background frame decoder
        self._decoder = self._make_decoder()
        self._decoder.frame_ready.connect(self._on_frame_ready)
        self._decoder.start()

        # Outer VBox: camera grid on top, global time slider (synced mode) below.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)

        # Camera grid
        grid_widget = QWidget(self)
        layout = QGridLayout(grid_widget)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(grid_widget, stretch=1)

        self._cells: list[CameraCell] = []
        self._sliders: list[QSlider] = []
        self._slider_rows: list[QWidget] = []
        self._frame_labels: list[QLabel] = []
        n = len(cells_info)
        cols = max(1, math.ceil(math.sqrt(n)))
        for i, info in enumerate(cells_info):
            container = QWidget(grid_widget)
            vbox = QVBoxLayout(container)
            vbox.setContentsMargins(0, 0, 0, 0)
            vbox.setSpacing(2)

            cell = CameraCell(label=info.label, parent=container)
            cell.clicked.connect(lambda idx=i: self._on_cell_clicked(idx))
            cell.footage_clicked.connect(self._on_footage_clicked)
            vbox.addWidget(cell, stretch=1)

            # Slider row: slider fills the full container width so it matches
            # the video cell above it (anchor line uses the same coordinate).
            row_widget = QWidget(container)
            slider_row = QHBoxLayout(row_widget)
            slider_row.setContentsMargins(0, 0, 0, 0)

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setMinimum(0)
            slider.setMaximum(max(info.total_frames - 1, 0))
            slider.setValue(0)
            slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            slider.sliderMoved.connect(lambda val, idx=i: self._on_cell_slider_moved(idx, val))
            slider_row.addWidget(slider)
            vbox.addWidget(row_widget)

            # Frame counter on a compact row below the slider
            last = info.total_frames - 1
            frame_label = QLabel(f"0 / {last}")
            frame_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            frame_label.setStyleSheet("font-family: monospace; font-size: 10px; color: grey;")
            frame_label.setContentsMargins(0, 0, 2, 0)
            vbox.addWidget(frame_label)

            frame_label.setVisible(not self.on_pictures)

            layout.addWidget(container, i // cols, i % cols)
            self._cells.append(cell)
            self._sliders.append(slider)
            self._frame_labels.append(frame_label)
            self._slider_rows.append(row_widget)

        # Global time slider (visible only in synced mode)
        self._global_slider_row = QWidget(self)
        global_row_layout = QHBoxLayout(self._global_slider_row)
        global_row_layout.setContentsMargins(4, 0, 4, 2)
        global_row_layout.setSpacing(6)
        global_row_layout.addWidget(QLabel("Time:"))
        self._global_slider = QSlider(Qt.Orientation.Horizontal)
        self._global_slider.setMinimum(0)
        self._global_slider.setMaximum(0)
        self._global_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._global_slider.valueChanged.connect(self._on_global_slider_moved)
        global_row_layout.addWidget(self._global_slider, stretch=1)
        self._global_time_label = QLabel("0.000 s")
        self._global_time_label.setStyleSheet("font-family: monospace; font-size: 10px;")
        self._global_time_label.setFixedWidth(70)
        global_row_layout.addWidget(self._global_time_label)
        self._global_slider_row.setVisible(False)
        outer.addWidget(self._global_slider_row)

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # Mark cell 0 as selected by default
        if self._cells:
            self._cells[0].set_selected(True)
        # Kick off an initial decode for frame 0 of every cell
        for i in range(len(cells_info)):
            MultiVideoScrubber._set_label(self, i, self._frame_labels[i].text(), frame=0)
            self._decoder.request(i, 0)

    def _make_decoder(self):
        """Return the object that turns (cell, frame) requests into images."""
        return _FrameDecoder(self._cells_info, self._cache, self)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def focused_cell(self) -> int:
        return self._focused_cell

    @property
    def sync_table(self) -> SyncTable | None:
        return self._sync_table

    @property
    def current_frames(self) -> list[int]:
        """Current frame index for each cell (read-only copy)."""
        return list(self._current_frames)

    @property
    def current_timestamp(self) -> float:
        return self._current_timestamp

    # ------------------------------------------------------------------
    # Navigation API
    # ------------------------------------------------------------------

    def seek_synced(self, timestamp_s: float) -> None:
        """Move all cameras to *timestamp_s* via the sync table.

        No-op if no sync table is loaded.
        """
        if self._sync_table is None:
            return
        self._current_timestamp = timestamp_s
        for i, info in enumerate(self._cells_info):
            frame_idx = self._sync_table.lookup(timestamp_s, info.shot_video_id)
            if frame_idx is not None:
                self._set_cell_frame(i, frame_idx)
        self._update_global_slider(timestamp_s)

    def seek_camera(self, cell_idx: int, frame_idx: int) -> None:
        """Move *cell_idx* to *frame_idx* independently of the sync table."""
        if not (0 <= cell_idx < len(self._cells)):
            return
        self._set_cell_frame(cell_idx, frame_idx)

    @Slot(object)
    def reload_sync(self, sync_table: SyncTable | None) -> None:
        """Update the sync source and immediately re-render all cells."""
        first = self._sync_table is None
        self._sync_table = sync_table
        if sync_table is not None:
            # Compute range from the extrapolated endpoints of every camera
            # (frame 0 and last frame), not just the anchor timestamps.  This
            # gives a sensible range for sparse rough-sync configs (which have
            # only one anchor per camera, so time_range() returns a point).
            t_min, t_max = float("inf"), float("-inf")
            for info in self._cells_info:
                t0 = sync_table.frame_to_global_time(0, info.shot_video_id)
                t1 = sync_table.frame_to_global_time(info.total_frames - 1, info.shot_video_id)
                if t0 is not None:
                    t_min = min(t_min, t0)
                if t1 is not None:
                    t_max = max(t_max, t1)
            if t_min < t_max:
                self._global_slider.blockSignals(True)
                self._global_slider.setMinimum(int(t_min * _GLOBAL_SLIDER_TICKS_PER_S))
                self._global_slider.setMaximum(int(t_max * _GLOBAL_SLIDER_TICKS_PER_S))
                self._global_slider.blockSignals(False)
            self._global_slider_row.setVisible(True)
            self._spans = [self._span(sync_table, info) for info in self._cells_info]
            spans = [span for span in self._spans if span is not None]
            if first and spans and self.on_pictures:
                self._current_timestamp = opening_time(spans)
            self.seek_synced(self._current_timestamp)
        else:
            self._spans = [None] * len(self._cells_info)
            self._global_slider_row.setVisible(False)
            self._update_footage()
        self._update_slider_rows()

    def set_own_sliders(self, shown: bool) -> None:
        """Show a slider under each picture also when there is shared time."""
        self._own_sliders = shown
        self._update_slider_rows()

    def set_overlays(self, cell_idx: int, overlays: list[Overlay]) -> None:
        """Replace the overlay list for *cell_idx*."""
        if 0 <= cell_idx < len(self._cells):
            self._cells[cell_idx].set_overlays(overlays)

    # ------------------------------------------------------------------
    # Qt overrides
    # ------------------------------------------------------------------

    def keyPressEvent(self, event) -> None:
        key = event.key()
        mod = event.modifiers()
        step = 10 if (mod & Qt.KeyboardModifier.ShiftModifier) else 1

        if key == Qt.Key.Key_Left:
            self._step(-step)
        elif key == Qt.Key.Key_Right:
            self._step(step)
        elif key == Qt.Key.Key_Space:
            self._toggle_play()
        elif key == Qt.Key.Key_Home:
            self._go_to_frame(0)
        elif key == Qt.Key.Key_End:
            self._go_to_end()
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Stop the background decoder — call before deleting the widget."""
        self._play_timer.stop()
        self._decoder.shutdown()

    @staticmethod
    def _span(sync_table, info) -> tuple[float, float] | None:
        start = sync_table.frame_to_global_time(0, info.shot_video_id)
        end = sync_table.frame_to_global_time(info.total_frames - 1, info.shot_video_id)
        return None if start is None or end is None else (start, end)

    def _timed(self) -> bool:
        return self._sync_table is not None

    def _update_slider_rows(self) -> None:
        shown = not self.on_pictures or self._own_sliders or not self._timed()
        for row in self._slider_rows:
            row.setVisible(shown)

    def _outside_notice(self, cell_idx: int, timestamp_s: float) -> str:
        """Why a camera has no picture at a time outside its recording, else ""."""
        span = self._spans[cell_idx]
        if span is None:
            return ""
        half_frame = 0.5 / max(self._cells_info[cell_idx].fps, 1.0)
        if timestamp_s < span[0] - half_frame:
            wait = span[0] - timestamp_s
            return (f"No picture: this camera starts at {span[0]:.3f} s, "
                    f"in {wait:.{1 if wait >= 0.1 else 3}f} s")
        if timestamp_s > span[1] + half_frame:
            return f"No picture: this camera ended at {span[1]:.3f} s"
        return ""

    def _time_range(self) -> tuple[float, float]:
        return (self._global_slider.minimum() / _GLOBAL_SLIDER_TICKS_PER_S,
                self._global_slider.maximum() / _GLOBAL_SLIDER_TICKS_PER_S)

    def _update_footage(self) -> None:
        if not self.on_pictures:
            return
        low, high = self._time_range()
        for cell, span in zip(self._cells, self._spans):
            if span is None or high <= low:
                cell.set_footage(None)
                continue
            cell.set_footage(tuple(
                min(max((t - low) / (high - low), 0.0), 1.0)
                for t in (*span, self._current_timestamp)))

    def _on_footage_clicked(self, fraction: float) -> None:
        low, high = self._time_range()
        self.seek_synced(low + fraction * (high - low))
        self.setFocus()

    def _set_label(self, cell_idx: int, text: str, *, frame: int | None = None,
                   badge: str = "", notice: str = "") -> None:
        """Say what a picture shows: *frame*, *badge* and *notice* on the picture,
        the full line *text* in its tooltip."""
        self._frame_labels[cell_idx].setText(text)
        if not self.on_pictures:
            return
        cell, name = self._cells[cell_idx], self._cells_info[cell_idx].label
        cell.set_texts(name if frame is None else f"{name} \u00b7 frame {frame}", badge, notice)
        tip = text if text.startswith(name) else f"{name} \u00b7 {text}"
        span = self._spans[cell_idx]
        if span is not None:
            low, high = self._time_range()
            tip += (f"\nRecorded {span[0]:.3f}\u2013{span[1]:.3f} s of the capture's "
                    f"{low:.3f}\u2013{high:.3f} s")
        cell.setToolTip(tip)

    def _set_cell_frame(self, cell_idx: int, frame_idx: int) -> None:
        """Clamp frame index, update slider/label immediately, request async decode."""
        info = self._cells_info[cell_idx]
        frame_idx = max(0, min(frame_idx, info.total_frames - 1))
        self._current_frames[cell_idx] = frame_idx
        self._sliders[cell_idx].setValue(frame_idx)
        notice = (self._outside_notice(cell_idx, self._current_timestamp)
                  if self.on_pictures else "")
        self._set_label(cell_idx, f"{frame_idx} / {info.total_frames - 1}",
                        frame=None if notice else frame_idx, notice=notice)
        if notice:
            self._cells[cell_idx].clear_frame()
        else:
            self._decoder.request(cell_idx, frame_idx)
        self.frame_changed.emit(cell_idx, frame_idx)

    def _on_cell_slider_moved(self, cell_idx: int, value: int) -> None:
        """User dragged a per-cell slider — focus that cell and seek it.

        In synced mode the slider position is converted to a global timestamp
        so that all cameras follow together (consistent with keyboard navigation).
        In independent mode only the dragged cell is seeked.
        """
        for i, cell in enumerate(self._cells):
            cell.set_selected(i == cell_idx)
        self._focused_cell = cell_idx
        if self._sync_table is not None:
            vid_id = self._cells_info[cell_idx].shot_video_id
            t = self._sync_table.frame_to_global_time(value, vid_id)
            if t is not None:
                self.seek_synced(t)
            else:
                self._set_cell_frame(cell_idx, value)
        else:
            self._set_cell_frame(cell_idx, value)
        self.setFocus()

    def _on_frame_ready(self, cell_idx: int, frame_idx: int, img) -> None:
        """Display *img* only if *frame_idx* is still the current frame."""
        if (self._current_frames[cell_idx] == frame_idx
                and not self._cells[cell_idx].notice):
            self._cells[cell_idx].set_frame(img)

    def _on_global_slider_moved(self, tick: int) -> None:
        """User dragged the global time slider — seek all cameras."""
        t = tick / _GLOBAL_SLIDER_TICKS_PER_S
        self.seek_synced(t)
        self.setFocus()

    def _update_global_slider(self, timestamp_s: float) -> None:
        """Sync global slider position to *timestamp_s* without re-triggering seek."""
        tick = int(timestamp_s * _GLOBAL_SLIDER_TICKS_PER_S)
        self._global_slider.blockSignals(True)
        self._global_slider.setValue(tick)
        self._global_slider.blockSignals(False)
        self._global_time_label.setText(f"{timestamp_s:.3f} s")
        self._update_footage()

    def _step(self, delta: int) -> None:
        if self._sync_table is not None:
            ref_fps = self._cells_info[0].fps if self._cells_info else 30.0
            self.seek_synced(self._current_timestamp + delta / max(ref_fps, 1.0))
        else:
            fc = self._focused_cell
            if 0 <= fc < len(self._cells):
                self.seek_camera(fc, self._current_frames[fc] + delta)

    def _toggle_play(self) -> None:
        self._playing = not self._playing
        if self._playing:
            ref_fps = self._cells_info[0].fps if self._cells_info else 30.0
            interval_ms = max(1, int(1000.0 / ref_fps))
            self._play_timer.start(interval_ms)
        else:
            self._play_timer.stop()

    def _go_to_frame(self, frame: int) -> None:
        if self._sync_table is not None:
            ref_fps = self._cells_info[0].fps if self._cells_info else 30.0
            self.seek_synced(frame / max(ref_fps, 1.0))
        else:
            self.seek_camera(self._focused_cell, frame)

    def _go_to_end(self) -> None:
        if self._sync_table is not None and self._cells_info:
            ref = self._cells_info[0]
            self.seek_synced((ref.total_frames - 1) / max(ref.fps, 1.0))
        elif 0 <= self._focused_cell < len(self._cells_info):
            info = self._cells_info[self._focused_cell]
            self.seek_camera(self._focused_cell, info.total_frames - 1)

    def _on_cell_clicked(self, cell_idx: int) -> None:
        for i, cell in enumerate(self._cells):
            cell.set_selected(i == cell_idx)
        self._focused_cell = cell_idx
        self.setFocus()

    def _on_play_tick(self) -> None:
        self._step(1)
        # Auto-stop at end of reference camera
        if self._cells_info:
            ref = self._cells_info[0]
            if self._sync_table is not None:
                if self._current_timestamp >= (ref.total_frames - 1) / max(ref.fps, 1.0):
                    self._toggle_play()
            else:
                fc = self._focused_cell
                if 0 <= fc < len(self._cells_info):
                    if self._current_frames[fc] >= self._cells_info[fc].total_frames - 1:
                        self._toggle_play()
