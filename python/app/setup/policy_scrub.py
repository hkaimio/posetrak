# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Capture scrubber view for captures whose timing is a policy time map.

All cameras show their native frame nearest to one shared time. Time and frame
ordinal are related only through ``PolicyFrames``; there are no sync anchors and
no frame rates. Images come from ``ReviewDecoder``, one thread per camera. The
scrubber holds only each decoder's last frame, keyed by native ordinal; the legacy
frame cache is not used, as its index is an OpenCV file frame number.
``PolicyFrameService`` offers the same decoding to views built around
``FrameService``.

The time map is loaded and queried on the UI thread, because its inverse tables
belong to the thread that created it. Loading them takes seconds on long
captures, so the view first paints a "loading" state.
"""

import atexit
import math
from collections import OrderedDict

import cv2
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QLabel

from app.setup.multi_video_scrubber import _GLOBAL_SLIDER_TICKS_PER_S, MultiVideoScrubber
from app.setup.review_frame_reader import ReviewDecoder, ReviewReaderThread, ReviewReadError
from posetrak.db.sync_repository import POLICY, SyncConfigRepository, UnsupportedSyncFormat
from posetrak.sync.policy_frames import PolicyFrames

_LOAD_DELAY_MS = 50  # lets the loading state paint before the UI thread is busy
_KEPT_FRAMES = 8  # encoded frames per camera: stepping back and forth decodes nothing
_JPEG_QUALITY = 90


def describe_frame(timing, video_id, ordinal, count):
    """"ordinal / last · support" of a native frame; the support kind is information only."""
    estimate = timing.time_of_ordinal(video_id, ordinal)
    if not estimate.usable:
        support = f"no time: {estimate.reason}"
    elif estimate.support_kind == "unqualified":
        support = f"unqualified timing estimate ({str(estimate.reason).replace('_', ' ')})"
    else:
        support = str(estimate.support_kind)
    return f"{ordinal} / {count - 1} · {support}"


def capture_sync_config(conn, capture_id):
    """Return (config id, format) of the capture's timing, or None without one.

    The explicit selection wins; otherwise the oldest configuration is used.
    """
    row = conn.execute(
        "SELECT c.id FROM capture_sync_selections s JOIN sync_configs c "
        "ON c.id = s.sync_config_id AND c.shot_id = s.capture_id WHERE s.capture_id = ?",
        (capture_id,),
    ).fetchone() or conn.execute(
        "SELECT id FROM sync_configs WHERE shot_id = ? ORDER BY rowid", (capture_id,)
    ).fetchone()
    if row is None:
        return None
    return row[0], SyncConfigRepository(conn)._header(row[0])[1]


def policy_capture_view(conn, config, cells):
    """Return the widget showing a capture whose timing is not legacy anchors.

    A ``PolicyScrubber`` for a supported time map, otherwise a label saying why
    the capture cannot be shown.
    """
    config_id, fmt = config
    if fmt == POLICY:
        return PolicyScrubber(cells, conn, config_id)
    reason = str(UnsupportedSyncFormat(config_id, fmt, POLICY, consumer="Capture scrubber"))
    if "recording" in fmt:
        reason += ". Chaptered recordings are not supported here."
    label = QLabel(f"Cannot show this capture's timing. {reason}")
    label.setWordWrap(True)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return label


class _ReaderSet(QObject):
    """The per-camera reader threads, behind the scrubber's decoder interface."""

    frame_ready = Signal(int, int, object)  # cell index, ordinal, BGR ndarray
    failed = Signal(int, int, str)          # cell index, ordinal, reason

    def __init__(self, parent=None):
        super().__init__(parent)
        self._readers = {}
        # A QThread still running at interpreter exit aborts the process, so the
        # readers of a view that was never shut down are stopped there.
        atexit.register(self.shutdown)

    def start(self):
        pass  # readers start when the timing is known

    def add(self, cell_idx, decoder):
        reader = ReviewReaderThread(decoder, self)
        reader.frame_ready.connect(
            lambda ordinal, image, i=cell_idx: self.frame_ready.emit(i, ordinal, image))
        reader.failed.connect(
            lambda ordinal, reason, i=cell_idx: self.failed.emit(i, ordinal, reason))
        self._readers[cell_idx] = reader
        reader.start()

    def request(self, cell_idx, ordinal):
        if cell_idx in self._readers:
            self._readers[cell_idx].request(ordinal)

    def shutdown(self):
        for reader in self._readers.values():
            reader.stop()
        for reader in self._readers.values():
            reader.wait()
        self._readers.clear()
        atexit.unregister(self.shutdown)


class _EncodingDecoder(ReviewDecoder):
    """``ReviewDecoder`` whose frames are the display tuple of ``FrameService``,
    ``(jpeg, width, height, src_x, src_y, src_w, src_h)``, encoded on the reader thread."""

    def read(self, ordinal, cancelled=lambda: False):
        image = super().read(ordinal, cancelled)
        height, width = image.shape[:2]
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
        if not ok:
            raise ReviewReadError(f"Cannot encode the frame of ordinal {ordinal}")
        return data.tobytes(), width, height, 0, 0, width, height


class PolicyFrameService(QObject):
    """``app.pose.frame_service.FrameService`` for native frame ordinals.

    Frames come from ``ReviewDecoder``, which identifies each one by its ledger
    timestamp. They are whole frames at full resolution, so there are no region
    requests. A video outside the timing configuration is unavailable; a frame
    that cannot be shown is missing, and ``failure`` says why.
    """

    frame_ready = Signal(str, int)    # video id, ordinal
    frame_missing = Signal(str, int)  # video id, ordinal

    def __init__(self, cameras, ledgers, parent=None):
        super().__init__(parent)
        self._readers = _ReaderSet(self)
        self._readers.frame_ready.connect(self._on_decoded)
        self._readers.failed.connect(self._on_failed)
        self._videos = []  # reader index -> video id
        self._frames = {}
        self._pending = {}
        self._failures = {}
        for camera in cameras:
            video = camera["shot_video_id"]
            if video in ledgers:
                self._readers.add(len(self._videos),
                                  _EncodingDecoder(camera["file_path"], ledgers[video]))
                self._videos.append(video)

    def request(self, video, ordinal):
        """Ask for a frame; True if it is already held."""
        if ordinal in self._frames.get(video, ()):
            return True
        # Asking again for the frame being decoded would cancel and restart it.
        if (video in self._videos and (video, ordinal) not in self._failures
                and self._pending.get(video) != ordinal):
            self._pending[video] = ordinal
            self._readers.request(self._videos.index(video), ordinal)
        return False

    def _on_decoded(self, index, ordinal, result):
        if index >= len(self._videos):
            return  # delivered after shutdown
        video = self._videos[index]
        frames = self._frames.setdefault(video, OrderedDict())
        frames[ordinal] = result
        while len(frames) > _KEPT_FRAMES:
            frames.popitem(last=False)
        if self._pending.get(video) == ordinal:
            del self._pending[video]
        self.frame_ready.emit(video, ordinal)

    def _on_failed(self, index, ordinal, reason):
        if index >= len(self._videos):
            return
        video = self._videos[index]
        self._failures[video, ordinal] = reason
        if self._pending.get(video) == ordinal:
            del self._pending[video]
        self.frame_missing.emit(video, ordinal)

    def get(self, video, ordinal):
        return self._frames.get(video, {}).get(ordinal)

    def get_region(self, video, ordinal):
        return None

    def request_region(self, video, ordinal, rect, scale):
        pass

    def is_missing(self, video, ordinal):
        return (video, ordinal) in self._failures

    def is_unavailable(self, video):
        return video not in self._videos

    def failure(self, video, ordinal):
        if video not in self._videos:
            return "not in the timing configuration"
        return self._failures.get((video, ordinal))

    def shutdown(self):
        self._readers.shutdown()
        self._videos = []


class PolicyScrubber(MultiVideoScrubber):
    """``MultiVideoScrubber`` driven by a policy time map.

    Arrow keys step the focused camera by native frames and the others follow its
    time. Playback is not provided. ``current_frames`` holds None for a camera
    that has no frame at the current time.
    """

    def __init__(self, cells_info, conn, config_id, parent=None):
        super().__init__(cells_info, cache=None, parent=parent)
        self.config_id = config_id
        self._conn = conn
        self._range_s = (0.0, 0.0)
        self._lengths = [0] * len(cells_info)
        self._current_frames = [None] * len(cells_info)
        self._decoder.failed.connect(self._on_frame_failed)
        for i in range(len(cells_info)):
            self._frame_labels[i].setWordWrap(True)
            self._set_label(i, "loading timing")
        self._status = QLabel("Loading timing…")
        self._status.setWordWrap(True)
        self.layout().addWidget(self._status)
        self._load_timer = QTimer(self)
        self._load_timer.setSingleShot(True)
        self._load_timer.timeout.connect(self.load_timing)
        self._load_timer.start(_LOAD_DELAY_MS)

    def _make_decoder(self):
        return _ReaderSet(self)

    @property
    def time_range_s(self):
        """Shared-time span of the cameras' timed frames."""
        return self._range_s

    def load_timing(self) -> None:
        """Load the time map, start the readers and show the first shared time."""
        self._load_timer.stop()
        if self._sync_table is not None:
            return
        try:
            timing = PolicyFrames(SyncConfigRepository(self._conn).load_policy(self.config_id))
        except ValueError as error:
            self._status.setText(f"Cannot show this capture's timing. {error}")
            for i in range(len(self._cells_info)):
                self._set_label(i, "no timing")
            return
        ledgers = {v.video_id: v.ledger for v in timing.policy.configuration.videos}
        times = []
        for i, info in enumerate(self._cells_info):
            ledger = ledgers.get(info.shot_video_id)
            if ledger is None:
                self._set_label(i, "not in the timing configuration")
                continue
            self._lengths[i] = len(ledger.frames)
            self._sliders[i].setMaximum(self._lengths[i] - 1)
            self._decoder.add(i, ReviewDecoder(info.file_path, ledger))
            # Mapped time increases with the ordinal, so the first timed
            # frame from each end bounds the camera's span.
            for ordinals in (range(self._lengths[i]), reversed(range(self._lengths[i]))):
                for ordinal in ordinals:
                    time_s = timing.frame_to_global_time(ordinal, info.shot_video_id)
                    if time_s is not None:
                        times.append(time_s)
                        break
        if not times:
            self._status.setText("This timing configuration has no frames with a shared-time estimate.")
            return
        self._sync_table = timing
        low = math.ceil(min(times) * _GLOBAL_SLIDER_TICKS_PER_S)
        high = max(low, math.floor(max(times) * _GLOBAL_SLIDER_TICKS_PER_S))
        self._range_s = (low / _GLOBAL_SLIDER_TICKS_PER_S, high / _GLOBAL_SLIDER_TICKS_PER_S)
        self._global_slider.blockSignals(True)
        self._global_slider.setRange(low, high)
        self._global_slider.blockSignals(False)
        self._global_slider_row.setVisible(True)
        self._status.hide()
        self.seek_synced(self._range_s[0])

    # -- navigation -----------------------------------------------------

    def _ordinal_at(self, cell_idx, timestamp_s):
        estimate = self._sync_table.ordinal_at_time(
            self._cells_info[cell_idx].shot_video_id, timestamp_s)
        return estimate.frame_address.ordinal if estimate.usable else None

    def seek_synced(self, timestamp_s: float, *, keep_cell: int | None = None) -> None:
        if self._sync_table is None:
            return
        self._current_timestamp = timestamp_s
        for i in range(len(self._cells_info)):
            if i != keep_cell and self._lengths[i]:
                self._set_cell_frame(i, self._ordinal_at(i, timestamp_s))
        self._update_global_slider(timestamp_s)

    def _go_to_ordinal(self, cell_idx, ordinal):
        """Show *ordinal* in one camera and move the others to its time."""
        if self._sync_table is None or not self._lengths[cell_idx]:
            return
        ordinal = max(0, min(ordinal, self._lengths[cell_idx] - 1))
        estimate = self._sync_table.time_of_ordinal(
            self._cells_info[cell_idx].shot_video_id, ordinal)
        if estimate.usable:
            self.seek_synced(estimate.time_s, keep_cell=cell_idx)
        self._set_cell_frame(cell_idx, ordinal)

    def _set_cell_frame(self, cell_idx, frame_idx) -> None:
        if frame_idx == self._current_frames[cell_idx]:
            if frame_idx is None:
                self._set_label(cell_idx, "no frame")
            return
        self._current_frames[cell_idx] = frame_idx
        if frame_idx is None:
            self._cells[cell_idx].clear_frame()
            self._set_label(cell_idx, "no frame")
            return
        self._sliders[cell_idx].setValue(frame_idx)
        self._set_label(cell_idx, self._describe(cell_idx, frame_idx, "loading"))
        self._decoder.request(cell_idx, frame_idx)
        self.frame_changed.emit(cell_idx, frame_idx)

    def _on_cell_slider_moved(self, cell_idx: int, value: int) -> None:
        self._on_cell_clicked(cell_idx)
        self._go_to_ordinal(cell_idx, value)

    def _step(self, delta: int) -> None:
        """Step the focused camera, or the first one with a frame, by *delta* frames."""
        for i in (self._focused_cell, *range(len(self._cells_info))):
            if self._current_frames[i] is not None:
                self._go_to_ordinal(i, self._current_frames[i] + delta)
                return

    def _go_to_frame(self, frame: int) -> None:
        self.seek_synced(self._range_s[0])  # Home

    def _go_to_end(self) -> None:
        self.seek_synced(self._range_s[1])

    def _toggle_play(self) -> None:
        pass  # exact decoding does not keep up with playback

    # -- display --------------------------------------------------------

    def _describe(self, cell_idx, ordinal, state=None):
        text = describe_frame(self._sync_table, self._cells_info[cell_idx].shot_video_id,
                              ordinal, self._lengths[cell_idx])
        return f"{text} · {state}" if state else text

    def _set_label(self, cell_idx, text):
        self._frame_labels[cell_idx].setText(f"{self._cells_info[cell_idx].label} · {text}")

    def _on_frame_ready(self, cell_idx: int, frame_idx: int, img) -> None:
        if self._current_frames[cell_idx] == frame_idx:
            self._cells[cell_idx].set_frame(img)
            self._set_label(cell_idx, self._describe(cell_idx, frame_idx))

    def _on_frame_failed(self, cell_idx: int, frame_idx: int, reason: str) -> None:
        if self._current_frames[cell_idx] == frame_idx:
            self._cells[cell_idx].clear_frame()
            self._set_label(cell_idx, self._describe(cell_idx, frame_idx, reason))

    def shutdown(self) -> None:
        self._load_timer.stop()
        super().shutdown()
