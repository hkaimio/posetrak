# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Capture scrubber view for captures whose timing is a policy time map.

All cameras show their native frame nearest to one shared time. Time and frame
ordinal are related only through ``PolicyFrames``; there are no sync anchors and
no frame rates. Images come from ``ReviewDecoder``, one thread per camera, which
holds recently decoded frames by native ordinal; the legacy frame cache is not
used, as its index is an OpenCV file frame number.
``PolicyFrameService`` offers the same decoding to views built around
``FrameService``.

``PolicyPlayback`` plays both kinds of view in shared time. A time is chosen
from the wall clock, every camera's frame for it is asked from the same readers
that serve scrubbing, and it is shown when all of them have arrived, so the
cameras never show different times. The frames of the following time are asked
for before the shown ones are drawn. Frames between two shown steps are not
drawn but must still be decoded, so a machine that decodes slower than the
recording cannot catch up by showing less: the time between two shown steps is
bounded and playback runs slower than real time instead. Images are reduced to
``PLAY_WIDTH`` while playing.

The time map is loaded and queried on the UI thread, because its inverse tables
belong to the thread that created it. Loading them takes seconds on long
captures, so the view first paints a "loading" state.
"""

import atexit
import math
import time
from collections import OrderedDict, deque

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QImage, qRgba
from PySide6.QtWidgets import QCheckBox, QLabel, QPushButton, QVBoxLayout, QWidget

from app.pose.video_canvas import label_to_color
from app.setup.multi_video_scrubber import (
    _GLOBAL_SLIDER_TICKS_PER_S,
    MultiVideoScrubber,
    opening_time,
)
from app.setup.review_frame_reader import ReviewDecoder, ReviewReaderThread, ReviewReadError
from posetrak.db.seg_revisions import FrameIdentity, MaskWindows, display_refusal, display_run
from posetrak.db.sync_repository import POLICY, SyncConfigRepository, UnsupportedSyncFormat
from posetrak.sync.policy_frames import PolicyFrames

# Time map format written before the current one; no reader accepts it.
OLD_POLICY = "policy-time-map-v1"
_LOAD_DELAY_MS = 50  # lets the loading state paint before the UI thread is busy
_KEPT_FRAMES = 8  # encoded frames per camera: stepping back and forth decodes nothing
_JPEG_QUALITY = 90
# Widest image decoded while playing. Converting, encoding and drawing whole 4K
# images of three cameras leaves a third of the pictures per second of this width.
PLAY_WIDTH = 960
_PLAY_TICK_S = 1 / 30  # shortest time between two shown steps
# Longest shared time between two shown steps, so a second of recording is shown
# in at least ten pictures: a machine that cannot keep up plays slower instead of
# showing ever fewer pictures. Well below the reader's forward walk limit, so
# playing does not seek.
_PLAY_MAX_STEP_S = 0.1
_PLAY_RATE_WINDOW_S = 2.0  # the achieved speed is measured over this long
PLAY_TEXT, PAUSE_TEXT = "\u25b6 Play", "\u23f8 Pause"
_SUPPORT_WORDS = {"observed": "wand seen", "predicted": "estimated",
                  "unqualified": "estimated, long gap"}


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


def policy_capture_view(conn, config, cells, new_wand_sync=None):
    """Return the widget showing a capture whose timing is not legacy anchors.

    A ``PolicyScrubber`` for a supported time map, otherwise a widget saying why
    the capture cannot be shown. For an outdated time map it has a button calling
    *new_wand_sync*, if one is given.
    """
    config_id, fmt = config
    if fmt == POLICY:
        return PolicyScrubber(cells, conn, config_id)
    if fmt == OLD_POLICY:
        return _old_timing_view(new_wand_sync)
    reason = str(UnsupportedSyncFormat(config_id, fmt, POLICY, consumer="Capture scrubber"))
    if "recording" in fmt:
        reason += ". Chaptered recordings are not supported here."
    label = QLabel(f"Cannot show this capture's timing. {reason}")
    label.setWordWrap(True)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return label


def _old_timing_view(new_wand_sync):
    view = QWidget()
    layout = QVBoxLayout(view)
    layout.addStretch()
    label = QLabel(
        "This timing was made by an older version of PoseTrak. Analyse the wand again, "
        "then select the new timing under “Solutions…”.")
    label.setWordWrap(True)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.addWidget(label)
    if new_wand_sync is not None:
        button = QPushButton("Create wand sync…")
        button.clicked.connect(lambda _checked: new_wand_sync())
        layout.addWidget(button, 0, Qt.AlignmentFlag.AlignHCenter)
    layout.addStretch()
    return view


class PolicyPlayback(QObject):
    """The clock of playback in shared time.

    ``request(time_s)`` asks for the frames of a shared time and returns the keys
    of those not held yet; the owner reports each with ``arrived``, or calls
    ``stop`` with the reason it cannot be shown. ``present(time_s)`` shows a time
    whose frames have all arrived.
    """

    status = Signal(str)   # achieved speed, while playing
    stopped = Signal(str)  # playback ended; the reason it was refused, or ""

    def __init__(self, request, present, parent=None):
        super().__init__(parent)
        self._request, self._present = request, present
        self.is_playing = self.presenting = False
        self._pausing = False
        self._waiting = set()
        self._next_s = self._end_s = self._asked_at = 0.0
        self._shown = deque()  # (wall time, shared time) of recent steps
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._advance)

    def start(self, time_s, end_s):
        """Play from the shared time *time_s* to *end_s*."""
        self.is_playing, self._pausing = True, False
        self._end_s = end_s
        self._shown.clear()
        self.status.emit("Playing at reduced resolution")
        self._asked_at = time.monotonic()
        self._ask(min(time_s, end_s))

    def pause(self):
        """Stop once the step being decoded is shown, so that the readers stand on
        the shown frames. A second call stops at once."""
        if self._pausing:
            self.stop()
        self._pausing = True

    def stop(self, reason=""):
        if not self.is_playing:
            return
        self.is_playing = False
        self._waiting = set()
        self._timer.stop()
        self.stopped.emit(reason)

    def arrived(self, key):
        if key in self._waiting:
            self._waiting.remove(key)
            if not self._waiting:
                self._schedule()

    def awaits(self, key):
        return key in self._waiting

    def _ask(self, time_s):
        self._next_s = time_s
        waiting = self._request(time_s)
        if self.is_playing:
            self._waiting = waiting
            if not waiting:
                self._schedule()

    def _schedule(self):
        wait_s = self._asked_at + _PLAY_TICK_S - time.monotonic()
        self._timer.start(max(0, round(1000 * wait_s)))

    def _advance(self):
        shown_s, now = self._next_s, time.monotonic()
        last = self._pausing or shown_s >= self._end_s
        if not last:
            following = shown_s + min(now - self._asked_at, _PLAY_MAX_STEP_S)
            self._asked_at = now
            self._ask(min(following, self._end_s))
            if not self.is_playing:
                return  # the following frames are refused
        self.presenting = True
        try:
            self._present(shown_s)
        finally:
            self.presenting = False
        if last:
            self.stop()
        else:
            self._report(now, shown_s)

    def _report(self, now, shown_s):
        self._shown.append((now, shown_s))
        while now - self._shown[0][0] > _PLAY_RATE_WINDOW_S:
            self._shown.popleft()
        wall_s = now - self._shown[0][0]
        if wall_s < _PLAY_RATE_WINDOW_S / 2:
            return
        speed = (shown_s - self._shown[0][1]) / wall_s
        text = (f"Playing at {speed:.1f}x \u00b7 {(len(self._shown) - 1) / wall_s:.0f} "
                "pictures/s \u00b7 reduced resolution")
        if speed < 0.95:
            text += " \u00b7 this computer does not keep up"
        self.status.emit(text)


class _ReaderSet(QObject):
    """The per-camera reader threads, behind the scrubber's decoder interface."""

    frame_ready = Signal(int, int, object)  # cell index, ordinal, BGR ndarray
    failed = Signal(int, int, str)          # cell index, ordinal, reason

    def __init__(self, parent=None):
        super().__init__(parent)
        self._readers = {}
        self._decoders = []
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
        self._decoders.append(decoder)
        reader.start()

    def set_max_width(self, width):
        """Widest image decoded from now on; None: full resolution."""
        for decoder in self._decoders:
            decoder.max_width = width

    def request(self, cell_idx, ordinal):
        if cell_idx in self._readers:
            self._readers[cell_idx].request(ordinal)

    def shutdown(self):
        for reader in self._readers.values():
            reader.stop()
        for reader in self._readers.values():
            reader.wait()
        self._readers.clear()
        self._decoders.clear()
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
        return data.tobytes(), width, height, 0, 0, *self.frame_size


class PolicyFrameService(QObject):
    """``app.pose.frame_service.FrameService`` for native frame ordinals.

    Frames come from ``ReviewDecoder``, which identifies each one by its ledger
    timestamp. They are whole frames, at full resolution except while
    ``set_max_width`` limits them, so there are no region requests. A video
    outside the timing configuration is unavailable; a frame that cannot be shown
    is missing, and ``failure`` says why.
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
        self._max_width = None
        for camera in cameras:
            video = camera["shot_video_id"]
            if video in ledgers:
                self._readers.add(len(self._videos),
                                  _EncodingDecoder(camera["file_path"], ledgers[video]))
                self._videos.append(video)

    def set_max_width(self, width):
        """Limit the images decoded from now on; None: full resolution, and a
        held reduced image no longer satisfies a request."""
        self._max_width = width
        self._readers.set_max_width(width)

    def request(self, video, ordinal):
        """Ask for a frame; True if it is already held."""
        held = self.get(video, ordinal)
        if held is not None and (self._max_width or held[1] >= held[5]):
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


class _MaskOverlay:
    """A segmentation label mask drawn over the frame of a ``CameraCell``, stretched to it.

    Masks are stored smaller than the video; Qt scales the indexed image to the drawn frame, so no
    video-sized image is made.
    """

    _COLOURS = [qRgba(0, 0, 0, 0)] + [qRgba(*label_to_color(i), 115) for i in range(1, 256)]

    def __init__(self):
        self.image = None  # QImage of the mask of the frame shown; None: nothing to draw

    def set_mask(self, blob) -> None:
        self.image = None
        if blob is None:
            return
        mask = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_UNCHANGED)
        if mask is None:
            return
        mask = np.ascontiguousarray(mask if mask.ndim == 2 else mask[:, :, 0])
        height, width = mask.shape
        image = QImage(mask.data, width, height, width, QImage.Format.Format_Indexed8)
        image.setColorTable(self._COLOURS)
        self.image = image.copy()  # owns its pixels

    def paint(self, painter, frame_w, frame_h, cell_w, cell_h) -> None:
        if self.image is not None:
            painter.drawImage(QRect(0, 0, cell_w, cell_h), self.image)

    def mouse_press(self, x_px, y_px) -> None:
        pass

    mouse_move = mouse_release = mouse_press


class PolicyScrubber(MultiVideoScrubber):
    """``MultiVideoScrubber`` driven by a policy time map.

    Arrow keys step the focused camera by native frames and the others follow its
    time. Play and Space play in shared time from the current one; any seek stops
    playback. ``current_frames`` holds None for a camera that has no frame at the
    current time.
    """

    can_play = True
    can_show_segmentation = True

    def __init__(self, cells_info, conn, config_id, parent=None):
        super().__init__(cells_info, cache=None, parent=parent)
        self.config_id = config_id
        self._conn = conn
        self._range_s = (0.0, 0.0)
        self._lengths = [0] * len(cells_info)
        self._current_frames = [None] * len(cells_info)
        self._decoder.failed.connect(self._on_frame_failed)
        self._play_images = {}  # (cell, ordinal) -> image decoded for playback
        self._playback = PolicyPlayback(self._request_play, self._present_play, self)
        self._playback.stopped.connect(self._on_play_stopped)
        self._play_btn = QPushButton(PLAY_TEXT)
        self._play_btn.setToolTip("Play in real time (Space)")
        self._play_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._play_btn.clicked.connect(self._on_play_clicked)
        self._play_btn.setVisible(self.can_play)
        self._global_slider_row.layout().insertWidget(0, self._play_btn)
        self._play_status = QLabel()
        self._play_status.setWordWrap(True)
        self._play_status.hide()
        self._playback.status.connect(self._show_play_status)
        # Segmentation: off until load_timing has found masks numbered by native ordinal.
        self._seg_runs = {}  # cell -> segmentation run shown over it
        self._seg_overlays = {}  # cell -> _MaskOverlay
        self._seg_windows = MaskWindows(conn)
        self._seg_check = QCheckBox("Segmentation")
        self._seg_check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._seg_check.setEnabled(False)
        self._seg_check.setVisible(self.can_show_segmentation)
        self._seg_check.toggled.connect(self._on_seg_toggled)
        self._global_slider_row.layout().addWidget(self._seg_check)
        self._seg_status = QLabel()
        self._seg_status.setWordWrap(True)
        self._seg_status.hide()
        for i in range(len(cells_info)):
            self._frame_labels[i].setWordWrap(True)
            self._set_label(i, "loading timing", notice="Loading timing\u2026")
        self._update_slider_rows()
        self._status = QLabel("Loading timing…")
        self._status.setWordWrap(True)
        self.layout().addWidget(self._status)
        self.layout().addWidget(self._play_status)
        self.layout().addWidget(self._seg_status)
        self._load_timer = QTimer(self)
        self._load_timer.setSingleShot(True)
        self._load_timer.timeout.connect(self.load_timing)
        self._load_timer.start(_LOAD_DELAY_MS)

    def _make_decoder(self):
        return _ReaderSet(self)

    def _timed(self) -> bool:
        return True  # shown only for a time map; no sliders appear while it loads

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
                self._set_label(i, "no timing", notice="No timing")
            return
        ledgers = {v.video_id: v.ledger for v in timing.policy.configuration.videos}
        for i, info in enumerate(self._cells_info):
            ledger = ledgers.get(info.shot_video_id)
            if ledger is None:
                self._set_label(i, "not in the timing configuration",
                                notice="Not in the timing configuration")
                continue
            self._lengths[i] = len(ledger.frames)
            self._sliders[i].setMaximum(self._lengths[i] - 1)
            self._decoder.add(i, ReviewDecoder(info.file_path, ledger))
            # Mapped time increases with the ordinal, so the first timed
            # frame from each end bounds the camera's span.
            ends = []
            for ordinals in (range(self._lengths[i]), reversed(range(self._lengths[i]))):
                for ordinal in ordinals:
                    time_s = timing.frame_to_global_time(ordinal, info.shot_video_id)
                    if time_s is not None:
                        ends.append(time_s)
                        break
            if ends:
                self._spans[i] = (ends[0], ends[1])
        spans = [span for span in self._spans if span is not None]
        if not spans:
            self._status.setText(
                "This timing configuration has no frames with a shared-time estimate.")
            return
        times = [t for span in spans for t in span]
        self._sync_table = timing
        low = math.ceil(min(times) * _GLOBAL_SLIDER_TICKS_PER_S)
        high = max(low, math.floor(max(times) * _GLOBAL_SLIDER_TICKS_PER_S))
        self._range_s = (low / _GLOBAL_SLIDER_TICKS_PER_S, high / _GLOBAL_SLIDER_TICKS_PER_S)
        self._global_slider.blockSignals(True)
        self._global_slider.setRange(low, high)
        self._global_slider.blockSignals(False)
        self._global_slider_row.setVisible(True)
        self._status.hide()
        if self.can_show_segmentation:
            self._find_segmentation()
        first = self._range_s[0]
        if self.on_pictures:
            # Rounded up to a slider step, so that the frame starting there is shown.
            first = (math.ceil(opening_time(spans) * _GLOBAL_SLIDER_TICKS_PER_S)
                     / _GLOBAL_SLIDER_TICKS_PER_S)
        self.seek_synced(first)
        for i, length in enumerate(self._lengths):
            if length and self._current_frames[i] is None:
                self._show_no_frame(i)

    # -- segmentation ---------------------------------------------------

    def _find_segmentation(self) -> None:
        refusals = []
        for i, info in enumerate(self._cells_info):
            if not self._lengths[i]:
                continue
            run_id = display_run(self._conn, info.shot_video_id, FrameIdentity.NATIVE_ORDINAL)
            if run_id is not None:
                self._seg_runs[i] = run_id
                self._seg_overlays[i] = _MaskOverlay()
                self._cells[i].set_overlays([self._seg_overlays[i]])
            refusal = display_refusal(self._conn, info.shot_video_id, FrameIdentity.NATIVE_ORDINAL)
            if refusal:
                refusals.append(f"{info.label}: {refusal}")
        if refusals:
            self._seg_status.setText("Segmentation not shown. " + " ".join(refusals))
            self._seg_status.show()
            self._seg_check.setToolTip(self._seg_status.text())
        self._seg_check.setEnabled(bool(self._seg_runs))
        self._seg_check.setChecked(bool(self._seg_runs))

    def _mask(self, cell_idx, ordinal):
        """The stored mask of exactly this frame of a camera, or None."""
        run_id = self._seg_runs.get(cell_idx)
        if run_id is None:
            return None
        return self._seg_windows.blob(run_id, self._cells_info[cell_idx].shot_video_id, ordinal)

    def _show_image(self, cell_idx, ordinal, image) -> None:
        """Show a frame with its own mask: both change in the same repaint."""
        overlay = self._seg_overlays.get(cell_idx)
        if overlay is not None:
            overlay.set_mask(self._mask(cell_idx, ordinal) if self._seg_check.isChecked() else None)
        self._cells[cell_idx].set_frame(image)

    def _on_seg_toggled(self, checked) -> None:
        self._seg_windows.clear()
        for i, overlay in self._seg_overlays.items():
            ordinal = self._current_frames[i]
            if ordinal is None:
                continue
            overlay.set_mask(self._mask(i, ordinal) if checked else None)
            self._cells[i].update()
            self._show_frame_text(i, ordinal)

    # -- navigation -----------------------------------------------------

    def _ordinal_at(self, cell_idx, timestamp_s):
        estimate = self._sync_table.ordinal_at_time(
            self._cells_info[cell_idx].shot_video_id, timestamp_s)
        return estimate.frame_address.ordinal if estimate.usable else None

    def seek_synced(self, timestamp_s: float, *, keep_cell: int | None = None) -> None:
        if self._sync_table is None:
            return
        self._playback.stop()
        self._seg_windows.clear()  # a seek shows the masks as they are now
        self._current_timestamp = timestamp_s
        self._update_global_slider(timestamp_s)
        for i in range(len(self._cells_info)):
            if i != keep_cell and self._lengths[i]:
                self._set_cell_frame(i, self._ordinal_at(i, timestamp_s))

    def _go_to_ordinal(self, cell_idx, ordinal):
        """Show *ordinal* in one camera and move the others to its time."""
        if self._sync_table is None or not self._lengths[cell_idx]:
            return
        self._playback.stop()
        ordinal = max(0, min(ordinal, self._lengths[cell_idx] - 1))
        estimate = self._sync_table.time_of_ordinal(
            self._cells_info[cell_idx].shot_video_id, ordinal)
        if estimate.usable:
            self.seek_synced(estimate.time_s, keep_cell=cell_idx)
        self._set_cell_frame(cell_idx, ordinal)

    def _set_cell_frame(self, cell_idx, frame_idx) -> None:
        if frame_idx == self._current_frames[cell_idx]:
            if frame_idx is None:
                self._show_no_frame(cell_idx)
            return
        self._current_frames[cell_idx] = frame_idx
        if frame_idx is None:
            self._cells[cell_idx].clear_frame()
            self._show_no_frame(cell_idx)
            return
        self._sliders[cell_idx].setValue(frame_idx)
        self._show_frame_text(cell_idx, frame_idx, "loading")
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

    # -- playback -------------------------------------------------------

    def _toggle_play(self) -> None:
        if self._playback.is_playing:
            self._playback.pause()
        elif self.can_play and self._sync_table is not None:
            self._decoder.set_max_width(PLAY_WIDTH)
            self._seg_windows.clear()
            self._play_btn.setText(PAUSE_TEXT)
            self._playback.start(self._current_timestamp, self._range_s[1])

    def _on_play_clicked(self) -> None:
        self.setFocus()
        self._toggle_play()

    def _request_play(self, time_s) -> set:
        waiting = set()
        for i in range(len(self._cells_info)):
            ordinal = self._ordinal_at(i, time_s) if self._lengths[i] else None
            if ordinal is not None:
                waiting.add((i, ordinal))
                self._decoder.request(i, ordinal)
        return waiting

    def _present_play(self, time_s) -> None:
        self._current_timestamp = time_s
        self._update_global_slider(time_s)
        for i in range(len(self._cells_info)):
            if not self._lengths[i]:
                continue
            ordinal = self._ordinal_at(i, time_s)
            self._current_frames[i] = ordinal
            if ordinal is None:
                self._cells[i].clear_frame()
                self._show_no_frame(i)
                continue
            self._sliders[i].setValue(ordinal)
            self._show_frame_text(i, ordinal)
            self._show_image(i, ordinal, self._play_images[i, ordinal])
            self.frame_changed.emit(i, ordinal)
            for key in [k for k in self._play_images if k[0] == i and k[1] < ordinal]:
                del self._play_images[key]

    def _show_play_status(self, text) -> None:
        self._play_status.setText(text)
        self._play_status.setVisible(bool(text))

    def _on_play_stopped(self, reason) -> None:
        """Return to full resolution on whatever frames are shown."""
        self._play_btn.setText(PLAY_TEXT)
        self._show_play_status(f"Playback stopped: {reason}" if reason else "")
        self._play_images.clear()
        self._decoder.set_max_width(None)
        for i, ordinal in enumerate(self._current_frames):
            if ordinal is not None:
                self._decoder.request(i, ordinal)

    def hideEvent(self, event) -> None:
        self._playback.stop()
        super().hideEvent(event)

    # -- display --------------------------------------------------------

    def _describe(self, cell_idx, ordinal, state=None):
        video = self._cells_info[cell_idx].shot_video_id
        text = describe_frame(self._sync_table, video, ordinal, self._lengths[cell_idx])
        if self.on_pictures:
            estimate = self._sync_table.time_of_ordinal(video, ordinal)
            if estimate.usable:
                text = (f"{ordinal} / {self._lengths[cell_idx] - 1} \u00b7 "
                        f"{_SUPPORT_WORDS[str(estimate.support_kind)]}")
        if self._missing_mask(cell_idx, ordinal):
            text += " \u00b7 no mask"
        return f"{text} · {state}" if state else text

    def _missing_mask(self, cell_idx, ordinal) -> bool:
        return self._seg_check.isChecked() and self._mask(cell_idx, ordinal) is None

    def _show_frame_text(self, cell_idx, ordinal, state=None, notice="") -> None:
        badge = "" if notice else state or (
            "no mask" if self._missing_mask(cell_idx, ordinal) else "")
        self._set_label(cell_idx, self._describe(cell_idx, ordinal, state or notice or None),
                        frame=ordinal, badge=badge, notice=notice)

    def _show_no_frame(self, cell_idx) -> None:
        self._set_label(cell_idx, "no frame", notice=self._outside_notice(
            cell_idx, self._current_timestamp) or "No frame")

    def _set_label(self, cell_idx, text, **shown):
        super()._set_label(cell_idx, f"{self._cells_info[cell_idx].label} · {text}", **shown)

    def _on_frame_ready(self, cell_idx: int, frame_idx: int, img) -> None:
        if self._playback.awaits((cell_idx, frame_idx)):
            self._play_images[cell_idx, frame_idx] = img  # shown with the other cameras
            self._playback.arrived((cell_idx, frame_idx))
        if self._current_frames[cell_idx] == frame_idx:
            self._show_frame_text(cell_idx, frame_idx)
            self._show_image(cell_idx, frame_idx, img)

    def _on_frame_failed(self, cell_idx: int, frame_idx: int, reason: str) -> None:
        if self._playback.awaits((cell_idx, frame_idx)):
            self._playback.stop(
                f"{self._cells_info[cell_idx].label} frame {frame_idx}: {reason}")
        if self._current_frames[cell_idx] == frame_idx:
            self._cells[cell_idx].clear_frame()
            self._show_frame_text(cell_idx, frame_idx, notice=reason)

    def shutdown(self) -> None:
        self._load_timer.stop()
        self._playback.stop()
        super().shutdown()
