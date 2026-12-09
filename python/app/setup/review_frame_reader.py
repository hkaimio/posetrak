# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Stateful exact frame reader for interactive review of policy-timed videos.

For display only. Analysis, detection and anything that stores evidence use
``posetrak.analysis.native_source.NativeSource``, which verifies its hash around
every read and counts ordinals by decoding from the first frame. On recordings of
several gigabytes that costs seconds to minutes per frame. This reader gives up
part of that proof to answer within an interactive delay:

- the file is verified once, when first opened, against the ledger's source hash
  (``source_hash``); later changes are detected from file size and modification
  time only;
- a frame is identified by exact (PTS, time base) equality with its ledger row,
  not by a counted ordinal. Ledgers in which PTS does not name exactly one frame
  (timestamp resets, duplicates, several time bases) are refused.

Stepping backward costs a decode from the preceding keyframe, up to a whole
group of pictures, so each decoder keeps a few decoded frames: those recently
returned, and those passed last on the way to one, which are the frames just
before it. They are held by native ordinal for the one file the decoder has
verified, and dropped when it closes, which a change of the file causes.

Playback reads ascending ordinals, which decodes on without seeking. It limits
``max_width`` so that converting and drawing the images costs little enough to
leave the time to decoding.
"""

import threading
from bisect import bisect_left
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path

import av
from PySide6.QtCore import QThread, Signal

from posetrak.analysis.native_source import NativeSourceError, source_hash
from posetrak.analysis.native_video import frame_rotation, rotate, upright_size
from posetrak.detection.step_log import step
from posetrak.ffmpeg_log import silence_ffmpeg_log

# A target at most this many frames ahead is reached by decoding on; anything
# else seeks to the preceding keyframe. About half of a one second GOP at
# 120 frames/s, where the two cost the same on average.
MAX_FORWARD_FRAMES = 60
# A seek can land after the target when pictures preceding a keyframe in
# presentation order depend on the previous group, so retry this much earlier.
_SEEK_BACKOFF_S = (0, 2)
_DECODE_THREADS = 8
# Memory for the decoded frames of one video, half for returned frames and half
# for passed ones. Frames stay in the decoder's pixel format, half the size of
# BGR, and convert to the same pixels every time: eight 4K 8-bit 4:2:0 frames,
# or four 10-bit ones. The last returned frame is kept whatever its size.
FRAME_CACHE_BYTES = 100_000_000


class ReviewReadError(ValueError):
    """The requested frame cannot be shown as the ledger identifies it."""


class ReviewDecoder:
    """Open container and decode position of one video. Confined to one thread."""

    def __init__(self, path, ledger):
        self.path, self.ledger = Path(path), ledger
        self.label = self.path.stem  # names the camera in the step log
        self.on_check = None  # called with (bytes read, file size) while the file's hash is read
        self._verified = None  # (size, mtime_ns) of the file when it was verified
        self._pts = [row.pts for row in ledger.frames]
        self._container = self._stream = self._frames = self._position = self._stat = None
        self._rotation = None  # clockwise rotation the file states, read at its first frame
        self._shown, self._passed = OrderedDict(), OrderedDict()  # ordinal -> av.VideoFrame
        self._after_keyframe = False
        self._refusal = None
        self.max_width = None  # widest image read() returns; None: as decoded
        self.frame_size = None  # (width, height) of the video, once a frame is read
        if (len({(row.time_base, row.pts_segment) for row in ledger.frames}) != 1
                or any(b <= a for a, b in zip(self._pts, self._pts[1:]))):
            self._refusal = "Frame timestamps do not identify one frame each"

    @property
    def is_open(self):
        return self._container is not None

    @property
    def held_ordinals(self):
        """Ordinals that can be read without decoding."""
        return self._shown.keys() | self._passed.keys()

    def _file_stat(self):
        stat = self.path.stat()
        return stat.st_size, stat.st_mtime_ns

    def _refuse(self, reason):
        self._refusal = reason
        self.close()
        raise ReviewReadError(reason)

    def verify(self, cancelled=lambda: False, progress=None):
        """Check the file against the ledger, once: a later call (and :meth:`open`) does not check again while
        the file is as it was. A mismatch is final. *progress* is called with the bytes read and the file
        size while the file's hash is read (not at all if this computer noted it); it defaults to
        :attr:`on_check`."""
        if self._refusal:
            raise ReviewReadError(self._refusal)
        before = self._file_stat()
        if self._verified == before:
            return before
        expected = self.ledger.source_sha256
        try:
            with step(self.label, "file check"):
                found = source_hash(self.path, cancelled, expected, progress=progress or self.on_check)
        except NativeSourceError:
            self._refuse("Video file changed while it was being verified")
        if found != expected:
            self._refuse("Video file differs from the file the timing was made from")
        if self._file_stat() != before:
            self._refuse("Video file changed while it was being verified")
        self._verified = before
        return before

    def open(self, cancelled=lambda: False):
        """Verify the file against the ledger and open it. A mismatch is final."""
        before = self.verify(cancelled)
        with step(self.label, "decoder open"):
            container = av.open(str(self.path))
            stream = container.streams.video[self.ledger.stream_index]
            stream.thread_type = "AUTO"
            stream.codec_context.thread_count = _DECODE_THREADS
        self._container, self._stream, self._stat = container, stream, before

    def close(self):
        silence_ffmpeg_log()  # also covers the later collection of the codec context
        if self._container is not None:
            self._container.close()
        self._container = self._stream = self._frames = self._position = self._rotation = None
        self._shown.clear()
        self._passed.clear()

    def read(self, ordinal, cancelled=lambda: False):
        """Return the BGR image of native ordinal *ordinal*.

        Raises InterruptedError when *cancelled* turns true; the decode position
        is kept, so a following request ahead of it continues from there.
        """
        with step(self.label, "frame decode", str(ordinal)):
            frame = self._frame(ordinal, cancelled)
        self._keep(self._shown, ordinal, frame)
        if self._rotation is None:
            # Read once per open file: a frame's side data forms a reference cycle with the frame, which
            # then keeps its whole picture alive until the cyclic collector runs (gigabytes at 4K).
            self._rotation = frame_rotation(self._container, self._stream, frame, self.path)
        rotation = self._rotation
        width, height = self.frame_size = upright_size(rotation, frame.width, frame.height)
        limit = self.max_width
        if limit and width > limit:
            size = upright_size(rotation, limit, round(height * limit / width))
            frame = frame.reformat(*size, "bgr24", interpolation="FAST_BILINEAR")
        return rotate(frame.to_ndarray(format="bgr24"), rotation)

    def prefetch(self, ordinal, cancelled=lambda: False):
        """Decode *ordinal*, and the frames passed on the way, into the cache."""
        if ordinal not in self.held_ordinals:
            self._keep(self._passed, ordinal, self._frame(ordinal, cancelled))

    def _keep(self, cache, ordinal, frame):
        """Add to one half of the cache, dropping what was added to it longest ago."""
        count = max(1, FRAME_CACHE_BYTES // sum(plane.buffer_size for plane in frame.planes))
        share = count - count // 2 if cache is self._shown else count // 2
        cache[ordinal] = frame
        cache.move_to_end(ordinal)
        while len(cache) > share:
            cache.popitem(last=False)

    def _frame(self, ordinal, cancelled):
        """The decoded frame of *ordinal*, from the cache or the file."""
        silence_ffmpeg_log()
        if self._refusal:
            raise ReviewReadError(self._refusal)
        if not 0 <= ordinal < len(self._pts):
            raise ReviewReadError(f"No frame ledger row for ordinal {ordinal}")
        if not self.is_open:
            self.open(cancelled)
        elif self._file_stat() != self._stat:
            self._refuse("Video file changed after it was verified")
        for cache in (self._shown, self._passed):
            if ordinal in cache:
                return cache[ordinal]
        row = self.ledger.frames[ordinal]
        time_base = Fraction(row.time_base)  # the same in every row
        attempts = list(_SEEK_BACKOFF_S)
        if self._position is not None and 0 < ordinal - self._position <= MAX_FORWARD_FRAMES:
            attempts.insert(0, None)  # decode on from the current position
        try:
            for backoff in attempts:
                if backoff is not None:
                    self._position = None
                    self._after_keyframe = False
                    self._container.seek(row.pts - round(backoff / time_base),
                                         stream=self._stream, backward=True, any_frame=False)
                    self._frames = self._container.decode(self._stream)
                # next() rather than a for loop: leaving a for loop early must
                # not close the decode generator.
                while (frame := next(self._frames, None)) is not None:
                    if frame.pts is None:
                        continue
                    self._position = bisect_left(self._pts, frame.pts)
                    # Pictures output before the first keyframe after a seek may
                    # lack their references, so they are not kept.
                    self._after_keyframe |= bool(frame.key_frame)
                    exact = frame.time_base == time_base
                    if exact and frame.pts == row.pts:
                        return frame
                    if frame.pts > row.pts:
                        break
                    if (exact and self._after_keyframe
                            and self._pts[self._position] == frame.pts):
                        self._keep(self._passed, self._position, frame)
                    if cancelled():
                        raise InterruptedError("Review decode superseded")
        except (OSError, ValueError, av.FFmpegError) as error:
            if not isinstance(error, InterruptedError):
                self._frames = self._position = None
            raise
        raise ReviewReadError(f"No decoded frame has the timestamp of ordinal {ordinal}")


class ReviewReaderThread(QThread):
    """Decodes the latest requested ordinal of one video off the UI thread.

    A newer request cancels the decode in progress but never the one-time file
    verification, which would otherwise restart on every slider movement.

    After a step backward, the frame before the delivered one is decoded if the
    decoder does not hold it, so that a following step has less or nothing to
    wait for. A request for any other frame cancels that decode.
    """

    frame_ready = Signal(int, object)  # ordinal, BGR ndarray
    failed = Signal(int, str)          # ordinal, reason

    def __init__(self, decoder, parent=None):
        super().__init__(parent)
        self._decoder = decoder
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._pending = None
        self._stopping = False

    def request(self, ordinal):
        with self._lock:
            self._pending = ordinal
        self._wakeup.set()

    def stop(self):
        self._stopping = True
        self._wakeup.set()

    def _prefetch(self, ordinal):
        try:
            self._decoder.prefetch(
                ordinal, lambda: self._stopping or self._pending not in (None, ordinal))
        except (OSError, ValueError, av.FFmpegError):
            pass  # cancelled, or a request for the frame will report the failure

    def run(self):
        previous = None  # the last delivered ordinal
        try:
            while True:
                self._wakeup.wait()
                self._wakeup.clear()
                if self._stopping:
                    return
                with self._lock:
                    ordinal, self._pending = self._pending, None
                if ordinal is None:
                    continue
                try:
                    if not self._decoder.is_open:
                        self._decoder.open(lambda: self._stopping)
                    image = self._decoder.read(
                        ordinal, lambda: self._stopping or self._pending is not None)
                except InterruptedError:
                    continue
                except (OSError, ValueError, av.FFmpegError) as error:
                    self.failed.emit(ordinal, str(error))
                else:
                    self.frame_ready.emit(ordinal, image)
                    # Two frames: a camera following another one's step may skip one.
                    if previous is not None and 0 < previous - ordinal <= 2 and ordinal > 0:
                        self._prefetch(ordinal - 1)
                    previous = ordinal
        finally:
            self._decoder.close()
