# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Source-qualified presentation ordinals with an exact sequential seek fallback."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass, replace
from fractions import Fraction
import logging
from pathlib import Path
from queue import Empty, SimpleQueue
import threading
import time
from typing import Protocol

import av

from .native_video import FrameIdentity, SeekMissed, VideoFrames, file_view
from .decoder_configuration import (
    DecoderConfiguration,
    require_decoder_configuration,
)
from posetrak.db.video_hashes import FileChanged, verified_sha256
from posetrak.sync.identity import frame_ledger_id
from posetrak.sync.values import NATIVE_VIEWS, FrameLedger, NativeFrame

_log = logging.getLogger(__name__)

DECODER = "posetrak.pyav-presentation-order.v1"
# A demuxer may place a seek by decode time, which runs ahead of presentation time by the
# reorder delay (at most 16 frames in H.264 and HEVC). Seeking this far before the wanted
# frame keeps it from landing on a key frame past it.
_SEEK_LEAD = 16
PRODUCER = f"{DECODER}/pyav-{av.__version__}"
_TIME_LEFT_AFTER_S = 3  # decoding this long gives a steady speed


class NativeSourceError(ValueError):
    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class NativeView:
    width: int
    height: int
    transform_id: str = "native-v1"
    coordinates: str = "native-distorted-pixels"


@dataclass(frozen=True, slots=True)
class NativeIndex:
    video_id: str
    ledger: FrameLedger
    view: NativeView
    identities: tuple[FrameIdentity, ...]
    producer_version: str = PRODUCER

    def ordinal_for_pts(self, pts, time_base, domain=None):
        matches = tuple(
            r.ordinal
            for r in self.identities
            if r.pts * r.time_base == pts * Fraction(time_base)
            and (domain is None or r.pts_segment == domain)
        )
        if len(matches) != 1:
            raise NativeSourceError(
                "PTS does not identify one presentation frame; use an explicit ordinal/domain",
                "ambiguous_pts",
            )
        return matches[0]


class ScanRecording(Protocol):
    """Takes what a scan decodes, so that the next use of the file can skip the decode."""

    def on_packet(self, packet) -> None: ...

    def publish(self, source_sha256, identities, key_frames, transform_id) -> str:
        """Store the frame list of a completed scan; return why it was not stored, or ""."""


class IndexProvider(Protocol):
    def load(self, video_id, path, cancelled) -> tuple[NativeIndex | None, str]:
        """The stored index of the file if it can be admitted as evidence; otherwise
        None and why a stored one was refused ("" if there is none)."""

    def record(self, video_id, path) -> ScanRecording: ...


def source_hash(path, cancelled=lambda: False, expected=None, *, full=False, progress=None):
    """:func:`posetrak.db.video_hashes.verified_sha256` of a native source."""
    try:
        return verified_sha256(path, expected, cancelled, full=full, progress=progress)
    except FileChanged as error:
        raise NativeSourceError(
            f"Source changed while it was being read: {path}", "source_mismatch") from error


def expected_frames(path):
    """The frame count the container states for the first video stream of *path*,
    estimated from duration and frame rate where it states none; 0 if unknown."""
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if stream.frames:
                return stream.frames
            rate = stream.average_rate
            if rate and stream.duration:
                return round(float(stream.duration * stream.time_base * rate))
            if rate and container.duration:
                return round(container.duration / av.time_base * float(rate))
    except (av.FFmpegError, IndexError):
        pass
    return 0


def percent_reporter(say, step=1):
    """A ``progress(done, expected)`` callback that calls ``say(text)`` each time the
    whole percent of *expected* (a multiple of *step*) changes; with no expected
    count it reports the frames done every 1000 frames. The time left is added
    after :data:`_TIME_LEFT_AFTER_S`."""
    last, started = [-1], time.monotonic()

    def progress(done, expected):
        if expected > 0:
            mark = min(100, 100 * done // expected) // step * step
            text = f"checking video: {mark} % ({done} of {expected} frames)"
            elapsed = time.monotonic() - started
            if elapsed >= _TIME_LEFT_AFTER_S and done:
                left = round(elapsed * max(0, expected - done) / done)
                text += f", about {left // 60}:{left % 60:02d} left"
        else:
            mark, text = done // 1000, f"checking video: {done} frames"
        if mark != last[0]:
            last[0] = mark
            say(text)

    return progress


def ledger_of(source_sha256, identities, transform_id="native-v1"):
    """The frame ledger of a complete native decode, with its content identity."""
    ledger = FrameLedger(
        "",
        source_sha256,
        DECODER,
        0,
        transform_id,
        tuple(
            NativeFrame(r.ordinal, r.pts, str(r.time_base), r.pts_segment)
            for r in identities
        ),
        (),
    )
    return replace(ledger, id=frame_ledger_id(ledger.to_dict()))


def packet_index(path, video_id, ledger, *, cancelled=lambda: False):
    """The index of a file from its packets, without decoding, if it is *ledger*'s frame list.

    A packet does not prove that a frame comes out of the decoder. So the list is accepted only where the timing
    configuration already numbers the same file's frames in exactly this way; a run on that timing can use no other
    list.

    Args:
        path: The video file.
        video_id: ``capture_videos.id``.
        ledger: The ``FrameLedger`` of the timing configuration.
        cancelled: Whether to stop.

    Returns:
        ``(index, key frame ordinals)``.

    Raises:
        ValueError: If the packets do not list every frame, or the file or its list is not the ledger's.
        InterruptedError: If *cancelled* returns True.
    """
    from .quick_wand import list_frames

    sha256 = source_hash(path, cancelled, ledger.source_sha256)
    if sha256 != ledger.source_sha256:
        raise NativeSourceError("the file is not the one that was timed", "source_mismatch")
    try:
        identities, keys = list_frames(path, video_id)
    except av.FFmpegError as error:
        raise NativeSourceError(f"its packets cannot be read: {error}", "unreadable") from error
    view = file_view(path)
    transform_id = NATIVE_VIEWS[view.rotation]
    listed = ledger_of(sha256, identities, transform_id)
    if (listed.frames, listed.stream_index, transform_id) != (
            ledger.frames, ledger.stream_index, ledger.transform_id):
        raise NativeSourceError("its packets give another frame list than its timing", "frame_mismatch")
    if source_hash(path, cancelled, sha256) != sha256:
        raise NativeSourceError("Source changed while its frames were listed", "source_mismatch")
    return NativeIndex(video_id, listed, NativeView(view.width, view.height, transform_id), identities), keys


class NativeSource:
    """Borrow frame images only until iterator advance; never guess post-seek indices.

    Selected reads compare each decoded frame's identity with the completed index.
    Where the index's PTS strictly increase in one segment, the read starts at the
    key frame before the first wanted frame, whose PTS gives its ordinal. A seek
    that cannot be placed that way, and a file with duplicate or reset PTS, is read
    from its start, which resolves them through actual sequential ordinals; a
    timestamp-only request remains ambiguous.
    """

    def __init__(self, path, video_id, *, cancelled=lambda: False,
                 decoder_config: DecoderConfiguration | None = None,
                 index_provider: IndexProvider | None = None,
                 timing_ledger: FrameLedger | None = None):
        """*timing_ledger* is the frame list a timing configuration has of the file; with it, a scan that finds no
        stored index tries :func:`packet_index` before it decodes the file."""
        self.index_provider, self.timing_ledger = index_provider, timing_ledger
        self.key_frames = None  # ordinals, once a scan has listed the frames from the packets
        self.decoder_config = require_decoder_configuration(
            DecoderConfiguration.for_machine() if decoder_config is None else decoder_config)
        self.path, self.video_id, self.cancelled = Path(path), video_id, cancelled

    def scan(self, *, report=lambda text: None):
        """The complete frame index of the file.

        An index provider's verified index is returned without decoding, and so is
        the list of :func:`packet_index`, which is not stored. Otherwise
        the file is decoded completely between two checks of its hash
        (:func:`source_hash`), and the provider is offered the result. With a
        provider, *report* receives short texts saying which of these happens,
        and why. While decoding, *report* also receives the percent of the
        frames done, whether or not there is a provider.
        """
        index, recording = self._stored_index(report)
        if index is not None:
            return index
        decoded = self._decode_index(recording, progress=percent_reporter(report))
        return self._publish(decoded, recording, report)

    def _say(self, report, text):
        _log.info("%s: %s", self.path.name, text)
        report(text)

    def _stored_index(self, report):
        """An index that needs no decode, or None and the recording a decode feeds."""
        if self.index_provider is None:
            return None, None
        self._say(report, "checking for a stored frame list")
        index, why = self.index_provider.load(self.video_id, self.path, self.cancelled)
        if index is not None:
            self._say(report, "using stored frame list")
            return index, None
        if self.timing_ledger is not None:
            self._say(report, "reading the frame list")
            try:
                index, self.key_frames = packet_index(self.path, self.video_id, self.timing_ledger,
                                                      cancelled=self.cancelled)
                self._say(report, "frame list read")
                return index, None
            except InterruptedError:
                raise
            except (ValueError, OSError) as error:
                _log.info("%s: decoding the whole file: %s", self.path.name, error)
        self._say(report, f"stored frame list not used: {why}; checking video" if why
                  else "checking video")
        return None, self.index_provider.record(self.video_id, self.path)

    def _decode_index(self, recording, decoder_config=None, progress=None):
        """Decode the whole file; uses neither the provider nor, given a
        *decoder_config* of its own, anything shared with another file's decode.
        *progress* receives the frames done and the frames the container states
        (0 if unknown) every 256 frames."""
        before = source_hash(self.path, self.cancelled)
        expected = expected_frames(self.path) if progress is not None else 0
        source = VideoFrames(self.path, self.video_id, cancelled=self.cancelled,
                             decoder_config=decoder_config or self.decoder_config,
                             own_opencv_pool=decoder_config is None,
                             on_packet=None if recording is None else recording.on_packet)
        key_frames = []
        try:
            with closing(iter(source)) as frames:
                for frame in frames:
                    key_frames.append(frame.key_frame)
                    if progress is not None and not len(key_frames) % 256:
                        progress(len(key_frames), expected)
        except ValueError as error:
            raise NativeSourceError(str(error), "unsupported_native_view") from error
        if not source.complete or not source.index:
            raise NativeSourceError(
                "A complete nonempty native index is required", "incomplete_index"
            )
        if before != source_hash(self.path, self.cancelled, before):
            raise NativeSourceError("Source changed during indexing", "source_mismatch")
        rows = tuple(source.index)
        if any((r.width, r.height) != (rows[0].width, rows[0].height) for r in rows):
            raise NativeSourceError(
                "Changing image dimensions require an explicit image transform",
                "unsupported_native_view",
            )
        index = NativeIndex(
            self.video_id, ledger_of(before, rows, source.transform_id),
            NativeView(rows[0].width, rows[0].height, source.transform_id), rows
        )
        return index, key_frames

    def _publish(self, decoded, recording, report):
        index, key_frames = decoded
        if recording is not None:
            why = recording.publish(index.ledger.source_sha256, index.identities, key_frames,
                                    index.view.transform_id)
            self._say(report, f"frame list not stored: {why}; the video is checked again next run"
                      if why else "frame list stored for next time")
        return index

    def selected(self, index, ordinals, *, own_opencv_pool=True, seek_lead=_SEEK_LEAD):
        """The frames of *ordinals* in ascending order. *own_opencv_pool* is that of
        :class:`~posetrak.analysis.native_video.VideoFrames`. The read starts at the key frame before
        ordinal (first wanted - *seek_lead*); a lead of 0 starts at the one that frame needs."""
        if not isinstance(index, NativeIndex) or index.video_id != self.video_id:
            raise NativeSourceError(
                "Native index belongs to another video", "source_mismatch"
            )
        requested = tuple(ordinals)
        if any(
            type(n) is not int or n < 0 or n >= len(index.identities) for n in requested
        ):
            raise NativeSourceError(
                "Requested native ordinal is outside the completed index",
                "invalid_ordinal",
            )
        wanted = tuple(sorted(set(requested)))
        expected = index.ledger.source_sha256
        if source_hash(self.path, self.cancelled, expected) != expected:
            raise NativeSourceError(
                "Source bytes differ from the admitted native index", "source_mismatch"
            )
        if not wanted:
            return
        targets = set(wanted)
        rows = index.identities
        if wanted[0] > seek_lead and all(a.pts_segment == b.pts_segment and a.pts < b.pts
                             for a, b in zip(rows, rows[1:])):
            yielded = False
            try:
                resume = rows, wanted[0] - seek_lead, wanted[0]
                for frame in self._matching(index, targets, resume, own_opencv_pool):
                    yielded = True
                    yield frame
                return
            except (NativeSourceError, SeekMissed, av.FFmpegError) as error:
                if yielded:
                    raise
                _log.info("%s: reading from the start: %s", self.path.name, error)
        yield from self._matching(index, targets, None, own_opencv_pool)

    def _matching(self, index, targets, resume, own_opencv_pool):
        """Yield the frames of *targets*, removing each, from one read whose every
        frame must equal the index."""
        source = VideoFrames(self.path, self.video_id, cancelled=self.cancelled,
                             decoder_config=self.decoder_config, resume=resume,
                             own_opencv_pool=own_opencv_pool)
        with closing(iter(source)) as frames:
            for frame in frames:
                n = frame.reference.ordinal
                if n >= len(index.identities) or frame.reference != index.identities[n]:
                    raise NativeSourceError(
                        "Decoded frame differs from native index", "frame_mismatch"
                    )
                if n in targets:
                    yield frame
                    targets.remove(n)
                if not targets:
                    return
        raise NativeSourceError(
            "Source ended before a requested native frame", "incomplete_decode"
        )


def scan_all(sources, *, report=lambda source, text: None):
    """``NativeSource.scan`` of several files, decoding those without a stored index
    side by side and sharing the decoder threads of the first one's configuration.

    Providers and *report* are used on the calling thread only; the percent of
    frames done is passed to *report* from there too. With several files each text
    begins with which of them it is about. If one file fails or the calling thread
    is interrupted, the other decodes stop.
    """
    results, missing = [None] * len(sources), []
    for i, source in enumerate(sources):
        place = f"video {i + 1} of {len(sources)}: " if len(sources) > 1 else ""
        say = lambda text, s=source, place=place: report(s, place + text)
        results[i], recording = source._stored_index(say)
        if results[i] is None:
            missing.append((i, source, recording, say))
    if not missing:
        return results
    budget = missing[0][1].decoder_config.resource_cap
    side_by_side = min(len(missing), budget)
    threads = max(1, min(12, budget // side_by_side))
    config = DecoderConfiguration("AUTO", threads, 1, budget) if side_by_side > 1 else None
    percents = SimpleQueue()  # (index, text) from the decoding threads
    stop = threading.Event()
    for _, source, _, _ in missing:
        source.cancelled = lambda asked=source.cancelled: stop.is_set() or asked()
    with ThreadPoolExecutor(max_workers=side_by_side) as pool:
        jobs = {
            pool.submit(source._decode_index, recording, config,
                        percent_reporter(lambda text, i=i: percents.put((i, text)))):
            (i, source, recording, say)
            for i, source, recording, say in missing}
        pending = set(jobs)
        try:
            while pending:
                done, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                _drain(percents, missing)
                for job in done:
                    i, source, recording, say = jobs[job]
                    try:
                        decoded = job.result()
                    except NativeSourceError as error:
                        raise NativeSourceError(f"{source.path.name}: {error}", error.code) from error
                    results[i] = source._publish(decoded, recording, say)
        except BaseException:
            stop.set()
            raise
    return results


def _drain(percents, missing):
    """Give the percent texts that have arrived to the reports of *missing*."""
    says = {i: say for i, _, _, say in missing}
    while True:
        try:
            i, text = percents.get_nowait()
        except Empty:
            return
        says[i](text)
