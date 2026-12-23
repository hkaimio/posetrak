# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Reading a video for the quick timing analysis: its frame list, single pictures and short stretches.

The decoder's ``sync_device.wand_quick`` chooses what to read. The frame list comes from the file's
packets, without decoding. Reaching a stretch by a seek gives the same frames and pixels as reading from
the start only if the camera's encoder closes its picture groups, which no header states. So a video is
jumped in only when its camera mode is one of :data:`JUMPED_MODES`, for which both ways of reading were
compared; any other is read once from its start.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import importlib.util
from pathlib import Path

import av
import cv2
import numpy as np

from posetrak.ffmpeg_log import silent_ffmpeg_log

from .native_source import NativeIndex, NativeSource, NativeView, ledger_of
from .native_video import FrameIdentity, NativeImage, file_view, frame_rotation

#: Frames that a jump starts before the first wanted one (``NativeSource.selected``).
_LEAD = 16


@dataclass(frozen=True)
class JumpedMode:
    """A camera mode in which a seek was compared with reading from the start."""

    camera: str
    firmware: str | None  # what the file's firmware tag begins with
    trailer: bytes | None  # what the last bytes of the file contain
    size: tuple[int, int] = (3840, 2160)
    rate: Fraction = Fraction(120000, 1001)
    codec: str = "hevc"


#: Compared at every key frame of a take: frame order, time stamps and every decoded byte were equal.
JUMPED_MODES = (
    JumpedMode("GoPro Hero 13 Black", "H24.01.", None),
    JumpedMode("GoPro Hero 11 Black Mini", "H22.03.", None),
    JumpedMode("Insta360 Ace Pro 2", None, b"Insta360 Ace Pro 2"),
)
_TRAILER_BYTES = 4096


class NotQuick(ValueError):
    """A video that has to be read whole, with the reason."""


def decoder_reads_quick():
    """Whether the installed sync-device decoder has the quick analysis."""
    try:
        return importlib.util.find_spec("sync_device.wand_quick") is not None
    except ImportError:
        return False


def jumped_mode(path):
    """The entry of :data:`JUMPED_MODES` a file was recorded in, or None."""
    with av.open(str(path)) as container, silent_ffmpeg_log():
        stream = container.streams.video[0]
        found = (stream.width, stream.height), stream.average_rate, stream.codec_context.name
        firmware = container.metadata.get("firmware", "")
    with open(path, "rb") as file:
        file.seek(max(0, file.seek(0, 2) - _TRAILER_BYTES))
        trailer = file.read()
    return next((m for m in JUMPED_MODES if (m.size, m.rate, m.codec) == found
                 and (firmware.startswith(m.firmware) if m.firmware else m.trailer in trailer)), None)


def list_frames(path, video_id):
    """The frames of a video from its packets.

    Args:
        path: The video file.
        video_id: ``capture_videos.id``.

    Returns:
        ``(identities, keys)``: the ``FrameIdentity`` of every frame in presentation order, and the ordinals of
        the key frames.

    Raises:
        NotQuick: If the packets do not state every frame with increasing times.
    """
    view = file_view(path)
    if view is None:
        raise NotQuick("no picture of the file can be decoded")
    with av.open(str(path)) as container, silent_ffmpeg_log():
        stream = container.streams.video[0]
        packets = [(p.pts, p.time_base, p.is_keyframe, p.is_discard or p.is_corrupt)
                   for p in container.demux(stream) if p.size]
        stated = stream.frames
    if any(p[0] is None or p[1] is None or p[3] for p in packets) or not packets:
        raise NotQuick("a packet of the file has no time stamp or is damaged")
    if stated and stated != len(packets):
        raise NotQuick(f"the file states {stated} frames and has {len(packets)}")
    packets.sort(key=lambda p: p[0] * p[1])
    if any(a[0] * a[1] >= b[0] * b[1] for a, b in zip(packets, packets[1:])):
        raise NotQuick("two frames of the file have the same time stamp")
    return (tuple(FrameIdentity(video_id, n, p[0], Fraction(p[1]), view.width, view.height)
                  for n, p in enumerate(packets)), [n for n, p in enumerate(packets) if p[2]])


def quick_problem(path, options):
    """Why a video has to be read whole, or None.

    Args:
        path: The video file.
        options: The decoder options of the request.
    """
    from sync_device.wand_models import DecodeOptions
    from sync_device.wand_quick import shortest_s

    try:
        frames, _ = list_frames(path, "")
    except (NotQuick, ValueError, av.FFmpegError) as error:
        return str(error)
    needed = shortest_s(DecodeOptions(**options))
    length = float(frames[-1].pts * frames[-1].time_base - frames[0].pts * frames[0].time_base)
    return None if length >= needed else f"it is {length:.0f} s long; a quick timing needs {needed:.0f} s"


class QuickFrames:
    """The reader that ``sync_device.wand_quick.analyze_quick`` asks for frames."""

    def __init__(self, path, video_id, source_sha256, *, decoder_config, cancelled=lambda: False, on_progress=None):
        """List the frames of a video.

        Args:
            path: The video file.
            video_id: ``capture_videos.id``.
            source_sha256: The file's hash; every read checks the file against it.
            decoder_config: The ``DecoderConfiguration``.
            cancelled: Whether to stop.
            on_progress: Called with the video id, the frames read and the frames to read.

        Raises:
            NotQuick: As :func:`list_frames`.
        """
        self.path, self.video_id, self.on_progress = Path(path), video_id, on_progress
        self.identities, self.keys = list_frames(path, video_id)
        self.view = file_view(path)
        self.mode = jumped_mode(path)
        self.source = NativeSource(path, video_id, cancelled=cancelled, decoder_config=decoder_config)
        self.index = NativeIndex(video_id, ledger_of(source_sha256, self.identities),
                                 NativeView(self.view.width, self.view.height), self.identities)
        self.metrics = dict(pictures=0, stretch_frames=0, conversions=0)

    @property
    def jumps(self):
        """Whether a stretch is reached without reading what is before it."""
        return self.mode is not None

    def references(self):
        """The decoder's ``FrameReference`` of every frame."""
        return [_reference(r) for r in self.identities]

    def _checked(self, video, rotation):
        if rotation != video.image_rotation_deg:
            raise ValueError(f"Video {video.video_id}: the request states a rotation of "
                             f"{video.image_rotation_deg} degrees, the file {rotation}")

    def pictures(self, video, references, times_s):
        """Single key pictures nearest to *times_s*; one that cannot be decoded alone is left out.

        They only show where the target is, never when, so any camera's video may be read this way.
        """
        from sync_device.analysis_contract import FrameInput

        times = [float(references[k].pts * references[k].time_base) for k in self.keys]
        wanted = sorted({min(range(len(times)), key=lambda i: abs(times[i] - t)) for t in times_s})
        with av.open(str(self.path)) as container, silent_ffmpeg_log():
            stream = container.streams.video[0]
            stream.thread_type = "SLICE"
            decoder = stream.codec_context
            for ordinal in (self.keys[i] for i in wanted):
                container.seek(self.identities[ordinal].pts, stream=stream, backward=True, any_frame=False)
                packet = next((p for p in container.demux(stream) if p.size), None)
                decoded = [] if packet is None else [*decoder.decode(packet), *decoder.decode(None)]
                decoder.flush_buffers()
                if len(decoded) != 1 or decoded[0].pts != self.identities[ordinal].pts:
                    continue
                rotation = frame_rotation(container, stream, decoded[0], str(self.path))
                self._checked(video, rotation)
                self.metrics["pictures"] += 1
                yield FrameInput(references[ordinal], NativeImage(decoded[0], {}, self.metrics, rotation))

    def frames(self, video, references, ordinals):
        """Exactly the frames *ordinals*, in order: each run of them by a jump, or all in one read."""
        from sync_device.analysis_contract import FrameInput

        self._checked(video, self.view.rotation)
        runs = [list(ordinals)]
        if self.jumps:
            runs = []
            for n in ordinals:
                if not runs or n != runs[-1][-1] + 1:
                    runs.append([])
                runs[-1].append(n)
        lead = _LEAD if self.jumps else len(self.identities)
        # The analysis reads three stretches, one after the other where it jumps.
        expected = (3 if self.jumps else 1) * len(ordinals)
        for run in runs:
            for frame in self.source.selected(self.index, run, own_opencv_pool=False, seek_lead=lead):
                self.metrics["stretch_frames"] += 1
                done = self.metrics["stretch_frames"]
                if self.on_progress and not done % 60:
                    self.on_progress(self.video_id, done, expected)
                yield FrameInput(_reference(frame.reference), frame.image)


def _reference(r):
    from sync_device.analysis_contract import FrameReference

    return FrameReference(r.video_id, r.ordinal, r.pts, Fraction(r.time_base), r.width, r.height, r.pixel_format,
                          r.pts_segment)


#: Pictures and frames in which :func:`led_check` looks for the lights and the code of a target.
_CHECK_PICTURES, _CHECK_S = 24, 3.0
_BEYOND = 3  # places looked at beyond each end of a row


def code_shift(times_s, values):
    """By how many LEDs the code of a bank is beside its place.

    The last two LEDs of a bank, at either end of its row, show the coarse code, one the inverse of the other. The
    pair of neighbours that locks best tells which LEDs are seen at which place. The code LED beside a dark
    neighbour can lock in the wrong order, as if it were of the other end, so only pairs near their own end count.

    Args:
        times_s: N frame times.
        values: N x (14 + 2 * ``_BEYOND``) brightness at the row's places, from ``_BEYOND`` before the first.

    Returns:
        The shift along the row in LEDs, 0 when the code is in its place, None when no pair shows it.
    """
    from sync_device.coarse_code import acquire_cold

    found = []
    ok = np.isfinite(values).all(axis=0)
    for i in np.flatnonzero(ok[:-1] & ok[1:]):
        for first, second, home in ((i, i + 1, 12), (i + 1, i, 0)):  # the bank's order from the left or the right
            shift = int(i) - _BEYOND - home
            if abs(shift) > _BEYOND:
                continue
            lock = acquire_cold((times_s - times_s[0]) * 1000, values[:, first], values[:, second])
            if lock.get("locked"):
                found.append((lock["agreement"], lock["margin"], shift))
    return max(found)[2] if found else None


def led_check(source, video, target, options):
    """Look why a static target's code could not be read: whether its LEDs are beside their surveyed places.

    Args:
        source: The video's ``QuickFrames``.
        video: Its entry of the decode request.
        target: The static target document.
        options: The decoder options.

    Returns:
        Bank id (as text) -> ``dict(displaced, lights, at_places, pictures, shift)`` for the banks whose marker is
        seen (:func:`~posetrak.analysis.beacon_survey.led_places`, :func:`code_shift`). ``displaced`` is true
        when either shows the LEDs beside their places.
    """
    from sync_device import wand_models as models

    from .beacon_survey import led_places

    spec = models.VideoSpec(video["video_id"], video["camera_id"], video["source_sha256"],
                            models.CameraModel.from_dict(video["camera_model"]),
                            image_rotation_deg=video.get("image_rotation_deg", 0))
    references = source.references()
    times = np.array([float(r.pts * r.time_base) for r in references])
    step = (times[-1] - times[0]) / _CHECK_PICTURES
    model = video["camera_model"]
    pictures = source.pictures(spec, references, times[0] + (np.arange(_CHECK_PICTURES) + 0.5) * step)
    stamps = []

    def images():
        for picture in pictures:
            stamps.append(times[picture.reference.ordinal])
            yield picture.image.bgr()

    rows = led_places(images(), target, model["K"], model["distortion"])
    size = models.DecodeOptions(**options).patch_size
    points = {bank: np.r_[row[0] + np.arange(-_BEYOND, 0)[:, None] * (row[1] - row[0]), row,
                          row[-1] + np.arange(1, _BEYOND + 1)[:, None] * (row[-1] - row[-2])]
              for bank, (row, _, _) in rows.items()}
    # A video that cannot be jumped in is read from its start, and no further than this.
    start = min((stamps[first] for _, _, first in rows.values()), default=times[0]) if source.jumps else times[0]
    start = max(times[0], min(start, times[-1] - _CHECK_S))
    ordinals = np.flatnonzero((times >= start) & (times < start + _CHECK_S)).tolist()
    values = {bank: [] for bank in rows}
    for frame in source.frames(spec, references, ordinals) if rows else ():
        for bank, places in points.items():
            low = np.maximum(0, (places.min(0) - size) // 2 * 2).astype(int)
            high = np.minimum((frame.reference.width, frame.reference.height), (places.max(0) + size) // 2 * 2 + 2)
            if np.any(high.astype(int) - low < size):
                values[bank].append(np.full(len(places), np.nan))
                continue
            image = frame.image.bgr((*map(int, low), *map(int, high.astype(int) - low)))[..., 2]
            inside = np.all((places >= low + size / 2) & (places < high - size / 2), axis=1)
            values[bank].append([cv2.getRectSubPix(image, (size, size), tuple(map(float, p - low))).mean() if ok
                                 else np.nan for p, ok in zip(places, inside)])
    result = {}
    for bank, (_, found, _) in rows.items():
        shift = code_shift(times[ordinals], np.array(values[bank], float))
        result[str(bank)] = dict(found, shift=shift, displaced=bool(found["displaced"] or shift))
    return result


def video_spec(video):
    """The decoder's ``VideoSpec`` of a video's entry of a decode request that has its ``source_sha256``."""
    from sync_device import wand_models as models

    return models.VideoSpec(video["video_id"], video["camera_id"], video["source_sha256"],
                            models.CameraModel.from_dict(video["camera_model"]), video.get("chapter_index", 0),
                            image_rotation_deg=video.get("image_rotation_deg", 0))


def analyze_quick_wand_video(video, target, source, markers, *, options, cancelled=lambda: False,
                             progress=lambda event: None, moment=None):
    """Quick analysis of one video.

    Args:
        video: Its entry of the decode request, with ``source_sha256``.
        target: The static target.
        source: Its ``QuickFrames``.
        markers: The ``NativeWandMarkers`` of the video.
        options: The decoder options.
        cancelled: Whether to stop.
        progress: Receives the decoder's progress events.
        moment: A shared double (``multiprocessing.Value``): the time on the target's clock, in seconds, at which the
            cameras of the capture check their clocks. The first camera to need it sets it; NaN until then.

    Returns:
        The decoder's ``VideoAnalysis``.
    """
    from sync_device import wand_models as models
    from sync_device.wand_quick import analyze_quick

    def check_at(own):
        with moment.get_lock():
            if moment.value != moment.value:
                moment.value = own
            return moment.value

    return analyze_quick(
        video_spec(video),
        models.WandTarget.from_dict(target), source.references(), source, markers,
        detector_fingerprint=markers.fingerprint, options=models.DecodeOptions(**options), cancelled=cancelled,
        progress=progress, check_at=None if moment is None else check_at)
