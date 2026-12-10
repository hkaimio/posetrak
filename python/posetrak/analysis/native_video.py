# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Sequential native PTS identities and lazy read-only BGR/crop conversion.

Pictures, sizes and pixel coordinates are those of the upright picture: the decoded picture turned
clockwise by the rotation the file states (docs/roadmap/features/rotated-video/design.md). Only
MP4/MOV files may state one.
"""
from bisect import bisect_left
from contextlib import nullcontext
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import logging
import math
from pathlib import Path
import struct

import av
from av.sidedata.sidedata import SideDataContainer

from posetrak.ffmpeg_log import silent_ffmpeg_log
from posetrak.sync.values import NATIVE_VIEWS

from .decoder_configuration import (
    DecoderConfiguration,
    opencv_thread_budget,
    require_decoder_configuration,
)


class NoPresentationTime(ValueError):
    """A decoded frame carries no PTS or time base."""


class SeekMissed(ValueError):
    """A seek did not land on a listed key frame at or before the wanted frame."""


_log = logging.getLogger(__name__)


class UnsupportedOrientation(ValueError):
    """A video's picture cannot be used the way it is stated to be shown."""


def _matrix_rotation(data):
    """Clockwise degrees of a display matrix; ValueError names anything but a supported rotation.

    The matrix is nine 32-bit integers ``a b u c d v x y w``, 16.16 fixed point except u, v and w
    (2.30). The translation x, y is ignored.
    """
    if len(data) < 36:
        raise ValueError("unreadable display matrix")
    a, b, u, c, d, v, _, _, w = struct.unpack("<9i", data[:36])
    a, b, c, d = (value / 65536 for value in (a, b, c, d))
    if (u, v, w) != (0, 0, 1 << 30) or not (
            math.isclose(math.hypot(a, b), 1, abs_tol=1e-3)
            and math.isclose(math.hypot(c, d), 1, abs_tol=1e-3) and abs(a * c + b * d) < 1e-3):
        raise ValueError("scaled or skewed picture")
    if a * d - b * c < 0:
        raise ValueError("mirrored picture")
    angle = math.degrees(math.atan2(b, a)) % 360
    nearest = round(angle / 90) * 90
    if abs(angle - nearest) > 0.1:
        raise ValueError(f"rotation of {angle:.0f} degrees")
    return nearest % 360


def frame_rotation(container, stream, frame, name):
    """The clockwise rotation (0, 90, 180 or 270) the file *name* states for a decoded frame.

    Raises UnsupportedOrientation for anything else, and for a rotation in another container
    than MP4/MOV, which not every reader of the file would apply.
    """
    try:
        rotation = 0
        # Not frame.side_data: PyAV caches that container on the frame, and the container refers
        # back to it. The cycle keeps every decoded picture (12 MB at 4K) until the cyclic
        # collector runs, some hundred frames later, and the decoder's buffer pool keeps the
        # peak: 1.5 GiB more per reader at 4K.
        for data in SideDataContainer(frame):
            if "DISPLAYMATRIX" in str(data.type).upper():
                rotation = _matrix_rotation(bytes(data))
        tag = next((value for key, value in (stream.metadata or {}).items()
                    if key.lower() == "rotate"), None)
        stated = rotation if tag is None else int(tag) % 360
        if rotation or stated:
            if "mp4" not in container.format.name.split(","):
                raise ValueError(f"rotation stated in a {container.format.name} file; only "
                                 "MP4/MOV recordings may be rotated")
            if stated != rotation:
                raise ValueError("conflicting rotation information")
    except ValueError as error:
        raise UnsupportedOrientation(f"{name}: unsupported picture orientation: {error}") from error
    return rotation


def upright_size(rotation, width, height):
    """The upright size of a stored size, and the reverse."""
    return (height, width) if rotation in (90, 270) else (width, height)


def rotate(image, rotation):
    """The stored picture *image* turned upright."""
    if not rotation:
        return image
    import cv2

    return cv2.rotate(image, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                              270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotation])


def stored_region(region, rotation, width, height):
    """The stored-picture rectangle of an upright ``(x, y, w, h)``; *width*, *height* are upright."""
    x, y, w, h = region
    return {0: (x, y, w, h), 90: (y, width - x - w, h, w),
            180: (width - x - w, height - y - h, w, h), 270: (height - y - h, x, h, w)}[rotation]


@dataclass(frozen=True)
class VideoView:
    rotation: int  # degrees clockwise from the stored to the upright picture
    width: int  # upright
    height: int  # upright


def file_view(path):
    """The ``VideoView`` of a file's first frame; None if no frame of the file can be decoded.

    Raises UnsupportedOrientation.
    """
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return _file_view(str(path), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=256)
def _file_view(path, _size, _mtime_ns):
    try:
        with av.open(path) as container, silent_ffmpeg_log():
            stream = container.streams.video[0]
            stream.thread_type = "NONE"
            frame = next(container.decode(stream))
            rotation = frame_rotation(container, stream, frame, path)
            return VideoView(rotation, *upright_size(rotation, frame.width, frame.height))
    except UnsupportedOrientation:
        raise
    except (av.FFmpegError, OSError, ValueError, IndexError, StopIteration):
        return None


def check_calibration_orientation(path, size, declared_by="calibration"):
    """Compare a declared ``(width, height)`` with the video's upright size.

    Raises UnsupportedOrientation, naming *declared_by*, if *size* is the video's with width and
    height exchanged; unknown values (None or 0) never are. Returns the assumption to report for a
    rotated video, else None; a calibration made with the camera turned by another 180 degrees has
    the same size.
    """
    view = file_view(path)
    if view is None:
        return None
    if view.width != view.height and tuple(size) == (view.height, view.width):
        raise UnsupportedOrientation(
            f"{path}: {declared_by} is for a {size[0]}x{size[1]} picture, the video is "
            f"{view.width}x{view.height} after rotation; use a camera mode and calibration "
            "made in this orientation")
    if not view.rotation:
        return None
    note = (f"video rotated {view.rotation} degrees: the calibration is assumed to be made with "
            "the camera turned the same way")
    _log.warning("%s: %s", path, note)
    return note


@dataclass(frozen=True)
class FrameIdentity:
    video_id: str
    ordinal: int
    pts: int
    time_base: Fraction
    width: int
    height: int
    pixel_format: str = "bgr24"
    pts_segment: int = 0


class NativeImage:
    """A borrowed image, valid for synchronous consumers before stream advance."""

    def __init__(self, frame, graphs, metrics, rotation=0):
        self._frame, self._graphs, self._metrics = frame, graphs, metrics
        self._rotation = rotation
        self._converted = {}

    def bgr(self, region=None):
        """The upright picture, or its ``(x, y, width, height)`` *region*."""
        if region not in self._converted:
            if region is None:
                image = rotate(self._frame.to_ndarray(format="bgr24"), self._rotation)
            else:
                x, y, w, h = region
                width, height = upright_size(self._rotation, self._frame.width, self._frame.height)
                if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
                    raise ValueError("Crop outside native image")
                stored = stored_region(region, self._rotation, width, height)
                if any(v % 2 for v in stored):
                    # Subsampled YUV crop filters round odd origins; slice native BGR instead.
                    image = self.bgr()[y:y+h, x:x+w]
                    self._converted[region] = image
                    return image
                if region not in self._graphs:
                    if len(self._graphs) >= 8:
                        self._graphs.pop(next(iter(self._graphs)))
                    graph = av.filter.Graph()
                    source = graph.add_buffer(template=self._frame)
                    sx, sy, sw, sh = stored
                    crop = graph.add("crop", f"{sw}:{sh}:{sx}:{sy}")
                    sink = graph.add("buffersink")
                    source.link_to(crop)
                    crop.link_to(sink)
                    graph.configure()
                    self._graphs[region] = graph, source, sink
                _, source, sink = self._graphs[region]
                source.push(self._frame)
                image = rotate(sink.pull().to_ndarray(format="bgr24"), self._rotation)
            image.flags.writeable = False
            self._converted[region] = image
            self._metrics["conversions"] += 1
        return self._converted[region]


@dataclass(frozen=True)
class NativeFrame:
    reference: FrameIdentity
    image: NativeImage
    discontinuity_before: bool = False
    key_frame: bool = False  # as reported by the decoder


class VideoFrames:
    """Own decoding; fan-out consumers must not retain borrowed frame images.

    Ordinals are counted in decoded presentation order, never reconstructed from
    nominal FPS. A native PTS reset starts a separate index segment.

    ``on_packet`` is called with every non-empty demuxed packet before it is
    decoded, so that one read of the file serves both.

    ``resume=(identities, seek, wanted)`` seeks to the key frame before ordinal *seek* of a
    file whose frames are listed in *identities*, with strictly increasing PTS in one segment.
    The first decoded frame must be a key frame found in that list by its PTS, which gives its
    ordinal, at or before ordinal *wanted*; otherwise ``SeekMissed`` is raised before anything
    is yielded. Such a read never sets ``complete``.

    ``own_opencv_pool=False`` leaves OpenCV's process-wide pool alone, so that several readers
    that only decode can run side by side.
    """

    def __init__(self, path, video_id, *, cancelled=lambda: False, metrics=None,
                 decoder_config: DecoderConfiguration | None = None, on_packet=None,
                 resume=None, own_opencv_pool=True):
        self.on_packet = on_packet
        self.resume, self.own_opencv_pool = resume, own_opencv_pool
        self.decoder_config = (
            require_decoder_configuration(decoder_config)
            if decoder_config is not None else None
        )
        self.path, self.video_id, self.cancelled = str(path), video_id, cancelled
        self.metrics = metrics if metrics is not None else {"decoded": 0, "conversions": 0, "passes": 0}
        self.index = []
        self.complete = False
        self.rotation = 0  # of the file, known once a frame has been decoded

    @property
    def transform_id(self):
        return NATIVE_VIEWS[self.rotation]

    def __iter__(self):
        self.index, self.complete = [], False
        self.metrics["passes"] += 1
        # Unconfigured low-level readers retain their independent legacy policy.
        budget = (
            opencv_thread_budget(self.decoder_config)
            if self.decoder_config is not None and self.own_opencv_pool else nullcontext()
        )
        with budget, av.open(self.path) as container, silent_ffmpeg_log():
            stream = container.streams.video[0]
            stream.thread_type = (
                self.decoder_config.threading_mode if self.decoder_config else "SLICE"
            )
            stream.codec_context.thread_count = (
                self.decoder_config.thread_count if self.decoder_config else 4
            )
            previous, shape, segment, graphs, first = None, None, 0, {}, 0
            if self.resume is not None:
                identities, seek, wanted = self.resume
                container.seek(identities[seek].pts, stream=stream, backward=True,
                               any_frame=False)
            decoded = (container.decode(stream) if self.on_packet is None
                       else self._observed(container, stream))
            for count, frame in enumerate(decoded):
                if self.cancelled():
                    raise InterruptedError("Video analysis cancelled")
                if frame.pts is None or frame.time_base is None:
                    raise NoPresentationTime(
                        f"Native ordinal range [{first + count}, {first + count + 1}) "
                        "has no PTS/time base")
                if self.resume is not None and not count:
                    first = bisect_left(identities, frame.pts, key=lambda r: r.pts)
                    if not (frame.key_frame and first <= wanted
                            and identities[first].pts == frame.pts):
                        raise SeekMissed(f"{self.path}: seek to ordinal {seek} missed")
                ordinal = first + count
                rotation = frame_rotation(container, stream, frame, self.path)
                if count and rotation != self.rotation:
                    raise UnsupportedOrientation(f"{self.path}: unsupported picture orientation: "
                                                 "rotation changes within the file")
                self.rotation = rotation
                size = upright_size(rotation, frame.width, frame.height)
                current = frame.pts * frame.time_base
                changed = previous is not None and (current <= previous or shape != size)
                if changed:
                    segment += 1
                    graphs = {}
                ref = FrameIdentity(self.video_id, ordinal, frame.pts, Fraction(frame.time_base),
                                    *size, pts_segment=segment)
                self.index.append(ref)
                self.metrics["decoded"] += 1
                previous, shape = current, size
                yield NativeFrame(ref, NativeImage(frame, graphs, self.metrics, rotation),
                                  changed, bool(frame.key_frame))
            self.complete = self.resume is None

    def _observed(self, container, stream):
        for packet in container.demux(stream):
            if packet.size:
                self.on_packet(packet)
            yield from packet.decode()
