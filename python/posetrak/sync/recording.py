# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Immutable, source-qualified complete-chapter recording values."""

from bisect import bisect_right
from types import MappingProxyType
from typing import Mapping
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json

from .identity import frame_ledger_id
from .values import FrameLedger, NativeFrame

LIMIT = (1 << 63) - 1


class RecordingError(ValueError):
    def __init__(self, message, code="invalid_recording"):
        super().__init__(message)
        self.code = code


def require(condition, message, code="invalid_recording"):
    if not condition:
        raise RecordingError(message, code)


def integer(value, *, positive=False):
    return type(value) is int and (1 if positive else 0) <= value <= LIMIT


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def native_ledger(value):
    """Validate a canonical native ledger without a clock model or any media IO."""
    require(
        isinstance(value, dict)
        and set(value)
        == {
            "id",
            "source_sha256",
            "decoder",
            "stream_index",
            "transform_id",
            "frames",
            "translations",
        },
        "Invalid native ledger fields",
    )
    require(value["id"] == frame_ledger_id(value), "Native ledger digest mismatch")
    sha = value["source_sha256"]
    require(
        isinstance(sha, str)
        and len(sha) == 64
        and all(c in "0123456789abcdef" for c in sha),
        "Invalid source SHA",
    )
    require(
        integer(value["stream_index"])
        and value["decoder"]
        and value["transform_id"]
        and value["translations"] == [],
        "Native ledger required",
    )
    rows = value["frames"]
    require(
        isinstance(rows, list) and bool(rows),
        "Complete nonempty native ledger required",
    )
    frames = []
    domain = -1
    for n, row in enumerate(rows):
        require(
            isinstance(row, dict)
            and set(row) == {"ordinal", "pts", "time_base", "pts_segment"},
            "Invalid native frame fields",
        )
        require(
            type(row["ordinal"]) is int
            and row["ordinal"] == n
            and type(row["pts"]) is int
            and -LIMIT - 1 <= row["pts"] <= LIMIT
            and integer(row["pts_segment"]),
            "Invalid native frame identity",
        )
        try:
            tb = Fraction(row["time_base"])
        except (TypeError, ValueError, ZeroDivisionError) as error:
            raise RecordingError("Invalid native time base") from error
        require(
            isinstance(row["time_base"], str)
            and tb > 0
            and tb.numerator <= LIMIT
            and tb.denominator <= LIMIT,
            "Invalid native time base",
        )
        require(row["pts_segment"] >= domain, "Noncontiguous native PTS domain")
        domain = row["pts_segment"]
        frames.append(NativeFrame(**row))
    return FrameLedger(
        value["id"],
        sha,
        value["decoder"],
        value["stream_index"],
        value["transform_id"],
        tuple(frames),
        (),
    )


@dataclass(frozen=True, slots=True)
class RecordingChapter:
    source_video_id: str
    ledger: FrameLedger
    width: int
    height: int
    coordinate_domain: str = "native-distorted-pixels"

    def identity(self):
        return {
            "source_video_id": self.source_video_id,
            "ledger_id": self.ledger.id,
            "width": self.width,
            "height": self.height,
            "coordinate_domain": self.coordinate_domain,
        }


@dataclass(frozen=True, slots=True)
class Recording:
    id: str
    capture_id: str
    camera_instance_id: str
    index_space_id: str
    chapters: tuple[RecordingChapter, ...]

    @property
    def frame_count(self):
        return sum(len(c.ledger.frames) for c in self.chapters)


def make_recording(capture_id, camera_instance_id, chapters):
    chapters = tuple(chapters)
    require(
        all(isinstance(x, str) and x.strip() for x in (capture_id, camera_instance_id)),
        "Recording owner required",
    )
    require(
        bool(chapters) and all(isinstance(c, RecordingChapter) for c in chapters),
        "Ordered chapters required",
    )
    require(
        len({c.source_video_id for c in chapters}) == len(chapters),
        "Duplicate chapter source",
    )
    require(
        len({c.ledger.source_sha256 for c in chapters}) == len(chapters),
        "Duplicate source bytes",
    )
    for c in chapters:
        require(
            isinstance(c.source_video_id, str) and bool(c.source_video_id),
            "Chapter source required",
        )
        native_ledger(c.ledger.to_dict())
        require(
            integer(c.width, positive=True)
            and integer(c.height, positive=True)
            and c.coordinate_domain == "native-distorted-pixels",
            "Unsupported chapter view",
        )
    first = chapters[0]
    require(
        all(
            (c.width, c.height, c.coordinate_domain, c.ledger.transform_id)
            == (
                first.width,
                first.height,
                first.coordinate_domain,
                first.ledger.transform_id,
            )
            for c in chapters
        ),
        "Incompatible chapter views",
        "incompatible_view",
    )
    count = sum(len(c.ledger.frames) for c in chapters)
    require(integer(count, positive=True), "Recording frame count overflow")
    manifest = {
        "schema": "posetrak.camera-recording.v1",
        "capture_id": capture_id,
        "camera_instance_id": camera_instance_id,
        "chapters": [c.identity() for c in chapters],
    }
    rid = digest(manifest)
    index = digest(
        {
            "schema": "posetrak.recording-index.v1",
            "recording_id": rid,
            "counts": [len(c.ledger.frames) for c in chapters],
        }
    )
    return Recording(rid, capture_id, camera_instance_id, index, chapters)


@dataclass(frozen=True, slots=True)
class CameraFrameAddress:
    recording_id: str
    index_space_id: str
    ordinal: int


@dataclass(frozen=True, slots=True)
class ChapterFrameAddress:
    source_video_id: str
    ledger_id: str
    local_ordinal: int
    pts: int
    time_base: Fraction
    pts_segment: int
    transform_id: str


@dataclass(frozen=True, slots=True)
class ChapterSlice:
    position: int
    source_video_id: str
    local_first: int
    local_end: int
    global_first: int
    global_end: int


@dataclass(frozen=True, slots=True, init=False)
class RecordingIndex:
    """Owned immutable map; number queries never inspect files or parse JSON."""

    recording: Recording
    _count: int
    _starts: tuple[int, ...]
    _positions: Mapping[str, int]

    def __init__(self, recording: Recording):
        require(
            make_recording(
                recording.capture_id, recording.camera_instance_id, recording.chapters
            )
            == recording,
            "Recording identity mismatch",
        )
        object.__setattr__(self, "recording", recording)
        starts = []
        cursor = 0
        for chapter in recording.chapters:
            starts.append(cursor)
            cursor += len(chapter.ledger.frames)
        object.__setattr__(self, "_count", cursor)
        object.__setattr__(self, "_starts", tuple(starts))
        object.__setattr__(
            self,
            "_positions",
            MappingProxyType(
                {c.source_video_id: n for n, c in enumerate(recording.chapters)}
            ),
        )

    def address(self, ordinal: int) -> CameraFrameAddress:
        require(
            integer(ordinal) and ordinal < self._count,
            "Camera ordinal outside recording",
            "invalid_ordinal",
        )
        return CameraFrameAddress(
            self.recording.id, self.recording.index_space_id, ordinal
        )

    def locate(self, address: CameraFrameAddress) -> ChapterFrameAddress:
        require(
            isinstance(address, CameraFrameAddress)
            and (address.recording_id, address.index_space_id)
            == (self.recording.id, self.recording.index_space_id),
            "Recording/index-space owner mismatch",
            "owner_mismatch",
        )
        self.address(address.ordinal)
        position = bisect_right(self._starts, address.ordinal) - 1
        chapter = self.recording.chapters[position]
        n = address.ordinal - self._starts[position]
        frame = chapter.ledger.frames[n]
        return ChapterFrameAddress(
            chapter.source_video_id,
            chapter.ledger.id,
            n,
            frame.pts,
            Fraction(frame.time_base),
            frame.pts_segment,
            chapter.ledger.transform_id,
        )

    def camera_address(self, address: ChapterFrameAddress) -> CameraFrameAddress:
        require(
            isinstance(address, ChapterFrameAddress)
            and address.source_video_id in self._positions,
            "Chapter belongs to another recording",
            "owner_mismatch",
        )
        position = self._positions[address.source_video_id]
        chapter = self.recording.chapters[position]
        require(
            integer(address.local_ordinal)
            and address.local_ordinal < len(chapter.ledger.frames),
            "Local ordinal outside chapter",
            "invalid_ordinal",
        )
        result = self.address(self._starts[position] + address.local_ordinal)
        require(
            self.locate(result) == address,
            "Native ledger/frame identity mismatch",
            "owner_mismatch",
        )
        return result

    def split_range(self, first: int, end: int) -> tuple[ChapterSlice, ...]:
        require(
            integer(first) and integer(end) and first <= end <= self._count,
            "Invalid camera range",
            "invalid_ordinal",
        )
        if first == end:
            return ()
        result = []
        position = bisect_right(self._starts, first) - 1
        while position < len(self._starts) and self._starts[position] < end:
            start = self._starts[position]
            chapter = self.recording.chapters[position]
            a, b = max(first, start), min(end, start + len(chapter.ledger.frames))
            result.append(
                ChapterSlice(
                    position, chapter.source_video_id, a - start, b - start, a, b
                )
            )
            position += 1
        return tuple(result)
