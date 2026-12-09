# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Exact composition of complete native sources without a combined media file."""

from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction

from posetrak.sync.recording import (
    RecordingChapter,
    RecordingIndex,
    CameraFrameAddress,
    make_recording,
    require,
    integer,
)
from .decoder_configuration import DecoderConfiguration, require_decoder_configuration
from .native_source import NativeSource, NativeIndex, source_hash
from .native_video import NativeFrame


@dataclass(frozen=True, slots=True)
class RecordingScan:
    index: RecordingIndex
    native_indexes: tuple[NativeIndex, ...]


@dataclass(frozen=True, slots=True)
class RecordingFrame:
    """Image is borrowed until iterator advance, like the underlying native frame."""

    address: CameraFrameAddress
    native_frame: NativeFrame


class RecordingSource:
    def __init__(
        self,
        sources,
        capture_id,
        camera_id,
        *,
        cancelled=lambda: False,
        decoder_config=None,
    ):
        """sources is an explicitly ordered iterable of (video_id, media_path)."""
        sources = tuple(sources)
        require(
            sources and len({s[0] for s in sources}) == len(sources),
            "Distinct ordered sources required",
        )
        self.capture_id, self.camera_id = capture_id, camera_id
        self.cancelled = cancelled
        self.decoder_config = require_decoder_configuration(
            DecoderConfiguration.for_machine()
            if decoder_config is None
            else decoder_config
        )
        self.sources = tuple(
            NativeSource(
                path, video_id, cancelled=cancelled, decoder_config=self.decoder_config
            )
            for video_id, path in sources
        )

    def scan(self):
        indexes = tuple(source.scan() for source in self.sources)
        recording = make_recording(
            self.capture_id,
            self.camera_id,
            (
                RecordingChapter(
                    index.video_id,
                    index.ledger,
                    index.view.width,
                    index.view.height,
                    index.view.coordinates,
                )
                for index in indexes
            ),
        )
        return RecordingScan(RecordingIndex(recording), indexes)

    def _verify(self, scan):
        require(
            isinstance(scan, RecordingScan)
            and len(scan.native_indexes)
            == len(self.sources)
            == len(scan.index.recording.chapters),
            "Complete recording scan required",
        )
        recording = scan.index.recording
        require(
            (recording.capture_id, recording.camera_instance_id)
            == (self.capture_id, self.camera_id),
            "Recording source owner mismatch",
            "source_mismatch",
        )
        for source, index, chapter in zip(
            self.sources, scan.native_indexes, recording.chapters
        ):
            require(
                source.video_id == index.video_id == chapter.source_video_id
                and index.ledger == chapter.ledger
                and len(index.identities) == len(index.ledger.frames)
                and (
                    index.view.width,
                    index.view.height,
                    index.view.coordinates,
                    index.view.transform_id,
                )
                == (
                    chapter.width,
                    chapter.height,
                    chapter.coordinate_domain,
                    chapter.ledger.transform_id,
                ),
                "Recording source order/index mismatch",
                "source_mismatch",
            )
            require(
                all(
                    native.video_id == chapter.source_video_id
                    and type(native.ordinal) is int
                    and native.ordinal == frame.ordinal
                    and type(native.pts) is int
                    and native.pts == frame.pts
                    and isinstance(native.time_base, Fraction)
                    and native.time_base == Fraction(frame.time_base)
                    and type(native.pts_segment) is int
                    and native.pts_segment == frame.pts_segment
                    and (native.width, native.height) == (chapter.width, chapter.height)
                    for native, frame in zip(index.identities, index.ledger.frames)
                ),
                "Recording native identities disagree with ledger",
                "source_mismatch",
            )
            expected = chapter.ledger.source_sha256
            require(
                source_hash(source.path, self.cancelled, expected) == expected,
                "Recording source bytes changed",
                "source_mismatch",
            )

    def selected(self, scan, ordinals):
        # Verify every member before yielding even the first chapter's image.
        self._verify(scan)
        requested = tuple(ordinals)
        for n in requested:
            scan.index.address(n)
        wanted = tuple(sorted(set(requested)))
        by_source = {
            source.video_id: (source, index)
            for source, index in zip(self.sources, scan.native_indexes)
        }
        for segment in scan.index.split_range(0, scan.index.recording.frame_count):
            local = [
                n - segment.global_first
                for n in wanted
                if segment.global_first <= n < segment.global_end
            ]
            if not local:
                continue
            source, index = by_source[segment.source_video_id]
            with closing(source.selected(index, local)) as frames:
                for frame in frames:
                    if self.cancelled():
                        raise InterruptedError("Recording decode cancelled")
                    address = scan.index.address(
                        segment.global_first + frame.reference.ordinal
                    )
                    scan.index.camera_address(scan.index.locate(address))
                    yield RecordingFrame(address, frame)
        # A consumer may publish staged output only after successful exhaustion.
        self._verify(scan)

    def sequential(self, scan, *, first=0, end=None, step=1):
        end = scan.index.recording.frame_count if end is None else end
        require(integer(step, positive=True), "Positive stride required")
        scan.index.split_range(first, end)
        # Selection remains camera-global across every chapter boundary.
        start = first + (-first % step)
        yield from self.selected(scan, range(start, end, step))
