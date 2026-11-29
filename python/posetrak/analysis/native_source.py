# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Source-qualified presentation ordinals with an exact sequential seek fallback."""

from contextlib import closing
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
from pathlib import Path

import av

from .native_video import FrameIdentity, VideoFrames
from .decoder_configuration import (
    DecoderConfiguration,
    require_decoder_configuration,
)
from posetrak.sync.identity import frame_ledger_id
from posetrak.sync.values import FrameLedger, NativeFrame

DECODER = "posetrak.pyav-presentation-order.v1"
PRODUCER = f"{DECODER}/pyav-{av.__version__}"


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


def source_hash(path, cancelled=lambda: False):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            if cancelled():
                raise InterruptedError("Native indexing cancelled")
            digest.update(block)
    return digest.hexdigest()


def ledger_of(source_sha256, identities):
    """The frame ledger of a complete native decode, with its content identity."""
    ledger = FrameLedger(
        "",
        source_sha256,
        DECODER,
        0,
        "native-v1",
        tuple(
            NativeFrame(r.ordinal, r.pts, str(r.time_base), r.pts_segment)
            for r in identities
        ),
        (),
    )
    return replace(ledger, id=frame_ledger_id(ledger.to_dict()))


class NativeSource:
    """Borrow frame images only until iterator advance; never guess post-seek indices.

    Selected reads decode from file start and compare each identity with the
    completed index. This also resolves duplicate/reset PTS through actual
    sequential ordinals; a timestamp-only request remains ambiguous.
    """

    def __init__(self, path, video_id, *, cancelled=lambda: False,
                 decoder_config: DecoderConfiguration | None = None):
        self.decoder_config = require_decoder_configuration(
            DecoderConfiguration.for_machine() if decoder_config is None else decoder_config)
        self.path, self.video_id, self.cancelled = Path(path), video_id, cancelled

    def scan(self):
        before = source_hash(self.path, self.cancelled)
        source = VideoFrames(self.path, self.video_id, cancelled=self.cancelled,
                             decoder_config=self.decoder_config)
        try:
            with closing(iter(source)) as frames:
                for _ in frames:
                    pass
        except ValueError as error:
            raise NativeSourceError(str(error), "unsupported_native_view") from error
        if not source.complete or not source.index:
            raise NativeSourceError(
                "A complete nonempty native index is required", "incomplete_index"
            )
        if before != source_hash(self.path, self.cancelled):
            raise NativeSourceError("Source changed during indexing", "source_mismatch")
        rows = tuple(source.index)
        if any((r.width, r.height) != (rows[0].width, rows[0].height) for r in rows):
            raise NativeSourceError(
                "Changing image dimensions require an explicit image transform",
                "unsupported_native_view",
            )
        return NativeIndex(
            self.video_id, ledger_of(before, rows),
            NativeView(rows[0].width, rows[0].height), rows
        )

    def selected(self, index, ordinals):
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
        if source_hash(self.path, self.cancelled) != index.ledger.source_sha256:
            raise NativeSourceError(
                "Source bytes differ from the admitted native index", "source_mismatch"
            )
        if not wanted:
            return
        targets = set(wanted)
        source = VideoFrames(self.path, self.video_id, cancelled=self.cancelled,
                             decoder_config=self.decoder_config)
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
