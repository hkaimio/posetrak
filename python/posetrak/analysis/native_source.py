# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Source-qualified presentation ordinals with an exact sequential seek fallback."""

from contextlib import closing
from dataclasses import dataclass, replace
from fractions import Fraction
import logging
from pathlib import Path
from typing import Protocol

import av

from .native_video import FrameIdentity, VideoFrames
from .decoder_configuration import (
    DecoderConfiguration,
    require_decoder_configuration,
)
from posetrak.db.video_hashes import FileChanged, verified_sha256
from posetrak.sync.identity import frame_ledger_id
from posetrak.sync.values import FrameLedger, NativeFrame

_log = logging.getLogger(__name__)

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


def source_hash(path, cancelled=lambda: False, expected=None, *, full=False):
    """:func:`posetrak.db.video_hashes.verified_sha256` of a native source."""
    try:
        return verified_sha256(path, expected, cancelled, full=full)
    except FileChanged as error:
        raise NativeSourceError(
            f"Source changed while it was being read: {path}", "source_mismatch") from error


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


class NativeSource:
    """Borrow frame images only until iterator advance; never guess post-seek indices.

    Selected reads decode from file start and compare each identity with the
    completed index. This also resolves duplicate/reset PTS through actual
    sequential ordinals; a timestamp-only request remains ambiguous.
    """

    def __init__(self, path, video_id, *, cancelled=lambda: False,
                 decoder_config: DecoderConfiguration | None = None,
                 index_provider: IndexProvider | None = None):
        self.index_provider = index_provider
        self.decoder_config = require_decoder_configuration(
            DecoderConfiguration.for_machine() if decoder_config is None else decoder_config)
        self.path, self.video_id, self.cancelled = Path(path), video_id, cancelled

    def scan(self, *, report=lambda text: None):
        """The complete frame index of the file.

        An index provider's verified index is returned without decoding. Otherwise
        the file is decoded completely between two checks of its hash
        (:func:`source_hash`), and the provider is offered the result. With a
        provider, *report* receives short texts saying which of these happens,
        and why.
        """
        def say(text):
            _log.info("%s: %s", self.path.name, text)
            report(text)

        recording = None
        if self.index_provider is not None:
            say("checking for a stored frame list")
            index, why = self.index_provider.load(self.video_id, self.path, self.cancelled)
            if index is not None:
                say("using stored frame list")
                return index
            say(f"stored frame list not used: {why}; checking video" if why
                else "checking video")
            recording = self.index_provider.record(self.video_id, self.path)
        before = source_hash(self.path, self.cancelled)
        source = VideoFrames(self.path, self.video_id, cancelled=self.cancelled,
                             decoder_config=self.decoder_config,
                             on_packet=None if recording is None else recording.on_packet)
        key_frames = []
        try:
            with closing(iter(source)) as frames:
                for frame in frames:
                    key_frames.append(frame.key_frame)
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
        if recording is not None:
            why = recording.publish(before, rows, key_frames, source.transform_id)
            say(f"frame list not stored: {why}; the video is checked again next run" if why
                else "frame list stored for next time")
        return index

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
        expected = index.ledger.source_sha256
        if source_hash(self.path, self.cancelled, expected) != expected:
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
