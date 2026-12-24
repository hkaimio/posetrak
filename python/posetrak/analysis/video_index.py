# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Build, verify and compare the stored index of a video's presentation frames.

The index lists every frame of the first video stream with the ordinal, raw PTS
and time base the native decoder gives it. It is stored only when a complete
sequential decode and the demuxed packets agree; any doubt is a refusal.

An MP4 edit list does not decide this: an edit that only shifts timestamps keeps
every frame, while one that hides frames leaves fewer packets than the container
states, or packets without a decoded frame, and the file is refused for that.
The index records which edit list the file has. It establishes frame identity for
a sequential read only, not that decoding can start anywhere but the beginning.
"""

from contextlib import closing
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import sqlite3
import struct
import time

import av
import numpy as np

from posetrak.db import video_indexes as storage
from posetrak.db.video_hashes import file_state

from .decoder_configuration import DecoderConfiguration
from .native_source import (
    PRODUCER, NativeIndex, NativeSourceError, NativeView, ledger_of, source_hash,
)
from .native_video import (
    FrameIdentity, NoPresentationTime, VideoFrames, frame_rotation, upright_size,
)

_IDENTITY_EDIT = (0, 1, 0)  # media time, rate integer part, rate fraction


class Refusal(StrEnum):
    MISSING_FILE = "missing_file"
    UNREADABLE = "unreadable"
    INCOMPLETE = "incomplete"
    MISSING_PTS = "missing_pts"
    DUPLICATE_PTS = "duplicate_pts"
    PTS_RESET = "pts_reset"
    CHANGED_DIMENSIONS = "changed_dimensions"
    PACKET_MISMATCH = "packet_mismatch"
    UNSUPPORTED_VIEW = "unsupported_view"
    HASH_MISMATCH = "hash_mismatch"
    SOURCE_CHANGED = "source_changed"
    UNUSABLE_INDEX = "unusable_index"


class VideoIndexRefused(ValueError):
    def __init__(self, reason: Refusal, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


@dataclass(frozen=True, slots=True)
class BuildResult:
    index: storage.StreamIndex
    file: storage.FileState
    # Frames whose packet and decoder key-frame flags differ; the index holds the decoder's.
    keyframe_disagreements: int
    hash_seconds: float  # both hash checks
    decode_seconds: float


class IndexStatus(StrEnum):
    VERIFIED = "verified"
    ABSENT = "absent"
    STALE = "stale"


@dataclass(frozen=True, slots=True)
class IndexLookup:
    status: IndexStatus
    reason: str = ""  # why it is STALE
    stored: storage.StoredIndex | None = None  # only when VERIFIED


@dataclass(frozen=True, slots=True)
class LedgerParity:
    ledger_id: str
    frames: int
    mismatches: int  # differing rows plus the difference in length
    same_id: bool


@dataclass(frozen=True, slots=True)
class ParityReport:
    stored_frames: int
    decoded_frames: int
    pts_mismatches: int
    time_base_mismatches: int
    keyframe_mismatches: int
    size_mismatches: int
    first_mismatch: int | None  # ordinal
    ledgers: tuple[LedgerParity, ...]  # stored time map ledgers of the same file content
    seconds: float

    @property
    def matches(self):
        return self.first_mismatch is None and not any(ledger.mismatches for ledger in self.ledgers)


def _boxes(stream, start, end):
    while start + 8 <= end:
        stream.seek(start)
        size, kind = struct.unpack(">I4s", stream.read(8))
        header = 8
        if size == 1:
            size, header = int.from_bytes(stream.read(8), "big"), 16
        elif size == 0:
            size = end - start
        if size < header or start + size > end:
            raise VideoIndexRefused(Refusal.INCOMPLETE, f"MP4 box at byte {start} passes the end")
        yield kind, start + header, start + size
        start += size


def video_edits(path):
    """The edit list of every video track of an MP4/MOV file; empty for other files.

    Each edit is ``(media time, rate integer part, rate fraction)``.
    """
    size = Path(path).stat().st_size
    with Path(path).open("rb") as stream:
        if stream.read(8)[4:] not in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
            return []

        def children(span, wanted):
            return [(a, b) for kind, a, b in _boxes(stream, *span) if kind == wanted]

        movies = children((0, size), b"moov")
        if not movies:
            raise VideoIndexRefused(Refusal.INCOMPLETE, "MP4 file has no movie header (moov)")
        result = []
        for track in children(movies[0], b"trak"):
            handlers = [h for media in children(track, b"mdia") for h in children(media, b"hdlr")]
            if not handlers:
                continue
            stream.seek(handlers[0][0] + 8)
            if stream.read(4) != b"vide":
                continue
            edits = []
            for box in children(track, b"edts"):
                for start, end in children(box, b"elst"):
                    stream.seek(start)
                    data = stream.read(end - start)
                    # duration, media time, rate integer part, rate fraction
                    layout = struct.Struct(">QqhH" if data[:1] == b"\x01" else ">IihH")
                    count = int.from_bytes(data[4:8], "big")
                    if len(data) < 8 + count * layout.size:
                        raise VideoIndexRefused(Refusal.UNREADABLE, "Truncated MP4 edit list")
                    edits += [layout.unpack_from(data, 8 + i * layout.size)[1:] for i in range(count)]
            result.append(edits)
        return result


def edit_list_kind(path) -> storage.EditList:
    edits = [track for track in video_edits(path) if track]
    if not edits:
        return storage.EditList.ABSENT
    if all(track == [_IDENTITY_EDIT] for track in edits):
        return storage.EditList.IDENTITY
    return storage.EditList.NON_IDENTITY


def _hash(path, cancelled, expected):
    started = time.monotonic()
    try:
        sha256 = source_hash(path, cancelled, expected)
    except NativeSourceError as error:
        raise VideoIndexRefused(Refusal.SOURCE_CHANGED, str(error)) from error
    return sha256, time.monotonic() - started


class _Observation:
    """What a sequential decode of a file has to collect to prove an index of it.

    Create it before the file is first hashed: its file state is the one the
    file must still have when the index is made.
    """

    def __init__(self, path):
        if not Path(path).is_absolute() or not Path(path).is_file():
            raise VideoIndexRefused(Refusal.MISSING_FILE, f"No file at the absolute path {path}")
        self.path, self.before = path, file_state(path)
        self.edit_list = edit_list_kind(path)
        self.packets = []  # (pts, time base, key frame, byte offset, discard, corrupt)
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise VideoIndexRefused(Refusal.UNREADABLE, "No video stream")
            stream = container.streams.video[0]
            self.described = (stream.index, container.format.name, stream.codec_context.name,
                              stream.time_base, stream.codec_context.pix_fmt)
            self.expected_frames = stream.frames

    def on_packet(self, p):
        self.packets.append(
            (p.pts, p.time_base, p.is_keyframe, p.pos, p.is_discard, p.is_corrupt))

    def index(self, sha256, rows, keys, transform_id):
        """The index of the decoded *rows* and the number of differing key-frame flags."""
        if file_state(self.path) != self.before:
            raise VideoIndexRefused(Refusal.SOURCE_CHANGED, "File changed while it was being indexed")
        offsets, disagreements = _prove(rows, keys, self.packets, self.expected_frames)
        index = storage.StreamIndex(
            sha256, *self.described, PRODUCER, transform_id, rows[0].width, rows[0].height,
            ledger_of(sha256, rows, transform_id).id, self.edit_list,
            tuple(storage.IndexFrame(r.ordinal, r.pts, r.time_base, key, offset)
                  for r, key, offset in zip(rows, keys, offsets)))
        return index, disagreements


def build_index(path, *, expected_sha256=None, cancelled=lambda: False,
                progress=lambda phase, done, total: None) -> BuildResult:
    """Index a video file by decoding it completely between two checks of its hash.

    *progress* receives a phase name and, while decoding, the frames done and the
    container's frame count (0 if it states none).

    Raises
    ------
    VideoIndexRefused
        If the file cannot be given a verified index.
    InterruptedError
        If *cancelled* returns True.
    OSError
        If the file cannot be read.
    """
    try:
        observation = _Observation(path)
        progress("hashing", 0, 0)
        sha256, first_hash = _hash(path, cancelled, expected_sha256)
        if expected_sha256 not in (None, sha256):
            raise VideoIndexRefused(
                Refusal.HASH_MISMATCH, "File differs from the SHA-256 recorded for the video")
        started = time.monotonic()
        source = VideoFrames(
            path, "index", cancelled=cancelled, decoder_config=DecoderConfiguration.for_machine(),
            on_packet=observation.on_packet)
        keys = []
        with closing(iter(source)) as frames:
            for frame in frames:
                keys.append(frame.key_frame)
                progress("decoding", len(keys), observation.expected_frames)
        decode_seconds = time.monotonic() - started
    except (VideoIndexRefused, InterruptedError):
        raise
    except NoPresentationTime as error:
        raise VideoIndexRefused(Refusal.MISSING_PTS, str(error)) from error
    except av.FFmpegError as error:
        if isinstance(error, OSError):
            raise
        raise VideoIndexRefused(Refusal.UNREADABLE, str(error)) from error
    except ValueError as error:  # the native decoder refuses unsupported orientations
        raise VideoIndexRefused(Refusal.UNSUPPORTED_VIEW, str(error)) from error
    progress("hashing", 0, 0)
    after_sha256, second_hash = _hash(path, cancelled, sha256)
    if after_sha256 != sha256:
        raise VideoIndexRefused(Refusal.SOURCE_CHANGED, "File changed while it was being indexed")
    index, disagreements = observation.index(sha256, source.index, keys, source.transform_id)
    return BuildResult(index, observation.before, disagreements, first_hash + second_hash,
                       decode_seconds)


def _prove(rows, keys, packets, expected):
    """Check that decode and demux describe the same frames; return the packet byte
    offsets in presentation order and the number of differing key-frame flags."""
    def refuse(reason, detail):
        raise VideoIndexRefused(reason, detail)

    if not rows:
        refuse(Refusal.INCOMPLETE, "No frame was decoded")
    previous = None
    for row in rows:
        if (row.width, row.height) != (rows[0].width, rows[0].height):
            refuse(Refusal.CHANGED_DIMENSIONS, f"Picture size changes at ordinal {row.ordinal}")
        current = row.pts * row.time_base
        if previous is not None and current <= previous:
            refuse(Refusal.DUPLICATE_PTS if current == previous else Refusal.PTS_RESET,
                   f"PTS does not increase at ordinal {row.ordinal}")
        previous = current
    if corrupt := sum(p[5] for p in packets):
        refuse(Refusal.UNREADABLE, f"{corrupt} packets are marked corrupt")
    if any(p[0] is None or p[1] is None for p in packets):
        refuse(Refusal.MISSING_PTS, "A packet has no PTS")
    if expected and len(packets) != expected:
        refuse(Refusal.INCOMPLETE,
               f"Container states {expected} frames, {len(packets)} were read (truncated file, "
               "or an edit list that leaves frames out)")
    ordered = sorted(packets, key=lambda p: p[0] * p[1])
    if [(p[0], p[1]) for p in ordered] != [(r.pts, r.time_base) for r in rows]:
        refuse(Refusal.PACKET_MISMATCH,
               f"Times of {len(packets)} packets ({sum(p[4] for p in packets)} marked discard) "
               f"and {len(rows)} decoded frames differ")
    offsets = [p[3] if p[3] is not None and p[3] >= 0 else None for p in ordered]
    return offsets, sum(bool(p[2]) != key for p, key in zip(ordered, keys))


def verified_index(session, video_id, *, evidence=False, full=False,
                   cancelled=lambda: False) -> IndexLookup:
    """The stored index of a capture video, if its file still is the indexed one.

    The default check compares the path, file identity, size and modification
    time. That is enough to display frames but not to admit new evidence,
    because the session's location may describe a file on another computer. With
    *evidence* this computer must also have the content's hash for the file's
    present state, and hashes the whole file if it has not; *full* hashes it in
    any case.
    """
    def stale(reason):
        return IndexLookup(IndexStatus.STALE, reason)

    try:
        stored = storage.load_index(session, video_id)
    except storage.IndexStorageError as error:
        return stale(str(error))
    if stored is None:
        return IndexLookup(IndexStatus.ABSENT)
    index, location = stored.index, stored.location
    path, recorded = storage.capture_video_file(session, video_id)
    if (index.format_version, index.decoder_profile) != (storage.FORMAT_VERSION, PRODUCER):
        return stale(f"index was made by another decoder or format ({index.decoder_profile})")
    if path != location.path:
        return stale("the video's path differs from the verified location")
    if recorded not in (None, index.sha256):
        return stale("the video's recorded SHA-256 differs from the indexed content")
    try:
        if file_state(path) != location:
            return stale("file identity, size or modification time changed")
        if evidence and (source_hash(path, cancelled, index.sha256, full=full) != index.sha256
                         or file_state(path) != location):
            return stale("file content differs from the indexed content")
    except NativeSourceError as error:
        return stale(str(error))
    except InterruptedError:  # an OSError, but says nothing about the file
        raise
    except OSError as error:
        return stale(f"file cannot be read: {error}")
    return IndexLookup(IndexStatus.VERIFIED, stored=stored)


def reuse_index(session, video_id, *, cancelled=lambda: False) -> bool:
    """Accept a video's stored index for the file the video names now, after a move
    or a copy: the file's hash is verified (``source_hash``) and nothing is
    decoded.

    Returns False, writing nothing, if the index is verified already.

    Raises
    ------
    VideoIndexRefused
        If there is no usable index or the file is not the indexed content.
        Nothing is written.
    InterruptedError
        If *cancelled* returns True.
    OSError
        If the file cannot be read.
    """
    def refuse(reason, detail):
        raise VideoIndexRefused(reason, detail)

    if verified_index(session, video_id).status == IndexStatus.VERIFIED:
        return False
    try:
        stored = storage.load_index(session, video_id)
    except storage.IndexStorageError as error:
        refuse(Refusal.UNUSABLE_INDEX, str(error))
    if stored is None:
        refuse(Refusal.UNUSABLE_INDEX, "No index is stored for the video")
    index = stored.index
    if (index.format_version, index.decoder_profile) != (storage.FORMAT_VERSION, PRODUCER):
        refuse(Refusal.UNUSABLE_INDEX,
               f"Index was made by another decoder or format ({index.decoder_profile}, format "
               f"{index.format_version}); this program has {PRODUCER}, format "
               f"{storage.FORMAT_VERSION}")
    path, recorded = storage.capture_video_file(session, video_id)
    if recorded not in (None, index.sha256):
        refuse(Refusal.HASH_MISMATCH,
               "The video's recorded SHA-256 differs from the indexed content")
    if not Path(path).is_absolute() or not Path(path).is_file():
        refuse(Refusal.MISSING_FILE, f"No file at the absolute path {path}")
    before = file_state(path)
    sha256, _ = _hash(path, cancelled, index.sha256)
    if file_state(path) != before:
        refuse(Refusal.SOURCE_CHANGED, "File changed while it was being hashed")
    if sha256 != index.sha256:
        refuse(Refusal.HASH_MISMATCH, "File content differs from the indexed content")
    storage.store_index(session, video_id, index, before)
    return True


_NOT_STORABLE = (ValueError, OSError, sqlite3.Error, av.FFmpegError)


class SessionIndexProvider:
    """The session's verified video indexes, as a ``NativeSource`` index provider.

    Nothing here makes a scan fail: what cannot be loaded or stored is reported
    as a reason, and the file is decoded as without an index. Use it from the
    thread that owns *session*.
    """

    def __init__(self, session):
        self.session = session

    def load(self, video_id, path, cancelled):
        try:
            found = verified_index(self.session, video_id, evidence=True, cancelled=cancelled)
            if (found.status == IndexStatus.STALE and not self.session.in_transaction
                    and verified_index(self.session, video_id).status == IndexStatus.STALE):
                # A copied or moved file has another place or identity; its hash tells whether the index is still
                # its own, which is much faster than decoding it again.
                try:
                    if reuse_index(self.session, video_id, cancelled=cancelled):
                        found = verified_index(self.session, video_id, evidence=True, cancelled=cancelled)
                except InterruptedError:
                    raise
                except _NOT_STORABLE:
                    pass  # the first reason says why the file is decoded
        except (ValueError, sqlite3.Error) as error:
            return None, str(error)
        if found.status != IndexStatus.VERIFIED:
            return None, found.reason
        stored = found.stored.index
        if Path(found.stored.location.path) != Path(path):
            return None, "the scanned file is not the video's verified file"
        rows = tuple(
            FrameIdentity(video_id, f.ordinal, f.pts, f.time_base, stored.width, stored.height)
            for f in stored.frames)
        ledger = ledger_of(stored.sha256, rows, stored.transform_id)
        if ledger.id != stored.ledger_id:
            return None, "the stored frames do not reproduce their ledger"
        view = NativeView(stored.width, stored.height, stored.transform_id)
        return NativeIndex(video_id, ledger, view, rows), ""

    def record(self, video_id, path):
        return _SessionRecording(self.session, video_id, path)


class _SessionRecording:
    def __init__(self, session, video_id, path):
        self.session, self.video_id = session, video_id
        self.observation, self.refusal = None, ""
        try:
            # The index is bound to the path as the session spells it.
            recorded = storage.capture_video_file(session, video_id)[0]
            if Path(recorded) != Path(path):
                raise ValueError("the scanned file is not the video's file")
            self.observation = _Observation(recorded)
        except _NOT_STORABLE as error:
            self.refusal = str(error)

    def on_packet(self, packet):
        if self.observation is not None:
            self.observation.on_packet(packet)

    def publish(self, source_sha256, identities, key_frames, transform_id):
        if self.observation is None:
            return self.refusal
        try:
            index, _ = self.observation.index(source_sha256, identities, key_frames, transform_id)
            storage.store_index(self.session, self.video_id, index, self.observation.before)
        except _NOT_STORABLE as error:
            return str(error)
        return ""


class PassRecorder:
    """What a reader that decodes a file for another purpose can keep of its first
    complete sequential pass, so that the file's index need not be decoded again.

    Give :meth:`start` 's result to ``VideoFrames`` as ``on_packet`` and call
    :meth:`finish` with the reader after every frame was consumed. Later passes
    are not recorded, and a pass that ends early (a window, a seek, an error)
    leaves nothing: :attr:`complete` is False until a full pass has finished.
    The recording is not an index. It is proved only by :func:`publish_pass`,
    with the rules of :func:`build_index`.
    """

    def __init__(self):
        self.packets, self.keys, self.rows, self.transform_id = [], [], None, None
        self._started = False

    @property
    def complete(self):
        return self.rows is not None

    def start(self):
        """The ``on_packet`` callback of the next pass, or None if this recorder
        has a pass already or is recording one."""
        if self._started:
            return None
        self._started = True
        return self._on_packet

    def _on_packet(self, p):
        self.packets.append(
            (p.pts, p.time_base, p.is_keyframe, p.pos, p.is_discard, p.is_corrupt))

    def reset(self):
        """Forget an unfinished pass, so that the next one is recorded instead."""
        if not self.complete:
            self.packets, self.keys, self._started = [], [], False

    def key(self, frame):
        """Note the key-frame flag of the next decoded *frame* of the recorded pass."""
        self.keys.append(frame.key_frame)

    def finish(self, source):
        """The recorded pass has consumed *source*, a finished ``VideoFrames``."""
        if source.complete and source.index and len(self.keys) == len(source.index):
            self.rows, self.transform_id = tuple(source.index), source.transform_id

    def save(self, path, sha256):
        """Write a complete recording to *path* (an ``.npz``); False if there is none
        or a packet lacks the PTS the proof needs."""
        if not self.complete or any(p[0] is None or p[1] is None for p in self.packets):
            return False
        rows, packets = self.rows, self.packets
        np.savez_compressed(
            path, sha256=sha256, transform_id=self.transform_id,
            row_pts=[r.pts for r in rows],
            row_time_base=[(r.time_base.numerator, r.time_base.denominator) for r in rows],
            row_size=[(r.width, r.height) for r in rows],
            row_segment=[r.pts_segment for r in rows], keys=self.keys,
            packet_pts=[p[0] for p in packets],
            packet_time_base=[(p[1].numerator, p[1].denominator) for p in packets],
            packet_flags=[(p[2], p[4], p[5]) for p in packets],
            packet_pos=[-1 if p[3] is None else p[3] for p in packets])
        return True


def publish_pass(recording, saved, video_id, expected_sha256):
    """Store the index of a pass that :meth:`PassRecorder.save` wrote to *saved*.

    *recording* is ``SessionIndexProvider.record`` 's result, made before the file
    was first read, and *expected_sha256* the hash the file was authenticated
    against before and after the pass. The index must pass the checks of a
    decode made for the index. Returns why it was not stored, or "".
    """
    try:
        with np.load(saved, allow_pickle=False) as z:
            if str(z["sha256"]) != expected_sha256:
                return "the recorded pass is of another file content"
            rows = tuple(
                FrameIdentity(video_id, n, int(pts), Fraction(int(b[0]), int(b[1])),
                              int(size[0]), int(size[1]), pts_segment=int(segment))
                for n, (pts, b, size, segment) in enumerate(zip(
                    z["row_pts"], z["row_time_base"], z["row_size"], z["row_segment"])))
            keys = [bool(k) for k in z["keys"]]
            transform_id = str(z["transform_id"])
            for pts, base, (key, discard, corrupt), pos in zip(
                    z["packet_pts"], z["packet_time_base"], z["packet_flags"], z["packet_pos"]):
                recording.on_packet(SimpleNamespace(
                    pts=int(pts), time_base=Fraction(int(base[0]), int(base[1])),
                    is_keyframe=bool(key), pos=int(pos), is_discard=bool(discard),
                    is_corrupt=bool(corrupt)))
    except (OSError, KeyError, ValueError) as error:
        return f"the recorded pass is unreadable: {error}"
    if len(keys) != len(rows):
        return "the recorded pass lists a different number of key-frame flags and frames"
    return recording.publish(expected_sha256, rows, keys, transform_id)


def check_parity(session, stored: storage.StoredIndex, *, cancelled=lambda: False,
                 progress=lambda phase, done, total: None) -> ParityReport:
    """Compare a stored index with a new plain decode and with stored time map ledgers.

    The decode shares no code with the producer but uses the same FFmpeg
    library, so agreement shows self-consistency, not independent correctness.
    """
    index = stored.index
    started = time.monotonic()
    count, first = 0, None
    totals = [0, 0, 0, 0]
    with av.open(stored.location.path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "FRAME"
        for frame in container.decode(stream):
            if cancelled():
                raise InterruptedError("Parity check cancelled")
            if count < len(index.frames):
                row = index.frames[count]
                rotation = frame_rotation(container, stream, frame, stored.location.path)
                differs = (frame.pts != row.pts, frame.time_base != row.time_base,
                           bool(frame.key_frame) != row.is_keyframe,
                           upright_size(rotation, frame.width, frame.height)
                           != (index.width, index.height))
                totals = [n + d for n, d in zip(totals, differs)]
                if first is None and any(differs):
                    first = count
            count += 1
            progress("decoding", count, len(index.frames))
    if first is None and count != len(index.frames):
        first = min(count, len(index.frames))
    own = [(f.ordinal, f.pts, f.time_base, 0) for f in index.frames]
    ledgers = tuple(
        LedgerParity(ledger_id, len(rows),
                     sum(a != b for a, b in zip(own, rows)) + abs(len(own) - len(rows)),
                     ledger_id == index.ledger_id)
        for ledger_id, rows in storage.policy_ledger_frames(session, index.sha256))
    return ParityReport(len(index.frames), count, *totals, first, ledgers,
                        time.monotonic() - started)
