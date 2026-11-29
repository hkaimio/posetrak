# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Storage of verified video indexes (the ``video_*`` index tables); no media IO."""

from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
import hashlib
import json
import uuid

from posetrak.db.db import resolve_id_prefix

FORMAT_VERSION = 1
_NOW = "strftime('%Y-%m-%dT%H:%M:%SZ','now')"


class VerificationKind(StrEnum):
    SEQUENTIAL_DECODE = "sequential-decode"


class EditList(StrEnum):
    """The edit lists of the container's video tracks."""

    ABSENT = "absent"
    IDENTITY = "identity"
    NON_IDENTITY = "non-identity"


class IndexStorageError(ValueError):
    """Stored index rows do not agree with each other."""


def _digest(value):
    text = json.dumps(value, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class IndexFrame:
    ordinal: int
    pts: int
    time_base: Fraction
    is_keyframe: bool
    packet_offset: int | None


@dataclass(frozen=True, slots=True)
class StreamIndex:
    """The frames of one video stream; the schema of ``video_stream_indexes``
    documents the fields."""

    sha256: str
    stream_index: int
    container_format: str
    codec: str
    stream_time_base: Fraction
    pixel_format: str
    decoder_profile: str
    transform_id: str
    width: int
    height: int
    ledger_id: str
    edit_list: EditList
    frames: tuple[IndexFrame, ...]
    verification: VerificationKind = VerificationKind.SEQUENTIAL_DECODE
    format_version: int = FORMAT_VERSION

    def payload_digest(self):
        return _digest([[f.ordinal, f.pts, f.time_base.numerator, f.time_base.denominator,
                         f.is_keyframe, f.packet_offset] for f in self.frames])

    def identity(self, payload_digest):
        return _digest([self.sha256, self.stream_index, self.container_format, self.codec,
                        str(self.stream_time_base), self.pixel_format, self.decoder_profile,
                        self.transform_id, self.width, self.height, self.format_version,
                        self.verification, self.edit_list, len(self.frames), self.ledger_id,
                        payload_digest])


@dataclass(frozen=True, slots=True)
class FileState:
    """A file as the file system describes it; see ``video_source_locations``."""

    path: str
    identity: str | None
    byte_size: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class StoredIndex:
    index: StreamIndex
    location: FileState


def target_video_ids(session, target):
    """The ``capture_videos`` ids named by an id (prefix) of a video or of a capture."""
    try:
        return [resolve_id_prefix(session, "capture_videos", target)]
    except ValueError as video_error:
        try:
            capture_id = resolve_id_prefix(session, "captures", target)
        except ValueError as capture_error:
            raise ValueError(f"{video_error}; {capture_error}") from capture_error
    return [row[0] for row in session.execute(
        "SELECT id FROM capture_videos WHERE shot_id=? ORDER BY file_path,id", (capture_id,))]


def capture_video_file(session, video_id):
    """``(file path, recorded SHA-256 or None)`` of a capture video."""
    row = session.execute(
        "SELECT file_path,sha256 FROM capture_videos WHERE id=?", (video_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown capture video: {video_id}")
    return row[0], row[1]


def policy_ledger_frames(session, sha256):
    """``(ledger id, [(ordinal, pts, time base, pts segment)])`` of every stored
    time map ledger of the file content."""
    return [
        (row[0], [(f["ordinal"], f["pts"], Fraction(f["time_base"]), f["pts_segment"])
                  for f in json.loads(row[1])["frames"]])
        for row in session.execute(
            "SELECT id,payload_json FROM sync_frame_ledgers WHERE source_sha256=? ORDER BY id",
            (sha256,))
    ]


def store_index(session, video_id, index: StreamIndex, location: FileState) -> str:
    """Publish an index and bind the capture video to it, in one transaction.

    Returns the index id. Raises ValueError, storing nothing, if the video no
    longer names the indexed file or records a different hash.
    """
    payload = index.payload_digest()
    index_id = index.identity(payload)
    with session:
        path, recorded = capture_video_file(session, video_id)
        if path != location.path or recorded not in (None, index.sha256):
            raise ValueError("The video entry changed while it was being indexed")
        session.execute(
            f"INSERT OR IGNORE INTO video_source_assets VALUES (?,?,?,{_NOW})",
            (str(uuid.uuid4()), index.sha256, location.byte_size))
        asset_id = session.execute(
            "SELECT id FROM video_source_assets WHERE sha256=?", (index.sha256,)).fetchone()[0]
        session.execute(
            f"INSERT INTO video_source_locations VALUES (?,?,?,?,?,?,{_NOW}) "
            "ON CONFLICT(asset_id,path) DO UPDATE SET file_identity=excluded.file_identity,"
            "mtime_ns=excluded.mtime_ns,byte_size=excluded.byte_size,"
            "verified_at=excluded.verified_at",
            (str(uuid.uuid4()), asset_id, location.path, location.identity, location.mtime_ns,
             location.byte_size))
        location_id = session.execute(
            "SELECT id FROM video_source_locations WHERE asset_id=? AND path=?",
            (asset_id, location.path)).fetchone()[0]
        if not session.execute(
                "SELECT 1 FROM video_stream_indexes WHERE id=?", (index_id,)).fetchone():
            session.execute(
                f"INSERT INTO video_stream_indexes VALUES ({','.join('?' * 18)},{_NOW})",
                (index_id, asset_id, index.stream_index, index.container_format, index.codec,
                 index.stream_time_base.numerator, index.stream_time_base.denominator,
                 index.pixel_format, index.decoder_profile, index.transform_id, index.width,
                 index.height, index.format_version, index.verification, index.edit_list,
                 len(index.frames), index.ledger_id, payload))
            session.executemany(
                "INSERT INTO video_index_frames VALUES (?,?,?,?,?,?,?)",
                ((index_id, f.ordinal, f.pts, f.time_base.numerator, f.time_base.denominator,
                  int(f.is_keyframe), f.packet_offset) for f in index.frames))
        session.execute(
            "INSERT OR REPLACE INTO capture_video_indexes VALUES (?,?,?)",
            (video_id, index_id, location_id))
    return index_id


def load_index(session, video_id) -> StoredIndex | None:
    """The index bound to a capture video, checked against its digests but not
    against the file.

    Use :func:`posetrak.analysis.video_index.verified_index` to rely on it.
    """
    row = session.execute(
        "SELECT i.id,a.sha256,i.stream_index,i.container_format,i.codec,i.stream_time_base_num,"
        "i.stream_time_base_den,i.decoded_pixel_format,i.decoder_profile,i.transform_id,"
        "i.pixel_width,i.pixel_height,i.ledger_id,i.verification_kind,i.format_version,"
        "i.frame_count,i.payload_digest,l.path,l.file_identity,l.byte_size,l.mtime_ns,i.edit_list "
        "FROM capture_video_indexes c "
        "JOIN video_stream_indexes i ON i.id=c.index_id "
        "JOIN video_source_assets a ON a.id=i.asset_id "
        "JOIN video_source_locations l ON l.id=c.location_id AND l.asset_id=a.id "
        "WHERE c.capture_video_id=?", (video_id,)).fetchone()
    if row is None:
        if session.execute("SELECT 1 FROM capture_video_indexes WHERE capture_video_id=?",
                           (video_id,)).fetchone():
            raise IndexStorageError("Index binding refers to missing or unrelated rows")
        return None
    bases = {}  # one Fraction per distinct time base

    def base(num, den):
        if (num, den) not in bases:
            bases[num, den] = Fraction(num, den)
        return bases[num, den]

    frames = tuple(
        IndexFrame(f[0], f[1], base(f[2], f[3]), bool(f[4]), f[5])
        for f in session.execute(
            "SELECT ordinal,pts,time_base_num,time_base_den,is_keyframe,packet_offset "
            "FROM video_index_frames WHERE index_id=? ORDER BY ordinal", (row[0],)))
    index = StreamIndex(
        row[1], row[2], row[3], row[4], Fraction(row[5], row[6]), row[7], row[8], row[9],
        row[10], row[11], row[12], EditList(row[21]), frames, VerificationKind(row[13]), row[14])
    payload = index.payload_digest()
    if len(frames) != row[15] or payload != row[16] or index.identity(payload) != row[0]:
        raise IndexStorageError("Stored index rows do not match their digest")
    return StoredIndex(index, FileState(row[17], row[18], row[19], row[20]))
