# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Storage of verified video indexes (the ``video_*`` index tables); no media IO."""

from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
import hashlib
import json
import uuid

from posetrak.db.db import is_capture_number, resolve_id_prefix

FORMAT_VERSION = 1
TABLES = ("video_source_assets", "video_source_locations", "video_stream_indexes",
          "video_index_frames", "capture_video_indexes")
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


@dataclass(frozen=True, slots=True)
class BoundIndex:
    """The index of a capture video as one session holds it, to be copied to another."""

    video_id: str
    index_id: str
    stored: StoredIndex
    asset_created_at: str
    location_verified_at: str
    index_created_at: str


def target_video_ids(session, target):
    """The ``capture_videos`` ids named by an id (prefix) of a video or of a capture, or a capture number.

    What :func:`is_capture_number` is always the capture number.
    """
    try:
        if is_capture_number(target):
            raise ValueError(f"{target} is a capture number, not a video id")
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
        _insert_stream_index(session, index_id, asset_id, index, payload)
        session.execute(
            "INSERT OR REPLACE INTO capture_video_indexes VALUES (?,?,?)",
            (video_id, index_id, location_id))
    return index_id


def _insert_stream_index(session, index_id, asset_id, index, payload, created_at=None):
    """Insert the index and its frames unless the session has them; True if inserted."""
    if session.execute("SELECT 1 FROM video_stream_indexes WHERE id=?", (index_id,)).fetchone():
        return False
    session.execute(
        f"INSERT INTO video_stream_indexes VALUES ({','.join('?' * 18)},COALESCE(?,{_NOW}))",
        (index_id, asset_id, index.stream_index, index.container_format, index.codec,
         index.stream_time_base.numerator, index.stream_time_base.denominator,
         index.pixel_format, index.decoder_profile, index.transform_id, index.width,
         index.height, index.format_version, index.verification, index.edit_list,
         len(index.frames), index.ledger_id, payload, created_at))
    session.executemany(
        "INSERT INTO video_index_frames VALUES (?,?,?,?,?,?,?)",
        ((index_id, f.ordinal, f.pts, f.time_base.numerator, f.time_base.denominator,
          int(f.is_keyframe), f.packet_offset) for f in index.frames))
    return True


def has_index_tables(session) -> bool:
    found = {row[0] for row in session.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return found.issuperset(TABLES)


def read_bound_indexes(session, video_ids) -> tuple[BoundIndex, ...]:
    """The indexes bound to the given capture videos; none from a session without
    the index tables.

    Raises IndexStorageError, naming the video, if stored rows are damaged.
    """
    if not has_index_tables(session):
        return ()
    result = []
    for video_id in sorted(video_ids):
        try:
            stored = load_index(session, video_id)
        except ValueError as error:
            raise IndexStorageError(
                f"Video index of capture video {video_id} is damaged ({error}); build it again "
                "with 'posetrak video index' or skip the video index tables") from error
        if stored is None:
            continue
        row = session.execute(
            "SELECT c.index_id,a.created_at,l.verified_at,i.created_at "
            "FROM capture_video_indexes c "
            "JOIN video_stream_indexes i ON i.id=c.index_id "
            "JOIN video_source_assets a ON a.id=i.asset_id "
            "JOIN video_source_locations l ON l.id=c.location_id "
            "WHERE c.capture_video_id=?", (video_id,)).fetchone()
        result.append(BoundIndex(video_id, row[0], stored, row[1], row[2], row[3]))
    return tuple(result)


def index_row_counts(indexes) -> dict[str, int]:
    """The rows per table that *indexes* consist of."""
    frames = {b.index_id: len(b.stored.index.frames) for b in indexes}
    return dict(zip(TABLES, (
        len({b.stored.index.sha256 for b in indexes}),
        len({(b.stored.index.sha256, b.stored.location.path) for b in indexes}),
        len(frames), sum(frames.values()), len(indexes))))


def copy_indexes(session, indexes, *, note=lambda text: None) -> dict[str, int]:
    """Add another session's indexes within the caller's transaction; return the rows
    inserted per table.

    Rows the session already has stay as they are, and a video keeps the index it
    is already bound to. A copied location describes the file where it was
    verified; :func:`load_index` loads it, but only
    :func:`posetrak.analysis.video_index.verified_index` says whether the file
    here is that file.

    Raises IndexStorageError if a newly bound index does not load from this
    session; the caller must then roll back.
    """
    inserted = dict.fromkeys(TABLES, 0)
    for bound in indexes:
        index, location = bound.stored.index, bound.stored.location
        video = session.execute(
            "SELECT sha256 FROM capture_videos WHERE id=?", (bound.video_id,)).fetchone()
        if video is None or video[0] not in (None, index.sha256):
            reason = ("there is no such capture video" if video is None
                      else "the video records a different SHA-256")
            note(f"  video index of {bound.video_id} not copied: {reason}")
            continue
        current = session.execute(
            "SELECT index_id FROM capture_video_indexes WHERE capture_video_id=?",
            (bound.video_id,)).fetchone()
        if current is not None:
            if current[0] != bound.index_id:
                note(f"  video index of {bound.video_id} not copied: "
                     "the video already has a different index, which is kept")
            continue
        inserted["video_source_assets"] += session.execute(
            "INSERT OR IGNORE INTO video_source_assets VALUES (?,?,?,?)",
            (str(uuid.uuid4()), index.sha256, location.byte_size, bound.asset_created_at)).rowcount
        asset_id = session.execute(
            "SELECT id FROM video_source_assets WHERE sha256=?", (index.sha256,)).fetchone()[0]
        inserted["video_source_locations"] += session.execute(
            "INSERT OR IGNORE INTO video_source_locations VALUES (?,?,?,?,?,?,?)",
            (str(uuid.uuid4()), asset_id, location.path, location.identity, location.mtime_ns,
             location.byte_size, bound.location_verified_at)).rowcount
        location_id = session.execute(
            "SELECT id FROM video_source_locations WHERE asset_id=? AND path=?",
            (asset_id, location.path)).fetchone()[0]
        if _insert_stream_index(session, bound.index_id, asset_id, index, index.payload_digest(),
                                bound.index_created_at):
            inserted["video_stream_indexes"] += 1
            inserted["video_index_frames"] += len(index.frames)
        session.execute("INSERT INTO capture_video_indexes VALUES (?,?,?)",
                        (bound.video_id, bound.index_id, location_id))
        inserted["capture_video_indexes"] += 1
        try:
            load_index(session, bound.video_id)
        except ValueError as error:
            raise IndexStorageError(
                f"Video index of capture video {bound.video_id} cannot be used in the "
                f"destination session: {error}") from error
    return inserted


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


def stored_keyframes(session, video_id, frame_count):
    """Ordinals of the key frames of a capture video's stored index, or None when the video has no
    index or its index does not list *frame_count* frames (it describes another reading of the file)."""
    row = session.execute(
        "SELECT c.index_id, i.frame_count FROM capture_video_indexes c "
        "JOIN video_stream_indexes i ON i.id=c.index_id WHERE c.capture_video_id=?", (video_id,)).fetchone()
    if row is None or row[1] != frame_count:
        return None
    return frozenset(r[0] for r in session.execute(
        "SELECT ordinal FROM video_index_frames WHERE index_id=? AND is_keyframe=1", (row[0],)))
