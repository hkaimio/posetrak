# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Single loading and format-admission boundary for stored timing."""

from dataclasses import dataclass
import sqlite3

from posetrak.sync.job import ConsumerRequirements, SyncReferenceError
from posetrak.sync.legacy import SyncPoint, SyncTable, LegacyVideo, LegacyRecord
from posetrak.sync.time_map import TimeMap
from posetrak.sync.values import ParsedTimeMap, SyncLoadError

LEGACY = "legacy-anchors"
POLICY = "policy-time-map-v2"


class UnsupportedSyncFormat(SyncLoadError):
    def __init__(self, config_id, actual_format, requested_format=None, *, consumer=None):
        self.config_id = config_id
        self.actual_format = actual_format
        self.requested_format = requested_format
        self.consumer = consumer
        if consumer and requested_format == LEGACY and actual_format == POLICY:
            message = (
                f"{consumer} requires a validated native frame-index producer for policy timing"
            )
        else:
            prefix = f"{consumer}: " if consumer else ""
            message = f"{prefix}Unsupported sync configuration format {actual_format!r}"
            if requested_format:
                message += f"; expected {requested_format}"
        super().__init__(message, code="unsupported_format", path="$.format")
        # Keep the public consumer refusal unprefixed while retaining structured diagnostics.
        self.args = (message,)


@dataclass(frozen=True, slots=True)
class LegacyConfig:
    config_id: str
    capture_id: str
    anchors: tuple[SyncPoint, ...]
    fps_by_video: tuple[tuple[str, float | None], ...]
    format: str = LEGACY
    videos: tuple[LegacyVideo, ...] = ()
    camera_labels: tuple[tuple[str, str | None], ...] = ()
    session_labels: tuple[tuple[str, str | None], ...] = ()

    def table(self):
        return SyncTable(
            list(self.anchors), {video: float(fps) for video, fps in self.fps_by_video}
        )

    def video_ids(self):
        return tuple(video for video, _ in self.fps_by_video)

    def records(
        self,
        columns,
        *,
        video_id=None,
        camera_id=None,
        video_camera_id=None,
        capture_id=None,
        order_by=(),
        limit=None,
        require_camera=None,
    ):
        """Adapt row-shaped callers until they migrate to typed anchors, then remove this adapter."""
        videos = {v.video_id: v for v in self.videos}
        fps = dict(self.fps_by_video)
        labels = dict(self.camera_labels)
        session_labels = dict(self.session_labels)
        rows = []
        for anchor in self.anchors:
            video = videos.get(anchor.shot_video_id)
            actual_camera = video.camera_id if video else anchor.camera_instance_id
            actual_capture = video.capture_id if video else self.capture_id
            if (
                (video_id is not None and anchor.shot_video_id != video_id)
                or (camera_id is not None and anchor.camera_instance_id != camera_id)
                or (video_camera_id is not None and actual_camera != video_camera_id)
                or (capture_id is not None and actual_capture != capture_id)
            ):
                continue
            if require_camera == "stored" and anchor.camera_instance_id not in labels:
                continue
            if require_camera == "video" and actual_camera not in labels:
                continue
            data = {
                "camera_instance_id": anchor.camera_instance_id,
                "shot_video_id": anchor.shot_video_id,
                "video_frame": anchor.video_frame,
                "timestamp_s": anchor.timestamp_s,
                "actual_fps": fps.get(anchor.shot_video_id),
                "video_camera_instance_id": actual_camera,
                "file_path": video.file_path if video else None,
                "video_label": labels.get(actual_camera),
                "cam_label": session_labels.get(anchor.camera_instance_id),
            }
            rows.append(data)
        if order_by:
            rows.sort(key=lambda row: tuple((row[key] is not None, row[key]) for key in order_by))
        if limit is not None:
            rows = rows[:limit]
        fields, names = zip(*columns)
        return tuple(LegacyRecord(tuple(names), tuple(row[key] for key in fields)) for row in rows)

    def first_record(self, columns, **kwargs):
        return next(iter(self.records(columns, limit=1, **kwargs)), None)


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    config_id: str
    capture_id: str
    configuration: ParsedTimeMap
    format: str = POLICY

    def clock(self):
        return TimeMap.from_snapshot(self.configuration)


@dataclass(frozen=True, slots=True)
class ConfigSummary:
    """Listing facts of one stored configuration, readable without loading its map."""

    config_id: str
    capture_id: str
    format: str
    created_by: str | None
    parent_config_id: str | None  # map this one was derived from; None if not recorded
    refinement: bool  # stored as an overlay on its parent
    selected: bool  # the capture's explicit selection
    name: str = ""  # readable name ("Wand sync 2"); created_by or "sync" when none is stored


_IDENTITY_SQL = (
    "SELECT c.id, json_extract(p.metadata_json,'$.provenance.analysis_sha256'),"
    " json_extract(p.metadata_json,'$.provenance.candidate_id'),"
    " (SELECT group_concat(shot_video_id) FROM (SELECT shot_video_id FROM sync_map_videos"
    "   WHERE sync_config_id=c.id ORDER BY shot_video_id)) "
    "FROM sync_configs c JOIN sync_map_policies p ON p.sync_config_id=c.id "
    "LEFT JOIN sync_wand_analyses a ON a.sync_config_id=c.id "
    "WHERE c.shot_id=? AND c.format=? "
    "AND json_extract(p.metadata_json,'$.provenance.refinement_overlay') IS NOT 1 "
    "AND (a.manifest_json IS NULL OR json_extract(a.manifest_json,'$.prior_qualification') IS NULL) "
    "AND json_extract(p.metadata_json,'$.provenance.analysis_sha256') IS NOT NULL "
    "AND json_extract(p.metadata_json,'$.provenance.candidate_id') IS NOT NULL ORDER BY c.rowid")


def duplicate_timings(connection, capture_id):
    """{duplicate id: representative id} of the capture's identical timings; nothing is changed or deleted.

    Two time maps are the same timing when they come from the same analysis and candidate, cover the same
    capture videos. A requalification (a map whose manifest records a prior qualification) is a deliberate new
    version and is never a duplicate. The oldest is the representative; refinement overlays are never duplicates.
    """
    first, duplicates = {}, {}
    for config_id, analysis, candidate, videos in connection.execute(_IDENTITY_SQL, (capture_id, POLICY)):
        duplicates_of = first.setdefault((analysis, candidate, videos), config_id)
        if duplicates_of != config_id:
            duplicates[config_id] = duplicates_of
    return duplicates


def resolve_config_id(connection, config_id):
    """The representative of a timing that has an identical older one, else *config_id* itself."""
    if config_id is None:
        return None
    row = connection.execute("SELECT shot_id FROM sync_configs WHERE id=?", (config_id,)).fetchone()
    return duplicate_timings(connection, row[0]).get(config_id, config_id) if row else config_id


def _clocks(connection, config_id):
    """{video id: its stored clock models} of the videos a timing has a clock for."""
    clocks = {}
    for video, payload in connection.execute(
            "SELECT v.shot_video_id,m.payload_json FROM sync_map_videos v JOIN sync_clock_models m "
            "ON m.sync_config_id=v.sync_config_id AND m.shot_video_id=v.shot_video_id "
            "WHERE v.sync_config_id=? ORDER BY v.shot_video_id,m.payload_json", (config_id,)):
        clocks.setdefault(video, []).append(payload)
    return clocks


_FINE_BASE = "json_extract(p.metadata_json,'$.provenance.fine_timing.base_sync_config_id')"


def base_timing(connection, config_id):
    """The timing that *config_id* adds fine stretches to; *config_id* itself if it is no such version."""
    row = connection.execute(
        f"SELECT b.id FROM sync_map_policies p JOIN sync_configs b ON b.id={_FINE_BASE} "
        "WHERE p.sync_config_id=?", (config_id,)).fetchone()
    return row[0] if row else config_id


def finest_timing(connection, config_id):
    """The newest version of a timing with fine stretches, which has all measured so far; *config_id* itself
    if it has none."""
    if config_id is None:
        return None
    row = connection.execute(
        "SELECT c.id FROM sync_configs c JOIN sync_map_policies p ON p.sync_config_id=c.id "
        f"WHERE {_FINE_BASE}=? ORDER BY c.rowid DESC LIMIT 1",
        (resolve_config_id(connection, base_timing(connection, config_id)),)).fetchone()
    return row[0] if row else config_id


def equivalent_config_ids(connection, config_id):
    """The timings that are the same as *config_id*, for matching rows stored on any of them.

    Its representative first, then its duplicates and the versions that only add cameras to it or that it
    adds cameras to: every camera of the smaller one has exactly the same clock in the other. Then the
    versions of all these with fine stretches, which correct the same clocks by a little.
    """
    rep = resolve_config_id(connection, config_id and base_timing(connection, config_id))
    if rep is None:
        return []
    row = connection.execute("SELECT shot_id FROM sync_configs WHERE id=?", (rep,)).fetchone()
    if row is None:
        return [rep]
    duplicates = duplicate_timings(connection, row[0])
    same = {rep}
    mine = _clocks(connection, rep)
    # Overlays and requalifications, which _IDENTITY_SQL leaves out, are versions of their own.
    versions = [r[0] for r in connection.execute(_IDENTITY_SQL, (row[0], POLICY)) if r[0] not in duplicates]
    for other in versions if rep in versions and mine else ():
        clocks = _clocks(connection, other)
        small, large = sorted((mine, clocks), key=len)
        if small and small.items() <= large.items():
            same.add(other)
    found = [rep, *(same - {rep}), *(d for d, r in duplicates.items() if r in same)]
    return found + [r[0] for r in connection.execute(
        "SELECT c.id FROM sync_configs c JOIN sync_map_policies p ON p.sync_config_id=c.id "
        f"WHERE c.shot_id=? AND {_FINE_BASE} IN ({','.join('?' * len(found))})", (row[0], *found))]


def same_timing(connection, a, b):
    """Whether two timings are the same one: identical, or one only adds cameras or fine stretches to the other."""
    return a == b or (a is not None and b is not None and b in equivalent_config_ids(connection, a))


class SyncConfigRepository:
    """Borrow a connection for a load; returned values own all their data."""

    def __init__(self, connection):
        self._connection = connection

    def _header(self, config_id):
        columns = {row[1] for row in self._connection.execute("PRAGMA table_info(sync_configs)")}
        if not columns:
            raise SyncLoadError("Missing sync configuration storage", code="missing_storage")
        fmt = "format" if "format" in columns else "'legacy-anchors'"
        row = self._connection.execute(
            f"SELECT shot_id,{fmt} FROM sync_configs WHERE id=?", (config_id,)
        ).fetchone()
        if row is None:
            raise SyncLoadError("Unknown sync configuration", code="unknown_config")
        return row[0], row[1]

    def is_legacy(self, config_id):
        """False only for a stored configuration in a time-map format."""
        if config_id is None:
            return True
        try:
            return self._header(config_id)[1] == LEGACY
        except SyncLoadError:
            return True

    def list_capture_configs(self, capture_id):
        """Every configuration of the capture, oldest first, without identical duplicates of a timing and
        versions that only add fine stretches to one."""
        rows = self._connection.execute(
            "SELECT c.id,c.format,c.created_by,"
            "json_extract(p.metadata_json,'$.provenance.parent_sync_config_id'),"
            "json_extract(p.metadata_json,'$.provenance.refinement_overlay'),"
            f"s.capture_id IS NOT NULL, c.name, {_FINE_BASE} "
            "FROM sync_configs c "
            "LEFT JOIN sync_map_policies p ON p.sync_config_id=c.id "
            "LEFT JOIN capture_sync_selections s "
            "ON s.sync_config_id=c.id AND s.capture_id=c.shot_id "
            "WHERE c.shot_id=? ORDER BY c.rowid",
            (capture_id,),
        ).fetchall()
        hidden = duplicate_timings(self._connection, capture_id)
        return [
            ConfigSummary(r[0], capture_id, r[1], r[2], r[3], bool(r[4]), bool(r[5]),
                          r[6] or r[2] or "sync")
            for r in rows if r[0] not in hidden and r[7] is None
        ]

    def load(self, config_id, requirements=None):
        try:
            capture, fmt = self._header(config_id)
            if fmt == LEGACY:
                return self._legacy(config_id, capture)
            if fmt == POLICY:
                return self._policy(config_id, capture, requirements or ConsumerRequirements())
            if fmt == "policy-recording-map-v1":
                from .recording_policy import load_recording_policy
                base = self._policy(config_id, capture, ConsumerRequirements())
                return load_recording_policy(self._connection, base, requirements or ConsumerRequirements())
            raise UnsupportedSyncFormat(config_id, fmt)
        except sqlite3.DatabaseError as error:
            raise SyncLoadError(str(error), code="invalid_storage") from error

    def load_recording(self, config_id, requirements=None):
        from .recording_policy import CAPABILITIES, FORMAT
        capture, fmt = self._header(config_id)
        if fmt != FORMAT:
            raise UnsupportedSyncFormat(config_id, fmt, FORMAT)
        return self.load(config_id, requirements or ConsumerRequirements(capabilities=CAPABILITIES))

    def load_legacy(self, config_id, *, consumer):
        if not isinstance(consumer, str) or not consumer.strip():
            raise ValueError("A legacy consumer name is required")
        try:
            capture, fmt = self._header(config_id)
            if fmt != LEGACY:
                raise UnsupportedSyncFormat(config_id, fmt, LEGACY, consumer=consumer)
            return self._legacy(config_id, capture)
        except sqlite3.DatabaseError as error:
            raise SyncLoadError(str(error), code="invalid_storage") from error

    def load_policy(self, config_id, requirements=None):
        try:
            capture, fmt = self._header(config_id)
            if fmt != POLICY:
                raise UnsupportedSyncFormat(config_id, fmt, POLICY)
            return self._policy(config_id, capture, requirements or ConsumerRequirements())
        except sqlite3.DatabaseError as error:
            raise SyncLoadError(str(error), code="invalid_storage") from error

    def _legacy(self, config_id, capture):
        rows = self._connection.execute(
            "SELECT sp.camera_instance_id,sp.shot_video_id,sp.video_frame,sp.timestamp_s,sv.actual_fps "
            "FROM sync_points sp JOIN capture_videos sv ON sv.id=sp.shot_video_id "
            "WHERE sp.sync_config_id=?",
            (config_id,),
        ).fetchall()
        anchors = tuple(SyncPoint(row[0], row[1], row[2], row[3]) for row in rows)
        fps = tuple(sorted({row[1]: row[4] for row in rows}.items()))
        video_columns = {
            r[1] for r in self._connection.execute("PRAGMA table_info(capture_videos)")
        }
        selection = [
            field if field in video_columns else "NULL"
            for field in ("id", "shot_id", "camera_instance_id", "file_path", "actual_fps")
        ]
        ids = tuple(dict.fromkeys(anchor.shot_video_id for anchor in anchors))
        videos = ()
        if ids:
            rows = self._connection.execute(
                "SELECT "
                + ",".join(selection)
                + " FROM capture_videos WHERE id IN ("
                + ",".join("?" for _ in ids)
                + ")",
                ids,
            ).fetchall()
            videos = tuple(LegacyVideo(*row) for row in rows)
        tables = {
            r[0]
            for r in self._connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        labels, session_labels = (), ()
        if "camera_instances" in tables:
            labels = tuple(
                tuple(row)
                for row in self._connection.execute("SELECT id,label FROM camera_instances")
            )
            session_labels = labels
            if {"session_cameras", "captures"} <= tables:
                session_labels = tuple(
                    tuple(row)
                    for row in self._connection.execute(
                        "SELECT ci.id,COALESCE(sc.label,ci.label) FROM camera_instances ci "
                        "LEFT JOIN session_cameras sc ON sc.camera_instance_id=ci.id AND "
                        "sc.session_id=(SELECT session_id FROM captures WHERE id=?)",
                        (capture,),
                    )
                )
        return LegacyConfig(
            config_id, capture, anchors, fps, LEGACY, videos, labels, session_labels
        )

    def _policy(self, config_id, capture, requirements):
        from .time_maps import _load_policy_payload

        try:
            timeline = _load_policy_payload(self._connection, config_id)
        except SyncLoadError:
            raise
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            raise SyncLoadError(str(error), code="invalid_storage") from error
        for video in timeline.videos.values():
            row = self._connection.execute(
                "SELECT shot_id,camera_instance_id,camera_mode_id,first_video_frame,last_video_frame FROM capture_videos WHERE id=?",
                (video.video_id,),
            ).fetchone()
            if (
                row is None
                or not isinstance(row[3], int)
                or not isinstance(row[4], int)
                or row[0] != capture
                or row[1] != video.camera_id
                or (video.mode_id is not None and row[2] != video.mode_id)
                or row[3] > 0
                or row[4] < len(video.ledger.frames) - 1
            ):
                raise SyncLoadError(
                    "Policy capture/video/camera association mismatch", code="invalid_binding"
                )
        if set(timeline.snapshot.required_capabilities) - set(requirements.capabilities):
            raise SyncLoadError(
                "Consumer lacks required timing capabilities", code="unsupported_capability"
            )
        if all(
            value is None
            for value in (
                requirements.reference_id,
                requirements.reference_kind,
                requirements.epoch_id,
            )
        ):
            return PolicyConfig(config_id, capture, timeline.snapshot)
        for video in timeline.videos.values():
            for interval in video.intervals:
                if interval.model_id is None:
                    continue
                if not any(
                    timeline.time_for_frame(timeline.address(video.video_id, n)).usable
                    for n in range(interval.first_frame, interval.end_frame)
                ):
                    continue
                model = next(m for m in video.models if m.id == interval.model_id)
                ref = model.reference
                if (
                    requirements.reference_id is not None and ref.id != requirements.reference_id
                ) or (
                    requirements.reference_kind is not None
                    and ref.kind != requirements.reference_kind
                ):
                    raise SyncReferenceError(
                        "Required physical reference mismatch", code="reference_mismatch"
                    )
                if (
                    requirements.epoch_id is not None
                    and ref.epoch.epoch_id != requirements.epoch_id
                ):
                    raise SyncReferenceError(
                        "Required emission epoch mismatch", code="epoch_mismatch"
                    )
        return PolicyConfig(config_id, capture, timeline.snapshot)
