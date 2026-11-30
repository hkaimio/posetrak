# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Owned SQLite row snapshots and validated policy transfer closure."""

from dataclasses import dataclass
import math
import sqlite3
import struct

from .sync_repository import PolicyConfig, SyncConfigRepository
from .video_indexes import TABLES as INDEX_TABLES, BoundIndex, read_bound_indexes


def _load_config(repository, key):
    # Transfer explicitly supports recording closure; generic readers remain gated.
    return (repository.load_recording(key)
            if repository._header(key)[1] == 'policy-recording-map-v1'
            else repository.load(key))


class TransferError(ValueError):
    """An inadmissible transfer; code/table/key identify the failed dependency."""

    def __init__(self, message, *, code="invalid_dependency", table=None, key=None):
        super().__init__(message)
        self.code, self.table, self.key = code, table, key


@dataclass(frozen=True, slots=True)
class RootSelection:
    table: str
    ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TableSnapshot:
    table: str
    columns: tuple[str, ...]
    primary_key: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]


@dataclass(frozen=True, slots=True)
class TransferPlan:
    schema_version: int
    tables: tuple[TableSnapshot, ...]
    config_ids: tuple[str, ...]
    sequence_ids: tuple[str, ...]
    capture_ids: tuple[str, ...]
    # Merged by content, unlike the rows of ``tables``; see ``copy_indexes``.
    video_indexes: tuple[BoundIndex, ...] = ()


REGISTRY_TABLES = frozenset(
    {
        "camera_models",
        "camera_modes",
        "camera_instances",
        "intrinsics_calibrations",
        "skeletons",
        "tracker_configs",
        "tracker_config_stages",
        "marker_body_definitions",
    }
)

# Child collections are semantic dependencies; declared FKs supply their parents.
CHILDREN = (
    ("trial_sync_config_history", "trial_id", "trials", "id"),
    ("sync_wand_analyses", "sync_config_id", "sync_configs", "id"),
    ("camera_recordings", "capture_id", "captures", "id"),
    ("recording_chapters", "recording_id", "camera_recordings", "id"),
    ("recording_boundary_verifications", "recording_id", "camera_recordings", "id"),
    ("recording_boundary_evidence", "verification_id", "recording_boundary_verifications", "id"),
    ("sync_recording_policies", "sync_config_id", "sync_configs", "id"),
    ("detection_recording_spaces", "detection_run_id", "detection_runs", "id"),
    ("sync_recording_spaces", "sequence_id", "pose_observation_sequences", "id"),

    ("capture_videos", "shot_id", "captures", "id"),
    ("sync_configs", "shot_id", "captures", "id"),
    ("sync_anchors", "shot_id", "captures", "id"),
    ("sync_points", "sync_config_id", "sync_configs", "id"),
    ("sync_anchor_observations", "sync_anchor_id", "sync_anchors", "id"),
    ("extrinsic_entries", "extrinsic_calibration_id", "extrinsic_calibrations", "id"),
    ("wand_extrinsic_candidates", "extrinsic_calibration_id", "extrinsic_calibrations", "id"),
    # A candidate that was never applied is reachable from its capture only.
    ("wand_extrinsic_candidates", "capture_id", "captures", "id"),
    ("scene_marker_bodies", "session_id", "mocap_sessions", "id"),
    ("capture_persons", "capture_id", "captures", "id"),
    ("capture_objects", "capture_id", "captures", "id"),
    ("capture_subjects", "capture_id", "captures", "id"),
    ("capture_segmentation_hints", "capture_id", "captures", "id"),
    ("capture_events", "capture_id", "captures", "id"),
    ("tracker_config_stages", "tracker_config_id", "tracker_configs", "id"),
    ("sync_map_policies", "sync_config_id", "sync_configs", "id"),
    ("sync_map_videos", "sync_config_id", "sync_configs", "id"),
    ("sync_clock_models", "sync_config_id", "sync_configs", "id"),
    ("sync_time_intervals", "sync_config_id", "sync_configs", "id"),
    ("sync_observation_spaces", "sequence_id", "pose_observation_sequences", "id"),
    ("sequence_persons", "sequence_id", "pose_observation_sequences", "id"),
    ("pose_sequence_keypoints", "sequence_id", "pose_observation_sequences", "id"),
    ("pose_observations", "sequence_id", "pose_observation_sequences", "id"),
    ("pose_observation_edits", "sequence_id", "pose_observation_sequences", "id"),
    ("detection_keypoints", "detection_run_id", "detection_runs", "id"),
    ("detection_video_spaces", "detection_run_id", "detection_runs", "id"),
    ("person_detections", "detection_run_id", "detection_runs", "id"),
    ("person_tracks", "detection_run_id", "detection_runs", "id"),
    ("detection_track_assignments", "detection_run_id", "detection_runs", "id"),
    ("seg_quality_runs", "shot_id", "captures", "id"),
    ("keypoint_obs_quality", "seg_run_id", "seg_quality_runs", "id"),
    ("seg_mask_revisions", "seg_quality_run_id", "seg_quality_runs", "id"),
    ("seg_masks", "seg_quality_run_id", "seg_quality_runs", "id"),
    ("seg_quality_run_subjects", "seg_quality_run_id", "seg_quality_runs", "id"),
    ("tracking_run_persons", "run_id", "tracking_runs", "id"),
    ("tracking_results", "run_id", "tracking_runs", "id"),
    ("tracking_obs_results", "run_id", "tracking_runs", "id"),
    ("tracking_assignment_trace", "run_id", "tracking_runs", "id"),
    ("tracking_kp_picks", "run_id", "tracking_runs", "id"),
    ("tracking_run_stages", "run_id", "tracking_runs", "id"),
    ("dot_assignment_proposals", "detection_run_id", "detection_runs", "id"),
    ("dot_assignment_edits", "detection_run_id", "detection_runs", "id"),
    ("dot_assignment_edits", "trial_id", "trials", "id"),
)
SOFT_PARENTS = (
    ("camera_recordings", "camera_instance_id", "camera_instances"),
    ("capture_subjects", "capture_id", "captures"),
    ("detection_track_assignments", "shot_video_id", "capture_videos"),
    ("detection_track_assignments", "subject_id", "capture_subjects"),
    ("dot_assignment_edits", "subject_id", "capture_subjects"),
    ("dot_assignment_proposals", "subject_id", "capture_subjects"),
    ("tracking_run_persons", "subject_id", "capture_subjects"),
    ("keypoint_obs_quality", "seg_run_id", "seg_quality_runs"),
    ("keypoint_obs_quality", "shot_video_id", "capture_videos"),
    ("frame_cache_entries", "detection_run_id", "detection_runs"),
    ("captures", "default_tracker_config_id", "tracker_configs"),
    ("trials", "default_tracker_config_id", "tracker_configs"),
    ("session_cameras", "camera_instance_id", "camera_instances"),
    ("extrinsic_entries", "camera_instance_id", "camera_instances"),
    ("scene_marker_bodies", "marker_body_definition_id", "marker_body_definitions"),
    ("pose_observations", "camera_instance_id", "camera_instances"),
    ("pose_observation_edits", "camera_instance_id", "camera_instances"),
    ("tracking_kp_picks", "camera_instance_id", "camera_instances"),
    ("dot_assignment_proposals", "camera_instance_id", "camera_instances"),
    ("dot_assignment_edits", "camera_instance_id", "camera_instances"),
    ("capture_events", "camera_instance_id", "camera_instances"),
    ("capture_events", "camera_mode_id", "camera_modes"),
    ("capture_videos", "camera_instance_id", "camera_instances"),
    ("capture_videos", "camera_mode_id", "camera_modes"),
    ("capture_videos", "intrinsics_calibration_id", "intrinsics_calibrations"),
    ("camera_instances", "camera_model_id", "camera_models"),
    ("camera_modes", "camera_model_id", "camera_models"),
    ("capture_persons", "default_skeleton_id", "skeletons"),
    ("capture_objects", "marker_body_definition_id", "marker_body_definitions"),
    ("tracking_runs", "tracker_config_id", "tracker_configs"),
    ("tracking_runs", "skeleton_id", "skeletons"),
    ("tracking_run_persons", "skeleton_id", "skeletons"),
    ("dot_assignment_proposals", "pose_run_id", "tracking_runs"),
    ("camera_modes", "default_intrinsics_calibration_id", "intrinsics_calibrations"),
    ("pose_observations", "detection_run_id", "detection_runs"),
    ("sequence_persons", "subject_id", "capture_subjects"),
    ("seg_quality_run_subjects", "subject_id", "capture_subjects"),
)


def _select(conn, table, predicate="1", values=(), columns=None):
    # The transfer storage reader is the explicit raw-anchor copy exception.
    from .trial_export import _snapshot_rows

    return _snapshot_rows(conn, table, predicate, values, columns)


class _Closure:
    def __init__(self, conn):
        self.conn = conn
        self.schema = {}
        self.rows = {}
        self.available = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }

    def columns(self, table):
        if table not in self.available:
            raise TransferError(f"Missing dependency table: {table}", table=table)
        if table not in self.schema:
            info = list(self.conn.execute(f'PRAGMA table_info("{table}")'))
            self.schema[table] = (
                tuple(r[1] for r in info),
                tuple(r[1] for r in sorted(info, key=lambda r: r[5]) if r[5]),
            )
        return self.schema[table][0]

    def add(self, table, predicate="1", values=(), *, required=False):
        cols = self.columns(table)
        found = _select(self.conn, table, predicate, values)
        if required and not found:
            raise TransferError(
                f"Missing dependency row in {table}: {values}",
                table=table,
                key=tuple(values),
            )
        bucket = self.rows.setdefault(table, set())
        bucket.update(tuple(row) for row in found)

    def values(self, table, field):
        if not self.rows.get(table):
            return set()
        columns = self.columns(table)
        if field not in columns:
            return set()
        i = columns.index(field)
        return {r[i] for r in self.rows[table] if r[i] is not None}

    def select_values(self, table, field, values, *, required=False):
        if not values:
            return
        self.columns(table)
        for value in sorted(values, key=repr):
            self.add(table, f'"{field}"=?', (value,), required=required)

    def expand_parents(self):
        for table, rows in list(self.rows.items()):
            columns = self.columns(table)
            groups = {}
            for fk in self.conn.execute(f'PRAGMA foreign_key_list("{table}")'):
                groups.setdefault(fk[0], []).append(fk)
            for parts in groups.values():
                parts.sort(key=lambda r: r[1])
                parent = parts[0][2]
                parent_cols = self.columns(parent)
                pk = self.schema[parent][1]
                for row in tuple(rows):
                    values = tuple(row[columns.index(p[3])] for p in parts)
                    if any(v is None for v in values):
                        continue
                    targets = tuple(p[4] or pk[i] for i, p in enumerate(parts))
                    predicate = " AND ".join(f'"{c}"=?' for c in targets)
                    self.add(parent, predicate, values, required=True)
        for child, field, parent in SOFT_PARENTS:
            values = self.values(child, field)
            if (child, field) == ("frame_cache_entries", "detection_run_id"):
                # Unlinked cache entries use an empty-string sentinel, not NULL.
                values.discard("")
            if values:
                self.select_values(parent, "id", values, required=True)


def validate_inputs(conn, config_ids, sequence_ids, capture_ids):
    """Validate timing and the calibration/manifest inputs media-free readers need."""
    from .timed_observations import build_sync_job

    try:
        from .recordings import RecordingRepository
        for capture in capture_ids:
            for recording_id, in conn.execute(
                "SELECT id FROM camera_recordings WHERE capture_id=?", (capture,)
            ):
                RecordingRepository(conn).load(recording_id)
                from .recording_boundaries import BoundaryRepository
                for proof_id, in conn.execute(
                    "SELECT id FROM recording_boundary_verifications WHERE recording_id=?", (recording_id,)
                ):
                    BoundaryRepository(conn).load(proof_id)
        repo = SyncConfigRepository(conn)
        policy_captures = set()
        for key in config_ids:
            config = _load_config(repo,key)
            if conn.execute("SELECT 1 FROM sync_wand_analyses WHERE sync_config_id=?",(key,)).fetchone():
                from .wand_analysis import load_wand_analysis
                load_wand_analysis(conn,key)
            if isinstance(config, PolicyConfig):
                policy_captures.add(config.capture_id)
        for capture in capture_ids:
            selected=conn.execute('SELECT sync_config_id FROM capture_sync_selections WHERE capture_id=?',(capture,)).fetchone()
            if selected:
                from .wand_analysis import load_wand_analysis
                record=load_wand_analysis(conn,selected[0])
                if record['manifest']['capture_id']!=capture or not (record['qualification']['status']=='ready' or (record['qualification'].get('policy') in ('interval-observed-only-v1','interval-tested-prediction-v2') and record['qualification'].get('selectable') is True and record['qualification']['status']=='partial')):
                    raise ValueError('Invalid transferred wand group selection')
        for key in sequence_ids:
            row = conn.execute(
                "SELECT sync_config_id FROM pose_observation_sequences WHERE id=?",
                (key,),
            ).fetchone()
            if row is None:
                raise TransferError(
                    f"Missing observation sequence {key}",
                    table="pose_observation_sequences",
                    key=key,
                )
            config = _load_config(repo,row[0])
            if isinstance(config, PolicyConfig):
                build_sync_job(conn, key)
                sources = {
                    r[0]
                    for r in conn.execute(
                        "SELECT DISTINCT source FROM pose_observations WHERE sequence_id=?",
                        (key,),
                    )
                }
                for source in sources - {"dots"}:
                    if not conn.execute(
                        "SELECT 1 FROM pose_sequence_keypoints WHERE sequence_id=? AND obs_source=?",
                        (key, source),
                    ).fetchone():
                        raise TransferError(
                            f"Missing keypoint manifest for {key}/{source}",
                            table="pose_sequence_keypoints",
                            key=(key, source),
                        )
        from .detection_producers import DetectionProducerRepository
        for run, in conn.execute("SELECT DISTINCT p.detection_run_id FROM detection_video_spaces p JOIN detection_runs r ON r.id=p.detection_run_id WHERE r.shot_id IN (" + (",".join("?" for _ in policy_captures) or "NULL") + ")", tuple(policy_captures)):
            DetectionProducerRepository(conn).load(run)
            config_id = conn.execute('SELECT sync_config_id FROM detection_runs WHERE id=?',(run,)).fetchone()[0]
            if repo._header(config_id)[1] == 'policy-recording-map-v1':
                from .recording_policy import RecordingBindingRepository
                RecordingBindingRepository(conn).load(run,repo.load_recording(config_id))
        for capture in set(capture_ids) & policy_captures:
            cal = conn.execute(
                "SELECT extrinsic_calibration_id FROM captures WHERE id=?", (capture,)
            ).fetchone()
            videos = conn.execute(
                "SELECT camera_instance_id,camera_mode_id,intrinsics_calibration_id FROM capture_videos WHERE shot_id=?",
                (capture,),
            ).fetchall()
            for camera, mode, intrinsics in videos:
                row = conn.execute(
                    "SELECT camera_mode_id,fx,fy FROM intrinsics_calibrations WHERE id=?",
                    (intrinsics,),
                ).fetchone()
                if (
                    row is None
                    or row[0] != mode
                    or any(v is None or not math.isfinite(v) or v <= 0 for v in row[1:])
                ):
                    raise TransferError(
                        f"Missing or invalid intrinsics for {camera}",
                        table="intrinsics_calibrations",
                        key=intrinsics,
                    )
                if cal and cal[0]:
                    entry = conn.execute(
                        "SELECT R,t FROM extrinsic_entries WHERE extrinsic_calibration_id=? AND camera_instance_id=?",
                        (cal[0], camera),
                    ).fetchone()
                    if (
                        entry is None
                        or entry[0] is None
                        or entry[1] is None
                        or len(entry[0]) != 72
                        or len(entry[1]) != 24
                        or not all(
                            math.isfinite(x)
                            for blob in entry
                            for x in struct.unpack(f"<{len(blob) // 8}d", blob)
                        )
                    ):
                        raise TransferError(
                            f"Missing or invalid extrinsic entry for {camera}",
                            table="extrinsic_entries",
                            key=(cal[0], camera),
                        )
                elif sequence_ids:
                    raise TransferError(
                        f"Missing extrinsic calibration for capture {capture}",
                        table="extrinsic_calibrations",
                        key=capture,
                    )
    except TransferError:
        raise
    except (ValueError, sqlite3.DatabaseError, TypeError) as error:
        raise TransferError(f"Invalid policy transfer dependency: {error}") from error


def _build_plan(conn, roots, scope, *, skip_tables=frozenset(), include_cache=False):
    """Resolve semantic children and relational parents until no row is added."""
    from .db import SESSION_SCHEMA_VERSION

    if conn.execute("PRAGMA user_version").fetchone()[0] != SESSION_SCHEMA_VERSION:
        raise TransferError("Unsupported source schema version", code="schema_mismatch")
    graph = _Closure(conn)
    try:
        for root in roots:
            graph.select_values(root.table, "id", set(root.ids), required=True)
        loaded = {}
        while True:
            size = sum(map(len, graph.rows.values()))
            for table, field, parent, pfield in CHILDREN:
                values = graph.values(parent, pfield)
                if (
                    values
                    and table in graph.available
                    and field in graph.columns(table)
                ):
                    graph.select_values(table, field, values)
            if scope != "capture-only":
                graph.select_values(
                    "trials", "capture_id", graph.values("captures", "id")
                )
            if scope in {"full", "detection-only"}:
                for table in ("detection_runs", "pose_observation_sequences"):
                    graph.select_values(
                        table, "shot_id", graph.values("captures", "id")
                    )
            if scope == "full":
                graph.select_values(
                    "tracking_runs",
                    "observation_sequence_id",
                    graph.values("pose_observation_sequences", "id"),
                )
            if include_cache:
                graph.select_values(
                    "frame_cache_entries",
                    "shot_video_id",
                    graph.values("capture_videos", "id"),
                )
            for key in graph.values("sync_configs", "id") - loaded.keys():
                value = _load_config(SyncConfigRepository(conn),key)
                loaded[key] = value
                if isinstance(value, PolicyConfig):
                    for video in value.configuration.videos:
                        graph.select_values(
                            "sync_frame_ledgers", "id", {video.ledger.id}, required=True
                        )
                        graph.select_values(
                            "sync_index_translations",
                            "id",
                            {t.id for t in video.ledger.translations},
                            required=True,
                        )
            graph.expand_parents()
            sessions = graph.values("mocap_sessions", "id")
            cameras = graph.values("camera_instances", "id")
            for session in sessions:
                for camera in cameras:
                    graph.add(
                        "session_cameras",
                        "session_id=? AND camera_instance_id=?",
                        (session, camera),
                    )
            if sum(map(len, graph.rows.values())) == size:
                break
        config_ids = tuple(sorted(graph.values("sync_configs", "id")))
        sequence_ids = tuple(sorted(graph.values("pose_observation_sequences", "id")))
        capture_ids = tuple(sorted(graph.values("captures", "id")))
        validate_inputs(conn, config_ids, sequence_ids, capture_ids)
        for table in skip_tables:
            if graph.rows.get(table):
                raise TransferError(
                    f"Cannot skip required policy dependency table {table}",
                    code="incomplete_skip",
                    table=table,
                )
        tables = tuple(
            TableSnapshot(table, *graph.schema[table], tuple(sorted(rows, key=repr)))
            for table, rows in sorted(graph.rows.items())
            if rows
        )
        video_indexes = ()
        if not set(skip_tables) & set(INDEX_TABLES):
            video_indexes = read_bound_indexes(conn, graph.values("capture_videos", "id"))
        return TransferPlan(
            conn.execute("PRAGMA user_version").fetchone()[0],
            tables,
            config_ids,
            sequence_ids,
            capture_ids,
            video_indexes,
        )
    except TransferError:
        raise
    except (ValueError, sqlite3.DatabaseError, KeyError, TypeError) as error:
        raise TransferError(f"Cannot plan policy transfer: {error}") from error


def validate_destination(conn, plan, *, registry=False):
    """Resolve every identity before writing; differing existing rows are never ignored."""
    if (
        not registry
        and conn.execute("PRAGMA user_version").fetchone()[0] != plan.schema_version
    ):
        raise TransferError(
            "Source/destination schema versions differ", code="schema_mismatch"
        )
    for batch in plan.tables:
        if registry and batch.table not in REGISTRY_TABLES:
            continue
        actual = tuple(
            r[1] for r in conn.execute(f'PRAGMA table_info("{batch.table}")')
        )
        if set(actual) != set(batch.columns):
            raise TransferError(
                f"Schema mismatch for {batch.table}",
                code="schema_mismatch",
                table=batch.table,
            )
        unique_keys = []
        for index in conn.execute(f'PRAGMA index_list("{batch.table}")'):
            if index[2] and not index[4]:
                name = index[1].replace('"', '""')
                fields = tuple(
                    r[2] for r in conn.execute(f'PRAGMA index_info("{name}")')
                )
                if fields and all(c in batch.columns for c in fields):
                    unique_keys.append(fields)
        for fields in unique_keys:
            indices = tuple(batch.columns.index(c) for c in fields)
            predicate = " AND ".join(f'"{c}"=?' for c in fields)
            for row in batch.rows:
                key = tuple(row[i] for i in indices)
                if any(v is None for v in key):
                    continue
                found = _select(conn, batch.table, predicate, key, batch.columns)
                if found and any(tuple(r) != row for r in found):
                    raise TransferError(
                        f"Conflicting unique identity in {batch.table}: {key}",
                        code="identity_conflict",
                        table=batch.table,
                        key=key,
                    )
        keycols = batch.primary_key or batch.columns
        indices = tuple(batch.columns.index(c) for c in keycols)
        predicate = " AND ".join(f'"{c}" IS ?' for c in keycols)
        for row in batch.rows:
            key = tuple(row[i] for i in indices)
            found = _select(conn, batch.table, predicate, key, batch.columns)
            if found and (len(found) != 1 or tuple(found[0]) != row):
                raise TransferError(
                    f"Conflicting immutable row in {batch.table}: {key}",
                    code="identity_conflict",
                    table=batch.table,
                    key=key,
                )


def build_plan(conn, roots, scope, *, skip_tables=frozenset(), include_cache=False):
    """Hold one read snapshot and preserve the caller's existing transaction."""
    conn.execute("SAVEPOINT posetrak_transfer_read")
    try:
        return _build_plan(
            conn, roots, scope, skip_tables=skip_tables, include_cache=include_cache
        )
    finally:
        conn.execute("RELEASE posetrak_transfer_read")
