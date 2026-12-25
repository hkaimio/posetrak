# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Which rows belong to a transfer: owned SQLite row snapshots and their closure.

A policy transfer holds complete rows and refuses anything missing. A table copy
accepts sources of other schema versions with missing or unreadable data; its
snapshots hold the rowid and the non-BLOB columns, the writer reads the rows
from the source as it copies them, and what cannot be carried is listed.
"""

from dataclasses import dataclass, field
from functools import cache
import json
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
    # Table copy only: all source columns. ``rows`` then holds ``columns`` of each row.
    stored: tuple[str, ...] = ()
    # Table copy only: rowid -> column -> the value to write instead of the source's.
    changed: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TransferPlan:
    schema_version: int
    tables: tuple[TableSnapshot, ...]
    config_ids: tuple[str, ...]
    sequence_ids: tuple[str, ...]
    capture_ids: tuple[str, ...]
    # Merged by content, unlike the rows of ``tables``; see ``copy_indexes``.
    video_indexes: tuple[BoundIndex, ...] = ()
    table_copy: bool = False
    # What the result will lack, as sentences for the user.
    notes: tuple[str, ...] = ()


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
        "capture_plans",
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
    ("camera_timings", "video_id", "capture_videos", "id"),
    ("fine_timing_blocks", "camera_timing_id", "camera_timings", "id"),
    ("sync_configs", "shot_id", "captures", "id"),
    ("sync_anchors", "shot_id", "captures", "id"),
    ("sync_points", "sync_config_id", "sync_configs", "id"),
    ("sync_anchor_observations", "sync_anchor_id", "sync_anchors", "id"),
    ("extrinsic_entries", "extrinsic_calibration_id", "extrinsic_calibrations", "id"),
    ("wand_extrinsic_candidates", "extrinsic_calibration_id", "extrinsic_calibrations", "id"),
    # A candidate that was never applied is reachable from its capture only.
    ("wand_extrinsic_candidates", "capture_id", "captures", "id"),
    ("extrinsic_refinements", "extrinsic_calibration_id", "extrinsic_calibrations", "id"),
    ("scene_marker_bodies", "session_id", "mocap_sessions", "id"),
    ("capture_persons", "capture_id", "captures", "id"),
    ("capture_objects", "capture_id", "captures", "id"),
    ("capture_subjects", "capture_id", "captures", "id"),
    ("capture_segmentation_hints", "capture_id", "captures", "id"),
    ("capture_events", "capture_id", "captures", "id"),
    ("manual_syncs", "capture_id", "captures", "id"),
    ("capture_bookmarks", "capture_id", "captures", "id"),
    ("capture_import_rows", "capture_id", "captures", "id"),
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
    ("tracking_dot_outcomes", "run_id", "tracking_runs", "id"),
    ("tracking_kp_picks", "run_id", "tracking_runs", "id"),
    ("tracking_run_stages", "run_id", "tracking_runs", "id"),
    ("tracking_dot_rules", "run_id", "tracking_runs", "id"),
    ("dot_proposal_passes", "detection_run_id", "detection_runs", "id"),
    ("dot_assignment_proposals", "detection_run_id", "detection_runs", "id"),
    ("dot_assignment_edits", "detection_run_id", "detection_runs", "id"),
    ("dot_assignment_edits", "trial_id", "trials", "id"),
    ("dot_review_ranges", "detection_run_id", "detection_runs", "id"),
    ("dot_review_ranges", "trial_id", "trials", "id"),
    ("dot_flag_dismissals", "detection_run_id", "detection_runs", "id"),
    ("dot_flag_dismissals", "trial_id", "trials", "id"),
    ("marker_placement_sets", "subject_id", "capture_subjects", "id"),
    ("marker_placements", "set_id", "marker_placement_sets", "id"),
    ("marker_fit_inputs", "set_id", "marker_placement_sets", "id"),
    ("marker_fit_inputs", "detection_run_id", "detection_runs", "id"),
    ("marker_unplaced_clusters", "set_id", "marker_placement_sets", "id"),
    ("dot_truth_sets", "detection_run_id", "detection_runs", "id"),
    ("dot_truth_sets", "trial_id", "trials", "id"),
    ("dot_truth_segments", "truth_id", "dot_truth_sets", "id"),
    ("dot_scores", "truth_id", "dot_truth_sets", "id"),
    ("dot_score_counts", "score_id", "dot_scores", "id"),
    ("subject_calibrations", "trial_id", "trials", "id"),
    ("subject_keypoint_models", "calibration_id", "subject_calibrations", "id"),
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
    # A refined calibration brings the one it was refined from.
    ("extrinsic_refinements", "base_calibration_id", "extrinsic_calibrations"),
    ("scene_marker_bodies", "marker_body_definition_id", "marker_body_definitions"),
    ("pose_observations", "camera_instance_id", "camera_instances"),
    ("pose_observation_edits", "camera_instance_id", "camera_instances"),
    ("tracking_kp_picks", "camera_instance_id", "camera_instances"),
    ("dot_assignment_proposals", "camera_instance_id", "camera_instances"),
    ("dot_assignment_edits", "camera_instance_id", "camera_instances"),
    ("dot_flag_dismissals", "camera_instance_id", "camera_instances"),
    ("capture_events", "camera_instance_id", "camera_instances"),
    ("manual_syncs", "camera_instance_id", "camera_instances"),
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
    ("capture_objects", "default_skeleton_id", "skeletons"),
    ("marker_placement_sets", "subject_id", "capture_subjects"),
    ("marker_placement_sets", "base_skeleton_id", "skeletons"),
    ("marker_placement_sets", "skeleton_id", "skeletons"),
    ("marker_fit_inputs", "camera_instance_id", "camera_instances"),
    ("dot_truth_segments", "camera_instance_id", "camera_instances"),
    ("dot_truth_segments", "subject_id", "capture_subjects"),
    ("dot_scores", "subject_id", "capture_subjects"),
    ("tracking_dot_rules", "camera_instance_id", "camera_instances"),
    ("dot_proposal_passes", "subject_id", "capture_subjects"),
    ("subject_calibrations", "subject_id", "capture_subjects"),
    ("subject_calibrations", "pose_detection_run_id", "detection_runs"),
    ("subject_calibrations", "dot_detection_run_id", "detection_runs"),
    ("subject_calibrations", "skeleton_id", "skeletons"),
    ("subject_calibrations", "placement_set_id", "marker_placement_sets"),
)
# Row ids inside JSON columns: (child, column, path of keys, parent). None in a path
# takes every element of a list.
JSON_PARENTS = (
    # The revision that holds the offset of a chosen floor may differ from the one solved with.
    ("wand_extrinsic_candidates", "diagnostics_json",
     ("ground_frame", "floor_reference", "body_revision_id"), "marker_body_definitions"),
    # The lenses of the solve; the capture videos may have been given others since.
    ("wand_extrinsic_candidates", "diagnostics_json",
     ("intrinsics", None, "intrinsics_id"), "intrinsics_calibrations"),
    # The lenses of a refined calibration and of the one it was refined from.
    ("extrinsic_refinements", "cameras_json", (None, "lens_id"), "intrinsics_calibrations"),
    ("extrinsic_refinements", "cameras_json", (None, "base_lens_id"), "intrinsics_calibrations"),
    # Translations of a video's frame ledger that the time map uses.
    ("sync_map_videos", "metadata_json", ("_ledger_translation_ids", None), "sync_index_translations"),
)


# Capture-level data that belongs to detection; a narrower table copy leaves it out.
DETECTION_CHILDREN = frozenset({"seg_quality_runs", "dot_assignment_edits", "dot_review_ranges",
                                "dot_flag_dismissals", "dot_truth_sets",
                                "dot_proposal_passes", "subject_calibrations"})
# Left in the source on purpose: the destination makes these choices itself.
CHOICES = (
    ("capture_sync_selections", "capture_id", "captures"),
    ("trial_sync_config_pointers", "trial_id", "trials"),
)

# What a transfer of one whole capture takes besides CHILDREN: all its work and the choices made
# for it. Scene markers belong to the session; those that a carried calibration placed come with it.
CAPTURE_CHILDREN = (
    ("trials", "capture_id", "captures", "id"),
    ("detection_runs", "shot_id", "captures", "id"),
    ("pose_observation_sequences", "shot_id", "captures", "id"),
    ("tracking_runs", "observation_sequence_id", "pose_observation_sequences", "id"),
    ("extrinsic_calibrations", "source_capture_id", "captures", "id"),
    ("scene_marker_bodies", "source_extrinsic_calibration_id", "extrinsic_calibrations", "id"),
    ("camera_mode_readouts", "camera_mode_id", "camera_modes", "id"),
) + tuple((*choice, "id") for choice in CHOICES)


def _outside_capture(conn, capture_id):
    """What a transfer of one capture leaves out, as table -> ids: the other captures, and work that is
    not finished (running jobs, segmentation revisions open for editing)."""
    def ids(sql, *values):
        return {tuple(r) if len(r) > 1 else r[0] for r in conn.execute(sql, values)}

    return {
        "captures": ids("SELECT id FROM captures WHERE id<>?", capture_id),
        "detection_runs": ids("SELECT id FROM detection_runs WHERE status='running'"),
        "tracking_runs": ids("SELECT id FROM tracking_runs WHERE status='running'"),
        "seg_mask_revisions": ids("SELECT seg_quality_run_id,revision FROM seg_mask_revisions "
                                  "WHERE closed_at IS NULL"),
        "seg_quality_runs": ids("SELECT seg_quality_run_id FROM seg_mask_revisions GROUP BY 1 "
                                "HAVING COUNT(closed_at)=0"),
    }


def _foreign_keys(conn, table):
    """The declared references of a table: (columns, parent, parent columns or None) each."""
    groups = {}
    for fk in conn.execute(f'PRAGMA foreign_key_list("{table}")'):
        groups.setdefault(fk[0], []).append(fk)
    found = []
    for parts in groups.values():
        parts.sort(key=lambda r: r[1])
        found.append((tuple(p[3] for p in parts), parts[0][2], tuple(p[4] for p in parts)))
    return found


@cache
def _current_foreign_keys():
    """The references of the current session schema, by table."""
    from .db import _REGISTRY_SCHEMA_SQL, _SESSION_SCHEMA_SQL

    conn = sqlite3.connect(":memory:")
    try:
        for schema in (_REGISTRY_SCHEMA_SQL, _SESSION_SCHEMA_SQL):
            conn.executescript(schema.read_text(encoding="utf-8"))
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        return {table: _foreign_keys(conn, table) for table, in tables}
    finally:
        conn.close()


def _select(conn, table, predicate="1", values=(), columns=None):
    # The transfer storage reader is the explicit raw-anchor copy exception.
    from .trial_export import _snapshot_rows

    return _snapshot_rows(conn, table, predicate, values, columns)


def _json_ids(text, path):
    """The ids at ``path`` of a JSON document; a document that cannot be parsed names none."""
    try:
        found = [json.loads(text)]
    except (ValueError, TypeError):
        return set()
    for key in path:
        if key is None:
            found = [item for value in found if isinstance(value, list) for item in value]
        else:
            found = [value[key] for value in found if isinstance(value, dict) and key in value]
    return {value for value in found if isinstance(value, str)}


class _Closure:
    def __init__(self, conn, *, table_copy=False, skip=frozenset(), outside=None):
        self.conn = conn
        self.table_copy = table_copy
        self.skip = skip
        self.outside = outside or {}  # table -> ids of rows that stay behind with all that refers to them
        self.outside_at = {}
        self.schema = {}
        self.stored = {}
        self.rows = {}
        self.fetched = {}
        self.unreadable = {}  # table -> error
        self.named = {}  # unreadable table -> ids that other rows or the selection name
        self.dangling = {}  # (child, parent) -> referred values the source has no row for
        self.available = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }

    def columns(self, table):
        if table not in self.available:
            raise TransferError(f"Missing dependency table: {table}", table=table)
        if table not in self.schema:
            info = list(self.conn.execute(f'PRAGMA table_info("{table}")'))
            columns = tuple(r[1] for r in info)
            if self.table_copy:
                self.stored[table] = columns
                columns = ("rowid",) + tuple(r[1] for r in info if r[2].upper() != "BLOB")
            self.schema[table] = (
                columns,
                tuple(r[1] for r in sorted(info, key=lambda r: r[5]) if r[5]),
            )
        return self.schema[table][0]

    def _is_outside(self, table, row):
        """Whether a row is, or belongs to, one that is left out."""
        if table not in self.outside_at:
            columns = self.columns(table)
            refs = [(fields[0], parent) for fields, parent, _ in self.references(table) if len(fields) == 1]
            refs += [(field, parent) for child, field, parent in SOFT_PARENTS if child == table]
            refs.append(("id", table))
            at = [((columns.index(f),), self.outside[p]) for f, p in refs if p in self.outside and f in columns]
            if table in ("seg_mask_revisions", "seg_masks"):
                pair = (columns.index("seg_quality_run_id"), columns.index("revision"))
                at.append((pair, self.outside["seg_mask_revisions"]))
            self.outside_at[table] = at
        return any((row[at[0]] if len(at) == 1 else tuple(row[i] for i in at)) in ids
                   for at, ids in self.outside_at[table])

    def add(self, table, predicate="1", values=(), *, required=False):
        """Take the matching rows; returns whether there are any."""
        columns = self.columns(table)
        key = (table, predicate, values)
        if key not in self.fetched:
            try:
                found = _select(self.conn, table, predicate, values,
                                columns if self.table_copy else None)
            except sqlite3.DatabaseError as error:
                if not self.table_copy:
                    raise
                self.unreadable[table] = error
                found = ()
            if self.outside:
                found = [row for row in found if not self._is_outside(table, row)]
            self.rows.setdefault(table, set()).update(found)
            self.fetched[key] = bool(found)
        if required and not self.fetched[key]:
            raise TransferError(
                f"Missing dependency row in {table}: {values}",
                table=table,
                key=tuple(values),
            )
        return self.fetched[key]

    def values(self, table, field):
        named = self.named.get(table, set()) if field == "id" else set()
        if not self.rows.get(table):
            return set(named)
        columns = self.columns(table)
        if field not in columns:
            return set(named)
        i = columns.index(field)
        return {r[i] for r in self.rows[table] if r[i] is not None} | named

    def select_values(self, table, field, values, *, required=False):
        if not values:
            return
        self.columns(table)
        for value in sorted(values, key=repr):
            self.add(table, f'"{field}"=?', (value,), required=required)
            if field == "id" and table in self.unreadable:
                self.named.setdefault(table, set()).add(value)

    def refer(self, child, parent, fields, values):
        """Follow one reference of ``child``; a table copy records a missing target."""
        if fields == ("id",) and values[0] in self.outside.get(parent, ()):
            return
        if parent not in self.available and not self.table_copy:
            self.columns(parent)  # raises
        predicate = " AND ".join(f'"{c}"=?' for c in fields)
        found = (parent in self.available and set(fields) <= set(self.columns(parent))
                 and self.add(parent, predicate, values, required=not self.table_copy))
        if parent in self.unreadable:
            if fields == ("id",):
                self.named.setdefault(parent, set()).add(values[0])
        elif not found:
            self.dangling.setdefault((child, parent), set()).add(values)

    def references(self, table):
        """The references to follow: the source's, and for a table copy also the current
        schema's, since an older source may not declare them all."""
        found = _foreign_keys(self.conn, table)
        if self.table_copy:
            stored = set(self.stored[table])
            declared = {columns for columns, _, _ in found}
            found += [r for r in _current_foreign_keys().get(table, ())
                      if set(r[0]) <= stored and r[0] not in declared]
        return found

    def expand_parents(self):
        for table, rows in list(self.rows.items()):
            columns = self.columns(table)
            for fields, parent, targets in self.references(table):
                if not set(fields) <= set(columns):
                    continue  # no reference runs through a BLOB column
                if parent in self.available:
                    self.columns(parent)
                pk = self.schema.get(parent, ((), ("id",)))[1]
                targets = tuple(t or pk[i] for i, t in enumerate(targets))
                for values in {tuple(row[columns.index(c)] for c in fields) for row in rows}:
                    if not any(v is None for v in values):
                        self.refer(table, parent, targets, values)
        for child, field, parent in SOFT_PARENTS:
            values = self.values(child, field)
            if (child, field) in (("frame_cache_entries", "detection_run_id"),
                                  ("tracking_runs", "tracker_config_id")):
                # Unlinked cache entries and calibration poses use an empty-string sentinel, not NULL.
                values.discard("")
            for value in sorted(values, key=repr):
                self.refer(child, parent, ("id",), (value,))
        for child, field, path, parent in JSON_PARENTS:
            ids = set().union(*(_json_ids(text, path) for text in self.values(child, field)))
            for value in sorted(ids):
                self.refer(child, parent, ("id",), (value,))

    def size(self):
        return sum(map(len, self.rows.values())) + sum(map(len, self.named.values()))

    def lacking(self):
        """What a table copy leaves out of the result, as sentences."""
        notes = []
        for table in sorted(self.skip):
            if table in self.unreadable:
                notes.append(f"{table}: skipped; it could not be read, so rows that are only "
                             "reachable through it may be missing as well")
            elif table in INDEX_TABLES:
                notes.append(f"{table}: skipped; no video index is carried")
            elif table in self.available:
                notes.append(f"{table}: skipped; {len(self.rows.get(table, ()))} rows not carried")
            else:
                notes.append(f"{table}: skipped; the source has no such table")
        if "capture_videos" in self.skip:
            notes.append("video indexes: not carried without capture_videos")
        for (child, parent), values in sorted(self.dangling.items()):
            if child not in self.skip and parent not in self.skip:
                notes.append(f"{child}: refers to {len(values)} {parent} rows that the source "
                             "does not have")
        return notes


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
                if record['manifest']['capture_id']!=capture or not (record['qualification']['status']=='ready' or (record['qualification'].get('policy') in ('interval-observed-only-v1','interval-tested-prediction-v2','interval-tested-prediction-v3') and record['qualification'].get('selectable') is True and record['qualification']['status']=='partial')):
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
            # Only a camera with observations in a transferred sequence needs a position:
            # nothing else is triangulated or projected with it.
            contributing = {
                camera
                for key in sequence_ids
                for camera, in conn.execute(
                    "SELECT DISTINCT o.camera_instance_id FROM pose_observations o "
                    "JOIN pose_observation_sequences s ON s.id=o.sequence_id "
                    "WHERE s.id=? AND s.shot_id=?",
                    (key, capture),
                )
            }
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
                if cal and cal[0] and camera in contributing:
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
                        label = conn.execute(
                            "SELECT label FROM camera_instances WHERE id=?", (camera,)
                        ).fetchone()
                        raise TransferError(
                            f"Missing or invalid extrinsic entry for {label and label[0] or camera}",
                            table="extrinsic_entries",
                            key=(cal[0], camera),
                        )
                elif camera in contributing:
                    raise TransferError(
                        f"Missing extrinsic calibration for capture {capture}",
                        table="extrinsic_calibrations",
                        key=capture,
                    )
    except TransferError:
        raise
    except (ValueError, sqlite3.DatabaseError, TypeError) as error:
        raise TransferError(f"Invalid policy transfer dependency: {error}") from error


def _build_plan(conn, roots, scope, *, skip_tables=frozenset(), include_cache=False,
                table_copy=False, only_capture=None):
    """Resolve semantic children and relational parents until no row is added.

    A table copy takes the captures, trials, runs and sequences of ``roots`` as
    they are; a policy transfer widens each capture to everything in its scope.
    ``only_capture`` makes a table copy of everything about that capture and of no other; tables of
    ``skip_tables`` are then not read as belonging to it either.
    """
    from .db import SESSION_SCHEMA_VERSION

    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if not table_copy and version != SESSION_SCHEMA_VERSION:
        raise TransferError("Unsupported source schema version", code="schema_mismatch")
    graph = _Closure(conn, table_copy=table_copy,
                     skip=frozenset(skip_tables) if table_copy else frozenset(),
                     outside=_outside_capture(conn, only_capture) if only_capture else None)
    children = CHILDREN
    if only_capture:
        children = tuple(c for c in CHILDREN if c[:2] != ("scene_marker_bodies", "session_id"))
        children = tuple(c for c in children + CAPTURE_CHILDREN if c[0] not in graph.skip)
    elif table_copy:
        children += (("session_cameras", "session_id", "mocap_sessions", "id"),)
        if scope not in {"full", "detection-only"}:
            children = tuple(c for c in children if c[0] not in DETECTION_CHILDREN)
    try:
        for root in roots:
            graph.select_values(root.table, "id", set(root.ids), required=not table_copy)
        loaded = {}
        while True:
            size = graph.size()
            for table, field, parent, pfield in children:
                values = graph.values(parent, pfield)
                if (
                    values
                    and table in graph.available
                    and field in graph.columns(table)
                ):
                    graph.select_values(table, field, values)
            if include_cache:
                graph.select_values(
                    "frame_cache_entries",
                    "shot_video_id",
                    graph.values("capture_videos", "id"),
                )
            if not table_copy:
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
            if "session_cameras" in graph.available:
                for session in graph.values("mocap_sessions", "id"):
                    for camera in graph.values("camera_instances", "id"):
                        graph.add(
                            "session_cameras",
                            "session_id=? AND camera_instance_id=?",
                            (session, camera),
                        )
            if graph.size() == size:
                break
        broken = sorted(graph.unreadable.keys() - graph.skip)
        if broken:
            details = "; ".join(f"{t}: {graph.unreadable[t]}" for t in broken)
            raise TransferError(
                f"Cannot read {details}. Nothing was written. "
                f"--skip-tables {','.join(sorted(graph.skip | set(broken)))} leaves them out.",
                code="unreadable", table=broken[0],
            )
        config_ids = tuple(sorted(graph.values("sync_configs", "id")))
        sequence_ids = tuple(sorted(graph.values("pose_observation_sequences", "id")))
        capture_ids = tuple(sorted(graph.values("captures", "id")))
        notes = []
        if table_copy:
            notes = graph.lacking()
        else:
            validate_inputs(conn, config_ids, sequence_ids, capture_ids)
            for table in skip_tables:
                if graph.rows.get(table):
                    raise TransferError(
                        f"Cannot skip required policy dependency table {table}",
                        code="incomplete_skip",
                        table=table,
                    )
        for table, column, owner in () if only_capture else CHOICES:
            ids = graph.values(owner, "id")
            if table in graph.available and table not in graph.skip and ids:
                marks = ",".join("?" * len(ids))
                count = len(_select(conn, table, f'"{column}" IN ({marks})', tuple(ids)))
                if count:
                    notes.append(f"{table}: {count} rows not carried; choose the synchronization "
                                 "again in the destination")
        tables = []
        for table, rows in sorted(graph.rows.items()):
            if rows and table not in graph.skip:
                columns, primary_key = graph.schema[table]
                if table_copy:
                    # The first value is the rowid, so this keeps the source order.
                    ordered = sorted(rows, key=lambda r: r[0])
                else:
                    at = tuple(columns.index(c) for c in primary_key)
                    ordered = sorted(rows, key=lambda r: repr(tuple(r[i] for i in at) or r))
                tables.append(TableSnapshot(table, columns, primary_key, tuple(ordered),
                                            graph.stored.get(table, ())))
        video_indexes = ()
        if not set(skip_tables) & set(INDEX_TABLES) and "capture_videos" not in graph.skip:
            try:
                video_indexes = read_bound_indexes(conn, graph.values("capture_videos", "id"))
            except (ValueError, sqlite3.DatabaseError) as error:
                if not table_copy:
                    raise
                raise TransferError(
                    f"Cannot read the video indexes: {error}. Nothing was written. "
                    "--skip-tables video_index_frames leaves them out.",
                    code="unreadable", table="capture_video_indexes",
                ) from error
        return TransferPlan(
            version,
            tuple(tables),
            config_ids,
            sequence_ids,
            capture_ids,
            video_indexes,
            table_copy,
            tuple(notes),
        )
    except TransferError:
        raise
    except (ValueError, sqlite3.DatabaseError, KeyError, TypeError) as error:
        raise TransferError(f"Cannot plan transfer: {error}") from error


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


def build_plan(conn, roots, scope, *, skip_tables=frozenset(), include_cache=False,
               table_copy=False, only_capture=None):
    """Hold one read snapshot and preserve the caller's existing transaction."""
    conn.execute("SAVEPOINT posetrak_transfer_read")
    try:
        return _build_plan(
            conn, roots, scope, skip_tables=skip_tables, include_cache=include_cache,
            table_copy=table_copy, only_capture=only_capture,
        )
    finally:
        try:
            conn.execute("RELEASE posetrak_transfer_read")
        except sqlite3.DatabaseError:
            # A read of a damaged page leaves a savepoint that cannot be released.
            conn.rollback()
