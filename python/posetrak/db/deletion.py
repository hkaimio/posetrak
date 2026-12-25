# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Delete a capture, trial, segmentation, detection run, observation sequence or tracking run from a
session.

:data:`RULES` says, for every column that refers to a row which can be deleted, whether the referring
row is deleted with it or only loses the reference. A row is unlinked where it stays meaningful on its
own (it only records where something came from) and the column allows it; otherwise it is deleted.
"""

from __future__ import annotations

import sqlite3
from enum import Enum
from typing import NamedTuple

from posetrak.db.calibrations import calibrations_of_capture, keep_origin
from posetrak.db.run_status import display_status


class Kind(str, Enum):
    """What can be deleted; the value is the table of the row."""

    CAPTURE = "captures"
    TRIAL = "trials"
    SEGMENTATION = "seg_quality_runs"
    DETECTION_RUN = "detection_runs"
    SEQUENCE = "pose_observation_sequences"
    TRACKING_RUN = "tracking_runs"


class Deletion(NamedTuple):
    """Rows per table: those deleted (the item itself included) and those kept without their reference."""

    deleted: dict[str, int]
    unlinked: dict[str, int]
    #: Names of the camera calibrations calculated from or used by a deleted capture; all stay.
    kept_calibrations: tuple[str, ...] = ()


class DeletionRefused(Exception):
    """Nothing was deleted; the message is a sentence for the user."""


class _Delete(NamedTuple):
    table: str
    column: str


class _Unlink(NamedTuple):
    table: str
    column: str
    also: tuple[str, ...] = ()  # columns that mean nothing without the reference


#: Referred table -> what happens to the rows referring to it. Tables of :data:`IMMUTABLE` refuse.
RULES: dict[str, tuple[_Delete | _Unlink, ...]] = {
    "captures": (
        _Delete("trials", "capture_id"),
        _Delete("detection_runs", "shot_id"),
        _Delete("pose_observation_sequences", "shot_id"),
        _Delete("seg_quality_runs", "shot_id"),
        _Delete("wand_extrinsic_candidates", "capture_id"),
        _Delete("capture_sync_selections", "capture_id"),
        _Delete("sync_configs", "shot_id"),
        _Delete("sync_anchors", "shot_id"),
        _Delete("capture_segmentation_hints", "capture_id"),
        _Delete("capture_events", "capture_id"),
        _Delete("manual_syncs", "capture_id"),
        _Delete("capture_bookmarks", "capture_id"),
        _Delete("capture_import_rows", "capture_id"),
        _Delete("capture_folder_writes", "capture_id"),
        _Delete("capture_persons", "capture_id"),
        _Delete("capture_objects", "capture_id"),
        _Delete("capture_subjects", "capture_id"),
        _Delete("camera_recordings", "capture_id"),
        _Delete("capture_videos", "shot_id"),
    ),
    "trials": (
        _Unlink("detection_runs", "trial_id"),
        _Unlink("tracking_runs", "trial_id"),
        _Unlink("seg_quality_runs", "trial_id"),
        _Delete("dot_assignment_edits", "trial_id"),
        _Delete("dot_review_ranges", "trial_id"),
        _Delete("dot_flag_dismissals", "trial_id"),
        _Delete("dot_truth_sets", "trial_id"),
        _Delete("subject_calibrations", "trial_id"),
        _Unlink("tracking_run_persons", "dot_edits_trial_id"),
        _Delete("trial_sync_config_pointers", "trial_id"),
        _Delete("trial_sync_config_history", "trial_id"),
    ),
    "trial_sync_config_history": (_Delete("trial_sync_config_pointers", "history_id"),),
    "detection_runs": (
        _Delete("pose_observation_sequences", "detection_run_id"),
        _Unlink("pose_observations", "detection_run_id"),  # rows merged into another run's sequence
        _Unlink("detection_runs", "source_detection_run_id"),
        _Delete("detection_keypoints", "detection_run_id"),
        _Delete("person_detections", "detection_run_id"),
        _Delete("person_tracks", "detection_run_id"),
        _Delete("detection_track_assignments", "detection_run_id"),
        _Delete("detection_video_spaces", "detection_run_id"),
        _Delete("detection_recording_spaces", "detection_run_id"),
        _Delete("dot_assignment_proposals", "detection_run_id"),
        _Delete("dot_assignment_edits", "detection_run_id"),
        _Delete("dot_review_ranges", "detection_run_id"),
        _Delete("dot_flag_dismissals", "detection_run_id"),
        _Delete("dot_truth_sets", "detection_run_id"),
        _Delete("dot_proposal_passes", "detection_run_id"),
        _Unlink("subject_calibrations", "pose_detection_run_id"),
        _Unlink("subject_calibrations", "dot_detection_run_id"),
        _Unlink("tracking_run_persons", "dot_detection_run_id"),
        _Delete("marker_fit_inputs", "detection_run_id"),
        _Unlink("marker_placement_sets", "detection_run_id"),
        _Delete("frame_cache_entries", "detection_run_id"),
        _Delete("run_progress", "run_id"),
    ),
    "pose_observation_sequences": (
        _Delete("tracking_runs", "observation_sequence_id"),
        _Delete("pose_observations", "sequence_id"),
        _Delete("pose_observation_edits", "sequence_id"),
        _Delete("pose_sequence_keypoints", "sequence_id"),
        _Delete("sequence_persons", "sequence_id"),
        _Delete("sync_observation_spaces", "sequence_id"),
        _Delete("sync_recording_spaces", "sequence_id"),
    ),
    "tracking_runs": (
        _Delete("tracking_results", "run_id"),
        _Delete("tracking_obs_results", "run_id"),
        _Delete("tracking_assignment_trace", "run_id"),
        _Delete("tracking_dot_outcomes", "run_id"),
        _Delete("tracking_kp_picks", "run_id"),
        _Delete("tracking_run_persons", "run_id"),
        _Delete("tracking_dot_rules", "run_id"),
        _Unlink("dot_proposal_passes", "pose_run_id"),
        _Delete("tracking_run_stages", "run_id"),
        _Delete("run_progress", "run_id"),
        _Unlink("dot_assignment_proposals", "pose_run_id"),
        _Unlink("marker_placement_sets", "pose_run_id"),
        _Unlink("dot_scores", "run_id"),
    ),
    "seg_quality_runs": (
        _Unlink("detection_runs", "seg_quality_run_id", ("seg_revision",)),
        _Unlink("tracking_run_persons", "seg_quality_run_id", ("seg_mask_label", "seg_revision")),
        _Unlink("dot_proposal_passes", "seg_quality_run_id", ("seg_revision", "mask_label")),
        _Unlink("marker_placement_sets", "seg_quality_run_id", ("seg_revision",)),
        _Delete("seg_masks", "seg_quality_run_id"),
        _Delete("seg_mask_revisions", "seg_quality_run_id"),
        _Delete("seg_quality_run_subjects", "seg_quality_run_id"),
        _Delete("keypoint_obs_quality", "seg_run_id"),
    ),
    "sync_configs": (
        _Delete("detection_runs", "sync_config_id"),
        _Delete("pose_observation_sequences", "sync_config_id"),
        _Delete("tracking_runs", "sync_config_id"),
        _Delete("wand_extrinsic_candidates", "sync_config_id"),
        _Delete("trial_sync_config_history", "sync_config_id"),
        _Delete("sync_wand_analyses", "sync_config_id"),
        _Delete("sync_points", "sync_config_id"),
        _Delete("sync_map_policies", "sync_config_id"),
        _Delete("sync_map_videos", "sync_config_id"),
        _Delete("sync_clock_models", "sync_config_id"),
        _Delete("sync_time_intervals", "sync_config_id"),
        _Delete("sync_recording_policies", "sync_config_id"),
    ),
    "sync_wand_analyses": (_Delete("capture_sync_selections", "sync_config_id"),),
    "sync_anchors": (_Delete("sync_anchor_observations", "sync_anchor_id"),),
    "camera_timings": (_Delete("fine_timing_blocks", "camera_timing_id"),),
    "capture_videos": (
        _Delete("camera_timings", "video_id"),
        _Delete("manual_syncs", "video_id"),
        _Delete("manual_syncs", "reference_video_id"),
        _Delete("capture_segmentation_hints", "shot_video_id"),
        _Delete("capture_video_indexes", "capture_video_id"),
        _Delete("detection_keypoints", "shot_video_id"),
        _Delete("person_detections", "shot_video_id"),
        _Delete("person_tracks", "shot_video_id"),
        _Delete("detection_track_assignments", "shot_video_id"),
        _Delete("detection_video_spaces", "shot_video_id"),
        _Delete("frame_cache_entries", "shot_video_id"),
        _Delete("keypoint_obs_quality", "shot_video_id"),
        _Delete("seg_masks", "shot_video_id"),
        _Delete("sync_anchor_observations", "shot_video_id"),
        _Delete("sync_points", "shot_video_id"),
        _Delete("sync_map_videos", "shot_video_id"),
        _Delete("sync_clock_models", "shot_video_id"),
        _Delete("sync_time_intervals", "shot_video_id"),
        _Delete("sync_observation_spaces", "shot_video_id"),
        _Delete("recording_chapters", "source_video_id"),
    ),
    "capture_persons": (
        _Unlink("sequence_persons", "capture_person_id"),
        _Unlink("detection_track_assignments", "capture_person_id"),
    ),
    "capture_objects": (
        _Unlink("detection_runs", "capture_object_id"),
        _Unlink("tracking_run_persons", "capture_object_id"),
    ),
    "capture_subjects": (
        _Unlink("seg_quality_run_subjects", "subject_id"),
        _Unlink("sequence_persons", "subject_id"),
        _Unlink("detection_track_assignments", "subject_id"),
        _Unlink("tracking_run_persons", "subject_id"),
        _Unlink("dot_assignment_proposals", "subject_id"),
        _Unlink("dot_assignment_edits", "subject_id"),
        _Delete("marker_placement_sets", "subject_id"),
        _Delete("dot_truth_segments", "subject_id"),
        _Delete("dot_scores", "subject_id"),
        _Delete("dot_proposal_passes", "subject_id"),
        _Delete("subject_calibrations", "subject_id"),
    ),
    "subject_calibrations": (
        _Delete("subject_keypoint_models", "calibration_id"),
        _Unlink("subject_calibrations", "parent_id"),
        _Unlink("subject_calibrations", "source_calibration_id"),
        _Unlink("capture_persons", "default_calibration_id"),
        _Unlink("capture_objects", "default_calibration_id"),
    ),
    "marker_placement_sets": (
        _Delete("marker_placements", "set_id"),
        _Delete("marker_fit_inputs", "set_id"),
        _Delete("marker_unplaced_clusters", "set_id"),
        _Unlink("marker_placement_sets", "parent_id"),
        _Unlink("dot_assignment_proposals", "placement_set_id"),
        _Unlink("dot_scores", "placement_set_id"),
        _Unlink("tracking_run_persons", "placement_set_id"),
        _Unlink("dot_proposal_passes", "placement_set_id"),
        _Unlink("subject_calibrations", "placement_set_id"),
    ),
    "dot_truth_sets": (
        _Delete("dot_truth_segments", "truth_id"),
        _Delete("dot_scores", "truth_id"),
        _Unlink("marker_placement_sets", "truth_id"),
    ),
    "dot_scores": (_Delete("dot_score_counts", "score_id"),),
}

#: Column that referring rows name, where it is not ``id``.
KEYS = {"sync_wand_analyses": "sync_config_id"}

#: Chaptered recording storage, which the database does not allow to be deleted.
IMMUTABLE = frozenset({
    "camera_recordings", "recording_chapters", "recording_boundary_verifications",
    "recording_boundary_evidence", "sync_recording_policies", "detection_recording_spaces",
    "sync_recording_spaces",
})


def delete(conn: sqlite3.Connection, kind: Kind, item_id: str, *, dry_run: bool = False) -> Deletion:
    """Delete one item and everything that belongs to it, in one transaction.

    With ``dry_run`` nothing is changed and the result says what would happen.

    Raises
    ------
    DeletionRefused
        The item is gone, a job that is still running would be deleted, or the deletion reaches
        rows that can never be deleted.
    sqlite3.Error
        The database refused or could not be written. Nothing was deleted.
    """
    if dry_run:
        planned = _plan(conn, kind.value, item_id)
        return _summary(conn, *planned)._replace(
            kept_calibrations=_calibrations_of(conn, kind, item_id))
    conn.execute("BEGIN IMMEDIATE")
    try:
        # References are checked at the commit, so the order of the statements does not matter to them.
        conn.execute("PRAGMA defer_foreign_keys = ON")
        deletes, unlinks = _plan(conn, kind.value, item_id)
        result = _summary(conn, deletes, unlinks)._replace(
            kept_calibrations=_calibrations_of(conn, kind, item_id))
        if kind == Kind.CAPTURE:
            keep_origin(conn, item_id)
        for rule, where, params in unlinks:
            columns = ", ".join(f"{column} = NULL" for column in (rule.column, *rule.also))
            conn.execute(f"UPDATE {rule.table} SET {columns} WHERE {where}", params)
        for table, where, params in deletes:
            conn.execute(f"DELETE FROM {table} WHERE {where}", params)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return result


def _calibrations_of(conn: sqlite3.Connection, kind: Kind, item_id: str) -> tuple[str, ...]:
    if kind != Kind.CAPTURE:
        return ()
    return tuple(found.name for found in calibrations_of_capture(conn, item_id))


def _plan(conn: sqlite3.Connection, root: str, item_id: str):
    """(deletes, unlinks): the conditions selecting the affected rows, referring rows before referred ones."""
    deletes: list[tuple[str, str, tuple]] = []
    unlinks: list[tuple[_Unlink, str, tuple]] = []

    def any_row(table: str, where: str, params: tuple) -> bool:
        return conn.execute(f"SELECT 1 FROM {table} WHERE {where} LIMIT 1", params).fetchone() is not None

    def walk(table: str, where: str, params: tuple) -> None:
        if table in IMMUTABLE:
            raise DeletionRefused("This includes data of a chaptered recording, which cannot be deleted.")
        if table in ("tracking_runs", "detection_runs"):
            for row in conn.execute(f"SELECT id, status FROM {table} WHERE {where}", params).fetchall():
                if display_status(conn, table, row[0], row[1]) == "running":
                    raise DeletionRefused("This includes a run that is still running. Wait for it to end "
                                          "or cancel it, then delete again.")
        for rule in RULES.get(table, ()):
            referring = f"{rule.column} IN (SELECT {KEYS.get(table, 'id')} FROM {table} WHERE {where})"
            if not any_row(rule.table, referring, params):
                continue
            if isinstance(rule, _Unlink):
                unlinks.append((rule, referring, params))
            else:
                walk(rule.table, referring, params)
        deletes.append((table, where, params))

    if not any_row(root, "id = ?", (item_id,)):
        raise DeletionRefused("This item no longer exists. Press Reload.")
    walk(root, "id = ?", (item_id,))
    return deletes, unlinks


def _summary(conn: sqlite3.Connection, deletes, unlinks) -> Deletion:
    """Count the planned rows, each once however many references lead to it."""

    def either(conditions):
        return (" OR ".join(f"({where})" for where, _ in conditions),
                tuple(value for _, params in conditions for value in params))

    doomed: dict[str, list] = {}
    for table, where, params in deletes:
        doomed.setdefault(table, []).append((where, params))
    loose: dict[str, list] = {}
    for rule, where, params in unlinks:
        loose.setdefault(rule.table, []).append((where, params))

    deleted = {}
    for table, conditions in doomed.items():
        where, params = either(conditions)
        deleted[table] = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()[0]
    unlinked = {}
    for table, conditions in loose.items():
        where, params = either(conditions)
        if table in doomed:
            gone, gone_params = either(doomed[table])
            where = f"({where}) AND rowid NOT IN (SELECT rowid FROM {table} WHERE {gone})"
            params += gone_params
        count = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()[0]
        if count:
            unlinked[table] = count
    return Deletion(deleted, unlinked)
