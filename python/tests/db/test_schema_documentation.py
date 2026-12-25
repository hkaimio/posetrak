# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Column documentation in the SQL schema files.

Guideline (also in CLAUDE.md): every column of a table you create or modify
gets a comment saying what it holds -- unit or coordinate frame, what NULL
means, and which table/column an id refers to. Put it on the column's own
line (``-- ...``) or on the comment line directly above it.

Older tables are not fully documented yet, so this is a ratchet: add a table
to DOCUMENTED_TABLES in the same change that documents it, and never remove
one. A new or modified table that is not listed here is a review question.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

SQL_DIR = Path(__file__).resolve().parents[2] / "posetrak" / "db" / "sql"

# (schema file, table). Tables that are fully column-documented.
DOCUMENTED_TABLES = [
    ("session_schema.sql", "video_source_assets"),
    ("session_schema.sql", "video_source_locations"),
    ("session_schema.sql", "video_stream_indexes"),
    ("session_schema.sql", "video_index_frames"),
    ("session_schema.sql", "capture_video_indexes"),
    ("session_schema.sql", "trial_sync_config_history"),
    ("session_schema.sql", "trial_sync_config_pointers"),
    ("session_schema.sql", "wand_extrinsic_candidates"),
    ("session_schema.sql", "extrinsic_calibrations"),
    ("session_schema.sql", "extrinsic_entries"),
    ("session_schema.sql", "extrinsic_refinements"),
    ("session_schema.sql", "sync_wand_analyses"),
    ("session_schema.sql", "capture_sync_selections"),
    ("session_schema.sql", "capture_import_rows"),
    ("session_schema.sql", "camera_timings"),
    ("session_schema.sql", "fine_timing_blocks"),
    ("session_schema.sql", "manual_syncs"),
    ("session_schema.sql", "capture_folder_writes"),
    ("session_schema.sql", "camera_recordings"),
    ("session_schema.sql", "recording_chapters"),
    ("session_schema.sql", "recording_boundary_verifications"),
    ("session_schema.sql", "recording_boundary_evidence"),
    ("session_schema.sql", "sync_recording_policies"),
    ("session_schema.sql", "detection_recording_spaces"),
    ("session_schema.sql", "sync_recording_spaces"),

    ("session_schema.sql", "detection_video_spaces"),
    ("session_schema.sql", "sync_configs"),
    ("session_schema.sql", "sync_map_policies"),
    ("session_schema.sql", "sync_frame_ledgers"),
    ("session_schema.sql", "sync_map_videos"),
    # Versioned bodies hydrate structural fields from their documented SQL columns.
    ("session_schema.sql", "sync_clock_models"),
    ("session_schema.sql", "sync_time_intervals"),
    ("session_schema.sql", "sync_observation_spaces"),
    ("session_schema.sql", "sync_index_translations"),

    ("registry_schema.sql", "camera_modes"),
    ("registry_schema.sql", "camera_mode_readouts"),
    ("registry_private_schema.sql", "control_credentials"),
    ("registry_private_schema.sql", "superseded_ids"),
    ("verified_files_schema.sql", "verified_files"),
    ("registry_schema.sql", "control_endpoints"),
    ("session_schema.sql", "capture_events"),
    ("session_schema.sql", "capture_bookmarks"),
    ("registry_schema.sql", "capture_plans"),
    ("session_schema.sql", "captures"),
    ("session_schema.sql", "capture_videos"),
    ("session_schema.sql", "capture_subjects"),
    ("session_schema.sql", "detection_runs"),
    ("session_schema.sql", "dot_assignment_edits"),
    ("session_schema.sql", "dot_assignment_proposals"),
    ("session_schema.sql", "dot_review_ranges"),
    ("session_schema.sql", "dot_flag_dismissals"),
    ("session_schema.sql", "marker_placement_sets"),
    ("session_schema.sql", "marker_placements"),
    ("session_schema.sql", "marker_fit_inputs"),
    ("session_schema.sql", "marker_unplaced_clusters"),
    ("session_schema.sql", "dot_truth_sets"),
    ("session_schema.sql", "dot_truth_segments"),
    ("session_schema.sql", "dot_scores"),
    ("session_schema.sql", "dot_score_counts"),
    ("session_schema.sql", "tracking_run_persons"),
    ("session_schema.sql", "tracking_dot_rules"),
    ("session_schema.sql", "dot_proposal_passes"),
    ("session_schema.sql", "capture_objects"),
    ("session_schema.sql", "pose_sequence_keypoints"),
    ("session_schema.sql", "seg_mask_revisions"),
    ("session_schema.sql", "seg_masks"),
    ("session_schema.sql", "seg_quality_run_subjects"),
    ("session_schema.sql", "seg_quality_runs"),
    ("session_schema.sql", "run_progress"),
    ("session_schema.sql", "sequence_persons"),
    ("session_schema.sql", "tracking_run_persons"),
    ("session_schema.sql", "tracking_runs"),
    ("session_schema.sql", "detection_track_assignments"),
    ("session_schema.sql", "tracking_assignment_trace"),
    ("session_schema.sql", "tracking_dot_outcomes"),
    ("session_schema.sql", "tracking_kp_picks"),
    ("registry_schema.sql", "tracker_configs"),
    ("session_schema.sql", "trials"),
    ("session_schema.sql", "capture_persons"),
    ("session_schema.sql", "subject_calibrations"),
    ("session_schema.sql", "subject_keypoint_models"),
]

_COLUMN = re.compile(r"^(\w+)\s+(TEXT|INTEGER|REAL|BLOB|NUMERIC)\b", re.IGNORECASE)
_NOT_COLUMNS = {"PRIMARY", "UNIQUE", "FOREIGN", "CHECK", "CONSTRAINT"}


def _table_columns(sql_file: str, table: str) -> list[tuple[str, bool]]:
    """(column name, documented) for each column of *table* in *sql_file*."""
    lines = (SQL_DIR / sql_file).read_text(encoding="utf-8").split("\n")
    header = re.compile(rf"^\s*CREATE TABLE IF NOT EXISTS {table}\s*\(")
    start = next((i for i, line in enumerate(lines) if header.match(line)), None)
    if start is None:
        return []
    columns: list[tuple[str, bool]] = []
    comment_above = False
    for line in lines[start + 1:]:
        stripped = line.strip()
        if re.match(r"^\)\s*;", stripped):
            break
        if stripped.startswith("--"):
            comment_above = True
            continue
        match = _COLUMN.match(stripped)
        if match and match.group(1).upper() not in _NOT_COLUMNS:
            columns.append((match.group(1), "--" in line or comment_above))
        comment_above = False
    return columns


@pytest.mark.parametrize("sql_file, table", DOCUMENTED_TABLES)
def test_every_column_of_a_documented_table_has_a_comment(sql_file: str, table: str) -> None:
    columns = _table_columns(sql_file, table)
    assert columns, f"{table} not found in {sql_file}"
    missing = [name for name, documented in columns if not documented]
    assert not missing, (
        f"{table} in {sql_file} has undocumented columns: {missing}. "
        "Add a '-- what it holds' comment to each (units, NULL meaning, referenced table)."
    )
