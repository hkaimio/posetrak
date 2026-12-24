# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Export and re-import of sessions that have a row in every table, and of damaged sessions."""

import re
import sqlite3

from click.testing import CliRunner
import pytest

from posetrak.cli.main import main
from posetrak.db.db import create_session, open_session
from posetrak.db.transfer_plan import SOFT_PARENTS, TransferError
from posetrak.db.trial_export import (
    AnchorSpec, ExportScope, export_trials, import_trials, open_source_readonly,
)

from .transfer_fixture import insert, make_fixture
from .test_transfer_schema_guard import OMITTED_TABLES

# Video index tables are merged by content from a valid index (test_video_index_transfer).
INDEX_TABLES = {"video_source_assets", "video_source_locations", "video_stream_indexes",
                "video_index_frames", "capture_video_indexes"}
NOT_COMPARED = OMITTED_TABLES | INDEX_TABLES
# Values that a column's constraints or readers require.
VALUES = {
    "sync_configs": {"format": "legacy-anchors"},
    "camera_mode_readouts": {"source": "user"},
    "trials": {"role": "calibration"},
    "subject_calibrations": {"kind": "check"},
    "capture_objects": {"name": "prop"},  # live subject names are unique in a capture
    "seg_quality_runs": {"frame_identity": "video-index"},
    "wand_extrinsic_candidates": {"start_s": 0.0, "end_s": 1.0},
    # Its camera has a video, and adding one ends a skip.
    "capture_events": {"confidence": "manual", "status": "ok", "skipped_at": None},
    "capture_bookmarks": {"source": "daemon", "deleted": 0},
    "capture_plans": {"kind": "shot_list"},
    "capture_sync_selections": {"selected_by": "daemon"},
    "camera_timings": {"mode": "whole", "status": "fine_decoded"},
    "trial_sync_config_history": {"selected_by": "automatic"},
    "dot_assignment_edits": {"kind": "assign", "method": "one"},
    "tracking_runs": {"status": "complete"},
    "dot_review_ranges": {"role": "learn"},
    "tracking_dot_rules": {"kind": "assign", "origin": "edit"},
    "marker_placement_sets": {"origin": "import"},
    "marker_placements": {"source": "imported", "fit_method": "rays", "locked": 0, "review": "accepted",
                          "confidence": "high"},
    "tracking_run_stages": {"status": "complete"},
    "tracking_dot_outcomes": {"outcome": "no_slot"},
    "dot_truth_segments": {"label_kind": "slot", "method": "one"},
    "dot_scores": {"kind": "tracking", "independence": "unknown", "shown_in_review": 0},
    "dot_score_counts": {"truth_kind": "slot"},
    "recording_chapters": {"position": 0, "global_first": 0, "global_end": 2},
    "recording_boundary_verifications": {
        "left_position": 0, "right_position": 1, "status": "supported",
        "delta_lower": 0.0, "delta_upper": 1.0, "missing_min": 0, "missing_max": 1},
    "sync_recording_policies": {"left_position": 0, "right_position": 1},
}


def tables_of(conn):
    return [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]


def fill(conn, tables):
    """Give every empty table of ``tables`` one row that refers to the rows of the others."""
    conn.execute("PRAGMA foreign_keys=OFF")
    empty = [t for t in tables if not conn.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone()]
    # Referred tables first, so that references find their values.
    soft = {(child, column): parent for child, column, parent in SOFT_PARENTS}
    pending = list(empty)
    while pending:
        for table in pending:
            parents = {r[2] for r in conn.execute(f"PRAGMA foreign_key_list({table})")}
            parents |= {parent for (child, _), parent in soft.items() if child == table}
            # Two camera tables refer to each other; the optional default stays unset.
            parents -= {table, "intrinsics_calibrations" if table == "camera_modes" else None}
            if "capture_subjects" in parents:
                parents |= {"capture_persons", "capture_objects"}
            if not parents & set(pending):
                _fill_one(conn, table, soft)
                pending.remove(table)
                break
        else:
            raise AssertionError(f"Reference cycle among {pending}")
    conn.commit()
    conn.execute("PRAGMA foreign_keys=ON")


def _first(conn, table, column):
    row = conn.execute(f"SELECT {column} FROM {table} LIMIT 1").fetchone()
    return row[0] if row else None


def _fill_one(conn, table, soft):
    if table == "capture_subjects":  # written by the triggers of persons and objects
        return
    references = {r[3]: (r[2], r[4] or "id")
                  for r in conn.execute(f"PRAGMA foreign_key_list({table})")}
    values = {}
    for _, column, kind, *_ in conn.execute(f"PRAGMA table_info({table})"):
        parent, target = references.get(column, (soft.get((table, column)), "id"))
        if column == "default_intrinsics_calibration_id":
            values[column] = None
        elif column in VALUES.get(table, {}):
            values[column] = VALUES[table][column]
        elif parent == "capture_subjects":
            values[column] = _first(conn, "capture_persons", "id")
        elif parent is not None:
            values[column] = _first(conn, parent, target)
        elif column == "id":
            values[column] = table
        else:
            values[column] = {"TEXT": table[:3], "INTEGER": 1, "REAL": 1.0,
                              "BLOB": b"blob"}[kind.upper()]
    columns = ",".join(values)
    marks = ",".join("?" * len(values))
    conn.execute(f"INSERT OR REPLACE INTO {table} ({columns}) VALUES ({marks})",
                 tuple(values.values()))
    if table == "recording_chapters":  # a boundary needs a chapter on either side
        values.update(position=1, source_video_id="second", global_first=2, global_end=4)
        insert(conn, "capture_videos", id="second",
               shot_id=_first(conn, "captures", "id"),
               camera_instance_id=_first(conn, "camera_instances", "id"), file_path="second",
               first_video_frame=0, last_video_frame=1, actual_fps=1.0)
        insert(conn, table, **values)


def leave_candidate_unapplied(conn):
    """Give the wand candidate its own camera positions, which nothing else refers to."""
    insert(conn, "extrinsic_calibrations", id="unapplied",
           session_id=_first(conn, "mocap_sessions", "id"), calibrated_at="made")
    conn.execute("UPDATE wand_extrinsic_candidates SET extrinsic_calibration_id='unapplied'")
    conn.commit()


def rows(conn, table):
    return sorted((tuple(r) for r in conn.execute(f"SELECT * FROM {table}")), key=repr)


def assert_same(source, destination, tables):
    for table in tables:
        assert rows(source, table), f"the source has no {table} row"
        assert rows(destination, table) == rows(source, table), table


@pytest.fixture
def full_session(tmp_path):
    """A session without policy timing that has a row in every table."""
    conn = create_session(tmp_path / "source.db")
    fill(conn, [t for t in tables_of(conn)
                if t not in INDEX_TABLES | {"sync_index_translations", "control_endpoints"}])
    leave_candidate_unapplied(conn)
    assert not conn.execute("PRAGMA foreign_key_check").fetchall()
    conn.close()
    return tmp_path / "source.db"


def cli(session, *args):
    result = CliRunner().invoke(main, ["--session", str(session), *map(str, args)])
    return result.exit_code, result.output


def test_table_copy_carries_every_table(full_session, tmp_path):
    code, output = cli(full_session, "export", tmp_path / "bundle.db", "--scope", "full",
                       "--include-cache")
    assert code == 0, output
    assert "capture_sync_selections: 1 rows not carried" in output
    destination = tmp_path / "destination.db"
    create_session(destination).close()
    for _ in range(2):  # a repeated import changes nothing
        code, output = cli(destination, "import", tmp_path / "bundle.db")
        assert code == 0 and "destination's are kept" not in output, output
        src, dst = open_source_readonly(full_session), open_source_readonly(destination)
        # Translations belong to policy timing; frame cache entries are not imported.
        assert_same(src, dst, [t for t in tables_of(src) if t not in
                               NOT_COMPARED | {"sync_index_translations", "frame_cache_entries"}])
        assert not dst.execute("PRAGMA foreign_key_check").fetchall()
        bundle = open_source_readonly(tmp_path / "bundle.db")
        assert_same(src, bundle, ["frame_cache_entries"])
        for conn in (src, dst, bundle):
            conn.close()


@pytest.mark.parametrize("scope", list(ExportScope))
def test_table_copy_scopes_are_consistent(full_session, tmp_path, scope):
    src = open_source_readonly(full_session)
    dst = create_session(tmp_path / "out.db")
    result = export_trials(src, dst, AnchorSpec(capture_ids=["captures"]), scope=scope)
    assert result.success
    assert not dst.execute("PRAGMA foreign_key_check").fetchall()
    # What describes the capture itself comes at every scope.
    assert_same(src, dst, ["capture_persons", "capture_objects", "capture_subjects",
                           "capture_events", "capture_bookmarks", "capture_segmentation_hints", "camera_recordings",
                           "extrinsic_entries", "wand_extrinsic_candidates",
                           "scene_marker_bodies", "session_cameras"])
    detection = scope in (ExportScope.DETECTION_ONLY, ExportScope.FULL)
    for table in ("pose_sequence_keypoints", "seg_masks", "dot_assignment_edits"):
        assert bool(rows(dst, table)) == detection, table
    if scope == ExportScope.CAPTURE_ONLY:
        assert not rows(dst, "trials") and not rows(dst, "tracking_results")
    src.close()
    dst.close()


def test_camera_positions_calculated_from_another_capture_bring_it_along(full_session, tmp_path):
    change(full_session,
           "INSERT INTO captures (id, session_id, capture_number) "
           "VALUES ('other', 'mocap_sessions', 2)",
           "UPDATE wand_extrinsic_candidates SET capture_id='other'",
           "UPDATE captures SET extrinsic_calibration_id='unapplied' WHERE id='captures'")
    src = open_source_readonly(full_session)
    dst = create_session(tmp_path / "out.db")
    export_trials(src, dst, AnchorSpec(capture_ids=["captures"]), scope=ExportScope.CAPTURE_ONLY)
    assert_same(src, dst, ["captures", "extrinsic_calibrations", "extrinsic_entries",
                           "wand_extrinsic_candidates"])
    assert not dst.execute("PRAGMA foreign_key_check").fetchall()
    src.close()
    dst.close()


# A policy transfer validates these; their round trips use valid recordings and analyses.
VALIDATED = {
    "camera_recordings", "recording_chapters", "recording_boundary_verifications",
    "recording_boundary_evidence", "sync_recording_policies", "detection_recording_spaces",
    "sync_recording_spaces", "detection_video_spaces", "sync_wand_analyses",
}


def test_policy_transfer_carries_every_unvalidated_table(tmp_path):
    fixture = make_fixture(tmp_path / "source.db")
    conn = open_session(fixture.path)
    skipped = NOT_COMPARED | VALIDATED | {"frame_cache_entries"}
    # A policy configuration has its own rows in the clock tables already.
    fill(conn, [t for t in tables_of(conn) if t not in skipped])
    model = conn.execute("SELECT id FROM camera_models").fetchone()[0]
    insert(conn, "camera_instances", id="skipped", camera_model_id=model, label="skipped")
    insert(conn, "capture_events", capture_id="capture", camera_instance_id="skipped", confidence="manual",
           status="ok", skipped_at="2026-01-01T00:00:00+00:00")
    conn.execute("UPDATE seg_quality_runs SET frame_identity='native-ordinal'")
    leave_candidate_unapplied(conn)
    assert not conn.execute("PRAGMA foreign_key_check").fetchall()
    conn.close()
    src = open_source_readonly(fixture.path)
    dst = create_session(tmp_path / "destination.db")
    for _ in range(2):
        import_trials(src, dst)
        assert dst.execute("SELECT COUNT(skipped_at) FROM capture_events").fetchone()[0] == 1
        assert_same(src, dst, [t for t in tables_of(src) if t not in skipped])
        assert not dst.execute("PRAGMA foreign_key_check").fetchall()
    src.close()
    dst.close()


def change(path, *statements):
    conn = sqlite3.connect(path)
    for statement in statements:
        conn.execute(statement)
    conn.commit()
    conn.close()


def test_source_that_declares_no_foreign_keys_keeps_referred_rows(full_session, tmp_path):
    conn = sqlite3.connect(full_session)
    for table in ("captures", "trials"):
        columns = ",".join(r[1] for r in conn.execute(f"PRAGMA table_info({table})"))
        conn.executescript(f"CREATE TABLE plain AS SELECT {columns} FROM {table};"
                           f"DROP TABLE {table}; ALTER TABLE plain RENAME TO {table};")
    conn.close()
    code, output, out = export(full_session, tmp_path)
    assert code == 0, output
    conn = sqlite3.connect(out)
    assert conn.execute("SELECT count(*) FROM mocap_sessions").fetchone()[0] == 1
    conn.close()


def export(source, tmp_path, *args):
    code, output = cli(source, "export", tmp_path / "out.db", "--scope", "full", *args)
    return code, output, tmp_path / "out.db"


def test_source_of_another_schema_version_copies_the_common_columns(full_session, tmp_path):
    change(full_session, "ALTER TABLE captures ADD COLUMN retired TEXT",
           "UPDATE captures SET retired='value'", "ALTER TABLE captures DROP COLUMN notes",
           "DROP TABLE capture_events", "PRAGMA user_version=60")
    code, output, out = export(full_session, tmp_path)
    assert code == 0, output
    assert "no column retired; its values in 1 rows are not carried" in output
    conn = sqlite3.connect(out)
    assert conn.execute("SELECT label, notes FROM captures").fetchall() == [("cap", None)]
    conn.close()


def test_missing_references_are_carried_and_listed(full_session, tmp_path):
    change(full_session, "DELETE FROM camera_instances", "DELETE FROM trials")
    code, output, out = export(full_session, tmp_path)
    assert code == 0, output
    assert "capture_videos: refers to 1 camera_instances rows that the source does not have" in output
    assert "refer to trials rows that the result does not have" in output
    conn = sqlite3.connect(out)
    assert conn.execute("SELECT count(*) FROM detection_keypoints").fetchone()[0] == 1
    conn.close()


@pytest.mark.parametrize("table", ["pose_observation_edits", "detection_runs", "captures"])
def test_skipping_a_table_lists_what_the_result_lacks(full_session, tmp_path, table):
    code, output, out = export(full_session, tmp_path, "--skip-tables", table)
    assert code == 0, output
    assert f"{table}: skipped; " in output
    if table != "pose_observation_edits":
        assert f"rows refer to {table} rows that the result does not have" in output
    conn = sqlite3.connect(out)
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    # What belongs to the skipped table is still carried.
    if table == "detection_runs":
        assert conn.execute("SELECT count(*) FROM detection_keypoints").fetchone()[0] == 1
    conn.close()


def corrupt(path, table):
    """Overwrite the root page of a table."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=DELETE")
    size = conn.execute("PRAGMA page_size").fetchone()[0]
    page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name=?", (table,)).fetchone()[0]
    conn.close()
    with open(path, "r+b") as stream:
        stream.seek((page - 1) * size)
        stream.write(b"\xa5" * size)


@pytest.mark.parametrize("table", ["pose_observation_edits", "detection_runs"])
def test_unreadable_table_writes_nothing_until_it_is_skipped(full_session, tmp_path, table):
    corrupt(full_session, table)
    code, output, out = export(full_session, tmp_path, "--dry-run")
    assert code != 0 and f"Cannot read {table}" in output
    code, output, out = export(full_session, tmp_path)
    assert code != 0 and f"Cannot read {table}" in output and f"--skip-tables {table}" in output
    assert not out.exists()
    code, output, out = export(full_session, tmp_path, "--skip-tables", table)
    assert code == 0, output
    assert f"{table}: skipped; it could not be read" in output
    conn = sqlite3.connect(out)
    assert conn.execute("SELECT count(*) FROM pose_observations").fetchone()[0] == 1
    conn.close()


def test_import_keeps_destination_rows_and_names_them(full_session, tmp_path):
    destination = tmp_path / "destination.db"
    create_session(destination).close()
    assert cli(destination, "import", full_session)[0] == 0
    change(destination, "UPDATE captures SET label='mine'",
           "UPDATE pose_observation_edits SET id='own'")
    code, output = cli(destination, "import", full_session)
    assert code == 0, output
    assert re.search(r"Capture .*label differs \('mine' here, .*the version here stays \[--use-source ", output)
    assert "ose_observation_edits of the source not taken: another one here has the same sequence id" in output and "rows differ" not in output
    conn = sqlite3.connect(destination)
    assert conn.execute("SELECT label FROM captures").fetchone()[0] == "mine"
    assert conn.execute("SELECT id FROM pose_observation_edits").fetchall() == [("own",)]
    conn.close()


def test_failed_import_writes_nothing(full_session, tmp_path):
    destination = tmp_path / "destination.db"
    create_session(destination).close()
    change(destination, "CREATE TRIGGER stop BEFORE INSERT ON tracking_results "
                        "BEGIN SELECT RAISE(ROLLBACK,'stopped'); END")
    src = open_source_readonly(full_session)
    dst = sqlite3.connect(destination)
    before = tuple(dst.iterdump())
    with pytest.raises(TransferError, match="stopped"):
        import_trials(src, dst)
    assert tuple(dst.iterdump()) == before
    src.close()
    dst.close()


def test_rows_the_destination_refuses_are_reported(full_session, tmp_path):
    destination = tmp_path / "destination.db"
    create_session(destination).close()
    change(destination, "CREATE TRIGGER refuse BEFORE INSERT ON tracking_results "
                        "BEGIN SELECT RAISE(ABORT,'refused'); END",
           "DROP TRIGGER trg_capture_videos_unskip", "DROP TABLE capture_events")
    code, output = cli(destination, "import", full_session)
    assert code == 1, output
    assert "tracking_results: 1 rows not carried: refused" in output
    assert "capture_events: the destination has no such table" in output
