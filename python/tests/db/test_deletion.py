# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Deleting a capture, trial, detection run, sequence or tracking run."""
import sqlite3

import pytest

from posetrak.db.deletion import IMMUTABLE, KEYS, RULES, DeletionRefused, Kind, delete
from posetrak.db.transfer_plan import SOFT_PARENTS
from tests.db.deletion_session import make_session, row

# Tables whose rows a deletion can remove.
DELETABLE = {kind.value for kind in Kind} | {
    rule.table for rules in RULES.values() for rule in rules if type(rule).__name__ == "_Delete"}
# Columns named like a reference, without a foreign key, that name no row of a deletable table.
NOT_REFERENCES = {
    "camera_instance_id", "camera_mode_id", "camera_model_id", "intrinsics_calibration_id",
    "default_intrinsics_calibration_id", "default_tracker_config_id", "default_skeleton_id",
    "tracker_config_id", "skeleton_id", "marker_body_definition_id", "schema_id", "marker_id",
    "tracklet_id", "tracklet_ids", "model_id", "track_id", "person_id", "index_space_id",
    "image_transform_id", "transform_id", "ledger_id", "active_camera_ids", "velocity_mode_camera_ids",
    "kp_choice_skip_camera_ids",
    # A carried dot decision outlives the one it was copied from and keeps naming it.
    "carried_from_id",
    # A placement set names the skeletons it is expressed in and composed to.
    "base_skeleton_id",
    # A truth set outlives the review range it froze and keeps naming it.
    "range_id",
    # A calibration outlives the capture it was calculated from and keeps naming it.
    "source_capture_id",
    # A refined calibration keeps naming the one it was refined from; calibrations are never deleted.
    "base_calibration_id",
}
# The same, for one column of one table.
NOT_REFERENCE_COLUMNS = {
    # A camera mode's kept readout keeps naming the analysis it was fitted in, possibly of another session.
    ("camera_mode_readouts", "sync_config_id"),
    # A slug within the plan's topic list, not a row.
    ("capture_bookmarks", "topic_id"),
    # The session of another computer that a capture folder came from.
    ("capture_import_rows", "source_session_id"),
    # Names of files.
    ("capture_folder_writes", "file_id"),
    ("capture_folder_writes", "writing_id"),
}
# Referred rows that a deletion always leaves.
KEPT_PARENTS = {"extrinsic_calibrations"}


def _tables(conn):
    return [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]


def _handled(parent, child, columns):
    return any(rule.table == child and rule.column in columns for rule in RULES.get(parent, ()))


def _has_rule(table, column):
    return any(rule.table == table and rule.column == column for rules in RULES.values() for rule in rules)


@pytest.fixture
def conn(tmp_path):
    conn = make_session(tmp_path / "session.db")
    yield conn
    conn.close()


def test_every_schema_reference_is_handled(conn):
    missing = []
    for child in _tables(conn):
        keys = {}
        for r in conn.execute(f"PRAGMA foreign_key_list({child})"):
            keys.setdefault((r[0], r[2]), []).append((r[3], r[4]))
        for (_, parent), columns in keys.items():
            if parent not in DELETABLE or parent in IMMUTABLE or parent in KEPT_PARENTS:
                continue
            if not _handled(parent, child, [c for c, _ in columns]):
                missing.append(f"{child}{tuple(c for c, _ in columns)} -> {parent}")
            elif len(columns) == 1:
                assert columns[0][1] == KEYS.get(parent, "id"), (child, parent)
        referring = {c for pairs in keys.values() for c, _ in pairs}
        for info in conn.execute(f"PRAGMA table_info({child})"):
            name = info[1]
            if (name.endswith(("_id", "_ids")) and name not in referring and name not in NOT_REFERENCES
                    and (child, name) not in NOT_REFERENCE_COLUMNS and not _has_rule(child, name)):
                missing.append(f"{child}.{name} (no foreign key)")
    for child, column, parent in SOFT_PARENTS:
        if parent in DELETABLE and not _handled(parent, child, [column]):
            missing.append(f"{child}.{column} -> {parent} (no foreign key)")
    assert missing == []


def test_immutable_tables_are_those_the_schema_protects(conn):
    protected = {r[0] for r in conn.execute(
        "SELECT tbl_name FROM sqlite_master WHERE type='trigger'"
        " AND sql LIKE '%Immutable recording storage%'")}
    assert IMMUTABLE == protected


def test_the_test_session_fills_every_table_a_deletion_reaches(conn):
    empty = [t for t in DELETABLE - IMMUTABLE if not conn.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone()]
    assert empty == []


def _snapshot(conn):
    return {t: sorted(repr(tuple(r)) for r in conn.execute(f"SELECT * FROM {t}")) for t in _tables(conn)}


def _of_capture(snapshot, letter):
    return {t: [r for r in rows if f"'{letter}-" in r] for t, rows in snapshot.items()}


def _dangling(conn):
    found = [tuple(r) for r in conn.execute("PRAGMA foreign_key_check")]
    for parent, rules in RULES.items():
        for rule in rules:
            if rule.table == "run_progress":
                referred = "SELECT id FROM detection_runs UNION SELECT id FROM tracking_runs"
            else:
                referred = f"SELECT {KEYS.get(parent, 'id')} FROM {parent}"
            found += [(rule.table, rule.column, r[0]) for r in conn.execute(
                f"SELECT {rule.column} FROM {rule.table} WHERE {rule.column} IS NOT NULL"
                f" AND {rule.column} NOT IN ({referred})")]
    return found


def _column(conn, query):
    return sorted((r[0] for r in conn.execute(query)), key=repr)


@pytest.mark.parametrize("kind, item", [
    (Kind.CAPTURE, "A-capture"), (Kind.TRIAL, "A-trial"), (Kind.SEGMENTATION, "A-seg"),
    (Kind.DETECTION_RUN, "A-detection"), (Kind.SEQUENCE, "A-sequence"), (Kind.TRACKING_RUN, "A-run"),
])
def test_deletes_what_belongs_to_the_item_and_nothing_else(conn, kind, item):
    assert _dangling(conn) == []
    before = _snapshot(conn)

    planned = delete(conn, kind, item, dry_run=True)
    assert _snapshot(conn) == before
    done = delete(conn, kind, item)

    after = _snapshot(conn)
    assert done == planned and done.deleted[kind.value] >= 1
    assert _dangling(conn) == []
    assert _of_capture(after, "B") == _of_capture(before, "B")
    for table in ("extrinsic_calibrations", "extrinsic_entries"):
        assert len(after[table]) == len(before[table]), table
    removed = {t: len(before[t]) - len(after[t]) for t in before if len(before[t]) != len(after[t])}
    if kind == Kind.CAPTURE:
        # Camera calibrations stay and keep naming the capture; shared rows stay too.
        left = {t for t, rows in _of_capture(after, "A").items() if rows}
        assert left == {"extrinsic_calibrations", "extrinsic_entries"}
    assert removed == {t: n for t, n in done.deleted.items() if n}


def test_a_tracking_run_takes_its_results_and_leaves_the_proposals(conn):
    done = delete(conn, Kind.TRACKING_RUN, "A-run")

    assert done.deleted["tracking_results"] == 1
    assert done.deleted["tracking_dot_rules"] == 1
    assert done.unlinked == {"dot_assignment_proposals": 1, "marker_placement_sets": 1, "dot_scores": 1,
                             "dot_proposal_passes": 1}
    assert _column(conn, "SELECT pose_run_id FROM dot_assignment_proposals WHERE id='A-proposal'") == [None]
    assert "A-run2" in _column(conn, "SELECT id FROM tracking_runs")


def test_a_trial_leaves_its_runs_outside_a_trial(conn):
    done = delete(conn, Kind.TRIAL, "A-trial")

    assert done.unlinked == {"detection_runs": 2, "tracking_runs": 2, "seg_quality_runs": 1, "capture_persons": 1}
    assert done.deleted["dot_assignment_edits"] == 2
    assert done.deleted["subject_calibrations"] == 2
    assert _column(conn, "SELECT trial_id FROM tracking_runs WHERE id LIKE 'A-%'") == [None, None]


def test_a_segmentation_takes_its_masks_and_labels_and_leaves_the_runs(conn):
    done = delete(conn, Kind.SEGMENTATION, "A-seg")

    assert done.deleted["seg_quality_run_subjects"] == 1 and done.deleted["seg_masks"] == 1
    assert done.unlinked == {"detection_runs": 2, "tracking_run_persons": 2, "marker_placement_sets": 2,
                             "dot_proposal_passes": 2}
    assert [tuple(r) for r in conn.execute(
        "SELECT DISTINCT seg_quality_run_id, seg_mask_label, seg_revision FROM tracking_run_persons"
        " WHERE run_id LIKE 'A-%'")] == [(None, None, None)]


def test_a_detection_run_keeps_what_others_took_from_it(conn):
    done = delete(conn, Kind.DETECTION_RUN, "A-detection")

    assert done.unlinked["detection_runs"] == 1 and done.unlinked["pose_observations"] == 1
    assert done.deleted["pose_observation_edits"] == 1 and done.deleted["tracking_runs"] == 1
    assert _column(conn, "SELECT id FROM pose_observation_sequences WHERE id LIKE 'A-%'") == ["A-sequence2"]
    assert _column(conn, "SELECT detection_run_id FROM pose_observations"
                         " WHERE sequence_id='A-sequence2'") == [None]
    assert "A-seg" in _column(conn, "SELECT id FROM seg_quality_runs")


@pytest.mark.parametrize("kind, item, words", [
    (Kind.SEQUENCE, "A-sequence", "still running"),
    (Kind.CAPTURE, "A-capture", "chaptered recording"),
])
def test_refusals_delete_nothing(conn, kind, item, words):
    if kind == Kind.SEQUENCE:
        conn.execute("UPDATE tracking_runs SET status='running', ran_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')")
        conn.execute("DELETE FROM run_progress")
    else:
        row(conn, "camera_recordings", id="A-recording", capture_id="A-capture", frame_count=1)
    conn.commit()
    before = _snapshot(conn)

    for dry_run in (True, False):
        with pytest.raises(DeletionRefused, match=words):
            delete(conn, kind, item, dry_run=dry_run)

    assert _snapshot(conn) == before and not conn.in_transaction


def test_a_missing_item_is_refused(conn):
    with pytest.raises(DeletionRefused, match="no longer exists"):
        delete(conn, Kind.TRIAL, "nothing")


def test_a_failure_part_way_deletes_nothing(conn):
    conn.execute("CREATE TRIGGER refuse BEFORE DELETE ON captures BEGIN SELECT RAISE(ABORT, 'no'); END")
    conn.commit()
    before = _snapshot(conn)

    with pytest.raises(sqlite3.Error):
        delete(conn, Kind.CAPTURE, "A-capture")

    assert _snapshot(conn) == before and not conn.in_transaction
