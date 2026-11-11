# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Atomic application of complete policy dependency snapshots."""

import sqlite3

import pytest

from posetrak.db.db import create_session
from posetrak.db.trial_export import AnchorSpec, ExportScope, prepare_policy_transfer
from posetrak.db.transfer_plan import TransferError
from posetrak.db.transfer_writer import execute_plan
from .test_policy_transfer_fixture import binaries
from .transfer_fixture import (
    make_fixture,
    assert_dependencies_equal,
    native_snapshot,
    run_tracker,
    assert_tracker_equal,
    clone_database,
    insert,
)


@pytest.fixture
def source(tmp_path):
    return make_fixture(tmp_path / "source.db")


def plan(source):
    with sqlite3.connect(source.path) as conn:
        return prepare_policy_transfer(
            conn, AnchorSpec(trial_ids=["trial"]), ExportScope.FULL
        )


def test_candidate_writer_three_way_reader_and_actual_tracker_gate(
    source, tmp_path, binaries
):
    reader, tracker = binaries
    exported = tmp_path / "exported.db"
    imported = tmp_path / "imported.db"
    first = plan(source)
    dst = create_session(exported)
    execute_plan(dst, first)
    assert (
        not dst.in_transaction
        and not dst.execute("PRAGMA foreign_key_check").fetchall()
    )
    with sqlite3.connect(source.path) as src:
        assert_dependencies_equal(src, dst)
    dst.close()
    with sqlite3.connect(exported) as connection:
        second = prepare_policy_transfer(
            connection, AnchorSpec(trial_ids=["trial"]), ExportScope.FULL
        )
    dst = create_session(imported)
    execute_plan(dst, second)
    dst.close()
    expected = native_snapshot(reader, source.path, source.config_id)
    for path in (exported, imported):
        assert native_snapshot(reader, path, source.config_id) == expected
    reference = run_tracker(tracker, source.path, tmp_path / "source-results")
    for name, path in (("export", exported), ("import", imported)):
        assert_tracker_equal(
            reference, run_tracker(tracker, path, tmp_path / (name + "-results"))
        )


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("failure", ["sql", "callback", "validation"])
def test_any_copy_failure_rolls_back_schema_and_rows(
    source, tmp_path, monkeypatch, pending, failure
):
    transfer = plan(source)
    dst = create_session(tmp_path / "destination.db")
    if failure == "sql":
        dst.execute(
            "CREATE TRIGGER fail_copy BEFORE INSERT ON sync_time_intervals BEGIN SELECT RAISE(ABORT,'injected copy failure'); END"
        )
    dst.commit()
    if pending:
        insert(dst, "mocap_sessions", id="pending", recorded_at="pending")
    before = tuple(dst.iterdump())
    foreign = dst.execute("PRAGMA foreign_keys").fetchone()[0]
    deferred = dst.execute("PRAGMA defer_foreign_keys").fetchone()[0]
    callback = None
    if failure == "callback":

        def callback(message):
            if "sync_time_intervals" in message:
                raise RuntimeError("injected callback failure")

    if failure == "validation":
        import posetrak.db.transfer_writer as writer

        def fail(*args):
            raise TransferError("injected final validation failure")

        monkeypatch.setattr(writer, "validate_inputs", fail)
    with pytest.raises(TransferError):
        execute_plan(dst, transfer, on_progress=callback)
    assert tuple(dst.iterdump()) == before
    assert dst.in_transaction == pending
    assert dst.execute("PRAGMA foreign_keys").fetchone()[0] == foreign
    assert dst.execute("PRAGMA defer_foreign_keys").fetchone()[0] == deferred
    assert not dst.execute("PRAGMA foreign_key_check").fetchall()
    dst.close()


def test_dry_run_has_same_counts_and_preserves_destination_bytes(source, tmp_path):
    transfer = plan(source)
    path = tmp_path / "destination.db"
    dst = create_session(path)
    before = path.read_bytes()
    dump = tuple(dst.iterdump())
    predicted = execute_plan(dst, transfer, dry_run=True)
    assert (
        path.read_bytes() == before
        and tuple(dst.iterdump()) == dump
        and not dst.in_transaction
    )
    actual = execute_plan(dst, transfer)
    assert actual == predicted
    before = path.read_bytes()
    assert execute_plan(dst, transfer, dry_run=True) == predicted
    assert path.read_bytes() == before
    execute_plan(dst, transfer)
    assert not dst.execute("PRAGMA foreign_key_check").fetchall()
    dst.close()


def test_success_inside_caller_transaction_stays_uncommitted(source, tmp_path):
    dst = create_session(tmp_path / "destination.db")
    insert(dst, "mocap_sessions", id="caller", recorded_at="pending")
    execute_plan(dst, plan(source))
    assert dst.in_transaction
    dst.rollback()
    assert not dst.execute("SELECT 1 FROM sync_configs").fetchone()
    assert not dst.execute("SELECT 1 FROM mocap_sessions").fetchone()
    dst.close()


@pytest.mark.parametrize("table", ["intrinsics_calibrations", "sync_frame_ledgers"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_conflicts_refuse_before_inserts_in_real_and_dry_run(
    source, tmp_path, table, dry_run
):
    path = tmp_path / "destination.db"
    clone_database(source.path, path)
    with sqlite3.connect(path) as dst:
        if table == "intrinsics_calibrations":
            dst.execute("UPDATE intrinsics_calibrations SET fx=123")
        else:
            dst.execute("UPDATE sync_frame_ledgers SET payload_json='{}'")
        dst.commit()
        before = tuple(dst.iterdump())
        changes = dst.total_changes
        with pytest.raises(TransferError) as caught:
            execute_plan(dst, plan(source), dry_run=dry_run)
        assert caught.value.code == "identity_conflict"
        assert tuple(dst.iterdump()) == before and dst.total_changes == changes


def test_subject_trigger_labels_preserve_interleaved_people_and_objects(
    source, tmp_path
):
    with sqlite3.connect(source.path) as src:
        insert(
            src,
            "marker_body_definitions",
            id="body",
            name="object",
            yaml_content="markers: []",
            created_at="fixture",
        )
        insert(
            src,
            "capture_objects",
            id="object",
            capture_id="capture",
            name="object",
            marker_body_definition_id="body",
            created_at="fixture",
        )
        insert(
            src,
            "capture_persons",
            id="person2",
            capture_id="capture",
            name="second",
            created_at="fixture",
        )
        src.commit()
    dst = create_session(tmp_path / "destination.db")
    execute_plan(dst, plan(source))
    with sqlite3.connect(source.path) as src:
        assert [
            tuple(r)
            for r in dst.execute("SELECT * FROM capture_subjects ORDER BY label")
        ] == src.execute("SELECT * FROM capture_subjects ORDER BY label").fetchall()
    assert not dst.execute("PRAGMA foreign_key_check").fetchall()
    dst.close()


def test_unique_label_conflict_refuses_before_mutation(source, tmp_path):
    dst = create_session(tmp_path / "destination.db")
    insert(dst, "mocap_sessions", id="session", recorded_at="fixture")
    insert(
        dst,
        "extrinsic_calibrations",
        id="extrinsics",
        session_id="session",
        calibrated_at="fixture",
    )
    insert(
        dst,
        "captures",
        id="capture",
        session_id="session",
        capture_number=1,
        extrinsic_calibration_id="extrinsics",
    )
    # A different identity owns the source's permanent subject label.
    insert(
        dst,
        "capture_subjects",
        id="other",
        capture_id="capture",
        kind="person",
        label=1,
        name="other",
    )
    dst.commit()
    before = tuple(dst.iterdump())
    changes = dst.total_changes
    with pytest.raises(TransferError) as caught:
        execute_plan(dst, plan(source))
    assert caught.value.code == "identity_conflict"
    assert tuple(dst.iterdump()) == before and dst.total_changes == changes
    dst.close()


def test_deleted_subject_labels_remain_reserved(source, tmp_path):
    with sqlite3.connect(source.path) as src:
        insert(
            src,
            "capture_persons",
            id="retired",
            capture_id="capture",
            name="retired",
            created_at="fixture",
        )
        src.execute("DELETE FROM capture_persons WHERE id='retired'")
        insert(
            src,
            "capture_persons",
            id="new",
            capture_id="capture",
            name="new",
            created_at="fixture",
        )
        src.commit()
    dst = create_session(tmp_path / "destination.db")
    execute_plan(dst, plan(source))
    assert tuple(
        dst.execute(
            "SELECT label,deleted FROM capture_subjects WHERE id='retired'"
        ).fetchone()
    ) == (2, 1)
    assert tuple(
        dst.execute(
            "SELECT label,deleted FROM capture_subjects WHERE id='new'"
        ).fetchone()
    ) == (3, 0)
    dst.close()


def test_registry_writer_is_an_independent_filtered_transaction(source, tmp_path):
    from posetrak.db.db import create_registry

    dst = create_registry(tmp_path / "registry.db")
    version = dst.execute("PRAGMA user_version").fetchone()[0]
    counts = execute_plan(dst, plan(source), registry=True)
    assert "sync_configs" not in {c.table for c in counts}
    assert dst.execute("SELECT COUNT(*) FROM camera_instances").fetchone()[0] == 3
    assert (
        not dst.in_transaction
        and not dst.execute("PRAGMA foreign_key_check").fetchall()
    )
    assert dst.execute("PRAGMA user_version").fetchone()[0] == version
    dst.close()


def test_unsupported_source_schema_cannot_pass_a_destinationless_dry_run(source):
    with sqlite3.connect(source.path) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        conn.execute(f"PRAGMA user_version={version + 1}")
        with pytest.raises(TransferError) as caught:
            prepare_policy_transfer(
                conn, AnchorSpec(trial_ids=["trial"]), ExportScope.FULL
            )
        assert caught.value.code == "schema_mismatch"
