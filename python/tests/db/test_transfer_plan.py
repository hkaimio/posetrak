# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Owned, complete and write-free policy transfer plans."""

from dataclasses import FrozenInstanceError
import sqlite3

import pytest

from posetrak.db.db import create_session
from posetrak.db.trial_export import AnchorSpec, ExportScope, prepare_policy_transfer
from posetrak.db.transfer_plan import (
    RootSelection,
    TransferError,
    build_plan,
    validate_destination,
)
from .transfer_fixture import (
    INPUT_TABLES,
    POLICY_TABLES,
    clone_database,
    dependency_inventory,
    make_fixture,
)


@pytest.fixture
def source(tmp_path):
    return make_fixture(tmp_path / "source.db")


def test_plan_contains_exact_fixture_dependencies_without_writes(source):
    with sqlite3.connect(source.path) as conn:
        before = tuple(conn.iterdump())
        plan = prepare_policy_transfer(
            conn, AnchorSpec(trial_ids=["trial"]), ExportScope.FULL
        )
        expected = dependency_inventory(conn)
        actual = {b.table: b.rows for b in plan.tables}
        for table in INPUT_TABLES:
            assert actual.get(table, ()) == expected[table], table
        assert plan.config_ids == (source.config_id,)
        assert plan.sequence_ids == ("seq",)
        assert tuple(conn.iterdump()) == before and not conn.in_transaction
        with pytest.raises(FrozenInstanceError):
            plan.capture_ids = ()


def test_fixed_point_reaches_capture_children_from_one_run(source):
    with sqlite3.connect(source.path) as conn:
        plan = build_plan(
            conn, (RootSelection("tracking_runs", ("fixture-run",)),), "full"
        )
        tables = {b.table for b in plan.tables}
        assert set(POLICY_TABLES) <= tables
        assert {
            "trials",
            "pose_sequence_keypoints",
            "capture_subjects",
            "intrinsics_calibrations",
        } <= tables


@pytest.mark.parametrize(
    "table",
    POLICY_TABLES
    + ("pose_sequence_keypoints", "intrinsics_calibrations", "extrinsic_entries"),
)
def test_plan_refuses_required_skips_without_changing_source(source, table):
    with sqlite3.connect(source.path) as conn:
        before = tuple(conn.iterdump())
        with pytest.raises(TransferError) as caught:
            prepare_policy_transfer(
                conn,
                AnchorSpec(trial_ids=["trial"]),
                ExportScope.FULL,
                skip_tables={table},
            )
        assert caught.value.code == "incomplete_skip" and caught.value.table == table
        assert tuple(conn.iterdump()) == before and not conn.in_transaction


@pytest.mark.parametrize(
    "table",
    (
        "sync_map_policies",
        "sync_frame_ledgers",
        "sync_index_translations",
        "sync_observation_spaces",
        "pose_sequence_keypoints",
        "intrinsics_calibrations",
        "extrinsic_entries",
    ),
)
def test_missing_source_dependency_is_a_typed_refusal(source, table):
    with sqlite3.connect(source.path) as conn:
        conn.execute(f"DELETE FROM {table}")
        conn.commit()
        before = tuple(conn.iterdump())
        with pytest.raises(TransferError):
            prepare_policy_transfer(
                conn, AnchorSpec(trial_ids=["trial"]), ExportScope.FULL
            )
        assert tuple(conn.iterdump()) == before


@pytest.mark.parametrize("table", ("intrinsics_calibrations", "sync_frame_ledgers"))
def test_destination_conflicts_refuse_before_mutation(source, tmp_path, table):
    path = tmp_path / "destination.db"
    clone_database(source.path, path)
    with sqlite3.connect(source.path) as src, sqlite3.connect(path) as dst:
        plan = prepare_policy_transfer(
            src, AnchorSpec(trial_ids=["trial"]), ExportScope.FULL
        )
        if table == "intrinsics_calibrations":
            dst.execute("UPDATE intrinsics_calibrations SET fx=123")
        else:
            dst.execute("UPDATE sync_frame_ledgers SET payload_json='{}'")
        dst.commit()
        before = tuple(dst.iterdump())
        with pytest.raises(TransferError) as caught:
            validate_destination(dst, plan)
        assert caught.value.code == "identity_conflict" and caught.value.table == table
        assert tuple(dst.iterdump()) == before and not dst.in_transaction


def test_schema_version_mismatch_is_not_reinterpreted(source, tmp_path):
    with sqlite3.connect(source.path) as src:
        plan = prepare_policy_transfer(
            src, AnchorSpec(trial_ids=["trial"]), ExportScope.FULL
        )
    dst = create_session(tmp_path / "destination.db")
    dst.execute(f"PRAGMA user_version={plan.schema_version + 1}")
    with pytest.raises(TransferError) as caught:
        validate_destination(dst, plan)
    assert caught.value.code == "schema_mismatch"
    dst.close()
