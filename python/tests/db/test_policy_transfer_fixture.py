# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Database-only transfer oracle and current-plan failure characterization.

The public export refusal remains mandatory. Private copy-plan calls below are
test-only probes of why that refusal cannot yet be removed, not an export API.
"""

import json
import os
from pathlib import Path
import sqlite3
import subprocess

import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db.db import create_session
from posetrak.db.trial_export import (
    AnchorSpec,
    ExportScope,
    _execute_plan,
    _resolve_plan,
    export_trials,
    import_trials,
)
from .transfer_fixture import (
    POLICY_TABLES,
    assert_dependencies_equal,
    assert_tracker_equal,
    clone_database,
    make_fixture,
    native_snapshot,
    run_tracker,
    validate_policy,
)


@pytest.fixture
def source(tmp_path):
    return make_fixture(tmp_path / "source.db")


@pytest.fixture
def binaries():
    reader, tracker = (
        os.environ.get("POSETRAK_TRANSFER_READER"),
        os.environ.get("POSETRAK_TRACKER"),
    )
    if not reader or not tracker:
        pytest.fail(
            "Set POSETRAK_TRANSFER_READER and POSETRAK_TRACKER to the built test reader and CLI"
        )
    assert Path(reader).is_file() and Path(tracker).is_file()
    return Path(reader), Path(tracker)


def test_fixture_has_no_media_or_cache_and_a_valid_policy(source):
    with sqlite3.connect(source.path) as c:
        assert not c.execute("PRAGMA foreign_key_check").fetchall()
        assert c.execute("SELECT COUNT(*) FROM camera_instances").fetchone()[0] == 3
        assert (
            c.execute("SELECT COUNT(*) FROM sync_index_translations").fetchone()[0] == 1
        )
        assert not c.execute("SELECT COUNT(*) FROM frame_cache_entries").fetchone()[0]
        assert all(
            not Path(r[0]).exists()
            for r in c.execute("SELECT file_path FROM capture_videos")
        )
        policy = validate_policy(c, source.config_id)
        assert policy.clock().document == source.document
        assert all(
            v["models"][0]["uncertainty"]["covariance"] is None
            for v in policy.clock().document["videos"].values()
        )


def test_database_backup_control_proves_native_and_tracker_comparison(
    source, tmp_path, binaries
):
    reader, tracker = binaries
    destination = tmp_path / "control.db"
    clone_database(source.path, destination)
    with sqlite3.connect(source.path) as a, sqlite3.connect(destination) as b:
        assert_dependencies_equal(a, b)
    first = native_snapshot(reader, source.path, source.config_id)
    second = native_snapshot(reader, destination, source.config_id)
    assert first == second
    for report in first["reports"].values():
        assert (
            report["input"] == 75 and report["kept"] == 62 and not report["truncated"]
        )
        assert sorted(r[3] for r in report["counts"]) == [3, 5, 5]
        assert {r[2] for r in report["counts"]} == {"clock_reset"}
        assert len(report["samples"]) == 13
    assert {row["camera_id"] for row in first["labelled"]} == {0, 1, 2}
    assert any(row["force_inlier"] for row in first["labelled"])
    for key in ("labelled", "dots", "keypoints", "choice_rows"):
        assert len(first[key]) == 186
    for report in first["reports"].values():
        for sample in report["samples"]:
            e = sample["estimate"]
            if e.get("uncertainty"):
                assert e["uncertainty"]["evaluated_clock_variance_s2"] is None
    assert first["policy"] == source.document
    assert len(first["frame_estimates"]) == 62
    for video, producer, estimate in first["frame_estimates"]:
        canonical = dict(source.producer_frames[video])[producer]
        assert estimate["time_s"] == canonical / 100
        assert estimate["uncertainty"]["evaluated_clock_variance_s2"] is None
    actual_frames = {(r["camera_id"], r["frame_idx"]) for r in first["labelled"]}
    expected_frames = {
        (i, producer)
        for i in range(3)
        for producer, canonical in source.producer_frames[f"video{i}"]
        if canonical < 10 or canonical >= 15
    }
    assert actual_frames == expected_frames
    a = run_tracker(tracker, source.path, tmp_path / "source-run")
    b = run_tracker(tracker, destination, tmp_path / "control-run")
    assert_tracker_equal(a, b)
    # The oracle must reject changed payloads and states; equality is not a no-op.
    import copy

    changed = copy.deepcopy(b)
    row = list(changed["results"][0])
    state = list(row[9])
    state[0] += 0.01
    row[9] = tuple(state)
    changed["results"][0] = tuple(row)
    with pytest.raises(AssertionError):
        assert_tracker_equal(a, changed)


def test_current_import_plan_reports_success_but_omits_required_inputs(
    source, tmp_path
):
    with sqlite3.connect(source.path) as src:
        src.row_factory = sqlite3.Row
        dst = create_session(tmp_path / "partial.db")
        result = import_trials(src, dst, anchor=AnchorSpec(trial_ids=["trial"]))
        assert result.success
        for table in POLICY_TABLES + ("pose_sequence_keypoints", "capture_persons"):
            assert src.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] > 0
            assert dst.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, (
                table
            )
        with pytest.raises(ValueError, match="policy data"):
            validate_policy(dst, source.config_id)
        assert dst.execute("PRAGMA foreign_key_check").fetchall()
        with pytest.raises(AssertionError, match="missing or conflicting dependency"):
            assert_dependencies_equal(src, dst)
        dst.close()


DELETIONS = [
    ("header-only", POLICY_TABLES, "policy data"),
    ("ledger", ("sync_frame_ledgers",), "canonical frame ledger"),
    ("translation", ("sync_index_translations",), "qualified frame translation"),
    (
        "registration",
        ("sync_observation_spaces",),
        "Missing verified sequence/video binding",
    ),
    ("manifest", ("pose_sequence_keypoints",), None),
    ("intrinsics", ("intrinsics_calibrations",), None),
    ("extrinsics", ("extrinsic_entries",), None),
]


@pytest.mark.parametrize(
    "case,tables,message", DELETIONS, ids=[r[0] for r in DELETIONS]
)
def test_each_missing_dependency_is_detected(source, tmp_path, case, tables, message):
    path = tmp_path / (case + ".db")
    clone_database(source.path, path)
    with sqlite3.connect(source.path) as src, sqlite3.connect(path) as dst:
        for table in reversed(tables):
            dst.execute(f"DELETE FROM {table}")
        dst.commit()
        with pytest.raises(AssertionError, match=tables[0]):
            # Isolate each missing dependency from the rest of the complete fixture.
            assert_dependencies_equal(src, dst)
        if message:
            with pytest.raises(ValueError, match=message):
                validate_policy(dst, source.config_id)


@pytest.mark.parametrize(
    "case,tables,message", DELETIONS, ids=[r[0] for r in DELETIONS]
)
def test_native_snapshot_exposes_dependency_loss(
    source, tmp_path, binaries, case, tables, message
):
    reader, tracker = binaries
    path = tmp_path / (case + ".db")
    clone_database(source.path, path)
    with sqlite3.connect(path) as dst:
        for table in reversed(tables):
            dst.execute(f"DELETE FROM {table}")
        dst.commit()
    probe = subprocess.run(
        [str(reader), str(path), source.config_id],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if case in {"manifest", "intrinsics"}:
        # These readers are permissive: lost bindings or zero intrinsics are caught by the oracle.
        assert probe.returncode == 0, probe.stderr
        actual = json.loads(probe.stdout)
        expected = native_snapshot(reader, source.path, source.config_id)
        assert actual != expected
        if case == "manifest":
            assert not actual["labelled"] and not actual["choice_binding"]
        else:
            assert actual["cameras"] != expected["cameras"]
        with sqlite3.connect(source.path) as a, sqlite3.connect(path) as b:
            with pytest.raises(AssertionError, match=tables[0]):
                assert_dependencies_equal(a, b)
        return
    assert probe.returncode != 0, f"native admitted missing {case}"
    assert probe.stderr
    result = subprocess.run(
        [
            str(tracker),
            "track",
            "--session-db",
            str(path),
            "--sequence",
            "seq",
            "--skeleton",
            "skeleton",
            "--tracker-config",
            "tracker",
            "--output-dir",
            str(tmp_path / "failed-run"),
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode != 0
    # Failure cannot masquerade as a successful rerun copied from provenance.
    with sqlite3.connect(path) as c:
        assert c.execute("SELECT COUNT(*) FROM tracking_results").fetchone()[0] == 0


@pytest.mark.parametrize(
    "table",
    POLICY_TABLES
    + ("pose_sequence_keypoints", "intrinsics_calibrations", "extrinsic_entries"),
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_required_skips_cannot_bypass_public_refusal_and_current_plan_is_incomplete(
    source, tmp_path, table, dry_run
):
    with sqlite3.connect(source.path) as src:
        src.row_factory = sqlite3.Row
        dst = create_session(tmp_path / "destination.db")
        before = tuple(dst.iterdump())
        with pytest.raises(
            ValueError, match="Trial export refuses policy configuration"
        ):
            export_trials(
                src,
                dst,
                AnchorSpec(trial_ids=["trial"]),
                scope=ExportScope.FULL,
                skip_tables={table},
                dry_run=dry_run,
            )
        assert tuple(dst.iterdump()) == before
        # Probe the copy plan without removing or monkeypatching the public refusal.
        plan = _resolve_plan(src, AnchorSpec(trial_ids=["trial"]), ExportScope.FULL)
        dst.execute("PRAGMA foreign_keys=OFF")
        results = _execute_plan(
            src, dst, plan, ExportScope.FULL, False, {table}, dry_run, None
        )
        assert all(not r.error for r in results)
        assert table not in {r.table for r in results}
        if dry_run:
            assert tuple(dst.iterdump()) == before
        else:
            assert dst.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
            with pytest.raises(
                AssertionError, match="missing or conflicting dependency"
            ):
                assert_dependencies_equal(src, dst)
        dst.close()


@pytest.mark.parametrize("table", ["intrinsics_calibrations", "sync_frame_ledgers"])
def test_conflicting_immutable_id_is_silently_kept_by_current_copy_plan(
    source, tmp_path, table
):
    path = tmp_path / "conflict.db"
    clone_database(source.path, path)
    with sqlite3.connect(source.path) as src, sqlite3.connect(path) as dst:
        src.row_factory = sqlite3.Row
        if table == "intrinsics_calibrations":
            dst.execute(
                "UPDATE intrinsics_calibrations SET fx=123 WHERE id='intrinsics'"
            )
        else:
            dst.execute("UPDATE sync_frame_ledgers SET payload_json='{}'")
        dst.commit()
        before = tuple(dst.iterdump())
        result = import_trials(src, dst, anchor=AnchorSpec(trial_ids=["trial"]))
        assert result.success
        assert tuple(dst.iterdump()) == before
        with pytest.raises(AssertionError, match=table):
            assert_dependencies_equal(src, dst)


@pytest.mark.parametrize(
    "dry_run,existing", [(False, False), (True, False), (False, True), (True, True)]
)
def test_cli_refusal_preserves_existing_destination_and_cleans_new_output(
    source, tmp_path, dry_run, existing
):
    output = tmp_path / "output.db"
    if existing:
        output.write_bytes(b"preexisting destination must survive")
    before = output.read_bytes() if existing else None
    args = [
        "--session",
        str(source.path),
        "export",
        str(output),
        "--trial",
        "trial",
        "--scope",
        "full",
    ]
    if dry_run:
        args.append("--dry-run")
    result = CliRunner().invoke(main, args)
    assert result.exit_code != 0
    assert (
        "Output already exists"
        if existing and not dry_run
        else "Trial export refuses policy configuration"
    ) in result.output
    if existing:
        assert output.read_bytes() == before
    else:
        assert not output.exists()


class PolicyExportPending(Exception):
    """Only the exact public policy refusal permits this expected failure."""


@pytest.mark.xfail(
    strict=True, raises=PolicyExportPending, reason="Policy export remains refused"
)
def test_public_transfer_round_trip_requires_complete_closure(
    source, tmp_path, binaries
):
    reader, tracker = binaries
    exported = tmp_path / "exported.db"
    imported = tmp_path / "imported.db"
    with sqlite3.connect(source.path) as src:
        src.row_factory = sqlite3.Row
        dst = create_session(exported)
        try:
            result = export_trials(
                src, dst, AnchorSpec(trial_ids=["trial"]), scope=ExportScope.FULL
            )
        except ValueError as error:
            expected = (
                f"Trial export refuses policy configuration {source.config_id}: "
                "complete policy-table transfer is not supported"
            )
            assert str(error) == expected
            raise PolicyExportPending(str(error)) from error
        finally:
            dst.close()
        assert result.success
    with sqlite3.connect(source.path) as a, sqlite3.connect(exported) as b:
        assert_dependencies_equal(a, b)
        validate_policy(b, source.config_id)
    expected = native_snapshot(reader, source.path, source.config_id)
    assert native_snapshot(reader, exported, source.config_id) == expected
    source_result = run_tracker(tracker, source.path, tmp_path / "source-output")
    assert_tracker_equal(
        source_result, run_tracker(tracker, exported, tmp_path / "exported-output")
    )
    with sqlite3.connect(exported) as src:
        src.row_factory = sqlite3.Row
        dst = create_session(imported)
        result = import_trials(src, dst, anchor=AnchorSpec(trial_ids=["trial"]))
        assert result.success
        assert_dependencies_equal(src, dst)
        validate_policy(dst, source.config_id)
        assert not dst.execute("PRAGMA foreign_key_check").fetchall()
        dst.close()
    assert native_snapshot(reader, imported, source.config_id) == expected
    assert_tracker_equal(
        source_result, run_tracker(tracker, imported, tmp_path / "imported-output")
    )
