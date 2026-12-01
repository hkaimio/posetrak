# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Public policy transfer safety and staged CLI publication."""

import sqlite3

import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db.db import create_session, create_registry
from posetrak.db.trial_export import (
    AnchorSpec,
    ExportScope,
    export_trials,
    import_trials,
    prepare_policy_transfer,
)
from posetrak.db.transfer_plan import TransferError
from posetrak.db.transfer_writer import execute_plan
from .test_policy_transfer_fixture import binaries, DELETIONS
from .transfer_fixture import (
    make_fixture,
    assert_dependencies_equal,
    native_snapshot,
    run_tracker,
    assert_tracker_equal,
)


@pytest.fixture
def source(tmp_path):
    return make_fixture(tmp_path / "source.db")


@pytest.mark.parametrize(
    "case,tables,message", DELETIONS, ids=[row[0] for row in DELETIONS]
)
def test_invalid_sources_refuse_export_and_import_without_destination_changes(
    source, tmp_path, case, tables, message
):
    with sqlite3.connect(source.path) as src:
        for table in reversed(tables):
            src.execute(f"DELETE FROM {table}")
        src.commit()
        src.row_factory = sqlite3.Row
        dst = create_session(tmp_path / "destination.db")
        before = tuple(dst.iterdump())
        changes = dst.total_changes
        for dry_run in (False, True):
            for operation in ("export", "import"):
                with pytest.raises(TransferError):
                    if operation == "export":
                        export_trials(
                            src,
                            dst,
                            AnchorSpec(trial_ids=["trial"]),
                            scope=ExportScope.FULL,
                            dry_run=dry_run,
                        )
                    else:
                        import_trials(
                            src,
                            dst,
                            anchor=AnchorSpec(trial_ids=["trial"]),
                            dry_run=dry_run,
                        )
                assert tuple(dst.iterdump()) == before and dst.total_changes == changes
                assert not dst.in_transaction
        dst.close()


def test_public_dry_runs_have_the_same_logical_plan_without_writes(source, tmp_path):
    dst = create_session(tmp_path / "destination.db")
    with sqlite3.connect(source.path) as src:
        src.row_factory = sqlite3.Row
        before = tuple(dst.iterdump())
        a = export_trials(
            src,
            None,
            AnchorSpec(trial_ids=["trial"]),
            scope=ExportScope.FULL,
            dry_run=True,
        )
        b = import_trials(
            src, dst, anchor=AnchorSpec(trial_ids=["trial"]), dry_run=True
        )
        assert a.tables == b.tables
        assert tuple(dst.iterdump()) == before and not dst.in_transaction
        c = export_trials(
            src, dst, AnchorSpec(trial_ids=["trial"]), scope=ExportScope.FULL
        )
        assert c.tables == a.tables
        assert_dependencies_equal(src, dst)
    dst.close()


def test_registry_identity_conflict_is_preflighted_before_either_write(
    source, tmp_path
):
    dst = create_session(tmp_path / "destination.db")
    registry = create_registry(tmp_path / "registry.db")
    with sqlite3.connect(source.path) as src:
        src.row_factory = sqlite3.Row
        transfer = prepare_policy_transfer(
            src, AnchorSpec(trial_ids=["trial"]), ExportScope.FULL
        )
        execute_plan(registry, transfer, registry=True)
        registry.execute("UPDATE intrinsics_calibrations SET fx=123")
        registry.commit()
        a, b = tuple(dst.iterdump()), tuple(registry.iterdump())
        with pytest.raises(TransferError) as caught:
            import_trials(src, dst, registry, AnchorSpec(trial_ids=["trial"]))
        assert caught.value.code == "identity_conflict"
        assert tuple(dst.iterdump()) == a and tuple(registry.iterdump()) == b
    dst.close()
    registry.close()


def test_registry_commit_boundary_is_explicit_on_late_session_failure(source, tmp_path):
    dst = create_session(tmp_path / "destination.db")
    registry = create_registry(tmp_path / "registry.db")
    dst.execute(
        "CREATE TRIGGER fail_copy BEFORE INSERT ON sync_time_intervals BEGIN SELECT RAISE(ABORT,'session failure'); END"
    )
    dst.commit()
    before = tuple(dst.iterdump())
    with sqlite3.connect(source.path) as src:
        src.row_factory = sqlite3.Row
        with pytest.raises(TransferError) as caught:
            import_trials(src, dst, registry, AnchorSpec(trial_ids=["trial"]))
        assert caught.value.code == "registry_committed_session_failed"
        assert "Registry mirror committed independently" in str(caught.value)
        assert tuple(dst.iterdump()) == before and not dst.in_transaction
        assert (
            registry.execute("SELECT COUNT(*) FROM camera_instances").fetchone()[0] == 3
        )
        assert not registry.in_transaction
    dst.close()
    registry.close()


def test_cli_export_import_actual_native_and_tracker_gate(source, tmp_path, binaries):
    reader, tracker = binaries
    exported = tmp_path / "exported.db"
    imported = tmp_path / "imported.db"
    create_session(imported).close()
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "--session",
            str(source.path),
            "export",
            str(exported),
            "--trial",
            "trial",
            "--scope",
            "full",
        ],
    )
    assert result.exit_code == 0, result.output
    assert not list(tmp_path.glob(".exported.db.transfer-*"))
    result = runner.invoke(
        main, ["--session", str(imported), "import", str(exported), "--trial", "trial"]
    )
    assert result.exit_code == 0, result.output
    expected = native_snapshot(reader, source.path, source.config_id)
    reference = run_tracker(tracker, source.path, tmp_path / "source-results")
    for name, path in (("export", exported), ("import", imported)):
        assert native_snapshot(reader, path, source.config_id) == expected
        assert_tracker_equal(
            reference, run_tracker(tracker, path, tmp_path / (name + "-results"))
        )


def test_cli_dry_runs_preserve_existing_files_byte_for_byte(source, tmp_path):
    destination = tmp_path / "destination.db"
    registry_path = tmp_path / "registry.db"
    create_session(destination).close()
    create_registry(registry_path).close()
    before = destination.read_bytes(), registry_path.read_bytes()
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "--session",
            str(source.path),
            "export",
            str(destination),
            "--trial",
            "trial",
            "--scope",
            "full",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        main,
        [
            "--session",
            str(destination),
            "--registry",
            str(registry_path),
            "import",
            str(source.path),
            "--trial",
            "trial",
            "--sync-registry",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (destination.read_bytes(), registry_path.read_bytes()) == before


def test_publication_race_preserves_competing_output_and_cleans_staging(
    source, tmp_path, monkeypatch
):
    import os

    output = tmp_path / "output.db"

    def collide(staged, destination):
        output.write_bytes(b"another writer's output")
        raise FileExistsError("competing output")

    monkeypatch.setattr(os, "link", collide)
    result = CliRunner().invoke(
        main,
        [
            "--session",
            str(source.path),
            "export",
            str(output),
            "--trial",
            "trial",
            "--scope",
            "full",
        ],
    )
    assert result.exit_code != 0 and "competing output" in result.output
    assert output.read_bytes() == b"another writer's output"
    assert not list(tmp_path.glob(".output.db.transfer-*"))


def test_cli_late_write_failure_never_publishes_partial_output(
    source, tmp_path, monkeypatch
):
    import posetrak.db.transfer_writer as writer

    output = tmp_path / "output.db"
    original = writer._insert

    def fail(conn, batch, row):
        if batch.table == "sync_time_intervals":
            raise RuntimeError("injected late write failure")
        return original(conn, batch, row)

    monkeypatch.setattr(writer, "_insert", fail)
    result = CliRunner().invoke(
        main,
        [
            "--session",
            str(source.path),
            "export",
            str(output),
            "--trial",
            "trial",
            "--scope",
            "full",
        ],
    )
    assert result.exit_code != 0 and "rolled back" in result.output
    assert not output.exists() and not list(tmp_path.glob(".output.db.transfer-*"))


def test_scene_and_extrinsic_soft_registry_links_are_in_the_closure(source, tmp_path):
    import struct
    from .transfer_fixture import insert

    rotation = struct.pack("<9d", 1, 0, 0, 0, 1, 0, 0, 0, 1)
    translation = struct.pack("<3d", 0, 0, 0)
    with sqlite3.connect(source.path) as src:
        insert(
            src,
            "marker_body_definitions",
            id="scene-body",
            name="scene",
            yaml_content="markers: []",
            created_at="fixture",
        )
        insert(
            src,
            "camera_instances",
            id="external",
            camera_model_id="model",
            label="external",
        )
        insert(
            src,
            "extrinsic_calibrations",
            id="scene-calibration",
            session_id="session",
            calibrated_at="fixture",
        )
        src.execute(
            "INSERT INTO extrinsic_entries(extrinsic_calibration_id,camera_instance_id,R,t) VALUES (?,?,?,?)",
            ("scene-calibration", "external", rotation, translation),
        )
        insert(
            src,
            "scene_marker_bodies",
            id="scene",
            session_id="session",
            label="scene",
            marker_body_definition_id="scene-body",
            R=rotation,
            t=translation,
            source_extrinsic_calibration_id="scene-calibration",
            updated_at="fixture",
        )
        src.commit()
        src.row_factory = sqlite3.Row
        dst = create_session(tmp_path / "destination.db")
        result = export_trials(
            src, dst, AnchorSpec(trial_ids=["trial"]), scope=ExportScope.FULL
        )
        assert result.success
        assert dst.execute(
            "SELECT id FROM marker_body_definitions WHERE id='scene-body'"
        ).fetchone()
        assert dst.execute(
            "SELECT id FROM camera_instances WHERE id='external'"
        ).fetchone()
        assert dst.execute(
            "SELECT id FROM scene_marker_bodies WHERE id='scene'"
        ).fetchone()
        assert not dst.execute("PRAGMA foreign_key_check").fetchall()
        dst.close()


def _unplace_camera(path, *, observed):
    """Take one camera's position away; unless *observed*, its observations too."""
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE camera_instances SET label='side camera' WHERE id='camera2'")
        conn.execute("DELETE FROM extrinsic_entries WHERE camera_instance_id='camera2'")
        if not observed:
            conn.execute("DELETE FROM pose_observation_edits WHERE camera_instance_id='camera2'")
            conn.execute("DELETE FROM pose_observations WHERE camera_instance_id='camera2'")


@pytest.mark.parametrize("scope", list(ExportScope), ids=lambda s: s.value)
def test_camera_without_observations_needs_no_position(source, tmp_path, scope):
    _unplace_camera(source.path, observed=False)
    exported = create_session(tmp_path / "exported.db")
    imported = create_session(tmp_path / "imported.db")
    with sqlite3.connect(source.path) as src:
        src.row_factory = sqlite3.Row
        assert export_trials(src, exported, AnchorSpec(trial_ids=["trial"]), scope=scope).success
    assert import_trials(exported, imported, anchor=AnchorSpec(capture_ids=["capture"])).success
    for conn in (exported, imported):
        assert conn.execute("SELECT count(*) FROM capture_videos").fetchone()[0] == 3
        assert conn.execute("SELECT count(*) FROM extrinsic_entries").fetchone()[0] == 2
        conn.close()


@pytest.mark.parametrize("scope", list(ExportScope), ids=lambda s: s.value)
def test_observing_camera_without_position_is_refused_by_name_when_its_sequence_goes(source, tmp_path, scope):
    _unplace_camera(source.path, observed=True)
    destination = create_session(tmp_path / "destination.db")
    with sqlite3.connect(source.path) as src:
        src.row_factory = sqlite3.Row

        def export():
            return export_trials(src, destination, AnchorSpec(trial_ids=["trial"]), scope=scope)

        # These two scopes take no sequence, so no camera contributes.
        if scope in (ExportScope.CAPTURE_ONLY, ExportScope.TRIAL_ONLY):
            assert export().success
        else:
            with pytest.raises(TransferError, match="extrinsic entry for side camera"):
                export()
    destination.close()


def test_capture_and_trial_tracker_defaults_transfer_without_prior_runs(
    source, tmp_path
):
    from .transfer_fixture import insert

    with sqlite3.connect(source.path) as src:
        src.execute("DELETE FROM tracking_runs WHERE id='fixture-run'")
        insert(
            src,
            "tracker_configs",
            id="trial-tracker",
            name="trial default",
            created_at="fixture",
        )
        insert(
            src,
            "tracker_config_stages",
            tracker_config_id="trial-tracker",
            group_name="stored-group",
            process_noise_std=0.01,
        )
        src.execute("UPDATE captures SET default_tracker_config_id='tracker'")
        src.execute("UPDATE trials SET default_tracker_config_id='trial-tracker'")
        src.commit()
        src.row_factory = sqlite3.Row
        # Defaults remain dependencies even when no earlier run selected them.
        dst = create_session(tmp_path / "destination.db")
        result = export_trials(
            src, dst, AnchorSpec(trial_ids=["trial"]), scope=ExportScope.FULL
        )
        assert result.success
        assert {r[0] for r in dst.execute("SELECT id FROM tracker_configs")} == {
            "tracker",
            "trial-tracker",
        }
        assert (
            dst.execute(
                "SELECT group_name FROM tracker_config_stages WHERE tracker_config_id='trial-tracker'"
            ).fetchone()[0]
            == "stored-group"
        )
        assert not dst.execute("PRAGMA foreign_key_check").fetchall()
        with pytest.raises(TransferError) as caught:
            export_trials(
                src,
                dst,
                AnchorSpec(trial_ids=["trial"]),
                scope=ExportScope.FULL,
                skip_tables={"tracker_configs"},
            )
        assert caught.value.code == "incomplete_skip"
        dst.close()
