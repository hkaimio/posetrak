# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Wand manifest storage, explicit selection and portable closure on disposable databases."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sqlite3
import numpy as np
import pytest
from posetrak.db.db import SESSION_SCHEMA_VERSION, create_session, open_session
from posetrak.db.wand_analysis import (
    store_wand_candidate,
    load_wand_analysis,
    select_ready_timing,
    select_wand_candidate,
    selected_wand_config_id,
    delete_wand_analysis,
)
from posetrak.db.transfer_plan import build_plan, RootSelection, TransferError
from posetrak.db.transfer_writer import execute_plan
from .wand_fixture import make_bundle


def insert(conn, table, **values):
    conn.execute(
        f"INSERT INTO {table} ({','.join(values)}) VALUES ({','.join('?' for _ in values)})",
        tuple(values.values()),
    )


def seed(session, candidate, request, result, args):
    capture = candidate["capture_id"]
    first = next(iter(args["sources"].values()))
    model = first["camera_model"]
    mode = first["mode_id"]
    cal = model["id"]
    insert(
        session,
        "camera_models",
        id="model",
        manufacturer="fixture",
        model_name="pinhole",
    )
    insert(
        session,
        "camera_modes",
        id=mode,
        camera_model_id="model",
        width_px=model["width"],
        height_px=model["height"],
        nominal_fps=float(__import__("fractions").Fraction(str(first["mode"]["fps"]))),
        capture_settings=json.dumps(first["mode"]),
    )
    K = np.asarray(model["K"], dtype="<f8")
    dist = np.asarray(model["distortion"], dtype="<f8").reshape(-1)
    insert(
        session,
        "intrinsics_calibrations",
        id=cal,
        camera_mode_id=mode,
        calibrated_at="fixture",
        fx=K[0, 0],
        fy=K[1, 1],
        cx=K[0, 2],
        cy=K[1, 2],
        matrix_original=K.tobytes(),
        dist_coeffs=dist.tobytes(),
        image_width=model["width"],
        image_height=model["height"],
    )
    insert(session, "mocap_sessions", id="session", recorded_at="fixture")
    insert(session, "captures", id=capture, session_id="session", capture_number=1)
    for video, outcome in zip(request["videos"], result["videos"]):
        src = args["sources"][video["video_id"]]
        insert(
            session,
            "camera_instances",
            id=video["camera_id"],
            camera_model_id="model",
            label=video["camera_id"],
        )
        insert(
            session,
            "session_cameras",
            session_id="session",
            camera_instance_id=video["camera_id"],
        )
        insert(
            session,
            "capture_videos",
            id=video["video_id"],
            shot_id=capture,
            camera_instance_id=video["camera_id"],
            file_path=video["path"],
            first_video_frame=0,
            last_video_frame=outcome["native_frame_count"] - 1,
            actual_fps=float(__import__("fractions").Fraction(str(src["mode"]["fps"]))),
            camera_mode_id=mode,
            intrinsics_calibration_id=cal,
            sha256=src["sha256"],
        )
    session.commit()


def write_bundle(root, candidate, request, result, args):
    root.mkdir()
    for name, value in [
        ("request", request),
        ("result", result),
        ("candidate", candidate),
        ("sources", args["sources"]),
    ]:
        (root / (name + ".json")).write_text(json.dumps(value), encoding="utf-8")
    for i, v in enumerate(result["videos"]):
        folder = root / f"video-{i:03d}"
        folder.mkdir()
        vid = v["video_id"]
        np.savez_compressed(folder / "index.npz", **args["indexes"][vid])
        np.savez_compressed(folder / "evidence.npz", **args["evidence"][vid])
        np.savez_compressed(folder / "traces.npz", fixture=np.zeros(1))
    if "clock_validation" in args:
        import hashlib
        proof=deepcopy(args["clock_validation"])
        hashes={v["video_id"]:hashlib.sha256((root/f"video-{i:03d}/traces.npz").read_bytes()).hexdigest() for i,v in enumerate(result["videos"])}
        proof["manifest"]["trace_file_sha256"]=hashes
        (root/"clock-validation.json").write_text(json.dumps(proof["manifest"]),encoding="utf-8")
        for i,v in enumerate(result["videos"]):np.savez_compressed(root/f"video-{i:03d}/clock-validation-evidence.npz",**proof["evidence"][v["video_id"]])


@pytest.fixture
def stored_fixture(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    c, q, r, args = make_bundle(media)
    bundle = tmp_path / "bundle"
    write_bundle(bundle, c, q, r, args)
    conn = create_session(tmp_path / "session.db")
    seed(conn, c, q, r, args)
    try:
        yield conn, bundle, c, q, r, args
    finally:
        conn.close()


def test_store_load_and_explicit_selection_preserve_original(stored_fixture):
    conn, bundle, c, q, r, args = stored_fixture
    before = deepcopy(c)
    config = store_wand_candidate(conn, "capture", bundle)
    assert selected_wand_config_id(conn, "capture") is None
    loaded = load_wand_analysis(conn, config)
    assert loaded["config"].clock().document == c["time_map"] and c == before
    assert loaded["qualification"]["status"] == "ready"
    assert select_wand_candidate(conn, "capture", config, bundle) == config
    second = store_wand_candidate(conn, "capture", bundle, reuse=False)
    assert second != config and selected_wand_config_id(conn, "capture") == config


@pytest.mark.parametrize(
    "change",
    ["source", "mode", "calibration", "membership", "artifact", "qualification"],
)
def test_failed_group_selection_preserves_previous(stored_fixture, change):
    conn, bundle, c, q, r, args = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(
        conn, "capture", config, bundle, accept_unknown_uncertainty=True
    )
    target = store_wand_candidate(conn, "capture", bundle)
    if change == "source":
        Path(q["videos"][-1]["path"]).write_bytes(b"changed")
    elif change == "mode":
        conn.execute("UPDATE camera_modes SET capture_settings='{}' WHERE id='mode'")
    elif change == "calibration":
        conn.execute("UPDATE intrinsics_calibrations SET fx=fx+1, matrix_original=NULL")
    elif change == "membership":
        conn.execute(
            "UPDATE capture_videos SET last_video_frame=last_video_frame+1 WHERE id='v2'"
        )
    elif change == "artifact":
        with (bundle / "video-002/traces.npz").open("ab") as f:
            f.write(b"changed")
    else:
        conn.execute(
            "UPDATE sync_wand_analyses SET qualification_sha256=? WHERE sync_config_id=?",
            ("0" * 64, target),
        )
    with pytest.raises(ValueError):
        select_wand_candidate(
            conn, "capture", target, bundle, accept_unknown_uncertainty=True
        )
    assert selected_wand_config_id(conn, "capture") == config


def test_a_bundle_is_qualified_once_but_read_and_checked_every_time(stored_fixture, monkeypatch):
    from posetrak.db import wand_analysis

    _, bundle, *_ = stored_fixture
    monkeypatch.setattr(wand_analysis, "_QUALIFIED", type(wand_analysis._QUALIFIED)())
    qualify, calls = wand_analysis.qualify_wand_candidate, []
    monkeypatch.setattr(wand_analysis, "qualify_wand_candidate", lambda *a, **k: calls.append(1) or qualify(*a, **k))
    first = wand_analysis.read_wand_bundle(bundle)
    expected = deepcopy(first)
    first[1]["status"] = first[0]["request"]["videos"] = "changed by a caller"
    assert wand_analysis.read_wand_bundle(bundle) == expected and len(calls) == 1
    path = bundle / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["videos"][0]["native_frame_count"] += 1
    path.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError):
        wand_analysis.read_wand_bundle(bundle)
    assert len(calls) == 2
    with pytest.raises(ValueError):  # a refusal is not remembered as a result
        wand_analysis.read_wand_bundle(bundle)
    assert len(calls) == 3


def test_failed_import_rolls_back_normalized_rows(stored_fixture):
    conn, bundle, *_ = stored_fixture
    conn.execute(
        "CREATE TRIGGER refuse_wand_manifest BEFORE INSERT ON sync_wand_analyses BEGIN SELECT RAISE(ABORT,'fixture failure'); END"
    )
    before = list(conn.iterdump())
    with pytest.raises(sqlite3.IntegrityError):
        store_wand_candidate(conn, "capture", bundle)
    assert list(conn.iterdump()) == before


def test_attention_candidate_is_retained_but_never_selected(stored_fixture, tmp_path):
    conn, _, *_ = stored_fixture
    media = tmp_path / "other-media"
    media.mkdir()
    c, q, r, args = make_bundle(media, contradictory=True)
    # Same immutable source bytes/IDs, separately retained contradictory analysis.
    bundle = tmp_path / "attention"
    write_bundle(bundle, c, q, r, args)
    config = store_wand_candidate(conn, "capture", bundle)
    assert (
        load_wand_analysis(conn, config)["qualification"]["status"] == "needs-attention"
    )
    with pytest.raises(ValueError, match="not ready"):
        select_wand_candidate(
            conn, "capture", config, bundle, accept_unknown_uncertainty=True
        )
    assert selected_wand_config_id(conn, "capture") is None


def test_export_import_load_and_selection_with_relocated_artifacts(
    stored_fixture, tmp_path
):
    conn, bundle, c, q, r, args = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(
        conn, "capture", config, bundle, accept_unknown_uncertainty=True
    )
    conn.commit()
    plan = build_plan(conn, (RootSelection("captures", ("capture",)),), scope="full")
    destination = create_session(tmp_path / "export.db")
    try:
        execute_plan(destination, plan)
        assert (
            load_wand_analysis(destination, config)["config"].clock().document
            == c["time_map"]
        )
        assert selected_wand_config_id(destination, "capture") is None
        copied = tmp_path / "relocated-bundle"
        shutil.copytree(bundle, copied)
        select_wand_candidate(
            destination, "capture", config, copied, accept_unknown_uncertainty=True
        )
        for table in ["sync_wand_analyses"]:
            assert list(conn.execute("SELECT * FROM " + table)) == list(
                destination.execute("SELECT * FROM " + table)
            )
        assert not destination.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        destination.close()


@pytest.mark.parametrize("table", ["sync_wand_analyses"])
def test_qualification_dependencies_cannot_be_skipped(stored_fixture, table):
    conn, bundle, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(
        conn, "capture", config, bundle, accept_unknown_uncertainty=True
    )
    with pytest.raises(TransferError, match="Cannot skip"):
        build_plan(
            conn,
            (RootSelection("captures", ("capture",)),),
            scope="full",
            skip_tables={table},
        )


def test_cleanup_preserves_other_configs_and_external_evidence(stored_fixture):
    conn, bundle, *_ = stored_fixture
    first = store_wand_candidate(conn, "capture", bundle)
    second = store_wand_candidate(conn, "capture", bundle, reuse=False)
    select_wand_candidate(
        conn, "capture", second, bundle, accept_unknown_uncertainty=True
    )
    delete_wand_analysis(conn, first)
    assert (
        load_wand_analysis(conn, second)["qualification"]["status"] == "ready"
        and (bundle / "candidate.json").exists()
    )
    with pytest.raises(ValueError, match="clearing"):
        delete_wand_analysis(conn, second)
    delete_wand_analysis(conn, second, clear_selection=True)
    assert selected_wand_config_id(conn, "capture") is None
    assert not conn.execute("SELECT 1 FROM sync_wand_analyses").fetchone()
    assert not conn.execute("PRAGMA foreign_key_check").fetchall()


def test_migration_installs_only_metadata_without_rewriting_policy(
    stored_fixture, tmp_path
):
    from posetrak.db.db import _migrate_session_v77_to_v78

    conn, bundle, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    before = load_wand_analysis(conn, config)["config"].clock().document
    conn.execute("DROP TABLE capture_sync_selections")
    conn.execute("DROP TABLE sync_wand_analyses")
    conn.execute("PRAGMA user_version=77")
    conn.commit()
    _migrate_session_v77_to_v78(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 78
    assert not conn.execute("SELECT 1 FROM sync_wand_analyses").fetchone()
    from posetrak.db.sync_repository import SyncConfigRepository

    assert SyncConfigRepository(conn).load_policy(config).clock().document == before


def test_public_export_import_preserves_qualified_selection(stored_fixture, tmp_path):
    from posetrak.db.trial_export import (
        export_trials,
        import_trials,
        AnchorSpec,
        ExportScope,
    )

    conn, bundle, c, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(
        conn, "capture", config, bundle, accept_unknown_uncertainty=True
    )
    conn.commit()
    exported = create_session(tmp_path / "public-export.db")
    imported = create_session(tmp_path / "public-import.db")
    try:
        assert export_trials(
            conn, exported, AnchorSpec(capture_ids=["capture"]), scope=ExportScope.FULL
        ).success
        assert import_trials(
            exported, imported, anchor=AnchorSpec(capture_ids=["capture"])
        ).success
        assert selected_wand_config_id(imported, "capture") is None
        assert (
            load_wand_analysis(imported, config)["config"].clock().document
            == c["time_map"]
        )
    finally:
        exported.close()
        imported.close()


def test_stored_load_and_transfer_do_not_need_original_media(stored_fixture, tmp_path):
    conn, bundle, c, q, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    for v in q["videos"]:
        Path(v["path"]).unlink()
    assert load_wand_analysis(conn, config)["config"].clock().document == c["time_map"]
    plan = build_plan(conn, (RootSelection("captures", ("capture",)),), scope="full")
    dst = create_session(tmp_path / "no-media.db")
    try:
        execute_plan(dst, plan)
        assert load_wand_analysis(dst, config)["qualification"]["status"] == "ready"
    finally:
        dst.close()
    with pytest.raises(FileNotFoundError):
        select_wand_candidate(
            conn, "capture", config, bundle, accept_unknown_uncertainty=True
        )
    assert selected_wand_config_id(conn, "capture") is None


def test_migration_failure_is_atomic_and_requires_transaction_ownership(
    stored_fixture, monkeypatch
):
    import posetrak.db.db as db

    conn, *_ = stored_fixture
    conn.execute("DROP TABLE capture_sync_selections")
    conn.execute("DROP TABLE sync_wand_analyses")
    conn.execute("PRAGMA user_version=77")
    conn.commit()
    conn.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('pending','capture')")
    with pytest.raises(RuntimeError, match="ownership"):
        db._migrate_session_v77_to_v78(conn)
    conn.rollback()
    original = db._set_schema_version

    def fail(*args):
        raise RuntimeError("injected migration failure")

    monkeypatch.setattr(db, "_set_schema_version", fail)
    with pytest.raises(RuntimeError, match="injected"):
        db._migrate_session_v77_to_v78(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 77
    assert not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name='sync_wand_analyses'"
    ).fetchone()
    monkeypatch.setattr(db, "_set_schema_version", original)


def test_referenced_configuration_cannot_be_cleaned(stored_fixture):
    conn, bundle, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    conn.execute(
        "INSERT INTO pose_observation_sequences(id,shot_id,sync_config_id,time_start_s,time_end_s) VALUES ('consumer','capture',?,0,10)",
        (config,),
    )
    before = list(conn.iterdump())
    with pytest.raises(ValueError, match="consumers"):
        delete_wand_analysis(conn, config, clear_selection=True)
    assert list(conn.iterdump()) == before


def test_public_open_upgrades_manifest_storage_without_legacy_selection(
    stored_fixture, tmp_path
):
    from posetrak.db.db import open_session

    conn, bundle, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    conn.execute("DROP TABLE capture_sync_selections")
    conn.execute("DROP TABLE sync_wand_analyses")
    conn.execute("DROP TABLE wand_extrinsic_candidates")
    conn.execute("PRAGMA user_version=77")
    conn.commit()
    reopened = open_session(tmp_path / "session.db")
    try:
        assert reopened.execute("PRAGMA user_version").fetchone()[0] == SESSION_SCHEMA_VERSION
        assert reopened.execute("SELECT count(*) FROM trial_sync_config_pointers").fetchone()[0] == 0
        assert selected_wand_config_id(reopened, "capture") is None
        assert reopened.execute(
            "SELECT 1 FROM sync_configs WHERE id=?", (config,)
        ).fetchone()
    finally:
        reopened.close()


@pytest.mark.parametrize("change", ["rate", "lens"])
def test_incompatible_native_mode_is_refused_before_storage(stored_fixture, change):
    conn, bundle, c, q, r, args = stored_fixture
    if change == "rate":
        conn.execute("UPDATE camera_modes SET nominal_fps=25")
    else:
        value = json.loads((bundle / "sources.json").read_text())
        for source in value.values():
            source["mode"]["lens"] = "linear"
        from posetrak.sync.from_wand_analysis import compile_wand_candidate

        args["sources"] = value
        updated = compile_wand_candidate(q, r, **args, capture_id="capture")
        (bundle / "candidate.json").write_text(json.dumps(updated))
        (bundle / "sources.json").write_text(json.dumps(value))
    before = list(conn.iterdump())
    with pytest.raises(ValueError):
        store_wand_candidate(conn, "capture", bundle)
    assert list(conn.iterdump()) == before


def test_stored_frame_queries_match_native_repository(stored_fixture, tmp_path):
    import os, subprocess

    binary = os.environ.get("POSETRAK_WAND_STORED_QUERY")
    if not binary:
        pytest.skip("Set POSETRAK_WAND_STORED_QUERY to the stored-query executable")
    conn, bundle, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    conn.commit()
    clock = load_wand_analysis(conn, config)["config"].clock()
    requests = []
    expected = []
    for vid, video in clock.document["videos"].items():
        for ordinal in range(len(video["ledger"]["frames"])):
            address = clock.address(vid, ordinal)
            requests.append(dict(address=address.to_dict()))
            expected.append(clock.time_for_frame(address).to_dict())
    result = subprocess.run(
        [binary, str(tmp_path / "session.db"), config],
        input=json.dumps(requests),
        text=True,
        capture_output=True,
        check=True,
    )
    actual = json.loads(result.stdout)
    assert len(actual) == len(expected)

    def same(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, float):
            return abs(a - b) <= 1e-12
        return a == b

    assert same(expected, actual)


def test_transfer_never_activates_source_selection(stored_fixture, tmp_path):
    conn, bundle, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(
        conn, "capture", config, bundle, accept_unknown_uncertainty=True
    )
    plan = build_plan(conn, (RootSelection("captures", ("capture",)),), scope="full")
    assert "capture_sync_selections" not in {table.table for table in plan.tables}
    destination = create_session(tmp_path / "unselected-import.db")
    try:
        execute_plan(destination, plan)
        assert selected_wand_config_id(destination, "capture") is None
        assert (
            load_wand_analysis(destination, config)["qualification"]["status"]
            == "ready"
        )
        select_wand_candidate(
            destination, "capture", config, bundle, accept_unknown_uncertainty=True
        )
        assert selected_wand_config_id(destination, "capture") == config
    finally:
        destination.close()

def test_trial_sync_pointer_history_and_transfer(stored_fixture, tmp_path):
    from posetrak.db.trial_sync import (
        set_trial_effective_config, trial_config_history, trial_effective_config,
    )
    from posetrak.db.time_maps import import_time_map

    conn, bundle, *_ = stored_fixture
    parent = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(conn, "capture", parent, bundle, accept_unknown_uncertainty=True)
    conn.execute("INSERT INTO trials(id,capture_id) VALUES ('trial','capture')")
    assert trial_effective_config(conn, "trial") is None
    set_trial_effective_config(conn, "trial", parent, "initial")
    assert trial_effective_config(conn, "trial") == parent
    parent_doc = load_wand_analysis(conn, parent)["config"].clock().document
    parent_doc["provenance"]["parent_sync_config_id"] = parent
    child = import_time_map(conn, "capture", parent_doc, verify_sources=False)
    conn.execute(
        "INSERT INTO sync_configs(id,shot_id) VALUES ('unrelated','capture')"
    )
    with pytest.raises(ValueError, match="descend"):
        set_trial_effective_config(conn, "trial", "unrelated")
    with pytest.raises(ValueError, match="belong"):
        set_trial_effective_config(conn, "trial", "unknown")

    conn.execute("CREATE TRIGGER reject_pointer BEFORE UPDATE ON trial_sync_config_pointers "
                 "BEGIN SELECT RAISE(ABORT, 'pointer rejected'); END")
    with pytest.raises(sqlite3.IntegrityError, match="pointer rejected"):
        set_trial_effective_config(conn, "trial", child)
    assert trial_effective_config(conn, "trial") == parent
    assert len(trial_config_history(conn, "trial")) == 1
    conn.execute("DROP TRIGGER reject_pointer")

    set_trial_effective_config(conn, "trial", child, "refined")
    assert trial_effective_config(conn, "trial") == child
    assert [row[2] for row in trial_config_history(conn, "trial")] == [parent, child]
    with pytest.raises(ValueError, match="has consumers"):
        delete_wand_analysis(conn, parent, clear_selection=True)
    plan = build_plan(conn, (RootSelection("trials", ("trial",)),), scope="full")
    destination = create_session(tmp_path / "trial-import.db")
    try:
        execute_plan(destination, plan)
        assert trial_effective_config(destination, "trial") is None
        assert [row[2] for row in trial_config_history(destination, "trial")] == [parent, child]
    finally:
        destination.close()

def test_older_qualification_summary_is_read_and_never_rewritten(stored_fixture):
    from posetrak.sync.from_analysis import fingerprint

    conn, bundle, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    stored = load_wand_analysis(conn, config)["qualification"]
    camera = next(iter(stored["cameras"].values()))
    camera["tested_limits"] = [{"evidence": "held_out_observed_tier_max_v1"}]
    stored["id"] = fingerprint({key: value for key, value in stored.items() if key != "id"})
    raw = json.dumps(stored)
    conn.execute("UPDATE sync_wand_analyses SET qualification_json=?,qualification_sha256=? "
                 "WHERE sync_config_id=?", (raw, fingerprint(stored), config))
    assert load_wand_analysis(conn, config)["qualification"] == stored
    select_wand_candidate(conn, "capture", config, bundle, accept_unknown_uncertainty=True)
    assert conn.execute("SELECT qualification_json FROM sync_wand_analyses WHERE sync_config_id=?",
                        (config,)).fetchone()[0] == raw

def test_trial_sync_commands_write_and_show_history(stored_fixture):
    from click.testing import CliRunner
    from posetrak.cli.main import main

    conn, bundle, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(conn, "capture", config, bundle, accept_unknown_uncertainty=True)
    conn.execute("INSERT INTO trials(id,capture_id) VALUES ('trial','capture')")
    conn.commit()
    database = conn.execute("PRAGMA database_list").fetchone()[2]
    runner = CliRunner()
    args = ["--session", database, "trial", "sync"]
    result = runner.invoke(main, args + ["show", "trial"])
    assert result.exit_code == 0, result.output
    assert "No effective sync configuration" in result.output
    result = runner.invoke(main, args + ["set", "trial", config, "--reason", "operator"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(main, args + ["show", "trial"])
    assert result.exit_code == 0 and config in result.output, result.output
    result = runner.invoke(main, args + ["history", "trial"])
    assert result.exit_code == 0 and config in result.output and "operator" in result.output

def test_refinement_range_uses_selected_parent_and_native_ordinals(stored_fixture):
    from posetrak.analysis.wand_refinement import refinement_input

    conn, bundle, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    with pytest.raises(ValueError, match="selected capture"):
        refinement_input(conn, "capture", config, 0, 1)
    select_wand_candidate(conn, "capture", config, bundle, accept_unknown_uncertainty=True)
    with pytest.raises(ValueError, match="belong"):
        refinement_input(conn, "other", config, 0, 1)
    parent = load_wand_analysis(conn, config)["config"].clock()
    video_id = next(iter(parent.videos))
    video = parent.videos[video_id]
    timed = [(r.ordinal, parent.time_for_frame(parent.address(video_id, r.ordinal)).time_s)
             for r in video.ledger.frames]
    timed = [(ordinal, stamp) for ordinal, stamp in timed if stamp is not None]
    first, start = timed[2]
    end, stop = timed[6]
    _, ranges = refinement_input(conn, "capture", config, start, stop)
    assert [(r.first_frame, r.end_frame) for r in ranges[video_id]] == [(first, end)]
    with pytest.raises(ValueError, match="outside"):
        refinement_input(conn, "capture", config, -1e6, 1e6)

def test_refinement_overlay_keeps_parent_clock_and_inherits_outside_range(stored_fixture, tmp_path):
    import os
    import subprocess
    from posetrak.analysis.wand_refinement import NativeRange, build_refinement_overlay
    from posetrak.db.time_maps import _apply_refinement, import_time_map, load_time_map
    from posetrak.db.trial_sync import set_trial_effective_config, trial_effective_config
    from posetrak.sync.time_map import TimeMap

    conn, bundle, *_ = stored_fixture
    parent_id = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(conn, "capture", parent_id, bundle, accept_unknown_uncertainty=True)
    parent = load_time_map(conn, parent_id)
    before = parent.document
    vid, base = next(
        (vid, v) for vid, v in before["videos"].items()
        if any(i["support_kind"] != "observed" for i in v["intervals"])
    )
    source = next(i for i in base["intervals"] if i["support_kind"] != "observed")
    first, end = source["first_frame"], source["first_frame"] + 1
    domain = next(m["pts_segment"] for m in base["models"] if m["id"] == source["model_id"])
    replacement = dict(first_frame=first, end_frame=end, model_id=source["model_id"],
                       evidence="optical_fine", support_kind="observed")
    scratch = {"videos": {vid: {**deepcopy(base), "intervals": [replacement]}},
               "provenance": before["provenance"]}
    measurement = _apply_refinement(deepcopy(before), scratch)
    from posetrak.sync.identity import frame_ledger_id
    ledger = measurement["videos"][vid]["ledger"]
    ledger["decoder"] += "-alternate"
    ledger["id"] = frame_ledger_id(ledger)
    ranges = {vid: (NativeRange(domain, first, end),)}
    directory = tmp_path / "measured" / "video-000"
    directory.mkdir(parents=True)
    prefix = f"domain{domain}_"
    np.savez_compressed(directory / "evidence.npz", **{
        prefix + "ordinals": np.array([first]),
        prefix + "support_code": np.array([1]),
        prefix + "phase_residual_ms": np.array([[0.1]]),
        prefix + "reliable": np.array([[True]]),
    })
    result = {"videos": [{"video_id": vid, "domains": [{"pts_segment": domain}]}]}
    shifted = deepcopy(measurement)
    for model in shifted["videos"][vid]["models"]:
        model["offset_s"] += .002
    with pytest.raises(ValueError, match="disagrees with parent"):
        build_refinement_overlay(parent, TimeMap(shifted), ranges, parent_id, result, directory.parent)
    overlay, counts = build_refinement_overlay(
        parent, TimeMap(measurement), ranges, parent_id, result, directory.parent,
    )
    assert counts[vid]["after"]["observed"] == 1
    assert overlay["videos"][vid]["ledger"] == base["ledger"]
    child = import_time_map(conn, "capture", overlay, verify_sources=False)
    assert conn.execute("SELECT count(*) FROM sync_time_intervals WHERE sync_config_id=?",
                        (child,)).fetchone()[0] == 1
    assert load_time_map(conn, parent_id).document == before
    conn.execute("INSERT INTO trials(id,capture_id) VALUES ('trial','capture')")
    set_trial_effective_config(conn, "trial", child)
    assert trial_effective_config(conn, "trial") == child
    with pytest.raises(ValueError, match="dependent refinement"):
        delete_wand_analysis(conn, parent_id, clear_selection=True)
    conn.commit()
    clock = load_time_map(conn, child)
    queries = [clock.address(vid, i) for i in range(len(base["ledger"]["frames"]))]
    values = [clock.time_for_frame(a).to_dict() for a in queries]
    for i, value in enumerate(values):
        old = parent.time_for_frame(parent.address(vid, i)).to_dict()
        assert value["time_s"] == old["time_s"]
        if i == first:
            assert value["support_kind"] == "observed"
        else:
            assert value == old
    plan = build_plan(conn, (RootSelection("sync_configs", (child,)),), scope="full")
    destination = create_session(tmp_path / "portable-child.db")
    try:
        execute_plan(destination, plan)
        assert load_time_map(destination, child).document == clock.document
        assert trial_effective_config(destination, "trial") is None
    finally:
        destination.close()
    binary = os.environ.get("POSETRAK_WAND_STORED_QUERY")
    if binary:
        database = conn.execute("PRAGMA database_list").fetchone()[2]
        native = subprocess.run(
            [binary, database, child], input=json.dumps([dict(address=a.to_dict()) for a in queries]),
            text=True, capture_output=True,
        )
        assert native.returncode == 0, native.stderr
        assert json.loads(native.stdout) == values



@pytest.mark.parametrize("field,expected", [
    ("pts", r"frames\[1\]\.pts"),
    ("source_sha256", "source_sha256"),
    ("transform_id", "transform_id"),
    ("id", "measurement.id"),
    ("translations", "translations"),
])
def test_refinement_refuses_changed_ledger_identity(field, expected):
    from copy import deepcopy
    from posetrak.analysis.wand_refinement import _require_equivalent_ledgers
    from posetrak.sync.identity import frame_ledger_id
    from posetrak.sync.time_map import make_ledger

    first = make_ledger("source", [
        {"ordinal": i, "pts": i, "time_base": "1/120", "pts_segment": 0}
        for i in range(3)
    ], decoder="original")
    second = deepcopy(first)
    if field == "pts":
        second["frames"][1]["pts"] = 30
    elif field == "translations":
        second[field] = [{"id": "different-space"}]
    else:
        second[field] = "changed"
    if field != "id":
        second["id"] = frame_ledger_id(second)
    with pytest.raises(ValueError, match=expected):
        _require_equivalent_ledgers(first, second, "video")


def test_refinement_publishes_one_configuration_and_nothing_when_cancelled(stored_fixture, tmp_path, monkeypatch):
    from click.testing import CliRunner
    from posetrak.cli.main import main
    from posetrak.db.trial_sync import trial_effective_config
    from posetrak.analysis import wand_capture, wand_refinement
    from posetrak.db import wand_analysis
    from posetrak.db.sync_repository import SyncConfigRepository
    from .test_solution_listing import overlay_document

    conn, bundle, c, q, r, args = stored_fixture
    parent_id = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(conn, "capture", parent_id, bundle, accept_unknown_uncertainty=True)
    conn.commit()
    clock = SyncConfigRepository(conn).load_policy(parent_id).clock()
    times = [clock.time_for_frame(clock.address(vid, row.ordinal)).time_s
             for vid, video in clock.videos.items() for row in video.ledger.frames]
    times = [t for t in times if t is not None]
    document = clock.document
    overlay = overlay_document(conn, parent_id)
    handed_on = []
    # The native analysis and the overlay gate are tested separately.
    monkeypatch.setattr(wand_capture, "analyze_reusable_wand_capture",
                        lambda request, **options: handed_on.append(options["cancelled"]))
    monkeypatch.setattr(wand_analysis, "read_wand_bundle",
                        lambda path: ({"candidate": {"time_map": document}, "result": {}}, None, {}))
    monkeypatch.setattr(wand_refinement, "build_refinement_overlay",
                        lambda *a: (deepcopy(overlay), {}))

    def run(cancelled):
        return wand_refinement.refine(
            conn, "capture", parent_id, min(times), max(times), request=q,
            sources=args["sources"], output=tmp_path / "refined", workers=1,
            resource_cap=None, cancelled=cancelled)

    def tables():
        return {name: conn.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
                for name in ("sync_configs", "sync_map_policies", "sync_time_intervals",
                             "sync_clock_models", "sync_map_videos")}

    before = tables()
    cancel = lambda: True
    with pytest.raises(InterruptedError, match="nothing was published"):
        run(cancel)
    assert handed_on == [cancel]
    assert not conn.in_transaction and tables() == before

    run(lambda: False)
    assert tables()["sync_configs"] == before["sync_configs"] + 1

    # the command, by the capture's number and by a trial, which it can also switch to the result
    (tmp_path / "request.json").write_text(json.dumps(q), encoding="utf-8")
    (tmp_path / "sources.json").write_text(json.dumps(args["sources"]), encoding="utf-8")
    conn.execute("INSERT INTO trials(id,capture_id,time_start_s,time_end_s) VALUES ('trial','capture',?,?)",
                 (min(times), max(times)))
    conn.commit()
    command = ["--session", conn.execute("PRAGMA database_list").fetchone()[2], "sync", "refine",
               "--parent", parent_id[:8], "--request", str(tmp_path / "request.json"),
               "--sources", str(tmp_path / "sources.json"), "--output", str(tmp_path / "refined")]
    for number, where in enumerate((["--capture", "1", "--start", str(min(times)), "--end", str(max(times))],
                                    ["--trial", "trial", "--set-effective"]), 2):
        result = CliRunner().invoke(main, command + where)
        assert result.exit_code == 0, result.output
        assert tables()["sync_configs"] == before["sync_configs"] + number
    assert trial_effective_config(conn, "trial") == json.loads(result.output.splitlines()[-1])["sync_config_id"]


def test_a_changed_lens_refuses_admission_but_not_a_carried_result(stored_fixture):
    conn, bundle, *_ = stored_fixture
    conn.execute("UPDATE intrinsics_calibrations SET fx = fx + 1, matrix_original = NULL")
    with pytest.raises(ValueError, match="intrinsics differ"):
        store_wand_candidate(conn, "capture", bundle)
    key = store_wand_candidate(conn, "capture", bundle, carried=dict(bundle="timing/x/", state="ready", selected=False))
    manifest = load_wand_analysis(conn, key)["manifest"]
    assert len(manifest["carried"]["lens_notes"]) == 3
    assert manifest["carried"]["lens_notes"][0].startswith("camera0: analysed with lens calibration")


def test_only_a_ready_result_is_selected_by_itself_and_only_when_none_is(stored_fixture, tmp_path):
    conn, bundle, *_ = stored_fixture
    media = tmp_path / "attention-media"
    media.mkdir()
    attention = tmp_path / "attention"
    write_bundle(attention, *make_bundle(media, contradictory=True))
    doubtful = store_wand_candidate(conn, "capture", attention)
    assert not select_ready_timing(conn, "capture", doubtful, attention, selected_by="daemon")
    assert selected_wand_config_id(conn, "capture") is None
    ready = store_wand_candidate(conn, "capture", bundle)
    conn.execute("INSERT INTO capture_sync_selections(capture_id,sync_config_id) VALUES ('capture',?)", (doubtful,))
    assert not select_ready_timing(conn, "capture", ready, bundle, selected_by="import")
    assert selected_wand_config_id(conn, "capture") == doubtful
    conn.execute("DELETE FROM capture_sync_selections")
    assert select_ready_timing(conn, "capture", ready, bundle, selected_by="daemon")
    chosen = "SELECT sync_config_id, selected_by FROM capture_sync_selections"
    assert [tuple(r) for r in conn.execute(chosen)] == [(ready, "daemon")]
    select_wand_candidate(conn, "capture", ready, bundle)  # a person confirms it: theirs from now on
    assert [tuple(r) for r in conn.execute(chosen)] == [(ready, "manual")]


def test_a_refused_check_leaves_the_capture_without_a_selection(stored_fixture):
    conn, bundle, _, q, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    Path(q["videos"][0]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError):
        select_ready_timing(conn, "capture", config, bundle, selected_by="daemon")
    assert selected_wand_config_id(conn, "capture") is None


def test_migration_marks_existing_selections_as_a_persons(tmp_path):
    path = tmp_path / "old.db"
    conn = create_session(path)
    conn.execute("ALTER TABLE capture_sync_selections DROP COLUMN selected_by")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("INSERT INTO capture_sync_selections VALUES ('c', 's')")
    conn.execute("PRAGMA user_version = 106")
    conn.commit()
    conn.close()
    conn = open_session(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SESSION_SCHEMA_VERSION
    assert conn.execute("SELECT selected_by FROM capture_sync_selections").fetchone()[0] == "manual"
