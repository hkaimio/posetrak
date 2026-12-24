# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Offline admission, safe defaults, unchanged reruns and transactional failures."""

import json
import sys
import pytest
from click.testing import CliRunner
from posetrak.cli.main import main
from posetrak.analysis import wand_demonstrator as service
from posetrak.db.db import create_session
from posetrak.db.wand_analysis import selected_wand_config_id, store_wand_candidate
from .wand_fixture import decoder, make_bundle, make_interval_bundle
from .test_wand_analysis import seed, write_bundle


@pytest.fixture
def data(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    c, q, r, a = make_interval_bundle(media)
    bundle = tmp_path / "bundle"
    write_bundle(bundle, c, q, r, a)
    live = tmp_path / "live.db"
    conn = create_session(live)
    seed(conn, c, q, r, a)
    conn.close()
    scratch = tmp_path / "scratch.db"
    service.copy_session(live, scratch)
    return scratch, bundle, c, q, r, a


def test_reuse_acknowledgements_and_stale_bindings(data, tmp_path, monkeypatch):
    db, bundle, c, q, r, a = data
    monkeypatch.setitem(sys.modules, "sync_device", None)
    monkeypatch.setitem(sys.modules, "sync_device.wand_decoder", None)
    with service.connect(db) as conn:
        first = service.analyze(conn, "capture", output=tmp_path / "out", bundle=bundle)
        key = first["sync_config_id"]
        assert first["qualification"]["status"] == "partial"
        assert first["uncertainty"]["covariance"] is None
        assert selected_wand_config_id(conn, "capture") is None
        for flags in (
            {},
            {"accept_unknown_uncertainty": True},
            {"accept_excluded_intervals": True},
        ):
            with pytest.raises(ValueError):
                service.select(conn, "capture", key, bundle, **flags)
        receipt = service.select(
            conn,
            "capture",
            key,
            bundle,
            accept_unknown_uncertainty=True,
            accept_excluded_intervals=True,
        )
        assert receipt["excluded_intervals"] == first["excluded_intervals"]
        before = conn.execute("SELECT * FROM sync_wand_analyses").fetchall()
        second = service.analyze(
            conn, "capture", output=tmp_path / "out", bundle=bundle
        )
        third = service.analyze(
            conn, "capture", output=tmp_path / "new-out", bundle=bundle
        )
        assert second["reused"] and third["reused"]
        assert second["sync_config_id"] == third["sync_config_id"] == key
        assert conn.execute("SELECT * FROM sync_wand_analyses").fetchall() == before
        assert selected_wand_config_id(conn, "capture") == key
        conn.execute("UPDATE camera_modes SET width_px=99")
        with pytest.raises(service.StaleInputs):
            service.analyze(conn, "capture", output=tmp_path / "out", bundle=bundle)
        assert selected_wand_config_id(conn, "capture") == key


def test_analyze_needs_a_database_and_writes_the_given_session(data, tmp_path):
    db, bundle, *_ = data
    runner = CliRunner()
    for session in ([], ["--session", str(tmp_path / "none.db")]):
        refused = runner.invoke(main, [*session, "sync", "analyze", "--capture", "capture"])
        assert refused.exit_code == 2 and "session DB" in refused.output
    assert not (tmp_path / "none.db").exists()
    result = runner.invoke(
        main,
        [
            "--session",
            str(tmp_path / "live.db"),
            "sync",
            "analyze",
            "--capture",
            "capture",
            "--bundle",
            str(bundle),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    with service.connect(tmp_path / "live.db", readonly=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sync_wand_analyses").fetchone()[0] == 1
    with pytest.raises(ValueError):
        service.copy_session(db, db)


def test_stale_source_exit_and_artifact_change(data, tmp_path):
    db, bundle, c, q, r, a = data
    runner = CliRunner()
    command = [
        "--json",
        "--session",
        str(db),
        "sync",
        "analyze",
        "--capture",
        "capture",
        "--bundle",
        str(bundle),
        "--output",
        str(tmp_path / "out"),
    ]
    assert runner.invoke(main, command).exit_code == 0
    (bundle / "extra.txt").write_text("changed")
    result = runner.invoke(main, command)
    assert result.exit_code == 3
    with service.connect(db) as conn:
        assert (
            conn.execute("SELECT count(*) FROM sync_wand_analyses").fetchone()[0] == 1
        )


def test_failure_and_cancel_never_store(data, tmp_path, monkeypatch):
    db, bundle, c, q, r, a = data
    monkeypatch.setattr(service, "_decoder_required", lambda: None)
    import posetrak.analysis.wand_capture as capture

    def fail(*args, **kwargs):
        raise RuntimeError("one camera failed")

    monkeypatch.setattr(capture, "analyze_reusable_wand_capture", fail)
    with service.connect(db) as conn:
        with pytest.raises(RuntimeError, match="one camera"):
            service.analyze(
                conn,
                "capture",
                request=q,
                sources=a["sources"],
                output=tmp_path / "failed",
            )
        with pytest.raises(InterruptedError):
            service.analyze(
                conn,
                "capture",
                bundle=bundle,
                output=tmp_path / "cancel",
                cancelled=lambda: True,
            )
        assert (
            conn.execute("SELECT count(*) FROM sync_wand_analyses").fetchone()[0] == 0
        )
        assert selected_wand_config_id(conn, "capture") is None


def test_output_failure_rolls_back(data, tmp_path, monkeypatch):
    db, bundle, *_ = data
    original = service.write_json

    def fail(path, value):
        if Path(path).name == "summary.json":
            raise OSError("full disk")
        original(path, value)

    from pathlib import Path

    monkeypatch.setattr(service, "write_json", fail)
    with service.connect(db) as conn:
        with pytest.raises(OSError):
            service.analyze(conn, "capture", bundle=bundle, output=tmp_path / "out")
        assert (
            conn.execute("SELECT count(*) FROM sync_wand_analyses").fetchone()[0] == 0
        )


def test_missing_decoder_actionable_and_no_module_import(data, tmp_path, monkeypatch):
    db, bundle, c, q, r, a = data
    monkeypatch.setitem(sys.modules, "sync_device", None)
    monkeypatch.setitem(sys.modules, "sync_device.wand_decoder", None)
    with service.connect(db) as conn:
        with pytest.raises(RuntimeError, match="pip install"):
            service.analyze(
                conn,
                "capture",
                request=q,
                sources=a["sources"],
                output=tmp_path / "out",
            )
        assert (
            conn.execute("SELECT count(*) FROM sync_wand_analyses").fetchone()[0] == 0
        )


def test_native_inputs_reused_across_output_paths(data, tmp_path, monkeypatch):
    import shutil
    import posetrak.analysis.wand_capture as capture

    db, bundle, c, q, r, a = data
    monkeypatch.setattr(service, "_decoder_required", lambda: None)
    monkeypatch.setattr(service, "_validation", lambda src, dst, cancelled: shutil.copytree(src, dst))
    calls = []
    monkeypatch.setattr(capture, "analyze_reusable_wand_capture", decoder(bundle, calls))
    with service.connect(db) as conn:
        first = service.analyze(
            conn, "capture", request=q, sources=a["sources"], output=tmp_path / "one"
        )
        second = service.analyze(
            conn, "capture", request=q, sources=a["sources"], output=tmp_path / "two"
        )
        assert first["sync_config_id"] == second["sync_config_id"]
        assert second["reused"] and sorted(calls) == ["v0", "v1", "v2"]
        assert (
            conn.execute("SELECT count(*) FROM sync_wand_analyses").fetchone()[0] == 1
        )


@pytest.mark.parametrize("change", ["source", "intrinsics", "mode"])
def test_changed_inputs_are_stale_and_keep_selection(data, tmp_path, change):
    from pathlib import Path
    import numpy as np

    db, bundle, c, q, r, a = data
    with service.connect(db) as conn:
        value = service.analyze(conn, "capture", bundle=bundle, output=tmp_path / "out")
        key = value["sync_config_id"]
        service.select(
            conn,
            "capture",
            key,
            bundle,
            accept_unknown_uncertainty=True,
            accept_excluded_intervals=True,
        )
        original = conn.execute("SELECT * FROM sync_wand_analyses").fetchall()
        if change == "source":
            path = Path(q["videos"][0]["path"])
            path.write_bytes(path.read_bytes() + b"changed")
        elif change == "intrinsics":
            raw = conn.execute(
                "SELECT matrix_original FROM intrinsics_calibrations"
            ).fetchone()[0]
            K = np.frombuffer(raw, dtype="<f8").copy()
            K[0] += 1
            conn.execute(
                "UPDATE intrinsics_calibrations SET matrix_original=?", (K.tobytes(),)
            )
        else:
            conn.execute("UPDATE camera_modes SET nominal_fps=24")
        with pytest.raises(service.StaleInputs):
            service.analyze(conn, "capture", bundle=bundle, output=tmp_path / "out")
        assert selected_wand_config_id(conn, "capture") == key
        assert conn.execute("SELECT * FROM sync_wand_analyses").fetchall() == original


# An old-format record stays skipped even when it also fails other checks.
@pytest.mark.parametrize("damage", ["old-format", "old-format-damaged", "integrity"])
def test_unreadable_earlier_analysis_is_settled_before_decoding(
    data, tmp_path, monkeypatch, damage
):
    import shutil
    import posetrak.analysis.wand_capture as capture

    db, bundle, c, q, r, a = data
    monkeypatch.setattr(service, "_decoder_required", lambda: None)
    monkeypatch.setattr(service, "_validation", lambda src, dst, cancelled: shutil.copytree(src, dst))
    events = []

    def native(*args, **kwargs):
        events.append(dict(stage="decoder called"))
        decoder(bundle)(*args, **kwargs)

    monkeypatch.setattr(capture, "analyze_reusable_wand_capture", native)

    def run(conn, name):
        return service.analyze(
            conn,
            "capture",
            request=q,
            sources=a["sources"],
            output=tmp_path / name,
            progress=events.append,
        )

    with service.connect(db) as conn:
        earlier = run(conn, "earlier")["sync_config_id"]
        if damage != "integrity":
            conn.execute("UPDATE sync_configs SET format='policy-time-map-v1'")
        if damage != "old-format":
            conn.execute("UPDATE sync_wand_analyses SET manifest_sha256='damaged'")
        events.clear()
        if damage == "integrity":
            with pytest.raises(service.StaleInputs, match="identity mismatch"):
                run(conn, "new")
            assert [e["stage"] for e in events] == ["authenticate"]
            assert not (tmp_path / "new").exists()
            return
        result = run(conn, "new")
        stages = [e["stage"] for e in events]
        # The cameras timed before are still good; only the old capture timing is not.
        assert stages.index("skipped_analysis") < stages.index("decode") and "decoder called" not in stages
        assert not result["reused"] and result["sync_config_id"] != earlier
        [note] = result["skipped_analyses"]
        assert note["sync_config_id"] == earlier
        assert "'policy-time-map-v1'; expected policy-time-map-v2" in note["reason"]
        assert f"Earlier analysis {earlier} not compared" in service.render_summary(result)
        # The readable result is still reused, with the old record still present.
        again = run(conn, "again")
        assert again["reused"] and again["sync_config_id"] == result["sync_config_id"]


def _wand(db, *args):
    return CliRunner().invoke(main, ["--session", str(db), "sync", *map(str, args)])


def test_select_by_capture_number_finds_the_stored_timing_and_its_bundle(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    c, q, r, a = make_bundle(media)
    bundle = tmp_path / "bundle"
    write_bundle(bundle, c, q, r, a)
    db = tmp_path / "session.db"
    conn = create_session(db)
    seed(conn, c, q, r, a)
    conn.close()
    options = ["--capture", 1]
    none = _wand(db, "select", *options)
    assert none.exit_code == 1 and "no stored timing" in none.output
    untimed = _wand(db, "show", *options).output
    assert "Not timed: No ingestion analysis recorded" in untimed
    assert "What to do: Time it here: posetrak --session DB sync analyze --capture capture" in untimed

    with service.connect(db) as conn:
        key = store_wand_candidate(conn, "capture", bundle, carried=dict(path=str(bundle)))
    listed = _wand(db, "show", *options)
    assert "1 stored timing" in listed.output and "not_analyzed" not in listed.output
    assert f"{key[:8]}  Wand sync 1: Ready · 3 of 3 cameras (analysed on the capture computer)" in listed.output
    selected = _wand(db, "select", *options)
    assert selected.exit_code == 0, selected.output
    assert "Ready · 3 of 3 cameras, selected" in _wand(db, "show", *options).output
    record = json.loads(CliRunner().invoke(
        main, ["--json", "--session", str(db), "sync", "show", *map(str, options)]).output)
    assert (record["state"], record["outcome"], record["timings"][0]["selected"]) == ("stored", "ready", True)

    with service.connect(db) as conn:
        second = store_wand_candidate(conn, "capture", bundle, reuse=False)
    several = _wand(db, "select", *options)
    assert several.exit_code == 1 and "--sync-config" in several.output
    assert key[:8] in several.output and second[:8] in several.output
    moved = _wand(db, "select", *options, "--sync-config", second[:8])
    assert moved.exit_code == 1 and "give its folder with --bundle" in moved.output  # none was recorded for it


def test_select_of_a_result_with_notes_names_the_acknowledgements(data, tmp_path):
    db, bundle, *_ = data
    with service.connect(db) as conn:
        service.analyze(conn, "capture", output=tmp_path / "out", bundle=bundle)
    options = ["--capture", "1"]
    refused = _wand(db, "select", *options, "--accept-unknown-uncertainty")
    assert refused.exit_code == 1 and "Ready, see notes" in refused.output
    assert "--accept-excluded-intervals" in refused.output
    accepted = _wand(db, "select", *options, "--accept-unknown-uncertainty", "--accept-excluded-intervals")
    assert accepted.exit_code == 0, accepted.output
