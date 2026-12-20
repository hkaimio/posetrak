# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""A camera mode's stored readout: storage, migration, keeping a fit and its use by a static target."""

import json

import pytest
from click.testing import CliRunner

from posetrak.analysis import wand_demonstrator
from posetrak.analysis.reusable_wand import decoder_reads_static
from posetrak.cli.main import main
from posetrak.db.db import (
    _copy_rows_if_missing,
    create_registry,
    create_session,
    open_registry,
    open_session,
)
from posetrak.db.mode_readouts import (
    USER,
    WAND_ANALYSIS,
    fitted_readouts,
    mode_readout,
    set_mode_readout,
)
from posetrak.db.wand_analysis import list_wand_videos, store_wand_candidate
from tests.db.test_wand_analysis import stored_fixture  # noqa: F401 -- fixture

_TARGET = {"id": "wand-1", "dictionary": "DICT_4X4_1000", "markers": [{}], "banks": [{}]}
_STATIC = dict(_TARGET, static=True)


def test_set_and_read_a_mode_readout(stored_fixture):  # noqa: F811
    conn, *_ = stored_fixture
    assert mode_readout(conn, "mode") is None and mode_readout(conn, None) is None

    set_mode_readout(conn, "mode", 7.6)
    stored = mode_readout(conn, "mode")
    assert (stored.readout_ms, stored.source, stored.sync_config_id) == (7.6, USER, None)
    assert stored.describe() == "7.60 ms, entered by hand"
    set_mode_readout(conn, "mode", 7.36, WAND_ANALYSIS, "7e7ab656-config")
    assert mode_readout(conn, "mode").describe() == "7.36 ms, kept from wand analysis 7e7ab656"

    with pytest.raises(ValueError, match="outside"):
        set_mode_readout(conn, "mode", 12.5)
    with pytest.raises(ValueError, match="names its analysis"):
        set_mode_readout(conn, "mode", 7.0, WAND_ANALYSIS)
    with pytest.raises(ValueError, match="Unknown camera mode"):
        set_mode_readout(conn, "no-such-mode", 7.0)


def test_older_databases_gain_the_table(tmp_path):
    for create, open_, version in ((create_registry, open_registry, 29),
                                   (create_session, open_session, 103)):
        path = tmp_path / f"{version}.db"
        conn = create(path)
        conn.execute("DROP TABLE camera_mode_readouts")
        conn.execute(f"PRAGMA user_version = {version}")
        conn.commit()
        conn.close()
        conn = open_(path)
        assert conn.execute("SELECT COUNT(*) FROM camera_mode_readouts").fetchone()[0] == 0
        conn.close()


def test_a_mode_copied_into_a_session_brings_its_readout(stored_fixture, tmp_path):  # noqa: F811
    conn, *_ = stored_fixture
    other = create_session(tmp_path / "other.db")
    other.execute("PRAGMA foreign_keys = OFF")  # the mode alone, without its model
    _copy_rows_if_missing(conn, other, "camera_modes", ["mode"])
    assert mode_readout(other, "mode") is None
    set_mode_readout(conn, "mode", 7.6)

    _copy_rows_if_missing(conn, other, "camera_modes", ["mode"])  # the mode is already there
    assert mode_readout(other, "mode").readout_ms == 7.6
    set_mode_readout(conn, "mode", 8.0)
    _copy_rows_if_missing(conn, other, "camera_modes", ["mode"])
    assert mode_readout(other, "mode").readout_ms == 7.6  # the session keeps its own value
    other.close()


def test_a_static_target_takes_the_mode_readout_or_refuses_the_camera(stored_fixture):  # noqa: F811
    conn, *_ = stored_fixture
    videos = list_wand_videos(conn, "capture")
    moving, _ = wand_demonstrator.capture_inputs("capture", videos, _TARGET, {})
    assert all("readout_ms" not in v["camera_model"] for v in moving["videos"])

    assert "has no readout" in wand_demonstrator.source_problems(videos[0], static=True)[0]
    assert wand_demonstrator.source_problems(videos[0]) == []
    with pytest.raises(ValueError, match="has no readout"):
        wand_demonstrator.capture_inputs("capture", videos, _STATIC, {})

    set_mode_readout(conn, "mode", 7.6)
    videos = list_wand_videos(conn, "capture")
    request, sources = wand_demonstrator.capture_inputs("capture", videos, _STATIC, {})
    # The flag reaches only a decoder that reads it.
    assert request["target"] == (_STATIC if decoder_reads_static() else _TARGET)
    for row in request["videos"]:
        assert row["camera_model"]["readout_ms"] == 7.6
        assert row["camera_model"]["provenance"].endswith("; readout 7.60 ms, entered by hand")
        assert sources[row["video_id"]]["camera_model"] == row["camera_model"]
    # A stored readout leaves a moving target's request as it was.
    assert wand_demonstrator.capture_inputs("capture", videos, _TARGET, {}) == (
        moving, wand_demonstrator.capture_inputs("capture", videos, _TARGET, {})[1])
    with pytest.raises(ValueError, match="true or false"):
        wand_demonstrator.is_static(dict(_TARGET, static="yes"))


def test_a_moving_wand_fit_is_kept_per_mode(stored_fixture):  # noqa: F811
    conn, bundle, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)

    assert fitted_readouts(conn, config) == {"mode": (7.0, [7.0, 7.0, 7.0], None)}


def _cli(*args, registry):
    return CliRunner().invoke(main, ["--registry", str(registry), "wand", "readout", *args])


def test_readout_commands(stored_fixture, tmp_path):  # noqa: F811
    conn, bundle, *_ = stored_fixture
    config = store_wand_candidate(conn, "capture", bundle)
    conn.commit()
    registry = create_registry(tmp_path / "registry.db")
    registry.execute("PRAGMA foreign_keys = OFF")
    _copy_rows_if_missing(conn, registry, "camera_modes", ["mode"])
    registry.commit()
    registry.close()
    database = str(tmp_path / "session.db")

    shown = _cli("show", "--database", database, "--config-id", config[:8], registry=tmp_path / "r.db")
    assert shown.exit_code == 0, shown.output
    assert "mode  " in shown.output and "no readout; analysis fits 7.00, 7.00, 7.00 ms -> keeps 7.00 ms" in shown.output

    refused = _cli("set", "--database", database, "--mode", "mode", "--ms", "7.6", registry=tmp_path / "r.db")
    assert refused.exit_code == 1 and "unmarked/live" in refused.output
    result = _cli("set", "--database", database, "--allow-live", "--mode", "mode", "--ms", "7.6",
                  registry=tmp_path / "registry.db")
    assert result.exit_code == 0, result.output
    assert "7.60 ms, entered by hand (stored in the session and registry)" in result.output
    registry = open_registry(tmp_path / "registry.db")
    assert mode_readout(registry, "mode").readout_ms == 7.6
    registry.close()

    kept = _cli("keep", "--database", database, "--allow-live", "--config-id", config,
                registry=tmp_path / "missing.db")
    assert kept.exit_code == 0, kept.output
    assert f"7.00 ms, kept from wand analysis {config[:8]} (stored in the session)" in kept.output
    assert mode_readout(conn, "mode").sync_config_id == config


def test_the_cli_skips_a_camera_without_readout_loudly(stored_fixture, tmp_path, monkeypatch):  # noqa: F811
    conn, *_ = stored_fixture
    set_mode_readout(conn, "mode", 7.6)
    conn.execute("INSERT INTO camera_modes (id, camera_model_id, width_px, height_px, nominal_fps, capture_settings) "
                 "SELECT 'mode2', camera_model_id, width_px, height_px, nominal_fps, capture_settings "
                 "FROM camera_modes WHERE id='mode'")
    conn.execute("UPDATE capture_videos SET camera_mode_id='mode2' WHERE id='v1'")
    conn.commit()
    target = tmp_path / "beacon.json"
    target.write_text(json.dumps(_STATIC), encoding="utf-8")
    seen = []

    def analyze(session, capture_id, *, request, **_):
        seen.append(request)
        raise ValueError("analysis stopped by the test")

    monkeypatch.setattr(wand_demonstrator, "analyze", analyze)
    result = CliRunner().invoke(main, [
        "wand", "analyze", "--database", str(tmp_path / "session.db"), "--allow-live",
        "--capture-id", "capture", "--target", str(target)])

    assert "WARNING: no timing for this camera. Skipping" in result.output
    assert "camera mode mode2 has no readout" in result.output
    assert "uses readout 7.60 ms, entered by hand" in result.output
    assert [v["video_id"] for v in seen[0]["videos"]] == ["v0", "v2"]
