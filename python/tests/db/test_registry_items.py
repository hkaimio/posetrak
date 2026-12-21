# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Camera rows that move between registries: export, import, duplicate warnings and merging."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from app.setup.db_context import DBContext
from posetrak.cli.main import main
from posetrak.db import registry_items as items
from posetrak.db.capture_control import (
    ControlCredential, ControlEndpoint, get_control_endpoint, list_control_credentials, set_control_credential,
    set_control_endpoint,
)
from posetrak.db.db import (
    add_capture_video, add_session_camera, copy_camera_rows, create_camera_instance, create_camera_mode,
    create_camera_model, create_capture, create_mocap_session, create_registry, create_session, current_id,
    open_registry, resolve_id_prefix, set_capture_video_intrinsics,
)
from posetrak.db.manage_marker_body import import_marker_body_str
from posetrak.db.mode_readouts import mode_readout, set_mode_readout

K = np.array([[1500.0, 0, 960], [0, 1490.0, 540], [0, 0, 1]])
DIST = np.array([0.01, -0.02, 0.001, 0.002, 0.003])


def _lens(conn: sqlite3.Connection, lens_id: str, mode: str, *, full: bool, k: np.ndarray = K) -> str:
    """A lens calibration: the full record, or the copy a TOML file leaves of it."""
    f = 1.02 if full else 1.0  # the full record also has the undistorted image's own matrix
    with conn:
        conn.execute(
            "INSERT INTO intrinsics_calibrations (id, camera_mode_id, calibrated_at, calibration_tool, fx, fy, cx, cy, "
            "dist_coeffs, rms_error, image_width, image_height, matrix_original, undistort_mapx) "
            "VALUES (?, ?, ?, 'tool', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (lens_id, mode, "2030-01-01" if full else "2030-02-01", k[0, 0] * f, k[1, 1] * f, k[0, 2], k[1, 2],
             DIST.tobytes(), *((0.4, 1920, 1080, k.tobytes(), b"maps") if full else (None,) * 5)))
    return lens_id


class Host:
    """A computer's registry with one camera model, one mode, a lens and two cameras of its own."""

    def __init__(self, path: Path, *, model: str, serials: tuple[str | None, str | None], mode_name: str | None,
                 full_lens: bool, lens_id: str) -> None:
        self.path = path
        self.conn = create_registry(path)
        self.model = create_camera_model(self.conn, manufacturer="Maker", model_name=model)
        self.mode = create_camera_mode(self.conn, self.model, width_px=1920, height_px=1080, nominal_fps=120.0,
                                       name=mode_name, notes=None if mode_name else "linear")
        self.cams = [create_camera_instance(self.conn, self.model, label=f"cam{i}", serial_number=s)
                     for i, s in enumerate(serials)]
        self.lens = _lens(self.conn, lens_id, self.mode, full=full_lens)

    def default(self, lens: str) -> None:
        with self.conn:
            self.conn.execute("UPDATE camera_modes SET default_intrinsics_calibration_id = ?", (lens,))


@pytest.fixture
def old(tmp_path: Path) -> Host:
    host = Host(tmp_path / "old.db", model="Action 13 Black", serials=(None, None), mode_name=None,
                full_lens=True, lens_id="aaaa-full")
    host.default(host.lens)
    yield host
    host.conn.close()


@pytest.fixture
def kept(tmp_path: Path) -> Host:
    host = Host(tmp_path / "kept.db", model="ACTION-13 black", serials=("S1", "S2"), mode_name="linear",
                full_lens=False, lens_id="bbbb-copy")
    yield host
    host.conn.close()


def _snapshot(host: Host) -> dict:
    return items.export_items(host.conn)["cameras"]


def _pairs(old: Host, kept: Host, *, lens: bool = True) -> list[tuple[str, str, str]]:
    return [("camera_models", old.model, kept.model), ("camera_modes", old.mode, kept.mode),
            *(("camera_instances", o, k) for o, k in zip(old.cams, kept.cams)),
            *([("intrinsics_calibrations", kept.lens, old.lens)] if lens else [])]


def _merge(old: Host, kept: Host) -> items.MergeResult:
    result = items.merge(old.conn, _snapshot(kept), _pairs(old, kept))
    assert not result.undecided
    old.conn.commit()
    return result


def _ids(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[0] for r in conn.execute(f"SELECT id FROM {table}")}


@pytest.fixture
def session(old: Host, tmp_path: Path):
    """A session made with the old registry: a capture with a video of its first camera."""
    conn = create_session(tmp_path / "session.db")
    sid = create_mocap_session(conn)
    copy_camera_rows(conn, old.conn, sid, old.cams[0], old.mode, label="cam0")
    capture = create_capture(conn, sid)
    add_capture_video(conn, capture, old.cams[0], "a.mp4", 0, 99, 120.0)
    with conn:
        conn.execute("UPDATE capture_videos SET camera_mode_id = ?, intrinsics_calibration_id = ?",
                     (old.mode, old.lens))
    yield conn, sid, capture
    conn.close()


def test_proposed_matches_are_made_by_name_format_label_and_lens_and_are_not_confirmed(old: Host, kept: Host) -> None:
    result = items.merge(old.conn, _snapshot(kept))
    old.conn.rollback()
    assert {(m.table, m.old, m.new) for m in result.matches} == set(_pairs(old, kept))
    assert result.undecided and not any(m.confirmed for m in result.matches)
    assert _ids(old.conn, "camera_models") == {old.model}


def test_merge_keeps_the_ids_of_the_other_computer_and_the_fuller_lens(old: Host, kept: Host) -> None:
    set_mode_readout(old.conn, old.mode, 7.5)
    old.conn.commit()
    _merge(old, kept)
    assert _ids(old.conn, "camera_models") == {kept.model}
    assert _ids(old.conn, "camera_modes") == {kept.mode}
    assert _ids(old.conn, "camera_instances") == set(kept.cams)
    mode = old.conn.execute("SELECT * FROM camera_modes").fetchone()
    assert (mode["name"], mode["default_intrinsics_calibration_id"]) == ("linear", old.lens)
    lens = old.conn.execute("SELECT * FROM intrinsics_calibrations").fetchone()
    assert (lens["id"], lens["camera_mode_id"], lens["undistort_mapx"]) == (old.lens, kept.mode, b"maps")
    assert mode_readout(old.conn, kept.mode).readout_ms == 7.5
    for table, gone, stays in _pairs(old, kept):
        assert current_id(old.conn, table, gone) == stays
        assert resolve_id_prefix(old.conn, table, gone[:12]) == stays
    row = json.loads(old.conn.execute(
        "SELECT row_json FROM superseded_ids WHERE old_id = ?", (old.mode,)).fetchone()[0])
    assert row["camera_modes"][0]["notes"] == "linear"
    assert old.conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_the_copied_lens_can_be_the_one_that_is_kept(old: Host, kept: Host) -> None:
    items.merge(old.conn, _snapshot(kept), [*_pairs(old, kept, lens=False),
                                            ("intrinsics_calibrations", old.lens, kept.lens)])
    old.conn.commit()
    assert _ids(old.conn, "intrinsics_calibrations") == {kept.lens}
    assert old.conn.execute("SELECT default_intrinsics_calibration_id FROM camera_modes").fetchone()[0] == kept.lens


def test_different_lens_calibrations_both_stay(old: Host, kept: Host) -> None:
    other = _lens(old.conn, "cccc-other", old.mode, full=True, k=K * 1.01)
    _merge(old, kept)
    assert _ids(old.conn, "intrinsics_calibrations") == {old.lens, other}
    assert {r[0] for r in old.conn.execute("SELECT camera_mode_id FROM intrinsics_calibrations")} == {kept.mode}
    with pytest.raises(items.RegistryItemsError, match="different calibrations"):
        items.merge(old.conn, None, [("intrinsics_calibrations", other, old.lens)])


def test_what_has_no_match_moves_to_the_kept_model(old: Host, kept: Host) -> None:
    extra_mode = create_camera_mode(old.conn, old.model, width_px=3840, height_px=2160, nominal_fps=60.0)
    extra_cam = create_camera_instance(old.conn, old.model, label="spare")
    _merge(old, kept)
    for table, row in (("camera_modes", extra_mode), ("camera_instances", extra_cam)):
        assert old.conn.execute(f"SELECT camera_model_id FROM {table} WHERE id = ?", (row,)).fetchone()[0] == kept.model


def test_two_modes_that_fit_one_are_a_question(old: Host, kept: Host) -> None:
    wide = create_camera_mode(old.conn, old.model, width_px=1920, height_px=1080, nominal_fps=119.88, notes="wide")
    result = items.merge(old.conn, _snapshot(kept))
    old.conn.rollback()
    assert len(result.questions) == 2 and result.undecided
    result = items.merge(old.conn, _snapshot(kept), _pairs(old, kept), separate=[wide])
    assert not result.undecided and wide in _ids(old.conn, "camera_modes")
    old.conn.rollback()


def test_cameras_with_different_serial_numbers_are_never_one(old: Host, kept: Host) -> None:
    with old.conn:
        old.conn.execute("UPDATE camera_instances SET serial_number = 'S9' WHERE id = ?", (old.cams[0],))
    proposed = items.merge(old.conn, _snapshot(kept))
    old.conn.rollback()
    assert old.cams[0] not in {m.old for m in proposed.matches}
    with pytest.raises(items.RegistryItemsError, match="different serial numbers"):
        items.merge(old.conn, _snapshot(kept), _pairs(old, kept))
    assert not old.conn.in_transaction and _ids(old.conn, "camera_models") == {old.model}


def test_control_and_credentials_follow_the_camera(old: Host, kept: Host) -> None:
    for i, ssid in enumerate(("lan", "field")):
        set_control_credential(old.conn, ControlCredential(old.cams[0], ssid, "10.0.0.5", "u", f"secret{i}", "PEM"))
    set_control_endpoint(old.conn, ControlEndpoint(old.cams[0], "gopro_cohn", gopro_serial="9001"))
    result = _merge(old, kept)
    assert get_control_endpoint(old.conn, kept.cams[0]).gopro_serial == "9001"
    assert {c.ssid for c in list_control_credentials(old.conn, kept.cams[0])} == {"lan", "field"}
    dump = "\n".join(result.changes) + "".join(r[0] for r in old.conn.execute("SELECT row_json FROM superseded_ids"))
    assert "secret" not in dump


def test_a_later_merge_moves_earlier_replaced_ids_along(old: Host, kept: Host) -> None:
    _merge(old, kept)
    third = create_camera_instance(old.conn, kept.model, label="cam0b")
    items.merge(old.conn, None, [("camera_instances", kept.cams[0], third)])
    old.conn.commit()
    assert current_id(old.conn, "camera_instances", old.cams[0]) == third


def test_a_replaced_row_does_not_come_back(old: Host, kept: Host) -> None:
    before = _snapshot(old)
    _merge(old, kept)
    assert items.snapshot_warnings(old.conn, before) == []
    assert items.insert_rows(old.conn, before)[0] == []
    old.conn.execute("INSERT OR IGNORE INTO camera_models (id, model_name) VALUES (?, 'again')", (old.model,))
    assert _ids(old.conn, "camera_models") == {kept.model}


# --- an older session beside the merged registry -------------------------------------------------


def test_an_older_session_keeps_its_ids_and_finds_the_merged_rows(old: Host, kept: Host, session) -> None:
    conn, sid, capture = session
    dump = list(conn.iterdump())
    _merge(old, kept)
    assert list(conn.iterdump()) == dump

    ctx = DBContext(conn, sid, old.conn)
    assert [r["id"] for r in ctx.list_camera_instances()] == [*kept.cams, old.cams[0]]
    assert ctx.is_merged(old.cams[0]) and not ctx.is_merged(kept.cams[0])
    assert ctx.default_calibration(old.mode)["id"] == old.lens
    assert ctx.list_camera_modes("unknown") == []
    with conn:  # a session that lacks the mode asks the registry by the old model id
        conn.execute("PRAGMA defer_foreign_keys = ON")
        assert [m["id"] for m in DBContext(create_session(Path(":memory:")), sid, old.conn)
                .list_camera_modes(old.model)] == [kept.mode]
    assert set_capture_video_intrinsics(conn, old.conn, capture, old.cams[0], old.lens) == []
    assert conn.execute("SELECT camera_instance_id, camera_mode_id FROM capture_videos").fetchone()[:] == (
        old.cams[0], old.mode)


def test_a_new_lens_reaches_a_session_that_knows_the_mode_by_its_old_id(old: Host, kept: Host, session) -> None:
    conn, sid, _ = session
    _merge(old, kept)
    new = _lens(old.conn, "dddd-new", kept.mode, full=True, k=K * 1.01)
    DBContext(conn, sid, old.conn).upsert_camera_records(old.cams[0], old.mode, new)
    conn.commit()
    assert conn.execute("SELECT camera_mode_id FROM intrinsics_calibrations WHERE id = ?",
                        (new,)).fetchone()[0] == old.mode
    assert _ids(conn, "camera_instances") == {old.cams[0]}


def test_new_work_by_an_old_id_uses_the_kept_ids(old: Host, kept: Host, tmp_path: Path) -> None:
    _merge(old, kept)
    conn = create_session(tmp_path / "new.db")
    add_session_camera(conn, old.conn, create_mocap_session(conn), old.cams[1], old.mode, kept.lens)
    assert _ids(conn, "camera_instances") == {kept.cams[1]}
    assert _ids(conn, "camera_modes") == {kept.mode} and _ids(conn, "intrinsics_calibrations") == {old.lens}
    conn.close()


def test_import_from_an_older_session_follows_the_merge(old: Host, kept: Host, session, tmp_path: Path) -> None:
    conn, _, _ = session
    extra = create_camera_mode(conn, old.model, width_px=1280, height_px=720, nominal_fps=240.0)
    _merge(old, kept)
    result = CliRunner().invoke(main, ["--registry", str(old.path), "--session", str(tmp_path / "session.db"),
                                       "camera", "import-session"])
    assert result.exit_code == 0 and "WARNING" not in result.output, result.output
    assert _ids(old.conn, "camera_modes") == {kept.mode, extra} and _ids(old.conn, "camera_models") == {kept.model}
    assert old.conn.execute("PRAGMA foreign_key_check").fetchall() == []


# --- duplicates ----------------------------------------------------------------------------------


def test_registering_a_probable_duplicate_warns(old: Host, caplog) -> None:
    caplog.clear()
    model = create_camera_model(old.conn, manufacturer="maker", model_name="Action 13 BLACK")
    create_camera_mode(old.conn, model, width_px=1920, height_px=1080, nominal_fps=119.88)
    create_camera_instance(old.conn, model, label="x", serial_number="S7")
    create_camera_instance(old.conn, model, label="y", serial_number="S7")
    lines = [r.getMessage() for r in caplog.records]
    assert [line.split()[0] for line in lines] == ["model", "mode", "camera"]
    assert all("posetrak registry merge" in line for line in lines)


def test_modes_that_differ_on_purpose_do_not_warn(old: Host, caplog) -> None:
    caplog.clear()
    create_camera_mode(old.conn, old.model, width_px=1920, height_px=1080, nominal_fps=60.0)
    for lens in ("wide", "narrow"):
        create_camera_mode(old.conn, create_camera_model(old.conn, model_name=lens), width_px=1920, height_px=1080,
                           nominal_fps=120.0)
    a = create_camera_model(old.conn, model_name="Two lenses")
    for lens in ("wide", "narrow"):
        create_camera_mode(old.conn, a, width_px=1280, height_px=720, nominal_fps=30.0, name=lens,
                           capture_settings={"lens": lens})
    create_camera_model(old.conn)
    create_camera_model(old.conn)
    assert caplog.records == []


# --- commands ------------------------------------------------------------------------------------


def _run(registry: Path, *args: str):
    return CliRunner().invoke(main, ["--registry", str(registry), *args])


def test_export_and_import_keep_the_ids(old: Host, tmp_path: Path) -> None:
    file = tmp_path / "lens.json"
    result = _run(old.path, "registry", "export", str(file), "--lens", old.lens[:6])
    assert result.exit_code == 0, result.output
    target = tmp_path / "other.db"
    create_registry(target).close()
    dry = _run(target, "registry", "import", str(file), "--dry-run")
    assert dry.exit_code == 0 and "would add" in dry.output
    conn = open_registry(target)
    assert _ids(conn, "intrinsics_calibrations") == set()
    assert _run(target, "registry", "import", str(file)).exit_code == 0
    query = ("SELECT id, camera_mode_id, calibrated_at, fx, fy, cx, cy, dist_coeffs, rms_error, image_width, "
             "matrix_original FROM intrinsics_calibrations")
    assert [tuple(r) for r in conn.execute(query)] == [tuple(r) for r in old.conn.execute(query)]
    assert _ids(conn, "camera_modes") == {old.mode} and _ids(conn, "camera_instances") == set()
    assert "Nothing to add" in _run(target, "registry", "import", str(file)).output
    conn.close()


def test_export_of_everything_round_trips_and_import_warns_of_duplicates(old: Host, kept: Host, tmp_path) -> None:
    file = tmp_path / "all.json"
    assert _run(kept.path, "registry", "export", str(file)).exit_code == 0
    result = _run(old.path, "registry", "import", str(file))
    assert result.exit_code == 0 and result.output.count("WARNING") == 2, result.output  # the model and the mode
    assert _ids(old.conn, "camera_instances") == {*old.cams, *kept.cams}


def test_marker_bodies_move_with_their_ids_and_a_changed_one_is_refused(old: Host, kept: Host, tmp_path) -> None:
    body = import_marker_body_str(kept.conn, "markers: []\r\n# pää\n", name="Sword", notes="n")
    import_marker_body_str(kept.conn, "markers: [1]\n", name="Ball")
    file = tmp_path / "sword.json"
    assert _run(kept.path, "registry", "export", str(file), "--marker-body", body[:8]).exit_code == 0
    assert _run(old.path, "registry", "import", str(file)).exit_code == 0
    query = "SELECT * FROM marker_body_definitions"
    assert [tuple(r) for r in old.conn.execute(query)] == [
        tuple(r) for r in kept.conn.execute(query + " WHERE id = ?", (body,))]
    assert len(items.export_items(kept.conn)["marker_bodies"]) == 2
    result = items.merge(old.conn, items.read_items(file), _pairs(old, kept)[:0])
    old.conn.rollback()
    assert result.changes == []

    file.write_text(file.read_text(encoding="utf-8").replace("markers: []", "markers: [2]"), encoding="utf-8")
    refused = _run(old.path, "registry", "import", str(file))
    assert refused.exit_code == 1 and "was changed" in refused.output


@pytest.mark.parametrize("text", ["not json", "[]", '{"schema": "other"}',
                                  '{"schema": "posetrak.registry-items.v1", "cameras": {"camera_models": [{}]}}'])
def test_import_refuses_another_file(old: Host, tmp_path: Path, text: str) -> None:
    file = tmp_path / "bad.json"
    file.write_text(text, encoding="utf-8")
    result = _run(old.path, "registry", "import", str(file))
    assert result.exit_code == 1 and "bad.json" in result.output


def test_merge_command_is_a_dry_run_and_applies_only_confirmed_matches(old: Host, kept: Host, tmp_path) -> None:
    file = tmp_path / "kept.json"
    items.write_items(file, items.export_items(kept.conn))
    dry = _run(old.path, "registry", "merge", "--from", str(file))
    assert dry.exit_code == 0 and "nothing written" in dry.output and "PROPOSED" in dry.output
    assert _ids(old.conn, "camera_models") == {old.model}
    refused = _run(old.path, "registry", "merge", "--from", str(file), "--apply")
    assert refused.exit_code == 1 and _ids(old.conn, "camera_models") == {old.model}

    options = [w for m in items.merge(old.conn, _snapshot(kept)).matches for w in m.option.split()]
    old.conn.rollback()
    applied = _run(old.path, "registry", "merge", "--from", str(file), *options, "--apply")
    assert applied.exit_code == 0, applied.output
    changes = dry.output.split("Changes")[1].split("Dry run")[0]
    assert changes == applied.output.split("Changes")[1].split("Applied")[0]
    again = _run(old.path, "registry", "merge", "--from", str(file), *options, "--apply")
    assert again.exit_code == 0 and "Matches (0)" in again.output

    listed = _run(old.path, "camera", "list").output
    assert listed.count("cam0") == 1 and "S1" in listed
    assert kept.cams[0] in _run(old.path, "camera", "show", old.cams[0]).output
    assert old.lens in _run(old.path, "calib", "show", kept.lens).output
    assert _run(old.path, "registry", "superseded").output.count("camera_instances") == 2


def test_a_dry_run_does_not_upgrade_an_older_registry(old: Host, kept: Host, tmp_path: Path) -> None:
    file = tmp_path / "kept.json"
    items.write_items(file, items.export_items(kept.conn))
    for name in ("camera_models", "camera_modes", "camera_instances", "intrinsics_calibrations"):
        old.conn.execute(f"DROP TRIGGER superseded_{name}")
    old.conn.execute("DROP TABLE superseded_ids")
    old.conn.execute("PRAGMA user_version = 31")
    old.conn.commit()
    result = _run(old.path, "registry", "merge", "--from", str(file))
    assert result.exit_code == 0 and "Matches (5)" in result.output, result.output
    assert old.conn.execute("PRAGMA user_version").fetchone()[0] == 31
    open_registry(old.path).close()
    assert old.conn.execute("SELECT COUNT(*) FROM superseded_ids").fetchone()[0] == 0


def test_replaced_ids_exist_only_in_the_registry(tmp_path: Path) -> None:
    conn = create_session(tmp_path / "session.db")
    assert conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'superseded_ids'").fetchone() is None
    assert current_id(conn, "camera_modes", "x") == "x"
    conn.close()
