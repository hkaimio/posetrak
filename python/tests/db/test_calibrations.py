# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""One calibration for several captures: its origin, using it, deletion and export."""

import struct
from types import SimpleNamespace

from click.testing import CliRunner
import numpy as np
import pytest

from posetrak.cli.main import main
from posetrak.db.calibrations import (
    CalibrationOrigin, CameraPosition, UseRefused, calibration_for_capture,
    calibrations_for_capture, insert_calibration, local_time, missing_calibration_text, plan_use,
    rename_calibration,
    use_calibration,
)
from posetrak.db.capture_status import positions_status
from posetrak.db.db import create_session, open_session
from posetrak.db.deletion import Kind, delete
from posetrak.db.import_extrinsics import import_extrinsics
from posetrak.db.trial_export import (
    AnchorSpec, ExportScope, export_trials, import_trials, open_source_readonly,
)
from posetrak.db.wand_candidates import store_wand_candidate, unknown_up_warning

from .transfer_fixture import insert, make_fixture

_POSE = (struct.pack("<9d", *np.eye(3).reshape(-1)), struct.pack("<3d", 0, 0, 0))


@pytest.fixture
def path(tmp_path):
    """Captures a and b of cameras 1 to 3; a wand result of a placing cameras 1 and 2."""
    conn = create_session(tmp_path / "session.db")
    insert(conn, "mocap_sessions", id="s", recorded_at="2026-01-01")
    insert(conn, "camera_models", id="m", manufacturer="x", model_name="y")
    for n in (1, 2, 3):
        insert(conn, "camera_instances", id=f"cam{n}", camera_model_id="m", label=f"C{n}")
    insert(conn, "marker_body_definitions", id="wand", name="wand", yaml_content="name: wand",
           created_at="2026-01-01")
    for number, capture in enumerate(("a", "b"), 1):
        insert(conn, "captures", id=capture, session_id="s", capture_number=number,
               label=f"Capture {capture.upper()}")
        for n in (1, 2, 3):
            insert(conn, "capture_videos", id=f"{capture}{n}", shot_id=capture,
                   camera_instance_id=f"cam{n}", file_path=f"{capture}{n}.mp4",
                   first_video_frame=0, last_video_frame=9, actual_fps=100)
        insert(conn, "sync_configs", id=f"sync-{capture}", shot_id=capture)
    conn.commit()
    conn.close()
    return tmp_path / "session.db"


@pytest.fixture
def conn(path):
    conn = open_session(path)
    yield conn
    conn.close()


def _wand(conn, *, frame="wand-ground", provisional=True):
    solved = SimpleNamespace(R=np.eye(3), t=np.zeros(3))
    return store_wand_candidate(
        conn, session_id="s", capture_id="a", sync_config_id="sync-a",
        marker_body_definition_id="wand",
        calibration=SimpleNamespace(cameras={"C1": solved, "C2": solved}),
        camera_instance_ids={"C1": "cam1", "C2": "cam2"},
        diagnostics={"stops": [1], "coordinate_frame": frame, "solver": {"splits": [{"held_out": {
            "reprojection_px": {"C1": {"p95": 1.5}, "C2": {"p95": 4.0}}}}]}},
        provisional=provisional, start_s=2.0, end_s=5.0)


def _imported(conn, **origin):
    with conn:
        return insert_calibration(
            conn, session_id="s", method="auto-sift",
            positions=[CameraPosition(f"cam{n}", *_POSE) for n in (1, 2, 3)],
            origin=CalibrationOrigin(**origin))


def _run(conn, run_id, capture, calibration):
    insert(conn, "skeletons", id=f"sk-{run_id}", name="skeleton", yaml_content="x",
           created_at="2026-01-01")
    insert(conn, "trials", id=f"trial-{run_id}", capture_id=capture, name=f"Walk {run_id}")
    insert(conn, "pose_observation_sequences", id=f"seq-{run_id}", shot_id=capture,
           sync_config_id=f"sync-{capture}", time_start_s=0.0, time_end_s=1.0)
    insert(conn, "tracker_configs", id=f"tc-{run_id}", name="t", created_at="2026-01-01")
    insert(conn, "tracking_runs", id=run_id, observation_sequence_id=f"seq-{run_id}",
           tracker_config_id=f"tc-{run_id}", skeleton_id=f"sk-{run_id}",
           extrinsic_calibration_id=calibration, sync_config_id=f"sync-{capture}",
           ran_at="2026-01-03T10:20:30Z", posetrak_version="1", active_camera_ids="[]",
           marker_names="[]", trial_id=f"trial-{run_id}")
    conn.commit()


def test_a_wand_result_is_stored_with_its_origin(conn):
    key = _wand(conn)
    found = calibration_for_capture(conn, "b", key)
    assert (found.source_capture_id, found.source_capture, found.start_s, found.end_s) == (
        "a", "Capture A", 2.0, 5.0)
    assert (found.floor, found.provisional, found.fit_px) == (True, True, 4.0)
    assert (found.covered, found.cameras, found.in_use) == (2, 3, False)
    assert found.name.startswith("Wand, ")


def test_another_capture_uses_it_after_the_questions_are_answered(conn):
    key = _wand(conn)
    with pytest.raises(UseRefused) as refused:
        use_calibration(conn, "b", key)
    assert refused.value.code == "cameras_moved" and "Capture A" in str(refused.value)
    with pytest.raises(UseRefused) as refused:
        use_calibration(conn, "b", key, cameras_not_moved=True)
    assert refused.value.code == "provisional"
    use_calibration(conn, "b", key, cameras_not_moved=True, allow_provisional=True)
    positions = positions_status(conn, "b")
    assert (positions.calibration_id, positions.cameras_covered, positions.fit_px,
            positions.floor) == (key, 2, 4.0, True)
    assert positions.missing == ("C3",)
    # No copy, and the source capture has still not used its result.
    assert conn.execute("SELECT COUNT(*) FROM extrinsic_calibrations").fetchone()[0] == 1
    assert conn.execute("SELECT applied_at FROM wand_extrinsic_candidates").fetchone()[0] is None
    assert not plan_use(conn, "b", key).asks


def test_the_source_capture_is_not_asked_about_moved_cameras_and_records_the_use(conn):
    key = _wand(conn, provisional=False)
    assert not plan_use(conn, "a", key).asks
    use_calibration(conn, "a", key)
    assert conn.execute("SELECT applied_at FROM wand_extrinsic_candidates").fetchone()[0]


def test_replacing_names_the_runs_made_with_the_calibration_in_use(conn):
    old, new = _imported(conn, capture_id="b"), _imported(conn, capture_id="b")
    use_calibration(conn, "b", old)
    _run(conn, "r1", "b", old)
    _run(conn, "other", "a", old)  # a run of another capture is not affected
    plan = plan_use(conn, "b", new)
    assert [run.run_id for run in plan.affected_runs] == ["r1"]
    assert plan.affected_runs[0].describe() == (
        f"run r1 · Walk r1 · {local_time('2026-01-03T10:20:30Z')}")
    assert not plan.ask_moved and plan.current.calibration_id == old
    with pytest.raises(UseRefused) as refused:
        use_calibration(conn, "b", new)
    assert refused.value.code == "replace" and "Walk r1" in str(refused.value)
    use_calibration(conn, "b", new, replace=True)
    assert conn.execute(
        "SELECT extrinsic_calibration_id FROM tracking_runs WHERE id='r1'").fetchone()[0] == old


def test_a_calibration_without_a_camera_of_the_capture_is_refused(conn):
    with conn:
        empty = insert_calibration(conn, session_id="s", method=None, positions=[])
    with pytest.raises(UseRefused) as refused:
        use_calibration(conn, "b", empty, cameras_not_moved=True)
    assert refused.value.code == "no_cameras"


def test_a_name_can_be_given_and_removed(conn):
    key = _imported(conn)
    rename_calibration(conn, key, "  Studio, Monday  ")
    assert calibration_for_capture(conn, "a", key).name == "Studio, Monday"
    rename_calibration(conn, key, "")
    assert calibration_for_capture(conn, "a", key).name.startswith("Control points and markers, ")


def test_an_imported_file_has_a_time_and_no_source(conn, tmp_path):
    calib = tmp_path / "cameras.toml"
    calib.write_text('[cam1]\nrotation=[0.0,0.0,0.0]\ntranslation=[0.0,0.0,0.0]\n')
    result = import_extrinsics(conn, "s", calib, {"cam1": "cam1"})
    found = calibration_for_capture(conn, "a", result.extrinsic_calibration_id)
    assert "T" in found.calibrated_at
    assert (found.source_capture, found.floor, found.provisional, found.fit_px) == (None,) * 4


def test_deleting_a_capture_keeps_all_its_calibrations(conn):
    used, unused = _wand(conn, frame="camera-origin"), _wand(conn)
    imported = _imported(conn)  # no source: only the capture that uses it refers to it
    use_calibration(conn, "a", imported, cameras_not_moved=True)
    use_calibration(conn, "b", used, cameras_not_moved=True, allow_provisional=True)
    _run(conn, "r1", "b", used)
    # As a result imported from an older database: its origin is in the solve record only.
    conn.execute("UPDATE extrinsic_calibrations SET source_capture_id=NULL,"
                 " source_capture_label=NULL, source_start_s=NULL, source_end_s=NULL, floor=NULL,"
                 " provisional=NULL WHERE id=?", (unused,))
    conn.execute("UPDATE extrinsic_entries SET fit_px=NULL WHERE extrinsic_calibration_id=?",
                 (unused,))
    conn.execute("UPDATE captures SET label='Calibration take' WHERE id='a'")
    conn.commit()

    planned = delete(conn, Kind.CAPTURE, "a", dry_run=True)
    assert len(planned.kept_calibrations) == 3
    assert delete(conn, Kind.CAPTURE, "a") == planned

    found = {c.calibration_id: c for c in calibrations_for_capture(conn, "b")}
    assert set(found) == {used, unused, imported}
    for key, floor in ((used, False), (unused, True)):
        kept = found[key]
        assert (kept.source_capture, kept.source_present, kept.start_s, kept.end_s) == (
            "Calibration take", False, 2.0, 5.0)
        assert (kept.floor, kept.provisional, kept.fit_px) == (floor, True, 4.0)
    assert unknown_up_warning(conn, "r1")
    listed = CliRunner().invoke(main, [
        "--session", conn.execute("PRAGMA database_list").fetchone()[2], "extrinsics", "list"])
    assert listed.output.count("[2, 5) s") == 2, listed.output
    use_calibration(conn, "b", unused, replace=True, cameras_not_moved=True,
                    allow_provisional=True)
    assert not conn.execute("PRAGMA foreign_key_check").fetchall()


def test_an_export_of_everything_carries_calibrations_nothing_refers_to(conn, path, tmp_path):
    key = _wand(conn)
    delete(conn, Kind.CAPTURE, "a")
    source = open_source_readonly(path)
    exported = create_session(tmp_path / "exported.db")
    export_trials(source, exported, AnchorSpec(), scope=ExportScope.FULL)
    imported = create_session(tmp_path / "imported.db")
    import_trials(exported, imported)
    for result in (exported, imported):
        found = calibration_for_capture(result, "b", key)
        assert (found.source_capture, found.fit_px, found.covered) == ("Capture A", 4.0, 2)
        assert not result.execute("PRAGMA foreign_key_check").fetchall()
        result.close()
    source.close()


def test_a_wand_timed_export_of_everything_carries_them_too(tmp_path):
    fixture = make_fixture(tmp_path / "source.db")
    conn = open_session(fixture.path)
    with conn:
        unused = insert_calibration(
            conn, session_id="session", method="auto-sift",
            positions=[CameraPosition("camera0", *_POSE)])
    conn.close()
    source = open_source_readonly(fixture.path)
    exported = create_session(tmp_path / "exported.db")
    export_trials(source, exported, AnchorSpec(), scope=ExportScope.FULL)
    assert exported.execute("SELECT COUNT(*) FROM extrinsic_entries "
                            "WHERE extrinsic_calibration_id=?", (unused,)).fetchone()[0] == 1
    assert not exported.execute("PRAGMA foreign_key_check").fetchall()
    exported.close()
    source.close()


def test_export_of_the_capture_that_uses_it_carries_the_origin(conn, path, tmp_path):
    key = _wand(conn)
    use_calibration(conn, "b", key, cameras_not_moved=True, allow_provisional=True)
    rename_calibration(conn, key, "Studio")
    conn.commit()
    source = open_source_readonly(path)
    destination = create_session(tmp_path / "exported.db")
    export_trials(source, destination, AnchorSpec(capture_ids=["b"]),
                  scope=ExportScope.CAPTURE_ONLY)
    again = create_session(tmp_path / "imported.db")
    import_trials(destination, again)
    for result in (destination, again):
        found = calibration_for_capture(result, "b", key)
        assert (found.name, found.source_capture, found.source_present, found.floor,
                found.fit_px, found.in_use) == ("Studio", "Capture A", True, True, 4.0, True)
        # The record of the wand solve brings the capture it was solved from.
        assert result.execute("SELECT COUNT(*) FROM wand_extrinsic_candidates").fetchone()[0] == 1
        assert not result.execute("PRAGMA foreign_key_check").fetchall()
        result.close()
    source.close()


def test_an_older_session_gets_the_origin_of_its_wand_results(path):
    conn = open_session(path)
    key = _wand(conn, frame="camera-origin")
    for column in ("name", "source_capture_id", "source_capture_label", "source_start_s",
                   "source_end_s", "floor", "provisional"):
        conn.execute(f"ALTER TABLE extrinsic_calibrations DROP COLUMN {column}")
    conn.execute("ALTER TABLE extrinsic_entries DROP COLUMN fit_px")
    conn.execute("INSERT INTO extrinsic_calibrations(id,session_id,calibrated_at,method) "
                 "VALUES ('plain','s','2025-12-01','pose2sim')")
    conn.execute("PRAGMA user_version = 83")
    conn.commit()
    conn.close()
    with open_session(path) as conn:
        assert conn.execute(
            "SELECT source_capture_id,source_capture_label,source_start_s,source_end_s,floor,"
            "provisional FROM extrinsic_calibrations WHERE id=?", (key,)).fetchone()[:] == (
            "a", "Capture A", 2.0, 5.0, 0, 1)
        assert [tuple(r) for r in conn.execute(
            "SELECT camera_instance_id,fit_px FROM extrinsic_entries ORDER BY 1")] == [
            ("cam1", 1.5), ("cam2", 4.0)]
        assert calibration_for_capture(conn, "b", "plain").source_capture is None


def test_the_command_asks_for_each_confirmation(conn, path):
    key = _wand(conn)
    use_calibration(conn, "b", _imported(conn, capture_id="b"))
    conn.commit()

    def run(*flags):
        result = CliRunner().invoke(main, ["--session", str(path), "extrinsics", "use", key,
                                           "--capture", "b", *flags])
        return result.exit_code, result.output

    for flags, wanted in (((), "--replace"), (("--replace",), "--cameras-not-moved"),
                          (("--replace", "--cameras-not-moved"), "--allow-provisional")):
        code, output = run(*flags)
        assert code == 1 and wanted in output, output
    code, output = run("--replace", "--cameras-not-moved", "--allow-provisional")
    assert code == 0 and "places 2 of 3 cameras" in output, output
    assert conn.execute(
        "SELECT extrinsic_calibration_id FROM captures WHERE id='b'").fetchone()[0] == key
    listed = CliRunner().invoke(main, ["--session", str(path), "extrinsics", "list"])
    assert listed.exit_code == 0 and "Capture A" in listed.output, listed.output


def test_a_capture_without_a_calibration_is_told_which_one_fits(conn):
    text = missing_calibration_text(conn, "b", "detect assign")
    assert "capture 2 (b) uses no camera calibration" in text
    assert "extrinsics use CALIBRATION --capture b --cameras-not-moved" in text
    assert "No calibration of the session places all" in text

    partial = _wand(conn)
    text = missing_calibration_text(conn, "b", "detect assign")
    assert f"({partial[:8]}) 2 of 3" in text

    full = _imported(conn, capture_id="a")
    text = missing_calibration_text(conn, "b", "detect assign")
    assert "exactly one calibration that places all 3 cameras of the capture" in text
    assert f"extrinsics use {full[:8]} --capture b --cameras-not-moved" in text
    assert conn.execute("SELECT extrinsic_calibration_id FROM captures WHERE id = 'b'").fetchone()[0] is None
