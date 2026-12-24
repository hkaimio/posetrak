# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Running the tracker from the UI on a person sequence on a policy time map, and its result panels.

The sequence is made by the real detection and finalisation steps over synthetic videos (see
test_policy_assignment). Camera a has extrinsics, camera b has none until a test adds them.
No tracker binary runs: the process is replaced where it would start.
"""
import json
import subprocess
import sys

import numpy as np
import pytest
from click.testing import CliRunner
from PySide6.QtWidgets import QMessageBox

from app.mcp.tools.diagnostics import run_stats
from app.pose import run_tracker as ui
from app.ui.content_panels import _ACTIVE_LOADERS, PersonPanel, TrackingRunPanel
from posetrak.cli.main import main
from posetrak.db.trial_sync import timing_name
from posetrak.tracker.runner import TrackerResult, binary_build_type, is_debug_build
from tests.app.conftest import wait_until
from tests.app.test_policy_assignment import _assign_all, editor, messages  # noqa: F401  (fixtures)
from tests.app.test_policy_detection import policy_run  # noqa: F401  (fixture)

_NO_B = "No extrinsic entry for camera 'gopro_b' in calibration 'ext'"
_SKELETON = "name: x\nmarkers:\n- {name: nose, openpose_keypoint: 0}\n"


@pytest.fixture
def sequence(editor, messages, tmp_path):  # noqa: F811
    conn, _, stitcher = editor
    _assign_all(stitcher)
    assert stitcher.apply()
    conn.execute("INSERT INTO skeletons(id,name,yaml_content,created_at) "
                 "VALUES ('skel','Skeleton',?,'2026-01-01')", (_SKELETON,))
    conn.execute("UPDATE capture_persons SET default_skeleton_id='skel'")
    conn.commit()
    sequence_id = conn.execute("SELECT id FROM pose_observation_sequences").fetchone()[0]
    return conn, str(tmp_path / "session.db"), sequence_id


def _place_camera_b(conn):
    conn.execute("INSERT INTO extrinsic_entries(extrinsic_calibration_id,camera_instance_id,R,t) "
                 "VALUES ('ext','cam-b',x'00',x'00')")
    conn.commit()


def _binary(folder, optimization="3"):
    (folder / "meson-info").mkdir(parents=True)
    (folder / "meson-info" / "intro-buildoptions.json").write_text(json.dumps(
        [{"name": "buildtype", "value": "release" if optimization == "3" else "debug"},
         {"name": "optimization", "value": optimization}]))
    path = folder / "posetrak-tracker"
    path.write_bytes(b"")
    return path


def _open(conn, session_path, sequence_id, binary):
    dialog = ui.RunTrackerDialog(conn, session_path, sequence_id=sequence_id)
    dialog._widget._binary_edit.setText(str(binary))
    return dialog, dialog._widget


@pytest.mark.parametrize("with_trial", [True, False])
def test_contributing_camera_without_extrinsics_blocks_run(sequence, tmp_path, with_trial):
    conn, session_path, sequence_id = sequence
    if not with_trial:
        conn.execute("UPDATE detection_runs SET trial_id = NULL")
        conn.commit()
    _, widget = _open(conn, session_path, sequence_id, _binary(tmp_path / "opt"))
    assert widget._row_detection_run_data(0)[0] == sequence_id
    assert not widget._timing_box.isHidden()
    config = conn.execute("SELECT sync_config_id FROM pose_observation_sequences").fetchone()[0]
    text = widget._timing_label.text()
    assert timing_name(conn, config) in text and config not in text
    assert "gopro_a: extrinsics" in text and "gopro_b: NO extrinsics" in text
    assert widget._refusal_label.text() == _NO_B
    assert not widget._run_btn.isEnabled()
    _place_camera_b(conn)
    widget._update_run_btn()
    assert widget._refusal_label.text() == "" and widget._run_btn.isEnabled()


def _select_other_config_for_the_trial(conn):
    """Give the sequence's trial an effective timing configuration the sequence was not built on."""
    capture, trial = conn.execute("SELECT shot_id, trial_id FROM detection_runs").fetchone()
    conn.execute("INSERT INTO sync_configs(id,shot_id,format) VALUES ('other',?,'policy-time-map-v2')",
                 (capture,))
    conn.execute("INSERT INTO trial_sync_config_history (id,trial_id,sync_config_id,set_at) VALUES ('history',?,'other','test')", (trial,))
    conn.execute("INSERT OR REPLACE INTO trial_sync_config_pointers VALUES (?,'history')", (trial,))
    conn.commit()


@pytest.mark.parametrize("timing", ["own", "no trial", "other"])
def test_run_pins_the_same_timing_as_the_cli(sequence, tmp_path, monkeypatch, timing):
    """The tracker is told the configuration only when it is not the one the sequence was built on."""
    conn, session_path, sequence_id = sequence
    _place_camera_b(conn)
    if timing == "no trial":
        conn.execute("UPDATE detection_runs SET trial_id = NULL")
        conn.commit()
    elif timing == "other":
        _select_other_config_for_the_trial(conn)
    binary = _binary(tmp_path / "opt")
    calls = []

    def fake(session, sequence, skeleton, config, out, **kwargs):
        calls.append(kwargs)
        return TrackerResult(0, None)

    monkeypatch.setattr(ui._TrackerThread, "start", lambda self: calls.append(self._kwargs))
    _, widget = _open(conn, session_path, sequence_id, binary)
    widget._run_btn.click()
    monkeypatch.setattr("posetrak.cli.track.run_tracker", fake)
    result = CliRunner().invoke(main, [
        "--session", session_path, "track", "run", "--sequence", sequence_id, "--skeleton", "skel",
        "--binary", str(binary), "--output-dir", str(tmp_path / "cli")], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    from_ui, from_cli = calls
    for key in ("sync_config_id", "start_time", "end_time", "smooth", "person_id"):
        assert from_ui[key] == from_cli[key], key
    assert from_ui["sync_config_id"] == ("other" if timing == "other" else None)


def test_debug_build_is_refused(sequence, tmp_path, messages):  # noqa: F811
    conn, session_path, sequence_id = sequence
    _place_camera_b(conn)
    binary = _binary(tmp_path / "dbg", optimization="0")
    assert is_debug_build(binary_build_type(binary))
    assert not is_debug_build(binary_build_type(tmp_path / "installed"))
    _, widget = _open(conn, session_path, sequence_id, binary)
    assert "debug build" in widget._binary_info.text()
    widget._start_tracking()
    assert "is a debug build" in messages[-1]
    assert not widget.is_running()


@pytest.mark.parametrize("close_dialog", [False, True])
def test_cancel_stops_the_process_and_fails_its_run(sequence, tmp_path, qapp, monkeypatch, close_dialog):
    conn, session_path, sequence_id = sequence
    _place_camera_b(conn)
    started = []

    def fake(**kwargs):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        started.append(process)
        kwargs["on_start"](process)
        return TrackerResult(process.wait(), None)

    monkeypatch.setattr(ui, "_run_tracker", fake)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    dialog, widget = _open(conn, session_path, sequence_id, _binary(tmp_path / "opt"))
    widget._start_tracking()
    assert not widget._run_btn.isEnabled()
    wait_until(qapp, lambda: started)
    # The row the tracker process writes when it starts.
    conn.execute(
        "INSERT INTO tracking_runs(id,observation_sequence_id,tracker_config_id,skeleton_id,"
        "extrinsic_calibration_id,sync_config_id,ran_at,posetrak_version,active_camera_ids,marker_names,"
        "status) VALUES ('run',?,'c','skel','ext','s','2026-01-01','t','[]','[]','running')", (sequence_id,))
    conn.commit()
    if close_dialog:
        dialog.reject()
    else:
        widget._cancel_btn.click()
        wait_until(qapp, lambda: not widget.is_running())
    assert not widget.is_running() and started[0].poll() is not None
    assert widget._run_btn.isEnabled()
    row = conn.execute("SELECT status, failure FROM tracking_runs").fetchone()
    assert tuple(row) == ("failed", "cancelled by the user")


def _stored_run(conn, sequence_id, run_id="run"):
    """Three forward steps, one without NIS, one lost; camera b observes nothing."""
    config = conn.execute("SELECT sync_config_id FROM pose_observation_sequences").fetchone()[0]
    conn.execute(
        "INSERT INTO tracking_runs(id,observation_sequence_id,tracker_config_id,skeleton_id,"
        "extrinsic_calibration_id,sync_config_id,ran_at,posetrak_version,active_camera_ids,marker_names) "
        "VALUES (?,?,'c','skel','ext',?,'2026-01-01','t','[\"gopro_a\",\"gopro_b\"]','[\"m0\",\"m1\"]')",
        (run_id, sequence_id, config))
    blob = np.full((2, 2, 8), np.nan, np.float32)
    blob[0] = [[1, 1, 1, 1, 0, 1, 0, 0], [1, 1, 9, 9, 9, 0, 1, 0]]
    for step, (lost, nis, dof) in enumerate([(0, 4.0, 4), (1, 12.0, 4), (0, None, None)]):
        conn.execute(
            "INSERT INTO tracking_results(run_id,person_id,tracker_step,is_smoothed,timestamp_s,tracking_lost,"
            "n_inlier_observations,nis_value,nis_dof,state,cov_diag) VALUES (?,0,?,0,?,?,1,?,?,x'00',x'00')",
            (run_id, step, step / 120, lost, nis, dof))
        conn.execute("INSERT INTO tracking_obs_results(run_id,person_id,tracker_step,obs_blob) "
                     "VALUES (?,0,?,?)", (run_id, step, blob.tobytes()))
    conn.commit()


def test_run_stats_keep_unknown_unknown(sequence):
    conn, _, sequence_id = sequence
    _stored_run(conn, sequence_id)
    stats = run_stats(conn, "run")
    assert (stats.steps, stats.lost_steps, stats.nis_steps) == (3, 1, 2)
    assert (stats.nis_dof_median, stats.nis_dof_p95) == pytest.approx((2.0, 2.9))
    a, b = stats.cameras
    assert (a.steps_observed, a.outlier_share) == (3, 0.5)
    assert (b.steps_observed, b.outlier_share) == (0, None)
    conn.execute("DELETE FROM tracking_obs_results")
    conn.execute("DELETE FROM tracking_results")
    empty = run_stats(conn, "run")
    assert (empty.lost_steps, empty.nis_dof_median, empty.nis_dof_p95) == (None, None, None)
    assert {(c.steps_observed, c.outlier_share) for c in empty.cameras} == {(None, None)}


def test_result_panels_open_on_a_time_map_sequence(sequence, tmp_path, qapp, monkeypatch):
    conn, session_path, sequence_id = sequence
    _stored_run(conn, sequence_id)
    person = PersonPanel(conn, sequence_id, tmp_path / "session.db")
    assert person._crop_grid is not None
    assert person._scale_btn.isEnabled()
    panel = TrackingRunPanel(conn, "run", tmp_path / "session.db")
    assert panel._crop_grid is not None
    text = panel._stats_label.text()
    assert "NIS/DOF median: 2.000" in text and "Lost steps: 1" in text
    assert "gopro_b: observed in 0 steps, outliers unknown" in text
    assert panel._export_bvh_btn.isEnabled()
    # No smoothed rows: only the forward pass can be exported.
    assert not panel._bvh_smoothed.isEnabled() and not panel._bvh_smoothed.isChecked()
    conn.execute("INSERT INTO tracking_results(run_id,person_id,tracker_step,is_smoothed,timestamp_s,"
                 "tracking_lost,n_inlier_observations,state,cov_diag) VALUES ('run',0,0,1,0,0,1,x'00',x'00')")
    exported = []
    monkeypatch.setattr("posetrak.export.bvh.export_bvh", lambda out, **kw: exported.append(kw["smoothed"]))
    monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getSaveFileName",
                        lambda *a: (str(tmp_path / "out.bvh"), ""))
    monkeypatch.setattr("app.ui.content_panels.threading.Thread",
                        lambda target, daemon: type("T", (), {"start": lambda self: target()})())
    monkeypatch.setattr(QMessageBox, "information", lambda *a: None)
    panel = TrackingRunPanel(conn, "run", tmp_path / "session.db")
    panel._export_bvh()
    panel._bvh_smoothed.setChecked(False)
    panel._export_bvh()
    assert exported == [True, False]
    # The overlay loader threads must have finished before the process can exit.
    wait_until(qapp, lambda: not _ACTIVE_LOADERS)


def test_a_run_without_filter_statistics_says_so_in_one_line():
    from app.mcp.tools.diagnostics import RunStats
    from app.ui.content_panels import _run_stats_text

    assert _run_stats_text(RunStats(5, None, 0, None, None, ())) == "No filter statistics for this run."
