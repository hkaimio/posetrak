# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The commands that calculate or import a calibration for a capture ask before replacing.

The rig commands read video and detect markers; those steps are replaced by stand-ins.
"""

import sqlite3

from click.testing import CliRunner
import numpy as np
import pytest

from app.setup.extrinsics_solver import CalibResult, CamCalibState
from posetrak.cli.main import main
from posetrak.db.calibrations import CameraPosition, insert_calibration
from posetrak.db.db import create_registry, create_session

from tests.db.transfer_fixture import insert

_POSE = (np.eye(3).astype("<f8").tobytes(), np.zeros(3).astype("<f8").tobytes())


def _solved():
    state = CamCalibState(video_id="cam1", label="cam1", K=np.eye(3), K_orig=np.eye(3),
                          dist=np.zeros((1, 4)), fisheye=False, R=np.eye(3), t=np.zeros((3, 1)))
    return CalibResult(cameras={"cam1": state}, points_3d=[], reprojection_errors={},
                       unsolved=[], pair_matches={})


@pytest.fixture()
def session(tmp_path, monkeypatch):
    """A capture of one camera that uses the calibration "old"."""
    create_registry(tmp_path / "registry.db").close()
    monkeypatch.setenv("POSETRAK_REGISTRY", str(tmp_path / "registry.db"))
    path = tmp_path / "session.db"
    conn = create_session(path)
    insert(conn, "mocap_sessions", id="s", recorded_at="2026-01-01")
    insert(conn, "camera_models", id="m", manufacturer="x", model_name="y")
    insert(conn, "camera_instances", id="i1", camera_model_id="m", label="cam1")
    insert(conn, "marker_body_definitions", id="rig", name="rig", created_at="2026-01-01",
           yaml_content="name: rig\nunits: meters\nmarkers:\n"
                        "  - {name: m1, type: aruco, dictionary: DICT_4X4_50, id: '1', size: 0.1,"
                        " corners: [[0,0,0],[0.1,0,0],[0.1,0.1,0],[0,0.1,0]]}\n")
    insert(conn, "captures", id="cap1", session_id="s", capture_number=1)
    insert(conn, "capture_videos", id="v1", shot_id="cap1", camera_instance_id="i1",
           file_path="x.mp4", first_video_frame=0, last_video_frame=9, actual_fps=30.0)
    insert_calibration(conn, session_id="s", method="auto-sift", calibration_id="old",
                       positions=[CameraPosition("i1", *_POSE)])
    conn.execute("UPDATE captures SET extrinsic_calibration_id = 'old'")
    insert(conn, "scene_marker_bodies", id="tag", session_id="s", label="tag:1", group_name="room",
           marker_type="aruco", dictionary="DICT_5X5_50", marker_id="1", marker_size=0.1,
           R=_POSE[0], t=_POSE[1], updated_at="2026-01-01")
    conn.commit()
    conn.close()
    return path


@pytest.fixture()
def no_video(monkeypatch):
    """Stand-ins for reading frames, detecting markers and solving."""

    class Detector:
        def __init__(self, *args, **options):
            pass

        def detect(self, *args, **options):
            return []

    module = "posetrak.cli.extrinsics_rig."
    for name, stand_in in (
        ("MarkerRigDetector", Detector), ("ArucoDetector", Detector),
        ("_resolve_intrinsics", lambda *a: {"K": np.eye(3), "K_orig": np.eye(3),
                                            "dist": np.zeros((1, 4)), "fisheye": False}),
        ("_read_one_frame", lambda *a: np.zeros((4, 4, 3), np.uint8)),
        ("merge_detections_into_groups", lambda *a, **k: None),
        ("anchor_from_marker_rig", lambda *a: ["point"]),
        ("run_calibration", lambda *a, **k: _solved()),
    ):
        monkeypatch.setattr(module + name, stand_in)


def _state(path):
    conn = sqlite3.connect(path)
    try:
        return (conn.execute("SELECT extrinsic_calibration_id FROM captures").fetchone()[0],
                conn.execute("SELECT COUNT(*) FROM extrinsic_calibrations").fetchone()[0])
    finally:
        conn.close()


def _run(path, *args):
    result = CliRunner().invoke(main, ["--session", str(path), "extrinsics", *args])
    return result.exit_code, result.output


def _refused_then_replaced(path, arguments, consents):
    """Run without and with *consents*: stored both times, assigned only the second."""
    code, output = _run(path, *arguments)
    in_use, stored = _state(path)
    assert code == 1 and (in_use, stored) == ("old", 2), output
    assert "is stored in the session; capture cap1 is unchanged" in output
    assert "Assign it with: posetrak --session DB extrinsics use" in output
    assert all(flag in output for flag in consents), output

    code, output = _run(path, *arguments, *consents)
    in_use, stored = _state(path)
    assert code == 0 and stored == 3 and in_use != "old", output


_CAMERA = ("--camera", "cam1|mode|x.mp4|0")


@pytest.mark.parametrize("command", [
    ("anchor-rig", "--session", "s", "--marker-body", "rig", "--name", "room"),
    ("reanchor", "--session", "s", "--name", "room"),
])
def test_rig_commands_ask_before_replacing(session, no_video, command):
    _refused_then_replaced(session, (*command, *_CAMERA, "--capture", "cap1"), ("--replace",))


def test_box_video_asks_before_replacing(session, monkeypatch):
    from app.setup.box_video import BoxVideoResult, CameraRow

    result = BoxVideoResult(
        calibration=_solved(), rows=[CameraRow("cam1", True, 3, 40, 1.0, 1.5, 1.0, 2.0, True)],
        windows=[], dropped=[], anchor_ts=1.0, final_ts=1.0, aligned_to_final=False,
        alignment_rms_m=None, residuals=[], max_median_error_px=5.0, messages=[])
    monkeypatch.setattr("posetrak.cli.extrinsics_rig.calibrate_from_box_video",
                        lambda *a, **k: result)
    _refused_then_replaced(session, (
        "box-video", "--capture", "cap1", "--marker-body", "rig", "--reference-camera", "cam1",
        "--write"), ("--replace",))


def test_import_asks_before_replacing_and_about_moved_cameras(session, tmp_path):
    calib = tmp_path / "cameras.toml"
    calib.write_text("[cam1]\nrotation=[0.0,0.0,0.0]\ntranslation=[0.0,0.0,0.0]\n")
    arguments = ("import", "--session", "s", "--calib", str(calib),
                 "--camera-instance", "cam1=i1", "--shot", "cap1")
    _refused_then_replaced(session, arguments, ("--cameras-not-moved", "--replace"))


def test_import_for_an_unknown_capture_stores_nothing(session, tmp_path):
    calib = tmp_path / "cameras.toml"
    calib.write_text("[cam1]\nrotation=[0.0,0.0,0.0]\ntranslation=[0.0,0.0,0.0]\n")
    code, output = _run(session, "import", "--session", "s", "--calib", str(calib),
                        "--camera-instance", "cam1=i1", "--shot", "nope")
    assert code != 0 and _state(session) == ("old", 1), output


def test_the_older_import_command_asks_too(session, tmp_path, capsys):
    from posetrak.db.cli import _build_parser, _cmd_extrinsics_import

    calib = tmp_path / "cameras.toml"
    calib.write_text("[cam1]\nrotation=[0.0,0.0,0.0]\ntranslation=[0.0,0.0,0.0]\n")
    arguments = ["extrinsics", "import", "--registry", str(tmp_path / "registry.db"),
                 "--session-db", str(session), "--session", "s", "--calib", str(calib),
                 "--camera-instance", "cam1=i1", "--shot", "cap1"]
    assert _cmd_extrinsics_import(_build_parser().parse_args(arguments)) == 1
    assert "the capture is unchanged" in capsys.readouterr().err
    assert _state(session) == ("old", 2)
    arguments += ["--cameras-not-moved", "--replace"]
    assert _cmd_extrinsics_import(_build_parser().parse_args(arguments)) == 0
    assert _state(session)[0] != "old"
