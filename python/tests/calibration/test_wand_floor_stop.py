# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Floor stops through the capture analysis: synthetic detections, the real solver."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from posetrak.calibration import wand_extrinsics as service
from posetrak.calibration.wand_ground_frame import GROUND_REFERENCE_SCHEMA
from posetrak.db.db import create_mocap_session, create_session
from tests.calibration.test_wand_extrinsics_service import _fixture

# Up is body -Y. With the wand's axes parallel to the world axes the floor is
# therefore towards world +Y, and the lowest marker corners are 5 cm above it.
GROUND_REFERENCE = {
    "schema": GROUND_REFERENCE_SCHEMA, "join_definition": "synthetic T junction",
    "join_body_xyz_m": [0.0, 0.0, 0.0], "leg_axis_body": [1.0, 0.0, 0.0],
    "hat_axis_body": [0.0, 0.0, 1.0], "join_to_floor_m": 0.25, "uncertainty_m": 0.003,
    "method": "synthetic",
}
# Stationary wand periods by frame ordinal: world position, the cameras that see it
# and the start of its four seconds on the shared clock.
FLOOR, STOOL = 500, 600
FLOOR_STOPS = {
    FLOOR: ([0.0, 1.0, 0.0], ("cam-0", "cam-1"), 0.0),
    STOOL: ([0.0, 0.5, 0.0], ("cam-0", "cam-1", "cam-2"), 30.0),
}


def _stop(start, end, frames):
    return SimpleNamespace(
        start_s=start, end_s=end, representative_s=(start + end) / 2,
        cameras=tuple(sorted(frames)), pair_spread_s=0.0,
        support_mix=(("observed", len(frames)),),
        frames=tuple(SimpleNamespace(camera=camera,
                                     address=SimpleNamespace(video_id=camera, ordinal=ordinal),
                                     support_kind=SimpleNamespace(value="observed"))
                     for camera, ordinal in sorted(frames.items())),
    )


@pytest.fixture()
def analyze(tmp_path, monkeypatch):
    """The capture analysis with video decoding, detection and timing replaced."""
    cameras, body, poses, positions = _fixture(n_cameras=3)
    pixels = {(camera, pose.frame_ordinals[camera]): markers
              for pose in poses for camera, markers in pose.observations.items()}
    for ordinal, (position, seen_by, _) in FLOOR_STOPS.items():
        for camera, (_, translation) in zip(cameras, positions):
            if camera.label in seen_by:
                pixels[camera.label, ordinal] = {
                    marker: cv2.projectPoints(corners + position, np.zeros(3), translation,
                                              camera.K, np.zeros(5))[0].reshape(4, 2)
                    for marker, corners in body.items()}
    solve_stops = [_stop(10.0 + pose.time_s, 10.5 + pose.time_s, pose.frame_ordinals)
                   for pose in poses]
    floor_stops = [_stop(start, start + 4.0, dict.fromkeys(seen_by, ordinal))
                   for ordinal, (_, seen_by, start) in FLOOR_STOPS.items()]

    def select(runs, clock, *, minimum_run_s, minimum_cameras, **_):
        rows = floor_stops if minimum_run_s >= 1.0 else solve_stops
        rows = tuple(row for row in rows if len(row.cameras) >= minimum_cameras)
        return SimpleNamespace(intersections=rows, exclusions=(), refusal_reasons=(),
                               unique_stop_count=len(rows), support_mix_by_subset=())

    class Container:
        def __init__(self, path):
            self.streams = SimpleNamespace(video=[SimpleNamespace()])

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def seek(self, pts, **_):
            self.pts = pts

        def decode(self, stream):
            yield SimpleNamespace(pts=self.pts, to_ndarray=lambda format: None)

    class Detector:
        def __init__(self, *args, **kwargs):
            pass

        def detect(self, image, *, video_id, frame_idx):
            return [SimpleNamespace(marker_id=marker, corners=[
                SimpleNamespace(px=x, py=y) for x, y in corners])
                for marker, corners in pixels.get((video_id, frame_idx), {}).items()]

    ledger = SimpleNamespace(id="ledger", frames=[SimpleNamespace(pts=n) for n in range(700)])
    clock = SimpleNamespace(
        videos={camera.label: SimpleNamespace(camera_id=camera.camera_instance_id, ledger=ledger)
                for camera in cameras},
        address=lambda video_id, ordinal: ordinal)
    video = tmp_path / "video.mp4"
    video.touch()
    monkeypatch.setattr("av.open", Container)
    monkeypatch.setattr("posetrak.detection.frame_source._stream_rotation", lambda stream: 0)
    monkeypatch.setattr("posetrak.db.db.resolve_path", lambda *_: video)
    monkeypatch.setattr("posetrak.db.sync_repository.SyncConfigRepository.load_policy",
                        lambda *_: SimpleNamespace(capture_id="cap1", clock=lambda: clock))
    monkeypatch.setattr("app.setup.wand_extrinsics.select_stationary_stop_intersections", select)
    monkeypatch.setattr("app.setup.fiducial_markers.MarkerRigDetector", Detector)
    monkeypatch.setattr("app.setup.fiducial_markers.load_marker_body_yaml",
                        lambda *_, **__: SimpleNamespace(marker_corners=body,
                                                         marker_dictionaries={}))
    monkeypatch.setattr("app.setup.box_video._load_intrinsics", lambda *_: {
        "K": cameras[0].K, "K_orig": cameras[0].K, "dist": np.zeros((1, 5)), "fisheye": False})
    monkeypatch.setattr(service, "_scan_selected_runs", lambda *_: [])

    session = create_session(tmp_path / "session.db")
    session_id = create_mocap_session(session, location="test")
    session.execute("PRAGMA foreign_keys=OFF")  # no intrinsics or file rows are needed
    session.execute("INSERT INTO captures(id,session_id,capture_number) VALUES('cap1',?,1)",
                    (session_id,))
    for camera in cameras:
        session.execute(
            "INSERT INTO camera_instances(id,camera_model_id,label) VALUES(?,'model',?)",
            (camera.camera_instance_id, camera.label))
        session.execute(
            "INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,"
            "first_video_frame,last_video_frame,actual_fps,intrinsics_calibration_id) "
            "VALUES(?,'cap1',?,'video.mp4',0,699,100,'intrinsics')",
            (camera.label, camera.camera_instance_id))
    session.execute(
        "INSERT INTO marker_body_definitions(id,name,yaml_content,created_at) "
        "VALUES('body','wand',?,'2026-01-01')",
        (yaml.safe_dump({"ground_reference": GROUND_REFERENCE}),))
    session.commit()
    yield lambda **kwargs: service.analyze_wand_capture(
        session, None, capture_id="cap1", sync_config_id="sync",
        marker_body_definition_id="body", **kwargs)
    session.close()


def test_two_camera_floor_stop_is_offered_and_leaves_the_camera_solve_unchanged(analyze):
    plain, grounded = analyze(), analyze(ground_stop="time:2.0")

    proposals = plain.diagnostics["ground_stop_proposal"]["proposals"]
    assert ["cam-0", "cam-1"] in [row["cameras"] for row in proposals]
    ground = grounded.diagnostics["ground_frame"]
    assert ground["status"] == "ready"
    assert ground["reference_stop"]["cameras"] == ["cam-0", "cam-1"]
    assert grounded.selected.diagnostics["pose_count"] == plain.selected.diagnostics["pose_count"] == 12
    for label, camera in plain.selected.calibration.cameras.items():
        solved = grounded.selected.calibration.cameras[label]
        np.testing.assert_array_equal(solved.R, camera.R)
        np.testing.assert_array_equal(solved.t, camera.t)
    # The floor is 0.25 m below the wand's join at world y = 1.0; cam-0 is at y = -0.3.
    heights = {row["camera"]: row["height_m"] for row in ground["cameras"]}
    assert heights["cam-0"] == pytest.approx(1.55, abs=1e-3)


def test_floor_stop_above_other_wand_poses_is_flagged(analyze):
    floor = analyze(ground_stop="time:2.0").diagnostics["ground_frame"]
    stool = analyze(ground_stop="time:32.0").diagnostics["ground_frame"]

    assert floor["floor_check"]["below"] == [] and "warning" not in floor["floor_check"]
    # The twelve solve poses and the other proposal were all judged.
    assert floor["floor_check"]["poses_checked"] == 13
    assert stool["status"] == "ready"
    [below] = stool["floor_check"]["below"]
    assert below["time_s"] == 2.0
    # Lowest corner of the floor-lying wand at world y = 1.2, the stool floor at 0.75.
    assert below["below_floor_m"] == pytest.approx(0.45, abs=1e-3)
    assert "probably not on the floor" in stool["floor_check"]["warning"]
