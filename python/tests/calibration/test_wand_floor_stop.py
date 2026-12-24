# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Floor stops through the capture analysis: synthetic detections, the real solver."""

import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from posetrak.calibration import wand_extrinsics as service
from posetrak.calibration.wand_ground_frame import GROUND_REFERENCE_SCHEMA, GroundFrameRefusal
from posetrak.cli.main import main
from posetrak.db.db import create_mocap_session, create_registry, create_session, open_session
from posetrak.db.trial_export import (AnchorSpec, ExportScope, export_trials,
                                      open_source_readonly, prepare_transfer)
from posetrak.db.wand_candidates import list_wand_candidates, store_wand_candidate
from tests.calibration.test_wand_extrinsics_service import _fixture
from tests.db.transfer_fixture import insert, make_fixture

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
# Frames of each period that the stationary scan sampled; the first is the one a
# proposal names as its representative frame.
SAMPLES = 8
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
def edit_frames():
    """Changes a test makes to the scanned detections, {(camera, frame): {marker: corners}}."""
    return []


@pytest.fixture()
def analyze(tmp_path, monkeypatch, edit_frames):
    """The capture analysis with video decoding, detection and timing replaced."""
    cameras, body, poses, positions = _fixture(n_cameras=3)
    pixels = {(camera, pose.frame_ordinals[camera]): markers
              for pose in poses for camera, markers in pose.observations.items()}
    times = {}
    for ordinal, (position, seen_by, start) in FLOOR_STOPS.items():
        for frame in range(ordinal, ordinal + SAMPLES):
            times[frame] = start + (frame - ordinal) * 0.5
            for camera, (_, translation) in zip(cameras, positions):
                if camera.label in seen_by:
                    pixels[camera.label, frame] = {
                        marker: cv2.projectPoints(corners + position, np.zeros(3), translation,
                                                  camera.K, np.zeros(5))[0].reshape(4, 2)
                        for marker, corners in body.items()}

    def scanned_runs(label):
        for edit in edit_frames:
            edit(pixels)
        return [SimpleNamespace(
            first_frame=ordinal, last_frame=ordinal + SAMPLES - 1,
            samples=[SimpleNamespace(frame_idx=frame, detections=[
                SimpleNamespace(marker_id=marker, corners=[
                    SimpleNamespace(px=x, py=y) for x, y in corners])
                for marker, corners in pixels[label, frame].items()])
                for frame in range(ordinal, ordinal + SAMPLES)])
            for ordinal in FLOOR_STOPS if (label, ordinal) in pixels]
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
        address=lambda video_id, ordinal: ordinal,
        time_for_frame=lambda frame: SimpleNamespace(usable=frame in times,
                                                     time_s=times.get(frame)))
    video = tmp_path / "video.mp4"
    video.touch()
    monkeypatch.setattr("av.open", Container)
    monkeypatch.setattr("posetrak.analysis.native_video.frame_rotation", lambda *_: 0)
    monkeypatch.setattr("posetrak.db.db.check_video_calibration_orientation", lambda *_: None)
    monkeypatch.setattr("posetrak.db.db.resolve_path", lambda *_: video)
    monkeypatch.setattr("posetrak.db.sync_repository.SyncConfigRepository.load_policy",
                        lambda *_: SimpleNamespace(capture_id="cap1", clock=lambda: clock))
    monkeypatch.setattr("app.setup.wand_extrinsics.select_stationary_stop_intersections", select)
    monkeypatch.setattr("app.setup.fiducial_markers.MarkerRigDetector", Detector)
    corners_by_body = {}  # revisions whose corner geometry differs from the fixture body
    monkeypatch.setattr("app.setup.fiducial_markers.load_marker_body_yaml",
                        lambda *_, rig_id=None: SimpleNamespace(
                            marker_corners=corners_by_body.get(rig_id, body),
                            marker_dictionaries={}))
    monkeypatch.setattr("app.setup.box_video._load_intrinsics", lambda *_: {
        "K": cameras[0].K, "K_orig": cameras[0].K, "dist": np.zeros((1, 5)), "fisheye": False})
    # One scan per camera and analysis, in camera order.
    labels = itertools.cycle(camera.label for camera in cameras)
    monkeypatch.setattr(service, "_scan_selected_runs", lambda *_: scanned_runs(next(labels)))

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
    def run(**kwargs):
        return service.analyze_wand_capture(
            session, None, capture_id="cap1", sync_config_id="sync",
            marker_body_definition_id="body", **kwargs)

    run.pixels, run.session, run.corners = pixels, session, corners_by_body
    yield run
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


def test_confirming_a_floor_stop_reads_the_videos_once(analyze, monkeypatch):
    scan, scans = service._scan_selected_runs, []
    monkeypatch.setattr(service, "_scan_selected_runs", lambda *a: scans.append(1) or scan(*a))
    fresh, cache = analyze(ground_stop="time:2.0"), {}
    cameras = len(scans)
    analyze(scan_cache=cache)
    import av
    monkeypatch.setattr(av.open, "decode", lambda *_: pytest.fail("a frame was read again"))
    again = analyze(ground_stop="time:2.0", scan_cache=cache)
    assert len(scans) == 2 * cameras
    assert again.diagnostics == fresh.diagnostics
    for label, camera in fresh.candidate_calibration.cameras.items():
        np.testing.assert_array_equal(again.candidate_calibration.cameras[label].t, camera.t)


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


def _keep_markers(camera, frames, markers):
    def edit(pixels):
        for frame in frames:
            pixels[camera, frame] = {m: v for m, v in pixels[camera, frame].items() if m in markers}
    return edit


def _shift_corners(camera, frames, offset_px, markers=None):
    done = []

    def edit(pixels):
        if done:
            return
        done.append(True)
        for frame in frames:
            pixels[camera, frame] = {
                m: v + offset_px if markers is None or m in markers else v
                for m, v in pixels[camera, frame].items()}
    return edit


def test_floor_pose_uses_the_whole_interval_when_one_frame_shares_a_single_marker(
        analyze, edit_frames):
    expected = analyze(ground_stop="time:2.0").diagnostics["ground_frame"]
    # The representative frame of one of the two cameras shows one marker only.
    edit_frames.append(_keep_markers("cam-0", [FLOOR], {"51"}))

    floor = analyze(ground_stop="time:2.0").diagnostics["ground_frame"]
    stool = analyze(ground_stop="time:32.0").diagnostics["ground_frame"]

    assert floor["status"] == "ready"
    assert floor["cameras"] == expected["cameras"]
    assert [row["time_s"] for row in stool["floor_check"]["below"]] == [2.0]
    assert not stool["floor_check"]["not_checked"]


def test_floor_pose_ignores_frames_in_which_the_wand_was_still_settling(analyze, edit_frames):
    expected = analyze(ground_stop="time:2.0").diagnostics["ground_frame"]
    edit_frames.append(_shift_corners("cam-0", range(FLOOR, FLOOR + 3), 12.0))

    floor = analyze(ground_stop="time:2.0").diagnostics["ground_frame"]

    assert floor["status"] == "ready"
    for row, still in zip(floor["cameras"], expected["cameras"]):
        assert row["height_m"] == pytest.approx(still["height_m"], abs=1e-6)


def test_a_stop_the_floor_check_cannot_use_is_named_with_the_reason(analyze, edit_frames):
    # Half of the frames at one place and half at another: marker 52, 53 and 56
    # have no resting position in cam-0, which leaves one shared marker.
    edit_frames.append(_shift_corners(
        "cam-0", range(FLOOR, FLOOR + SAMPLES // 2), 40.0, markers={"52", "53", "56"}))

    stool = analyze(ground_stop="time:32.0").diagnostics["ground_frame"]
    floor = analyze(ground_stop="time:2.0").diagnostics["ground_frame"]

    check = stool["floor_check"]
    assert check["below"] == [] and "warning" not in check
    [row] = check["not_checked"]
    assert (row["kind"], row["start_s"], row["end_s"]) == ("proposal", 0.0, 4.0)
    assert "fewer than two wand markers" in row["reason"]
    assert "cam-0 marker 52" in row["reason"]
    assert floor["status"] == "refused"
    assert floor["message"].startswith("Proposal 1 (0.00-4.00 s): fewer than two wand markers")


def _periods(analysis):
    return analysis.diagnostics["floor_observations"]["periods"]


def test_every_analysis_stores_the_stationary_periods_with_still_corners(analyze, edit_frames):
    edit_frames.append(_shift_corners("cam-0", range(FLOOR, FLOOR + 3), 12.0))

    floor, stool = _periods(analyze())

    assert (floor["id"], floor["start_s"], floor["end_s"]) == (1, 0.0, 4.0)
    assert (stool["id"], stool["start_s"], stool["end_s"]) == (2, 30.0, 34.0)
    assert floor["usable"] and floor["reason"] is None
    assert sorted(floor["corners"]) == ["cam-0", "cam-1"]
    assert sorted(stool["corners"]) == ["cam-0", "cam-1", "cam-2"]
    # The middle of the period is 2.0 s, the fifth scanned frame.
    assert floor["frames"]["cam-1"] == {"ordinal": FLOOR + 4, "pts": FLOOR + 4}
    assert set(floor["samples"]["cam-0"].values()) == {SAMPLES}
    # Three settling frames moved every corner of cam-0; the average ignores them.
    np.testing.assert_allclose(floor["corners"]["cam-0"]["51"],
                               analyze.pixels["cam-0", FLOOR + SAMPLES - 1]["51"])
    json.dumps(floor, allow_nan=False)


def test_a_period_whose_corners_give_no_wand_pose_is_stored_with_the_reason(analyze, edit_frames):
    edit_frames.append(_shift_corners(
        "cam-0", range(FLOOR, FLOOR + SAMPLES // 2), 40.0, markers={"52", "53", "56"}))
    # One corner of marker 51 rests in two places in cam-1.
    edit_frames.append(_shift_corners(
        "cam-1", range(FLOOR, FLOOR + SAMPLES // 2),
        np.array([[40.0], [0.0], [0.0], [0.0]]), markers={"51"}))

    floor, stool = _periods(analyze())

    assert stool["usable"]
    assert not floor["usable"]
    assert "fewer than two wand markers" in floor["reason"]
    assert "52" not in floor["corners"]["cam-0"]
    first, *others = floor["corners"]["cam-1"]["51"]
    assert first is None and None not in others
    json.dumps(floor, allow_nan=False)


@pytest.mark.parametrize("height, expected", [
    (1.0, [(0.0, 6.0)]),                # the same placement, seen by two overlapping intervals
    (0.9, [(0.0, 4.0), (2.0, 6.0)]),    # the wand moved 10 cm between them
])
def test_overlapping_intervals_are_one_period_unless_the_wand_moved(
        monkeypatch, request, height, expected):
    monkeypatch.setitem(FLOOR_STOPS, STOOL,
                        ([0.0, height, 0.0], ("cam-0", "cam-1", "cam-2"), 2.0))

    periods = _periods(request.getfixturevalue("analyze")())

    assert [(row["start_s"], row["end_s"]) for row in periods] == expected


def _stored_analysis(analyze, **kwargs):
    """Store a synthetic analysis the way the command line and the dialog do."""
    analysis = analyze(**kwargs)
    session = analyze.session
    for camera in analysis.cameras:
        session.execute(
            "INSERT OR IGNORE INTO intrinsics_calibrations"
            "(id,camera_mode_id,fx,fy,cx,cy,distortion_model,calibrated_at) "
            "VALUES(?,'mode',?,?,?,?,'pinhole','2026-01-01')",
            (camera.intrinsics_id, camera.K[0, 0], camera.K[1, 1], camera.K[0, 2],
             camera.K[1, 2]))
    session.execute("INSERT OR IGNORE INTO sync_configs(id,shot_id) VALUES('sync','cap1')")
    session.commit()
    return store_wand_candidate(
        session, session_id=session.execute("SELECT session_id FROM captures").fetchone()[0],
        capture_id="cap1", sync_config_id="sync", marker_body_definition_id="body",
        calibration=analysis.candidate_calibration, provisional=True,
        camera_instance_ids=analysis.camera_instance_ids,
        diagnostics={**analysis.diagnostics, "solver": analysis.selected.diagnostics,
                     "stops": analysis.selected.diagnostics["stops"]},
    ), analysis


def _heights(rows):
    return {row["camera"]: row["height_m"] for row in rows}


def test_choosing_the_floor_of_a_stored_candidate_matches_the_analysis(analyze):
    parent, grounded = _stored_analysis(analyze, ground_stop="time:2.0")
    camera_origin, _ = _stored_analysis(analyze)
    expected = _heights(grounded.diagnostics["ground_frame"]["cameras"])

    review, arguments = service.recompose_floor(analyze.session, camera_origin, primary=1)
    child = store_wand_candidate(analyze.session, **arguments)

    assert _heights(review["cameras"]) == pytest.approx(expected, abs=1e-6)
    ground = arguments["diagnostics"]["ground_frame"]
    assert ground["schema"] == "posetrak.wand-ground-frame.v2"
    assert (ground["derived_from"], ground["primary_period"]) == (camera_origin, 1)
    assert ground["floor_reference"]["body_revision_id"] == "body"
    assert arguments["diagnostics"]["coordinate_frame"] == "wand-ground"
    assert arguments["provisional"]
    [summary] = [row for row in list_wand_candidates(analyze.session, "cap1")
                 if row.candidate_id == child]
    assert summary.coordinate_frame == "wand-ground" and summary.applied_at is None

    # A recomposed candidate, or one already on a floor, gives the same floor again.
    for start in (child, parent):
        again = service.recompose_floor(analyze.session, start, primary=1)[0]
        assert _heights(again["cameras"]) == pytest.approx(expected, abs=1e-6)
    unchanged = service.recompose_floor(analyze.session, child, primary=1)[0]
    assert np.asarray(unchanged["T_ground_from_parent"]["R"]) == pytest.approx(
        np.eye(3), abs=1e-9)


def test_listing_and_choosing_the_raised_period(analyze):
    candidate, _ = _stored_analysis(analyze)

    listing = service.recompose_floor(analyze.session, candidate)[0]
    stool = service.recompose_floor(analyze.session, candidate, primary=2)[0]

    assert [row["kind"] for row in listing["periods"]] == ["on this floor", "raised, level"]
    assert "warning" not in listing["floor_check"]
    assert any("Consider it as the primary" in text for text in stool["warnings"])
    assert any("probably not on the floor" in text for text in stool["warnings"])
    assert stool["floor_check"]["poses_checked"] == 2
    assert "solve stops, are not" in stool["floor_check"]["scope"]
    with pytest.raises(GroundFrameRefusal, match="not on one floor"):
        service.recompose_floor(analyze.session, candidate, primary=1, secondaries=(2,))


def test_choosing_a_floor_refuses_other_wand_geometry_and_old_candidates(analyze):
    candidate, _ = _stored_analysis(analyze)
    session = analyze.session
    session.execute(
        "INSERT INTO marker_body_definitions(id,name,yaml_content,created_at) "
        "VALUES('higher','wand',?,'2026-01-02')",
        (yaml.safe_dump({"ground_reference": {**GROUND_REFERENCE, "join_to_floor_m": 0.35}}),))
    session.commit()

    def choose(**kwargs):
        return service.recompose_floor(session, candidate, primary=1, **kwargs)[0]

    # The synthetic body loader gives every revision the same corners.
    raised = _heights(choose(marker_body_definition_id="higher")["cameras"])
    assert raised["cam-0"] - _heights(choose()["cameras"])["cam-0"] == pytest.approx(0.10)

    body = _fixture(n_cameras=3)[1]
    analyze.corners["higher"] = {marker: corners * 1.01 for marker, corners in body.items()}
    with pytest.raises(GroundFrameRefusal, match="other corner geometry"):
        choose(marker_body_definition_id="higher")

    session.execute(
        "UPDATE wand_extrinsic_candidates SET diagnostics_json="
        "json_remove(diagnostics_json,'$.floor_observations')")
    with pytest.raises(GroundFrameRefusal, match="run the wand analysis again"):
        choose()


@pytest.mark.parametrize("timing", ["recorded", "policy"])
def test_a_chosen_floor_travels_with_its_capture(analyze, tmp_path, timing):
    parent, analysis = _stored_analysis(analyze)
    source, capture = analyze.session, "cap1"
    if timing == "policy":
        diagnostics = json.loads(source.execute(
            "SELECT diagnostics_json FROM wand_extrinsic_candidates").fetchone()[0])
        fixture = make_fixture(tmp_path / "policy.db")
        source, capture = open_session(fixture.path), "capture"
        for number, camera in enumerate(analysis.cameras):
            source.execute("UPDATE camera_instances SET label=? WHERE id=?",
                           (camera.label, f"camera{number}"))
        insert(source, "marker_body_definitions", id="body", name="wand", created_at="fixture",
               yaml_content=yaml.safe_dump({"ground_reference": GROUND_REFERENCE}))
        source.commit()
        parent = store_wand_candidate(
            source, session_id="session", capture_id=capture, sync_config_id=fixture.config_id,
            marker_body_definition_id="body", calibration=analysis.candidate_calibration,
            camera_instance_ids={camera.label: f"camera{number}"
                                 for number, camera in enumerate(analysis.cameras)},
            diagnostics=diagnostics, provisional=True)
    # The videos have been given another lens since the solve with "intrinsics".
    insert(source, "intrinsics_calibrations", id="later", camera_mode_id="mode", fx=600.0,
           fy=600.0, cx=640.0, cy=360.0, distortion_model="radtan", calibrated_at="later")
    source.execute("UPDATE capture_videos SET intrinsics_calibration_id='later'")
    insert(source, "marker_body_definitions", id="higher", name="wand", created_at="2026-01-02",
           yaml_content=yaml.safe_dump(
               {"ground_reference": {**GROUND_REFERENCE, "join_to_floor_m": 0.35}}))
    source.commit()
    review, arguments = service.recompose_floor(
        source, parent, primary=1, marker_body_definition_id="higher")
    child = store_wand_candidate(source, **arguments)
    path = source.execute("PRAGMA database_list").fetchone()[2]

    reader = open_source_readonly(Path(path))
    destination = create_session(tmp_path / "destination.db")
    anchor = AnchorSpec(capture_ids=[capture])
    assert prepare_transfer(reader, anchor, ExportScope.CAPTURE_ONLY).table_copy == (
        timing == "recorded")
    assert export_trials(reader, destination, anchor, scope=ExportScope.CAPTURE_ONLY).success

    assert destination.execute(
        "SELECT count(*) FROM intrinsics_calibrations WHERE id='intrinsics'").fetchone()[0] == 1
    for start in (parent, child):
        again = service.recompose_floor(
            destination, start, primary=1, marker_body_definition_id="higher")[0]
        assert _heights(again["cameras"]) == pytest.approx(
            _heights(review["cameras"]), abs=1e-6)
    reader.close()
    destination.close()


def test_set_floor_command_states_what_the_floor_check_covers(analyze):
    candidate, _ = _stored_analysis(analyze)
    database = analyze.session.execute("PRAGMA database_list").fetchone()[2]

    def run(*args):
        return CliRunner().invoke(
            main, ["--session", database, "extrinsics", "set-floor", candidate, *args])

    def count():
        return analyze.session.execute(
            "SELECT count(*) FROM wand_extrinsic_candidates").fetchone()[0]

    listing, dry = run(), run("--primary", "1")
    assert count() == 1
    stored = run("--primary", "1", "--store")
    refused = run("--primary", "1", "--floor", "2", "--store")

    for result in (listing, dry, stored):
        assert result.exit_code == 0, result.output
        assert "Floor check judged 2 stop(s)." in result.output
        assert "such as the solve stops, are not." in result.output
    assert "Period 2: 30.00-34.00 s" in listing.output and "raised, level" in listing.output
    assert "Dry run" in dry.output and "not accuracy figures" in dry.output
    assert "Unapplied candidate:" in stored.output and count() == 2
    assert refused.exit_code == 1 and "not on one floor" in refused.output
    assert run("--store").exit_code == 2


def test_a_camera_outside_every_interval_of_a_period_is_not_averaged(analyze, edit_frames):
    # cam-2 sees one marker of the floor placement, a few pixels off, but is in no
    # interval of it.
    def one_marker_in_cam_2(pixels):
        for frame in range(FLOOR, FLOOR + SAMPLES):
            pixels["cam-2", frame] = {"51": pixels["cam-0", frame]["51"] + 8.0}

    edit_frames.append(one_marker_in_cam_2)

    candidate, grounded = _stored_analysis(analyze, ground_stop="time:2.0")
    floor = _periods(grounded)[0]
    review = service.recompose_floor(analyze.session, candidate, primary=1)[0]

    assert sorted(floor["corners"]) == sorted(floor["frames"]) == ["cam-0", "cam-1"]
    assert _heights(review["cameras"]) == pytest.approx(
        _heights(grounded.diagnostics["ground_frame"]["cameras"]), abs=1e-6)


def test_the_wand_video_command_stores_an_unapplied_candidate(analyze, tmp_path):
    create_registry(tmp_path / "registry.db").close()
    analyze.session.execute("INSERT INTO sync_configs(id,shot_id,created_by) VALUES('sync','cap1','test')")
    analyze.session.commit()
    args = ["--session", str(tmp_path / "session.db"), "--registry", str(tmp_path / "registry.db"), "extrinsics",
            "wand-video", "--capture", "1", "--sync-config", "sync", "--marker-body", "body"]
    count = "SELECT count(*) FROM wand_extrinsic_candidates"

    dry = CliRunner().invoke(main, args)
    assert dry.exit_code == 0 and "pass --store" in dry.output, dry.output
    assert analyze.session.execute(count).fetchone()[0] == 0

    stored = CliRunner().invoke(main, [*args, "--ground-stop", "time:2.0", "--store"])
    assert stored.exit_code == 0, stored.output
    candidate = analyze.session.execute("SELECT extrinsic_calibration_id FROM wand_extrinsic_candidates").fetchone()[0]
    assert f"Unapplied candidate: {candidate}" in stored.output and "Ground camera cam-0: height=1.550m" in stored.output
    used = "SELECT extrinsic_calibration_id FROM captures"
    assert analyze.session.execute(used).fetchone()[0] is None

    applied = CliRunner().invoke(main, ["--session", str(tmp_path / "session.db"), "extrinsics", "apply", candidate[:8],
                                        "--allow-provisional"])
    assert applied.exit_code == 0, applied.output
    assert analyze.session.execute(used).fetchone()[0] == candidate


def test_the_floor_offset_command_makes_a_new_revision_of_the_body(tmp_path):
    session = create_session(tmp_path / "session.db")
    create_registry(tmp_path / "registry.db").close()
    session.execute("INSERT INTO marker_body_definitions(id,name,yaml_content,created_at)"
                    " VALUES('body','wand','name: wand','2026-01-01')")
    session.commit()
    result = CliRunner().invoke(main, [
        "--session", str(tmp_path / "session.db"), "--registry", str(tmp_path / "registry.db"), "extrinsics",
        "set-floor-offset", "--marker-body", "body", "--join-body", "0,0.1,0", "--leg-axis-body", "0,-1,0",
        "--hat-axis-body", "1,0,0", "--join-to-floor-m", "0.25", "--uncertainty-m", "0.002", "--method", "tape"])
    assert result.exit_code == 0, result.output
    rows = dict(session.execute("SELECT id, yaml_content FROM marker_body_definitions").fetchall())
    assert rows.pop("body") == "name: wand"
    [(new, content)] = rows.items()
    assert new in result.output
    ground = yaml.safe_load(content)["ground_reference"]
    assert (ground["join_to_floor_m"], ground["join_body_xyz_m"], ground["method"]) == (0.25, [0.0, 0.1, 0.0], "tape")
    session.close()
