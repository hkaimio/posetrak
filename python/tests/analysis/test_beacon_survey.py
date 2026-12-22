# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Beacon survey on synthetic projections of a resting T-wand and static beacons."""

import json

import cv2
from click.testing import CliRunner
import numpy as np
import pytest
import yaml

from posetrak.analysis import beacon_survey, wand_demonstrator, wand_targets
from posetrak.analysis.reusable_wand import decoder_reads_static
from posetrak.analysis.beacon_survey import (
    LEDS_PER_BANK, StillView, SurveyRefused, render_report, survey,
)
from posetrak.cli.main import main
from posetrak.data.wand import BODY_PATH
from posetrak.db.mode_readouts import USER, set_mode_readout
from tests.db.test_wand_analysis import stored_fixture  # noqa: F401 -- fixture

K = np.array([[1400.0, 0, 960], [0, 1400.0, 540], [0, 0, 1]])
DIST = np.array([-0.05, 0.01, 0, 0, 0])
SIZE = (1080, 1920)
TAG = 0.14
PITCH = 0.033
UP = np.array([0.0, 0, 1])


def _body():
    doc = yaml.safe_load(BODY_PATH.read_text(encoding="utf-8"))
    return {int(m["id"]): np.array(m["corners"], float) for m in doc["markers"]}


def _camera(angle_deg, radius=3.5, height=1.2, look_at=(0.3, 0.3, 0.2)):
    a = np.radians(angle_deg)
    centre = np.array([radius * np.cos(a), radius * np.sin(a), height])
    forward = np.asarray(look_at) - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, UP)
    right /= np.linalg.norm(right)
    R = np.array([right, np.cross(forward, right), forward])
    return centre, np.r_[cv2.Rodrigues(R)[0].ravel(), -R @ centre]


def _face(centre, normal, tag_id, bank_id):
    """A tag and its strip 14.5 cm above it, 1 cm in front; LED 0 on the tag's left."""
    normal = np.asarray(normal, float)
    right = np.cross(-normal, UP)
    h = TAG / 2
    corners = [centre + right * x + UP * y for x, y in ((-h, h), (h, h), (h, -h), (-h, -h))]
    leds = [centre + UP * 0.145 + normal * 0.01 + right * (i - 6.5) * PITCH
            for i in range(LEDS_PER_BANK)]
    return dict(tag=tag_id, bank=bank_id, centre=centre, normal=normal,
                corners=np.array(corners), leds=np.array(leds))


def _views(cameras, faces, body, shift=None, K=K, DIST=DIST):
    views = []
    for name, (centre, pose) in cameras.items():
        def project(points):
            return cv2.projectPoints(points, pose[:3], pose[3:], K, DIST)[0].reshape(-1, 2)

        corners = {k: project(q) for k, q in body.items()}
        lit = np.zeros(SIZE, np.float32)
        ys, xs = np.mgrid[0:SIZE[0], 0:SIZE[1]]
        for face in faces:
            to_camera = centre - face["centre"]
            if face["normal"] @ to_camera / np.linalg.norm(to_camera) < 0.35:
                continue  # the board hides this face
            corners[face["tag"]] = project(face["corners"])
            for x, y in project(face["leds"]) + (shift or {}).get((name, face["bank"]), 0):
                win = (abs(xs - x) < 8) & (abs(ys - y) < 8)
                lit[win] += 200 * np.exp(-((xs[win] - x) ** 2 + (ys[win] - y) ** 2) / (2 * 1.8**2))
        views.append(StillView(name, K, DIST, corners, np.minimum(lit, 255), frames=180))
    return views


def _two_banks():
    c = np.array([1.0, 0.5, 0.3])
    return [_face(c + [0.011, 0, 0], [1, 0, 0], 70, 1), _face(c - [0.011, 0, 0], [-1, 0, 0], 71, 2)]


def _survey(views, faces, **kwargs):
    return survey(views, _body(), {f["bank"]: f["tag"] for f in faces}, TAG,
                  dictionary="DICT_4X4_1000", target_id="beacon-test", provenance="synthetic",
                  **kwargs)


def _check(target, faces):
    assert target["static"] is True and target["dictionary"] == "DICT_4X4_1000"
    banks = {b["id"]: b for b in target["banks"]}
    markers = {m["id"]: np.array(m["corners"]) for m in target["markers"]}
    for face in faces:
        bank = banks[face["bank"]]
        assert bank["marker_id"] == face["tag"]
        assert np.abs(np.array(bank["points"]) - face["leds"]).max() < 0.002
        assert np.abs(markers[face["tag"]] - face["corners"]).max() < 0.002


def test_two_back_to_back_banks_are_surveyed_in_the_body_frame():
    faces = _two_banks()
    cameras = {f"cam{a}": _camera(a) for a in (0, 40, 320, 140, 180, 220)}

    views = _views(cameras, faces, _body())
    rng = np.random.default_rng(1)
    for view in views:  # single bright pixels away from the strips: noise, reflections
        view.lit[rng.integers(0, SIZE[0], 40), rng.integers(0, SIZE[1], 40)] = 255

    target, report = _survey(views, faces)

    _check(target, faces)
    assert [len(b["cameras"]) for b in report["banks"]] == [3, 3]
    assert all(b["max_residual_pitch"] < 0.05 and b["refusal"] is None for b in report["banks"])
    assert abs(report["banks"][0]["pitch_mm"][1] - 33.0) < 0.5
    assert abs(report["fitted_tag_sizes_m"][70] - TAG) < 0.002
    assert "bank 2 (marker 71)" in render_report(report)


def test_four_banks_on_two_beacons_and_a_reversed_bank():
    a, b = np.array([1.0, 0.5, 0.3]), np.array([-0.4, 1.3, 0.4])
    faces = [_face(a + [0.011, 0, 0], [1, 0, 0], 70, 1), _face(a - [0.011, 0, 0], [-1, 0, 0], 71, 2),
             _face(b + [0, 0.011, 0], [0, 1, 0], 72, 3), _face(b - [0, 0.011, 0], [0, -1, 0], 73, 4)]
    cameras = {f"cam{a}": _camera(a, radius=4.0) for a in range(0, 360, 45)}
    views = _views(cameras, faces, _body())

    target, report = _survey(views, faces)
    _check(target, faces)
    assert len(target["banks"]) == 4

    reversed_target, _ = _survey(views, faces, reversed_banks={3})
    points = {b["id"]: np.array(b["points"]) for b in reversed_target["banks"]}
    assert np.abs(points[3] - faces[2]["leds"][::-1]).max() < 0.002


def test_a_bank_seen_by_one_camera_is_refused():
    faces = _two_banks()
    cameras = {f"cam{a}": _camera(a) for a in (0, 40, 180)}

    target, report = _survey(_views(cameras, faces, _body()), faces)

    assert target is None
    assert report["banks"][1]["refusal"] == "LEDs found by 1 camera(s), 2 needed"
    assert report["banks"][0]["refusal"] is None


def test_leds_that_do_not_agree_between_cameras_are_refused():
    faces = _two_banks()
    cameras = {f"cam{a}": _camera(a) for a in (0, 40, 180, 220)}
    # One camera's LEDs one pitch (about 13 px) lower than the geometry says.
    views = _views(cameras, faces, _body(), shift={("cam40", 1): np.array([0.0, 13.0])})

    target, report = _survey(views, faces)

    assert target is None
    assert "of the pitch" in report["banks"][0]["refusal"] and "largest" in report["banks"][0]["refusal"]
    assert report["banks"][1]["refusal"] is None


def test_without_the_body_in_view_nothing_is_surveyed():
    faces = _two_banks()
    views = _views({"cam0": _camera(0)}, faces, {})
    with pytest.raises(SurveyRefused, match="marker body"):
        _survey(views, faces)


def test_survey_command_stores_the_target_where_analyze_finds_it(
        stored_fixture, tmp_path, monkeypatch):  # noqa: F811
    conn, *_ = stored_fixture
    conn.execute("UPDATE intrinsics_calibrations SET fx=1400, fy=1400, cx=960, cy=540, "
                 "matrix_original=NULL")
    set_mode_readout(conn, "mode", 7.6, USER, None)
    conn.commit()
    faces = [_two_banks()[0]]
    angles = {"v0.bin": 0, "v1.bin": 40, "v2.bin": 320}
    views = {name: _views({name: _camera(a)}, faces, _body(), DIST=np.zeros(5))[0]
             for name, a in angles.items()}
    reads = []

    def read_still(path, start_s, end_s, dictionary):
        reads.append((start_s, end_s, dictionary))
        view = views[path.replace("\\", "/").rsplit("/", 1)[-1]]
        return view.corners, view.lit, view.frames

    monkeypatch.setattr(beacon_survey, "read_still", read_still)
    session = str(tmp_path / "session.db")
    args = ["--session", session, "beacon", "calibrate", "--capture", "capt",
            "--video-start", "10", "--video-end", "11.5", "--bank", "1=70", "--marker-size", "0.14",
            "--id", "beacon-70"]

    result = CliRunner().invoke(main, args)

    assert result.exit_code == 0, result.output
    assert reads == [(10.0, 11.5, "DICT_4X4_1000")] * 3
    path = tmp_path / "session.wand-targets" / "beacon-70.json"
    target = json.loads(path.read_text(encoding="utf-8"))
    assert target["static"] is True and [b["marker_id"] for b in target["banks"]] == [70]
    assert np.abs(np.array(target["banks"][0]["points"]) - faces[0]["leds"]).max() < 0.002
    assert (tmp_path / "session.wand-targets" / "beacon-70.survey-report.json").is_file()
    assert "bank 1 (marker 70)" in result.output
    assert CliRunner().invoke(main, args).exit_code == 1  # never overwritten

    monkeypatch.setattr(wand_targets, "capture_tag_ids", lambda paths, dictionaries: {51, 70})
    requests = []

    def analyze(session, capture_id, *, request, **_):
        requests.append(request)
        raise ValueError("analysis stopped by the test")

    monkeypatch.setattr(wand_demonstrator, "analyze", analyze)
    result = CliRunner().invoke(main, ["--session", session, "sync", "analyze",
                                       "--capture", "capture"])
    assert "stored target beacon-70: 1 of its 1 markers (70) seen" in result.output
    assert requests[0]["target"]["id"] == "beacon-70"
    # The flag reaches only a decoder with the static-target mode.
    assert ("static" in requests[0]["target"]) == decoder_reads_static()
    assert requests[0]["videos"][0]["camera_model"]["readout_ms"] == 7.6
