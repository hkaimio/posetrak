# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""One-camera walkaround survey of a static beacon on synthetic projections and a rendered video."""

import json

import cv2
from click.testing import CliRunner
import numpy as np

from app.setup.extrinsics_solver import CamCalibState
from posetrak.analysis.beacon_survey import (
    Walkaround, edge_width_px, read_walkaround, render_walkaround_report, survey_walkaround, walk_leds,
)
from posetrak.calibration.session_cameras import Intrinsics
from posetrak.calibration.video_marker_body import FrameObservation
from posetrak.cli import marker_body
from posetrak.cli.main import main
from posetrak.sync.qualification_text import survey_note
from tests.analysis.test_beacon_survey import TAG, UP, _face

K = np.array([[1400.0, 0, 960], [0, 1400.0, 540], [0, 0, 1]])
CENTRE = np.array([0.0, 0, 1.2])
ANCHOR = 0.14


def _faces():
    return [_face(CENTRE + [0.011, 0, 0], [1, 0, 0], 70, 1),
            _face(CENTRE - [0.011, 0, 0], [-1, 0, 0], 71, 2)]


def _anchors():
    """Four markers on the diagonals, 0.35 m out, facing out: they link the two faces."""
    out = {}
    for i, a in enumerate((45, 135, 225, 315)):
        n = np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0])
        right = np.cross(-n, UP)
        c = CENTRE + 0.35 * n - [0, 0, 0.3]
        h = ANCHOR / 2
        out[90 + i] = dict(normal=n, centre=c, corners=np.array(
            [c + right * x + UP * y for x, y in ((-h, h), (h, h), (h, -h), (-h, -h))]))
    return out


def _pose(angle_deg, radius=1.6, height=1.4, look_at=CENTRE + [0, 0, -0.1]):
    a = np.radians(angle_deg)
    centre = np.array([radius * np.cos(a), radius * np.sin(a), height])
    forward = look_at - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, UP)
    right /= np.linalg.norm(right)
    R = np.array([right, np.cross(forward, right), forward])
    return centre, R, -R @ centre


def _visible(normal, at, centre):
    to_camera = centre - at
    return normal @ to_camera / np.linalg.norm(to_camera) > 0.35


def _project(points, R, t, k=K):
    cam = points @ R.T + t
    return (cam @ k.T)[:, :2] / cam[:, 2:]


def _walk(angles, faces, anchors, binding=None, noise=0.25, seed=0):
    """Projected sightings: tags and anchors facing the camera, and their banks' LEDs."""
    rng = np.random.default_rng(seed)
    binding = binding or {f["bank"]: f["tag"] for f in faces}
    walk = Walkaround([], [], sampled=len(angles))
    for i, a in enumerate(angles):
        centre, R, t = _pose(a)
        markers, leds = {}, {}
        for face in faces:
            if _visible(face["normal"], face["centre"], centre):
                markers[str(face["tag"])] = _project(face["corners"], R, t) + rng.normal(0, noise, (4, 2))
                for bank, tag in binding.items():
                    if tag == face["tag"]:
                        leds[bank] = _project(face["leds"], R, t) + rng.normal(0, noise, (14, 2))
        for k, anchor in anchors.items():
            if _visible(anchor["normal"], anchor["centre"], centre):
                markers[str(k)] = _project(anchor["corners"], R, t) + rng.normal(0, noise, (4, 2))
        if markers:
            walk.frames.append(FrameObservation(i, markers))
            walk.leds.append(leds)
    return walk


def _in_tag_frame(points, corners):
    """Points in the frame of the tag with these world corners (x right, y up, z out)."""
    x = corners[1] - corners[0]
    y = corners[0] - corners[3]
    x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
    R = np.array([x, y, np.cross(x, y)])
    return (np.asarray(points) - corners.mean(0)) @ R.T


def _survey(walk, faces, binding=None, **kwargs):
    binding = binding or {f["bank"]: f["tag"] for f in faces}
    return survey_walkaround(walk, K, binding, TAG, dictionary="DICT_4X4_1000",
                             anchors={k: ANCHOR for k in range(90, 94)}, target_id="walk-test",
                             provenance="synthetic", **kwargs)


def test_a_walk_around_two_back_to_back_banks_recovers_them_in_the_first_tags_frame():
    faces = _faces()
    walk = _walk(np.arange(0, 360, 2.0), faces, _anchors())

    target, report = _survey(walk, faces)

    assert target is not None, render_walkaround_report(report)
    assert target["static"] is True and target["schema"] == "sync-device.wand-target.v1"
    reference = faces[0]["corners"]
    markers = {m["id"]: np.array(m["corners"]) for m in target["markers"]}
    assert sorted(markers) == [70, 71]  # anchors are not part of the target
    for face in faces:
        assert np.abs(markers[face["tag"]] - _in_tag_frame(face["corners"], reference)).max() < 0.002
        bank = next(b for b in target["banks"] if b["id"] == face["bank"])
        assert bank["marker_id"] == face["tag"]
        assert np.abs(np.array(bank["points"]) - _in_tag_frame(face["leds"], reference)).max() < 0.002
    for b in report["banks"]:
        assert b["refusal"] is None and b["max_residual_pitch"] < 0.1
        assert b["spread_deg"] > 100 and b["frames_used"] >= 40
        assert abs(b["pitch_mm"][1] - 33.0) < 0.5
    assert report["reference_tag"] == 70
    assert "bank 2 (marker 71)" in render_walkaround_report(report)


def test_a_reversed_bank_and_sightings_of_something_else():
    faces = _faces()
    walk = _walk(np.arange(0, 360, 2.0), faces, _anchors())
    rng = np.random.default_rng(3)
    for leds in walk.leds[::5]:  # a reflection taken for the strip in every fifth frame
        if 1 in leds:
            leds[1] = leds[1] + rng.normal(0, 40, (14, 2))

    target, report = _survey(walk, faces, reversed_banks={2})

    assert target is not None, render_walkaround_report(report)
    points = {b["id"]: np.array(b["points"]) for b in target["banks"]}
    reference = faces[0]["corners"]
    assert np.abs(points[1] - _in_tag_frame(faces[0]["leds"], reference)).max() < 0.002
    assert np.abs(points[2] - _in_tag_frame(faces[1]["leds"][::-1], reference)).max() < 0.002
    bank = report["banks"][0]
    assert bank["frames_used"] < bank["frames_found"] - bank["frames_steep"] - 8


def _loose_end(shift, share=0.1):
    """A walk in which the last two LEDs of bank 1 are *shift* pitches along the row in a *share* of its frames."""
    faces = _faces()
    walk = _walk(np.arange(0, 360, 2.0), faces, _anchors())
    seen = [leds for leds in walk.leds if 1 in leds]
    for leds in seen[::round(1 / share)]:
        leds[1] = leds[1].copy()
        leds[1][12:] += shift * (leds[1][13] - leds[1][12])
    return walk, faces


def test_a_loose_strip_end_is_named_and_accepted_only_when_asked_and_not_too_large():
    walk, faces = _loose_end(0.32)
    target, report = _survey(walk, faces)
    assert target is None and report["banks"][1]["refusal"] is None
    bank = report["banks"][0]
    text = render_walkaround_report(report)
    assert "bank 1 (marker 70)" in text and "LED 12 (median 0.0" in text and "95th percentile 0.2" in text
    assert "LED 11" not in bank["refusal"] and "Possible causes to check" in bank["refusal"]
    assert len(bank["led_error_pitch"]) == 14 and not bank["over_limit"]

    target, report = _survey(walk, faces, accept_led_error=True)
    assert "ACCEPTED over the normal limit" in render_walkaround_report(report)
    assert survey_note(target).endswith("over the normal limit of 0.25 of the LED spacing: bank 1 0.27.")
    clean, _ = _survey(_walk(np.arange(0, 360, 2.0), faces, _anchors()), faces, accept_led_error=True)
    assert survey_note(clean) is None and clean["provenance"] == "synthetic"

    walk, faces = _loose_end(0.40)
    target, report = _survey(walk, faces, accept_led_error=True)
    assert target is None and "more than 0.3:" in report["banks"][0]["refusal"]


def _view_deg(frame, step=2.0):
    """Degrees of a frame of a full walk off the normal of bank 1's tag."""
    ray = _pose(frame * step)[0] - _faces()[0]["corners"].mean(0)
    return np.degrees(np.arccos(ray[0] / np.linalg.norm(ray)))


def test_an_error_only_in_steep_views_neither_refuses_the_survey_nor_moves_the_leds():
    faces = _faces()
    angles = np.arange(0, 360, 2.0)
    clean, _ = _survey(_walk(angles, faces, _anchors()), faces)

    def turned(from_deg):
        """The row of bank 1 turned about its first LED, by 0.45 pitch at its end, in views from *from_deg*."""
        walk, count = _walk(angles, faces, _anchors()), 0
        for frame, leds in zip(walk.frames, walk.leds):
            if 1 in leds and _view_deg(frame.frame) > from_deg:
                along = (leds[1][13] - leds[1][0]) / 13
                leds[1] = leds[1] + np.linspace(0, 0.45, 14)[:, None] * [-along[1], along[0]]
                count += 1
        return walk, count

    walk, steep = turned(60)
    target, report = _survey(walk, faces)
    assert target is not None, render_walkaround_report(report)
    bank = report["banks"][0]
    assert bank["frames_steep"] == steep > 4 and bank["max_residual_pitch"] < 0.1
    assert target["banks"][0]["points"] == clean["banks"][0]["points"]
    assert f"{steep} left out (more than 60 deg off the marker's face)" in render_walkaround_report(report)

    target, report = _survey(turned(45)[0], faces)  # the same error where cameras stand
    assert target is None and "LED reprojection error" in report["banks"][0]["refusal"]


def test_a_bank_seen_only_from_the_side_is_refused():
    faces = _faces()
    walk = _walk(np.arange(0, 360, 2.0), faces, _anchors())
    for frame, leds in zip(walk.frames, walk.leds):
        if _view_deg(frame.frame) <= 60:
            leds.pop(1, None)
    target, report = _survey(walk, faces)
    assert target is None
    assert report["banks"][0]["refusal"] == "LEDs found in 0 frame(s) at most 60 deg off the marker's face, 8 needed"


def test_a_refused_survey_keeps_its_report_and_no_target(tmp_path, monkeypatch):
    from posetrak.analysis import beacon_survey
    from posetrak.analysis.wand_targets import stored_targets

    walk, _ = _loose_end(0.32)
    state = CamCalibState(video_id="intr", label="intr", K=K, K_orig=K, dist=np.zeros(5), fisheye=False)
    monkeypatch.setattr(marker_body, "_find_intrinsics",
                        lambda obj, session, calibration: Intrinsics(state, None, None, "intr"))
    monkeypatch.setattr(beacon_survey, "read_walkaround", lambda *args, **kwargs: walk)
    session, video = tmp_path / "session.db", tmp_path / "walk.mp4"
    session.write_bytes(b"")
    video.write_bytes(b"")
    args = ["--session", str(session), "beacon", "calibrate-video", "--video", str(video), "--intrinsics", "intr",
            "--bank", "1=70", "--bank", "2=71", "--marker-size", str(TAG),
            "--anchor-markers", ",".join(f"{k}:{ANCHOR}" for k in range(90, 94)), "--id", "walk-70"]
    refused = CliRunner().invoke(main, args)
    kept = tmp_path / "session.wand-targets" / "walk-70.survey-report.json"
    assert refused.exit_code == 1 and "Survey refused (bank 1)" in refused.output
    assert str(kept) in refused.output and "--accept-led-error" in refused.output
    assert json.loads(kept.read_text(encoding="utf-8"))["banks"][0]["refusal"]
    assert not stored_targets(session) and list(kept.parent.iterdir()) == [kept]

    accepted = CliRunner().invoke(main, [*args, "--accept-led-error"])
    assert accepted.exit_code == 0, accepted.output
    assert ["bank 1 0.27" in survey_note(t) for _, t in stored_targets(session)] == [True]


def test_faces_that_no_frame_links_are_refused():
    faces = _faces()
    walk = _walk(np.arange(0, 360, 2.0), faces, {})

    target, report = _survey(walk, faces)

    assert target is None
    assert report["banks"][0]["refusal"] is None
    assert "not linked to marker 70" in report["banks"][1]["refusal"]


def test_too_narrow_a_walk_is_refused():
    faces = _faces()
    walk = _walk(np.arange(0, 8, 0.25), faces, _anchors())

    target, report = _survey(walk, faces)

    assert target is None
    assert "direction" in report["banks"][0]["refusal"]


def test_a_bank_bound_to_the_wrong_tag_is_refused():
    faces = _faces()
    # Bank 2 bound to an anchor, which has no LEDs beside it.
    walk = _walk(np.arange(0, 360, 2.0), faces, _anchors(), binding={1: 70, 2: 91})
    target, report = _survey(walk, faces, binding={1: 70, 2: 91})
    assert target is None
    assert report["banks"][1]["refusal"] == "LEDs found in 0 frame(s), 8 needed"

    # The row found beside tag 71 is another one's, a metre away.
    far = [dict(f) for f in faces]
    far[1]["leds"] = far[1]["leds"] + [0, 0, 1.0]
    target, report = _survey(_walk(np.arange(0, 360, 2.0), far, _anchors()), far)
    assert target is None
    assert "not this marker's bank" in report["banks"][1]["refusal"]


def test_edge_width_tells_a_blurred_tag():
    image = np.full((200, 200), 255, np.uint8)
    image[50:150, 50:150] = 0
    quad = np.array([[45, 45], [155, 45], [155, 155], [45, 155]], float)
    sharp = edge_width_px(image, quad)
    blurred = edge_width_px(cv2.blur(image, (9, 1)), quad)
    assert sharp < 2.5 < 6 < blurred


# ------------------------------------------------------------------ rendered video

RK = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])
SIZE = (720, 1280)


def _paint_quad(frame, image, corners):
    s = image.shape[0]
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [s, 0], [s, s], [0, s]]), np.float32(corners))
    warped = cv2.warpPerspective(image, H, frame.shape[1::-1], flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full_like(image, 255), H, frame.shape[1::-1])
    frame[mask > 127] = warped[mask > 127]


def _render(path, angles, faces, anchors):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, SIZE[::-1])
    ys, xs = np.mgrid[0:SIZE[0], 0:SIZE[1]]
    white = np.full((60, 60), 255, np.uint8)
    for a in angles:
        centre, R, t = _pose(a)
        frame = np.full(SIZE, 90, np.uint8)
        frame[:, ::40] = 140  # some background structure
        things = [(f["tag"], f["normal"], f["centre"], f["corners"], f["leds"]) for f in faces]
        things += [(k, v["normal"], v["centre"], v["corners"], None) for k, v in anchors.items()]
        for tag, normal, at, corners, leds in things:
            if not _visible(normal, at, centre):
                continue
            margin = at + (corners - corners.mean(0)) * 1.4
            _paint_quad(frame, white, _project(margin, R, t, RK))
            _paint_quad(frame, cv2.aruco.generateImageMarker(dictionary, tag, 120),
                        _project(corners, R, t, RK))
            if leds is not None:
                for x, y in _project(leds, R, t, RK):
                    win = (abs(xs - x) < 7) & (abs(ys - y) < 7)
                    spot = 255 * np.exp(-((xs[win] - x) ** 2 + (ys[win] - y) ** 2) / (2 * 1.6 ** 2))
                    frame[win] = np.maximum(frame[win], spot.astype(np.uint8))
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()


def test_walkaround_command_surveys_a_rendered_video(tmp_path, monkeypatch):
    faces = _faces()
    video = tmp_path / "walk.mp4"
    _render(video, np.arange(0, 360, 3.0), faces, _anchors())
    state = CamCalibState(video_id="intr", label="intr", K=RK, K_orig=RK, dist=np.zeros(5), fisheye=False)
    monkeypatch.setattr(marker_body, "_find_intrinsics",
                        lambda obj, session, calibration: Intrinsics(state, 1280, 720, "intr"))
    session = tmp_path / "session.db"
    session.write_bytes(b"")
    args = ["--session", str(session), "beacon", "calibrate-video", "--video", str(video),
            "--intrinsics", "intr", "--bank", "1=70", "--bank", "2=71", "--marker-size", str(TAG),
            "--anchor-markers", "90,91,92,93", "--stride", "1", "--workers", "2", "--id", "walk-70"]

    result = CliRunner().invoke(main, args)

    assert result.exit_code == 0, result.output
    path = tmp_path / "session.wand-targets" / "walk-70.json"
    target = json.loads(path.read_text(encoding="utf-8"))
    reference = faces[0]["corners"]
    for face in faces:
        bank = next(b for b in target["banks"] if b["id"] == face["bank"])
        error = np.abs(np.array(bank["points"]) - _in_tag_frame(face["leds"], reference)).max()
        assert error < 0.0033, error  # a tenth of the pitch
    assert (tmp_path / "session.wand-targets" / "walk-70.survey-report.json").is_file()
    assert "bank 2 (marker 71)" in result.output



def test_a_bright_edge_beside_the_row_is_not_taken_for_it():
    image = np.full((600, 900, 3), 40, np.uint8)
    quad = np.array([[400, 300], [500, 300], [500, 400], [400, 400]], float)
    leds = np.array([[300 + 23.5 * i, 250.0] for i in range(14)])
    for x, y in leds:
        cv2.circle(image, (int(x), int(y)), 3, (255, 180, 120), -1)
    cv2.line(image, (150, 225), (750, 215), (220, 255, 255), 4)  # a lit plank edge, brighter
    found = walk_leds(image, {70: quad}, {1: 70})
    assert np.abs(found[1] - leds).max() < 1.0


# ------------------------------------------------------------------ LED rows in single frames

QUAD = np.array([[400, 300], [500, 300], [500, 400], [400, 400]], float)


def _strip(image, leds, *, core=(255, 255, 255), glow=None):
    """LEDs as round white cores, optionally in a glowing diffuser band along the row."""
    if glow is not None:
        cv2.line(image, tuple(np.rint(leds[0]).astype(int)), tuple(np.rint(leds[-1]).astype(int)),
                 glow, 14)
    for x, y in leds:
        cv2.circle(image, (int(round(x)), int(round(y))), 4, core, -1)
    return cv2.GaussianBlur(image, (0, 0), 0.8)


def _tag(image, quad, tag=70):
    gray = np.full(image.shape[:2], 0, np.uint8)
    gray[:] = image[..., 0]
    margin = quad.mean(0) + (quad - quad.mean(0)) * 1.4
    _paint_quad(gray, np.full((60, 60), 255, np.uint8), margin)
    _paint_quad(gray, cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000), tag, 120), quad)
    image[:] = gray[..., None]


def test_a_row_below_its_tag_and_beside_another_tag_is_found():
    image = np.full((700, 1000, 3), 40, np.uint8)
    leds = np.array([[300 + 23.5 * i, 470.0] for i in range(14)])
    other = QUAD + [330, 190]  # a room marker nearer to the row's right end than its own tag
    _tag(image, QUAD)
    _tag(image, other, 65)
    image = _strip(image, leds)
    found = walk_leds(image, {70: QUAD, 65: other}, {1: 70})
    assert np.abs(found[1] - leds).max() < 1.0


def test_leds_in_a_diffuser_that_saturates_the_brightest_channel():
    image = np.full((600, 900, 3), 40, np.uint8)
    leds = np.array([[300 + 23.5 * i, 250.0] for i in range(14)])
    image = _strip(image, leds, glow=(255, 110, 90))  # blue, saturated between the LEDs
    found = walk_leds(image, {70: QUAD}, {1: 70})
    assert np.abs(found[1] - leds).max() < 1.0


def test_a_row_not_along_its_tag_is_not_taken_for_it():
    image = np.full((600, 900, 3), 40, np.uint8)
    leds = np.array([[300 + 18.0 * i, 470.0 - 13.0 * i] for i in range(14)])  # 36 degrees off
    image = _strip(image, leds)
    assert walk_leds(image, {70: QUAD}, {1: 70}) == {}


def test_a_dim_end_cap_is_left_out_but_a_fifteenth_led_refuses_the_row():
    leds = np.array([[300 + 23.5 * i, 250.0] for i in range(14)])
    image = np.full((600, 900, 3), 40, np.uint8)
    cv2.circle(image, (int(300 - 23.5), 250), 4, (170, 170, 170), -1)  # the strip's end cap
    image = _strip(image, leds)
    found = walk_leds(image, {70: QUAD}, {1: 70})
    assert np.abs(found[1] - leds).max() < 1.0

    image = np.full((600, 900, 3), 40, np.uint8)
    image = _strip(image, np.r_[leds, [[300 + 23.5 * 14, 250.0]]])
    assert walk_leds(image, {70: QUAD}, {1: 70}) == {}


def test_reading_in_several_processes_gives_what_one_reads(tmp_path):
    faces = _faces()
    video = tmp_path / "walk.mp4"
    _render(video, np.arange(0, 360, 9.0), faces, _anchors())
    state = CamCalibState(video_id="intr", label="intr", K=RK, K_orig=RK, dist=np.zeros(5), fisheye=False)
    args = (video, state, {1: 70, 2: 71}, {70, 71, 90, 91, 92, 93}, "DICT_4X4_1000")

    one = read_walkaround(*args, stride=2, workers=1)
    two = read_walkaround(*args, stride=2, workers=2)

    assert (one.sampled, one.blurred, one.without_tags) == (two.sampled, two.blurred, two.without_tags)
    assert one.sampled == 20
    assert [f.frame for f in one.frames] == [f.frame for f in two.frames]
    for a, b in zip(one.leds, two.leds):
        assert sorted(a) == sorted(b)
        assert all(np.allclose(a[k], b[k]) for k in a)
