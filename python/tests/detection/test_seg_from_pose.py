# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Mask runs made from tracked poses: seed points, the stored run, and the command."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db import seg_revisions
from posetrak.db.db import create_session
from posetrak.db.manage_person import persons_ordered_for_seg_run, resolve_seg_mask_label
from posetrak.db.skeleton_layout import SkeletonLayout
from posetrak.detection import seg_from_pose as sfp
from tests.db.deletion_session import row

PERSON_YAML = yaml.safe_dump({
    "name": "p",
    "joints": [{"name": "hips", "type": "root", "parent": None, "offset": [0, 0, 0]},
               {"name": "spine", "type": "ball", "parent": "hips", "offset": [0, 0.4, 0]},
               {"name": "head", "type": "ball", "parent": "spine", "offset": [0, 0.3, 0]},
               {"name": "f_index.01", "type": "ball", "parent": "head", "offset": [0, 0.01, 0]}],
    "markers": [],
})
OBJECT_YAML = yaml.safe_dump({
    "name": "o",
    "joints": [{"name": "root", "type": "root", "parent": None, "offset": [0, 0, 0]}],
    "markers": [{"name": "a", "parent": "root", "offset": [0, 0, 0.1]},
                {"name": "b", "parent": "root", "offset": [0, 0.5, 0.1]}],
})


def pose_stub(yaml_text, shift):
    """A pose whose every joint frame sits at its rest offset from the root plus *shift*."""
    layout = SkeletonLayout(yaml_text)
    frames, at = {}, np.array(shift, float)
    for joint in layout._joints:
        at = at + np.asarray(joint.offset)
        frames[joint.name] = np.block([[np.eye(3), at.reshape(3, 1)], [np.zeros((1, 3)), np.ones((1, 1))]])
    return SimpleNamespace(layout=layout, joint_frames=lambda t: frames if 0 <= t <= 10 else None)


CAMERA = SimpleNamespace(R=np.eye(3), t=np.zeros(3), K_orig=np.array([[1000., 0, 960], [0, 1000, 540], [0, 0, 1]]),
                         dist=np.zeros(5))


def test_a_person_is_clicked_at_bone_midpoints_without_fingers_and_a_head_above_the_head():
    points = sfp.subject_points(pose_stub(PERSON_YAML, (0, 0, 3)), "person", 1.0)
    assert np.allclose(points, [[0, 0.2, 3], [0, 0.55, 3], [0, 0.88, 3]])
    assert len(sfp.subject_points(pose_stub(PERSON_YAML, (0, 0, 3)), "person", 11.0)) == 0


def test_an_object_is_clicked_along_the_axis_of_its_markers_and_limited_to_the_capsule_around_it():
    pose = pose_stub(OBJECT_YAML, (0, 0, 3))
    points = sfp.subject_points(pose, "object", 1.0)
    assert np.allclose(points[:, 1], np.linspace(-0.1, 0.6, 7)) and np.allclose(points[:, 2], 3.1)
    limit = sfp.object_limit(pose, 1.0, CAMERA, 0.5, (960, 540))
    assert limit[310, 480] and limit[310, 486] and not limit[310, 500] and not limit[400, 480]


def test_only_points_in_front_and_inside_the_image_are_projected():
    points = np.array([[0, 0, 2.0], [0, 0, -2.0], [5.0, 0, 2.0], [0, 0, 0.1]])
    assert sfp.project(points, CAMERA, 0.5, (960, 540)) == [(480, 270)]


def test_a_seed_loses_its_specks_and_small_holes_but_not_a_large_part():
    mask = np.zeros((300, 300), np.uint8)
    mask[50:250, 50:250] = 1
    mask[100:105, 100:105] = 0           # a hole
    mask[10:13, 10:13] = 1               # a speck
    mask[270:280, 270:280] = 2           # a small subject of its own: kept
    clean = sfp.clean_seed(mask)
    assert clean[102, 102] == 1 and clean[11, 11] == 0 and clean[275, 275] == 2 and clean[60, 60] == 1


@pytest.fixture
def session(tmp_path):
    conn = create_session(tmp_path / "session.db")
    conn.row_factory = __import__("sqlite3").Row
    conn.execute("PRAGMA foreign_keys = OFF")
    row(conn, "mocap_sessions", id="s", recorded_at="2026-01-01")
    row(conn, "captures", id="capture", session_id="s", capture_number=1)
    row(conn, "marker_body_definitions", id="body", name="stick")
    row(conn, "capture_persons", id="person", capture_id="capture", name="Ann")
    row(conn, "capture_objects", id="thing", capture_id="capture", name="stick", marker_body_definition_id="body")
    row(conn, "trials", id="trial", capture_id="capture")
    row(conn, "detection_runs", id="det", shot_id="capture", sync_config_id="sync")
    row(conn, "pose_observation_sequences", id="seq", detection_run_id="det")
    for run in ("pose-person", "pose-thing"):
        row(conn, "tracking_runs", id=run, observation_sequence_id="seq", sync_config_id="sync")
    row(conn, "camera_instances", id="cam", label="front")
    row(conn, "camera_modes", id="mode", width_px=3840, height_px=2160)
    row(conn, "capture_videos", id="video", shot_id="capture", file_path="front.mp4", camera_mode_id="mode")
    conn.commit()
    return conn


@pytest.fixture
def world(monkeypatch):
    """One camera that sees everything, 10 frames a second, a decoder that returns a blank 1920 x 1080 frame."""
    native = seg_revisions.NativeMaskFrames(
        SimpleNamespace(policy=SimpleNamespace(configuration=SimpleNamespace(
            videos=[SimpleNamespace(camera_id="cam", video_id="video")])), lookup=lambda t, v: int(t * 10)),
        {"video": SimpleNamespace(frames=range(1000))})
    monkeypatch.setattr(sfp, "native_mask_frames", lambda conn, sync: native)
    monkeypatch.setattr(sfp, "load_camera_states", lambda conn, shot: {"cam": CAMERA})
    monkeypatch.setattr(sfp, "frame_range", lambda timing, video, t0, t1: (int(t0 * 10), int(t1 * 10)))
    monkeypatch.setattr(sfp, "BodyPose", lambda conn, run: pose_stub(
        PERSON_YAML if run == "pose-person" else OBJECT_YAML, (0, -0.5, 3)))
    monkeypatch.setattr("app.setup.review_frame_reader.ReviewDecoder", lambda path, ledger: SimpleNamespace(
        read=lambda ordinal: np.zeros((1080, 1920, 3), np.uint8), close=lambda: None))


def fake_seed(clicker, image, clicks, limits):
    mask = np.zeros(image.shape[:2], np.uint8)
    for label, points in clicks.items():
        xs, ys = zip(*points)
        mask[min(ys) - 3:max(ys) + 3, min(xs) - 3:max(xs) + 3] = label
    return mask


def fake_run(path, ledger, ordinal, mask, names, first, last, store, model):
    ok, png = cv2.imencode(".png", mask)
    store([(f, bytes(png)) for f in range(first, last + 1)])


def subjects(conn):
    return [sfp.SeedSubject(r["id"], r["name"], r["kind"], r["label"], f"pose-{r['id']}")
            for r in conn.execute("SELECT * FROM capture_subjects ORDER BY label")]


def test_each_subject_is_masked_under_its_registry_label_and_resolves_to_it(session, world):
    run = sfp.seg_from_pose(session, subjects(session), 1.0, 2.0, trial_id="trial", name="m", clicker=object(),
                            seed=fake_seed, run=fake_run)
    head = session.execute("SELECT * FROM seg_quality_runs WHERE id = ?", (run,)).fetchone()
    assert (head["shot_id"], head["trial_id"], head["frame_identity"], head["name"]) == (
        "capture", "trial", "native-ordinal", "m")
    assert session.execute("SELECT COUNT(*) FROM seg_quality_run_subjects").fetchone()[0] == 0
    assert (resolve_seg_mask_label(session, run, "Ann"), resolve_seg_mask_label(session, run, "stick")) == (1, 2)
    assert persons_ordered_for_seg_run(session, run) == ["Ann", ""]
    frames = [r[0] for r in session.execute("SELECT frame_idx FROM seg_masks_latest WHERE seg_quality_run_id = ?", (run,))]
    assert sorted(frames) == list(range(10, 21))
    blob = seg_revisions.mask_at(session, run, "video", 15, seg_revisions.newest_closed_revision(session, run))
    assert set(np.unique(cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_UNCHANGED))) == {0, 1, 2}


def test_a_range_is_seeded_in_windows_each_with_its_own_seed_frame(session, world):
    seeds = []

    def run(path, ledger, ordinal, mask, names, first, last, store, model):
        seeds.append((ordinal, first, last))
        fake_run(path, ledger, ordinal, mask, names, first, last, store, model)

    sfp.seg_from_pose(session, subjects(session), 1.0, 3.0, seed_every=1.0, clicker=object(), seed=fake_seed, run=run)
    assert [(first, last) for _, first, last in seeds] == [(10, 20), (20, 30)]
    assert all(first <= ordinal <= last for ordinal, first, last in seeds)


def test_the_seed_with_fewest_pieces_is_propagated(session, world):
    calls, chosen = [], []

    def scattered_first(clicker, image, clicks, limits):
        calls.append(1)
        mask = fake_seed(clicker, image, clicks, limits)
        if len(calls) == 1:
            mask[0:4, 0:4] = 1
            mask[10:14, 10:14] = 1
            mask[20:24, 20:24] = 1
        return mask

    def run(path, ledger, ordinal, mask, names, first, last, store, model):
        chosen.append(int(np.unique(cv2.connectedComponents((mask == 1).astype(np.uint8))[1]).size - 1))

    sfp.seg_from_pose(session, subjects(session), 1.0, 2.0, clicker=object(), seed=scattered_first, run=run)
    assert len(calls) == 2 and chosen == [1]


def test_a_failed_run_leaves_nothing_behind(session, world):
    def broken(*args):
        raise RuntimeError("backward: out of memory")

    with pytest.raises(RuntimeError):
        sfp.seg_from_pose(session, subjects(session), 1.0, 2.0, clicker=object(), seed=fake_seed, run=broken)
    assert session.execute("SELECT COUNT(*) FROM seg_quality_runs").fetchone()[0] == 0
    assert session.execute("SELECT COUNT(*) FROM seg_masks").fetchone()[0] == 0


def test_a_range_without_poses_is_refused(session, world):
    with pytest.raises(ValueError, match="no camera shows a subject"):
        sfp.seg_from_pose(session, subjects(session), 20.0, 21.0, clicker=object(), seed=fake_seed, run=fake_run)
    assert session.execute("SELECT COUNT(*) FROM seg_quality_runs").fetchone()[0] == 0


def test_the_command_resolves_names_and_pairs_pose_runs_with_subjects(session, world, monkeypatch, tmp_path):
    seen = {}

    def fake(conn, subjects, start, end, **kwargs):
        seen.update(subjects=subjects, start=start, end=end, **kwargs)
        return "run-1"

    monkeypatch.setattr(sfp, "seg_from_pose", fake)
    result = CliRunner().invoke(main, ["--session", str(tmp_path / "session.db"), "--json", "seg", "from-pose",
                                       "--subject", "Ann", "--pose-run", "pose-p", "--subject", "stick",
                                       "--pose-run", "pose-t", "--start", "1", "--end", "2", "--trial", "tri",
                                       "--skip-camera", "back"])
    assert result.exit_code == 0, result.output
    assert [(s.name, s.label, s.pose_run) for s in seen["subjects"]] == [
        ("Ann", 1, "pose-person"), ("stick", 2, "pose-thing")]
    assert (seen["trial_id"], seen["skip_cameras"]) == ("trial", ("back",))
    assert json.loads(result.stdout.splitlines()[-1])["seg_run"] == "run-1"
    bad = CliRunner().invoke(main, ["--session", str(tmp_path / "session.db"), "seg", "from-pose", "--subject", "Ann",
                                    "--subject", "stick", "--pose-run", "pose-p", "--start", "1", "--end", "2"])
    assert bad.exit_code != 0 and "one --pose-run per --subject" in bad.output
