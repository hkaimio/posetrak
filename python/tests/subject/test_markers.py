# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Marker calibration on the calibration trial (posetrak.subject.markers) on the refit's synthetic scene, and the
functional joint centres (posetrak.subject.joint_centres) on synthetic motion."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")

from posetrak.markers import placements  # noqa: E402
from posetrak.markers.autolabel import SlotPlacement  # noqa: E402
from posetrak.markers.review import Edit, Proposal  # noqa: E402
from posetrak.subject import markers  # noqa: E402
from posetrak.subject.joint_centres import segment_frames, sphere_centre  # noqa: E402
from tests.markers.test_refit import SCENE, TRUE, listed, refitter  # noqa: E402


def trial(r, t0=0.0, t1=6.0, proposals=None, rows=None):
    inputs = SimpleNamespace(t0=t0, t1=t1)
    return markers.Trial(inputs, "set", "pass", proposals or {}, r, rows or {})


def sure(rows=SCENE):
    """Every tracklet of the scene proposed as its true slot, sure."""
    return {key: Proposal(*key, p.first_frame, p.last_frame, true, 1.0, 40.0, "corroborated", "high")
            for (key, (p, _)), (_, _, true, *_) in zip(listed(rows).items(), rows)}


def test_each_fold_is_one_contiguous_fifth_of_the_trial_by_default():
    folds = markers.fold_ranges(10.0, 60.0)
    assert [[(r.time_start_s, r.time_end_s) for r in f] for f in folds] == [[(10.0 + 10 * i, 20.0 + 10 * i)] for i in range(5)]


def test_folds_deal_two_second_blocks_round_robin_over_the_trial():
    folds = markers.fold_ranges(0.0, 21.0, block_s=2.0)
    assert len(folds) == 5
    starts = sorted(r.time_start_s for f in folds for r in f)
    assert starts == [2.0 * i for i in range(11)] and folds[0][-1].time_end_s == 21.0
    assert [r.time_start_s for r in folds[1]] == [2.0, 12.0] and all(r.role == "score" for f in folds for r in f)


def test_a_human_decision_wins_and_only_sure_proposals_become_labels():
    r = refitter()
    proposals = sure()
    proposals["a", 2] = Proposal("a", 2, 0, 99, "q", 9.0, 1.0, "alone", "review")
    decided = [Edit("b", 1, "assign", "q", method="one")]
    labelled, counts = markers.labels(trial(r, proposals=proposals), decided)
    assert labelled["b", 1] == decided                       # the decision, not the proposal
    assert labelled["a", 1][0].slot == "p" and ("a", 2) not in labelled
    assert counts == {"human": 1, "sure": len(proposals) - 2}


def test_folds_score_a_right_fit_near_zero_and_find_the_nearest_slot():
    r = refitter()
    t = trial(r, proposals=sure())
    labelled, _ = markers.labels(t, [])
    scores = markers.fold_scores(t, labelled, folds=2, block_s=1.0)      # the scene has dots in 0-2 s and 4-6 s
    assert scores["overall"]["px"]["median"] < 0.5 and scores["overall"]["nearest"]["median"] == 1.0
    assert set(scores["slots"]) == {"p", "q"} and all(f["tracklets"] for f in scores["folds"])
    held = markers.held_out_score(t, labelled, (0.0, 1.0), markers.labelled_units(r, labelled))
    assert held["px"] < 0.5 and held["nearest"] == 1.0


def test_a_slot_seen_by_one_camera_and_one_with_a_close_runner_up_are_unsure():
    rows = [r for r in SCENE if r[0] == "a" or r[2] == "q"]
    r = refitter(rows)
    t = trial(r, proposals=sure(rows), rows={
        "p": placements.Row("p", "bone", (0.1, 0.05, 0.0), runner_up="q", runner_up_margin=0.1),
        "q": placements.Row("q", "bone", (-0.1, 0.0, 0.35), runner_up="p", runner_up_margin=2.0)})
    labelled, _ = markers.labels(t, [])
    result = r.run(labelled)
    unsure = markers.unsure_slots(t, result, markers.fold_scores(t, labelled), labelled)
    assert unsure == {"p": ["two_slots", "one_camera"]}


def test_a_slot_with_decisions_the_refit_cannot_place_says_so():
    r = refitter(saved={"p": SlotPlacement("p", "bone", TRUE["p"], None)})
    t = trial(r, proposals=sure())
    labelled = {("a", 2): [Edit("a", 2, "assign", "q", method="one")]}
    result = SimpleNamespace(placements={}, flags=[])
    scores = {"overall": {"px": {"median": None}}, "slots": {}}
    assert markers.unsure_slots(t, result, scores, labelled) == {"p": ["no_dots"], "q": ["few_decisions"]}


def test_a_shoulder_centre_comes_back_from_dots_turning_about_it():
    rng = np.random.default_rng(1)
    torso = {"chest_L": [0.1, 0.1, 0.0], "chest_R": [-0.1, 0.1, 0.0], "spine2_back": [0.0, -0.1, 0.05],
             "neck_back": [0.0, -0.05, 0.2]}
    centre = np.array([0.2, 0.0, 0.15])
    arm = {"shoulder_L": [0.05, 0.0, 0.0], "elbow_lat_L": [0.03, 0.0, -0.28], "elbow_med_L": [-0.03, 0.0, -0.28]}
    points = {n: {} for n in [*torso, *arm]}
    for b in range(400):
        a, c = 0.01 * b, np.cos(0.01 * b)
        R = np.array([[np.cos(a / 3), -np.sin(a / 3), 0], [np.sin(a / 3), np.cos(a / 3), 0], [0, 0, 1]])
        t = np.array([1.0 + 0.001 * b, 0.0, 1.0])
        swing = np.array([[1, 0, 0], [0, np.cos(1.2 * c), -np.sin(1.2 * c)], [0, np.sin(1.2 * c), np.cos(1.2 * c)]])
        abduct = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        for n, p in torso.items():
            points[n][b] = R @ p + t + rng.normal(0, 0.001, 3)
        for n, p in arm.items():
            points[n][b] = R @ (centre + abduct @ swing @ p) + t + rng.normal(0, 0.001, 3)
    frames = segment_frames(points, tuple(torso))
    assert len(frames) == 400
    # the frame is the dots' median layout, so compare the centre through one moment's world position
    local = {n: np.array([frames[b][0].T @ (x - frames[b][1]) for b, x in points[n].items()]) for n in arm}
    found, quality = sphere_centre(local)
    R0, t0 = frames[0]
    angle = 0.0
    world = R0 @ found + t0
    expected = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]) @ centre \
        + [1.0, 0.0, 1.0]
    assert np.linalg.norm(world - expected) < 0.004 and quality["residual_mm"] < 2 and quality["arc_deg"] > 40


def test_a_kept_trial_is_used_again_only_while_what_it_is_built_from_is_the_same(monkeypatch):
    rows = [placements.Row("p", "bone", (0.1, 0.0, 0.0))]
    proposals = [Proposal("a", 1, 0, 99, "p", 1.0, 40.0, "alone", "high", subject_id="s")]
    camera = SimpleNamespace(fisheye=False, K=np.eye(3), K_orig=np.eye(3), dist=np.zeros(5), R=np.eye(3), t=np.zeros(3))
    monkeypatch.setattr(markers, "load_proposals", lambda *a: proposals)
    monkeypatch.setattr(markers, "load_camera_states", lambda *a: {"a": camera})
    monkeypatch.setattr(markers.placements, "load_set", lambda *a: (None, rows))
    monkeypatch.setattr(markers, "session_path", lambda conn: "session.db")

    class Built(Exception):
        pass

    def build(*a):
        raise Built

    monkeypatch.setattr(markers, "RunClock", build)                 # what a load from scratch starts with
    monkeypatch.setattr(markers, "_kept", {})
    conn = SimpleNamespace(execute=lambda *a: SimpleNamespace(fetchone=lambda: ("sync",)))
    inputs = SimpleNamespace(dot_run="dots", pose_run="pose", skeleton_id="k", capture_id="c", person_id="s")
    kept = markers.Trial(inputs, "set", "pass", {("a", 1): proposals[0]}, SimpleNamespace(states={"a": camera}),
                         {"p": rows[0]})

    markers.keep_trial(conn, kept)
    assert markers.load_trial(conn, inputs, "set", "pass").refitter is kept.refitter
    with pytest.raises(Built):                                       # taken: not shared by two users
        markers.load_trial(conn, inputs, "set", "pass")

    monkeypatch.setattr(markers, "module_slots", lambda *a: {})
    for change in (lambda: setattr(inputs, "pose_run", "new pose"),
                   lambda: rows.__setitem__(0, placements.Row("p", "bone", (0.1, 0.0, 0.0), locked=True)),
                   lambda: setattr(camera, "t", np.ones(3))):
        markers.keep_trial(conn, kept)
        kept = markers.replace(kept, inputs=SimpleNamespace(**vars(inputs)))
        markers.keep_trial(conn, kept)
        change()
        with pytest.raises(Built):
            markers.load_trial(conn, inputs, "set", "pass")


def test_a_decision_refits_only_the_slot_whose_labelled_dots_changed_and_as_a_fresh_refitter_would():
    used, fresh = refitter(), refitter()
    labelled, _ = markers.labels(trial(used, proposals=sure()), [])
    markers.fold_scores(trial(used, proposals=sure()), labelled, folds=2, block_s=1.0)
    used.run(labelled)
    before = {slot: list(kept) for slot, kept in used._fits.items()}
    key = next(k for k, edits in labelled.items() if edits[0].slot == "p")
    changed = {k: v for k, v in labelled.items() if k != key}
    again, new = used.run(changed), fresh.run(changed)
    assert list(used._fits["q"])[-1] in before["q"]                # reused
    assert list(used._fits["p"])[-1] not in before["p"]
    assert again.flags == new.flags and again.proposals == new.proposals
    for slot, placed in new.placements.items():
        np.testing.assert_allclose(again.placements[slot].placement.offset, placed.placement.offset)


def test_a_timing_is_loaded_once_within_a_job_and_again_in_the_next(monkeypatch):
    from posetrak.calibration import session_cameras

    monkeypatch.setattr(session_cameras, "_load_timing", lambda *a: object())
    with session_cameras.reused_timings():
        first = session_cameras.load_timing("conn", "capture", "sync")
        assert session_cameras.load_timing("conn", "capture", "sync") is first
        assert session_cameras.load_timing("conn", "capture", "newer sync") is not first
    with session_cameras.reused_timings():
        assert session_cameras.load_timing("conn", "capture", "sync") is not first
