# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Several subjects over the same dots: a proposal pass over all of them, their review, truth and
scores, and the rules of a run that tracks one. On the scene of the refit tests, with a person that
has the slots p and q and an object, riding on the same bone, that has slots q and r."""

import json
import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from click.testing import CliRunner

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("cv2")
pytest.importorskip("PySide6")

from app.ui import dot_timeline, dot_timeline_subjects  # noqa: E402
from posetrak.cli import markers as cli_markers  # noqa: E402
from posetrak.cli.main import main  # noqa: E402
from posetrak.markers import calibrate, placements, proposals, scores, truth  # noqa: E402
from posetrak.markers.joint import slot_keys  # noqa: E402
from posetrak.markers.review import Edit, add_edit, load_edits, load_proposals, tracklet_rules  # noqa: E402
from tests.db.deletion_session import row  # noqa: E402
from tests.markers.test_refit import SCENE, STATES, TRUE, Pose, dots, listed  # noqa: E402
from tests.markers.test_truth_scores import FILE, RunClock, freeze, imported, session, tracklets  # noqa: E402,F401

R = np.array([0.05, -0.20, 0.15])
# tracklet 5 is the object's dot on r in the first range, tracklet 6 one 20 px beside it in the second
EXTRA = {("a", 5): dots("a", R, 0, 99), ("a", 6): {f: (x + 20.0, y) for f, (x, y) in dots("a", R, 200, 299).items()}}


def all_tracklets(conn, run, svid, lo, hi):
    out = tracklets(conn, run, svid, lo, hi)
    for (cam, tid), frames in EXTRA.items():
        if cam == svid and (inside := {f: xy for f, xy in frames.items() if lo <= f <= hi}):
            out[tid] = inside
    return out


@pytest.fixture
def joint(session, monkeypatch):
    conn, base, path = session
    conn.execute("DELETE FROM dot_assignment_edits")
    row(conn, "capture_objects", id="obj", capture_id="capture", name="stick")
    conn.commit()
    person = imported(conn, base)
    held = placements.import_attachment(conn, yaml.safe_dump({**FILE, "markers": [
        {"name": n, "parent_joint": "bone", "offset": [float(v) for v in o]} for n, o in (("q", -R), ("r", R))]}),
        "obj", base, fitted_on=("dots", "pose", 0.0, 2.0))

    class Timing:
        sync = RunClock.sync
        svid_by_cam = {c: c for c in STATES}

    for module in (proposals, dot_timeline, truth, scores):
        monkeypatch.setattr(module, "collect_tracklets", all_tracklets)
    for module in (proposals, dot_timeline_subjects):
        monkeypatch.setattr(module, "load_camera_states", lambda *_: STATES)
        monkeypatch.setattr(module, "BodyPose", lambda *_: Pose())
    monkeypatch.setattr(proposals, "load_run_timing", lambda *_: (Timing.sync, Timing.svid_by_cam))
    monkeypatch.setattr(proposals, "frame_range", lambda sync, svid, t0, t1: (int(t0 * 50), int(t1 * 50)))
    monkeypatch.setattr(dot_timeline, "RunClock", RunClock)
    monkeypatch.setattr(dot_timeline, "rest_positions", lambda *a: {})
    monkeypatch.setattr(dot_timeline_subjects, "rest_positions", lambda *a: {})
    monkeypatch.setattr(dot_timeline_subjects.fit, "catalog_priors", lambda pose, slots: {})
    monkeypatch.setattr(proposals.sets, "same_bones", lambda *_: True)
    monkeypatch.setattr(dot_timeline_subjects, "same_bones", lambda *_: True)
    monkeypatch.setattr(proposals, "capture_of", lambda *_: "capture")
    proposal_set, rows = proposals.propose_from_sets(conn, [person, held], "dots", ["pose"], 0.0, 6.0,
                                                     max_costs=[120.0, 40.0])
    return conn, base, person, held, proposal_set, {(r.camera_id, r.tracklet_id): r for r in rows}


def test_marker_names_shared_by_subjects_get_the_subject_in_their_key():
    keys = slot_keys({"1": ["p", "q"], "2": ["q", "r"]}, {"1": "Ann", "2": "stick"})
    assert keys == {("1", "p"): "p", ("1", "q"): "Ann/q", ("2", "q"): "stick/q", ("2", "r"): "r"}


def test_one_pass_gives_each_tracklet_one_slot_among_those_of_all_subjects(joint):
    conn, _, person, held, proposal_set, found = joint
    assert (found["a", 1].subject_id, found["a", 1].slot, found["a", 1].placement_set_id) == ("person", "p", person)
    assert (found["a", 5].subject_id, found["a", 5].slot, found["a", 5].placement_set_id) == ("obj", "r", held)
    # 20 px off: within the sure limit of a person, not of a rigid object
    assert found["a", 6].slot == "r" and found["a", 6].check_reason == "far"
    assert len(found) == len(listed(SCENE)) + 2
    passes = conn.execute("SELECT subject_id, placement_set_id, max_cost_px, sure_limit_px FROM dot_proposal_passes"
                          " WHERE proposal_set=? ORDER BY subject_id", (proposal_set,)).fetchall()
    assert [tuple(r) for r in passes] == [("obj", held, 40.0, 10.0), ("person", person, 120.0, 10.0)]
    assert {(p.subject_id, p.slot) for p in load_proposals(conn, "dots")} >= {("person", "q"), ("obj", "r")}
    with pytest.raises(ValueError, match="two placement sets of one subject"):
        proposals.propose_from_sets(conn, [person, person], "dots", ["pose"], 0.0, 6.0)


def test_a_tracklet_off_the_mask_gets_no_slot_of_the_masked_subject(joint, monkeypatch):
    conn, _, person, held, *_ = joint
    monkeypatch.setattr(proposals, "SubjectMasks", lambda *a, **k: object())
    monkeypatch.setattr(proposals, "filter_tracklets", lambda found, *a, **k: ({5: None} if 5 in found else {}, None))
    subjects = [proposals.Subject(s, s, [proposals.SlotPlacement(r.marker_name, r.parent_joint, np.array(r.offset), None)
                                         for r in placements.load_set(conn, i)[1]], "pose", mask_label=label)
                for s, i, label in (("person", person, 1), ("obj", held, None))]
    rows = proposals.propose_subjects(conn, "capture", "dots", "seg", subjects, 0.0, 6.0)
    assert {r.subject_id for r in rows if r.tracklet_id != 5} <= {"obj", None}


def test_the_review_names_subject_and_slot_and_walks_the_shown_subjects(joint):
    conn, _, person, held, *_ = joint
    # a decision made when the object was reviewed alone names no subject
    add_edit(conn, "trial", "dots", Edit("b", 2, "assign", "p"))
    data = dot_timeline_subjects.JointReviewData(conn, "trial", "dots", [("person", None), ("obj", None)])
    assert data.groups == {"Ann · bone": ["p", "Ann/q"], "stick · bone": ["stick/q", "r"]}
    q, r = data.tracklets["a"][2], data.tracklets["a"][5]
    assert (q.proposal.slot, r.proposal.slot) == ("Ann/q", "r")
    data.decide(q, (0, 99), "assign", "Ann/q")
    data.decide(r, (0, 99), "assign", "r")
    stored = {(e.camera_id, e.tracklet_id): (e.subject_id, e.slot) for e in load_edits(conn, "trial", "dots")}
    assert stored == {("b", 2): (None, "p"), ("a", 2): ("person", "q"), ("a", 5): ("obj", "r")}
    data.clear(r)
    data.undo_last()
    assert data.slot_at(r, 50) == ("r", "edit") and data.slot_at(q, 50) == ("Ann/q", "edit")
    data.show_subject("person", False)
    assert data.next_part("a", None)[0].proposal.slot in ("stick/q", "r")
    assert not data.group_visible("Ann · bone")

    for cam in ("b", "c"):
        data.decide(data.tracklets[cam][1], (0, 99), "assign", "p")
    data.apply_refit(data.refitter().run(data.edits_by_key(), data.ranges))
    new_sets, saved = data.save_refit()
    heads = [placements.load_set(conn, s)[0] for s in new_sets.split(", ")]
    assert {(h.subject_id, h.parent_id) for h in heads} == {("person", person), ("obj", held)}
    rows = {(p.camera_id, p.tracklet_id): p for p in load_proposals(conn, "dots", saved)}
    assert (rows["a", 1].subject_id, rows["a", 1].slot) == ("person", "p")
    assert rows["a", 1].placement_set_id in {h.id for h in heads}


def test_truth_of_all_subjects_is_scored_per_subject_and_confusions_between_them_are_counted(joint):
    conn, _, _, _, proposal_set, _ = joint
    add_edit(conn, "trial", "dots", Edit("a", 3, "assign", "p"))                       # as proposed
    add_edit(conn, "trial", "dots", Edit("a", 6, "assign", "p", subject_id="person"))  # proposed as the object's r
    add_edit(conn, "trial", "dots", Edit("a", 4, "assign", "r"))                       # proposed as the person's q
    truth_id, _ = freeze(conn, "B")                      # "person" is only the default of decisions without one
    assert {(s.tracklet_id, s.subject_id) for s in truth.load_truth(conn, truth_id)[1]} == {
        (3, "person"), (6, "person"), (4, "obj")}
    mine = scores.figures(conn, scores.score_proposals(conn, truth_id, "person", proposal_set)[0])
    assert mine["across"] == {("stick:r", "p"): 100, ("q", "stick:r"): 100}
    assert mine["confusions"] == {} and mine["recall"] == 0.5 and mine["precision"] == 0.5
    other = scores.figures(conn, scores.score_proposals(conn, truth_id, "obj", proposal_set)[0])
    assert other["across"] == {("Ann:q", "r"): 100, ("r", "Ann:p"): 100}
    assert other["recall"] == 0.0 and other["precision"] == 0.0


def test_a_run_of_one_subject_takes_the_dots_of_another_as_not_its_own(joint):
    conn, *_, proposal_set, found = joint
    add_edit(conn, "trial", "dots", Edit("a", 1, "assign", "p", subject_id="person"))
    add_edit(conn, "trial", "dots", Edit("a", 2, "forbid", "q", subject_id="person"))
    add_edit(conn, "trial", "dots", Edit("a", 5, "assign", "r"))
    rows = [(proposal_set, replace(found["a", 1], confidence="high")), (proposal_set, found["a", 6])]
    mine = [(r.tracklet_id, r.kind, r.slot, r.origin) for r in tracklet_rules(conn, "trial", "dots", rows, "obj")]
    # the person's sure proposal and assignment say "other", a refusal of the person's slot nothing
    assert mine == [(1, "other", None, "proposal"), (6, "suggest", "r", "proposal"), (1, "other", None, "edit"),
                    (5, "assign", "r", "edit")]
    theirs = [(r.tracklet_id, r.kind, r.slot, r.origin)
              for r in tracklet_rules(conn, "trial", "dots", rows, "person")]
    assert theirs == [(1, "assign", "p", "proposal"), (1, "assign", "p", "edit"), (2, "forbid", "q", "edit"),
                      (5, "other", None, "edit")]


def test_cameras_scored_by_worker_processes_give_the_proposals_of_a_serial_pass(joint, monkeypatch):
    import concurrent.futures

    class InProcess:
        """Stands in for a process pool: runs the initializer and the tasks here, in order."""

        started = 0

        def __init__(self, workers, context, initializer, initargs):
            InProcess.started += 1
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, *iterables):
            return map(fn, *iterables)

    conn, base, person, held, proposal_set, serial = joint
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", InProcess)
    monkeypatch.setattr(proposals, "_database_path", lambda c: "session.db")
    monkeypatch.setattr("posetrak.db.db.open_session", lambda path: conn)
    _, rows = proposals.propose_from_sets(conn, [person, held], "dots", ["pose"], 0.0, 6.0,
                                          max_costs=[120.0, 40.0], workers=3)
    assert InProcess.started == 1
    assert {(r.camera_id, r.tracklet_id): r for r in rows} == serial


def _run(conn, *args):
    result = CliRunner().invoke(main, ["--session", conn.execute("PRAGMA database_list").fetchone()[2], "--json",
                                       "markers", *args])
    assert result.exit_code == 0, result.output
    return result.output


def test_the_propose_command_stores_a_pass_and_progress_counts_its_decisions(joint, monkeypatch):
    conn, _, person, held, before, _ = joint
    record = json.loads(_run(conn, "propose", "--subject", "Ann", "--subject", "stick", "--detection-run", "dots",
                             "--pose-run", "pose", "--start", "0", "--end", "6", "--max-cost", "120", "--max-cost", "40"))
    assert record["proposal_set"] != before and record["placement_set"] == f"{person}, {held}"
    stored = load_proposals(conn, "dots", record["proposal_set"])
    assert len(stored) == record["tracklets"] == len(listed(SCENE)) + 2

    monkeypatch.setattr(cli_markers, "RunClock", RunClock)
    add_edit(conn, "trial", "dots", Edit("a", 1, "assign", "p"))
    rows = [json.loads(line) for line in _run(conn, "progress", "--trial", "t", "--detection-run", "dots").splitlines()]
    counts = {(r["range"], r["camera"]): (r["proposed"], r["decided"]) for r in rows}
    assert set(counts) == {(name, cam) for name in "AB" for cam in "abc"}
    assert counts["A", "a"][1] == 1 and counts["A", "b"][1] == 0


def test_the_calibrate_command_stores_the_slots_where_the_dots_are(session, monkeypatch, tmp_path):
    conn, _, _ = session
    (tmp_path / "worn.marker-module.yaml").write_text(yaml.safe_dump({
        "module": "worn", "requires_joints": ["bone"], "markers": [
            {"name": "p", "parent_joint": "bone", "along": 0.5, "reach": 0.2},
            {"name": "q", "parent_joint": "bone", "along": 0.0, "reach": 0.5}]}), encoding="utf-8")
    monkeypatch.setenv("POSETRAK_CATALOG_DIR", str(tmp_path))
    length = np.array([0.0, 0.1, 0.0])
    pose = Pose()
    pose.layout = SimpleNamespace(joints=[SimpleNamespace(name="bone", parent=None, bone_tip_offset=length)])

    class Timing(RunClock.sync.__class__):
        pass

    def context(conn_, shot, run, pose_run, seg_run, label, modules):
        assert (shot, run, pose_run) == ("capture", "dots", "pose")
        return calibrate.CalibrationContext(conn_, shot, run, STATES, Timing(), {c: c for c in STATES},
                                            calibrate._AnyMask(), pose, calibrate.slots_of(modules),
                                            {"bone": (np.zeros(3), length)}, {"bone": np.eye(4)})

    monkeypatch.setattr(calibrate, "open_context", context)
    monkeypatch.setattr(calibrate, "default_workers", lambda: 1)  # the stand-ins are of this process
    monkeypatch.setattr(calibrate, "frame_range", lambda sync, svid, t0, t1: (int(t0 * 50), int(t1 * 50)))
    monkeypatch.setattr(calibrate, "collect_tracklets", lambda conn_, run, cam, lo, hi: {
        i: dots(cam, TRUE[slot], lo, hi) for i, slot in enumerate(TRUE)})
    monkeypatch.setattr(calibrate, "check_placements", lambda *a: {})  # a bone of 10 cm holds neither dot
    record = json.loads(_run(conn, "calibrate", "--subject", "Ann", "--detection-run", "dots", "--pose-run", "pose",
                             "--start", "0", "--end", "6", "--module", "worn", "--name", "first"))
    head, rows = placements.load_set(conn, record["placement_set"])
    assert (head.subject_id, head.name, head.origin) == ("person", "first", "calibrate")
    assert {r.marker_name: r.source for r in rows} == {"p": "fitted", "q": "fitted"}
    for r in rows:
        assert np.allclose(r.offset, TRUE[r.marker_name], atol=2e-3)
