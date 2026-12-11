# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Proposal passes, the proposals a tracking run follows, the record of its dot rules and the
independence that follows from it, on the scene of the truth and score tests."""

import io
import sqlite3
from pathlib import Path

import pytest

pytest.importorskip("cv2")

from posetrak.tracker import subjects as track  # noqa: E402
from posetrak.tracker.subjects import DotChoice, dot_inputs, placement_skeleton  # noqa: E402
from posetrak.markers import placements, proposals as proposal_pass, ranges, scores, truth  # noqa: E402
from posetrak.markers.review import Proposal, Rule, save_proposals, tracklet_rules  # noqa: E402
from posetrak.tracker import runner  # noqa: E402
from tests.db.deletion_session import row  # noqa: E402
from tests.markers.test_refit import SCENE, listed  # noqa: E402
from tests.markers.test_truth_scores import RunClock, freeze, imported, proposals, session  # noqa: E402,F401


def tracked(conn, skeleton, run="tracked"):
    row(conn, "tracking_runs", id=run, skeleton_id=skeleton, status="complete")
    row(conn, "tracking_run_persons", run_id=run, person_id=0, skeleton_id=skeleton)
    conn.commit()
    return run


def record(conn, path, run, *rules, **more):
    conn.commit()
    runner.record_dot_inputs(path, run, 0, runner.DotInputs("dots", None, rules, **more))


def verdict(conn, truth_id, run, sets):
    return scores.independence(conn, truth.load_truth(conn, truth_id)[0], sets, set(), [], tracked_run=run)[:2]


def test_a_run_follows_each_tracklet_in_the_newest_pass_and_the_pin_of_a_score_range(session):
    conn, base, _ = session
    set_id = imported(conn, base)
    first = proposals(conn, set_id)
    scene = listed(SCENE)
    newer = save_proposals(conn, "dots", "pose", [Proposal(c, i, p.first_frame, p.last_frame, "p", 1.0, 9.0, "alone",
                                                           "review") for (c, i), (p, _) in scene.items() if i in (1, 3)])
    followed = ranges.followed_proposals(conn, "dots", "trial")
    # the score range B is shown with one set, the newest listing a tracklet in it, which has none for 4
    assert {(p.tracklet_id, s) for s, p in followed} == {(1, newer), (2, first), (3, newer)}
    conn.execute("UPDATE dot_review_ranges SET shown_proposal_set=? WHERE name='B'", (first,))
    followed = ranges.followed_proposals(conn, "dots", "trial")
    assert {(p.tracklet_id, s) for s, p in followed} == {(1, newer), (2, first), (3, first), (4, first)}
    # naming sets leaves the pins out
    followed = ranges.followed_proposals(conn, "dots", "trial", [newer])
    assert {(p.tracklet_id, s) for s, p in followed} == {(1, newer), (3, newer)}
    with pytest.raises(ValueError, match="no proposal set"):
        ranges.followed_proposals(conn, "dots", "trial", ["other"])


def test_a_tracklet_with_several_rows_in_a_set_gets_rules_for_their_frames(session):
    conn, *_ = session
    parts = [("s", Proposal("a", 1, first, first + 9, slot, 1.0, 9.0, "alone", "high"))
             for first, slot in ((0, "p"), (10, "q"))]
    parts.append(("s", Proposal("a", 2, 0, 9, "q", 1.0, 9.0, "alone", "review")))
    assert [(r.tracklet_id, r.first_frame, r.last_frame, r.kind, r.slot) for r in tracklet_rules(conn, None, "dots", parts)] == [
        (1, 0, 9, "assign", "p"), (1, 10, 19, "assign", "q"), (2, None, None, "suggest", "q")]


def test_independence_of_a_run_follows_from_the_rules_it_was_given(session):
    conn, base, path = session
    start = imported(conn, base)                       # stated as fitted on A
    skeleton = placements.load_set(conn, start)[0].skeleton_id
    b, _ = freeze(conn, "B")
    old = tracked(conn, skeleton, "old")
    assert verdict(conn, b, old, {start})[0] == "unknown"

    def run(name, *rules):
        record(conn, path, tracked(conn, skeleton, name), *rules, placement_set_id=start)
        return verdict(conn, b, name, {start})

    assert run("bare") == ("independent", None)
    assert run("learned", Rule("a", 1, None, None, "assign", "p", "edit")) == ("independent", None)
    got, why = run("peeked", Rule("a", 3, None, None, "assign", "p", "edit"))
    assert got == "not_independent" and "given 1 decisions" in why
    assert run("ranged", Rule("a", 1, 50, 60, "reject", None, "edit"))[0] == "independent"
    # proposals bring in what predicted them
    clean = proposals(conn, start)
    assert run("proposed", Rule("a", 3, None, None, "assign", "p", "proposal", clean)) == ("independent", None)
    fitted_b, _ = truth.refit_from_truth(conn, start, [b], "pose")
    tainted = proposals(conn, fitted_b)
    assert run("tainted", Rule("a", 3, None, None, "assign", "p", "proposal", tainted))[0] == "not_independent"
    assert run("lost", Rule("a", 3, None, None, "assign", "p", "proposal", "gone"))[0] == "unknown"
    # a pose run behind a fit is judged by its own record
    conn.execute("UPDATE marker_placement_sets SET pose_run_id='peeked' WHERE id=?", (start,))
    assert verdict(conn, b, "bare", {start})[0] == "not_independent"


@pytest.mark.parametrize("finishes", [True, False])
def test_the_runner_records_the_rules_the_tracker_read(session, monkeypatch, finishes):
    conn, base, path = session
    row(conn, "camera_instances", id="a", label="cam a")
    row(conn, "pose_observation_sequences", id="seq")
    row(conn, "tracker_configs", id="config")
    conn.commit()
    read = {}

    class Process:
        returncode = 0 if finishes else 1

        def __init__(self, args, **_):
            read["csv"] = Path(args[args.index("--tracklet-assignments") + 1]).read_text().splitlines()
            read["file"] = Path(args[args.index("--tracklet-assignments") + 1])
            with sqlite3.connect(path) as other:
                other.execute("PRAGMA foreign_keys = OFF")
                row(other, "tracking_runs", id="made", skeleton_id=base, observation_sequence_id="seq",
                    tracker_config_id="config", status="running")
                row(other, "tracking_run_persons", run_id="made", person_id=0, skeleton_id=base)
            self.stdout = io.StringIO("tracking_run_id: made\n" if finishes else "Error: lost\n")

        def wait(self):
            return None

    monkeypatch.setattr(runner.subprocess, "Popen", Process)
    monkeypatch.setattr(runner, "_check_binary", lambda *_: True)
    monkeypatch.setattr(runner, "_record_unversioned_binary", lambda *_: None)
    rules = (Rule("a", 1, None, None, "suggest", "p", "proposal", "s"), Rule("a", 1, 4, 6, "reject", None, "edit"))
    runner.run_tracker(path, "seq", "skel", "config", path.parent, binary_path=Path("tracker"),
                       dot=runner.DotInputs("dots", "trial", rules))

    assert read["csv"][1:] == ["cam a,1,,,suggest,p", "cam a,1,4,6,reject,"] and not read["file"].exists()
    assert [tuple(r) for r in conn.execute(
        "SELECT camera_instance_id, tracklet_id, first_frame, last_frame, kind, slot_name, origin, proposal_set"
        " FROM tracking_dot_rules WHERE run_id='made' ORDER BY row_idx")] == [
        ("a", 1, None, None, "suggest", "p", "proposal", "s"), ("a", 1, 4, 6, "reject", None, "edit", None)]
    assert tuple(conn.execute("SELECT dot_rules_recorded, dot_detection_run_id, dot_edits_trial_id,"
                              " placement_set_id FROM tracking_run_persons WHERE run_id='made'").fetchone()) == (
        1, "dots", "trial", None)


def test_a_pass_stores_its_proposals_and_what_it_ran_on(session, monkeypatch):
    conn, base, _ = session
    set_id = imported(conn, base)
    seen = {}

    def computed(conn, capture, run, seg, subjects, t0, t1, **options):
        (who,) = subjects
        seen.update(capture=capture, slots=[p.name for p in who.placements], **options)
        made = {"placement_set_id": who.placement_set_id, "pose_run_id": who.pose_run}
        return [Proposal("a", 1, 0, 9, "p", 1.0, 9.0, "alone", "high", subject_id=who.subject_id, **made),
                Proposal("a", 2, 0, 9, None, 99.0, 0.0, "alone", "none", **made)]

    monkeypatch.setattr(proposal_pass, "propose_subjects", computed)
    first, _ = proposal_pass.propose_from_set(conn, set_id, "dots", "pose", 0.0, 2.0)
    again, _ = proposal_pass.propose_from_set(conn, set_id, "dots", "pose", 4.0, 6.0, extend=True, sure_px=12.0)
    assert again == first and seen["capture"] == "capture" and seen["slots"] == ["p", "q"]
    assert [tuple(r) for r in conn.execute(
        "SELECT proposal_set, subject_id, placement_set_id, pose_run_id, time_start_s, time_end_s, sure_limit_px"
        " FROM dot_proposal_passes ORDER BY time_start_s")] == [
        (first, "person", set_id, "pose", 0.0, 2.0, 10.0), (first, "person", set_id, "pose", 4.0, 6.0, 12.0)]
    assert {(r[0], r[1], r[2]) for r in conn.execute(
        "SELECT tracklet_id, subject_id, placement_set_id FROM dot_assignment_proposals")} == {
        (1, "person", set_id), (2, None, set_id)}
    with pytest.raises(ValueError, match="needs a segmentation"):
        proposal_pass.propose_from_set(conn, set_id, "dots", "pose", 0.0, 2.0, mask_label=1)


def test_track_run_takes_the_skeleton_of_a_set_and_the_rules_of_named_sets(session, monkeypatch):
    conn, base, _ = session
    monkeypatch.setattr(track, "RunClock", RunClock)
    set_id = imported(conn, base)
    stored = proposals(conn, set_id)
    assert placement_skeleton(conn, set_id, "no sequence", 0) == placements.load_set(conn, set_id)[0].skeleton_id
    dot = dot_inputs(conn, DotChoice(proposal_sets=(stored[:8],)))
    assert (dot.detection_run_id, dot.edits_trial_id) == ("dots", None)
    assert dot.rules and {r.proposal_set for r in dot.rules} == {stored}
    dot = dot_inputs(conn, DotChoice("dots", "trial"))
    assert dot.edits_trial_id == "trial" and {r.origin for r in dot.rules} == {"edit"}
    with pytest.raises(ValueError, match="--dot-detection-run"):
        dot_inputs(conn, DotChoice(edits_trial="trial"))


@pytest.mark.parametrize("finishes", [True, False])
def test_a_joint_run_records_each_subjects_own_rules_and_masks(session, monkeypatch, finishes):
    conn, base, path = session
    row(conn, "camera_instances", id="a", label="cam a")
    row(conn, "tracker_configs", id="config")
    for sequence in ("seq-0", "seq-1"):
        row(conn, "pose_observation_sequences", id=sequence)
    conn.commit()
    seen = {}

    class Process:
        returncode = 0 if finishes else 1

        def __init__(self, args, **_):
            seen["args"] = args
            seen["rules"] = {args[i + 1]: Path(args[i + 2]).read_text().splitlines()[1:]
                             for i, a in enumerate(args) if a == "--subject-assignments"}
            with sqlite3.connect(path) as other:
                other.execute("PRAGMA foreign_keys = OFF")
                for index, sequence in enumerate(("seq-0", "seq-1")):
                    row(other, "tracking_runs", id=f"made-{index}", skeleton_id=base,
                        observation_sequence_id=sequence, tracker_config_id="config", status="running")
                    row(other, "tracking_run_persons", run_id=f"made-{index}", person_id=0, skeleton_id=base)
            self.stdout = io.StringIO("tracking_run_id: made-0\ntracking_run_id: made-1\n" if finishes else "Error\n")

        def wait(self):
            return None

    monkeypatch.setattr(runner.subprocess, "Popen", Process)
    monkeypatch.setattr(runner, "_check_binary", lambda *_: True)
    monkeypatch.setattr(runner, "_record_unversioned_binary", lambda *_: None)
    monkeypatch.setattr(runner, "_output_of", lambda *_: "--subject-assignments")
    dots = [runner.DotInputs("dots", "trial", (Rule("a", 1, None, None, "assign", "p", "edit"),), "set-0"),
            runner.DotInputs("dots", "trial", (Rule("a", 1, None, None, "other", None, "edit"),))]
    persons = [runner.PersonRunSpec("seq-0", "skel", "config", 0, seg_mask_label=3, dot=dots[0]),
               runner.PersonRunSpec("seq-1", "skel", "config", 0, dot=dots[1])]
    runner.run_multi_person_tracker(path, persons, path.parent, binary_path=Path("tracker"),
                                    seg_run_id="seg", seg_revision=2, trace_assignment_steps=(5, 9))

    assert seen["rules"] == {"0": ["cam a,1,,,assign,p"], "1": ["cam a,1,,,other,"]}
    args = " ".join(seen["args"])
    assert "--seg-run-id seg --seg-revision 2 --subject-mask 0 3 " in args and "--subject-mask 1" not in args
    assert "--trace-assignment-start 5 --trace-assignment-end 9" in args
    assert [tuple(r) for r in conn.execute(
        "SELECT p.run_id, p.placement_set_id, r.kind FROM tracking_run_persons p"
        " JOIN tracking_dot_rules r ON r.run_id = p.run_id ORDER BY p.run_id")] == [
        ("made-0", "set-0", "assign"), ("made-1", None, "other")]
