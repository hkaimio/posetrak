# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Frozen dot truth, refits from it and scores with their independence, on the synthetic scene of the
refit tests: tracklets 1 (p) and 2 (q) in range A, 3 (p) and 4 (q) in the score range B."""

import json
from dataclasses import replace

import pytest
import yaml
from click.testing import CliRunner

pytest.importorskip("cv2")

from posetrak.cli.main import main  # noqa: E402
from posetrak.db.db import create_session  # noqa: E402
from posetrak.db.manage_skeleton import import_skeleton_str  # noqa: E402
from posetrak.markers import evaluate, placements, ranges, scores, truth  # noqa: E402
from posetrak.markers.review import Edit, Proposal, add_edit, load_proposals, save_proposals  # noqa: E402
from tests.db.deletion_session import row  # noqa: E402
from tests.markers.test_placements import BASE  # noqa: E402
from tests.markers.test_refit import RATE, SCENE, STATES, TRUE, Clock, Pose, Sync, listed  # noqa: E402


class Timing(Sync):
    def lookup(self, t, svid):
        return round(t * RATE)


class RunClock(Clock):
    sync = Timing()

    def __init__(self, conn=None, run=None):
        pass


def tracklets(conn, run, svid, lo, hi):
    out = {i: {f: xy for f, xy in frames.items() if lo <= f <= hi} for (c, i), (_, frames) in listed(SCENE).items()
           if c == svid}
    return {i: f for i, f in out.items() if f}


FILE = {"module": "worn", "requires_joints": ["bone"], "calibration": {},
        "markers": [{"name": n, "parent_joint": "bone", "offset": [float(v) + 0.02 for v in TRUE[n]]} for n in TRUE]}


@pytest.fixture
def session(tmp_path, monkeypatch):
    for module in (truth, scores):
        monkeypatch.setattr(module, "RunClock", RunClock)
    monkeypatch.setattr(ranges, "RunClock", RunClock)
    for module in (truth, scores):
        monkeypatch.setattr(module, "collect_tracklets", tracklets)
    monkeypatch.setattr(truth, "load_camera_states", lambda conn, capture: STATES)
    monkeypatch.setattr(truth, "BodyPose", lambda conn, run: Pose())
    monkeypatch.setattr(truth.fit, "catalog_priors", lambda pose, slots: {})
    conn = create_session(tmp_path / "session.db")
    conn.execute("PRAGMA foreign_keys = OFF")                # the rows below name only what the tests read
    row(conn, "mocap_sessions", id="s", recorded_at="2026-01-01")
    row(conn, "captures", id="capture", session_id="s", capture_number=1)
    row(conn, "capture_persons", id="person", capture_id="capture", name="Ann")
    row(conn, "trials", id="trial", capture_id="capture", name="t")
    row(conn, "detection_runs", id="dots", shot_id="capture", trial_id="trial")
    conn.commit()
    base = import_skeleton_str(conn, BASE, name="base")
    row(conn, "tracking_runs", id="pose", skeleton_id=base, status="complete")
    conn.commit()
    for name, t0, t1, role in (("A", 0.0, 2.0, "learn"), ("B", 4.0, 6.0, "score")):
        ranges.add_range(conn, "trial", "dots", name, t0, t1, role)
    for (cam, tid), (p, _) in listed(SCENE).items():
        slot = "p" if tid in (1, 3) else "q"
        add_edit(conn, "trial", "dots", Edit(cam, tid, "assign", slot, method="bulk" if (cam, tid) == ("c", 4) else "one"))
    yield conn, base, tmp_path / "session.db"
    conn.close()


def freeze(conn, name):
    range_id = conn.execute("SELECT id FROM dot_review_ranges WHERE name=?", (name,)).fetchone()[0]
    return truth.freeze_range(conn, range_id, name, subject_id="person")


def imported(conn, base, fitted=True):
    return placements.import_attachment(conn, yaml.safe_dump(FILE), "person", base,
                                        fitted_on=("dots", "pose", 0.0, 2.0) if fitted else None)


def proposals(conn, set_id, wrong=("a", 3)):
    """A proposal set from *set_id*: the true slots, one wrong and one missing."""
    rows = [Proposal(c, i, p.first_frame, p.last_frame, "q" if (i in (2, 4)) != ((c, i) == wrong) else "p",
                     5.0, 20.0, "alone", "high", placement_set_id=set_id)
            for (c, i), (p, _) in listed(SCENE).items() if (c, i) != ("b", 3)]
    return save_proposals(conn, "dots", "pose", rows)


def test_a_frozen_range_holds_the_decisions_clipped_to_it(session):
    conn, base, _ = session
    proposals(conn, imported(conn, base))
    truth_id, counts = freeze(conn, "B")
    head, segments = truth.load_truth(conn, truth_id)
    assert (head.time_start_s, head.time_end_s, head.proposal_set) == (4.0, 6.0, None)
    # tracklet 3 of camera b has no proposal and is frozen all the same
    assert {(s.camera_id, s.tracklet_id) for s in segments} == {(c, i) for c in STATES for i in (3, 4)}
    assert all((s.first_frame, s.last_frame, s.subject_id) == (200, 299, "person") for s in segments)
    assert counts[2] == {"camera": "c", "decided": 1, "bulk": 1, "undecided": 0}
    with pytest.raises(ValueError, match="already a truth set"):
        freeze(conn, "B")


def test_independence_follows_from_what_the_fit_used_and_figures_equal_the_evaluation(session):
    conn, base, _ = session
    start = imported(conn, base)
    a, _ = freeze(conn, "A")
    b, _ = freeze(conn, "B")

    on_a, report = truth.refit_from_truth(conn, start, [a], "pose")
    assert [(r["slot"], r["method"], r["cameras"]) for r in report] == [("p", "median", 3), ("q", "median", 3)]
    head = placements.load_set(conn, on_a)[0]
    assert (head.origin, head.parent_id, head.truth_id) == ("refit", start, a)
    stored = proposals(conn, on_a)
    score, left_out = scores.score_proposals(conn, b, "person", stored)
    assert left_out == 0
    assert conn.execute("SELECT independence, independence_reason, placement_set_id FROM dot_scores WHERE id=?",
                        (score,)).fetchone()[:] == ("independent", None, on_a)
    f = scores.figures(conn, score)
    # as the evaluation module counts them, bulk decisions apart and the unproposed tracklet as given nothing
    segments = [s for s in truth.load_truth(conn, b)[1] if s.method != "bulk"]
    rows = load_proposals(conn, "dots", stored) + [Proposal("b", 3, 200, 299, None, 0.0, 0.0, "alone", "none")]
    expected = evaluate.evaluate(rows, [(s.camera_id, s.tracklet_id, s.first_frame, s.last_frame, s.label)
                                        for s in segments])
    assert {k: f[k] for k in expected} == expected
    assert f["bulk_frames"] == 100 and f["unassigned_placed"] == pytest.approx(0.2) and f["high_precision"] == 0.75

    on_both, _ = truth.refit_from_truth(conn, start, [a, b], "pose")
    score, _ = scores.score_proposals(conn, b, "person", proposals(conn, on_both))
    verdict, reason = conn.execute("SELECT independence, independence_reason FROM dot_scores WHERE id=?",
                                   (score,)).fetchone()
    assert verdict == "not_independent" and "fitted on 5 tracklet stretches inside 4-6 s" in reason
    # and so is a refit of that set: the history counts
    child, _ = truth.refit_from_truth(conn, on_both, [a], "pose")
    score, _ = scores.score_proposals(conn, b, "person", proposals(conn, child))
    assert conn.execute("SELECT independence FROM dot_scores WHERE id=?", (score,)).fetchone()[0] == "not_independent"


def test_a_stretch_ending_with_the_last_frame_before_a_span_is_outside_it(session):
    conn, base, _ = session
    a, _ = freeze(conn, "A")                                  # its last frame is at 1.98 s
    refit, _ = truth.refit_from_truth(conn, imported(conn, base, fitted=False), [a], "pose")
    for start, expected in ((1.99, "unknown"), (1.98, "not_independent")):
        span = replace(truth.load_truth(conn, a)[0], time_start_s=start, time_end_s=4.0)
        assert scores.independence(conn, span, {refit}, set(), [])[0] == expected


def test_an_import_with_a_fitted_range_leaves_out_every_tracklet_seen_there(session):
    conn, base, _ = session
    a, _ = freeze(conn, "A")
    later = replace(truth.load_truth(conn, a)[0], time_start_s=4.0, time_end_s=6.0)
    verdict, _, left_out = scores.independence(conn, later, {imported(conn, base)}, set(), [])
    assert verdict == "independent" and left_out == {(c, i) for c in STATES for i in (1, 2)}


def test_what_the_records_do_not_say_is_unknown(session):
    conn, base, _ = session
    b, _ = freeze(conn, "B")
    for set_id, why in ((imported(conn, base, fitted=False), "does not record the footage"),
                        (None, "which placement set")):
        score, _ = scores.score_proposals(conn, b, "person", proposals(conn, set_id))
        verdict, reason = conn.execute("SELECT independence, independence_reason FROM dot_scores WHERE id=?",
                                       (score,)).fetchone()
        assert verdict == "unknown" and why in reason


def test_truth_files_and_the_command_line(session, tmp_path):
    conn, base, path = session
    set_id = imported(conn, base)
    stored = proposals(conn, set_id)
    file = tmp_path / "truth.json"
    count = evaluate.freeze(conn, "trial", "dots", file, "by hand")
    conn.close()
    run = lambda *args: CliRunner().invoke(main, ["--session", str(path), "--json", "markers", *args],
                                           catch_exceptions=False)
    made = run("freeze", "--from-json", str(file), "--name", "old", "--subject", "Ann")
    assert made.exit_code == 0, made.output
    assert (json.loads(made.output)["segments"], json.loads(made.output)["end"]) == (count, 6.0)
    refit = run("refit", "--set", set_id, "--truth", "old", "--pose-run", "pose", "--name", "from old")
    assert refit.exit_code == 0, refit.output
    scored = run("score", "--truth", "old", "--subject", "Ann", "--proposals", stored[:8])
    assert scored.exit_code == 0, scored.output
    record, = json.loads(scored.output)
    assert record["independence"] == "not_independent" and record["precision"] < 1
