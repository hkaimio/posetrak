# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Carrying the decisions of a dot review to a new detection run."""

import json
from collections import Counter
import sqlite3
import struct

import numpy as np
import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db.db import create_session
from posetrak.markers import carry
from posetrak.markers.carry import carry_review, earlier_runs, plan_camera, preview
from posetrak.markers.ranges import add_range, load_ranges
from posetrak.markers.review import Edit, add_edit, load_edits


def run(*tracklets):
    """Candidates of a run from (tracklet id, first, last, x) rows; a dot stays at (x, 0)."""
    out = {}
    for tid, first, last, x in tracklets:
        for f in range(first, last + 1):
            out.setdefault(f, []).append((float(x), 0.0, tid))
    return out


def edit(tid, kind, slot=None, first=None, last=None, id=None):
    return Edit("c", tid, kind, slot, first, last, id=id or f"{tid}-{kind}-{slot}-{first}")


def plan(old, new, *edits):
    by_tid = {}
    for e in edits:
        by_tid.setdefault(e.tracklet_id, []).append(e)
    return plan_camera("c", old, new, by_tid)


def stored(p):
    return sorted((e.tracklet_id, e.kind, e.slot or "", -1 if e.first_frame is None else e.first_frame,
                   -1 if e.last_frame is None else e.last_frame) for e in p.edits)


def test_an_identical_rerun_loses_nothing():
    old = run((1, 0, 49, 0), (2, 0, 49, 100))
    new = run((7, 0, 49, 0), (8, 0, 49, 100))
    p = plan(old, new, edit(1, "assign", "a"), edit(2, "reject"))
    assert [d.result for d in p.decisions] == ["carried", "carried"]
    assert stored(p) == [(7, "assign", "a", 0, 49), (8, "reject", "", 0, 49)]
    assert all(e.method == "carried" and e.carried_from_id for e in p.edits)


def test_a_longer_new_tracklet_leaves_the_rest_to_be_decided():
    p = plan(run((1, 20, 59, 0)), run((7, 0, 99, 2)), edit(1, "assign", "a"))          # 2 px off
    assert stored(p) == [(7, "assign", "a", 20, 59), (7, "split", "", 20, -1), (7, "split", "", 60, -1)]
    p = plan(run((1, 3, 59, 0)), run((7, 0, 62, 0)), edit(1, "assign", "a"))           # too short to be parts
    assert stored(p) == [(7, "assign", "a", 3, 59)]


def test_divided_and_lost():
    old = run((1, 0, 99, 0), (2, 0, 99, 100), (3, 0, 99, 200))
    # 1 breaks in two; 2 is found in under half of its frames; 3 is 4 px off
    new = run((7, 0, 39, 0), (8, 50, 99, 0), (9, 0, 48, 100), (10, 0, 99, 204))
    new.setdefault(60, []).append((100.0, 0.0, -1))                       # a candidate on no tracklet
    p = plan(old, new, edit(1, "assign", "a"), edit(2, "assign", "b"), edit(3, "other"))
    one, two, three = p.decisions
    assert (one.result, one.matched_frames) == ("divided", 90)
    assert (two.result, two.matched_frames, two.untracked) == ("lost", 49, 1)
    assert (three.result, three.matched_frames) == ("lost", 0)
    assert stored(p) == [(7, "assign", "a", 0, 39), (8, "assign", "a", 50, 99)]


def test_two_labels_on_one_new_tracklet_are_joined_with_a_split_between():
    old = run((1, 0, 49, 0), (2, 50, 99, 0))
    p = plan(old, run((7, 0, 99, 0)), edit(1, "assign", "a"), edit(2, "assign", "b"))
    assert [d.result for d in p.decisions] == ["joined", "joined"]
    assert stored(p) == [(7, "assign", "a", 0, 49), (7, "assign", "b", 50, 99), (7, "split", "", 50, -1)]
    assert p.joined[0].runs == ((0, 49, "assign", "a", 1), (50, 99, "assign", "b", 2))
    # one label from two old tracklets is no join
    p = plan(old, run((7, 0, 99, 0)), edit(1, "assign", "a"), edit(2, "assign", "a"))
    assert [d.result for d in p.decisions] == ["carried", "carried"] and not p.joined
    assert not [e for e in p.edits if e.kind == "split"]


def test_splits_forbids_and_overridden_edits():
    old = run((1, 0, 99, 0))
    edits = [edit(1, "assign", "z"),                                       # overridden on all frames
             edit(1, "split", first=50), edit(1, "assign", "a", 0, 49), edit(1, "assign", "b", 50, 99),
             edit(1, "forbid", "c", 10, 19)]
    p = plan(old, run((7, 0, 99, 0)), *edits)
    assert sorted(d.result for d in p.decisions) == ["carried", "joined", "joined"]
    assert p.without_effect == 1 and p.splits == {"carried": 1, "apart": 0, "lost": 0}
    assert stored(p) == [(7, "assign", "a", 0, 49), (7, "assign", "b", 50, 99), (7, "forbid", "c", 10, 19),
                         (7, "split", "", 50, -1)]
    p = plan(old, run((7, 0, 49, 0), (8, 50, 99, 0)), *edits)
    assert p.splits == {"carried": 0, "apart": 1, "lost": 0}
    assert stored(p) == [(7, "assign", "a", 0, 49), (7, "forbid", "c", 10, 19), (8, "assign", "b", 50, 99)]


def test_one_new_candidate_takes_one_old_one():
    old = run((1, 0, 9, 0), (2, 0, 9, 2))                                  # two dots seen as one blob
    p = plan(old, run((7, 0, 9, 1.5)), edit(1, "assign", "a"), edit(2, "assign", "b"))
    assert [d.result for d in p.decisions] == ["lost", "carried"]
    assert stored(p) == [(7, "assign", "b", 0, 9)]


class Clock:
    labels = {"c": "cam"}
    svid_by_cam = {"c": "video"}

    def __init__(self, *_):
        pass

    def time_of(self, cam, frame):
        return frame / 10.0

    def frame_at(self, cam, t):
        return int(round(t * 10))


def _insert(conn, table, **values):
    for _, name, kind, required, default, _ in conn.execute(f"PRAGMA table_info({table})").fetchall():
        if required and default is None and name not in values:
            values[name] = "x" if "TEXT" in kind else 0
    conn.execute(f"INSERT INTO {table} ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
                 list(values.values()))


def test_markers_carry_reports_first_then_stores_decisions_and_ranges(tmp_path, monkeypatch):
    monkeypatch.setattr(carry, "RunClock", Clock)
    path = tmp_path / "session.db"
    create_session(path).close()
    conn = sqlite3.connect(path)                       # foreign keys off: no capture is needed here
    _insert(conn, "trials", id="trial-1", name="one")
    for run_id, tracklet in (("old-run", 1), ("new-run", 5)):
        _insert(conn, "detection_runs", id=run_id, status="complete")
        for frame in range(10):
            row = np.array([[0, 0, 9, 1, 3, 3, 1, 0, tracklet]], dtype=np.float32)
            _insert(conn, "detection_keypoints", detection_run_id=run_id, shot_video_id="video", video_frame=frame,
                    track_id=0, region_type="dots", keypoints=struct.pack("<i", 1) + row.tobytes())
    original = add_edit(conn, "trial-1", "old-run", Edit("c", 1, "assign", "a", method="one"))
    add_range(conn, "trial-1", "old-run", "B", 0.0, 1.0, "score")
    conn.execute("UPDATE dot_review_ranges SET shown_proposal_set='set'")
    conn.commit()
    args = ["--session", str(path), "--json", "markers", "carry", "--trial", "one", "--from-run", "old",
            "--to-run", "new"]
    dry = CliRunner().invoke(main, [*args, "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert json.loads(dry.output)["cameras"][-1]["carried"] == 1 and not load_edits(conn, "trial-1", "new-run")
    done = CliRunner().invoke(main, args)
    assert done.exit_code == 0, done.output
    (copy,) = load_edits(conn, "trial-1", "new-run")
    assert (copy.tracklet_id, copy.slot, copy.method, copy.carried_from_id) == (5, "a", "carried", original)
    assert [(r.name, r.role, r.shown_proposal_set) for r in load_ranges(conn, "trial-1", "new-run")] \
        == [("B", "score", None)]
    again = CliRunner().invoke(main, args)
    assert again.exit_code == 1 and "already has decisions" in again.output


def _counts(p):
    return Counter(d.result for d in p.decisions)


def test_the_preview_splits_the_old_counts_without_changing_their_sum():
    old = run((1, 0, 99, 0), (2, 0, 99, 100), (3, 0, 99, 200))
    new = run((7, 0, 39, 0), (8, 50, 99, 0), (9, 0, 48, 100), (10, 0, 99, 204))
    p = plan(old, new, edit(1, "assign", "a"), edit(2, "assign", "b"), edit(3, "other"))
    before = _counts(p)
    for new_range, outside, no_dot in (((0, 10), 0, 2), ((6, 10), 2, 0), ((20, 30), 2, 0)):
        pv = preview(p, Clock(), new_range)
        assert (pv.kept, pv.merged, pv.split) == (before["carried"], before["joined"], before["divided"])
        assert (pv.outside, pv.no_dot) == (outside, no_dot) and pv.outside + pv.no_dot == before["lost"]
        assert pv.total == len(p.decisions)
    assert [(c.kind, c.tracklet_id, c.frame) for c in preview(p, Clock(), (0, 10)).checks] == [("split", 7, 0)]


def test_merged_decisions_are_listed_with_where_they_are_on_the_new_run():
    old = run((1, 0, 49, 0), (2, 50, 99, 0))
    pv = preview(plan(old, run((7, 0, 99, 0)), edit(1, "assign", "a"), edit(2, "assign", "b")), Clock(), (0, 10))
    assert (pv.kept, pv.merged, pv.split) == (0, 2, 0)
    assert [(c.kind, c.camera, c.tracklet_id, c.frame, c.time_s) for c in pv.checks] == [
        ("merged", "cam", 7, 0, 0.0), ("merged", "cam", 7, 50, 5.0)]


def _review_session(tmp_path, name):
    path = tmp_path / name
    create_session(path).close()
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    _insert(conn, "trials", id="trial-1", name="one")
    for run_id, tracklet, run_name, (a, b) in (("old-run", 1, "Dots 1", (0, 5)), ("late-run", 1, "Dots 2", (50, 60)),
                                                ("new-run", 5, "Dots 3", (0, 0.9))):
        _insert(conn, "detection_runs", id=run_id, status="complete", name=run_name, time_start_s=a, time_end_s=b)
        for frame in range(10):
            row = np.array([[0, 0, 9, 1, 3, 3, 1, 0, tracklet]], dtype=np.float32)
            _insert(conn, "detection_keypoints", detection_run_id=run_id, shot_video_id="video", video_frame=frame,
                    track_id=0, region_type="dots", keypoints=struct.pack("<i", 1) + row.tobytes())
    add_edit(conn, "trial-1", "old-run", Edit("c", 1, "assign", "a", method="one"))
    add_edit(conn, "trial-1", "old-run", Edit("c", 1, "reject", None, 3, 4, method="one"))
    add_edit(conn, "trial-1", "late-run", Edit("c", 1, "assign", "a", 500, 600, method="one"))
    add_range(conn, "trial-1", "old-run", "B", 0.0, 1.0, "score")
    conn.commit()
    return path, conn


def test_keeping_stores_exactly_what_the_command_stores(tmp_path, monkeypatch):
    monkeypatch.setattr(carry, "RunClock", Clock)
    cli_path, cli = _review_session(tmp_path, "cli.db")
    ui_path, ui = _review_session(tmp_path, "ui.db")
    done = CliRunner().invoke(main, ["--session", str(cli_path), "markers", "carry", "--trial", "one",
                                     "--from-run", "old", "--to-run", "new"])
    assert done.exit_code == 0, done.output
    pv = carry_review(ui, "trial-1", "old-run", "new-run")
    assert not load_edits(ui, "trial-1", "new-run")                   # nothing is stored by the preview
    assert pv.total == 3 and pv.merged == 3
    assert carry_review(ui, "trial-1", "old-run", "new-run", store=True) == pv

    def stored_rows(conn):
        return ([(e.tracklet_id, e.kind, e.slot, e.first_frame, e.last_frame, e.method)
                 for e in load_edits(conn, "trial-1", "new-run")],
                [(r.name, r.role, r.time_start_s, r.time_end_s) for r in load_ranges(conn, "trial-1", "new-run")])

    assert stored_rows(ui) == stored_rows(cli) and stored_rows(ui)[0]


def test_earlier_runs_are_those_with_decisions_in_the_new_range_most_first(tmp_path, monkeypatch):
    monkeypatch.setattr(carry, "RunClock", Clock)
    _, conn = _review_session(tmp_path, "runs.db")
    assert [(r.name, r.decisions) for r in earlier_runs(conn, "trial-1", "new-run")] == [("Dots 1", 2)]
    assert earlier_runs(conn, "trial-1", "old-run") == []              # the other runs' decisions are elsewhere in time


def test_carry_needs_the_same_files_not_the_same_timing(tmp_path, monkeypatch):
    class Shifted(Clock):               # the new run's timing is 0.3 s later: frame f is at f / 10 + 0.3
        def __init__(self, conn, run):
            self.run = run

        def time_of(self, cam, frame):
            return frame / 10.0 + (0.3 if self.run == "new-run" else 0.0)

        def frame_at(self, cam, t):
            return int(round((t - (0.3 if self.run == "new-run" else 0.0)) * 10))

    monkeypatch.setattr(carry, "RunClock", Shifted)
    _, conn = _review_session(tmp_path, "timing.db")
    for run, timing in (("old-run", "wand-1"), ("late-run", "wand-1"), ("new-run", "wand-3")):
        conn.execute("UPDATE detection_runs SET sync_config_id=? WHERE id=?", (timing, run))
    files = {"wand-1": {"c": ("native", "sha")}, "wand-3": {"c": ("native", "sha")}}
    monkeypatch.setattr(carry, "run_files",
                        lambda c, run: files[c.execute("SELECT sync_config_id FROM detection_runs WHERE id=?",
                                                       (run,)).fetchone()[0]])
    # The new run's range 0-0.9 s is frames 0-6 on its clock (0.3 s later), the same frames of the same files.
    assert [r.name for r in earlier_runs(conn, "trial-1", "new-run")] == ["Dots 1"]
    assert carry_review(conn, "trial-1", "old-run", "new-run").total == 3
    assert carry.uncarried_review(conn, "trial-1", "new-run") == ""
    files["wand-3"] = {"c": ("native", "other file")}
    assert earlier_runs(conn, "trial-1", "new-run") == []
    with pytest.raises(ValueError, match="same video files"):
        carry_review(conn, "trial-1", "old-run", "new-run")
    line = carry.uncarried_review(conn, "trial-1", "new-run")
    assert "Dots 1" in line and "other video files" in line and "cannot be carried" in line
