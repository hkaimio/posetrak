# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Learn and score ranges of the dot review, the proposals shown in them and the progress counts."""

import os
import sqlite3

import pytest
from click.testing import CliRunner

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app.ui.dot_timeline import ReviewData, Tracklet  # noqa: E402
from posetrak.cli.main import main  # noqa: E402
from posetrak.db.db import (  # noqa: E402
    create_session, _migrate_session_v61_to_v62, _migrate_session_v85_to_v86, _migrate_session_v86_to_v87,
    _migrate_session_v87_to_v88, _migrate_session_v88_to_v89,
)
from posetrak.markers.ranges import add_range, load_ranges, shown_proposals  # noqa: E402
from posetrak.markers.review import Proposal, save_proposals  # noqa: E402


class Data(ReviewData):
    """Review data over an in-memory store, at ten frames a second."""

    def __init__(self, tracklets):
        self.conn = sqlite3.connect(":memory:")
        for migrate in (_migrate_session_v61_to_v62, _migrate_session_v85_to_v86, _migrate_session_v86_to_v87,
                        _migrate_session_v87_to_v88, _migrate_session_v88_to_v89):
            migrate(self.conn)
        self.conn.execute("ALTER TABLE dot_assignment_proposals ADD COLUMN unsettled_previous_slot TEXT")
        self.conn.execute("ALTER TABLE dot_assignment_proposals ADD COLUMN placement_set_id TEXT")
        self.trial_id, self.detection_run_id = "trial", "det"
        rows = [Proposal("c", tid, first, last, slot, 1.0, 1.0, "alone", confidence)
                for tid, first, last, slot, confidence in tracklets]
        self.first_set = save_proposals(self.conn, "det", None, rows)
        self.tracklets = {"c": {p.tracklet_id: Tracklet("c", p.tracklet_id, p.first_frame, p.last_frame, {}, p)
                                for p in rows}}
        self._load_edits()
        self.undo = []

    def time_of(self, cam, frame):
        return frame / 10.0

    def frame_at(self, cam, t):
        return int(t * 10)

    def slot(self, tid):
        return self.tracklets["c"][tid].proposal.slot


def test_a_score_range_overlaps_no_other_range():
    data = Data([(1, 0, 99, "a", "high")])
    data.add_range("A", 0.0, 10.0, "learn")
    data.add_range("also", 5.0, 15.0, "learn")             # learn ranges may overlap
    data.add_range("B", 20.0, 30.0, "score")               # touching is not overlapping
    data.add_range("C", 30.0, 40.0, "learn")
    for name, t0, t1, role in (("x", 9.0, 21.0, "score"), ("x", 29.0, 31.0, "learn"), ("A", 50.0, 60.0, "learn"),
                               ("x", 60.0, 60.0, "learn"), (" ", 60.0, 70.0, "learn")):
        with pytest.raises(ValueError):
            data.add_range(name, t0, t1, role)
    data.remove_range(next(r.id for r in data.ranges if r.name == "B"))
    assert [r.name for r in data.ranges] == ["A", "also", "C"]


def test_a_score_range_keeps_its_pinned_set_and_earlier_passes_stay_in_view():
    data = Data([(1, 0, 49, "a", "high"), (2, 100, 149, "b", "high")])
    data.add_range("B", 10.0, 20.0, "score")
    assert data.ranges[0].shown_proposal_set == data.first_set
    # a newer pass: other slots, and a tracklet the first one did not list
    save_proposals(data.conn, "det", None, [Proposal("c", 1, 0, 49, "x", 1.0, 1.0, "alone", "high"),
                                            Proposal("c", 2, 100, 149, "y", 1.0, 1.0, "alone", "high")])
    save_proposals(data.conn, "det", None, [Proposal("c", 3, 150, 180, "z", 1.0, 1.0, "alone", "high")])
    data.tracklets["c"][3] = Tracklet("c", 3, 150, 180, {}, None)
    data.reload_ranges()
    assert (data.slot(1), data.slot(2), data.slot(3)) == ("x", "b", None)
    data.remove_range(data.ranges[0].id)
    assert (data.slot(1), data.slot(2), data.slot(3)) == ("x", "y", "z")


def test_a_range_made_without_a_screen_is_pinned_when_first_shown():
    data = Data([(1, 0, 49, "a", "high")])
    add_range(data.conn, "trial", "det", "B", 100.0, 110.0, "score")       # nothing covers it yet
    add_range(data.conn, "trial", "det", "C", 0.0, 10.0, "score")
    ranges = load_ranges(data.conn, "trial", "det")
    shown_proposals(data.conn, "det", ranges, data)                        # a report does not pin
    assert [r.shown_proposal_set for r in load_ranges(data.conn, "trial", "det")] == [None, None]
    shown_proposals(data.conn, "det", ranges, data, pin=True)
    assert [r.shown_proposal_set for r in load_ranges(data.conn, "trial", "det")] == [data.first_set, None]


def test_progress_counts_per_range_and_no_bulk_accept_in_a_score_range():
    data = Data([(1, 0, 99, "a", "high"), (2, 50, 149, "b", "review"), (3, 0, 49, None, "none"),
                 (4, 200, 249, "c", "high"), (5, 220, 269, "d", "review")])
    data.add_range("A", 0.0, 10.0, "learn")
    data.add_range("B", 20.0, 30.0, "score")
    assert data.accept_all_high("c") == 1                  # tracklet 4 is in the score range
    data.decide(data.tracklets["c"][3], (0, 49), "reject", None)
    a, b = data.progress()
    assert (a.proposed, a.decided, a.to_check, a.other_decided, a.bulk, a.flagged) == (2, 1, 1, 1, 1, 0)
    assert (a.proposed_s, a.decided_s) == (15.0, 10.0) and a.first_undecided == (2, 50, 149)
    assert (b.proposed, b.decided, b.to_check, b.bulk, b.first_undecided) == (2, 0, 1, 0, (4, 200, 249))
    # a split gives two parts, counted apart; one slot on two dots at once is flagged
    t = data.tracklets["c"][5]
    data.split(t, 240)
    data.decide(t, (220, 239), "assign", "c")
    data.decide(data.tracklets["c"][4], (200, 249), "assign", "c")
    b = data.progress()[1]
    assert (b.proposed, b.decided, b.flagged, b.first_undecided) == (3, 2, 2, (5, 240, 269))


def _insert(conn, table, **values):
    """A row with *values* and a placeholder in every other column that needs one."""
    for _, name, kind, required, default, _ in conn.execute(f"PRAGMA table_info({table})").fetchall():
        if required and default is None and name not in values:
            values[name] = "x" if "TEXT" in kind else 0
    conn.execute(f"INSERT INTO {table} ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
                 list(values.values()))


def test_markers_range_stores_a_range_and_refuses_an_overlap(tmp_path):
    path = tmp_path / "session.db"
    create_session(path).close()
    conn = sqlite3.connect(path)                       # foreign keys off: no capture is needed here
    _insert(conn, "trials", id="trial-1", name="one")
    _insert(conn, "detection_runs", id="dots-1")
    conn.commit()
    args = ["--session", str(path), "markers", "range", "--trial", "one", "--detection-run", "dots"]
    made = CliRunner().invoke(main, [*args, "--name", "B", "--start", "10", "--end", "20", "--role", "score"])
    assert made.exit_code == 0, made.output
    refused = CliRunner().invoke(main, [*args, "--name", "A", "--start", "0", "--end", "11", "--role", "learn"])
    assert refused.exit_code == 1 and "overlaps no other range" in refused.output
    assert [r.name for r in load_ranges(conn, "trial-1", "dots-1")] == ["B"]
