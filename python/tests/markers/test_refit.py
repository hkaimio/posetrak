# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The refit while reviewing (posetrak.markers.fit) on a synthetic scene, and how the review shows it."""

import os
import re
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("cv2")

from app.setup.extrinsics_solver import CamCalibState  # noqa: E402
from app.ui.dot_timeline import ReviewData, Tracklet  # noqa: E402
from posetrak.db.db import _SESSION_SCHEMA_SQL  # noqa: E402
from posetrak.markers import fit  # noqa: E402
from posetrak.markers.autolabel import SlotPlacement  # noqa: E402
from posetrak.markers.bones import BodyPose  # noqa: E402
from posetrak.markers.placements import Row  # noqa: E402
from posetrak.markers.ranges import Range  # noqa: E402
from posetrak.markers.review import Edit, Proposal, load_edits, load_flag_dismissals  # noqa: E402

RATE = 50.0
TRUE = {"p": np.array([0.10, 0.05, 0.00]), "q": np.array([-0.10, 0.00, 0.35])}


class Pose(BodyPose):
    """One bone swinging about the vertical."""

    def __init__(self):
        self.times = np.arange(0, 20, 1 / RATE)

    def joint_frames(self, t):
        a = 0.4 * np.sin(t)
        F = np.eye(4)
        F[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
        F[:3, 3] = [0.0, 0.0, 1.0]
        return {"bone": F}


def camera(position):
    forward = np.array([0.0, 0.0, 1.0]) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    R = np.array([right, np.cross(forward, right), forward])
    K = np.array([[1000.0, 0, 960.0], [0, 1000.0, 540.0], [0, 0, 1.0]])
    return CamCalibState(video_id="v", label="v", R=R, t=(-R @ position).reshape(3, 1), K=K, K_orig=K.copy(),
                         dist=np.zeros(5), fisheye=False)


STATES = {"a": camera(np.array([3.0, 0.0, 1.6])), "b": camera(np.array([2.0, 2.2, 1.2])),
          "c": camera(np.array([2.0, -2.2, 1.9]))}


class Sync:
    def frame_to_global_time(self, frame, svid):
        return frame / RATE


class Clock:
    sync, labels = Sync(), {}
    svid_by_cam = {c: c for c in STATES}

    def time_of(self, cam, frame):
        return frame / RATE


def dots(cam, offset, first, last):
    s = STATES[cam]
    out = {}
    for f in range(first, last + 1):
        F = Pose().joint_frames(f / RATE)["bone"]
        x = s.K @ (s.R @ (F[:3, :3] @ offset + F[:3, 3]) + s.t.ravel())
        out[f] = (float(x[0] / x[2]), float(x[1] / x[2]))
    return out


def listed(rows):
    """{(camera, id): (stored proposal, frames)} from (camera, id, true slot, first, last, stored slot)."""
    return {(c, i): (Proposal(c, i, first, last, stored, 50.0, 0.0, "alone", "review"), dots(c, TRUE[true], first, last))
            for c, i, true, first, last, stored in rows}


SCENE = [(c, i, slot, first, first + 99, None) for c in STATES
         for i, slot, first in ((1, "p", 0), (2, "q", 0), (3, "p", 200), (4, "q", 200))]


def refitter(rows=SCENE, saved=None, **kw):
    saved = saved or {n: SlotPlacement(n, "bone", TRUE[n] + [0.03, -0.02, 0.01], None) for n in TRUE}
    return fit.Refitter(Clock(), STATES, Pose(), listed(rows), {"p": "bone", "q": "bone"}, saved, **kw)


def edits(*rows, method="one"):
    """Assign edits from (camera, id, slot) rows."""
    out = {}
    for c, i, slot in rows:
        out.setdefault((c, i), []).append(Edit(c, i, "assign", slot, method=method))
    return out


def test_a_decided_slot_is_placed_at_the_median_of_its_dots_and_the_others_stay():
    r = refitter()
    result = r.run(edits(("a", 1, "p"), ("b", 1, "p")))
    p, q = result.placements["p"], result.placements["q"]
    assert p.method == "median" and p.cameras == 2 and p.samples == 100
    assert np.allclose(p.placement.offset, TRUE["p"], atol=1e-6)
    assert q.method == "saved" and q.placement is r.saved["q"]
    # only the undecided get a proposal; the third camera is proposed the slot, it is not decided for it
    assert ("a", 1) not in result.proposals and result.proposals["c", 1].slot == "p"
    assert result.proposals["a", 3].slot == "p" and result.proposals["a", 3].cost_px < 1
    assert result.inputs == [("a", 1, 0, 99, "p"), ("b", 1, 0, 99, "p")]


def test_one_camera_is_fitted_on_its_rays():
    result = refitter().run(edits(("a", 1, "p"), ("a", 3, "p")))
    placed = result.placements["p"]
    assert placed.method == "rays" and placed.cameras == 1
    saved = np.linalg.norm([0.03, -0.02, 0.01])
    assert np.linalg.norm(placed.placement.offset - TRUE["p"]) < 0.5 * saved


def test_bulk_decisions_and_score_ranges_feed_no_fit():
    r = refitter()
    assert r.run(edits(("a", 1, "p"), ("b", 1, "p"), method="bulk")).placements["p"].method == "saved"
    score = [Range("r", "B", 0.0, 3.0, "score")]
    result = r.run(edits(("a", 1, "p"), ("b", 1, "p")), score)
    assert result.placements["p"].method == "saved" and not result.inputs and not result.flags
    # nothing is recomputed for a tracklet reaching into the score range
    assert not any(i in (1, 2) for _, i in result.proposals) and ("c", 3) in result.proposals


def test_a_locked_slot_does_not_move():
    r = refitter(locked=frozenset("p"))
    assert r.run(edits(("a", 1, "p"), ("b", 1, "p"))).placements["p"].placement is r.saved["p"]


def test_a_normal_that_the_labelled_sightings_lie_behind_is_dropped():
    saved = {n: SlotPlacement(n, "bone", TRUE[n], np.array([-1.0, 0.0, 0.0])) for n in TRUE}
    result = refitter(saved=saved).run(edits(("a", 1, "p"), ("b", 1, "p")))
    assert result.placements["p"].normal_dropped and result.placements["p"].placement.normal is None
    assert result.placements["q"].placement.normal is not None


def test_a_slot_held_by_a_decision_is_not_proposed_twice_and_a_forbidden_one_not_at_all():
    rows = SCENE + [("a", 9, "p", 0, 99, None)]            # a second dot where p is
    ed = edits(("a", 1, "p"), ("b", 1, "p"))
    ed["b", 3] = [Edit("b", 3, "forbid", "p")]
    result = refitter(rows).run(ed)
    assert result.proposals["a", 9].slot != "p"
    assert result.proposals["b", 3].slot != "p"


def test_wrong_decisions_are_flagged_and_left_alone():
    ed = edits(("a", 1, "p"), ("b", 1, "p"), ("c", 1, "p"), ("a", 3, "p"), ("b", 3, "p"),
               ("c", 2, "q"), ("a", 4, "q"), ("b", 4, "q"),
               ("a", 2, "p"))                               # slip: a dot of q, on p beside a dot of p
    before = {k: list(v) for k, v in ed.items()}
    result = refitter().run(ed)
    assert ed == before
    found = {(f.camera_id, f.tracklet_id): dict(f.reasons) for f in result.flags}
    assert {"twice", "far", "rays", "switch"} <= set(found["a", 2])
    assert set(found) == {("a", 2), ("a", 1)}               # its partner in the camera only for sharing the slot
    assert set(found["a", 1]) == {"twice"}


def test_a_rigid_object_has_no_catalog_priors_and_saves_without_a_bone_length():
    pose = Pose()
    pose.layout, pose._blobs = type("L", (), {"joints": []})(), [b""]
    assert fit.catalog_priors(pose, {"p": "bone"}) == {}
    result = refitter().run(edits(("a", 1, "p"), ("b", 1, "p")))
    row, = fit.rows_after(result, {}, ["p", "q"])
    assert row.marker_name == "p" and row.source == "fitted" and row.fit_method == "median" and row.n_cameras == 2


class Data(ReviewData):
    def __init__(self):
        proposals = [Proposal("a", i, 0, 99, "p", 1.0, 1.0, "alone", "high") for i in (1, 2)]
        self.tracklets = {"a": {p.tracklet_id: Tracklet("a", p.tracklet_id, 0, 99, {}, p) for p in proposals}}
        self.stored = {("a", p.tracklet_id): p for p in proposals}
        self.changed, self.dismissals, self.edits, self.undo = {}, [], {}, []
        self.conn = sqlite3.connect(":memory:")
        schema = _SESSION_SCHEMA_SQL.read_text(encoding="utf-8")
        for table in ("dot_assignment_edits", "dot_flag_dismissals"):
            self.conn.executescript(re.search(rf"CREATE TABLE IF NOT EXISTS {table} \(.*?\n\);", schema, re.S)[0])
        self.trial_id, self.detection_run_id, self.group_of = "t", "d", {"p": "g", "q": "g", "z": "g"}

    def slots(self):
        return [t.proposal.slot for t in self.tracklets["a"].values()]


def _result(slot, flags=()):
    return fit.Result({}, {("a", i): Proposal("a", i, 0, 99, slot, 1.0, 1.0, "alone", "high") for i in (1, 2)},
                      list(flags), [])


def previous(data):
    return {key: change.previous for key, change, _ in data.changes()}


def edits_stored(data):
    return [(e.tracklet_id, e.kind, e.slot, e.method) for e in load_edits(data.conn, "t", "d")]


def test_the_held_tracklet_keeps_its_proposal_until_released_and_changes_are_listed():
    data = Data()
    data.apply_refit(_result("q"), held=("a", 1))
    assert data.slots() == ["p", "q"] and previous(data) == {("a", 2): "p"}
    data.release(("a", 1))
    assert data.slots() == ["q", "q"] and previous(data) == {("a", 1): "p", ("a", 2): "p"}
    data.apply_refit(_result("z"))                          # changed again: still from what was first seen
    assert previous(data) == {("a", 1): "p", ("a", 2): "p"} and data.changed["a", 1].new == "z"
    data.apply_refit(_result("p"))                          # back to it: no entry
    assert data.changes() == []
    data.apply_refit(_result("q"))
    data.drop_refit(held=("a", 2))
    assert data.slots() == ["p", "q"] and data.refit is None and data.changes() == []


def test_a_change_is_settled_as_right_or_reverted_and_undo_reopens_it():
    data = Data()
    one, two = data.tracklets["a"].values()
    data.apply_refit(_result("q"))
    assert data.accept(one, (0, 99)) and data.revert(two, (0, 99)) and not data.revert(two, (0, 99))
    assert edits_stored(data) == [(1, "assign", "q", "one"), (2, "assign", "p", "one")]
    assert [s for _, _, s in data.changes()] == ["right", "reverted"]
    data.apply_refit(_result("z"))                          # a later pass does not touch a settled entry
    assert [(c.previous, c.new) for _, c, _ in data.changes()] == [("p", "q"), ("p", "q")]
    data.clear_settled()
    assert data.changes() == []
    data.undo_last()                                        # reopened, though it had been cleared
    assert [(k, s) for k, _, s in data.changes()] == [(("a", 2), None)]


def test_without_a_previous_or_a_new_slot_the_other_one_is_refused():
    data = Data()
    one, two = data.tracklets["a"].values()
    one.proposal = Proposal("a", 1, 0, 99, None, 1.0, 1.0, "alone", "review")
    data.apply_refit(fit.Result({}, {("a", 1): Proposal("a", 1, 0, 99, "q", 1.0, 1.0, "alone", "high"),
                                     ("a", 2): Proposal("a", 2, 0, 99, None, 1.0, 1.0, "alone", "review")}, [], []))
    assert data.revert(one, (0, 99)) and data.accept(two, (0, 99))
    assert edits_stored(data) == [(1, "forbid", "q", "one"), (2, "forbid", "p", "one")]
    assert [s for _, _, s in data.changes()] == ["reverted", "right"]


def flag(*about, text="x", slot="p"):
    return fit.Flag("a", 1, 0, 99, slot, tuple((a[0], text) for a in about), about)


def test_a_cleared_flag_stays_cleared_until_it_says_something_new_and_the_decision_stays():
    data = Data()
    one = data.tracklets["a"][1]
    first = flag(("far", "q"), ("switch", "q", 10, 40))
    data.apply_refit(_result("p", [first]))
    assert data.flags() == [first] and data.flags_of(one, (0, 99)) == [first]
    assert data.dismiss([first])
    assert data.flags() == [] and data.cleared_flags() == [first] and edits_stored(data) == []
    assert load_flag_dismissals(data.conn, "t", "d") == data.dismissals
    for same in (flag(("far", "q"), text="further"), flag(("switch", "q", 35, 90))):
        data.apply_refit(_result("p", [same]))
        assert data.flags() == [], same
    for new in (flag(("far", "z")), flag(("switch", "q", 60, 90)), flag(("far", "q"), ("twice", "a#2")),
                flag(("far", "q"), slot="z")):
        data.apply_refit(_result("p", [new]))
        assert data.flags() == [new], new
    data.apply_refit(_result("p", [first]))
    data.undo_last()
    assert data.flags() == [first] and load_flag_dismissals(data.conn, "t", "d") == []
    data.dismiss([first])
    data.restore(first)
    assert data.flags() == [first]
    data.undo_last()
    assert data.flags() == [] and len(load_flag_dismissals(data.conn, "t", "d")) == 1


def test_every_tracklet_of_an_overlap_on_one_slot_is_in_view_and_can_be_clicked(app):
    from app.ui.dot_timeline import DopeSheet

    data = Data()                                           # two tracklets of one camera, both on p
    data.groups, data.group_of = {"g": ["p", "q"]}, {"p": "g", "q": "g"}
    data.time_of, data.frame_at = (lambda cam, frame: frame / 10.0), (lambda cam, t: int(round(t * 10)))
    data.tracklets["a"][2].first_frame = 40                 # the later one covers the end of the earlier
    data.tracklets["a"][2].proposal = Proposal("a", 2, 40, 140, "p", 1.0, 1.0, "alone", "high")
    data.tracklets["a"][2].last_frame = 140
    sheet = DopeSheet(data)
    sheet.resize(900, 400)
    sheet.grab()
    bars = {t.tracklet_id: rect for rect, t, _ in sheet._hits}
    assert set(bars) == {1, 2} and not bars[1].intersects(bars[2])
    for tid, rect in bars.items():
        assert sheet._tracklet_at(rect.center().toPoint()).tracklet_id == tid
    one, two = (sheet._row_of("p", data.tracklets["a"][i], data.tracklets["a"][i].first_frame) for i in (1, 2))
    assert two == one + 1 and sheet._row_of("q") == two + 1     # the further row belongs to p
    data.edits["a", 2] = [Edit("a", 2, "assign", "q")]
    sheet.refresh()
    assert sheet._row_of("q") == sheet._row_of("p") + 1         # and goes with the overlap


class _NoFrames:
    def __init__(self, *_):
        from PySide6.QtCore import QObject, Signal

        class Ready(QObject):
            ready = Signal()
            missing = Signal()
        self._ready = Ready()
        self.frame_ready = self._ready.ready
        self.frame_missing = self._ready.missing

    def request(self, *_):
        return False

    def is_missing(self, *_):
        return False

    def is_unavailable(self, *_):
        return False

    get = get_region = request_region = lambda self, *_: None

    def shutdown(self):
        pass


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_decisions_made_during_a_pass_share_the_next_and_the_selection_does_not_change(app, monkeypatch):
    import threading

    import app.ui.dot_timeline as dot_timeline
    import app.ui.dot_view as dot_view
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton

    monkeypatch.setattr(dot_view, "FrameService", _NoFrames)
    go, passes = threading.Event(), []

    class Slow:
        def groups(self, edits, ranges, shown=None):           # the pass on opening a review
            return dot_timeline.Groups({}, [])

        def run(self, edits, ranges, shown=None):
            passes.append(len(edits))
            go.wait(5)
            return _result(f"after{len(edits)}")

    data = Data()
    data.attachment, data.refitter = "slots.yaml", Slow
    data.groups, data.group_of = {"g": ["p"]}, {"p": "g", "after1": "g", "after2": "g"}
    data.positions, data.svid_by_cam, data.videos, data.labels = {}, {"a": "va"}, {"a": ""}, {}
    data.time_of, data.frame_at = (lambda cam, frame: frame / 10.0), (lambda cam, t: int(round(t * 10)))
    data.progress = lambda: []
    window = dot_view.DotView(data)
    while window.refit_thread is not None:
        QTest.qWait(10)
    first, second = data.tracklets["a"].values()
    window.go_to(first, (0, 99))
    for t in (first, second, first):                        # three decisions while the first pass runs
        data.edits.setdefault(("a", t.tracklet_id), [])
        window._changed()
    go.set()
    for _ in range(500):
        QTest.qWait(10)
        if window.refit_thread is None:
            break
    assert passes == [1, 2]
    assert first.proposal.slot == "p" and second.proposal.slot == "after2"
    assert "now proposes after2" in window.hint.text()
    window.sheet.select(second)
    assert first.proposal.slot == "after2" and window.changed_btn.text() == "Changed (2)"
    window.show_list("changed")
    assert window.found.count() == 2                        # the one looked at before stays listed

    def buttons():
        """those of the first row"""
        row = window.found.itemWidget(window.found.item(0))
        return {b.text(): b for b in row.findChildren(QPushButton)}

    monkeypatch.setattr(window, "request_refit", lambda: None)
    window.go_to_entry(window.found.item(0))                # looking at it leaves it listed
    window.go_to(second, (0, 99))
    assert window.changed_btn.text() == "Changed (2)" and set(buttons()) == {"Right (A)", "Revert (R)"}
    buttons()["Revert (R)"].click()
    assert window.sheet.selection is first and data.slot_at(first, 0) == ("p", "edit")
    assert window.changed_btn.text() == "Changed (1)" and not buttons() and window.clear_btn.isEnabled()
    window.undo()
    assert window.changed_btn.text() == "Changed (2)"
    window.revert_selected()                                # the R key
    window.clear_settled()
    assert window.found.count() == 1

    data.refit = _result("after2", [flag(("far", "q"))])
    window.show_list("flags")
    decided = dict(data.edits)
    buttons()["Clear flag (F)"].click()
    assert window.flags_btn.text() == "Flags (0)" and data.edits == decided and set(buttons()) == {"Restore"}
    window.undo()
    assert window.flags_btn.text() == "Flags (1)"
    window.go_to(first, (0, 99))
    window.dismiss_selected()                               # the F key
    assert window.flags_btn.text() == "Flags (0)" and data.edits == decided
    window.unsaved = False
    window.close()


def test_a_slot_the_placements_lack_is_offered_and_placed_after_a_decision(monkeypatch):
    from app.ui import dot_timeline

    row = Row("p", "bone", tuple(TRUE["p"]), source="fitted")
    monkeypatch.setattr(dot_timeline, "load_set", lambda conn, set_id: (SimpleNamespace(base_skeleton_id="k"), [row]))
    monkeypatch.setattr(dot_timeline, "module_slots", lambda conn, skeleton_id: {"p": "bone", "q": "bone"})
    data = ReviewData.__new__(ReviewData)
    data.conn, data.placement_set = None, "set"
    assert [m["name"] for m in data._markers()] == ["p", "q"] and data._placements()[1].keys() == {"p"}

    slots, saved, _ = data._placements()
    r = fit.Refitter(Clock(), STATES, Pose(), listed(SCENE), slots, saved)
    result = r.run(edits(("a", 2, "q"), ("b", 2, "q")))
    assert np.allclose(result.placements["q"].placement.offset, TRUE["q"], atol=1e-6)
    assert [x.marker_name for x in fit.rows_after(result, data.rows, r.names)] == ["p", "q"]
