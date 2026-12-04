# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The refit while reviewing (posetrak.markers.fit) on a synthetic scene, and how the review shows it."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("cv2")

from app.setup.extrinsics_solver import CamCalibState  # noqa: E402
from app.ui.dot_review import ReviewData, Tracklet  # noqa: E402
from posetrak.markers import fit  # noqa: E402
from posetrak.markers.autolabel import SlotPlacement  # noqa: E402
from posetrak.markers.bones import BodyPose  # noqa: E402
from posetrak.markers.ranges import Range  # noqa: E402
from posetrak.markers.review import Edit, Proposal  # noqa: E402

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
    saved = fit.attachment_yaml(result, pose, {"p": "bone"}, {})
    assert "offset" in saved and "along" not in saved


class Data(ReviewData):
    def __init__(self):
        proposals = [Proposal("a", i, 0, 99, "p", 1.0, 1.0, "alone", "high") for i in (1, 2)]
        self.tracklets = {"a": {p.tracklet_id: Tracklet("a", p.tracklet_id, 0, 99, {}, p) for p in proposals}}
        self.stored = {("a", p.tracklet_id): p for p in proposals}
        self.changed, self.dismissed, self.edits = {}, set(), {}

    def slots(self):
        return [t.proposal.slot for t in self.tracklets["a"].values()]


def _result(slot, flags=()):
    return fit.Result({}, {("a", i): Proposal("a", i, 0, 99, slot, 1.0, 1.0, "alone", "high") for i in (1, 2)},
                      list(flags), [])


def test_the_held_tracklet_keeps_its_proposal_until_released_and_changes_are_marked():
    data = Data()
    data.apply_refit(_result("q"), held=("a", 1))
    assert data.slots() == ["p", "q"] and data.changed == {("a", 2): "p"}
    data.release(("a", 1))
    assert data.slots() == ["q", "q"] and data.changed == {("a", 1): "p", ("a", 2): "p"}
    data.apply_refit(_result("p"))                          # back to what was last seen: no mark
    assert data.changed == {}
    data.apply_refit(_result("q"))
    data.drop_refit(held=("a", 2))
    assert data.slots() == ["p", "q"] and data.refit is None and data.changed == {}


def test_a_dismissed_flag_stays_hidden_while_the_decision_stands():
    data = Data()
    flag = fit.Flag("a", 1, 0, 99, "p", (("far", "x"),))
    data.apply_refit(_result("p", [flag]))
    assert data.flags() == [flag] and data.flags_of(data.tracklets["a"][1], (0, 99)) == [flag]
    data.dismissed.add(flag.id)
    data.apply_refit(_result("p", [fit.Flag("a", 1, 0, 99, "p", (("far", "y"),))]))
    assert data.flags() == []


class _NoFrames:
    def __init__(self, *_):
        from PySide6.QtCore import QObject, Signal

        class Ready(QObject):
            ready = Signal()
        self._ready = Ready()
        self.frame_ready = self._ready.ready

    def request(self, *_):
        pass

    get = get_region = request_region = lambda self, *_: None

    def shutdown(self):
        pass


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_decisions_made_during_a_pass_share_the_next_and_the_selection_does_not_change(app, monkeypatch):
    import threading

    import app.ui.dot_review as dot_review
    from PySide6.QtTest import QTest

    monkeypatch.setattr(dot_review, "FrameService", _NoFrames)
    go, passes = threading.Event(), []

    class Slow:
        def run(self, edits, ranges, shown=None):
            passes.append(len(edits))
            go.wait(5)
            return _result(f"after{len(edits)}")

    data = Data()
    data.attachment, data.refitter = "slots.yaml", Slow
    data.groups, data.group_of = {"g": ["p"]}, {"p": "g"}
    data.positions, data.svid_by_cam, data.videos, data.labels = {}, {"a": "va"}, {"a": ""}, {}
    data.time_of, data.frame_at = (lambda cam, frame: frame / 10.0), (lambda cam, t: int(round(t * 10)))
    data.undo = []
    data.progress = lambda: []
    window = dot_review.ReviewWindow(data)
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
    assert first.proposal.slot == "after2" and window.changed_btn.text() == "Changed (1)"
    window.show_list("changed")
    assert window.found.count() == 1
    window.unsaved = False
    window.close()
