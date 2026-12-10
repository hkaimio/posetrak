# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The placements, freeze, refit and scores screens on the synthetic scene of the truth and score tests: what
they store equals what the library functions of the commands store."""
import numpy as np
import pytest
from PySide6.QtWidgets import QInputDialog

pytest.importorskip("cv2")

from app.ui import placements_window, truth_windows  # noqa: E402
from posetrak.markers import placements, truth  # noqa: E402
from tests.app.test_marker_windows import NoFrames  # noqa: E402
from tests.db.deletion_session import row  # noqa: E402
from tests.markers.test_truth_scores import FILE, session  # noqa: E402,F401


@pytest.fixture(autouse=True)
def no_decoding(monkeypatch):
    monkeypatch.setattr(placements_window, "ToolFrames", NoFrames)


@pytest.fixture
def world(session):  # noqa: F811
    conn, base, path = session
    row(conn, "capture_subjects", id="person", capture_id="capture", kind="person", label=1, name="Ann", deleted=0) \
        if not conn.execute("SELECT 1 FROM capture_subjects WHERE id='person'").fetchone() else None
    conn.commit()
    parent = placements.write_set(conn, "person", "calibrate", base, [
        placements.Row("p", "bone", (0.05, 0.1, 0.0), source="fitted"),
        placements.Row("q", "bone", (0.0, 0.2, 0.05), source="fitted")], name="first")
    return conn, base, path, parent


def _run(window, qapp):
    window.wait()
    qapp.processEvents()


def _rows(conn, set_id):
    return [(r.marker_name, r.offset, r.source, r.locked, r.review, r.marker_type)
            for r in placements.load_set(conn, set_id)[1]]


def test_changes_are_saved_as_one_set_like_the_edit_command(world, qapp):
    conn, _, path, parent = world
    row(conn, "marker_unplaced_clusters", set_id=parent, cluster_idx=0, parent_joint="bone", offset_x=0.1,
        offset_y=0.0, offset_z=0.0, n_samples=40, n_windows=3)
    conn.commit()
    w = placements_window.PlacementsWindow(conn, path, "capture", set_id=parent)
    w._select(["p"])
    w.act("accept")
    w.act("lock")
    w._select(["q"])
    w.act("reject")
    w.clusters.selectRow(0)
    pick = QInputDialog.getItem
    QInputDialog.getItem = staticmethod(lambda *a: ("r", True))
    try:
        w.act("add")
    finally:
        QInputDialog.getItem = pick
    assert w.save_button.isEnabled() and w.clusters.isHidden()
    w.save()
    command = placements.edit_set(conn, parent, accept=("p",), lock=("p",), reject=("q",), add={"r": 0})
    assert w.set_id != parent and not w.pending and _rows(conn, w.set_id) == _rows(conn, command)


def test_edit_dialog_returns_only_what_changed_and_unlock_wins_over_the_lock_of_an_edit(world, qapp):
    conn, _, _, parent = world
    dialog = placements_window.EditRowDialog(placements.load_set(conn, parent)[1][0])
    assert dialog.changes() == {}
    dialog.offset_boxes[0].setValue(60.0)
    dialog.type_edit.setText("ball")
    assert set(dialog.changes()) == {"offset", "type"}
    new = placements.edit_set(conn, parent, offsets={"p": dialog.changes()["offset"]}, unlock=("p",),
                              types={"p": "ball"})
    p = placements.load_set(conn, new)[1][0]
    assert (p.offset[0], p.source, p.locked, p.marker_type) == (0.06, "manual", False, "ball")


def test_use_for_tracking_can_be_put_back(world, qapp):
    conn, _, path, parent = world
    w = placements_window.PlacementsWindow(conn, path, "capture", set_id=parent)
    w.use()
    assert placements.default_skeleton(conn, "person") == placements.load_set(conn, parent)[0].skeleton_id
    assert w.use_label.text() == "This set is in use." and not w.back_button.isHidden()
    assert w.back_button.text() == "Use previous set"
    assert w.back_button.toolTip().endswith("nothing set")
    w.put_back()
    assert placements.default_skeleton(conn, "person") is None


def test_a_reviewed_slot_has_its_own_mark_in_the_table(world, qapp):
    conn, _, path, parent = world
    w = placements_window.PlacementsWindow(conn, path, "capture", set_id=parent)
    headers = lambda: [w.table.horizontalHeaderItem(i).text() for i in range(w.table.columnCount())]
    for key, text, colour in (("accept", "✓ accepted", "#0072b2"), ("reject", "✗ rejected", "#d55e00")):
        w._select(["p"])
        w.act(key)
        item = w.table.item(w._names.index("p"), headers().index("State"))
        assert item.text() == text and item.background().color().name() == colour
    w.pending = {}                                                          # nothing to ask about on close


def test_selected_slot_is_projected_where_the_set_predicts_it(world, qapp):
    conn, _, path, parent = world
    w = placements_window.PlacementsWindow(conn, path, "capture", set_id=parent)

    class Pose:
        def joint_frames(self, t):
            return {"bone": np.eye(4)}

    class State:
        R, t, fisheye, dist = np.eye(3), np.array([0.0, 0.0, 2.0]), False, np.zeros(5)
        K_orig = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])

    w._pose, w._states = Pose(), {"c": State()}
    w._select(["p"])
    assert w.predicted("c") == [("p", pytest.approx(665.0), pytest.approx(410.0))]


def test_freeze_window_counts_first_and_stores_what_freeze_stores(world, qapp):
    conn, _, path, _ = world
    w = truth_windows.FreezeWindow(conn, path, "capture", "trial")
    w.range_box.setCurrentIndex(0)
    w.subject_box.setCurrentIndex(w.subject_box.findData("person"))
    _run(w, qapp)
    assert conn.execute("SELECT COUNT(*) FROM dot_truth_sets").fetchone()[0] == 0
    headers = [w.table.horizontalHeaderItem(i).text() for i in range(w.table.columnCount())]
    assert headers == ["Camera", "Subject", "Decided", "In bulk", "Undecided"] and w.run_button.isEnabled()
    w.run_button.click()
    assert not w.run_button.isEnabled() and not w.range_box.isEnabled()      # one freeze at a time
    w.run_button.click()
    _run(w, qapp)
    assert w.status.text() == "Frozen as A"
    assert not w.run_button.isEnabled() and w.range_box.isEnabled()          # not the same truth set twice
    w.name_edit.textEdited.emit("B")
    assert w.run_button.isEnabled()
    truth_id = conn.execute("SELECT id FROM dot_truth_sets").fetchone()[0]
    again, _ = truth.freeze_range(conn, conn.execute("SELECT id FROM dot_review_ranges WHERE name='A'").fetchone()[0],
                                  "A again", subject_id="person")
    assert truth.load_truth(conn, truth_id)[1] == truth.load_truth(conn, again)[1]


def test_refit_and_score_windows_store_what_the_commands_store(world, qapp, monkeypatch):
    conn, base, path, parent = world
    from posetrak.markers import scores
    # what the run gave to each truth tracklet-frame; the scene has no calibration for the real matching
    monkeypatch.setattr(scores, "samples", lambda conn, capture, dots, rows, run, person:
                        [(i, row[4]) for i, row in enumerate(rows)])
    for name in ("A", "B"):
        range_id = conn.execute("SELECT id FROM dot_review_ranges WHERE name=?", (name,)).fetchone()[0]
        truth.freeze_range(conn, range_id, name, subject_id="person")
    ids = dict(conn.execute("SELECT name, id FROM dot_truth_sets").fetchall())
    w = truth_windows.RefitWindow(conn, path, "capture", subject_id="person")
    w.pose_box.clear()
    w.pose_box.addItem("elsewhere", "elsewhere")
    w.pose_box.addItem("pose", "pose")                # the synthetic run tracks no sequence
    w.truth_list.item(0).setCheckState(truth_windows.Qt.Checked)
    assert not w.run_button.isEnabled() and "has no data at" in w.status.text()
    w.truth_list.item(0).setCheckState(truth_windows.Qt.Unchecked)
    w._spans = {"pose": [(0.0, 1e9)]}
    w.truth_list.item(0).setCheckState(truth_windows.Qt.Checked)
    assert w.pose_box.currentData() == "pose" and w.run_button.isEnabled()  # the covering run is taken
    w.truth_list.item(0).setCheckState(truth_windows.Qt.Unchecked)
    assert not w.run_button.isEnabled() and w.status.text() == "Tick the truth to fit from."
    w.truth_list.item(1).setCheckState(truth_windows.Qt.Checked)
    assert "not be independent" in w.status.text() and w.run_button.isEnabled()       # B is a score range
    w.truth_list.item(1).setCheckState(truth_windows.Qt.Unchecked)
    w.truth_list.item(0).setCheckState(truth_windows.Qt.Checked)
    w.run_button.click()
    _run(w, qapp)
    command, _ = truth.refit_from_truth(conn, parent, [ids["A"]], "pose")
    assert w.set_id and _rows(conn, w.set_id) == _rows(conn, command)
    assert w.placements_window.set_id == w.set_id

    s = truth_windows.ScoresWindow(conn, path, "capture")
    s.truth_box.setCurrentIndex(s.truth_box.findText("B", truth_windows.Qt.MatchStartsWith))
    s.what_box.clear()
    s.what_box.addItem("pose", ("tracking", "pose"))
    s.allow()
    s.run_button.click()
    _run(s, qapp)
    assert s.status.text().startswith("Scored") and s.tree.topLevelItemCount() == 1
    top = s.tree.topLevelItem(0)
    assert top.text(3) == "100.0 %" and top.childCount() >= 2
    command, _ = scores.score_tracking(conn, ids["B"], "person", "pose")
    counts = "SELECT truth_slot, got_slot, n FROM dot_score_counts WHERE score_id=? ORDER BY 1, 2"
    assert [tuple(r) for r in conn.execute(counts, (s.score_id,))] \
        == [tuple(r) for r in conn.execute(counts, (command,))]
