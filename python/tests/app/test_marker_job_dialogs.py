# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The calibrate and mask-from-pose dialogs: what they offer, that they hand the form to the library
functions of the commands, progress, cancel, and the result table."""
import time

import pytest
from PySide6.QtCore import Qt

from app.ui import marker_job_dialogs as jobs
from posetrak.markers import calibrate, placements
from posetrak.markers.calibrate import Cancelled
from tests.db.deletion_session import row
from tests.markers.test_placements import session  # noqa: F401


@pytest.fixture
def world(session):  # noqa: F811
    conn, base, path = session
    row(conn, "detection_runs", id="dots", shot_id="capture", detector_type="aruco", created_at="2026-01-01T10:00")
    row(conn, "detection_runs", id="poses", shot_id="capture", created_at="2026-01-01T09:00")
    row(conn, "pose_observation_sequences", id="seq", detection_run_id="poses")
    row(conn, "sequence_persons", sequence_id="seq", person_id=0, subject_id="person")
    row(conn, "tracking_runs", id="run1", observation_sequence_id="seq", ran_at="2026-01-02T00:00", status="complete")
    row(conn, "seg_quality_runs", id="seg1", shot_id="capture", quality_source="pose-seeded", created_at="x",
        time_start_s=0, time_end_s=10)
    conn.commit()
    return conn, base, path


def _rows(base_offset):
    return [placements.Row("p", "bone", base_offset, source="fitted", n_samples=10, n_windows=2),
            placements.Row("q", "bone", (0.0, 0.0, 0.1), source="fitted", locked=True)]


def test_dialog_offers_what_the_capture_has(world, qapp):
    conn, _, path = world
    dlg = jobs.CalibrateDialog(conn, path, "capture", subject_id="person")
    assert dlg.subject_box.currentData() == "person"
    assert dlg.dot_box.currentData() == "dots"
    assert dlg.pose_box.currentData() == "run1"
    assert [dlg.mask_box.itemData(i) for i in range(dlg.mask_box.count())] == [None, "seg1"]
    assert "mask from tracked pose" in dlg.mask_box.itemText(1)
    assert dlg.parent_box.itemText(0) == "catalog only"


def test_dialog_runs_the_command_function_and_shows_the_set(world, qapp, monkeypatch):
    conn, base, path = world
    seen = {}

    def fake(conn_, subject, dot, pose, t0, t1, modules, **kw):
        seen.update(subject=subject, dot=dot, pose=pose, span=(t0, t1), modules=[m.name for m in modules], kw=kw)
        kw["progress"](1, 2)
        return placements.write_set(conn_, subject, "calibrate", base, _rows((0.1, 0.0, 0.0)), name="c"), []

    monkeypatch.setattr(calibrate, "calibrate_set", fake)
    dlg = jobs.CalibrateDialog(conn, path, "capture", subject_id="person", time_range=(1.5, 9.25))
    item = dlg.modules.item(0)
    item.setCheckState(Qt.Checked)
    dlg.run_btn.click()
    dlg.thread_.wait()
    qapp.processEvents()
    assert seen["span"] == (1.5, 9.25) and (seen["subject"], seen["dot"], seen["pose"]) == ("person", "dots", "run1")
    assert seen["kw"]["parent_set"] is None and seen["kw"]["include_locked"] is False
    assert dlg.table.rowCount() == 2 and dlg.table.item(1, 3).text() == "locked"
    assert conn.execute("SELECT default_skeleton_id FROM capture_persons WHERE id='person'").fetchone()[0] \
        == placements.load_set(conn, dlg.set_id)[0].skeleton_id


def test_cancel_stops_the_worker_and_stores_nothing(world, qapp, monkeypatch):
    conn, base, path = world

    def slow(conn_, *a, cancelled, progress, **kw):
        while not cancelled():
            time.sleep(0.01)
        raise Cancelled()

    monkeypatch.setattr(calibrate, "calibrate_set", slow)
    dlg = jobs.CalibrateDialog(conn, path, "capture", subject_id="person", time_range=(0, 5))
    dlg.modules.item(0).setCheckState(Qt.Checked)
    dlg.run_btn.click()
    dlg.cancel_btn.click()
    dlg.thread_.wait()
    qapp.processEvents()
    assert "Cancelled" in dlg.status.text() and dlg.run_btn.isEnabled()
    assert conn.execute("SELECT COUNT(*) FROM marker_placement_sets").fetchone()[0] == 0


def test_a_bad_form_is_refused_before_a_worker_starts(world, qapp, monkeypatch):
    conn, _, path = world
    monkeypatch.setattr(jobs.QMessageBox, "warning", lambda *a: None)
    dlg = jobs.CalibrateDialog(conn, path, "capture", subject_id="person", time_range=(5, 5))
    dlg.run_btn.click()
    assert dlg.thread_ is None


def test_result_rows_show_the_move_against_the_parent(world):
    conn, base, _ = world
    parent = placements.write_set(conn, "person", "calibrate", base, _rows((0.0, 0.0, 0.0)), name="a")
    child = placements.write_set(conn, "person", "calibrate", base, _rows((0.0, 0.03, 0.04)) + [
        placements.Row("r", "bone", (0, 0, 0), source="fitted")], parent_id=parent, name="b")
    rows = {r["slot"]: r for r in calibrate.result_rows(conn, child)}
    assert rows["p"]["move_mm"] == 50.0 and rows["q"]["state"] == "locked" and rows["q"]["move_mm"] == 0.0
    assert rows["r"]["state"] == "new" and rows["r"]["move_mm"] is None
    assert rows["p"]["samples"] == 10


def test_mask_dialog_hands_pairs_to_seg_from_pose(world, qapp, monkeypatch):
    conn, _, path = world
    from posetrak.detection import seg_from_pose as module
    seen = {}

    def fake(conn_, subjects, t0, t1, **kw):
        seen.update(subjects=[(s.id, s.pose_run, s.label) for s in subjects], span=(t0, t1), kw=kw)
        kw["progress"](0, 4)
        return "newrun"

    monkeypatch.setattr(module, "seg_from_pose", fake)
    dlg = jobs.MaskFromPoseDialog(conn, path, "capture", subject_id="person", time_range=(2, 8))
    dlg.skip_edit.setText("gopro-1, ace")
    dlg.run_btn.click()
    dlg.thread_.wait()
    qapp.processEvents()
    assert seen["subjects"][0][:2] == ("person", "run1") and seen["span"] == (2, 8)
    assert seen["kw"]["skip_cameras"] == ("gopro-1", "ace") and seen["kw"]["seed_every"] == 5.0
    assert dlg.seg_run == "newrun"
