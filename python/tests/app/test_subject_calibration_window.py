# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The Subject calibration window on a session of synthetic keypoints."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QWidget

from app.ui import content_panels
from app.ui import subject_calibration_window as ui
from posetrak.db.db import create_registry, open_registry, open_session
from posetrak.db.manage_skeleton import seed_default_skeletons
from posetrak.db.trial_sync import last_tracked_skeleton
from posetrak.subject import export_dimensions
from posetrak.subject.calibrations import accepted_calibration, calibration_in_use, set_trial_role

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "subject"))
from test_body import _synthetic  # noqa: E402
from test_subject_calibrate_body import _session  # noqa: E402


class _Views(QWidget):
    """Stands for the camera grid: the synthetic session has no videos."""

    time_changed = Signal(float)

    def __init__(self, conn, sequence_id):
        super().__init__()

    def seek(self, t):
        self.t = t

    def set_tracking_run(self, run_id):
        self.run_id = run_id

    def shutdown(self):
        pass


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _wait(app, window):
    end = time.monotonic() + 60
    while window.busy:
        app.processEvents()
        assert time.monotonic() < end
        time.sleep(0.01)
    app.processEvents()


def _open(app, tmp_path, name, registry, kp, cams, other=()):
    path = tmp_path / name
    trial = _session(path, kp, cams)
    conn = open_session(path)
    set_trial_role(conn, trial, "calibration")
    window = ui.SubjectCalibrationWindow(conn, str(path), registry, trial_id=trial, other_sessions=other)
    _wait(app, window)
    return path, conn, window


def test_measure_accept_and_reuse_in_a_second_session(app, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: pytest.fail(str(a[1:])))
    true = np.array([1.05, 0.95, 1.0, 1.1, 0.97, 1.0, 1.04, 1.0, 1.0, 1.0, 1.0, 1.0])
    _, _, kp, cams, _ = _synthetic(true, T=90, bend=0.05)
    create_registry(tmp_path / "registry.db").close()
    registry = open_registry(tmp_path / "registry.db")
    seed_default_skeletons(registry)

    first, conn, window = _open(app, tmp_path, "first.db", registry, kp, cams)
    # The check ran at once; the synthetic person never turns.
    assert "missing" in window._steps.item(0).text() and "not done" in window._steps.item(1).text()
    assert window._continue_btn.text() == "Go on with a warning"
    assert window._camera_table.item(0, 3).text().endswith(" px") and "calibration" not in window._keypoint_label.text()
    assert not window._accept_btn.isEnabled() and not window._export_btn.isEnabled() and window._use_box.count() == 0

    window._measure_btn.click()
    _wait(app, window)
    assert window._dim_table.rowCount() == 12 and window._accept_btn.isEnabled()
    window._dim_table.setCurrentCell(4, 0)

    # A click on the chart opens the camera views at that time, and the chart marks the views' time.
    monkeypatch.setattr(content_panels, "PersonCropGridWidget", _Views)
    start = window._pending.times[0]
    window._chart_clicked(SimpleNamespace(inaxes=window._figure.axes[0], xdata=0.5))
    assert window._views_btn.isChecked() and window._video.t == pytest.approx(start + 0.5)
    assert window._time_line.get_visible() and window._time_line.get_xdata()[0] == pytest.approx(0.5)
    window._video.time_changed.emit(float(start) + 0.25)
    assert window._time_line.get_xdata()[0] == pytest.approx(0.25)
    window._views_btn.setChecked(False)
    window._accept_btn.click()
    person = conn.execute("SELECT * FROM capture_persons").fetchone()
    cal = accepted_calibration(conn, person["id"])
    assert (person["default_skeleton_id"], person["default_calibration_id"]) == (cal["skeleton_id"], cal["id"])
    assert "accepted" in window._steps.item(1).text() and window._use_box.count() == 1
    target = tmp_path / "ann.json"
    asked = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: asked.append(a[2]) or (str(target), ""))
    assert window._export_btn.isEnabled()
    window._export_btn.click()
    assert asked == ["Ann.subject-dimensions.json"] and json.loads(target.read_text(encoding="utf-8"))["dimensions"]

    # A capture added later has no default; the calibration in use is offered for it.
    conn.execute("UPDATE capture_persons SET default_skeleton_id = NULL")
    assert calibration_in_use(conn, person["id"])["id"] == cal["id"]
    conn.execute("UPDATE capture_persons SET default_calibration_id = NULL")
    assert calibration_in_use(conn, person["id"]) is None
    conn.commit()

    # The calibration pose is the overlay shown, and no tracking run to take a skeleton from.
    window._views_btn.setChecked(True)
    assert window._overlay_combo.count() == 1 and window._pose_btn.isEnabled()
    window._pose_btn.click()
    _wait(app, window)
    assert window._overlay_combo.currentText().startswith("Calibration pose: Ann body calib")
    assert window._video.run_id == window._overlay_combo.currentData()
    capture_id = conn.execute("SELECT capture_id FROM capture_persons").fetchone()[0]
    assert last_tracked_skeleton(conn, capture_id, person["id"], "Ann") is None

    window._check_btn.click()
    _wait(app, window)
    assert "out of date" in window._steps.item(1).text()
    window.close()

    _, other, window = _open(app, tmp_path, "second.db", registry, kp, cams, other=(str(first),))
    button = window._use_box.itemAt(0).widget()
    assert button.text().startswith("Use Ann body calib") and "session 2026-01-01" in button.text()
    button.click()
    _wait(app, window)
    window._accept_btn.click()
    row = other.execute("SELECT source_calibration_id, skeleton_id FROM subject_calibrations "
                        "WHERE kind = 'body'").fetchone()
    assert tuple(row) == (cal["id"], cal["skeleton_id"])
    assert other.execute("SELECT default_skeleton_id FROM capture_persons").fetchone()[0] == cal["skeleton_id"]
    with pytest.raises(ValueError, match="another session"):
        export_dimensions(other, registry, other.execute("SELECT id FROM subject_calibrations "
                                                         "WHERE kind = 'body'").fetchone()[0])
    window.close()


def test_markers_fit_list_the_unsure_refit_after_a_decision_and_use(app, tmp_path, monkeypatch):
    """Steps 3-5 with the dot detection and the fit stood in for: the synthetic session has no dots."""
    from posetrak.markers import coverage
    from posetrak.markers.review import Edit, add_edit
    from posetrak.subject import markers
    from posetrak.subject.calibrations import add_result

    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    true = np.ones(12)
    _, _, kp, cams, _ = _synthetic(true, T=60, bend=0.05)
    create_registry(tmp_path / "registry.db").close()
    registry = open_registry(tmp_path / "registry.db")
    seed_default_skeletons(registry)
    _, conn, window = _open(app, tmp_path, "s.db", registry, kp, cams)
    assert window._steps.count() == 5 and "needs an accepted body" in window._steps.item(3).text()

    window._measure_btn.click()
    _wait(app, window)
    window._accept_btn.click()
    window._steps.setCurrentRow(2)
    assert "no dot detection" in window._markers._dots_text.text()
    assert not window._markers._fit_btn.isEnabled()
    assert "calibration pose" in window._markers._markers_title.text()

    trial = conn.execute("SELECT * FROM trials").fetchone()
    monkeypatch.setattr(coverage, "dot_candidates", lambda conn, capture, sync=None: [coverage.Candidate(
        "dots", "Dots 1", "2026-01-01T00:00:00", [(trial["time_start_s"], trial["time_end_s"])])])
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("INSERT INTO detection_runs (id, shot_id, sync_config_id, trial_id, time_start_s, time_end_s, "
                 "detector_model, pose_model, status, created_at, detector_type) SELECT 'dots', capture_id, '', id, "
                 "time_start_s, time_end_s, '', '', 'complete', '2026-01-01T00:00:00', 'aruco' FROM trials")
    conn.commit()
    monkeypatch.setattr(content_panels, "PersonCropGridWidget", _Views)
    window._views_btn.setChecked(True)
    window._pose_btn.click()
    _wait(app, window)
    assert "found" in window._steps.item(2).text() and window._markers._fit_btn.isEnabled()

    fits = []

    def fake_fit(session, registry, inputs, *, again=False, progress=None, cancelled=None):
        fits.append(again)
        slots = [{"slot": "knee_lat_L", "bone": "shin.L", "method": "median", "cameras": 1, "tracklets": 3,
                  "px": {"median": 30.0, "p10": 25.0, "p90": 40.0, "n": 5},
                  "nearest": {"median": 0.5, "p10": 0.4, "p90": 0.7, "n": 5}, "scored": 9, "unsure": ["one_camera"]},
                 {"slot": "knee_lat_R", "bone": "shin.R", "method": "median", "cameras": 4, "tracklets": 20,
                  "px": {"median": 6.0, "p10": 5.0, "p90": 7.0, "n": 5},
                  "nearest": {"median": 1.0, "p10": 1.0, "p90": 1.0, "n": 5}, "scored": 40, "unsure": []}]
        metrics = {"overall": {"px": {"median": 7.0, "p10": 6.0, "p90": 9.0, "n": 5},
                               "nearest": {"median": 0.9, "p10": 0.85, "p90": 0.95, "n": 5}},
                   "folds": [], "slots": slots, "unsure": {"knee_lat_L": ["one_camera"]},
                   "labels": {"human": len(fits) - 1, "sure": 30}}
        body = session.execute("SELECT skeleton_id FROM subject_calibrations WHERE id = ?", (inputs.body_id,)).fetchone()
        cid = add_result(session, inputs.person_id, inputs.trial_id, "markers",
                         method={"pose_run_id": inputs.pose_run, "proposal_set": "p"}, metrics=metrics,
                         parent_id=inputs.body_id, dot_detection_run_id=inputs.dot_run, skeleton_id=body[0])
        return markers.MarkerFit(cid, "set", body[0], metrics, 0.1)

    monkeypatch.setattr(markers, "fit_markers", fake_fit)
    window._steps.setCurrentRow(3)
    window._markers._fit_btn.click()
    _wait(app, window)
    table = window._markers._slot_table
    assert fits == [False] and table.rowCount() == 1 and table.item(0, 2).text() == "one camera only"
    assert "1 unsure" in window._steps.item(3).text() and "7.0 px" in window._markers._score.text()
    window._markers._all_box.setChecked(True)
    assert table.rowCount() == 2

    # a decision in the dot view: the page sees it and refits in the background
    window._markers._look_for_decisions()
    assert len(fits) == 1
    person = conn.execute("SELECT id FROM capture_persons").fetchone()[0]
    add_edit(conn, trial["id"], "dots", Edit("cam", 1, "assign", "knee_lat_L", method="one", subject_id=person))
    window._markers._look_for_decisions()
    _wait(app, window)
    assert fits == [False, False] and "1 decided" in window._markers._markers_title.text()

    window._markers._accept_btn.click()
    row = conn.execute("SELECT id, skeleton_id FROM subject_calibrations WHERE kind = 'markers' "
                       "ORDER BY created_at DESC, rowid DESC").fetchone()
    assert conn.execute("SELECT default_calibration_id FROM capture_persons").fetchone()[0] == row["id"]
    assert "in use" in window._steps.item(4).text() and window._steps.currentRow() == 4
    window.close()
