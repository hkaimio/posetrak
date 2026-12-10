# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The Subject calibration window on a session of synthetic keypoints."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from app.ui import content_panels
from app.ui import subject_calibration_window as ui
from posetrak.db.db import create_registry, open_registry, open_session
from posetrak.db.manage_skeleton import seed_default_skeletons
from posetrak.db.trial_sync import last_tracked_skeleton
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
    assert not window._accept_btn.isEnabled() and window._use_box.count() == 0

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
    window.close()
