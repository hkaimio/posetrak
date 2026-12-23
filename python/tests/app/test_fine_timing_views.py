# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Work started from the windows waits for the fine timing of its range, and the windows show it.

The reading is replaced by one that waits until it is told to go on, except where a test takes the drawn
capture of a static beacon and the real decoder. No tracker binary runs.
"""
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QMessageBox

from app.pose import run_tracker as ui
from posetrak.analysis import fine_timing as fine
from posetrak.db.db import open_session
from posetrak.tracker.runner import TrackerResult
from tests.app.conftest import wait_until
from tests.app.test_policy_assignment import editor, messages  # noqa: F401  (fixtures)
from tests.app.test_policy_detection import policy_run  # noqa: F401  (fixture)
from tests.app.test_policy_tracking import _binary, _open, _place_camera_b, sequence  # noqa: F401  (fixture)


def _states(*states):
    return SimpleNamespace(cameras=tuple(fine.CameraState(f"camera {n}", f"v{n}", s) for n, s in enumerate(states)))


@pytest.fixture
def reading(monkeypatch):
    """A reading of five cameras, of which one has no video in the range and one is fine; it reads one of the
    others, then waits until ``go`` is set or it is cancelled. ``finest`` is the timing it ends with."""
    r = SimpleNamespace(go=threading.Event(), asked=[], finest="other")

    def timing_for_work(conn, capture, start, end, config, *, say, progress, cancelled):
        r.asked.append((capture, start, end, config))
        progress(dict(video_id="v2", blocks_done=1, blocks=2))
        progress(dict(video_id="v2", blocks_done=2, blocks=2))
        while not r.go.wait(0.01):
            if cancelled():
                raise InterruptedError
        say("Timing: fine · 4 of 4 cameras")
        return r.finest

    monkeypatch.setattr(fine, "timing_for_work", timing_for_work)
    monkeypatch.setattr(fine, "range_timing", lambda *a, **k: _states(
        fine.FINE, fine.NO_VIDEO, fine.NOT_READ, fine.NOT_READ, fine.NOT_READ))
    yield r
    r.go.set()


@pytest.fixture
def runs(monkeypatch):
    """The arguments of every tracker run that was started."""
    started = []
    monkeypatch.setattr(ui, "_run_tracker", lambda **kw: started.append(kw) or TrackerResult(0, None))
    return started


@pytest.fixture
def tracking(sequence, tmp_path, reading, runs, qapp):  # noqa: F811
    """A tracker dialog whose run waits for fine timing."""
    conn, session_path, sequence_id = sequence
    _place_camera_b(conn)
    dialog, widget = _open(conn, session_path, sequence_id, _binary(tmp_path / "opt"))
    dialog.show()
    widget._start_tracking()
    wait_until(qapp, lambda: "2 of 4 cameras" in widget._status_label.text())
    return dialog, widget


def test_tracking_waits_and_uses_the_fine_version(tracking, reading, runs, qapp, sequence):  # noqa: F811
    _, widget = tracking
    assert widget._status_label.text().startswith("Fine timing… 2 of 4 cameras · ")
    assert widget._progress_bar.value() == 50 and not runs
    conn, _, sequence_id = sequence
    config, *trial = conn.execute(
        "SELECT p.sync_config_id, p.time_start_s, p.time_end_s FROM pose_observation_sequences p WHERE p.id=?",
        (sequence_id,)).fetchone()
    (_, start, end, asked), = reading.asked
    assert asked == config and [start, end] == pytest.approx(trial)
    reading.go.set()
    wait_until(qapp, lambda: not widget.is_running())
    assert [r["sync_config_id"] for r in runs] == ["other"]
    assert "Timing: fine · 4 of 4 cameras" in widget._log.toPlainText()


def test_a_run_on_the_sequences_own_timing_passes_no_option(tracking, reading, runs, qapp):
    _, widget = tracking
    reading.finest = reading.asked[0][3]
    reading.go.set()
    wait_until(qapp, lambda: not widget.is_running())
    assert [r["sync_config_id"] for r in runs] == [None]


def test_cancel_while_waiting_starts_no_tracker(tracking, runs, qapp):
    _, widget = tracking
    widget._cancel_btn.click()
    wait_until(qapp, lambda: not widget.is_running())
    assert not runs and widget._run_btn.isEnabled()
    assert widget._status_label.text() == "Cancelled before the tracking started."


def test_closing_the_window_while_waiting_starts_no_tracker(tracking, runs, monkeypatch):
    dialog, widget = tracking
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    dialog.reject()
    assert not runs and not widget.is_running() and not dialog.isVisible()


def test_a_stopped_job_stops_the_reading(sequence, reading, qapp):  # noqa: F811
    """Calibration and dot proposals wait on a job thread."""
    from app.fine_timing import FineTiming
    from app.ui.marker_windows import JobThread

    conn, session_path, _ = sequence
    run_id = conn.execute("SELECT id FROM detection_runs").fetchone()[0]
    wait, shown, ended = FineTiming(), [], []
    wait.waiting.connect(lambda text, share: shown.append((text, share)))
    job = JobThread(Path(session_path), lambda c, _progress, cancelled: wait.of_dots(c, run_id, 0.0, 1.0, cancelled))
    job.cancelled_.connect(lambda: ended.append("cancelled"))
    job.failed.connect(ended.append)
    job.start()
    wait_until(qapp, lambda: ended or ("Fine timing… 2 of 4 cameras", 0.5) in shown)
    assert not ended
    job.cancel()
    wait_until(qapp, lambda: ended)
    job.wait()
    assert shown[0] == ("Fine timing… 1 of 4 cameras", 0.25) and shown[-1] == ("", 1.0)


@pytest.fixture(scope="module")
def beacon_capture(tmp_path_factory):
    """The drawn capture with a trial, a detection run, a sequence and a skeleton on its quick timing."""
    pytest.importorskip("sync_device.wand_fine")
    from tests.analysis.fine_timing_rig import make_capture

    path, config = make_capture(tmp_path_factory.mktemp("beacon"))
    conn = open_session(path)
    conn.executescript(f"""
        INSERT INTO trials (id, capture_id, name, time_start_s, time_end_s) VALUES ('trial','capture','Trial',40,44);
        INSERT INTO detection_runs (id, shot_id, trial_id, sync_config_id, time_start_s, time_end_s, detector_model,
            pose_model, created_at) VALUES ('run','capture','trial','{config}',40,44,'d','p','now');
        INSERT INTO pose_observation_sequences (id, shot_id, sync_config_id, time_start_s, time_end_s, pose_model,
            detection_run_id) VALUES ('sequence','capture','{config}',40,44,'p','run');
        INSERT INTO skeletons (id, name, yaml_content, created_at) VALUES ('skel','Skeleton','name: x','now');
    """)
    conn.commit()
    conn.close()
    return path, config


@pytest.fixture
def beacon(beacon_capture, tmp_path):
    path = shutil.copy(beacon_capture[0], tmp_path / "session.db")
    conn = open_session(path)
    yield conn, str(path), beacon_capture[1]
    conn.close()


def test_an_object_is_tracked_on_the_fine_timing_of_its_range(beacon, runs, qapp, tmp_path):
    conn, path, quick = beacon
    dialog = ui.ObjectRunTrackerDialog(conn, path, "sequence")
    dialog._binary_edit.setText(str(_binary(tmp_path / "opt")))
    seen = []
    dialog._fine_timing.waiting.connect(lambda text, _share: seen.append(text))
    dialog._start_tracking()
    wait_until(qapp, lambda: dialog._thread is None, timeout_s=90)
    (run,) = runs
    assert run["sync_config_id"] not in (None, quick)
    made = fine.range_timing(conn, "capture", 40, 44)
    assert made.sync_config_id == run["sync_config_id"] and made.words == "Timing: fine · 3 of 3 cameras"
    assert seen[0] == "Fine timing… 0 of 3 cameras" and seen[-2:] == ["Fine timing… 3 of 3 cameras", ""]


def test_closing_the_object_window_while_waiting_starts_no_tracker(beacon, reading, runs, qapp, tmp_path, monkeypatch):
    conn, path, _ = beacon
    dialog = ui.ObjectRunTrackerDialog(conn, path, "sequence")
    dialog._binary_edit.setText(str(_binary(tmp_path / "opt")))
    dialog.show()
    dialog._start_tracking()
    wait_until(qapp, lambda: reading.asked)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.No)
    dialog.reject()
    assert dialog.isVisible() and dialog._thread is not None
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    dialog.reject()
    assert not dialog.isVisible() and not runs
