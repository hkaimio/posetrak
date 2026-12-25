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

from app.fine_timing import RunTiming, SkipButton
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


def test_track_now_uses_the_timing_measured_so_far(tracking, runs, qapp):
    _, widget = tracking
    button, = [b for b in widget.findChildren(SkipButton) if b.isVisible()]
    assert button.text() == "Track now with quick timing"
    button.click()
    assert not button.isEnabled()
    wait_until(qapp, lambda: not widget.is_running())
    assert [r["sync_config_id"] for r in runs] == [None] and not button.isVisible()
    assert "was not waited for" in widget._log.toPlainText()
    widget._start_tracking()                # the next run waits again
    wait_until(qapp, lambda: button.isVisible())
    assert button.isEnabled()
    widget.cancel(wait=True)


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
            pose_model, created_at) VALUES ('run','capture','trial','{config}',40,44,'d','p','2026-01-01T00:00:00+00:00');
        INSERT INTO pose_observation_sequences (id, shot_id, sync_config_id, time_start_s, time_end_s, pose_model,
            detection_run_id) VALUES ('sequence','capture','{config}',40,44,'p','run');
        INSERT INTO skeletons (id, name, yaml_content, created_at) VALUES ('skel','Skeleton','name: x','2026-01-01T00:00:00+00:00');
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


def _run(conn, run_id, config, start, end):
    """A finished tracking run on *config* that tracked from *start* to *end*."""
    conn.execute("INSERT INTO tracking_runs(id,observation_sequence_id,tracker_config_id,skeleton_id,"
                 "extrinsic_calibration_id,sync_config_id,ran_at,posetrak_version,active_camera_ids,marker_names)"
                 " VALUES (?,'sequence','c','skel','ext',?,'2026-01-01','t','[]','[]')", (run_id, config))
    conn.executemany("INSERT INTO tracking_results(run_id,person_id,tracker_step,is_smoothed,timestamp_s,"
                     "tracking_lost,n_inlier_observations,state,cov_diag) VALUES (?,0,?,0,?,0,1,x'00',x'00')",
                     [(run_id, 0, start), (run_id, 1, end)])
    conn.commit()


def test_a_run_shows_the_timing_it_was_made_with(beacon, qapp):
    conn, _, quick = beacon
    conn.execute("PRAGMA foreign_keys = OFF")
    shown = RunTiming()

    def text(run_id):
        shown.show_run(conn, run_id)
        return shown.label.text(), not shown.button.isHidden()

    _run(conn, "quick", quick, 40, 44)
    assert text("quick") == ("Made with quick timing", True)
    version = fine.refine_range(conn, "capture", 40, 44).sync_config_id
    assert text("quick") == ("Made with quick timing", True)        # what was measured since does not change it
    _run(conn, "fine", version, 40, 44)
    assert text("fine") == ("fine · 3 of 3 cameras", False)
    assert "left: fine" in shown.label.toolTip()
    _run(conn, "partly", version, 40, 52)
    assert text("partly")[0].startswith("fine for ") and text("partly")[1]
    # Tracking again helps no camera whose beacon is hidden.
    hidden = fine.refine_range(conn, "capture", 24.5, 26).sync_config_id
    _run(conn, "hidden", hidden, 24.5, 26)
    assert text("hidden") == ("fine · 2 of 3 cameras, middle quick (beacon hidden)", False)
    assert text("quick") == ("Made with quick timing", True)
    assert text(None) == ("—", False)


def test_a_run_on_a_timing_that_cannot_be_fine_shows_its_name(sequence, qapp):  # noqa: F811
    from posetrak.db.trial_sync import timing_name
    from tests.app.test_policy_tracking import _stored_run

    conn, _, sequence_id = sequence
    _stored_run(conn, sequence_id)
    shown = RunTiming()
    shown.show_run(conn, "run")
    config = conn.execute("SELECT sync_config_id FROM tracking_runs").fetchone()[0]
    assert shown.label.text() == timing_name(conn, config) and shown.button.isHidden()


def test_track_again_opens_the_tracker_on_the_runs_sequence(beacon, qapp, monkeypatch, tmp_path):
    from app.ui.content_panels import TrackingRunPanel

    conn, path, quick = beacon
    conn.execute("PRAGMA foreign_keys = OFF")
    _run(conn, "quick", quick, 40, 44)
    opened, changed = [], []

    def dialog(**kwargs):
        def track():
            opened.append(kwargs["sequence_id"])
            _run(conn, "again", quick, 40, 44)
        return SimpleNamespace(exec=track)

    monkeypatch.setattr(ui, "RunTrackerDialog", dialog)
    panel = TrackingRunPanel(conn, "quick", Path(path))
    panel.data_changed.connect(lambda: changed.append(True))
    assert panel._timing.label.text() == "Made with quick timing"
    panel._timing.button.click()
    assert opened == ["sequence"] and changed == [True]


# -- the band under the capture view's time bar ------------------------------------------------------


@pytest.fixture
def capture_view(beacon, qapp):
    from app.ui.content_panels import CapturePanel

    conn, path, _ = beacon
    panel = CapturePanel(conn, "capture", Path(path))
    panel.resize(1000, 900)
    panel.show()
    panel._scrubber.load_timing()
    qapp.processEvents()
    yield panel
    panel.shutdown()
    panel.close()


def _colours(band, time_s):
    """What the band shows at a time, per camera."""
    from app.ui.timing_band import _COLOURS

    image = band.lanes.grab().toImage()
    names = {c.getRgb(): kind for kind, c in _COLOURS.items()}
    x = round(band.lanes._x(time_s))
    shown = {}
    for n, camera in enumerate(band.cameras):  # a line of dashes has gaps
        pixels = {names.get(image.pixelColor(x + dx, n * 6 + dy).getRgb()) for dx in range(4) for dy in (2, 3)} - {None}
        shown[camera] = pixels.pop() if len(pixels) == 1 else pixels or None
    return shown


def test_the_band_shows_each_camera_and_times_the_trial_under_the_pointer(beacon, capture_view, qapp):
    conn, _, quick = beacon
    band, view = capture_view._timing_band, capture_view._scrubber
    assert band.isVisible() and list(band.cameras) == ["left", "middle", "right"]
    assert band.lanes.time_at(band.lanes._x(42.0)) == pytest.approx(42.0, abs=0.01)
    assert set(_colours(band, 42).values()) == {"quick"}
    assert band.words_at(42) == "left - quick\nmiddle - quick\nright - quick"
    action, = band.menu(60).actions()
    assert not action.isEnabled() and "mark a range" in action.text()
    action, = band.menu(42).actions()
    assert action.text() == "Fine timing for this range (40.0–44.0 s)"
    view.seek_synced(41.5)
    action.trigger()
    assert not band.menu(42).actions()[0].isEnabled()       # one at a time
    assert "Fine timing for 40.0–44.0 s" in band.status.text() and band.stop_button.isVisible()
    wait_until(qapp, lambda: not band.job.busy, timeout_s=90)
    wait_until(qapp, lambda: band.status.text() == "Fine: 3 of 3 cameras")
    assert band.stop_button.isHidden()
    assert set(_colours(band, 42).values()) == {"fine"} and set(_colours(band, 60).values()) == {"quick"}
    assert "left - fine" in band.words_at(42) and "left - quick" in band.words_at(60)
    # The pictures follow the finer timing, at the time they were at.
    shown = capture_view._scrubber
    assert shown is not view and shown.config_id == fine.range_timing(conn, "capture", 40, 44).sync_config_id != quick
    assert shown.current_timestamp == pytest.approx(41.5, abs=0.02)
    assert capture_view._config_box.currentData() == quick


def test_a_quick_timing_is_normal_and_a_finely_timed_range_says_so(beacon, qapp):
    from app.setup.solutions_dialog import SupportView
    from posetrak.db.capture_status import capture_status

    conn, _, quick = beacon
    shares = capture_status(conn, "capture").timing.support
    assert shares.unqualified == 0 and 0.3 < shares.quick < 0.9
    fine.refine_range(conn, "capture", 40, 44)
    view = SupportView(conn, {f"{c}-video": c for c in ("left", "middle", "right")}, brief=True)

    def shown(start, end):
        view.show_config(quick, lambda timing: (start, end))
        table = view.camera_table
        return [[table.item(r, c).text().split(" ")[0] if c > 1 else table.item(r, c).text() for c in range(7)]
                for r in range(table.rowCount())]

    assert shown(40.5, 43.5) == [[c, "fine", "100.00", "0.00", "0.00", "0.00", "0.00"] for c in ("left", "middle", "right")]
    assert shown(60, 62) == [[c, "quick", "0.00", "0.00", "0.00", "0.00", "100.00"] for c in ("left", "middle", "right")]
    assert shown(40, 48)[0][1] == "fine for 4.0 of 8.0 s"
    assert view.timeline.column_counts(100)[:, 3].sum() == 0  # nothing is red


def test_a_camera_read_whole_is_shown_as_such(beacon, capture_view):
    from app.setup.solutions_dialog import SupportView

    conn, _, quick = beacon
    band = capture_view._timing_band
    conn.execute("UPDATE camera_timings SET mode = 'whole' WHERE video_id = 'left-video'")
    band.refresh()
    assert _colours(band, 42) == dict(left="whole video", middle="quick", right="quick")
    assert band.words_at(42).splitlines() == ["left - whole video", "middle - quick", "right - quick"]
    assert fine.range_timing(conn, "capture", 40, 44).words == "Timing: quick"
    view = SupportView(conn, {"left-video": "left"})
    view.show_config(quick, lambda timing: (40, 44))
    assert "whole video" in [view.camera_table.item(r, 1).text() for r in range(3)]
    conn.execute("UPDATE camera_timings SET mode = 'whole'")
    assert fine.range_timing(conn, "capture", 40, 44).words == "Timing: whole video"


def test_the_tooltip_is_that_moment_only(beacon, capture_view):
    conn, _, _ = beacon
    band = capture_view._timing_band
    fine.refine_range(conn, "capture", 24.5, 26)
    band.refresh()
    assert _colours(band, 25) == dict(left="fine", middle="quick", right="fine")
    assert band.words_at(25) == "left - fine\nmiddle - quick\nright - fine"
    # Only the right camera has started here: no line is drawn where a camera has no video.
    assert band.words_at(3.5) == "left - no video\nmiddle - no video\nright - quick"
    assert _colours(band, 3.5) == dict(left=None, middle=None, right="quick")


def test_the_line_under_the_band_follows_the_playhead(beacon, capture_view, qapp):
    conn, _, _ = beacon
    band = capture_view._timing_band
    fine.refine_range(conn, "capture", 24.5, 26)
    band.refresh()

    def line(time_s):
        capture_view._scrubber.seek_synced(time_s)
        qapp.processEvents()
        return band.status.text()

    assert line(25) == "Fine: 2 of 3 cameras"
    assert line(60) == "Quick: 3 of 3 cameras"
    assert line(25) == "Fine: 2 of 3 cameras"
    assert line(3.5) == "Quick: 1 of 1 cameras"


def test_a_camera_without_timing_has_its_line(beacon, capture_view, qapp):
    conn, _, _ = beacon
    conn.execute("INSERT INTO camera_instances (id, camera_model_id, label) VALUES ('late', 'model', 'late')")
    conn.execute("INSERT INTO capture_videos (id, shot_id, camera_instance_id, file_path, first_video_frame,"
                 " last_video_frame, actual_fps) VALUES ('late-video', 'capture', 'late', 'late.mp4', 0, 9, 60)")
    band = capture_view._timing_band
    band.refresh()
    qapp.processEvents()
    assert band.words_at(42) == "late - no timing\nleft - quick\nmiddle - quick\nright - quick"
    assert _colours(band, 42) == dict(late="no timing", left="quick", middle="quick", right="quick")
    assert band.status.text() == "Quick: 3 of 4 cameras"


def test_the_tooltip_reads_nothing(beacon, capture_view):
    conn, _, _ = beacon
    band, asked = capture_view._timing_band, []
    conn.set_trace_callback(asked.append)
    words = {band.words_at(t / 10) for t in range(30, 760)}
    conn.set_trace_callback(None)
    assert len(words) > 1 and not asked


@pytest.mark.parametrize("matrix", [
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((.152286, 1.052583, -.204868), (.114503, .786281, .099216), (-.003882, -.048116, 1.051998)),  # no red
    ((.367322, .860646, -.227968), (.280085, .672501, .047413), (-.01182, .04294, .968881)),  # no green
    ((1.255528, -.076749, -.178779), (-.078411, .930809, .147602), (.004733, .691367, .3039)),  # no blue
])
def test_the_colours_of_the_band_differ_for_everyone(matrix):
    """Distances in OKLab x 100 after the simulation of Machado et al. (2009); about 2 is just visible."""
    import itertools

    import numpy as np

    from app.ui.timing_band import _COLOURS

    def lab(colour):
        c = np.array(colour.getRgbF()[:3])
        linear = np.clip(np.array(matrix) @ np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4), 0, 1)
        cones = np.cbrt(np.array([[.41222, .53633, .05145], [.2119, .6807, .1074], [.0883, .28172, .62998]]) @ linear)
        return 100 * np.array([[.21045, .79362, -.00407], [1.978, -2.42859, .45059], [.0259, .78277, -.80868]]) @ cones

    assert min(np.linalg.norm(lab(a) - lab(b)) for a, b in itertools.combinations(_COLOURS.values(), 2)) > 9


def test_the_marked_range_goes_before_the_trial(capture_view, reading, qapp):
    capture_view._start_s, capture_view._end_s, capture_view._marked = 50.0, 53.0, {"start", "end"}
    band = capture_view._timing_band
    band.menu(42).actions()[0].trigger()
    wait_until(qapp, lambda: "2 of 4 cameras" in band.status.text())
    assert band.status.text() == "Fine timing for 50.0–53.0 s: 2 of 4 cameras" and band.stop_button.isVisible()
    assert reading.asked[0][1:3] == (50.0, 53.0)
    band.stop_button.click()
    wait_until(qapp, lambda: not band.job.busy)
    assert band.status.text() == "Stopped. What was read is kept." and band.stop_button.isHidden()
    capture_view._scrubber.seek_synced(60)
    qapp.processEvents()
    assert band.status.text() == "Quick: 3 of 3 cameras"


def test_closing_the_capture_view_stops_the_reading(capture_view, reading, qapp):
    band = capture_view._timing_band
    band.time_range(40.0, 44.0)
    wait_until(qapp, lambda: reading.asked)
    thread = band.job._thread
    capture_view.shutdown()
    assert thread.isFinished() and not band.job.busy


def test_no_band_for_a_timing_that_cannot_be_fine(sequence, tmp_path, qapp):  # noqa: F811
    from app.ui.content_panels import CapturePanel

    conn, session_path, _ = sequence
    capture = conn.execute("SELECT id FROM captures").fetchone()[0]
    panel = CapturePanel(conn, capture, Path(session_path))
    panel._scrubber.load_timing()
    assert panel._timing_band.isHidden()
    panel.shutdown()


# -- fine timing on a trial in the tree --------------------------------------------------------------


@pytest.fixture
def window(beacon, qapp, tmp_path, monkeypatch):
    """The main window on the drawn capture, with no page open."""
    from PySide6.QtCore import QSettings

    import app.ui.main_window as main_window
    from posetrak.db.db import create_registry

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda *a: settings)
    monkeypatch.setattr(main_window.MainWindow, "_read_whole_videos", lambda *a: None)
    win = main_window.MainWindow(create_registry(tmp_path / "registry.db"))
    win.show()
    assert win.open_session_file(Path(beacon[1]))
    yield win
    win.close()


def _trial_action(window):
    from PySide6.QtWidgets import QMenu

    menu = QMenu(window)
    window._tree._trial_menu(menu, "trial")
    return next(a for a in menu.actions() if a.text().startswith("Fine timing"))


def test_a_trial_in_the_tree_is_timed_finely_without_its_capture_open(beacon, window, qapp):
    from posetrak.db.trial_sync import set_trial_effective_config, trial_effective_config

    conn, _, quick = beacon
    set_trial_effective_config(conn, "trial", quick)
    conn.commit()
    action = _trial_action(window)
    assert action.text() == "Fine timing" and action.isEnabled()
    action.trigger()
    assert window._fine_label.text() == "Fine timing for Trial…" and window._fine_stop.isVisible()
    again = _trial_action(window)
    assert again.text() == "Fine timing (another one is running)" and not again.isEnabled()
    wait_until(qapp, lambda: not window._fine_job.busy, timeout_s=90)
    assert window._fine_label.text() == "Timing: fine · 3 of 3 cameras" and window._fine_stop.isHidden()
    done = _trial_action(window)
    assert done.text() == "Fine timing (already fine)" and not done.isEnabled()
    assert trial_effective_config(conn, "trial") == fine.range_timing(conn, "capture", 40, 44).sync_config_id != quick


def test_the_open_trial_page_shows_the_finer_timing(beacon, window, qapp):
    from posetrak.db.trial_sync import set_trial_effective_config

    conn, _, quick = beacon
    set_trial_effective_config(conn, "trial", quick)
    conn.commit()
    window._tree.restore_selection("trial")
    page = window._content.widget(1)
    page.show_timing()
    table = page._support[0].camera_table
    assert table.item(0, 1).text() == "quick"
    window._fine_job.start_trial(window._session_conn, "trial")
    wait_until(qapp, lambda: not window._fine_job.busy, timeout_s=90)
    assert window._content.widget(1) is page and table.item(0, 1).text() == "fine"


def test_the_open_capture_follows_a_trial_started_from_the_tree(window, reading, qapp):
    window._tree.restore_selection("capture")
    page = window._content.widget(1)
    window._fine_job.start_trial(window._session_conn, "trial")
    wait_until(qapp, lambda: "2 of 4 cameras" in window._fine_label.text())
    assert page._timing_band.status.text() == "Fine timing for Trial: 2 of 4 cameras"
    assert not page._timing_band.menu(42).actions()[0].isEnabled()  # one at a time
    window._tree.restore_selection("trial")  # another page: the reading goes on
    assert window._fine_job.busy
    window._tree.restore_selection("capture")
    page = window._content.widget(1)
    view = page._scrubber
    reading.go.set()
    wait_until(qapp, lambda: not window._fine_job.busy)
    assert page._scrubber is not view and page._timing_band.stop_button.isHidden()


def test_stopping_a_trial_and_closing_the_window_end_the_reading(window, reading, qapp):
    window._fine_job.start_trial(window._session_conn, "trial")
    wait_until(qapp, lambda: reading.asked)
    window._fine_stop.click()
    wait_until(qapp, lambda: not window._fine_job.busy)
    assert window._fine_label.text() == "Stopped. What was read is kept."
    window._fine_job.start_trial(window._session_conn, "trial")
    wait_until(qapp, lambda: len(reading.asked) == 2)
    thread = window._fine_job._thread
    window.close()
    assert thread.isFinished() and not window._fine_job.busy


def test_a_trial_without_such_a_timing_says_so(beacon, window):
    conn, _, _ = beacon
    conn.execute("UPDATE trials SET time_start_s = 900, time_end_s = 910")
    conn.commit()
    assert _trial_action(window).text() == "Fine timing (no timing in its range)"
    conn.execute("DELETE FROM sync_wand_analyses")
    conn.commit()
    action = _trial_action(window)
    assert action.text() == "Fine timing (no timing that can be made fine)" and not action.isEnabled()
    conn.execute("ALTER TABLE sync_map_policies RENAME TO gone")  # stands for damaged rows
    conn.commit()
    assert _trial_action(window).text() == "Fine timing (no timing that can be made fine)"


# -- bookmarks ---------------------------------------------------------------------------------------


@pytest.fixture
def bookmarked(beacon):
    """The drawn capture with cameras started at 10:00:00 and bookmarks at 10, 20 and 30 s; the second is undone."""
    from posetrak.db.capture_control import add_bookmark

    conn, _, _ = beacon
    for camera in ("left", "right"):
        conn.execute("INSERT INTO capture_events (capture_id, camera_instance_id, start_cmd_ts, start_ack_ts,"
                     " start_confirm_ts, confidence, status) VALUES ('capture', ?, '2026-01-01T10:00:00+00:00',"
                     " '2026-01-01T10:00:00+00:00', '2026-01-01T10:00:00.200+00:00', 'confirmed', 'ok')", (camera,))
    for second, note in ((10, "clap"), (20, "undone"), (30, None)):
        add_bookmark(conn, "capture", f"2026-01-01T10:00:{second}+00:00", note=note)
    conn.execute("UPDATE capture_bookmarks SET deleted = 1 WHERE note = 'undone'")
    add_bookmark(conn, "capture", "2026-01-01T12:00:00+00:00", note="long after")  # has no time
    conn.commit()


def test_bookmarks_are_marks_that_move_the_playhead(beacon, bookmarked, capture_view, qapp):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    row = capture_view._bookmarks
    assert row.isVisible() and [words.splitlines()[0] for _, words in row.marks] == ["clap", "Bookmark"]
    (first, words), _ = row.marks
    # Median of the two cameras: 9.9 s into videos that began at 4.123 s and 3.0 s of the beacon's time.
    assert first == pytest.approx(9.9 + (4.123 + 3.0) / 2, abs=0.05)
    assert words == f"clap\n{first:.2f} s ± 0.56 s"
    x = row._x(first)
    image = row.grab().toImage()
    assert image.pixelColor(round(x), 4) == row.palette().windowText().color() != image.pixelColor(round(x) + 20, 4)
    assert row.marks_at(x + 3) == [row.marks[0]] and row.marks_at(x + 20) == []
    QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=QPoint(round(x) + 20, 5))
    assert capture_view._scrubber.current_timestamp != pytest.approx(first)
    QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=QPoint(round(x), 5))
    assert capture_view._scrubber.current_timestamp == pytest.approx(first)


def test_no_row_without_bookmarks(capture_view):
    assert capture_view._bookmarks.isHidden()
