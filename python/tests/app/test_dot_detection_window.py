# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The dot detection window: settings with a camera's own values, the live check, the one-line answer, the estimate
from measured speeds, where the dots go, and the run with its cancellation. Reading video is left to the checks
against a real session; the worker and the run are fakes that record what they are asked."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QPushButton, QWidget

from posetrak.db.db import create_session


@pytest.fixture()
def capture_db(tmp_path):
    conn = create_session(tmp_path / "dots.db")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("INSERT INTO mocap_sessions (id, recorded_at) VALUES ('sess1', '2026-01-01T00:00:00Z')")
    conn.execute("INSERT INTO captures (id, session_id, capture_number) VALUES ('cap1', 'sess1', 1)")
    for n, (ci, label) in enumerate((("ci1", "cam_A"), ("ci2", "cam_B")), 1):
        conn.execute("INSERT INTO camera_instances (id, camera_model_id, label) VALUES (?, 'cm1', ?)", (ci, label))
        conn.execute(
            "INSERT INTO capture_videos (id, shot_id, camera_instance_id, file_path, first_video_frame,"
            " last_video_frame, actual_fps) VALUES (?, 'cap1', ?, '/dev/null', 0, 1200, 120.0)", (f"sv{n}", ci))
    conn.execute("INSERT INTO sync_configs (id, shot_id, created_by, name) VALUES ('sync1', 'cap1', 'x', 'Wand sync 2')")
    conn.execute("INSERT INTO trials (id, capture_id, name, time_start_s, time_end_s) VALUES ('trial1', 'cap1', 'T', 0, 10)")
    conn.execute("INSERT INTO pose_observation_sequences (id, shot_id, sync_config_id, time_start_s, time_end_s,"
                 " pose_model) VALUES ('seq1', 'cap1', 'sync1', 0.0, 8.0, 'soma77')")
    conn.execute("INSERT INTO sequence_persons (sequence_id, person_id, person_name) VALUES ('seq1', 0, 'Alice')")
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture(autouse=True)
def own_settings(tmp_path, monkeypatch):
    path = str(tmp_path / "ui.ini")
    monkeypatch.setattr("app.ui.dot_detection_window._settings", lambda: QSettings(path, QSettings.Format.IniFormat))


class FakeWorker(QObject):
    picture = Signal(object)
    verdict = Signal(object)
    failed = Signal(str)
    busy = Signal(str)
    working = Signal(str, str, float)
    made: list = []

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args, self.calls = args, []
        FakeWorker.made.append(self)

    def start(self):
        self.calls.append(("start",))

    def stop(self):
        self.calls.append(("stop",))

    def configure(self, *a):
        self.calls.append(("configure", *a))

    def check(self, *a):
        self.calls.append(("check", *a))

    def why(self, *a, **k):
        self.calls.append(("why", *a, k))


class FakeFrames(QObject):
    """``ToolFrames`` without the decoding: records what the window asks for."""

    picture = Signal(str, int, object)
    failed = Signal(str, str)
    made: list = []

    def __init__(self, *args):
        super().__init__()
        self.args, self.timings, self.shown, self.closed = args, [], [], False
        FakeFrames.made.append(self)

    def use(self, sync_id):
        self.timings.append(sync_id)

    def show(self, t, labels):
        self.shown.append((t, labels))

    def close(self):
        self.closed = True


class FakeJob(QObject):
    camera_frames = Signal(str, int, int)
    preparing = Signal(str, str)
    attached = Signal(str)
    stopped = Signal(str)
    finished = Signal(str)
    error = Signal(str)
    progress = Signal(int, str)
    last = None

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args, self.kwargs, self.running, self.cancelled = args, kwargs, False, False
        FakeJob.last = self

    def start(self):
        self.running = True

    def isRunning(self):
        return self.running

    def cancel(self):
        self.cancelled = True


@pytest.fixture()
def window(qapp, capture_db, tmp_path, monkeypatch):
    from app.ui import dot_detection_window as dw

    FakeWorker.made, FakeFrames.made = [], []
    monkeypatch.setattr(dw, "DotCheckWorker", FakeWorker)
    monkeypatch.setattr(dw, "ToolFrames", FakeFrames)
    monkeypatch.setattr(dw, "DotRunJob", FakeJob)
    win = dw.open_dot_detection(capture_db, tmp_path / "dots.db", "trial1")
    yield win
    win.close()


def picture(label="cam_A", generation=1, accepted=2, rejected=(("too_small", 3), ("background", 1))):
    image = QImage(960, 540, QImage.Format_RGB32)
    image.fill(QColor("#304050"))
    return {"label": label, "frame": 12, "time": 1.0, "size": (1920, 1080), "image": image, "generation": generation, "background": True,
            "accepted": [(100.0 * i, 50.0, 8.0) for i in range(accepted)],
            "rejected": [(10.0 * i, 20.0, why, 1.0) for why, n in rejected for i in range(n)]}


# --- the settings are the command's --------------------------------------------------------------------


def test_option_defaults_are_the_commands(qapp):
    """The window starts from the values ``detect run --type dots`` has without options."""
    from posetrak.cli.detect import cmd_run
    from posetrak.detection.dot_run import DOT_DEFAULTS

    params = {p.name: p for p in cmd_run.params}
    for name, value in DOT_DEFAULTS.items():
        assert params[name].default == value or (params[name].multiple and value == ()), name


def test_a_camera_has_its_own_value_shown_in_bold_with_a_reset(window):
    window.edit.setCurrentIndex(window.edit.findData("cam_A"))
    field = window.fields["dot_threshold"]
    assert window.stage.focus == "cam_A" and not field.box.font().bold()
    field.box.setValue(200)
    assert window.own == {"cam_A": {"dot_threshold": 200}} and field.box.font().bold() and not field.reset.isHidden()
    assert window.stage.views["cam_A"].override and not window.stage.views["cam_B"].override
    assert window.options()["dot_threshold_by_camera"] == ("cam_A=200",) and window.options()["dot_threshold"] == 235
    window.edit.setCurrentIndex(window.edit.findData("cam_B"))
    assert field.box.value() == 235 and not field.box.font().bold()          # cam_B has no value of its own
    window.edit.setCurrentIndex(window.edit.findData("cam_A"))
    field.reset.click()
    assert window.own["cam_A"] == {} and field.box.value() == 235 and window.options()["dot_threshold_by_camera"] == ()
    field.box.setValue(200)
    field.box.setValue(235)                              # a camera's value equal to All is not an override
    assert window.own["cam_A"] == {}


def test_all_cameras_changes_what_a_camera_without_its_own_uses(window):
    window.fields["dot_min_area"].box.setValue(2.0)
    options = window.options()
    assert options["dot_min_area"] == 2.0 and options["dot_min_area_by_camera"] == ()
    window.edit.setCurrentIndex(window.edit.findData("cam_B"))
    assert window.fields["dot_min_area"].box.value() == 2.0


def test_shared_settings_cannot_be_edited_for_one_camera(window):
    window.edit.setCurrentIndex(window.edit.findData("cam_A"))
    assert window.fields["dot_threshold"].isEnabled()
    assert not window.fields["dot_blacklist_radius_px"].isEnabled()


def test_background_none_is_the_commands_no_background(window):
    window.background.setCurrentIndex(window.background.findData("none"))
    options = window.options()
    assert options["dot_background_mode"] == "subtract" and not options["dot_bg_subtract"]
    assert options["dot_mask_segmentation"] is None
    assert not window.fields["dot_bg_sample_count"].isEnabled()
    window.background.setCurrentIndex(window.background.findData("blacklist"))
    assert window.options()["dot_background_mode"] == "blacklist"


# --- opening --------------------------------------------------------------------------------------------


def test_opens_on_the_trial_with_the_timing_shown_not_chosen(window):
    assert window.time.range == (0, 10) and window.stage.focus == "cam_A"
    from PySide6.QtWidgets import QLabel

    assert "Timing: Wand sync 2" in [w.text() for w in window.side.findChildren(QLabel)]
    assert not [w for w in window.side.findChildren(QLabel) if w.text() == "Timing"]      # nothing to pick
    assert window._sync_id == "sync1" and FakeWorker.made[-1].args[2] == "sync1"


def test_opened_from_the_dot_view_takes_its_range_playhead_and_camera(qapp, capture_db, tmp_path, monkeypatch):
    from app.ui import dot_detection_window as dw

    monkeypatch.setattr(dw, "DotCheckWorker", FakeWorker)
    win = dw.open_dot_detection(capture_db, tmp_path / "dots.db", "trial1", time_range=(2.0, 4.0), playhead=3.5,
                                camera="cam_B")
    assert win.time.range == (2.0, 4.0) and win.time.playhead == 3.5 and win.stage.focus == "cam_B"
    win.close()


# --- the live check --------------------------------------------------------------------------------------


def test_a_change_checks_the_playhead_frame_large_camera_first_after_a_pause(window):
    worker = FakeWorker.made[-1]
    window.stage.set_focus("cam_B")
    worker.calls.clear()
    window.fields["dot_threshold"].box.setValue(220)
    assert all(v.dimmed is False for v in window.stage.views.values())           # nothing was shown yet
    assert window._check_timer.interval() == 300 and window._check_timer.isActive()
    window._check_now()
    kinds = [c[0] for c in worker.calls]
    assert kinds == ["configure", "check"]
    configure, check = worker.calls
    assert configure[3] == ["cam_A", "cam_B"] and configure[4]["dot_threshold"] == 220
    assert check[1] == window.time.playhead and check[2] == ["cam_B", "cam_A"]      # the large camera first
    window._check_now()
    assert [c[0] for c in worker.calls[2:]] == ["check"]                            # no new settings, no reconfigure


def test_pictures_are_dimmed_until_their_result_and_stale_ones_dropped(window):
    worker = FakeWorker.made[-1]
    window._check_now()
    generation = window._generation
    worker.picture.emit(picture(generation=generation))
    view = window.stage.views["cam_A"]
    assert view.image is not None and not view.dimmed
    window.fields["dot_threshold"].box.setValue(220)
    assert view.dimmed
    window._check_now()
    worker.picture.emit(picture(generation=generation))                 # an answer to the earlier request
    assert view.dimmed
    worker.picture.emit(picture(generation=window._generation))
    assert not view.dimmed


def test_the_legend_counts_the_large_cameras_frame(window):
    window._check_now()
    FakeWorker.made[-1].picture.emit(picture(generation=window._generation))
    counts = {name: n for name, _c, n in window.legend.classes}
    assert counts["dots"] == 2 and counts["too small"] == 3 and counts["background"] == 1
    assert window.legend.hidden == {"too small"}                       # off at the start


def test_playhead_arrow_keys_step_a_frame_of_the_large_camera(window):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtCore import QEvent

    window.time.set_playhead(1.0)
    window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Right, Qt.NoModifier))
    assert window.time.playhead == pytest.approx(1.0 + 1 / 120)
    window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Left, Qt.NoModifier))
    assert window.time.playhead == pytest.approx(1.0)


# --- why not detected ------------------------------------------------------------------------------------


def test_hover_asks_about_the_area_and_the_answer_is_one_line(window):
    worker = FakeWorker.made[-1]
    window._check_now()
    worker.picture.emit(picture(generation=window._generation))
    worker.calls.clear()
    window.stage.query.emit("cam_A", 100.0, 50.0, 4.0)
    assert window._hover_timer.isActive() and not worker.calls
    window._ask_hover()
    label, frame, point, extra = worker.calls[0][1:]
    assert (label, frame, point) == ("cam_A", 12, (200.0, 100.0)) and extra == {"radius": 8.0}   # shown picture is half size
    window._on_verdict({"why": ("rejected: background bright (veto 0.70) · passes at veto 1.0", "details")})
    assert window.why.text().startswith("rejected: background bright") and window.why.toolTip() == "details"
    assert window._hover_timer.interval() == 400


def test_the_answer_is_a_tooltip_only_while_the_pointer_has_not_moved(window, monkeypatch):
    shown = []
    monkeypatch.setattr("app.ui.dot_detection_window.QToolTip.showText", lambda pos, text, widget: shown.append(text))
    monkeypatch.setattr(type(window.stage), "underMouse", lambda self: True)
    worker = FakeWorker.made[-1]
    window._check_now()
    worker.picture.emit(picture(generation=window._generation))
    window.stage.query.emit("cam_A", 100.0, 50.0, 4.0)
    window._ask_hover()
    window.stage.query.emit("cam_A", 101.0, 50.0, 4.0)                    # the pointer moved before the answer came
    window._on_verdict({"why": ("stale", "details")})
    assert shown == []
    window._ask_hover()
    window._on_verdict({"why": ("rejected: background bright", "details")})
    assert shown == ["rejected: background bright"]
    assert not hasattr(window, "_pinned") and not hasattr(window.stage, "pinned")


def test_dimmed_pictures_say_what_is_awaited(window):
    window._check_now()
    FakeWorker.made[-1].picture.emit(picture(generation=window._generation))
    view = window.stage.views["cam_A"]
    window._changed(False)
    assert view.dimmed and view.busy_text == "Checking…" and view._spinner.isActive()
    window._on_working("cam_A", "background", 0.4)
    assert view.busy_text == "Background 40 %"
    window._on_working("cam_B", "frame", -1.0)
    assert window.stage.views["cam_B"].busy_text == "Loading frame…"
    window._on_working("cam_B", "file", 0.37)               # the video file's hash is being read
    assert window.stage.views["cam_B"].busy_text == "Checking video file 37 %"
    FakeWorker.made[-1].picture.emit(picture(generation=window._generation))
    assert view.busy_text == "" and not view._spinner.isActive()


def test_a_picture_without_its_background_is_shown_and_labelled(window):
    window._check_now()
    FakeWorker.made[-1].picture.emit({**picture(generation=window._generation), "background": False})
    view = window.stage.views["cam_A"]
    assert view.image is not None and view.busy_text == "No background yet"
    window._on_working("", "", -1.0)                       # the worker ends its pass: the label stays
    assert view.busy_text == "No background yet"


def test_enter_escape_and_clicks_return_the_keyboard_to_the_pictures(window):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QAbstractSpinBox, QApplication

    window.show()
    spin = window.findChildren(QAbstractSpinBox)[0]
    for key in (Qt.Key_Return, Qt.Key_Escape):
        spin.setFocus()
        QTest.keyClick(spin, key)
        QApplication.processEvents()
        assert window.focusWidget() is window.stage, key
    window.time.start_box.setFocus()
    QTest.mouseClick(window.time.canvas, Qt.LeftButton, Qt.NoModifier, QPoint(5, 5))
    assert window.focusWidget() is window.stage
    window.time.set_playhead(1.0)
    spin.setFocus()
    QTest.keyClick(spin, Qt.Key_Return)
    QApplication.processEvents()
    QTest.keyClick(window.focusWidget(), Qt.Key_Right)         # a real key event, delivered to the focused widget
    assert window.time.playhead == pytest.approx(1.0 + 1 / 120)
    view = window.stage.views["cam_A"]
    spin.setFocus()
    QTest.mouseClick(view, Qt.LeftButton, Qt.NoModifier, QPoint(5, 5))
    assert window.focusWidget() is view


def test_why_line_forms():
    from posetrak.detection.dot_check import WHY_LINE_CHARS, why_line

    args = {"threshold": 235, "min_area": 4.0, "max_area": 400.0, "max_saturation": 255.0, "blacklist_frac": 0.7}
    base = {"args": args, "camera": "c", "frame": 1, "peak": 162, "around": 80, "blob": None, "passes": []}
    line, _ = why_line({**base, "reason": "background", "blob": {"x": 1, "y": 1, "area": 9.0, "compactness": 0.9},
                        "passes": [{"blacklist_frac": 1.0}]})
    assert line == "rejected: background bright (veto 0.70) · passes at veto 1"
    line, tip = why_line({**base, "reason": "below_threshold", "passes": [{"threshold": 160}]})
    assert line == "no dot: brightest 162, threshold 235 · passes at 160" and "no pixel above the threshold 235" in tip
    line, _ = why_line({**base, "reason": "detected", "blob": {"x": 1, "y": 1, "area": 15.2, "compactness": 0.9}})
    assert line == "candidate · 4.4 px wide, round"
    line, _ = why_line({**base, "reason": "too_small", "blob": {"x": 1, "y": 1, "area": 3.0, "compactness": 0.9},
                        "passes": [{"min_area": 3.0}], "run": {"tracklet": 3, "tracklet_frames": 9, "too_short": True, "on_mask": None, "slot": None}})
    assert line.startswith("rejected: too small (min 4) · passes at min size 3") and len(line) <= WHY_LINE_CHARS
    line, _ = why_line({**base, "reason": "too_small", "passes": [{"threshold": 100, "min_area": 1.0}] * 1,
                        "blob": {"x": 1, "y": 1, "area": 3.0, "compactness": 0.9}})
    assert len(line) <= WHY_LINE_CHARS


# --- the estimate -------------------------------------------------------------------------------------------


def test_estimate_text_rounding():
    from posetrak.detection.dot_run import estimate_text

    assert estimate_text(5) == "under 30 s" and estimate_text(40) == "about 30 s" and estimate_text(50) == "about 1 min"
    assert estimate_text(100) == "about 90 s" and estimate_text(200) == "about 3 min" and estimate_text(560) == "about 9 min"
    assert estimate_text(700) == "about 10 min" and estimate_text(1000) == "about 15 min"


def test_estimate_uses_measured_speeds_after_the_first_run(capture_db):
    from posetrak.detection.dot_run import estimated_seconds, measured_speeds

    constants = estimated_seconds(capture_db, "cap1", ["cam_A", "cam_B"], 0.0, 10.0, False)
    assert constants == pytest.approx(10 * 240 * 0.0125)
    assert estimated_seconds(capture_db, "cap1", ["cam_A"], 0.0, 10.0, True) == pytest.approx(10 * 120 * 0.016)
    speeds = measured_speeds(None, wall_s=130.0, prepare_s=10.0, frames=2400, cameras=2, uses_background=True)
    assert speeds == {"background": 0.05, "background_build": 5.0}
    assert estimated_seconds(capture_db, "cap1", ["cam_A", "cam_B"], 0.0, 10.0, True, speeds) == pytest.approx(130.0)
    assert estimated_seconds(capture_db, "cap1", ["cam_A"], 0.0, 10.0, False, speeds) == pytest.approx(10 * 120 * 0.0125)
    assert measured_speeds(speeds, wall_s=5.0, prepare_s=5.0, frames=100, cameras=1, uses_background=False) == speeds


def test_window_shows_the_estimate_only(window):
    assert window.status.text() == "Ready · about 30 s"          # 10 s of two 120 fps cameras at the constants
    window.background.setCurrentIndex(window.background.findData("none"))
    assert window.status.text().startswith("Ready") and ("about" in window.status.text() or "under" in window.status.text())
    assert "frame" not in window.status.text() and "ms" not in window.status.text()


# --- where the dots go ----------------------------------------------------------------------------------


def test_the_four_situations_before_the_run(capture_db):
    from app.pose.dot_detection import attach_line, attach_plan

    (item,) = attach_plan(capture_db, "cap1", "sync1", 0.0, 10.0)
    assert (item.person, item.state) == ("Alice", "add") and attach_line(item) == "Dots go to: Alice"
    assert attach_plan(capture_db, "cap1", "sync1", 9.0, 10.0) == []
    assert attach_line(None) == "No tracked person here; dots stay with the trial"
    capture_db.execute("INSERT INTO detection_runs (id, shot_id, sync_config_id, time_start_s, time_end_s,"
                       " detector_model, pose_model, created_at, name)"
                       " VALUES ('r1', 'cap1', 'sync1', 0, 10, 'x', 'y', '2026-01-01', 'Dots 3')")
    capture_db.execute("INSERT INTO pose_observations (sequence_id, camera_instance_id, video_frame, timestamp_s, person_id,"
                       " source, detection_run_id, kp_blob) VALUES ('seq1', 'ci1', 0, 0.0, 0, 'dots', 'r1', x'00')")
    (item,) = attach_plan(capture_db, "cap1", "sync1", 0.0, 10.0)
    assert item.state == "has_dots" and attach_line(item) == "Alice has dots from Dots 3"
    capture_db.execute("INSERT INTO pose_observation_edits (id, sequence_id, camera_instance_id, video_frame, kp_blob,"
                       " kp_mask) VALUES ('e1', 'seq1', 'ci1', 0, x'00', x'00')")
    (item,) = attach_plan(capture_db, "cap1", "sync1", 0.0, 10.0)
    assert item.state == "in_use" and attach_line(item) == "Alice has dots in use; this run stays separate"


def test_the_line_after_the_run():
    from app.pose.dot_detection import AttachItem, attach_done

    alice = AttachItem("s1", "Alice", "has_dots", ("Dots 3",))
    assert attach_done([("added", AttachItem("s1", "Alice", "add"))]) == "Done · dots added to Alice"
    assert attach_done([("replaced", alice)]) == "Done · dots replaced in Alice"
    assert attach_done([("kept", alice)]) == "Done · Alice keeps Dots 3"
    assert attach_done([("separate", alice)]) == "Done · not added to Alice"
    assert attach_done([]) == "Done"


def test_window_shows_where_the_dots_go_and_the_replace_choice(window, capture_db):
    from PySide6.QtWidgets import QLabel

    def lines():
        return [w.text() for w in window._attach_holder.findChildren(QLabel)]

    assert lines() == ["Dots go to: Alice"] and not window.replace
    window.time.set_range(9.0, 10.0, emit=True)
    assert lines() == ["No tracked person here; dots stay with the trial"]


# --- the run ---------------------------------------------------------------------------------------------------


def test_run_shows_elapsed_and_left_and_ends_with_one_line(window, monkeypatch):
    from app.ui import dot_detection_window as dw

    window.run_button.click()
    job = FakeJob.last
    assert job.running and window.run_button.text() == "Stop" and not window.side.isEnabled()
    assert job.args[:6] == (str(window._session_path), "cap1", "sync1", 0, 10, ["cam_A", "cam_B"])
    assert job.kwargs["trial_id"] == "trial1" and [i.person for i in job.kwargs["attach"]] == ["Alice"]
    job.preparing.emit("cam_A", "video 1 of 2: reading the frame list")
    assert "elapsed · video 1 of 2: reading the frame list" in window.progress.text()
    job.camera_frames.emit("cam_A", 600, 1200)
    job.camera_frames.emit("cam_B", 1200, 1200)
    assert window.stage.views["cam_A"].progress == 0.5 and window.stage.views["cam_B"].progress == 1.0
    assert "elapsed" in window.progress.text() and "left" in window.progress.text()
    job.attached.emit("Done · dots added to Alice")
    job.running = False
    job.finished.emit("run1")
    assert window.status.text() == "Done · dots added to Alice" and window.run_button.text() == "Run"
    window._on_busy("Checking cam_A")
    window._on_busy("")                                   # the check after the run does not overwrite how it ended
    assert window.status.text() == "Done · dots added to Alice"
    window.fields["dot_threshold"].box.setValue(220)      # a change makes the status the estimate again
    assert window.status.text().startswith("Ready") and ("about" in window.status.text() or "under" in window.status.text())
    window.fields["dot_threshold"].box.setValue(235)
    assert window.side.isEnabled() and window.stage.views["cam_A"].progress is None
    speeds = dw.stored_speeds()
    assert "background" in speeds and speeds["background"] > 0


def test_stop_cancels_and_says_nothing_was_added(window):
    window.run_button.click()
    job = FakeJob.last
    window.run_button.click()
    assert job.cancelled and not window.run_button.isEnabled()
    job.running = False
    job.stopped.emit("run1")
    assert window.status.text() == "Stopped · nothing was added" and window.run_button.isEnabled()


def test_close_during_a_run_only_asks_it_to_stop(window):
    window.run_button.click()
    window.close()
    assert FakeJob.last.cancelled and window.isVisible()
    FakeJob.last.running = False


def test_a_range_beyond_the_trial_is_run(window):
    window.time.set_range(0.0, 12.0)             # the trial is 0-10 s
    FakeJob.last = None
    window.run_button.click()
    assert FakeJob.last.args[3:5] == (0.0, 12.0) and FakeJob.last.kwargs["trial_id"] == "trial1"
    FakeJob.last.running = False


def test_the_range_choice_lists_every_trial_of_the_capture(window, capture_db, monkeypatch):
    capture_db.execute("INSERT INTO trials (id, capture_id, name, time_start_s, time_end_s)"
                       " VALUES ('trial2', 'cap1', 'U', 11, 20)")
    listed = []
    monkeypatch.setattr(window.time, "set_choices", listed.extend)
    window._show_trials()
    assert [span for _name, span, _on in listed] == [(0, 10), (11, 20)]


# --- the run job ------------------------------------------------------------------------------------------------


class _FakePipeline:
    """Reports frames until the stop event is set; ``cancel_after`` sets it itself after that report."""

    def __init__(self, stop_event, cancel_after=None):
        self.stop, self.cancel_after = stop_event, cancel_after

    def run(self, on_progress=None, on_camera_done=None, on_prepare=None, on_camera_progress=None):
        for done in range(1, 6):
            if self.stop.is_set():
                break
            on_progress(done, 5, "1 videos")           # a time map run counts its videos together under such a name
            on_camera_progress("camA", done, 5)         # and reports each camera by its id
            if done == self.cancel_after:
                self.stop.set()
            time.sleep(0.01)
        status = "failed" if self.stop.is_set() else "complete"
        return SimpleNamespace(detection_run_id="run1", status=status)


def _job(tmp_path, monkeypatch, cancel_after=None, **kw):
    from app.pose import dot_detection

    monkeypatch.setattr(dot_detection, "open_session", lambda path: SimpleNamespace(
        close=lambda: None, execute=lambda *_: [("camA", "cam_A")]))
    monkeypatch.setattr(
        dot_detection, "build_dot_pipeline",
        lambda *a, stop_event=None, **k: _FakePipeline(stop_event, cancel_after))
    job = dot_detection.DotRunJob(str(tmp_path / "x.db"), "cap1", "sync1", 0.0, 1.0, ["cam_A"], {}, **kw)
    seen = {"frames": [], "finished": [], "stopped": [], "error": [], "attached": []}
    job.camera_frames.connect(lambda *a: seen["frames"].append(a))
    job.finished.connect(seen["finished"].append)
    job.stopped.connect(seen["stopped"].append)
    job.error.connect(seen["error"].append)
    job.attached.connect(seen["attached"].append)
    return job, seen


def test_run_reports_frames_per_camera(qapp, tmp_path, monkeypatch, capfd):
    job, seen = _job(tmp_path, monkeypatch)
    job.run()
    assert seen["frames"][-1] == ("cam_A", 5, 5) and seen["finished"] == ["run1"] and not seen["stopped"]
    assert seen["attached"] == ["Done"]


def test_cancel_stops_quietly(qapp, tmp_path, monkeypatch, capfd):
    job, seen = _job(tmp_path, monkeypatch, cancel_after=2)
    job.run()
    assert seen["stopped"] == ["run1"] and not seen["finished"] and not seen["error"] and not seen["attached"]
    assert "Traceback" not in capfd.readouterr().err


def test_a_run_that_fails_by_itself_is_an_error(qapp, tmp_path, monkeypatch, capfd):
    job, seen = _job(tmp_path, monkeypatch)
    monkeypatch.setattr(_FakePipeline, "run", lambda self, **k: SimpleNamespace(detection_run_id="r", status="failed"))
    job.run()
    assert seen["error"] and not seen["finished"] and not seen["stopped"]


def test_the_run_goes_to_the_sequences_the_plan_allows(qapp, tmp_path, monkeypatch):
    from app.pose.dot_detection import AttachItem
    from posetrak.db import sequence_dots

    calls = []

    def add(session, run_id, sequence, cameras, replace):
        calls.append((run_id, sequence, replace))
        if sequence == "seq4":
            raise RuntimeError("no frame numbering")
        return sequence_dots.AddDotsResult(7, 0, 0)

    monkeypatch.setattr(sequence_dots, "add_dots_to_sequence", add)
    monkeypatch.setattr("app.pose.dot_detection.resolve_camera", lambda session, label, flag: "ci1")
    items = [AttachItem("seq1", "Alice", "add"), AttachItem("seq2", "Bob", "has_dots", ("Dots 3",)),
             AttachItem("seq3", "Cy", "in_use"), AttachItem("seq4", "Di", "add"),
             AttachItem("seq5", "Ed", "has_dots", ("Dots 1",))]
    job, seen = _job(tmp_path, monkeypatch, attach=items, replace=frozenset({"seq5"}))
    job.run()
    assert calls == [("run1", "seq1", False), ("run1", "seq4", False), ("run1", "seq5", True)]
    text, _, reasons = seen["attached"][0].partition("\n")
    assert text == "Done · dots added to Alice · dots replaced in Ed · not added to Cy, Di · Bob keeps Dots 3"
    assert "Di: no frame numbering" in reasons and seen["finished"] == ["run1"]


# --- the worker's queue -------------------------------------------------------------------------------------------


def test_a_pile_of_requests_is_answered_by_the_latest():
    from app.pose.dot_detection import coalesce

    requests = [("check", 1.0, ["a"], 1), ("why", "a", 1, (0, 0), None, 3.0), ("configure", 0, 5, ["a"], {}),
                ("check", 2.0, ["a"], 2), ("check", 3.0, ["a"], 3), ("why", "a", 1, (5, 5), None, 3.0)]
    assert coalesce(requests) == [("configure", 0, 5, ["a"], {}), ("check", 3.0, ["a"], 3), ("why", "a", 1, (5, 5), None, 3.0)]
    assert coalesce([("check", 1.0, ["a"], 1), ("check", 2.0, ["a"], 2)]) == [("check", 2.0, ["a"], 2)]


def test_worker_threads_end_with_the_window(window):
    worker = FakeWorker.made[-1]
    window.close()
    assert ("stop",) in worker.calls


def test_carry_counts_line(qapp):
    from app.pose.dot_detection import counts_text
    from posetrak.markers.carry import CarryPreview

    assert counts_text(CarryPreview(195, 4, 13, 1010, 13, ())) == \
        "kept 195 · check 17 (4 merged, 13 split) · not in this run's range 1010 · no dot nearby 13"
    assert counts_text(CarryPreview(3, 0, 0, 0, 0, ())) == "kept 3"


def test_carry_panel_lists_checks_as_links_and_stores_only_on_keep(qapp, monkeypatch):
    from app.pose import dot_detection as dd
    from posetrak.markers.carry import CarryPreview, CheckRow, EarlierRun

    jobs = []

    class Job(QObject):
        done = Signal(object)
        failed = Signal(str)

        def __init__(self, session, trial, source, new, store):
            super().__init__()
            self.args = (source, new, store)
            jobs.append(self)

        def start(self):
            self.done.emit(CarryPreview(5, 1, 0, 2, 1, (CheckRow("merged", "c1", "cam_A", 7, 12, 1.2),)))

        def isRunning(self):
            return False

    monkeypatch.setattr(dd, "CarryJob", Job)
    panel = dd.CarryPanel("s.db", "trial1", "new", [EarlierRun("a", "Dots 1", 9), EarlierRun("b", "Dots 2", 4)])
    said, shown = [], []
    panel.finished.connect(said.append)
    panel.show_tracklet.connect(lambda *a: shown.append(a))
    assert panel.title.text() == "Keep your edits of a previous dot detection?"     # the name only in the dropdown
    assert [panel.source.itemText(i) for i in range(2)] == ["Dots 1 (9 decisions)", "Dots 2 (4 decisions)"]
    assert jobs[0].args == ("a", "new", False) and panel.source.isVisibleTo(panel)
    assert '<a href="0">' in panel.rows.text()
    panel._open_row("0")
    assert shown == [("c1", 7, 12)]
    panel.keep_btn.click()
    assert jobs[-1].args == ("a", "new", True) and said == ["Kept 6 of 9 decisions from Dots 1"]
    assert not panel.keep_btn.isEnabled() and not panel.skip_btn.isEnabled() and not panel.source.isEnabled()
    assert not panel.show_btn.isEnabled()        # nothing can be changed once the work has started
    panel.skip_btn.click()
    assert said == ["Kept 6 of 9 decisions from Dots 1"]


def test_carry_counts_of_a_choice_left_while_counting_are_dropped(qapp, monkeypatch):
    from app.pose import dot_detection as dd
    from posetrak.markers.carry import CarryPreview, EarlierRun

    jobs = []

    class SlowJob(QObject):                 # answers only when the test says so
        done = Signal(object)
        failed = Signal(str)

        def __init__(self, session, trial, source, new, store):
            super().__init__()
            self.source = source
            jobs.append(self)

        def start(self):
            pass

        def answer(self, kept):
            self.done.emit(CarryPreview(kept, 0, 0, 0, 0, ()))

    monkeypatch.setattr(dd, "CarryJob", SlowJob)
    panel = dd.CarryPanel("s.db", "trial1", "new", [EarlierRun("a", "Dots 4", 9), EarlierRun("b", "Dots 3", 4)])
    panel.source.setCurrentIndex(1)         # Dots 4 -> Dots 3 -> Dots 4 before any count arrives
    panel.source.setCurrentIndex(0)
    assert [j.source for j in jobs] == ["a", "b", "a"] and panel.source.isEnabled()
    jobs[1].answer(3)                       # Dots 3's count arrives late: not shown under Dots 4
    assert panel.counts.text() == "Counting…" and not panel.keep_btn.isEnabled()
    jobs[0].answer(5)                       # so is that of the first Dots 4 count, superseded
    assert panel.counts.text() == "Counting…"
    jobs[2].answer(7)
    assert panel.counts.text() == "kept 7" and panel.keep_btn.isEnabled()


def test_carry_checks_are_plain_text_until_the_new_run_has_proposals(qapp, monkeypatch):
    from app.pose import dot_detection as dd
    from posetrak.markers.carry import CarryPreview, CheckRow, EarlierRun

    class Job(QObject):
        done = Signal(object)
        failed = Signal(str)

        def __init__(self, *args):
            super().__init__()

        def start(self):
            self.done.emit(CarryPreview(5, 1, 0, 2, 1, (CheckRow("merged", "c1", "cam_A", 7, 12, 1.2),)))

    monkeypatch.setattr(dd, "CarryJob", Job)
    has = [False]
    panel = dd.CarryPanel("s.db", "trial1", "new", [EarlierRun("a", "Dots 1", 9)], openable=lambda: has[0])
    assert "<a " not in panel.rows.text() and "no dot proposals yet" in panel.rows.text()
    assert "merged · cam_A · 1.20 s" in panel.rows.text()
    assert panel.source.isVisibleTo(panel)          # the name is in the dropdown, even with one run
    has[0] = True
    panel.show_btn.click()                          # proposals were made meanwhile: links now
    assert '<a href="0">merged · cam_A · 1.20 s</a>' == panel.rows.text()


def test_keep_and_a_run_with_nothing_to_keep_make_the_runs_proposals(window, monkeypatch):
    from app.ui import dot_detection_window as dw
    from app.ui import dot_view, marker_windows
    from posetrak.db import manage_subject

    asked, made = [], []
    monkeypatch.setattr(manage_subject, "subject_id_for_sequence", lambda conn, seq: {"seq1": "harri"}.get(seq))
    monkeypatch.setattr(dot_view, "proposal_inputs",
                        lambda conn, capture, run, subjects: asked.append((run, subjects)) or (
                            {"set_ids": ["set"], "detection_run": run, "pose_runs": ["pose"], "t0": 1.0, "t1": 2.0},
                            ""))

    class Thread(QObject):
        done = Signal(object)
        failed = Signal(str)
        finished = Signal()

        def __init__(self, path, job):
            super().__init__()
            self.job = job

        def start(self):
            made.append(self.job)
            self.done.emit(120)

    monkeypatch.setattr(marker_windows, "JobThread", Thread)
    heard = []
    window.proposals_made.connect(heard.append)
    window._run_attach = [dw.AttachItem("seq1", "Harri", "in_use")]
    monkeypatch.setattr(dw, "earlier_runs", lambda *a: [])
    monkeypatch.setattr(dw, "uncarried_review", lambda *a: "")
    window._status("Done · dots added to Harri")       # the line the run ended with
    window._offer_carry("new")                      # nothing to keep: proposals at once
    assert asked == [("new", {"harri"})] and len(made) == 1 and heard == ["new"]
    assert window.status.text() == "Done · dots added to Harri · 120 dot proposals made"

    from posetrak.markers.carry import EarlierRun

    class Panel(QWidget):
        finished = Signal(str)
        working = Signal(str)
        store_failed = Signal(str)
        show_tracklet = Signal(str, int, int)

        def __init__(self, *args, **kw):
            super().__init__()

    monkeypatch.setattr(dw, "CarryPanel", Panel)
    monkeypatch.setattr(dw, "earlier_runs", lambda *a: [EarlierRun("a", "Dots 4", 2)])
    window._offer_carry("newer")
    assert window._carry_dialog.windowTitle() == "Keep your edits of a previous dot detection?"
    window._carry_panel.finished.emit("")           # Skip: no proposals
    assert len(made) == 1
    window._offer_carry("newer")
    window._carry_panel.finished.emit("Kept 2 of 2 decisions from Dots 4")
    assert asked[-1] == ("newer", {"harri"}) and len(made) == 2 and heard == ["new", "newer"]
    assert window.status.text() == "Kept 2 of 2 decisions from Dots 4 · 120 dot proposals made"
    window.auto_propose = False                     # a window that leaves proposals to its host
    window._offer_carry("newest")
    window._carry_panel.finished.emit("Kept 1 of 1 decisions from Dots 4")
    assert len(made) == 2


def test_carry_dialog_opens_only_where_an_earlier_review_overlaps(window, monkeypatch):
    from app.ui import dot_detection_window as dw
    from posetrak.markers.carry import EarlierRun

    class Panel(QWidget):
        finished = Signal(str)
        working = Signal(str)
        store_failed = Signal(str)
        show_tracklet = Signal(str, int, int)

        def __init__(self, *args, **kw):
            super().__init__()
            self.show_btn, self.skip_btn, self.keep_btn = (QPushButton(t) for t in ("Show", "Skip", "Keep"))

    monkeypatch.setattr(dw, "CarryPanel", Panel)
    monkeypatch.setattr(dw, "earlier_runs", lambda *a: [])
    monkeypatch.setattr(dw, "uncarried_review", lambda *a: "")
    window._offer_carry("new")
    assert window._carry_panel is None and not window.run_bar.isHidden() and window._carry_dialog is None
    monkeypatch.setattr(dw, "uncarried_review", lambda *a: "Reviewed decisions exist on Dots 4")
    window._offer_carry("new")
    assert window._carry_panel is None and window.status.text().startswith("Reviewed decisions exist on Dots 4")
    monkeypatch.setattr(dw, "earlier_runs", lambda *a: [EarlierRun("a", "Dots 1", 2)])
    window._offer_carry("new")
    assert not window.run_bar.isHidden() and window._carry_panel is not None and window._carry_dialog.isVisible()
    assert [b.text() for b in (window._carry_panel.show_btn, window._carry_panel.skip_btn, window._carry_panel.keep_btn)] == ["Show", "Skip", "Keep"]
    panel, dialog = window._carry_panel, window._carry_dialog
    panel.working.emit("Keeping your review from Dots 1…")           # Keep: the dialog goes, the window shows the work
    assert not dialog.isVisible() and window.status.text() == "Keeping your review from Dots 1…"
    panel.store_failed.emit("Not kept: boom")
    assert dialog.isVisible() and window.status.error and window.status.text() == "Not kept: boom"
    panel.finished.emit("Kept 2 of 2 decisions from Dots 1")
    assert window._carry_panel is None and window._carry_dialog is None
    assert window.status.text() == "Kept 2 of 2 decisions from Dots 1"


def test_runs_on_different_timings_block_run_until_a_timing_is_chosen(window, monkeypatch):
    from app.ui import dot_detection_window as dw

    chosen = []
    runs = {"cfg-a": ["Dots 1"], "cfg-b": ["Dots 2"]}
    monkeypatch.setattr(dw, "trial_work_timings", lambda *a: runs)
    window._add_timing_choice()
    assert window.timing_choice.count() == 2 and "Dots 2" in window.timing_choice.itemText(1)
    window.timing_choice.setCurrentIndex(1)
    monkeypatch.setattr(dw, "choose_trial_timing", lambda conn, trial, config: chosen.append(config))
    monkeypatch.setattr(window, "_timing", lambda: ("cfg-b", ""))
    window.timing_button.click()
    assert chosen == ["cfg-b"] and window._sync_id == "cfg-b" and window.run_button.isEnabled()


def test_verdict_sentences(qapp):
    from posetrak.detection.dot_check import verdict_lines

    result = {"camera": "cam_A", "frame": 12, "reason": "too_small", "peak": 240, "around": 80,
              "blob": {"x": 5.0, "y": 6.0, "area": 3.0}, "passes": [{"min_area": 2.0}],
              "args": {"threshold": 235, "min_area": 4.0, "max_area": 400.0, "max_saturation": 255.0, "blacklist_frac": 0.7},
              "run": None}
    lines = verdict_lines(result)
    assert lines[0] == "cam_A frame 12: blob under the minimum area 4.0"
    assert "  would be detected with --dot-min-area 2" in lines
    assert lines[-1] == "  the run has no candidate here"
    assert verdict_lines({**result, "reason": "below_threshold", "passes": [], "blob": None})[0].endswith(
        "no pixel above the threshold 235")


def test_the_dialog_no_longer_offers_dots(qapp, capture_db, tmp_path):
    from app.pose.run_detection_dialog import RunDetectionDialog

    dialog = RunDetectionDialog(conn=capture_db, session_path=tmp_path / "dots.db", capture_id="cap1",
                                time_start_s=0.0, time_end_s=10.0)
    assert not hasattr(dialog, "_type_combo") and not hasattr(dialog, "_dot_panel")


# --- a dot run's page and the worker's passes -------------------------------------------------------------------


def test_a_dot_run_page_has_no_finalise_step(capture_db, qapp):
    from PySide6.QtWidgets import QLabel, QPushButton

    from app.ui.content_panels import StandaloneRunPanel

    capture_db.execute("INSERT INTO detection_runs (id, shot_id, sync_config_id, time_start_s, time_end_s, detector_model,"
                       " pose_model, created_at, name, detector_type, config_json, status)"
                       " VALUES ('d1', 'cap1', 'sync1', 0, 10, 'x', 'y', '2026-01-01', 'Dots 9', 'aruco',"
                       " '{\"dot_detection\": {}}', 'complete')")
    capture_db.commit()
    panel = StandaloneRunPanel(capture_db, "d1")
    text = " ".join(label.text() for label in panel.findChildren(QLabel))
    assert "Dots 9" in text and "Not finalised" not in text and "unknown object" not in text
    assert not [b for b in panel.findChildren(QPushButton) if "inalise" in b.text()]


class StubChecker:
    """Counts what the worker asks of a checker whose background takes a call to make."""

    def __init__(self):
        self.has = False
        self.config = SimpleNamespace(uses_background=lambda: True)
        self.calls = []

    def check_files(self, labels):
        self.calls.append("files")

    def needs_background(self, label):
        return not self.has

    def build_backgrounds(self, labels, progress=None, done=None, cancelled=lambda: False):
        self.calls.append("background")
        for label in labels:
            progress(label, 0.5)
        self.has = True
        for label in labels:
            done(label)

    def frame_number(self, label, time_s):
        return 12

    def detect(self, label, frame, img=None, wait_for_background=True):
        import numpy as np

        self.calls.append(("detect", img is not None, wait_for_background))
        return np.zeros((8, 16, 3), np.uint8), [], []


def test_worker_shows_the_frame_without_background_then_again_with_it_and_reuses_work(qapp):
    from app.pose.dot_detection import DotCheckWorker

    worker, checker, got = DotCheckWorker("x", "c", "s", 0.0, 1.0, ["a"]), StubChecker(), []
    worker._version = 0
    worker.picture.connect(lambda p: got.append(p["background"]))
    worker._check_all(checker, 1.0, ["a"], 1)
    assert got == [False, True]                                   # at once without it, then with it
    assert checker.calls == ["files", ("detect", False, False), "background", ("detect", True, True)]
    worker._check_all(checker, 1.0, ["a"], 2)                     # the same frame and values: no work
    assert got == [False, True, True] and checker.calls[4:] == ["files"]
    worker._version += 1                                          # a changed value re-detects on the held frame
    worker._check_all(checker, 1.0, ["a"], 3)
    assert checker.calls[-1] == ("detect", True, False)


def test_worker_reports_each_cameras_background_progress_on_its_own(qapp):
    from app.pose.dot_detection import DotCheckWorker

    worker, checker, seen = DotCheckWorker("x", "c", "s", 0.0, 1.0, ["a", "b"]), StubChecker(), []
    worker._version = 0
    worker.working.connect(lambda label, what, share: seen.append((label, what, share)) if what == "background" else None)
    worker._check_all(checker, 1.0, ["a", "b"], 1)
    assert [x for x in seen if x[2] == 0.5] == [("a", "background", 0.5), ("b", "background", 0.5)]
    assert checker.calls.count("background") == 1                 # one build for both cameras


def test_range_choice_lists_the_trial_and_custom_and_a_typed_range_is_custom(window):
    choice = window.time.choice
    assert [choice.itemText(i) for i in range(choice.count())] == ["T 0–10 s", "Custom"] and choice.currentText() == "T 0–10 s"
    window.time.set_range(1.0, 5.0, emit=True)
    assert choice.currentText() == "Custom"
    choice.activated.emit(0)
    assert window.time.range == (0, 10) and choice.currentText() == "T 0–10 s"


def test_run_is_off_in_red_when_no_camera_is_ticked(window):
    for box in window.use.values():
        box.setChecked(False)
    assert not window.run_button.isEnabled() and window.status.error
    assert window.status.text() == "No camera is selected."
    window.use["cam_A"].setChecked(True)
    assert window.run_button.isEnabled() and not window.status.error and window.status.text().startswith("Ready")


def test_arrow_keys_step_the_playhead_by_a_frame(window):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    before = window.time.playhead
    window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Right, Qt.NoModifier))
    assert window.time.playhead == pytest.approx(before + 1 / 120.0)


def test_plain_pictures_come_from_the_frame_service_until_the_check_of_that_frame_arrives(window):
    frames = FakeFrames.made[-1]
    assert frames.timings[-1] == "sync1" and frames.shown[-1][1] == ["cam_A", "cam_B"]
    window.time.set_playhead(2.0)
    window.time.playhead_moved.emit(2.0)
    assert frames.shown[-1][0] == 2.0                       # at once, not after the check delay
    image = QImage(64, 36, QImage.Format_RGB32)
    image.fill(QColor("#102030"))
    worker = FakeWorker.made[-1]
    worker.picture.emit(picture(generation=window._generation))      # a check of frame 12
    assert window._pictures["cam_A"]["frame"] == 12
    frames.picture.emit("cam_A", 12, image)                  # the same frame: the check stays
    assert window._pictures["cam_A"]["frame"] == 12 and window.stage.views["cam_A"].overlay is not None
    frames.picture.emit("cam_A", 13, image)                  # another frame: plain, no stale blobs
    assert "cam_A" not in window._pictures and window.stage.views["cam_A"].overlay is None
    assert window.stage.views["cam_A"].busy_text == "Checking…"
    frames.failed.emit("", "No picture: x\nmore")
    assert window.why.text() == "No picture: x"
    window.close()
    assert frames.closed
