# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The detection dialog's type "Reflective dots": settings, the run and its cancellation, the sequences it is attached
to, and the sentences of a verdict. Reading video is left to the checks against a real session; here the pipeline is a
fake that reports frames and honours the stop event."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import click
import pytest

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
            " last_video_frame, actual_fps) VALUES (?, 'cap1', ?, '/dev/null', 0, 1000, 120.0)", (f"sv{n}", ci))
    conn.execute("INSERT INTO sync_configs (id, shot_id, created_by) VALUES ('sync1', 'cap1', 'x')")
    conn.execute("INSERT INTO pose_observation_sequences (id, shot_id, sync_config_id, time_start_s, time_end_s,"
                 " pose_model) VALUES ('seq1', 'cap1', 'sync1', 0.0, 8.0, 'soma77')")
    conn.execute("INSERT INTO sequence_persons (sequence_id, person_id, person_name) VALUES ('seq1', 0, 'Alice')")
    conn.commit()
    yield conn
    conn.close()


def _dialog(capture_db, tmp_path):
    from app.pose.run_detection_dialog import RunDetectionDialog

    return RunDetectionDialog(conn=capture_db, session_path=tmp_path / "dots.db", capture_id="cap1",
                              time_start_s=0.0, time_end_s=10.0)


def test_option_defaults_are_the_commands(qapp):
    """The dialog starts from the values ``detect run --type dots`` has without options."""
    from posetrak.cli.detect import cmd_run
    from posetrak.detection.dot_run import DOT_DEFAULTS

    params = {p.name: p for p in cmd_run.params}
    for name, value in DOT_DEFAULTS.items():
        assert params[name].default == value or (params[name].multiple and value == ()), name


def test_dots_type_hides_the_person_fields_and_shows_the_settings(qapp, capture_db, tmp_path):
    dlg = _dialog(capture_db, tmp_path)
    dlg.show()
    assert dlg._dot_box.isHidden() and dlg._pose_combo.isVisible()
    dlg._type_combo.setCurrentIndex(dlg._type_combo.findData("dots"))
    assert dlg._dot_box.isVisible() and not dlg._pose_combo.isVisible() and not dlg._conf_spin.isVisible()
    dlg._type_combo.setCurrentIndex(0)
    assert dlg._pose_combo.isVisible() and dlg._dot_box.isHidden()


def test_panel_gives_the_commands_options(qapp, capture_db, tmp_path):
    panel = _dialog(capture_db, tmp_path)._dot_panel
    panel.background.setCurrentIndex(panel.background.findData("blacklist"))
    panel.threshold.setValue(220)
    panel.table.item(0, 2).setText("200")           # cam_A threshold
    panel.table.item(1, 2).setText("220")           # cam_B: the same as for all, so no entry of its own
    panel.table.item(1, 3).setText("2")             # cam_B minimum size
    options = panel.options()
    assert options["dot_background_mode"] == "blacklist" and not options["dot_bg_subtract"]
    assert options["dot_threshold_by_camera"] == ("cam_A=200",)
    assert options["dot_min_area_by_camera"] == ("cam_B=2",)
    panel.background.setCurrentIndex(panel.background.findData("none"))
    options = panel.options()
    assert options["dot_background_mode"] == "subtract" and not options["dot_bg_subtract"]
    assert not panel.uses_background()
    panel.table.item(0, 2).setText("bright")
    with pytest.raises(ValueError, match="cam_A: threshold 'bright'"):
        panel.options()


def test_estimate_follows_cameras_and_background(qapp, capture_db, tmp_path):
    from posetrak.detection.dot_run import estimated_seconds

    plain = estimated_seconds(capture_db, "cap1", ["cam_A", "cam_B"], 0.0, 10.0, False)
    assert plain == pytest.approx(10 * 240 * 0.0125)
    assert estimated_seconds(capture_db, "cap1", ["cam_A"], 0.0, 10.0, True) == pytest.approx(10 * 120 * 0.016)
    dlg = _dialog(capture_db, tmp_path)
    dlg._type_combo.setCurrentIndex(1)
    assert "about" in dlg._dot_panel.estimate.text()


def test_sequences_offered_follow_the_range(qapp, capture_db, tmp_path):
    dlg = _dialog(capture_db, tmp_path)
    dlg._type_combo.setCurrentIndex(1)
    assert [b.text() for b in dlg._attach_boxes] == ["Alice — soma77, 0–8 s"]
    assert dlg._attach_boxes[0].isChecked()
    dlg._start_spin.setValue(9.0)
    assert dlg._attach_boxes == []


class _FakePipeline:
    """Reports frames until the stop event is set; ``cancelled`` sets it itself after the first report."""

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
    seen = {"frames": [], "finished": [], "stopped": [], "error": []}
    job.camera_frames.connect(lambda *a: seen["frames"].append(a))
    job.finished.connect(seen["finished"].append)
    job.stopped.connect(seen["stopped"].append)
    job.error.connect(seen["error"].append)
    return job, seen


def test_run_reports_frames_per_camera(qapp, tmp_path, monkeypatch, capfd):
    job, seen = _job(tmp_path, monkeypatch)
    job.run()
    assert seen["frames"][-1] == ("cam_A", 5, 5) and seen["finished"] == ["run1"] and not seen["stopped"]


def test_cancel_stops_quietly(qapp, tmp_path, monkeypatch, capfd):
    job, seen = _job(tmp_path, monkeypatch, cancel_after=2)
    job.run()
    assert seen["stopped"] == ["run1"] and not seen["finished"] and not seen["error"]
    assert "Traceback" not in capfd.readouterr().err


def test_a_run_that_fails_by_itself_is_an_error(qapp, tmp_path, monkeypatch, capfd):
    job, seen = _job(tmp_path, monkeypatch)
    monkeypatch.setattr(_FakePipeline, "run", lambda self, **k: SimpleNamespace(detection_run_id="r", status="failed"))
    job.run()
    assert seen["error"] and not seen["finished"] and not seen["stopped"]


def test_the_run_is_attached_to_the_chosen_sequences(qapp, tmp_path, monkeypatch):
    from posetrak.db import sequence_dots

    calls = []

    def add(session, run_id, sequence, cameras, replace):
        calls.append((run_id, sequence, replace))
        if sequence == "seq2":
            raise RuntimeError("already has dots")
        return sequence_dots.AddDotsResult(7, 0, 0)

    monkeypatch.setattr(sequence_dots, "add_dots_to_sequence", add)
    monkeypatch.setattr("app.pose.dot_detection.resolve_camera", lambda session, label, flag: "ci1")
    job, seen = _job(tmp_path, monkeypatch, sequences=["seq1", "seq2"], replace=True)
    text = []
    job.attached.connect(text.append)
    job.run()
    assert calls == [("run1", "seq1", True), ("run1", "seq2", True)]
    assert "Attached 7 dot rows to sequence seq1" in text[0] and "Not attached to sequence seq2: already has dots" in text[0]
    assert seen["finished"] == ["run1"]


def test_dialog_stop_button_cancels_the_job(qapp, capture_db, tmp_path, monkeypatch):
    from app.pose import dot_detection

    started = threading.Event()

    class Job:
        def __init__(self, *a, **k):
            self.cancelled = False
            for name in ("camera_frames", "preparing", "progress", "attached", "stopped", "finished", "error"):
                setattr(self, name, SimpleNamespace(connect=lambda f: None))

        def start(self):
            started.set()

        def isRunning(self):
            return True

        def cancel(self):
            self.cancelled = True

    monkeypatch.setattr(dot_detection, "DotRunJob", Job)
    dlg = _dialog(capture_db, tmp_path)
    dlg._type_combo.setCurrentIndex(1)
    dlg._on_run()
    assert started.is_set() and dlg._close_btn.text() == "Stop" and dlg._close_btn.isEnabled()
    dlg._close_btn.click()
    assert dlg._job.cancelled and not dlg._close_btn.isEnabled()
    dlg.reject()                                  # Esc during the run only asks it to stop
    assert dlg.result() == 0 and dlg._is_dot_run
    dlg._on_dot_stopped("run1")
    assert dlg._close_btn.text() == "Cancel" and dlg._run_btn.isEnabled()
    assert "Stopped" in dlg._summary_label.text()


def test_verdict_sentences(qapp):
    from posetrak.detection.dot_check import verdict_lines

    result = {"camera": "cam_A", "frame": 12, "reason": "too_small", "peak": 240, "around": 80,
              "blob": {"x": 5.0, "y": 6.0, "area": 3.0}, "passes": [{"min_area": 2.0}],
              "args": {"threshold": 235, "min_area": 4.0, "max_saturation": 255.0, "blacklist_frac": 0.7},
              "run": None}
    lines = verdict_lines(result)
    assert lines[0] == "cam_A frame 12: blob under the minimum area 4.0"
    assert "  would be detected with --dot-min-area 2" in lines
    assert lines[-1] == "  the run has no candidate here"
    assert verdict_lines({**result, "reason": "below_threshold", "passes": [], "blob": None})[0].endswith(
        "no pixel above the threshold 235")


def test_carry_summary_text(qapp):
    from app.pose.dot_detection import carry_text
    from posetrak.markers.carry import Decision, Plan
    from posetrak.markers.review import Edit

    edit = Edit(camera_id="c1", tracklet_id=3, kind="assign", slot="head", first_frame=0, last_frame=9)
    decisions = [Decision(edit, 0, 9, 10, result="carried"), Decision(edit, 20, 29, 10, result="lost")]
    clock = SimpleNamespace(labels={"c1": "cam_A"}, time_of=lambda cam, frame: frame / 10)
    text = carry_text(Plan(decisions, [], [], {"carried": 1, "apart": 0, "lost": 0}, 0), clock)
    assert "cam_A" in text and "all" in text and "Lost (fewer than half" in text and "0.0" not in text.split("Lost")[0]
    assert "No decision to carry." in carry_text(Plan([], [], [], {"carried": 0, "apart": 0, "lost": 0}, 0), clock)
