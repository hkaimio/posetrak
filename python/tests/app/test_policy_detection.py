# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Detection on a trial pinned to a policy time map, and the read-only view of its result.

The videos, ledgers and time map are real; the person boxes and keypoints come
from stand-ins whose keypoint x coordinate is the native frame ordinal.
"""
import numpy as np
import pytest
from PySide6.QtWidgets import QTabWidget

from app.pose.main import DetectionJob
from app.pose.run_detection_dialog import RunDetectionDialog
from app.ui.content_panels import StandaloneRunPanel
from posetrak.db.time_maps import import_time_map
from posetrak.db.trial_sync import set_trial_effective_config
from posetrak.detection.backends import PersonDetection, PoseResult
from tests.app.conftest import REVIEW_VIDEO_FRAMES as _FRAMES
from tests.app.conftest import REVIEW_VIDEO_RATE as _RATE
from tests.app.conftest import wait_until
from tests.app.test_policy_scrub import _interval, _legacy_config, _session

_LABELS = ["gopro_a", "gopro_b"]
# Both cameras start at shared time zero; camera b has an unqualified stretch inside the trial range.
_GAP = range(50, 60)
_START_S, _END_S = 40.0004 / _RATE, 80 / _RATE


def _policy_session(tmp_path, videos, *, select=True):
    conn = _session(tmp_path, videos)
    conn.execute("INSERT INTO camera_modes(id,camera_model_id,name,width_px,height_px) "
                 "VALUES ('mode','model','test',64,48)")
    for video_id in videos:
        camera = f"cam-{video_id[-1]}"
        conn.execute("INSERT INTO camera_instances(id,camera_model_id,label) VALUES (?,?,?)",
                     (camera, "model", f"gopro_{video_id[-1]}"))
    conn.execute("UPDATE capture_videos SET camera_mode_id='mode'")
    intervals = {
        "video-a": [_interval(0, _FRAMES, "observed")],
        "video-b": [_interval(0, _GAP.start, "observed"), _interval(_GAP.start, _GAP.stop, "unqualified"),
                    _interval(_GAP.stop, _FRAMES, "observed")],
    }
    clock = {"id": "clock", "pts_segment": 0, "rate": 1.0, "offset_s": 0.0, "source_kind": "manual",
             "reference": {"id": "beacon", "kind": "beacon_effective", "location": [0.0, 0.0]},
             "uncertainty": {"covariance": None, "systematic_status": "unknown"}}
    config = import_time_map(conn, "capture", {
        "schema": "posetrak.time-map.v2",
        "required_capabilities": ["frame-ledger-v1", "support-intervals-v2", "spatial-reference-v1"],
        "policy": {"id": "qualified"},
        "videos": {video_id: {"camera_id": f"cam-{video_id[-1]}", "source_sha256": index.ledger.source_sha256,
                              "ledger": index.ledger.to_dict(), "models": [clock], "intervals": intervals[video_id]}
                   for video_id, (_, index, _images) in videos.items()},
    }, verify_sources=False)
    conn.execute("INSERT INTO extrinsic_calibrations(id,session_id,calibrated_at,method) "
                 "VALUES ('ext','session','now','test')")
    conn.execute("INSERT INTO extrinsic_entries(extrinsic_calibration_id,camera_instance_id,R,t) "
                 "VALUES ('ext','cam-a',x'00',x'00')")
    conn.execute("UPDATE captures SET extrinsic_calibration_id='ext'")
    conn.execute("INSERT INTO trials(id,capture_id,name,time_start_s,time_end_s) "
                 "VALUES ('trial','capture','Trial 1',?,?)", (_START_S, _END_S))
    if select:
        conn.execute("INSERT INTO capture_sync_selections (capture_id, sync_config_id) VALUES ('capture',?)", (config,))
        set_trial_effective_config(conn, "trial", config)
    conn.commit()
    return conn, config


class _Boxes:
    name = "fake-detector"

    def start_camera(self, cam, first_frame, last_frame):
        pass

    def wants(self, cam, video_frame):
        return True

    def prepare(self, cam, video_frame, image):
        return video_frame

    def detect(self, works):
        return [[PersonDetection(track_id=1, bbox=np.array([32, 24, 20, 30], np.float32), confidence=0.9)]
                for _ in works]

    def run_inputs(self):
        return {}

    def options(self):
        return {}


class _Estimator:
    name = "rtmpose-l-133kp"
    input_size = (384, 288)
    device = "cpu"

    def __init__(self):
        self.seen = []

    def estimate_batch(self, items):
        results = []
        for image, detections in items:
            # The review video stores the frame number in the blue channel.
            keypoints = np.full((133, 3), [float(np.median(image[:, :, 0])), 5.0, 0.9], np.float32)
            results.append([PoseResult(track_id=d.track_id, keypoints=keypoints) for d in detections])
        return results

    def options(self):
        return {}


def _run_job(monkeypatch, tmp_path, config, cancel_at=None, **kwargs):
    """Run a DetectionJob in this thread with stand-in models; return its signals. It is cancelled when a text of its
    preparation ends with *cancel_at*."""
    monkeypatch.setattr("posetrak.detection.backends_rtmdet.YOLOXDetector",
                        lambda **kw: type("D", (), {"device": "cpu"})())
    monkeypatch.setattr("posetrak.detection.box_sources.YoloxBoxSource", lambda detector: _Boxes())
    monkeypatch.setattr("posetrak.detection.pose_model_choice.create_estimator", lambda model: _Estimator())
    job = DetectionJob(str(tmp_path / "session.db"), "capture", config, _START_S, _END_S,
                       "yolox-x", "rtmpose-l-133kp", 0.3, refine_hands=False, **kwargs)
    seen = {"finished": [], "error": [], "preparing": [], "frames": [], "cameras": [], "summary": []}
    job.summary.connect(seen["summary"].append)
    job.finished.connect(seen["finished"].append)
    job.error.connect(seen["error"].append)
    job.preparing.connect(lambda *a: seen["preparing"].append(a))
    seen["stopped"] = []
    job.stopped.connect(lambda: seen["stopped"].append(True))
    if cancel_at:
        job.preparing.connect(lambda _label, text: text.endswith(cancel_at) and job.cancel())
    job.camera_frames.connect(lambda *a: seen["frames"].append(a))
    job.camera_progress.connect(lambda *a: seen["cameras"].append(a[:2]))
    job.run()
    assert not seen["error"], seen["error"]
    return seen


@pytest.fixture
def policy_run(qapp, tmp_path, review_videos, monkeypatch):
    conn, config = _policy_session(tmp_path, review_videos)
    seen = _run_job(monkeypatch, tmp_path, config, policy_trial_id="trial")
    yield conn, config, seen["finished"][0], seen
    conn.close()


# -- dialog -------------------------------------------------------------


def test_dialog_fixes_config_and_range_and_marks_2d_only_cameras(qapp, tmp_path, review_videos, monkeypatch):
    conn, config = _policy_session(tmp_path, review_videos)
    conn.execute("INSERT INTO seg_quality_runs(id,shot_id,time_start_s,time_end_s,created_at,persons_json) "
                 "VALUES ('seg','capture',0,1e9,'2026-01-01','[]')")
    conn.commit()
    started = []
    monkeypatch.setattr(DetectionJob, "start", lambda self: started.append(self))
    monkeypatch.setattr("app.pose.pose_model_gui.prepare_pose_model", lambda parent, requested: (requested, None))
    dlg = RunDetectionDialog(conn, tmp_path / "session.db", trial_id="trial")

    from PySide6.QtWidgets import QLabel
    texts = [label.text() for label in dlg.findChildren(QLabel)]
    assert "gopro_a" in texts
    assert "gopro_b — 2D only (no extrinsics)" in texts
    # The segmentation numbers its masks by video index, so it is not offered, with the reason.
    assert dlg._bbox_source_combo is None
    assert any("numbers its masks by video frame index" in t for t in texts)
    locked = (dlg._sync_combo, dlg._start_spin, dlg._end_spin)
    assert not any(w.isEnabled() for w in locked)
    assert dlg._detector_combo.isEnabled() and dlg._run_btn.isEnabled()

    dlg._on_run()
    job = started[0]
    # The stored range, not the rounded value the spin box shows.
    assert (job._sync_config_id, job._time_start_s, job._time_end_s) == (config, _START_S, _END_S)
    assert job._policy_trial_id == "trial" and job._seg_run_id is None

    assert dlg._cam_label.text() == "Loading the models…"
    dlg._on_preparing("gopro_a", "using stored frame list")
    assert dlg._camera_rows["gopro_a"][1].text() == "using stored frame list"
    assert dlg._cam_label.text() == "using stored frame list"
    assert dlg._close_btn.text() == "Stop" and dlg._close_btn.isEnabled()
    dlg._close_btn.click()
    assert job._stop.is_set() and not dlg._close_btn.isEnabled()
    dlg._on_camera_frames("gopro_b", 15, 30)
    assert dlg._camera_rows["gopro_b"][0].value() == 50
    assert dlg._camera_rows["gopro_b"][1].text() == "15/30 frames"

    monkeypatch.setattr("app.pose.run_detection_dialog.QMessageBox.critical", lambda *a: None)
    dlg._on_error("boom")
    assert not any(w.isEnabled() for w in locked)
    assert dlg._run_btn.isEnabled()
    conn.close()


def test_dialog_cannot_be_dismissed_while_a_policy_run_is_working(qapp, tmp_path, review_videos):
    conn, _ = _policy_session(tmp_path, review_videos)
    dlg = RunDetectionDialog(conn, tmp_path / "session.db", trial_id="trial")
    dlg.show()
    dlg._job = type("Job", (), {"isRunning": lambda self: True})()
    dlg.reject()
    assert dlg.isVisible()
    dlg._job = None
    dlg.reject()
    assert not dlg.isVisible()
    conn.close()


def test_dialog_refuses_a_trial_without_a_range(qapp, tmp_path, review_videos):
    from PySide6.QtWidgets import QLabel

    conn, _ = _policy_session(tmp_path, review_videos)
    conn.execute("UPDATE trials SET time_end_s = NULL")
    dlg = RunDetectionDialog(conn, tmp_path / "session.db", trial_id="trial")
    assert not dlg._run_btn.isEnabled()
    assert any("This trial has no time range." in label.text() for label in dlg.findChildren(QLabel))
    conn.close()


def test_dialog_leaves_an_unpinned_trial_as_it_was(qapp, tmp_path, review_videos):
    conn, _ = _policy_session(tmp_path, review_videos, select=False)
    _legacy_config(conn, review_videos)
    dlg = RunDetectionDialog(conn, tmp_path / "session.db", trial_id="trial")
    assert dlg._policy_config is None and not dlg._camera_rows
    assert dlg._sync_combo.isEnabled() and dlg._start_spin.isEnabled()
    assert dlg._sync_combo.count() == 2
    conn.close()


# -- job ----------------------------------------------------------------


def test_job_records_the_trial_and_reports_each_camera(policy_run):
    conn, config, run_id, seen = policy_run
    row = conn.execute("SELECT trial_id,sync_config_id,status FROM detection_runs WHERE id=?", (run_id,)).fetchone()
    assert tuple(row) == ("trial", config, "complete")
    assert seen["preparing"] == [(label, f"video {n} of 2: {text}") for n, label in enumerate(_LABELS, 1) for text in (
        "checking for a stored frame list", "reading the frame list", "frame list read")] + [
        (label, "waiting for frames") for label in _LABELS]
    final = {label: (done, total) for label, done, total in seen["frames"]}
    # Every frame in range is processed, including camera b's ten unqualified ones.
    assert final == {"gopro_a": (39, 39), "gopro_b": (39, 39)}
    assert seen["cameras"][-1] == (2, 2)
    assert conn.execute(
        "SELECT COUNT(DISTINCT video_frame) FROM detection_keypoints "
        "WHERE shot_video_id='video-b' AND video_frame BETWEEN ? AND ?",
        (_GAP.start, _GAP.stop - 1)).fetchone()[0] == len(_GAP)


def test_a_job_that_decodes_or_has_the_frame_lists_stored_detects_the_same(policy_run, tmp_path, monkeypatch):
    from posetrak.analysis.native_source import NativeSource, NativeSourceError

    conn, config, first_run, _ = policy_run

    def refused(*args, **kwargs):
        raise NativeSourceError("no list", "frame_mismatch")

    def no_decode(*args, **kwargs):
        raise AssertionError("the scan decoded although a frame list is stored")

    def rows(run_id):
        return [tuple(r) for r in conn.execute(
            "SELECT shot_video_id,video_frame,track_id,keypoints FROM detection_keypoints "
            "WHERE detection_run_id=? ORDER BY 1,2,3", (run_id,))]

    monkeypatch.setattr("posetrak.analysis.native_source.packet_index", refused)
    decoded = _run_job(monkeypatch, tmp_path, config, policy_trial_id="trial")
    for n, label in enumerate(_LABELS, 1):
        assert (label, f"video {n} of 2: frame list stored for next time") in decoded["preparing"]
    monkeypatch.setattr(NativeSource, "_decode_index", no_decode)
    stored = _run_job(monkeypatch, tmp_path, config, policy_trial_id="trial")
    for n, label in enumerate(_LABELS, 1):
        assert (label, f"video {n} of 2: using stored frame list") in stored["preparing"]
    assert rows(first_run)
    assert rows(decoded["finished"][0]) == rows(stored["finished"][0]) == rows(first_run)


def test_a_job_cancelled_while_it_lists_the_frames_leaves_no_run(qapp, tmp_path, review_videos, monkeypatch):
    conn, config = _policy_session(tmp_path, review_videos)
    seen = _run_job(monkeypatch, tmp_path, config, policy_trial_id="trial", cancel_at="reading the frame list")
    assert seen["stopped"] == [True] and not seen["finished"]
    assert conn.execute("SELECT COUNT(*) FROM detection_runs").fetchone()[0] == 0
    conn.close()


# -- view ---------------------------------------------------------------


def _open_view(panel):
    assert panel._policy_view is None  # opened only when its tab is shown
    panel.findChild(QTabWidget).setCurrentIndex(1)
    return panel._policy_view


@pytest.fixture
def view_panel(qapp, policy_run):
    conn, _, run_id, _ = policy_run
    panel = StandaloneRunPanel(conn, run_id)
    _open_view(panel).load_timing()
    yield panel
    panel.shutdown()


def _settle(qapp, view):
    wait_until(qapp, lambda: not any("loading" in label.text() for label in view._frame_labels))


def test_view_draws_each_frames_own_keypoints(qapp, view_panel, review_videos):
    view = view_panel._policy_view
    view.seek_synced(45 / _RATE)
    _settle(qapp, view)
    assert view.current_frames == [45, 45]
    for cell, overlay, video_id in zip(view._cells, view._keypoint_overlays, ("video-a", "video-b")):
        assert np.array_equal(cell._frame, review_videos[video_id][2][45])
        assert overlay._keypoints[1][0, 0] == pytest.approx(np.median(cell._frame[:, :, 0]))
    assert view._frame_labels[0].text() == f"gopro_a · 45 / {_FRAMES - 1} · wand seen · keypoints: 1 track"


def test_view_shows_unqualified_frames_with_their_keypoints(qapp, view_panel, review_videos):
    view = view_panel._policy_view
    view.seek_synced(55 / _RATE)
    _settle(qapp, view)
    assert view._frame_labels[1].text() == (
        f"gopro_b · 55 / {_FRAMES - 1} · estimated, long gap (outside tested envelope) · keypoints: 1 track")
    frame = view._cells[1]._frame
    assert np.array_equal(frame, review_videos["video-b"][2][55])
    assert view._keypoint_overlays[1]._keypoints[1][0, 0] == pytest.approx(np.median(frame[:, :, 0]))


def test_view_slider_covers_the_run_range(view_panel):
    view = view_panel._policy_view
    low, high = view.time_range_s
    assert _START_S <= low < _START_S + 0.001 and _END_S - 0.0011 <= high < _END_S
    assert (view._global_slider.minimum(), view._global_slider.maximum()) == (round(low * 1000), round(high * 1000))
    assert view.current_timestamp == low
    # The frame nearest to the first slider time starts just before the range.
    view.seek_synced(40.2 / _RATE)
    assert view.current_frames == [40, 40]
    assert "outside the run's range" in view._frame_labels[0].text()


def test_view_draws_nothing_for_a_run_without_native_producers(qapp, policy_run):
    conn, _, run_id, _ = policy_run
    conn.execute("DELETE FROM detection_video_spaces")
    panel = StandaloneRunPanel(conn, run_id)
    try:
        _open_view(panel).load_timing()
        assert "Cannot show this run's keypoints" in panel._policy_view._status.text()
        assert not any(panel._policy_view._found)
    finally:
        panel.shutdown()


def test_unfinished_run_is_not_opened(qapp, policy_run):
    from PySide6.QtWidgets import QLabel

    conn, _, run_id, _ = policy_run
    conn.execute("UPDATE detection_runs SET status='failed' WHERE id=?", (run_id,))
    panel = StandaloneRunPanel(conn, run_id)
    assert panel._policy_view is None
    assert any("Only a completed run" in label.text() for label in panel.findChildren(QLabel))
