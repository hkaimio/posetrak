# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Pose detection with segmentation masks as the box source on a policy time map.

The videos, ledgers and time map are those of test_policy_detection. A mask is a rectangle stored
at half the video size whose position depends on the native ordinal it is stored for, so a box
shows which mask was read; the stand-in estimator reports the number held in the frame it was given.
"""
import cv2
import numpy as np
import pytest
from click.testing import CliRunner
from PySide6.QtWidgets import QLabel

from app.pose.main import DetectionJob
from app.pose.run_detection_dialog import RunDetectionDialog
from posetrak.cli.main import main
from posetrak.db import seg_revisions as sr
from posetrak.db.manage_person import find_or_create_person
from posetrak.detection.box_sources import MaskBoxSource
from posetrak.detection.pipeline import DetectionPipeline
from posetrak.detection.stale import StaleFrame, refresh_run
from tests.app.conftest import REVIEW_VIDEO_RATE as _RATE
from tests.app.test_policy_assignment import editor, messages  # noqa: F401  (fixtures)
from tests.app.test_policy_detection import (
    _END_S, _START_S, _Estimator, _policy_session, _run_job, policy_run,  # noqa: F401  (fixture)
)
from tests.app.test_policy_scrub import _legacy_config, _session
from tests.app.test_policy_tracking import _binary, _place_camera_b, sequence  # noqa: F401  (fixture)
from posetrak.tracker.runner import TrackerResult

_RANGE = range(41, 80)  # the native ordinals of both cameras inside the trial range
_MASKED = {"video-a": range(45, 70), "video-b": range(45, 60)}
_EMPTY = ("video-a", 70)  # a stored mask without the person


def _png(ordinal, person=True):
    mask = np.zeros((24, 32), np.uint8)
    if person:
        mask[6:18, 4 + ordinal % 8:12 + ordinal % 8] = 1
    return cv2.imencode(".png", mask)[1].tobytes()


def _box(ordinal):
    """(centre x, centre y, width, height) in video pixels of the rectangle of *ordinal*."""
    return (15.5 + 2 * (ordinal % 8), 23.5, 15.0, 23.0)


def _segmentation(conn, config, masked=_MASKED, empty=(_EMPTY,), run_id="seg"):
    """A native-ordinal segmentation of person Alice with one saved revision of masks."""
    find_or_create_person(conn, "capture", "Alice")
    conn.execute(
        "INSERT INTO seg_quality_runs (id, shot_id, time_start_s, time_end_s, created_at, frame_identity)"
        " VALUES (?, 'capture', 0, 1e9, '2026-01-02', 'native-ordinal')", (run_id,))
    revision = sr.open_revision(conn, run_id)
    frames = sr.native_mask_frames(conn, config)
    for video_id, ordinals in masked.items():
        for ordinal in ordinals:
            frames.write(conn, run_id, video_id, ordinal, revision, _png(ordinal))
    for video_id, ordinal in empty:
        frames.write(conn, run_id, video_id, ordinal, revision, _png(ordinal, person=False))
    sr.close_revision(conn, run_id, revision)
    return revision


def _expected():
    return sorted((video, o) for video, ordinals in _MASKED.items() for o in ordinals)


def test_mask_run_takes_frame_and_mask_of_the_same_ordinal_and_finalises(qapp, tmp_path, review_videos,
                                                                        monkeypatch):
    conn, config = _policy_session(tmp_path, review_videos)
    revision = _segmentation(conn, config)
    seen = _run_job(monkeypatch, tmp_path, config, policy_trial_id="trial", seg_run_id="seg")
    run_id = seen["finished"][0]

    run = conn.execute("SELECT * FROM detection_runs WHERE id = ?", (run_id,)).fetchone()
    assert (run["status"], run["detector_model"], run["trial_id"]) == ("complete", "segmentation", "trial")
    assert (run["seg_quality_run_id"], run["seg_revision"]) == ("seg", revision)

    boxes = conn.execute(
        "SELECT shot_video_id, video_frame, track_id, bbox_x, bbox_y, bbox_w, bbox_h FROM person_detections"
        " WHERE detection_run_id = ? ORDER BY shot_video_id, video_frame", (run_id,)).fetchall()
    assert [(r[0], r[1]) for r in boxes] == _expected()
    for video_id, ordinal, label, *box in boxes:
        assert label == 1 and tuple(box) == pytest.approx(_box(ordinal))

    observations = conn.execute(
        "SELECT v.id, o.video_frame, o.timestamp_s, o.kp_blob, p.person_name FROM pose_observations o"
        " JOIN pose_observation_sequences s ON s.id = o.sequence_id"
        " JOIN sequence_persons p ON p.sequence_id = s.id"
        " JOIN capture_videos v ON v.shot_id = s.shot_id AND v.camera_instance_id = o.camera_instance_id"
        " WHERE s.detection_run_id = ? AND o.source = 'body' ORDER BY v.id, o.video_frame", (run_id,)).fetchall()
    assert [(r[0], r[1]) for r in observations] == _expected()
    for video_id, ordinal, timestamp_s, blob, name in observations:
        assert name == "Alice" and timestamp_s == pytest.approx(ordinal / _RATE, abs=1e-6)
        # The estimator saw the pixels of this very native frame.
        shown = float(np.median(review_videos[video_id][2][ordinal][:, :, 0]))
        assert np.frombuffer(blob, "<f4")[0] == shown

    summary, = seen["summary"]
    assert f"gopro_a: 13 without a mask, 1 with no person in the mask, of {len(_RANGE)}" in summary
    assert f"gopro_b: 24 without a mask, 0 with no person in the mask, of {len(_RANGE)}" in summary
    assert "no person sequence" not in summary

    with pytest.raises(ValueError, match="not available on wand timing"):
        refresh_run(conn, run_id, [StaleFrame("video-a", 45, (1,))], estimator=_Estimator())
    assert conn.execute("SELECT COUNT(*) FROM detection_runs").fetchone()[0] == 1
    conn.close()


def test_mask_run_without_any_mask_in_range_says_so(qapp, tmp_path, review_videos, monkeypatch):
    conn, config = _policy_session(tmp_path, review_videos)
    _segmentation(conn, config, masked={"video-a": [5]}, empty=())
    seen = _run_job(monkeypatch, tmp_path, config, policy_trial_id="trial", seg_run_id="seg")
    assert "39 without a mask" in seen["summary"][0] and "no person sequence was written" in seen["summary"][0]
    assert conn.execute("SELECT COUNT(*) FROM pose_observation_sequences").fetchone()[0] == 0
    conn.close()


def test_cli_detect_run_with_native_segmentation(tmp_path, review_videos, monkeypatch):
    conn, config = _policy_session(tmp_path, review_videos)
    _segmentation(conn, config)
    monkeypatch.setattr("posetrak.cli.detect.resolve_pose_model", lambda model, **kw: (model, None))
    monkeypatch.setattr("posetrak.cli.detect.create_estimator", lambda model, **kw: _Estimator())
    result = CliRunner().invoke(main, [
        "--session", str(tmp_path / "session.db"), "detect", "run", "--capture", "capture", "--sync", config,
        "--trial", "trial", "--segmentation", "seg", "--pose-model", "rtmpose-l-133kp", "--no-refine-hands",
    ], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert "gopro_a: 13 without a mask" in result.output
    frames = conn.execute("SELECT MIN(video_frame), MAX(video_frame), COUNT(*) FROM pose_observations").fetchone()
    assert tuple(frames) == (45, 69, len(_expected()))
    conn.close()


def test_native_segmentation_is_refused_on_legacy_timing(tmp_path, review_videos):
    conn = _session(tmp_path, review_videos)
    _legacy_config(conn, review_videos)
    conn.execute("INSERT INTO seg_quality_runs (id, shot_id, time_start_s, time_end_s, created_at, frame_identity)"
                 " VALUES ('seg', 'capture', 0, 1e9, '2026-01-01', 'native-ordinal')")
    conn.commit()
    with pytest.raises(ValueError, match="numbers its masks by native frame ordinal"):
        DetectionPipeline(conn, "capture", "legacy", _START_S, _END_S, estimator=None,
                          box_source=MaskBoxSource(conn, "seg", ["Alice"]))
    conn.close()


def test_dialog_offers_native_segmentations_on_wand_timing(qapp, tmp_path, review_videos, monkeypatch):
    conn, config = _policy_session(tmp_path, review_videos)
    _segmentation(conn, config)
    conn.execute("INSERT INTO seg_quality_runs (id, shot_id, time_start_s, time_end_s, created_at)"
                 " VALUES ('oldrun', 'capture', 0, 1e9, '2026-01-03')")  # newer, numbered by video index
    conn.commit()
    started = []
    monkeypatch.setattr(DetectionJob, "start", lambda self: started.append(self))
    monkeypatch.setattr("app.pose.pose_model_gui.prepare_pose_model", lambda parent, requested: (requested, None))
    dlg = RunDetectionDialog(conn, tmp_path / "session.db", trial_id="trial")

    combo = dlg._bbox_source_combo
    assert [combo.itemData(i) for i in range(combo.count())] == [None, "seg"]
    assert combo.currentData() == "seg" and combo.isEnabled() and "Alice" in combo.currentText()
    assert not dlg._detector_combo.isEnabled() and not dlg._sync_combo.isEnabled()
    note, = [t.text() for t in dlg.findChildren(QLabel) if t.text().startswith("Not offered as bbox source:")]
    assert "oldrun numbers its masks by video frame index" in note

    dlg._on_run()
    assert (started[0]._seg_run_id, started[0]._policy_trial_id) == ("seg", "trial")
    dlg._job.summary.emit("two frames without a mask")
    assert dlg._summary_label.text() == "two frames without a mask" and not dlg._summary_label.isHidden()

    monkeypatch.setattr("app.pose.run_detection_dialog.QMessageBox.critical", lambda *a: None)
    dlg._on_error("boom")
    assert combo.isEnabled() and not dlg._sync_combo.isEnabled() and not dlg._detector_combo.isEnabled()
    combo.setCurrentIndex(0)
    assert dlg._detector_combo.isEnabled()
    conn.close()


@pytest.mark.parametrize("gate", [False, True])
def test_track_on_wand_timing_reads_masks_but_refuses_the_dot_assignment_gate(sequence, tmp_path,  # noqa: F811
                                                                             monkeypatch, gate):
    conn, session_path, sequence_id = sequence
    _place_camera_b(conn)
    config = conn.execute("SELECT sync_config_id FROM pose_observation_sequences").fetchone()[0]
    _segmentation(conn, config)
    calls = []

    def fake(*args, **kwargs):
        calls.append(kwargs)
        return TrackerResult(0, None)

    monkeypatch.setattr("posetrak.cli.track.run_tracker", fake)
    result = CliRunner().invoke(main, [
        "--session", session_path, "track", "run", "--sequence", sequence_id, "--skeleton", "skel",
        "--binary", str(_binary(tmp_path / "opt")), "--output-dir", str(tmp_path / "cli"),
        "--seg-run", "seg", "--seg-label", "1", *(["--strict-mask"] if gate else [])], catch_exceptions=False)
    if gate:
        assert result.exit_code != 0 and not calls
        assert "can test a candidate against the mask of another frame" in result.output
    else:
        assert result.exit_code == 0, result.output
        assert (calls[0]["seg_run_id"], calls[0]["seg_mask_label"]) == ("seg", 1)
