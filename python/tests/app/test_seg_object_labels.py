# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""A segmentation that labels objects as well as persons: only its persons are detected as persons.

Masks are rectangles on a policy time map (the videos and ledgers of test_policy_detection), the object's on the left
and the person's on the right; the pose model is a stand-in.
"""
import cv2
import numpy as np
import pytest
from click.testing import CliRunner
from PySide6.QtWidgets import QLabel, QPushButton

from app.pose.cutie_init_panel import CutieInitPanel
from app.pose.db_cache import create_detection_run
from app.pose.main import DetectionJob
from app.pose.run_detection_dialog import RunDetectionDialog
from app.ui.content_panels import TrialPanel
from posetrak.cli.main import main
from posetrak.db import seg_revisions as sr
from posetrak.db.manage_person import find_or_create_person
from posetrak.detection.stale import stale_frames
from tests.app.test_policy_detection import _Estimator, _policy_session
from tests.app.test_policy_scrub import _legacy_config

pytestmark = pytest.mark.usefixtures("no_sam2_model")

_ORDINALS = range(45, 60)


def _session(tmp_path, videos, persons, painted):
    """A session with *persons*, the object Bokken and a segmentation whose masks show the subjects *painted*."""
    conn, config = _policy_session(tmp_path, videos)
    for name in persons:
        find_or_create_person(conn, "capture", name)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("INSERT INTO capture_objects (id, capture_id, name, marker_body_definition_id, created_at)"
                 " VALUES ('obj', 'capture', 'Bokken', 'body', '2026-01-01')")
    conn.execute("INSERT INTO seg_quality_runs (id, shot_id, time_start_s, time_end_s, created_at, frame_identity)"
                 " VALUES ('seg', 'capture', 0, 1e9, '2026-01-02', 'native-ordinal')")
    _paint(conn, config, videos, painted)
    return conn, config


def _paint(conn, config, videos, painted):
    labels = dict(conn.execute("SELECT name, label FROM capture_subjects"))
    mask = np.zeros((24, 32), np.uint8)
    for name in painted:
        x = 2 if name == "Bokken" else 18
        mask[6:18, x:x + 10] = labels[name]
    revision = sr.open_revision(conn, "seg")
    frames = sr.native_mask_frames(conn, config)
    for video_id in videos:
        for ordinal in _ORDINALS:
            frames.write(conn, "seg", video_id, ordinal, revision, cv2.imencode(".png", mask)[1].tobytes())
    sr.close_revision(conn, "seg", revision)
    conn.commit()


def _detected(conn):
    """(person names with a sequence, mask labels with boxes)."""
    return ([r[0] for r in conn.execute("SELECT person_name FROM sequence_persons")],
            [r[0] for r in conn.execute("SELECT DISTINCT track_id FROM person_detections ORDER BY track_id")])


def _cli(monkeypatch, tmp_path, config):
    monkeypatch.setattr("posetrak.cli.detect.resolve_pose_model", lambda model, **kw: (model, None))
    monkeypatch.setattr("posetrak.cli.detect.create_estimator", lambda model, **kw: _Estimator())
    return CliRunner().invoke(main, [
        "--session", str(tmp_path / "session.db"), "detect", "run", "--capture", "capture", "--sync-config", config,
        "--trial", "trial", "--seg-run", "seg", "--pose-model", "rtmpose-l-133kp", "--no-refine-hands"])


def _click(widget, text):
    next(b for b in widget.findChildren(QPushButton) if b.text().startswith(text)).click()


@pytest.fixture()
def dialog_run(qapp, tmp_path, monkeypatch):
    """Opens the trial's detection dialog; its Run button runs the job in this thread."""
    monkeypatch.setattr(DetectionJob, "start", DetectionJob.run)
    monkeypatch.setattr("app.pose.pose_model_gui.prepare_pose_model", lambda parent, requested: (requested, None))
    monkeypatch.setattr("posetrak.detection.pose_model_choice.create_estimator", lambda model: _Estimator())
    errors = []
    monkeypatch.setattr("app.pose.run_detection_dialog.QMessageBox.critical", lambda *a: errors.append(a[2]))
    return lambda conn: (RunDetectionDialog(conn, tmp_path / "session.db", trial_id="trial"), errors)


def test_application_detects_only_the_persons_of_a_segmentation(tmp_path, review_videos, dialog_run):
    conn, _ = _session(tmp_path, review_videos, ["Alice"], ["Alice", "Bokken"])
    dlg, errors = dialog_run(conn)
    combo = dlg._bbox_source_combo
    assert combo.currentData() == "seg" and "(Alice)" in combo.currentText()
    _click(dlg, "Run")
    assert not errors
    assert _detected(conn) == (["Alice"], [1])
    conn.close()


def test_command_line_detects_only_the_persons_and_a_refresh_ignores_objects(tmp_path, review_videos, monkeypatch):
    conn, config = _session(tmp_path, review_videos, ["Alice"], ["Alice", "Bokken"])
    result = _cli(monkeypatch, tmp_path, config)
    assert result.exit_code == 0, result.output
    assert _detected(conn) == (["Alice"], [1])
    # Painting the object away changes no person's box.
    run_id = conn.execute("SELECT id FROM detection_runs").fetchone()[0]
    _paint(conn, config, review_videos, ["Alice"])
    assert stale_frames(conn, run_id) == []
    # A run holding boxes of an object's label is not made stale by them either.
    names = [r[1] for r in conn.execute("PRAGMA table_info(person_detections)")]
    values = ", ".join("2" if name == "track_id" else name for name in names)
    conn.execute(f"INSERT INTO person_detections ({', '.join(names)}) SELECT {values} FROM person_detections")
    assert stale_frames(conn, run_id) == []
    conn.close()


def test_a_segmentation_without_a_person_label_is_not_offered(tmp_path, review_videos, dialog_run, monkeypatch):
    conn, config = _session(tmp_path, review_videos, [], ["Bokken"])
    dlg, _ = dialog_run(conn)
    assert dlg._bbox_source_combo is None
    note, = [t.text() for t in dlg.findChildren(QLabel) if t.text().startswith("Not offered for person detection:")]
    assert "it has no person label" in note

    result = _cli(monkeypatch, tmp_path, config)
    assert result.exit_code != 0 and "cannot be used to detect persons: it has no person label" in result.output
    assert conn.execute("SELECT COUNT(*) FROM detection_runs").fetchone()[0] == 0
    conn.close()


def _assert_completed_without_a_person(conn):
    assert [r[0] for r in conn.execute("SELECT status FROM detection_runs")] == ["complete"]
    assert _detected(conn) == ([], [])
    for table in ("detection_keypoints", "pose_observation_sequences", "detection_track_assignments"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table
    assert [r[0] for r in conn.execute("SELECT name FROM capture_persons")] == ["Alice"]


def test_application_says_when_the_masks_show_no_person(tmp_path, review_videos, dialog_run):
    conn, _ = _session(tmp_path, review_videos, ["Alice"], ["Bokken"])
    dlg, errors = dialog_run(conn)
    assert dlg._bbox_source_combo.currentData() == "seg"
    _click(dlg, "Run")
    assert not errors
    assert dlg._summary_label.text().startswith("No person was found in the masks") and not dlg._summary_label.isHidden()
    _assert_completed_without_a_person(conn)
    conn.close()


def test_command_line_says_when_the_masks_show_no_person(tmp_path, review_videos, monkeypatch):
    conn, config = _session(tmp_path, review_videos, ["Alice"], ["Bokken"])
    result = _cli(monkeypatch, tmp_path, config)
    assert result.exit_code == 0, result.output
    assert "No person was found in the masks; no person sequence was written." in result.output
    _assert_completed_without_a_person(conn)
    conn.close()


def test_deleted_object_label_does_not_become_a_person(tmp_path, review_videos, monkeypatch):
    conn, config = _session(tmp_path, review_videos, ["Alice"], ["Alice", "Bokken"])
    conn.execute("DELETE FROM capture_objects")
    conn.commit()
    assert _cli(monkeypatch, tmp_path, config).exit_code == 0
    assert [r[0] for r in conn.execute("SELECT name FROM capture_persons")] == ["Alice"]
    conn.close()


def test_capture_with_only_objects_can_create_a_segmentation(qapp, tmp_path, review_videos, monkeypatch):
    conn, _ = _session(tmp_path, review_videos, [], ["Bokken"])
    opened = []
    monkeypatch.setattr(TrialPanel, "_on_open_seg_init", lambda self: opened.append(True))
    panel = TrialPanel(conn, "trial")
    _click(panel, "Create segmentation")
    assert opened
    conn.close()


def _window(monkeypatch, tmp_path, videos, persons, painted):
    """The segmentation window on the painted segmentation, with the jobs it queues collected instead of run."""
    # The window queues pose jobs on video-index timing only.
    conn, config = _session(tmp_path, videos, persons, painted)
    monkeypatch.setattr("app.pose.cutie_init_panel.native_mask_frames", lambda conn, config: None)
    monkeypatch.setattr(CutieInitPanel, "_build_sync_table", lambda self, config: None)
    conn.execute("UPDATE seg_quality_runs SET frame_identity = 'video-index'")
    conn.commit()
    monkeypatch.setattr("app.pose.pose_model_gui.prepare_pose_model", lambda parent, requested: (requested, None))
    panel = CutieInitPanel(conn, "capture", seg_init_run_id="seg")
    jobs = []
    monkeypatch.setattr(panel._runner, "enqueue", jobs.append)
    monkeypatch.setattr(panel, "_refresh_queue_list", lambda: None)
    return conn, config, panel, jobs


@pytest.mark.parametrize("persons, painted, queued", [
    (["Alice"], ["Alice", "Bokken"], [["Alice", ""]]),
    ([], ["Bokken"], []),
])
def test_segmentation_window_extracts_pose_for_persons_only(qapp, tmp_path, review_videos, monkeypatch,
                                                           persons, painted, queued):
    monkeypatch.setattr(CutieInitPanel, "_resolve_or_create_detection_run", lambda self, model: "run")
    conn, _, panel, jobs = _window(monkeypatch, tmp_path, review_videos, persons, painted)
    try:
        panel._queue_pose_all_btn.click()
        # The object was created before any person only when there is none, so it holds label 2 here.
        assert [job.persons_ordered for job in jobs[:1]] == queued
        if not queued:
            assert "it has no person label" in panel._status_label.text()
    finally:
        panel.shutdown()
    conn.close()


def test_segmentation_window_says_when_the_masks_show_no_person(qapp, tmp_path, review_videos, monkeypatch):
    conn, config, panel, jobs = _window(monkeypatch, tmp_path, review_videos, ["Alice"], ["Bokken"])
    run_id = create_detection_run(conn, "capture", config, 0.0, 1.0, detector_model="cutie-interactive",
                                  pose_model="rtmpose-l-133kp")
    monkeypatch.setattr(panel, "_resolve_or_create_detection_run", lambda model: run_id)
    # Finalising on a policy time map needs the frame producers of a pipeline run; the window runs without one.
    _legacy_config(conn, review_videos)
    conn.execute("UPDATE detection_runs SET sync_config_id = 'legacy' WHERE id = ?", (run_id,))
    conn.commit()
    try:
        panel._queue_pose_all_btn.click()
        monkeypatch.setattr(type(panel._runner), "jobs", property(lambda self: jobs))
        panel._on_job_finished(jobs[0].job_id, 0)  # what a pose job that found no box reports
        assert panel._status_label.text().endswith("0 frames with keypoints. No person was found in the masks.")
        panel._finalise_btn.click()
        assert panel._status_label.text() == "No person was found in the masks; no person sequence was written."
        assert conn.execute("SELECT COUNT(*) FROM pose_observation_sequences").fetchone()[0] == 0
    finally:
        panel.shutdown()
    conn.close()
