# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Segmentation overlay on policy-timed review, and the frame identity of segmentation runs.

The videos and time maps are those of test_policy_scrub and test_policy_tracking. A mask is a
rectangle stored at half the video size, only on chosen native ordinals.
"""
import sqlite3

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QLabel

from app.pose.cutie_init_panel import CutieInitPanel
from app.pose.finalise import _make_dot_mask_filter
from app.ui.content_panels import CapturePanel
from posetrak.db import seg_revisions as sr
from posetrak.db.db import SESSION_SCHEMA_VERSION, create_session, open_session
from posetrak.detection.box_sources import MaskBoxSource
from posetrak.detection.pipeline import DetectionPipeline
from tests.app.conftest import REVIEW_VIDEO_RATE as _RATE
from tests.app.conftest import wait_until
from tests.app.test_policy_assignment import editor, messages  # noqa: F401  (fixtures)
from tests.app.test_policy_detection import policy_run  # noqa: F401  (fixture)
from tests.app.test_policy_person_review import _grid, _seek
from tests.app.test_policy_scrub import _import_policy, _session, _wait_frames
from tests.app.test_policy_tracking import _stored_run, sequence  # noqa: F401  (fixture)

pytestmark = pytest.mark.usefixtures("no_sam2_model")

NATIVE, VIDEO = sr.FrameIdentity.NATIVE_ORDINAL, sr.FrameIdentity.VIDEO_INDEX


def _rectangle():
    """A mask at half the 64x48 video size covering video pixels x 16..31, y 12..23."""
    mask = np.zeros((24, 32), np.uint8)
    mask[6:12, 8:16] = 1
    return cv2.imencode(".png", mask)[1].tobytes()


def _segmentation(conn, capture, video, ordinals, identity=NATIVE):
    """A segmentation run "seg" with the rectangle on *ordinals* of one video."""
    conn.execute(
        "INSERT INTO seg_quality_runs (id, shot_id, time_start_s, time_end_s, created_at, frame_identity)"
        " VALUES ('seg', ?, 0, 1e9, '2026-01-01', ?)", (capture, identity))
    for ordinal in ordinals:
        sr.write_mask(conn, "seg", video, ordinal, 0, _rectangle())
    conn.commit()


def _bare(tmp_path):
    conn = create_session(tmp_path / "s.db")
    conn.execute("PRAGMA foreign_keys = OFF")
    return conn


# -- frame identity -----------------------------------------------------


@pytest.mark.parametrize("has_column", [False, True])
def test_migration_marks_existing_segmentations_as_video_index(tmp_path, has_column):
    conn = _bare(tmp_path)
    if not has_column:
        conn.execute("ALTER TABLE seg_quality_runs DROP COLUMN frame_identity")
    conn.execute("INSERT INTO seg_quality_runs (id, shot_id, time_start_s, time_end_s, created_at)"
                 " VALUES ('old', 'capture', 0, 1, '2026-01-01')")
    conn.execute("PRAGMA user_version = 81")
    conn.commit()
    conn.close()
    conn = open_session(tmp_path / "s.db")
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SESSION_SCHEMA_VERSION
    assert sr.identity_refusal(conn, "old", VIDEO) is None
    assert "video frame index" in sr.identity_refusal(conn, "old", NATIVE)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE seg_quality_runs SET frame_identity = 'frames'")
    conn.close()


def test_mask_windows_read_what_single_reads_read(tmp_path):
    conn = _bare(tmp_path)
    _segmentation(conn, "capture", "video", [])
    last = sr.MaskWindows.FRAMES + 5
    for frame in (0, 3, last):
        sr.write_mask(conn, "seg", "video", frame, 0, b"a%d" % frame)
    revision = sr.open_revision(conn, "seg")
    sr.write_mask(conn, "seg", "video", 0, revision, b"new")
    sr.write_mask(conn, "seg", "video", 3, revision, None)  # deleted
    sr.close_revision(conn, "seg", revision)
    queries = []
    conn.set_trace_callback(queries.append)
    windows = sr.MaskWindows(conn)
    assert [windows.blob("seg", "video", f) for f in (0, 1, 3)] == [b"new", None, None]
    assert len(queries) == 1
    assert windows.blob("seg", "video", last) == b"a%d" % last and len(queries) == 2
    for pinned in (0, revision):
        for frame in (0, 3, 4):
            assert windows.blob("seg", "video", frame, pinned) == sr.mask_at(conn, "seg", "video", frame, pinned)
    conn.close()


def test_readers_refuse_the_other_identity(tmp_path):
    conn = _bare(tmp_path)
    _segmentation(conn, "capture", "video", [1])
    with pytest.raises(ValueError, match="numbers its masks by native frame ordinal"):
        _make_dot_mask_filter(conn, "seg", 4.0)
    assert sr.display_run(conn, "video", VIDEO) is None
    assert "native frame ordinal" in sr.display_refusal(conn, "video", VIDEO)
    assert sr.display_refusal(conn, "video", NATIVE) is None
    assert sr.display_refusal(conn, "elsewhere", NATIVE) is None
    conn.close()


def test_detection_on_wand_timing_refuses_video_index_masks(tmp_path, review_videos):
    conn = _session(tmp_path, review_videos)
    config = _import_policy(conn, review_videos)
    _segmentation(conn, "capture", "video-a", [1], VIDEO)
    with pytest.raises(ValueError, match="numbers its masks by video frame index"):
        DetectionPipeline(conn, "capture", config, 0.0, 1.0, estimator=None,
                          box_source=MaskBoxSource(conn, "seg", ["A"]))
    conn.close()


# -- person grid and tracking run --------------------------------------


def _blends(grid, monkeypatch):
    """Record, per call, the ordinal blended and the full-frame box of the pixels that changed."""
    seen = []
    original = grid._blend_seg_mask

    def recording(crop, svid, frame_idx, track_id, x1, y1, src_w, src_h):
        out = original(crop, svid, frame_idx, track_id, x1, y1, src_w, src_h)
        rows, cols = np.nonzero((out != crop).any(axis=2))
        box = None
        if len(rows):
            sx, sy = src_w / crop.shape[1], src_h / crop.shape[0]
            box = (x1 + cols.min() * sx, y1 + rows.min() * sy,
                   x1 + (cols.max() + 1) * sx, y1 + (rows.max() + 1) * sy)
        seen.append((svid, frame_idx, box))
        return out

    monkeypatch.setattr(grid, "_blend_seg_mask", recording)
    return seen


def test_grid_draws_the_mask_of_exactly_the_shown_ordinal(sequence, tmp_path, qapp, monkeypatch):  # noqa: F811
    conn, _, sequence_id = sequence
    capture = conn.execute("SELECT shot_id FROM pose_observation_sequences").fetchone()[0]
    _segmentation(conn, capture, "video-a", [70, 72])
    panel, grid = _grid(conn, sequence_id, tmp_path, qapp)
    assert grid._show_seg.isEnabled() and grid._show_seg.isChecked()
    seen = _blends(grid, monkeypatch)
    for ordinal, has_mask in ((70, True), (71, False), (72, True)):
        seen.clear()
        _seek(qapp, grid, ordinal / _RATE)
        wait_until(qapp, lambda: any(s[:2] == ("video-a", ordinal) for s in seen))
        box = [s for s in seen if s[0] == "video-a"][-1][2]
        # The half-size rectangle lands on the same video pixels at full size.
        assert box == (pytest.approx((16, 12, 32, 24), abs=1) if has_mask else None)
        assert ("no mask" in grid._cells[0]._status_lbl.text()) is not has_mask
        assert "no mask" in grid._cells[1]._status_lbl.text()  # camera b has no segmentation
    grid._show_seg.setChecked(False)
    _seek(qapp, grid, 71 / _RATE)
    assert "no mask" not in grid._cells[0]._status_lbl.text()
    panel.shutdown()


def test_grid_reads_masks_a_window_at_a_time_while_playing(sequence, tmp_path, qapp, monkeypatch):  # noqa: F811
    conn, _, sequence_id = sequence
    capture = conn.execute("SELECT shot_id FROM pose_observation_sequences").fetchone()[0]
    _segmentation(conn, capture, "video-a", range(0, 150))
    panel, grid = _grid(conn, sequence_id, tmp_path, qapp)
    _seek(qapp, grid, 41 / _RATE)
    seen = _blends(grid, monkeypatch)
    queries = []
    conn.set_trace_callback(queries.append)
    grid._toggle_play()
    wait_until(qapp, lambda: len({s[1] for s in seen if s[0] == "video-a"}) >= 3)
    mask_reads = [q for q in queries if "mask_blob" in q and "video-a" in q]
    played = [s for s in seen if s[0] == "video-a"]
    grid._stop_play()
    conn.set_trace_callback(None)
    assert len(mask_reads) == 1 and "BETWEEN" in mask_reads[0]
    assert all(box is not None for _, _, box in played)
    panel.shutdown()


def test_grid_says_why_a_video_index_segmentation_is_not_shown(sequence, tmp_path, qapp):  # noqa: F811
    conn, _, sequence_id = sequence
    capture = conn.execute("SELECT shot_id FROM pose_observation_sequences").fetchone()[0]
    _segmentation(conn, capture, "video-a", [70], VIDEO)
    panel, grid = _grid(conn, sequence_id, tmp_path, qapp)
    assert not grid._show_seg.isEnabled()
    assert any("numbers its masks by video frame index" in label.text()
               for label in grid.findChildren(QLabel))
    # A tracking run that read such masks shows none, with the reason.
    _stored_run(conn, sequence_id, "run")
    conn.execute("INSERT OR REPLACE INTO tracking_run_persons"
                 " (run_id, person_id, skeleton_id, seg_quality_run_id, seg_revision)"
                 " VALUES ('run', 0, 'skel', 'seg', 0)")
    conn.commit()
    grid.set_tracking_run("run")
    assert grid._shown_seg_run("video-a") == ""
    assert "this run not shown" in grid._seg_refused.text()
    wait_until(qapp, lambda: grid._loader is None)
    panel.shutdown()


# -- capture view -------------------------------------------------------


def _capture(qapp, tmp_path, conn):
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    panel.resize(1100, 900)
    panel.show()  # a hidden page sizes its pictures only while they are being grabbed
    qapp.processEvents()
    panel._scrubber.load_timing()
    _wait_frames(qapp, panel._scrubber)
    return panel, panel._scrubber


def test_capture_view_draws_the_mask_of_exactly_the_shown_ordinal(qapp, tmp_path, review_videos):
    conn = _session(tmp_path, review_videos)
    _import_policy(conn, review_videos)
    _segmentation(conn, "capture", "video-a", [70])
    panel, view = _capture(qapp, tmp_path, conn)
    assert view._seg_check.isEnabled() and view._seg_check.isChecked()
    overlay = view._seg_overlays[0]
    view.seek_synced(70 / _RATE)
    _wait_frames(qapp, view)
    assert overlay.image.pixelColor(10, 8).alpha() > 0 and overlay.image.pixelColor(2, 2).alpha() == 0
    assert "no mask" not in view._frame_labels[0].text() and "no mask" in view._frame_labels[1].text()
    # Drawn over the frame at the cell's scale: only the masked part of the picture changes.
    cell = view._cells[0]

    def pixel(image, x, y):
        """Colour at video pixel (x, y) of the letterboxed 64x48 frame."""
        scale = min(image.width() / 64, image.height() / 48)
        return image.pixel(round((image.width() - 64 * scale) / 2 + x * scale),
                           round((image.height() - 48 * scale) / 2 + y * scale))

    on = cell.grab().toImage()
    view._seg_check.setChecked(False)
    off = cell.grab().toImage()
    for inside in ((18, 14), (29, 21)):
        assert pixel(on, *inside) != pixel(off, *inside)
    for outside in ((12, 14), (36, 14), (24, 8), (24, 28)):
        assert pixel(on, *outside) == pixel(off, *outside)
    view._seg_check.setChecked(True)
    view.seek_synced(71 / _RATE)
    _wait_frames(qapp, view)
    assert overlay.image is None and "no mask" in view._frame_labels[0].text()
    panel.shutdown()
    conn.close()


def test_capture_view_says_why_a_video_index_segmentation_is_not_shown(qapp, tmp_path, review_videos):
    conn = _session(tmp_path, review_videos)
    _import_policy(conn, review_videos)
    _segmentation(conn, "capture", "video-a", [70], VIDEO)
    panel, view = _capture(qapp, tmp_path, conn)
    assert not view._seg_check.isEnabled() and not view._seg_overlays
    assert "numbers its masks by video frame index" in view._seg_status.text()
    panel.shutdown()
    conn.close()


# -- segmentation panel -------------------------------------------------


def test_panel_records_native_identity_and_refuses_a_video_index_run(qapp, tmp_path, review_videos):
    conn = _session(tmp_path, review_videos)
    _import_policy(conn, review_videos)
    conn.execute("INSERT INTO capture_persons (id, capture_id, name, created_at) "
                 "VALUES ('p1', 'capture', 'Alice', 'test')")
    _segmentation(conn, "capture", "video-a", range(0, 150), VIDEO)

    panel = CutieInitPanel(conn, "capture")
    try:
        assert panel._seg_run_id is None and "video frame index" in panel._status_label.text()
        assert panel._load_stored_mask("video-a", 0) is None
        panel._ensure_seg_run()
        assert sr.identity_refusal(conn, panel._seg_init_run_id, NATIVE) is None
    finally:
        panel.shutdown()

    panel = CutieInitPanel(conn, "capture", seg_init_run_id="seg")
    try:
        assert panel._read_only and "Not shown or changed" in panel._status_label.text()
        assert "seg" not in panel._read_run_ids() and not panel._open_for_write()
    finally:
        panel.shutdown()
    conn.close()
