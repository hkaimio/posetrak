# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Existing object review widget across encoded native chapter joins."""
from dataclasses import replace
import sqlite3
import time

import numpy as np
import pytest
from PySide6.QtTest import QTest

from app.pose.finalise import finalise_object_to_db
from app.ui.content_panels import ObjectCropGridWidget
from ..db.recording_marker_fixture import seed_recording_session
from ..db.test_recording_marker_pipeline import run


def wait_until(qapp, predicate, timeout=10):
    deadline = time.monotonic()+timeout
    while not predicate() and time.monotonic()<deadline:
        qapp.processEvents()
        QTest.qWait(10)
    assert predicate()


def session(root, **kwargs):
    f = seed_recording_session(root, **kwargs)
    conn = sqlite3.connect(f.path)
    conn.row_factory = sqlite3.Row
    result,_ = run(conn,f,step=1,end=2.39 if kwargs.get('supported',True) else .8)
    sequence = finalise_object_to_db(conn,result.run_id)
    conn.commit()
    return f,conn,sequence


def seek(qapp, grid, ordinal):
    grid._slider.setValue(round((ordinal*.04-grid._time_start_s)/
                               (grid._time_end_s-grid._time_start_s)*grid._slider.maximum()))
    wait_until(qapp,lambda:len(grid._review_replies)==3 and
               all(r.ordinal==ordinal for r in grid._review_replies.values()))


@pytest.mark.parametrize('codec',['ffv1','mpeg4'])
def test_actual_review_seek_crop_edit_reopen(qapp,tmp_path,codec):
    f,conn,sequence = session(tmp_path,codec=codec,mixed=True)
    grid = ObjectCropGridWidget(conn,sequence)
    grid.show()
    try:
        assert len(grid._cameras)==3
        assert grid._slider.maximum()==2390
        assert all('shot_video_id' not in camera for camera in grid._cameras)
        for ordinal in (31,32,33,12,55,32):
            seek(qapp,grid,ordinal)
            reply = grid._review_replies['camera0']
            expected, native = grid._cameras[0]['review_source'].read(ordinal)
            np.testing.assert_array_equal(reply.image,expected)
            assert reply.native==native
            assert reply.native.ordinal==(ordinal if ordinal<32 else ordinal-32)
        old_reply = grid._review_replies['camera0']
        seek(qapp,grid,33)
        fresh = grid._review_replies['camera0']
        grid._on_policy_frame_ready(old_reply)
        grid._on_policy_frame_ready(replace(fresh,generation='obsolete'))
        grid._on_policy_frame_ready(replace(fresh,owner=replace(fresh.owner,camera_id='foreign')))
        grid._on_policy_frame_ready(replace(fresh,region=(0,0,1,1)))
        assert grid._review_replies['camera0'] is fresh

        canvas = grid._cells[0]._canvas
        full = fresh.image.copy()
        canvas._zoom_rect = (101,201,301,401)
        canvas._view_changed()
        wait_until(qapp,lambda:grid._review_replies.get('camera0') is not None and
                   grid._review_replies['camera0'].region==(101,201,200,200))
        cropped = grid._review_replies['camera0']
        np.testing.assert_array_equal(cropped.image,full[201:401,101:301])
        assert (canvas._x1,canvas._y1)==(101.,201.)
        assert (canvas._pixmap.width(),canvas._pixmap.height())==(200,200)
        assert not cropped.image.flags.writeable
        grid._edit_check.setChecked(True)
        canvas.keypoint_moved.emit(0,222.25,333.5)
        row = conn.execute('SELECT video_frame,length(kp_blob) FROM pose_observation_edits WHERE sequence_id=? '
                           'AND camera_instance_id=?',(sequence,'camera0')).fetchone()
        assert tuple(row)==(33,12*3*4)
        conn.commit()
    finally:
        grid.shutdown()
        grid.close()
        conn.close()
    reopened = sqlite3.connect(f.path)
    reopened.row_factory = sqlite3.Row
    grid = ObjectCropGridWidget(reopened,sequence)
    try:
        seek(qapp,grid,33)
        np.testing.assert_allclose(grid._obs_kp['camera0'][33][0][:2],(222.25,333.5))
    finally:
        grid.shutdown()
        grid.close()
        reopened.close()


def test_actual_review_reports_unsupported_bridge_before_opening_media(qapp,tmp_path):
    f,conn,sequence = session(tmp_path,supported=False)
    conn.execute('UPDATE pose_observation_sequences SET time_end_s=2.39 WHERE id=?',(sequence,))
    conn.commit()
    grid = ObjectCropGridWidget(conn,sequence)
    try:
        assert 'unsupported' in grid._timing_error.lower()
        assert not grid._readers and not grid._policy_sources
    finally:
        grid.shutdown()
        grid.close()
        conn.close()


@pytest.mark.parametrize('change',['missing','replaced'])
def test_actual_review_does_not_show_or_edit_stale_image_after_source_change(qapp,tmp_path,change):
    f,conn,sequence = session(tmp_path)
    grid = ObjectCropGridWidget(conn,sequence)
    hidden = None
    path = next(m.path for m in f.media if m.path.name=='camera0-right.mkv')
    try:
        seek(qapp,grid,31)
        old = grid._review_replies['camera0']
        hidden = path.rename(path.with_suffix('.saved'))
        if change=='replaced':path.write_bytes(b'replaced encoded source')
        grid._slider.setValue(round(1.28/2.39*grid._slider.maximum()))
        wait_until(qapp,lambda:'unavailable' in grid._time_label.text().lower())
        assert 'camera0' not in grid._review_replies
        assert grid._cells[0]._canvas._pixmap is None
        grid._on_policy_frame_ready(old)
        grid._on_kp_moved('camera0',0,1.,2.)
        assert conn.execute('SELECT count(*) FROM pose_observation_edits').fetchone()[0]==0
    finally:
        grid.shutdown()
        grid.close()
        conn.close()
        if hidden is not None:
            if path.exists():path.unlink()
            hidden.rename(path)
