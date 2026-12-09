# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for SessionTreeWidget's segmentation-run listing (segmentation-ui-
improvements design doc, Issue 1) -- the panel had zero prior test
coverage, so these exercise both the new segmentation code and enough of
the existing capture/trial population it sits alongside to catch
regressions.
"""
from __future__ import annotations

import pytest


@pytest.fixture()
def session_db(tmp_path):
    """Session DB with one capture, two trials, and (deliberately) no
    detection runs -- the fixture only needs enough to exercise
    segmentation-run listing/rename/delete."""
    from posetrak.db.db import create_session
    from app.ui.session_tree import SessionTreeWidget

    conn = create_session(tmp_path / "tree_test.db")
    conn.execute(
        "INSERT INTO mocap_sessions (id, recorded_at) VALUES ('sess1', '2026-01-01T00:00:00Z')"
    )
    conn.execute(
        "INSERT INTO captures (id, session_id, capture_number) VALUES ('cap1', 'sess1', 1)"
    )
    conn.execute(
        "INSERT INTO trials (id, capture_id, name, time_start_s, time_end_s) "
        "VALUES ('trial1', 'cap1', 'Warmup', 0.0, 20.0)"
    )
    conn.execute(
        "INSERT INTO trials (id, capture_id, name, time_start_s, time_end_s) "
        "VALUES ('trial2', 'cap1', 'Heitot', 25.0, 50.0)"
    )
    conn.commit()
    yield conn
    conn.close()


def _tree_for(conn):
    from app.ui.session_tree import SessionTreeWidget

    tree = SessionTreeWidget()
    tree.load(conn)
    return tree


def _find_segmentation_run_item(cap_item):
    """The one "Segmentation" group under *cap_item*, then its one run item."""
    from app.ui import session_tree as st_mod
    from app.ui.session_tree import ItemKind

    group = next(
        cap_item.child(i) for i in range(cap_item.childCount())
        if cap_item.child(i).data(0, st_mod._KIND) == ItemKind.SEGMENTATION_GROUP
    )
    return group.child(0)


def test_segmentation_run_lists_under_capture_level_group_not_a_trial(qapp, session_db):
    """A segmentation whose recorded range spans both trials must appear
    under the capture-level "Segmentation" group, never nested under
    either trial -- the core Issue-1 tree-placement decision."""
    from app.ui.session_tree import ItemKind

    session_db.execute(
        "INSERT INTO seg_quality_runs (id, shot_id, time_start_s, time_end_s, created_at) "
        "VALUES ('seg1', 'cap1', 0.0, 50.0, '2026-01-01T00:00:00Z')"
    )
    session_db.commit()

    tree = _tree_for(session_db)
    cap_item = tree.topLevelItem(0)
    from app.ui import session_tree as st_mod

    group_items = [
        cap_item.child(i) for i in range(cap_item.childCount())
        if cap_item.child(i).data(0, st_mod._KIND) == ItemKind.SEGMENTATION_GROUP
    ]
    assert len(group_items) == 1
    group_item = group_items[0]
    assert group_item.text(0) == "Segmentation"
    assert group_item.childCount() == 1
    assert group_item.child(0).data(0, st_mod._KIND) == ItemKind.SEGMENTATION_RUN
    assert group_item.child(0).data(0, st_mod._ID) == "seg1"

    # And not nested under either trial item, nor a direct capture child.
    for i in range(cap_item.childCount()):
        child = cap_item.child(i)
        assert child.data(0, st_mod._KIND) != ItemKind.SEGMENTATION_RUN
        if child.data(0, st_mod._KIND) == ItemKind.TRIAL:
            for j in range(child.childCount()):
                assert child.child(j).data(0, st_mod._KIND) != ItemKind.SEGMENTATION_RUN


def test_no_segmentation_group_when_capture_has_no_segmentations(qapp, session_db):
    from app.ui import session_tree as st_mod
    from app.ui.session_tree import ItemKind

    tree = _tree_for(session_db)
    cap_item = tree.topLevelItem(0)
    assert not any(
        cap_item.child(i).data(0, st_mod._KIND) == ItemKind.SEGMENTATION_GROUP
        for i in range(cap_item.childCount())
    )


def test_segmentation_run_label_includes_name_range_and_mask_count(qapp, session_db):
    import cv2
    import numpy as np

    session_db.execute(
        "INSERT INTO seg_quality_runs (id, shot_id, name, time_start_s, time_end_s, created_at) "
        "VALUES ('seg1', 'cap1', 'Main pass', 6.5, 13.9, '2026-08-23T14:15:05Z')"
    )
    session_db.execute(
        "INSERT INTO camera_models (id, manufacturer, model_name) VALUES ('cm1', 'x', 'y')"
    )
    session_db.execute(
        "INSERT INTO camera_instances (id, camera_model_id, label) VALUES ('ci1', 'cm1', 'cam_A')"
    )
    session_db.execute(
        "INSERT INTO capture_videos (id, shot_id, camera_instance_id, file_path,"
        " first_video_frame, last_video_frame, actual_fps)"
        " VALUES ('sv1', 'cap1', 'ci1', '/dev/null', 0, 100, 30.0)"
    )
    ok, buf = cv2.imencode(".png", np.ones((4, 4), dtype=np.uint8))
    assert ok
    for frame in (0, 1, 2):
        session_db.execute(
            "INSERT INTO seg_masks (seg_quality_run_id, shot_video_id, frame_idx, mask_blob) "
            "VALUES ('seg1', 'sv1', ?, ?)",
            (frame, buf.tobytes()),
        )
    session_db.commit()

    tree = _tree_for(session_db)
    cap_item = tree.topLevelItem(0)
    seg_item = _find_segmentation_run_item(cap_item)
    label = seg_item.text(0)
    assert "Main pass" in label
    assert "6.5s" in label and "13.9s" in label
    assert "3 masks" in label


def test_segmentation_run_falls_back_to_generated_label_without_name(qapp, session_db):
    session_db.execute(
        "INSERT INTO seg_quality_runs "
        "(id, shot_id, quality_source, time_start_s, time_end_s, created_at) "
        "VALUES ('seg1', 'cap1', 'cutie-interactive', 0.0, 10.0, '2026-01-01T00:00:00Z')"
    )
    session_db.commit()

    tree = _tree_for(session_db)
    cap_item = tree.topLevelItem(0)
    seg_item = _find_segmentation_run_item(cap_item)
    assert "Segmentation" in seg_item.text(0)
    assert "cutie-interactive" in seg_item.text(0)


def test_overlapping_trial_names_computed_not_stored():
    from app.ui.session_tree import _overlapping_trial_names

    sq = {"time_start_s": 10.0, "time_end_s": 30.0}
    trials = [
        {"name": "Warmup", "time_start_s": 0.0, "time_end_s": 20.0},   # overlaps
        {"name": "Heitot", "time_start_s": 25.0, "time_end_s": 50.0},  # overlaps
        {"name": "Cooldown", "time_start_s": 60.0, "time_end_s": 70.0},  # no overlap
    ]
    assert _overlapping_trial_names(sq, trials) == ["Warmup", "Heitot"]


def test_rename_segmentation_run_updates_name(qapp, session_db, monkeypatch):
    from PySide6.QtWidgets import QInputDialog
    from app.ui.session_tree import SessionTreeWidget

    session_db.execute(
        "INSERT INTO seg_quality_runs (id, shot_id, time_start_s, time_end_s, created_at) "
        "VALUES ('seg1', 'cap1', 0.0, 10.0, '2026-01-01T00:00:00Z')"
    )
    session_db.commit()

    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Renamed", True)))

    tree = SessionTreeWidget()
    tree.load(session_db)
    tree._rename_segmentation_run("seg1")

    row = session_db.execute(
        "SELECT name FROM seg_quality_runs WHERE id='seg1'"
    ).fetchone()
    assert row["name"] == "Renamed"


def test_delete_segmentation_run_removes_masks_first(qapp, session_db, monkeypatch):
    """Real FK enforcement (seg_masks.seg_quality_run_id REFERENCES
    seg_quality_runs(id)) means deleting the parent row before its masks
    would raise IntegrityError -- this exercises the actual delete order,
    not just that both tables end up empty."""
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QMessageBox
    from app.ui.session_tree import SessionTreeWidget

    assert session_db.execute("PRAGMA foreign_keys").fetchone()[0] == 1

    session_db.execute(
        "INSERT INTO seg_quality_runs (id, shot_id, time_start_s, time_end_s, created_at) "
        "VALUES ('seg1', 'cap1', 0.0, 10.0, '2026-01-01T00:00:00Z')"
    )
    session_db.execute(
        "INSERT INTO camera_models (id, manufacturer, model_name) VALUES ('cm1', 'x', 'y')"
    )
    session_db.execute(
        "INSERT INTO camera_instances (id, camera_model_id, label) VALUES ('ci1', 'cm1', 'cam_A')"
    )
    session_db.execute(
        "INSERT INTO capture_videos (id, shot_id, camera_instance_id, file_path,"
        " first_video_frame, last_video_frame, actual_fps)"
        " VALUES ('sv1', 'cap1', 'ci1', '/dev/null', 0, 100, 30.0)"
    )
    ok, buf = cv2.imencode(".png", np.ones((4, 4), dtype=np.uint8))
    assert ok
    session_db.execute(
        "INSERT INTO seg_masks (seg_quality_run_id, shot_video_id, frame_idx, mask_blob) "
        "VALUES ('seg1', 'sv1', 0, ?)",
        (buf.tobytes(),),
    )
    session_db.commit()

    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes),
    )

    tree = SessionTreeWidget()
    tree.load(session_db)
    tree._delete_segmentation_run("seg1")

    assert session_db.execute(
        "SELECT COUNT(*) FROM seg_quality_runs WHERE id='seg1'"
    ).fetchone()[0] == 0
    assert session_db.execute(
        "SELECT COUNT(*) FROM seg_masks WHERE seg_quality_run_id='seg1'"
    ).fetchone()[0] == 0


def test_capture_with_only_an_old_timing_is_marked(qapp, tmp_path):
    from posetrak.db.db import create_session
    from app.ui.session_tree import SessionTreeWidget

    conn = create_session(tmp_path / "old.db")
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('s','2026-01-01')")
    conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('c','s',1)")
    conn.execute("INSERT INTO sync_configs(id,shot_id,format) VALUES ('old','c','policy-time-map-v1')")
    tree = SessionTreeWidget()

    tree.load(conn)

    assert tree.topLevelItem(0).text(0) == "Capture 1  · timing cannot be read"
    conn.close()


def test_capture_labels_say_what_is_missing(qapp, session_db):
    tree = _tree_for(session_db)
    assert tree.topLevelItem(0).text(0) == "Capture 1  · no timing"

    session_db.execute("PRAGMA foreign_keys = OFF")
    session_db.execute("INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,"
                       "first_video_frame,last_video_frame,actual_fps) "
                       "VALUES ('sv1','cap1','cam1','v.mp4',0,9,30.0)")
    session_db.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('manual','cap1')")
    session_db.execute("INSERT INTO sync_points VALUES ('manual','cam1','sv1',0,0.0)")
    tree.reload()
    assert tree.topLevelItem(0).text(0) == "Capture 1  · no calibration"

    session_db.execute("INSERT INTO extrinsic_calibrations(id,session_id,calibrated_at) "
                       "VALUES ('cal','sess1','2026-01-01')")
    session_db.execute("INSERT INTO extrinsic_entries(extrinsic_calibration_id,"
                       "camera_instance_id,R,t) VALUES ('cal','cam1',x'00',x'00')")
    session_db.execute("UPDATE captures SET extrinsic_calibration_id='cal'")
    tree.reload()
    assert tree.topLevelItem(0).toolTip(0) == tree.topLevelItem(0).text(0)
    assert tree.topLevelItem(0).text(0) == "Capture 1  ✓"


def test_detection_run_is_named_by_its_range(qapp, session_db):
    session_db.execute("PRAGMA foreign_keys = OFF")
    session_db.execute(
        "INSERT INTO detection_runs(id,shot_id,sync_config_id,time_start_s,time_end_s,"
        "detector_model,pose_model,status,created_at,name) VALUES "
        "('run','cap1','s',510.94,644.91,'yolox-x','rtmpose','complete','2026-01-01T10:00:00Z','Pose 3')")

    tree = _tree_for(session_db)
    item = tree.topLevelItem(0)
    run = next(item.child(i) for i in range(item.childCount())
               if item.child(i).text(0).startswith("Pose 3"))

    assert run.text(0) == "Pose 3  510.9–644.9 s  2026-01-01"
    assert run.toolTip(0).splitlines()[0] == "Detector yolox-x"
    assert run.toolTip(0).splitlines()[1].startswith("Run 2026-01-01")
