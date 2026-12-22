# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Run names, duplicate timings and the trial timing pin."""
import json
import sqlite3

import pytest

from app.pose.db_cache import create_detection_run
from posetrak.db.db import SESSION_SCHEMA_VERSION, open_session
from posetrak.db.run_names import detection_run_kind, rename, tracking_run_names
from posetrak.db.sync_repository import SyncConfigRepository, duplicate_timings, equivalent_config_ids
from posetrak.db.time_maps import import_time_map, import_time_map_result
from posetrak.db.trial_sync import (
    TimingChoiceRequired, default_trial_timing, pin_trial_timing, trial_effective_config)

from .test_time_maps import document


def _capture(conn):
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('session','test')")
    conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('capture','session',1)")
    conn.execute("INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,"
                 "actual_fps,camera_mode_id) VALUES ('video','capture','camera','missing.mp4',0,99,999,'mode')")


def _map(analysis="a1", candidate="c1"):
    doc = document()
    doc["provenance"] = {"analysis_sha256": analysis, "candidate_id": candidate}
    return doc


def _run(conn, trial=None, **kwargs):
    return create_detection_run(conn, "capture", "cfg", 0.0, 1.0, "yolox", "rtmpose", trial_id=trial, **kwargs)


def _setup(conn):
    _capture(conn)
    conn.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('cfg','capture')")
    conn.execute("INSERT INTO trials(id,capture_id,name,time_start_s,time_end_s) VALUES ('t1','capture','one',0,1)")
    conn.execute("INSERT INTO trials(id,capture_id,name,time_start_s,time_end_s) VALUES ('t2','capture','two',0,1)")


def test_detection_runs_are_numbered_per_capture_and_kind(session_db):
    _setup(session_db)
    names = lambda trial: [r[0] for r in session_db.execute(
        "SELECT name FROM detection_runs WHERE trial_id IS ? ORDER BY created_at, rowid", (trial,))]
    for _ in range(2):
        _run(session_db, "t1")
    _run(session_db, "t1", detector_type="aruco", config_json=json.dumps({"dot_detection": {}}))
    _run(session_db, "t2")
    _run(session_db)
    assert names("t1") == ["Pose 1", "Pose 2", "Dots 1"]
    assert names("t2") == ["Pose 3"] and names(None) == ["Pose 4"]
    # A deleted run's number is not reused; a renamed run no longer counts as "Pose n".
    session_db.execute("DELETE FROM detection_runs WHERE name='Pose 1' AND trial_id='t1'")
    assert _run(session_db, "t1") and names("t1")[-1] == "Pose 5"
    run = session_db.execute("SELECT id FROM detection_runs WHERE name='Dots 1'").fetchone()[0]
    rename(session_db, "detection_runs", run, " Gym ")
    assert session_db.execute("SELECT name FROM detection_runs WHERE id=?", (run,)).fetchone()[0] == "Gym"
    rename(session_db, "detection_runs", run, "")
    assert session_db.execute("SELECT name FROM detection_runs WHERE id=?", (run,)).fetchone()[0] is None
    with pytest.raises(ValueError):
        rename(session_db, "detection_runs", "nope", "x")
    assert detection_run_kind("aruco", "not json") == "Markers"


def test_tracking_runs_get_a_computed_name_until_renamed(session_db):
    session_db.execute("PRAGMA foreign_keys=OFF")
    for i, name in enumerate([None, "Mine", None]):
        session_db.execute(
            "INSERT INTO tracking_runs(id,observation_sequence_id,tracker_config_id,skeleton_id,extrinsic_calibration_id,"
            "sync_config_id,ran_at,posetrak_version,active_camera_ids,marker_names,trial_id,name) "
            "VALUES (?,'seq','c','s','e','cfg',?,'v','[]','[]','t1',?)", (f"r{i}", f"2026-01-0{i + 1}", name))
    assert tracking_run_names(session_db) == {"r0": "Person tracking 1", "r1": "Mine", "r2": "Person tracking 3"}


def test_identical_time_map_is_stored_once_and_other_ones_are_new(session_db):
    _capture(session_db)
    first, reused = import_time_map_result(session_db, "capture", _map(), verify_sources=False)
    assert not reused
    assert import_time_map_result(session_db, "capture", _map(), verify_sources=False) == (first, True)
    other = import_time_map(session_db, "capture", _map(candidate="c2"), verify_sources=False)
    assert other != first
    assert import_time_map(session_db, "capture", document(), verify_sources=False) not in (first, other)  # no analysis identity
    assert [r[0] for r in session_db.execute("SELECT name FROM sync_configs ORDER BY rowid")] == [
        "Wand sync 1", "Wand sync 2", "Wand sync 3"]


def test_existing_identical_timings_are_one_in_lists_and_nothing_is_changed(session_db):
    _capture(session_db)
    old = import_time_map(session_db, "capture", _map(), verify_sources=False)
    # An older database holds the same analysis twice: copy the rows of the first under another id.
    for table, key in (("sync_configs", "id"), ("sync_map_policies", "sync_config_id")):
        row = session_db.execute(f"SELECT * FROM {table} WHERE {key}=?", (old,)).fetchone()
        values = [("dup" if k == key else row[k]) for k in row.keys()]
        session_db.execute(f"INSERT INTO {table} VALUES ({','.join('?' * len(values))})", values)
    session_db.execute("INSERT INTO sync_map_videos SELECT 'dup', shot_video_id, ledger_id, metadata_json "
                       "FROM sync_map_videos WHERE sync_config_id=?", (old,))
    assert duplicate_timings(session_db, "capture") == {"dup": old}
    assert [c.config_id for c in SyncConfigRepository(session_db).list_capture_configs("capture")] == [old]
    assert sorted(equivalent_config_ids(session_db, "dup")) == sorted([old, "dup"])
    assert session_db.execute("SELECT count(*) FROM sync_configs").fetchone()[0] == 2
    # A new import of the same analysis finds the oldest one.
    assert import_time_map_result(session_db, "capture", _map(), verify_sources=False) == (old, True)


def test_default_timing_and_pin_at_first_run(session_db):
    _setup(session_db)
    session_db.execute("INSERT INTO sync_configs(id,shot_id,name) VALUES ('cfg2','capture','Other')")
    with pytest.raises(TimingChoiceRequired):
        default_trial_timing(session_db, "capture")
    with pytest.raises(TimingChoiceRequired):
        pin_trial_timing(session_db, "t1")  # several timings, none selected, none given: ask, never guess
    assert trial_effective_config(session_db, "t1") is None
    session_db.execute("DELETE FROM sync_configs WHERE id='cfg2'")
    assert default_trial_timing(session_db, "capture") == "cfg"


def test_old_database_is_numbered_by_the_migration(tmp_path):
    from posetrak.db.db import create_session
    path = tmp_path / "old.db"
    conn = create_session(path)
    _setup(conn)
    for trial, kind_config in (("t1", None), ("t1", json.dumps({"dot_detection": {}})), ("t1", None), (None, None)):
        _run(conn, trial, detector_type="aruco" if kind_config else "pose", config_json=kind_config)
    conn.execute("INSERT INTO sync_configs(id,shot_id,format) VALUES ('m1','capture','policy-time-map-v2')")
    conn.execute("INSERT INTO sync_configs(id,shot_id,format) VALUES ('m2','capture','policy-time-map-v2')")
    expected = ["Pose 1", "Dots 1", "Pose 2", "Pose 1"]  # the migration numbers per trial; new runs per capture
    conn.execute("UPDATE detection_runs SET name=NULL")
    conn.execute("UPDATE sync_configs SET name=NULL")
    conn.commit()
    conn.execute(f"PRAGMA user_version = 98")
    conn.close()
    migrated = open_session(path)
    assert [r[0] for r in migrated.execute("SELECT name FROM detection_runs ORDER BY created_at, rowid")] == expected
    assert [r[0] for r in migrated.execute("SELECT name FROM sync_configs WHERE name IS NOT NULL ORDER BY rowid")] == [
        "Wand sync 1", "Wand sync 2"]


def test_first_run_of_a_trial_pins_its_timing(session_db):
    _setup(session_db)
    session_db.commit()
    session_db.execute("PRAGMA foreign_keys=OFF")  # the selection normally needs a stored wand analysis
    session_db.execute("INSERT INTO capture_sync_selections (capture_id, sync_config_id) VALUES ('capture','cfg')")
    _run(session_db, "t1")
    assert trial_effective_config(session_db, "t1") == "cfg"
    _run(session_db, "t1")  # a pinned trial keeps its timing
    assert session_db.execute("SELECT count(*) FROM trial_sync_config_history WHERE trial_id='t1'").fetchone()[0] == 1
    assert trial_effective_config(session_db, "t2") is None


def _unpinned_runs(conn, trial, *timings):
    """Runs of the trial on the given timings, made before the pin existed."""
    for config in timings:
        run = create_detection_run(conn, "capture", config, 0.0, 1.0, "yolox", "rtmpose")
        conn.execute("UPDATE detection_runs SET trial_id=? WHERE id=?", (trial, run))
    conn.commit()


def test_an_unpinned_trial_is_on_the_timing_of_its_runs(session_db):
    from posetrak.db.trial_sync import choose_trial_timing, trial_timing
    _setup(session_db)
    session_db.execute("INSERT INTO sync_configs(id,shot_id,name) VALUES ('cfg2','capture','Other')")
    with pytest.raises(TimingChoiceRequired):
        trial_timing(session_db, "t1")                                 # no work, no default: ask
    _unpinned_runs(session_db, "t1", "cfg", "cfg")
    assert trial_timing(session_db, "t1") == "cfg"
    _unpinned_runs(session_db, "t1", "cfg2")
    with pytest.raises(TimingChoiceRequired) as error:
        trial_timing(session_db, "t1")
    assert "Pose 1, Pose 2" in str(error.value) and "Other (Pose 3)" in str(error.value)
    assert _run(session_db, "t1")                                      # a run is still possible; nothing is pinned
    assert trial_effective_config(session_db, "t1") is None
    choose_trial_timing(session_db, "t1", "cfg2")
    assert trial_timing(session_db, "t1") == "cfg2"


def test_a_first_run_pins_the_timing_of_the_trials_earlier_work(session_db):
    _setup(session_db)
    session_db.execute("INSERT INTO sync_configs(id,shot_id,name) VALUES ('cfg2','capture','Other')")
    _unpinned_runs(session_db, "t1", "cfg2")
    _run(session_db, "t1")                                             # asks for cfg, but the trial's work is on cfg2
    assert trial_effective_config(session_db, "t1") == "cfg2"


def test_the_migration_pins_trials_with_work_and_repairs_a_wrong_pin(tmp_path):
    from posetrak.db.db import create_session
    path = tmp_path / "old.db"
    conn = create_session(path)
    _setup(conn)
    conn.execute("INSERT INTO sync_configs(id,shot_id,name) VALUES ('cfg2','capture','Other')")
    conn.execute("INSERT INTO trials(id,capture_id,name,time_start_s,time_end_s) VALUES ('t3','capture','three',0,1)")
    _unpinned_runs(conn, "t1", "cfg", "cfg")
    _unpinned_runs(conn, "t2", "cfg")
    conn.execute("UPDATE detection_runs SET created_at='2026-01-01T00:00:00+00:00'")
    conn.execute("INSERT INTO detection_runs(id,shot_id,sync_config_id,trial_id,time_start_s,time_end_s,detector_model,"
                 "pose_model,status,created_at,name) VALUES ('late','capture','cfg2','t2',0,1,'y','r','complete',"
                 "'2026-02-01T00:00:00+00:00','Pose 9')")     # t2: the run that made the later pin, on cfg2
    conn.execute("DELETE FROM trial_sync_config_pointers")
    conn.execute("DELETE FROM trial_sync_config_history")
    # t2's pin was made by a later run on another timing than its earlier work
    conn.execute("INSERT INTO trial_sync_config_history (id,trial_id,sync_config_id,set_at,reason) "
                 "VALUES ('bad','t2','cfg2','2026-02-01T00:00:00+00:00',"
                 "'Pinned at the trial''s first run')")
    conn.execute("INSERT INTO trial_sync_config_pointers VALUES ('t2','bad')")
    conn.execute("PRAGMA user_version = 99")  # before the pinning
    conn.commit()
    conn.close()
    migrated = open_session(path)
    assert trial_effective_config(migrated, "t1") == "cfg"
    assert trial_effective_config(migrated, "t2") == "cfg"            # repaired
    assert migrated.execute("SELECT count(*) FROM trial_sync_config_history WHERE trial_id='t2'").fetchone()[0] == 2
    assert trial_effective_config(migrated, "t3") is None            # no work: takes the capture's default later
