# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Repository format admission and core-owned legacy compatibility."""

import builtins
import sqlite3
import pytest
from posetrak.db.sync_repository import (
    LegacyConfig,
    PolicyConfig,
    SyncConfigRepository,
    UnsupportedSyncFormat,
)
from posetrak.sync.job import ConsumerRequirements, SyncReferenceError
from posetrak.sync.values import SyncLoadError
from .test_sync_job import labelled_session
from .test_time_maps import document


def config_id(conn):
    return conn.execute(
        "SELECT sync_config_id FROM pose_observation_sequences WHERE id='seq'"
    ).fetchone()[0]


def test_policy_repository_and_facades(labelled_session):
    from posetrak.db.time_maps import load_time_map
    from posetrak.db.sync_lookup import load_sync_table

    conn = labelled_session
    key = config_id(conn)
    value = SyncConfigRepository(conn).load(key)
    assert isinstance(value, PolicyConfig)
    assert value.capture_id == "capture"
    assert value.clock().document == document()
    assert load_time_map(conn, key).document == document()
    assert load_sync_table(conn, key).timeline.document == document()


def test_legacy_consumer_error_keeps_exact_name(labelled_session):
    key = config_id(labelled_session)
    with pytest.raises(UnsupportedSyncFormat) as caught:
        SyncConfigRepository(labelled_session).load_legacy(key, consumer="Example decoder")
    assert isinstance(caught.value, ValueError)
    assert (
        str(caught.value)
        == "Example decoder requires a validated native frame-index producer for policy timing"
    )
    assert caught.value.code == "unsupported_format"
    assert caught.value.path == "$.format"
    assert caught.value.args == (str(caught.value),)
    assert caught.value.consumer == "Example decoder"
    assert caught.value.config_id == key
    assert caught.value.requested_format == "legacy-anchors"


def test_wrong_format_and_unknown_id_are_typed(labelled_session):
    conn = labelled_session
    conn.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('legacy','capture')")
    repo = SyncConfigRepository(conn)
    with pytest.raises(UnsupportedSyncFormat):
        repo.load_policy("legacy")
    with pytest.raises(SyncLoadError, match="Unknown sync configuration"):
        repo.load("missing")
    conn.execute("UPDATE sync_configs SET format='unsupported' WHERE id='legacy'")
    with pytest.raises(UnsupportedSyncFormat):
        repo.load("legacy")


def test_requirements_and_corruption_fail_without_fallback(labelled_session):
    conn = labelled_session
    key = config_id(conn)
    repo = SyncConfigRepository(conn)
    with pytest.raises(SyncLoadError, match="capabilities"):
        repo.load_policy(key, ConsumerRequirements(capabilities=()))
    with pytest.raises(SyncReferenceError):
        repo.load_policy(key, ConsumerRequirements(reference_id="wrong"))
    conn.execute("DELETE FROM sync_map_policies WHERE sync_config_id=?", (key,))
    with pytest.raises(SyncLoadError, match="policy data"):
        repo.load_policy(key)


def test_legacy_types_and_loading_do_not_import_gui(labelled_session, monkeypatch):
    from posetrak.sync.legacy import SyncPoint, SyncTable
    from posetrak.db.sync_lookup import load_sync_table

    conn = labelled_session
    conn.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('legacy','capture')")
    conn.execute("INSERT INTO sync_points VALUES ('legacy','camera','video',10,2.0)")
    original = builtins.__import__

    def headless(name, *args, **kwargs):
        if name == "app" or name.startswith("app.") or name.startswith("PySide"):
            raise AssertionError(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", headless)
    value = SyncConfigRepository(conn).load_legacy("legacy", consumer="Example")
    assert isinstance(value, LegacyConfig)
    assert value.anchors == (SyncPoint("camera", "video", 10, 2.0),)
    assert isinstance(value.table(), SyncTable)
    assert load_sync_table(conn, "legacy").frame_to_global_time(10, "video") == 2.0
    assert SyncPoint.__module__ == "posetrak.sync.legacy"


def test_pre_format_schema_uses_explicit_legacy_adapter():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
    CREATE TABLE sync_configs(id TEXT,shot_id TEXT);
    CREATE TABLE capture_videos(id TEXT,actual_fps REAL);
    CREATE TABLE sync_points(sync_config_id TEXT,camera_instance_id TEXT,shot_video_id TEXT,video_frame INTEGER,timestamp_s REAL);
    INSERT INTO sync_configs VALUES ('legacy','capture');
    INSERT INTO capture_videos VALUES ('video',120);
    INSERT INTO sync_points VALUES ('legacy','camera','video',10,2);
    """)
    value = SyncConfigRepository(conn).load_legacy("legacy", consumer="Example")
    conn.close()
    assert value.table().frame_to_global_time(130, "video") == 3.0


@pytest.mark.parametrize("corruption", ["camera", "source", "ledger-key", "bounds"])
def test_repository_rejects_corrupt_stored_bindings(labelled_session, corruption):
    conn = labelled_session
    key = config_id(conn)
    if corruption == "camera":
        conn.execute("UPDATE capture_videos SET camera_instance_id='wrong' WHERE id='video'")
    elif corruption == "bounds":
        conn.execute("UPDATE capture_videos SET first_video_frame='invalid' WHERE id='video'")
    elif corruption == "source":
        conn.execute("UPDATE sync_frame_ledgers SET source_sha256='wrong'")
    else:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("UPDATE sync_map_videos SET ledger_id='wrong'")
    with pytest.raises(SyncLoadError):
        SyncConfigRepository(conn).load_policy(key)


def test_legacy_projection_keeps_frame_order_aliases_and_tuple_access(labelled_session):
    conn = labelled_session
    conn.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('legacy','capture')")
    conn.execute("INSERT INTO sync_points VALUES ('legacy','stored-camera','video',30,2.0)")
    conn.execute("INSERT INTO sync_points VALUES ('legacy','stored-camera','video',10,1.0)")
    value = SyncConfigRepository(conn).load_legacy("legacy", consumer="Projection fixture")
    columns = (
        ("video_frame", "frame"),
        ("timestamp_s", "time"),
        ("video_camera_instance_id", "camera"),
    )
    rows = value.records(
        columns, order_by=("video_frame",), video_camera_id="camera", capture_id="capture"
    )
    assert [tuple(row) for row in rows] == [(10, 1.0, "camera"), (30, 2.0, "camera")]
    assert dict(rows[0]) == {"frame": 10, "time": 1.0, "camera": "camera"}
    assert value.first_record(columns, order_by=("video_frame",))["frame"] == 10
    assert value.records(columns, camera_id="camera") == ()
    assert value.video_ids() == ("video",)


def test_legacy_projection_keeps_unknown_fps_for_consumers(labelled_session):
    conn = labelled_session
    conn.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('legacy','capture')")
    conn.execute("INSERT INTO sync_points VALUES ('legacy','camera','video',10,1.0)")
    value = SyncConfigRepository(conn).load_legacy("legacy", consumer="Projection fixture")
    from dataclasses import replace

    value = replace(value, fps_by_video=(("video", None),))
    assert value.first_record((("actual_fps", "fps"),))["fps"] is None
