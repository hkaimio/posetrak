# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Storage of video indexes: round trip, refusals, damage, removal and migration."""

from dataclasses import replace
from fractions import Fraction

import pytest

from posetrak.db import video_indexes as storage
from posetrak.db.db import SESSION_SCHEMA_VERSION, create_session, open_session

TABLES = ["capture_video_indexes", "video_index_frames", "video_stream_indexes",
          "video_source_locations", "video_source_assets"]
INDEX = storage.StreamIndex(
    "a" * 64, 0, "mov,mp4", "hevc", Fraction(1, 90000), "yuv420p", "decoder", "native-v1",
    64, 48, "b" * 64, storage.EditList.IDENTITY,
    tuple(storage.IndexFrame(i, 3000 * i, Fraction(1, 90000), i == 0, None if i else 48)
          for i in range(4)))
FILE = storage.FileState("D:/video.mp4", "1:2", 100, 5)


@pytest.fixture
def session(tmp_path):
    conn = create_session(tmp_path / "session.db")
    conn.execute("PRAGMA foreign_keys = OFF")  # the video's owners play no part
    conn.execute(
        "INSERT INTO capture_videos (id,shot_id,camera_instance_id,file_path,"
        "first_video_frame,last_video_frame,actual_fps) "
        "VALUES ('video0','capture0','camera',?,0,3,30)", (FILE.path,))
    conn.commit()
    conn.execute("PRAGMA foreign_keys = ON")
    yield conn
    conn.close()


def count(conn, table):
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_round_trip_is_idempotent_and_refreshes_the_location(session):
    assert storage.load_index(session, "video0") is None
    first = storage.store_index(session, "video0", INDEX, FILE)
    touched = replace(FILE, mtime_ns=9)
    assert storage.store_index(session, "video0", INDEX, touched) == first
    assert storage.load_index(session, "video0") == storage.StoredIndex(INDEX, touched)
    assert [count(session, t) for t in TABLES] == [1, 4, 1, 1, 1]


def test_a_different_result_is_a_new_index(session):
    first = storage.store_index(session, "video0", INDEX, FILE)
    other = replace(INDEX, edit_list=storage.EditList.ABSENT)
    assert storage.store_index(session, "video0", other, FILE) != first
    assert storage.load_index(session, "video0").index == other
    assert count(session, "video_stream_indexes") == 2


@pytest.mark.parametrize("column, value", [("file_path", "D:/moved.mp4"), ("sha256", "c" * 64)])
def test_a_changed_video_entry_refuses_and_stores_nothing(session, column, value):
    session.execute(f"UPDATE capture_videos SET {column}=?", (value,))
    session.commit()
    with pytest.raises(ValueError, match="changed while"):
        storage.store_index(session, "video0", INDEX, FILE)
    assert [count(session, t) for t in TABLES] == [0] * 5


def test_damaged_rows_are_not_loaded(session):
    storage.store_index(session, "video0", INDEX, FILE)
    session.execute("UPDATE video_index_frames SET pts=pts+1 WHERE ordinal=3")
    with pytest.raises(storage.IndexStorageError, match="digest"):
        storage.load_index(session, "video0")


def test_removing_the_video_removes_its_binding(session):
    storage.store_index(session, "video0", INDEX, FILE)
    session.execute("DELETE FROM capture_videos WHERE id='video0'")
    assert count(session, "capture_video_indexes") == 0


def test_targets_name_a_video_or_a_capture(session):
    session.execute("PRAGMA foreign_keys = OFF")
    session.execute(
        "INSERT INTO captures (id,session_id,label,capture_number) "
        "VALUES ('capture0','session','take',1)")
    assert storage.target_video_ids(session, "capture0") == ["video0"]
    assert storage.target_video_ids(session, "video0") == ["video0"]
    session.execute("UPDATE captures SET capture_number = 40 WHERE id = 'capture0'")
    session.execute("UPDATE capture_videos SET id = '40video' WHERE id = 'video0'")
    assert storage.target_video_ids(session, "40") == ["40video"]  # the capture's video, by its number
    with pytest.raises(ValueError, match="No capture has number 4,"):
        storage.target_video_ids(session, "4")  # not the video whose id begins with it
    with pytest.raises(ValueError):
        storage.target_video_ids(session, "nothing")


def test_migration_installs_the_tables(tmp_path):
    path = tmp_path / "old.db"
    conn = create_session(path)

    def columns(conn):
        return [[tuple(r) for r in conn.execute(f"PRAGMA table_info({t})")] for t in TABLES]

    fresh = columns(conn)
    for table in TABLES:
        conn.execute("DROP TABLE " + table)
    conn.execute("PRAGMA user_version=82")
    conn.commit()
    conn.close()
    conn = open_session(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SESSION_SCHEMA_VERSION
    assert columns(conn) == fresh
    conn.close()
