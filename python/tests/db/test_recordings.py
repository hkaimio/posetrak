# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Recording source ownership, append-only mapping and migration atomicity."""

from dataclasses import replace
import sqlite3

import pytest

from posetrak.db.db import create_session, open_session, SESSION_SCHEMA_VERSION
from posetrak.db.recordings import RecordingRepository
from posetrak.sync.recording import (
    RecordingChapter,
    RecordingError,
    make_recording,
    native_ledger,
)
from posetrak.sync.wire import make_ledger


def chapter(n, count=4, *, pts=None, domain=0):
    ledger = make_ledger(
        str(n + 1) * 64,
        [
            dict(
                ordinal=i,
                pts=(pts[i] if pts is not None else i * 40),
                time_base="1/1000",
                pts_segment=domain,
            )
            for i in range(count)
        ],
        decoder="fixture-presentation-v1",
    )
    return RecordingChapter(f"v{n}", native_ledger(ledger), 320, 240)


def seed(conn, chapters):
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('s','fixture')")
    conn.execute(
        "INSERT INTO captures(id,session_id,capture_number) VALUES ('c','s',1)"
    )
    for c in chapters:
        conn.execute(
            "INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,"
            "first_video_frame,last_video_frame,sha256,actual_fps) VALUES (?,'c','camera',?,0,?,?,25)",
            (
                c.source_video_id,
                "missing-" + c.source_video_id,
                len(c.ledger.frames) - 1,
                c.ledger.source_sha256,
            ),
        )
    conn.commit()


def test_recording_roundtrip_without_media_and_reorder_identity(session_db):
    chapters = (chapter(0), chapter(1, 3, pts=[0, 20, 75]))
    seed(session_db, chapters)
    repo = RecordingRepository(session_db)
    first = make_recording("c", "camera", chapters)
    assert repo.put(first) == first
    assert repo.load(first.id) == first
    assert first.frame_count == 7
    reverse = make_recording("c", "camera", reversed(chapters))
    assert reverse.id != first.id and reverse.index_space_id != first.index_space_id
    repo.put(reverse)
    assert repo.load(first.id) == first
    before = session_db.total_changes
    repo.put(first)
    assert session_db.total_changes == before
    session_db.execute("UPDATE capture_videos SET file_path='relocated' WHERE id='v0'")
    assert repo.load(first.id) == first


@pytest.mark.parametrize("change", ["camera", "count", "hash"])
def test_wrong_source_refused_without_partial_recording(session_db, change):
    chapters = (chapter(0), chapter(1))
    seed(session_db, chapters)
    sql = {
        "camera": "camera_instance_id='other'",
        "count": "last_video_frame=2",
        "hash": "sha256='" + "f" * 64 + "'",
    }[change]
    session_db.execute("UPDATE capture_videos SET " + sql + " WHERE id='v1'")
    with pytest.raises(RecordingError, match="mismatch|bounds"):
        RecordingRepository(session_db).put(make_recording("c", "camera", chapters))
    assert (
        session_db.execute("SELECT count(*) FROM camera_recordings").fetchone()[0] == 0
    )


def test_insert_failure_rolls_back_ledger_and_manifest(session_db):
    chapters = (chapter(0), chapter(1))
    seed(session_db, chapters)
    session_db.execute(
        "CREATE TRIGGER fail_chapter BEFORE INSERT ON recording_chapters "
        "WHEN NEW.position=1 BEGIN SELECT RAISE(ABORT,'injected'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        RecordingRepository(session_db).put(make_recording("c", "camera", chapters))
    for table in ("sync_frame_ledgers", "camera_recordings", "recording_chapters"):
        assert session_db.execute("SELECT count(*) FROM " + table).fetchone()[0] == 0
    assert session_db.execute("SELECT count(*) FROM capture_videos").fetchone()[0] == 2


def test_immutable_rows_and_foreign_scope(session_db):
    chapters = (chapter(0), chapter(1))
    seed(session_db, chapters)
    value = RecordingRepository(session_db).put(make_recording("c", "camera", chapters))
    for statement in (
        "UPDATE recording_chapters SET global_first=1",
        "DELETE FROM camera_recordings",
    ):
        with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
            session_db.execute(statement)
    with pytest.raises(RecordingError, match="identity"):
        RecordingRepository(session_db).put(replace(value, index_space_id="wrong"))


def test_invalid_view_duplicate_and_tampered_ledger():
    a, b = chapter(0), chapter(1)
    for items in ((a, a), (a, replace(b, width=100))):
        with pytest.raises(RecordingError):
            make_recording("c", "camera", items)
    wire = a.ledger.to_dict()
    wire["frames"][0]["pts"] = 99
    with pytest.raises(RecordingError, match="digest"):
        native_ledger(wire)


def test_migration_from_previous_schema_and_rollback(tmp_path, monkeypatch):
    from posetrak.db import db

    path = tmp_path / "migration.db"
    conn = create_session(path)
    tables = [
        "recording_boundary_evidence",
        "sync_recording_policies",
        "detection_recording_spaces",
        "sync_recording_spaces",
        "recording_boundary_verifications",
        "recording_chapters",
        "camera_recordings",
    ]
    for table in tables:
        conn.execute("DROP TABLE " + table)
    conn.execute("DROP TABLE wand_extrinsic_candidates")
    conn.execute("PRAGMA user_version=76")
    conn.commit()
    conn.close()
    conn = open_session(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SESSION_SCHEMA_VERSION
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    conn.close()
    # A failure after DDL must roll back the entire migration and version stamp.
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA user_version=76")
    original = db._set_schema_version

    def fail(c, v):
        original(c, v)
        raise RuntimeError("injected migration")

    monkeypatch.setattr(db, "_set_schema_version", fail)
    with pytest.raises(RuntimeError, match="injected migration"):
        db._migrate_session_v76_to_v77(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 76
    assert (
        conn.execute(
            "SELECT name FROM sqlite_master WHERE name='camera_recordings'"
        ).fetchall()
        == []
    )
    assert not conn.in_transaction


def test_recording_transfer_closure_and_required_children(session_db):
    from posetrak.db.transfer_plan import build_plan, RootSelection, TransferError

    chapters = (chapter(0), chapter(1))
    seed(session_db, chapters)
    session_db.execute(
        "INSERT INTO camera_models(id,manufacturer,model_name) VALUES ('m','test','test')"
    )
    session_db.execute(
        "INSERT INTO camera_instances(id,camera_model_id,label) VALUES ('camera','m','camera')"
    )
    value = RecordingRepository(session_db).put(make_recording("c", "camera", chapters))
    plan = build_plan(session_db, (RootSelection("captures", ("c",)),), "capture-only")
    batches = {b.table: b for b in plan.tables}
    assert len(batches["camera_recordings"].rows) == 1
    assert len(batches["recording_chapters"].rows) == 2
    assert len(batches["sync_frame_ledgers"].rows) == 2
    assert len(batches["camera_instances"].rows) == 1
    with pytest.raises(TransferError, match="Cannot skip"):
        build_plan(
            session_db,
            (RootSelection("captures", ("c",)),),
            "capture-only",
            skip_tables=frozenset({"recording_chapters"}),
        )
    assert RecordingRepository(session_db).load(value.id) == value
