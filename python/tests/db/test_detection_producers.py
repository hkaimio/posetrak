# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Producer admission, durable identity, migration and early chapter refusal."""

from dataclasses import replace
import sqlite3

import pytest

from posetrak.db.detection_producers import (
    DetectionProducerRepository,
    prepare_marker_job,
)
from posetrak.sync.job import ProducerBindingError
from .native_marker_fixture import render_video, seed_session
from .transfer_fixture import insert


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    root = tmp_path_factory.mktemp("producer-media")
    return tuple(render_video(root / f"video{n}.mkv", n) for n in range(3))


@pytest.fixture
def fixture(tmp_path, media):
    return seed_session(tmp_path, media)


def run(conn, fixture, key="run"):
    insert(
        conn,
        "detection_runs",
        id=key,
        shot_id="capture",
        sync_config_id=fixture.config_id,
        time_start_s=0,
        time_end_s=2.4,
        detector_model="aruco",
        pose_model="",
        created_at="fixture",
        status="running",
        detector_type="aruco",
    )
    return key


def test_producer_registration_and_sequence_copy_are_durable(fixture):
    with sqlite3.connect(fixture.path) as conn:
        owner = run(conn, fixture)
        job = prepare_marker_job(conn, "capture", fixture.config_id)
        repo = DetectionProducerRepository(conn)
        for index in fixture.indexes:
            repo.register(owner, job, index)
        values = repo.load(owner)
        assert len(values) == 3
        assert repo.register(owner, job, fixture.indexes[0]) == values[0]
        insert(
            conn,
            "pose_observation_sequences",
            id="seq",
            shot_id="capture",
            sync_config_id=fixture.config_id,
            time_start_s=0,
            time_end_s=2.4,
            detection_run_id=owner,
        )
        bindings = repo.bind_sequence("seq", values)
        assert len(bindings) == 3
        conn.commit()
    with sqlite3.connect(fixture.path) as conn:
        assert DetectionProducerRepository(conn).load(owner) == values
        for b in bindings:
            assert tuple(
                conn.execute(
                    "SELECT ledger_id,index_space_id,verification_json FROM sync_observation_spaces WHERE sequence_id=? AND shot_video_id=?",
                    ("seq", b.video_id),
                ).fetchone()
            ) == (b.canonical_ledger_id, b.index_space_id, b.verification)


@pytest.mark.parametrize("fault", ["source", "rows", "transform", "view", "version"])
def test_changed_native_producer_is_refused_before_writes(fixture, fault):
    with sqlite3.connect(fixture.path) as conn:
        owner = run(conn, fixture)
        job = prepare_marker_job(conn, "capture", fixture.config_id)
        repo = DetectionProducerRepository(conn)
        index = fixture.indexes[0]
        if fault == "source":
            index = replace(index, ledger=replace(index.ledger, source_sha256="other"))
        if fault == "rows":
            index = replace(index, identities=index.identities[1:])
        if fault == "transform":
            index = replace(index, view=replace(index.view, transform_id="rotated"))
        if fault == "view":
            index = replace(index, view=replace(index.view, width=100))
        if fault == "version":
            index = replace(index, ledger=replace(index.ledger, decoder="foreign"))
        before = tuple(conn.iterdump())
        with pytest.raises(ProducerBindingError):
            repo.register(owner, job, index)
        assert tuple(conn.iterdump()) == before


def test_legacy_detections_are_never_backfilled(fixture):
    with sqlite3.connect(fixture.path) as conn:
        owner = run(conn, fixture)
        insert(
            conn,
            "detection_keypoints",
            detection_run_id=owner,
            shot_video_id="video0",
            video_frame=0,
            track_id=0,
            region_type="markers",
            keypoints=b"legacy",
        )
        before = tuple(conn.iterdump())
        job = prepare_marker_job(conn, "capture", fixture.config_id)
        with pytest.raises(ProducerBindingError, match="new run"):
            DetectionProducerRepository(conn).register(owner, job, fixture.indexes[0])
        assert tuple(conn.iterdump()) == before


def test_two_files_refuse_before_detector_decoder_or_run(fixture, monkeypatch):
    from posetrak.detection import marker_pipeline

    with sqlite3.connect(fixture.path) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute(
            "INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps) VALUES ('chapter','capture','camera0','chapter.mkv',0,61,25)"
        )
        before = tuple(conn.iterdump())

        def forbidden(*args, **kwargs):
            pytest.fail("Detection/decoder must not start")

        monkeypatch.setattr(marker_pipeline, "ArucoDetector", forbidden)
        with pytest.raises(ProducerBindingError, match="Camera camera0.*single-file"):
            marker_pipeline.MarkerDetectionPipeline(
                conn,
                "capture",
                fixture.config_id,
                0,
                2,
                marker_ids=["10"],
                dictionary="DICT_4X4_1000",
            )
        assert tuple(conn.iterdump()) == before


def test_producer_rows_participate_in_transfer_closure(fixture):
    from posetrak.db.transfer_plan import build_plan, RootSelection

    with sqlite3.connect(fixture.path) as conn:
        owner = run(conn, fixture)
        job = prepare_marker_job(conn, "capture", fixture.config_id)
        repo = DetectionProducerRepository(conn)
        for index in fixture.indexes:
            repo.register(owner, job, index)
        plan = build_plan(conn, (RootSelection("detection_runs", (owner,)),), "full")
        assert (
            len(
                next(b for b in plan.tables if b.table == "detection_video_spaces").rows
            )
            == 3
        )


def test_migration_rollback_and_legacy_preservation(session_db, monkeypatch):
    import posetrak.db.db as database

    session_db.execute("DROP TABLE detection_video_spaces")
    session_db.execute("PRAGMA user_version=75")
    session_db.commit()
    before = tuple(session_db.iterdump())
    original = database._set_schema_version

    def failure(conn, version):
        raise RuntimeError("injected migration failure")

    monkeypatch.setattr(database, "_set_schema_version", failure)
    with pytest.raises(RuntimeError, match="injected"):
        database._migrate_session_v75_to_v76(session_db)
    assert tuple(session_db.iterdump()) == before
    assert session_db.execute("PRAGMA user_version").fetchone()[0] == 75
    monkeypatch.setattr(database, "_set_schema_version", original)
    database._migrate_session_v75_to_v76(session_db)
    assert session_db.execute("PRAGMA user_version").fetchone()[0] == 76
    assert (
        session_db.execute("SELECT count(*) FROM detection_video_spaces").fetchone()[0]
        == 0
    )


@pytest.mark.parametrize(
    "column,value",
    [("width", 999), ("decoder_version", "other"), ("source_index_digest", "0" * 64)],
)
def test_corrupt_persisted_producer_refuses(fixture, column, value):
    with sqlite3.connect(fixture.path) as conn:
        owner = run(conn, fixture)
        job = prepare_marker_job(conn, "capture", fixture.config_id)
        repo = DetectionProducerRepository(conn)
        repo.register(owner, job, fixture.indexes[0])
        conn.execute(f"UPDATE detection_video_spaces SET {column}=?", (value,))
        with pytest.raises(ProducerBindingError):
            repo.load(owner)


def test_sequence_binding_failure_preserves_owner_transaction(fixture):
    with sqlite3.connect(fixture.path) as conn:
        owner = run(conn, fixture)
        job = prepare_marker_job(conn, "capture", fixture.config_id)
        repo = DetectionProducerRepository(conn)
        for index in fixture.indexes:
            repo.register(owner, job, index)
        insert(
            conn,
            "pose_observation_sequences",
            id="seq",
            shot_id="capture",
            sync_config_id=fixture.config_id,
            time_start_s=0,
            time_end_s=2.4,
            detection_run_id=owner,
        )
        conn.execute(
            "CREATE TRIGGER fail_binding BEFORE INSERT ON sync_observation_spaces WHEN NEW.shot_video_id='video1' BEGIN SELECT RAISE(ABORT,'injected binding failure'); END"
        )
        before = tuple(conn.iterdump())
        with pytest.raises(sqlite3.IntegrityError, match="injected"):
            repo.bind_sequence("seq", repo.load(owner))
        assert conn.in_transaction
        assert tuple(conn.iterdump()) == before
