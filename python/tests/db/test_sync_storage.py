# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Explicit conversion, refusal and atomicity of normalized timing bodies."""

import json
import os
from pathlib import Path
import sqlite3
import subprocess

import pytest

from posetrak.db.db import _migrate_session_v74_to_v75
from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.sync_storage import convert_policy_bodies, MODEL_BODY, INTERVAL_BODY
from posetrak.sync.values import SyncLoadError
from .transfer_fixture import make_fixture, native_snapshot


@pytest.fixture
def stored(tmp_path):
    fixture = make_fixture(tmp_path / "prototype.db")
    with sqlite3.connect(fixture.path) as conn:
        config = conn.execute(
            "SELECT sync_config_id FROM sync_map_policies"
        ).fetchone()[0]
        wire = SyncConfigRepository(conn).load_policy(config).clock().document
    return fixture, config, wire


def restore_complete_payloads(conn, config, wire):
    # Explicitly manufacture the unpublished prototype version for conversion tests.
    conn.execute("DROP TABLE wand_extrinsic_candidates")
    conn.execute("PRAGMA user_version=75")
    for video_id, video in wire["videos"].items():
        for model in video["models"]:
            conn.execute(
                "UPDATE sync_clock_models SET payload_json=? WHERE sync_config_id=? AND shot_video_id=? AND model_id=?",
                (json.dumps(model), config, video_id, model["id"]),
            )
        for ordinal, interval in enumerate(video["intervals"]):
            conn.execute(
                "UPDATE sync_time_intervals SET payload_json=? WHERE sync_config_id=? AND shot_video_id=? AND ordinal=?",
                (json.dumps(interval), config, video_id, ordinal),
            )


def snapshot(conn):
    return (conn.execute("PRAGMA user_version").fetchone()[0], tuple(conn.iterdump()))


def test_body_encoding_has_no_duplicate_fields_and_roundtrips(stored):
    fixture, config, wire = stored
    with sqlite3.connect(fixture.path) as conn:
        for (text,) in conn.execute("SELECT payload_json FROM sync_clock_models"):
            envelope = json.loads(text)
            assert envelope["schema"] == MODEL_BODY
            assert not set(envelope["body"]) & {"id", "pts_segment"}
        for (text,) in conn.execute("SELECT payload_json FROM sync_time_intervals"):
            envelope = json.loads(text)
            assert envelope["schema"] == INTERVAL_BODY
            assert not set(envelope["body"]) & {
                "first_frame",
                "end_frame",
                "model_id",
                "support_kind",
            }
        assert SyncConfigRepository(conn).load_policy(config).clock().document == wire
        restore_complete_payloads(conn, config, wire)
        conn.commit()
        with pytest.raises(SyncLoadError, match="explicit conversion"):
            SyncConfigRepository(conn).load_policy(config)
        convert_policy_bodies(conn)
        assert SyncConfigRepository(conn).load_policy(config).clock().document == wire
        after = snapshot(conn)
        convert_policy_bodies(conn)
        assert snapshot(conn) == after
        assert any(
            m["uncertainty"]["covariance"] is None
            for v in wire["videos"].values()
            for m in v["models"]
        )


@pytest.mark.parametrize(
    "table,column,value",
    [
        ("sync_clock_models", "model_id", "wrong"),
        ("sync_clock_models", "pts_segment", 9),
        ("sync_time_intervals", "first_frame", 999),
        ("sync_time_intervals", "end_frame", 999),
        ("sync_time_intervals", "model_id", "wrong"),
        ("sync_time_intervals", "support", "unqualified"),
    ],
)
def test_column_disagreement_refuses_without_changes(stored, table, column, value):
    fixture, config, wire = stored
    with sqlite3.connect(fixture.path) as conn:
        restore_complete_payloads(conn, config, wire)
        # Change one row so a valid prefix cannot be committed before refusal.
        conn.execute(
            f"UPDATE {table} SET {column}=? WHERE rowid=(SELECT MAX(rowid) FROM {table})",
            (value,),
        )
        conn.commit()
        before = snapshot(conn)
        with pytest.raises(SyncLoadError):
            convert_policy_bodies(conn)
        assert snapshot(conn) == before
        assert not conn.in_transaction


@pytest.mark.parametrize(
    "payload",
    [
        "{",
        "[]",
        '{"schema":"unknown","body":{}}',
        '{"id":"a","id":"b"}',
        '{"rate":NaN}',
    ],
)
def test_corrupt_payload_refuses_without_changes(stored, payload):
    fixture, config, wire = stored
    with sqlite3.connect(fixture.path) as conn:
        restore_complete_payloads(conn, config, wire)
        conn.execute(
            "UPDATE sync_clock_models SET payload_json=? WHERE rowid=(SELECT MAX(rowid) FROM sync_clock_models)",
            (payload,),
        )
        conn.commit()
        before = snapshot(conn)
        with pytest.raises(SyncLoadError):
            convert_policy_bodies(conn)
        assert snapshot(conn) == before


@pytest.mark.parametrize("migration", [False, True])
def test_mid_conversion_failure_restores_schema_and_data(stored, migration):
    fixture, config, wire = stored
    with sqlite3.connect(fixture.path) as conn:
        restore_complete_payloads(conn, config, wire)
        if migration:
            conn.execute("ALTER TABLE sync_configs DROP COLUMN format")
            conn.execute("PRAGMA user_version=74")
        conn.execute(
            "CREATE TRIGGER reject_conversion BEFORE UPDATE ON sync_time_intervals BEGIN SELECT RAISE(ABORT,'injected conversion failure'); END"
        )
        conn.commit()
        before = snapshot(conn)
        with pytest.raises(sqlite3.IntegrityError, match="injected conversion failure"):
            (_migrate_session_v74_to_v75 if migration else convert_policy_bodies)(conn)
        assert snapshot(conn) == before
        assert not conn.in_transaction


def test_conversion_savepoint_preserves_caller_transaction(stored):
    fixture, config, wire = stored
    with sqlite3.connect(fixture.path) as conn:
        restore_complete_payloads(conn, config, wire)
        conn.commit()
        before = snapshot(conn)
        conn.execute("BEGIN")
        conn.execute(
            "INSERT INTO settings(key,value) VALUES ('caller-sentinel','keep')"
        )
        convert_policy_bodies(conn)
        assert conn.in_transaction
        assert SyncConfigRepository(conn).load_policy(config).clock().document == wire
        conn.rollback()
        assert snapshot(conn) == before


def test_optional_model_reference_presence_is_preserved():
    from posetrak.db.sync_storage import encode_interval, decode_interval

    for present in (False, True):
        interval = dict(
            first_frame=0, end_frame=1, support_kind="unqualified", reason="clock_reset"
        )
        if present:
            interval["model_id"] = None
        encoded = encode_interval(interval)
        assert decode_interval(json.dumps(encoded), 0, 1, None, "unqualified") == interval


def test_old_native_storage_refuses_then_converted_readers_agree(stored):
    binary = os.environ.get("POSETRAK_TRANSFER_READER")
    assert binary and Path(binary).is_file(), "Built transfer reader is required"
    fixture, config, wire = stored
    expected = native_snapshot(binary, fixture.path, config)
    with sqlite3.connect(fixture.path) as conn:
        restore_complete_payloads(conn, config, wire)
        conn.commit()
    refused = subprocess.run(
        [binary, str(fixture.path), config], capture_output=True, text=True
    )
    assert refused.returncode != 0
    assert "explicit conversion required" in refused.stderr
    with sqlite3.connect(fixture.path) as conn:
        convert_policy_bodies(conn)
        assert SyncConfigRepository(conn).load_policy(config).clock().document == wire
    assert native_snapshot(binary, fixture.path, config) == expected


@pytest.mark.parametrize(
    "table,body",
    [
        ("sync_clock_models", {"schema": MODEL_BODY, "body": {"id": "duplicate"}}),
        (
            "sync_time_intervals",
            {"schema": INTERVAL_BODY, "body": {}, "model_reference_present": 0},
        ),
    ],
)
def test_malformed_envelopes_refuse_in_both_repositories(stored, table, body):
    binary = os.environ.get("POSETRAK_TRANSFER_READER")
    assert binary and Path(binary).is_file(), "Built transfer reader is required"
    fixture, config, _ = stored
    with sqlite3.connect(fixture.path) as conn:
        conn.execute(f"UPDATE {table} SET payload_json=?", (json.dumps(body),))
        conn.commit()
        with pytest.raises(SyncLoadError):
            SyncConfigRepository(conn).load_policy(config)
    result = subprocess.run(
        [binary, str(fixture.path), config], capture_output=True, text=True
    )
    assert result.returncode != 0


def test_all_golden_wire_maps_survive_explicit_conversion(tmp_path):
    from posetrak.db.db import create_session
    from posetrak.db.time_maps import import_time_map

    golden = json.loads(
        (
            Path(__file__).resolve().parents[3] / "testdata/time-map-conformance.json"
        ).read_text(encoding="utf-8")
    )
    assert len(golden["expected"]) == 897
    for index, case in enumerate(golden["cases"]):
        wire = case["document"]
        if "queries" not in case:
            from posetrak.sync.time_map import TimeMap

            with pytest.raises(SyncLoadError):
                TimeMap(wire)
            continue
        conn = create_session(tmp_path / f"golden-{index}.db")
        try:
            conn.execute(
                "INSERT INTO mocap_sessions(id,recorded_at) VALUES ('session','test')"
            )
            conn.execute(
                "INSERT INTO captures(id,session_id,capture_number) VALUES ('capture','session',1)"
            )
            for video_id, video in wire["videos"].items():
                conn.execute(
                    "INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps,camera_mode_id) VALUES (?,'capture',?,'absent.mp4',0,?,999,?)",
                    (
                        video_id,
                        video["camera_id"],
                        len(video["ledger"]["frames"]) - 1,
                        video.get("mode_id"),
                    ),
                )
            config = import_time_map(conn, "capture", wire, verify_sources=False)
            restore_complete_payloads(conn, config, wire)
            conn.commit()
            convert_policy_bodies(conn)
            assert (
                SyncConfigRepository(conn).load_policy(config).clock().document == wire
            ), case["name"]
        finally:
            conn.close()


def test_duplicate_body_keys_refuse_in_both_repositories(stored):
    binary = os.environ.get("POSETRAK_TRANSFER_READER")
    assert binary and Path(binary).is_file(), "Built transfer reader is required"
    fixture, config, _ = stored
    text = '{"schema":"posetrak.sync-model-body.v1","body":{"rate":1,"rate":2}}'
    with sqlite3.connect(fixture.path) as conn:
        conn.execute("UPDATE sync_clock_models SET payload_json=?", (text,))
        conn.commit()
        with pytest.raises(SyncLoadError, match="Duplicate"):
            SyncConfigRepository(conn).load_policy(config)
    result = subprocess.run(
        [binary, str(fixture.path), config], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "Duplicate stored timing key" in result.stderr
