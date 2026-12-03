# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""One shared snapshot, explicit producer binding and returned timing diagnostics."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
import struct

import pytest

from posetrak.sync.job import (
    ConsumerRequirements,
    ObservationQuery,
    ProducerBinding,
    ProducerBindingError,
    SyncJobContext,
    SyncReferenceError,
)
from posetrak.sync.time_map import TimeMap, validate_translation
from posetrak.sync.values import ReasonCode, opaque
from posetrak.db.timed_observations import (
    build_sync_job,
    read_labelled_observations,
    ObservationReadError,
)
from posetrak.db.time_maps import import_time_map, register_observation_space
from .test_sync_values import assert_immutable
from .test_time_maps import document


def producer(data, video="video", space=None):
    value = data["videos"][video]
    ledger = value["ledger"]
    return ProducerBinding(
        video,
        value["camera_id"],
        space or ledger["id"],
        ledger["id"],
        "sequence",
        "seq",
        ledger["transform_id"],
        opaque(dict(source_sha256=ledger["source_sha256"], validation_method="fixture-native")),
    )


def test_context_is_immutable_and_bound_clocks_share_one_snapshot():
    data = document()
    timeline = TimeMap(data)
    job = SyncJobContext.build(timeline, (producer(data),), config_id="config")
    assert_immutable(job)
    first = job.bind_video("video")
    second = job.bind_video("video")
    assert first.context is second.context is job
    assert first._evaluator.snapshot is second._evaluator.snapshot is timeline.snapshot
    with pytest.raises(FrozenInstanceError):
        first.producer_binding = producer(data)
    with pytest.raises(FrozenInstanceError):
        job.config_id = "other"
    assert first.time_for_frame(10).producer_ordinal == 10


@pytest.mark.parametrize("mismatch", ["reference", "epoch"])
def test_incompatible_camera_reference_or_epoch_fails_at_build(mismatch):
    data = document()
    data["videos"]["other"] = deepcopy(data["videos"]["video"])
    data["videos"]["other"]["camera_id"] = "other-camera"
    ref = data["videos"]["other"]["models"][0]["reference"]
    ref["id" if mismatch == "reference" else "epoch_id"] = "other"
    timeline = TimeMap(data)
    with pytest.raises(SyncReferenceError) as caught:
        SyncJobContext.build(
            timeline, (producer(data), producer(data, "other")), config_id="config"
        )
    assert caught.value.code == mismatch + "_mismatch"


def test_requirements_and_producer_mismatch_fail_before_bind():
    data = document()
    timeline = TimeMap(data)
    with pytest.raises(SyncReferenceError):
        SyncJobContext.build(
            timeline,
            (producer(data),),
            config_id="config",
            requirements=ConsumerRequirements(reference_id="wrong"),
        )
    with pytest.raises(ProducerBindingError):
        SyncJobContext.build(timeline, (producer(data, space="unknown"),), config_id="config")
    bad = producer(data)
    bad = ProducerBinding(
        bad.video_id,
        bad.camera_id,
        bad.index_space_id,
        "wrong",
        bad.owner_kind,
        bad.owner_id,
        bad.image_transform_id,
        bad.verification,
    )
    with pytest.raises(ProducerBindingError):
        SyncJobContext.build(timeline, (bad,), config_id="config")


def test_inverse_producer_ordinal_is_absent_for_an_omitted_native_frame():
    data = document()
    ledger = data["videos"]["video"]["ledger"]
    rows = [dict(ledger["frames"][n], ordinal=i) for i, n in enumerate((0, 20, 40, 60, 80))]
    space = validate_translation(
        ledger, rows, source_sha256=ledger["source_sha256"], decoder="foreign"
    )
    ledger["translations"] = [space]
    clock = SyncJobContext.build(
        TimeMap(data), (producer(data, space=space["id"]),), config_id="config"
    ).bind_video("video")
    result = clock.frame_at_time(-1.975)
    assert result.usable and result.frame_address.ordinal == 10 and result.producer_ordinal is None
    assert clock.time_for_frame(1).frame_address.ordinal == 20
    assert clock.time_for_frame(1).producer_ordinal == 1


def test_support_intervals_report_supported_ranges_and_model_gaps():
    data = document()
    clock = SyncJobContext.build(TimeMap(data), (producer(data),), config_id="config").bind_video(
        "video"
    )
    ranges = clock.support_intervals()
    assert [(r.first_frame, r.end_frame, r.usable) for r in ranges] == [
        (0, 20, True),
        (20, 40, True),
        (40, 60, False),
        (60, 80, True),
        (80, 100, True),
    ]
    assert str(ranges[2].reason) == "unsupported_interval"
    assert ranges[3].support_kind == "predicted"
    assert ranges[4].support_kind == "unqualified"
    assert ranges[2].shared_bounds_s is None
    assert_immutable(ranges)


@pytest.fixture
def labelled_session(session_db):
    conn = session_db
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('session','fixture')")
    conn.execute(
        "INSERT INTO captures(id,session_id,capture_number) VALUES ('capture','session',1)"
    )
    conn.execute(
        "INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps,camera_mode_id) VALUES ('video','capture','camera','missing.mp4',0,99,999,'mode')"
    )
    config = import_time_map(conn, "capture", document(), verify_sources=False)
    conn.execute(
        "INSERT INTO pose_observation_sequences(id,shot_id,sync_config_id,time_start_s,time_end_s,pixels_are_undistorted) VALUES ('seq','capture',?,-2,0,0)",
        (config,),
    )
    conn.execute(
        "INSERT INTO capture_persons(id,capture_id,name,created_at) VALUES ('person','capture','actor','fixture')"
    )
    conn.execute("INSERT INTO sequence_persons VALUES ('seq',0,'actor','person','person')")
    blob = struct.pack("<6f", 10, 20, 1, 10, 80, 1)
    for n in (10, 30, 50, 70, 90):
        conn.execute(
            "INSERT INTO pose_observations(sequence_id,camera_instance_id,video_frame,person_id,source,timestamp_s,kp_blob) VALUES ('seq','camera',?,0,'body',12345,?)",
            (n, blob),
        )
    register_observation_space(
        conn,
        "seq",
        "video",
        document()["videos"]["video"]["ledger"]["id"],
        dict(source_sha256="source", validation_method="fixture-native"),
    )
    conn.commit()
    return conn


def test_real_db_reader_loads_one_map_and_reuses_it_without_json(
    labelled_session, monkeypatch, capsys
):
    import posetrak.db.timed_observations as reader

    calls = []
    load = reader.load_time_map

    def counted(*args, **kwargs):
        calls.append(1)
        return load(*args, **kwargs)

    monkeypatch.setattr(reader, "load_time_map", counted)
    job = build_sync_job(labelled_session, "seq")

    def forbidden(*args, **kwargs):
        raise AssertionError("JSON used in typed DB reader")

    monkeypatch.setattr(json, "loads", forbidden)
    monkeypatch.setattr(json, "dumps", forbidden)
    query = ObservationQuery("seq", person_id=0)
    result = read_labelled_observations(labelled_session, query, job, sample_limit=1)
    again = read_labelled_observations(labelled_session, query, job)
    assert len(calls) == 1
    assert [f.producer_ordinal for f in result.frames] == [10, 30, 70, 90]
    assert [f.estimate.time_s for f in result.frames] == pytest.approx(
        [-1.975, -1.925, -1.825, -1.775]
    )
    assert result.report.input_frames == 5 and result.report.kept_frames == 4
    assert [str(c.reason) for c in result.report.counts] == ["unsupported_interval"]
    assert all(c.input_frames == 1 for c in result.report.counts)
    assert len(result.report.estimate_samples) == 1 and not result.report.samples_truncated
    assert again.frames == result.frames
    assert_immutable(result)
    assert not capsys.readouterr().err


def test_mapped_window_and_subject_selector(labelled_session):
    job = build_sync_job(labelled_session, "seq")
    result = read_labelled_observations(
        labelled_session,
        ObservationQuery("seq", subject_id="person", shared_window=(-1.94, -1.90)),
        job,
    )
    assert [f.producer_ordinal for f in result.frames] == [30]
    assert result.report.kept_frames == 1 and result.report.outside_window_frames == 3
    assert sum(c.input_frames for c in result.report.counts) == 1
    with pytest.raises(ValueError):
        ObservationQuery("seq", person_id=0, subject_id="person")
    with pytest.raises(ValueError):
        read_labelled_observations(
            labelled_session, ObservationQuery("seq", person_id=0, sources=("dots",)), job
        )


def test_alternate_config_retimes_before_window_selection_and_preserves_edits(
    labelled_session,
):
    data = document()
    data["videos"]["video"]["models"][0]["offset_s"] += 0.03
    selected = import_time_map(labelled_session, "capture", data, verify_sources=False)
    labelled_session.execute(
        "INSERT INTO pose_observation_edits(id,sequence_id,camera_instance_id,video_frame,kp_blob,kp_mask) "
        "VALUES ('edit','seq','camera',30,?,?)",
        (struct.pack("<6f", 91, 92, 1, 93, 94, 1), b"\x01"),
    )
    before = tuple(
        labelled_session.execute(
            "SELECT id,video_frame,kp_blob,kp_mask FROM pose_observation_edits WHERE sequence_id='seq'"
        ).fetchone()
    )
    job = build_sync_job(labelled_session, "seq", sync_config_id=selected)
    result = read_labelled_observations(
        labelled_session,
        ObservationQuery("seq", person_id=0, shared_window=(-1.90, -1.85)),
        job,
    )
    assert [frame.producer_ordinal for frame in result.frames] == [30]
    assert result.frames[0].estimate.time_s == pytest.approx(-1.895)
    assert labelled_session.execute(
        "SELECT sync_config_id FROM pose_observation_sequences WHERE id='seq'"
    ).fetchone()[0] != selected
    after = tuple(
        labelled_session.execute(
            "SELECT id,video_frame,kp_blob,kp_mask FROM pose_observation_edits WHERE sequence_id='seq'"
        ).fetchone()
    )
    assert after == before


def test_retiming_refuses_config_from_another_capture(labelled_session):
    labelled_session.execute(
        "INSERT INTO captures(id,session_id,capture_number) VALUES ('other','session',2)"
    )
    labelled_session.execute(
        "INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps,camera_mode_id) "
        "VALUES ('other-video','other','camera','other.mp4',0,99,999,'mode')"
    )
    data = document()
    other = import_time_map(
        labelled_session, "other", data, video_assignments={"video": "other-video"},
        verify_sources=False
    )
    with pytest.raises(ProducerBindingError, match="does not belong"):
        build_sync_job(labelled_session, "seq", sync_config_id=other)


def test_retiming_refuses_missing_or_ambiguous_source_frame_binding(labelled_session):
    with pytest.raises(ProducerBindingError, match="Missing verified sequence/video binding"):
        build_sync_job(labelled_session, "seq", video_ids=("missing-video",))
    with pytest.raises(ProducerBindingError, match="Duplicate selected video"):
        build_sync_job(labelled_session, "seq", video_ids=("video", "video"))


def test_query_binding_and_malformed_blob_report(labelled_session):
    job = build_sync_job(labelled_session, "seq")
    with pytest.raises(ProducerBindingError):
        read_labelled_observations(labelled_session, ObservationQuery("wrong", person_id=0), job)
    labelled_session.execute("UPDATE pose_observations SET kp_blob=x'00' WHERE video_frame=30")
    with pytest.raises(ObservationReadError) as caught:
        read_labelled_observations(labelled_session, ObservationQuery("seq", person_id=0), job)
    assert caught.value.report.kept_frames == 1 and caught.value.report.input_frames == 2


def test_all_rejected_frames_return_a_report(labelled_session):
    data = document()
    data["videos"]["video"]["intervals"] = []
    config = import_time_map(labelled_session, "capture", data, verify_sources=False)
    labelled_session.execute(
        "UPDATE pose_observation_sequences SET sync_config_id=? WHERE id='seq'", (config,)
    )
    job = build_sync_job(labelled_session, "seq")
    result = read_labelled_observations(
        labelled_session, ObservationQuery("seq", person_id=0), job, sample_limit=2
    )
    assert result.frames == ()
    assert result.report.input_frames == 5 and result.report.kept_frames == 0
    assert result.report.counts[0].reason.code == ReasonCode.UNSUPPORTED_INTERVAL
    assert result.report.counts[0].input_frames == 5
    assert len(result.report.estimate_samples) == 2 and result.report.samples_truncated


def test_optional_decoder_and_gui_are_not_imported_by_reader(labelled_session):
    import os
    from pathlib import Path
    import subprocess
    import sys

    labelled_session.commit()
    path = labelled_session.execute("PRAGMA database_list").fetchone()[2]
    code = """
import importlib.abc, sqlite3, sys
class Forbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'app','sync_device','PySide6','pandas'}:
            raise AssertionError('Forbidden dependency: '+fullname)
sys.meta_path.insert(0,Forbidden())
from posetrak.db.timed_observations import build_sync_job, read_labelled_observations
from posetrak.sync.job import ObservationQuery
conn=sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True)
job=build_sync_job(conn,'seq')
result=read_labelled_observations(conn,ObservationQuery('seq',person_id=0),job)
assert len(result.frames)==4
conn.close()
assert job.bind_video('video').time_for_frame(10).usable
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    process = subprocess.run(
        [sys.executable, "-c", code, path], text=True, capture_output=True, env=env
    )
    assert process.returncode == 0, process.stdout + process.stderr


def test_job_build_uses_typed_epoch_without_json(monkeypatch):
    from posetrak.sync.values import EmissionEpoch
    data = document()
    data["provenance"] = {"emission_group_id": "group", "run_id": 7, "epoch_shift_s": 0}
    timeline = TimeMap(data)
    binding = producer(data)
    def forbidden(*args, **kwargs):
        raise AssertionError("JSON used during job build")
    monkeypatch.setattr(json, "loads", forbidden)
    monkeypatch.setattr(json, "dumps", forbidden)
    job = SyncJobContext.build(timeline, (binding,), config_id="config")
    assert job.epoch == EmissionEpoch("group", 7, 0.0, None)
    assert timeline.videos["video"].models[0].reference.epoch == job.epoch


def test_epoch_shift_integer_and_float_are_same_epoch():
    data = document()
    data["videos"]["other"] = deepcopy(data["videos"]["video"])
    data["videos"]["other"]["camera_id"] = "other-camera"
    data["videos"]["video"]["models"][0]["epoch_shift_s"] = 0
    data["videos"]["other"]["models"][0]["epoch_shift_s"] = 0.0
    SyncJobContext.build(TimeMap(data), (producer(data), producer(data, "other")), config_id="config")
