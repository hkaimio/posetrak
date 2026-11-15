# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Configuration membership is explicit for chaptered cameras, file-local otherwise."""
from copy import deepcopy
import pytest

from posetrak.db.recording_policy import import_recording_policy
from posetrak.db.recording_boundaries import BoundaryRepository
from posetrak.db.recordings import RecordingRepository
from posetrak.db.sync_repository import SyncConfigRepository, UnsupportedSyncFormat
from posetrak.sync.recording import make_recording, digest, RecordingError
from .test_recordings import chapter,seed
from .chapter_boundary_fixture import evidence
from .test_sync_job import producer


@pytest.fixture
def selected(session_db):
    chapters=(chapter(0),chapter(1))
    seed(session_db,chapters)
    session_db.execute("INSERT INTO camera_models(id,manufacturer,model_name) VALUES ('model','fixture','fixture')")
    session_db.execute("INSERT INTO camera_modes(id,camera_model_id,width_px,height_px,nominal_fps) VALUES ('view','model',320,240,25)")
    session_db.execute("UPDATE capture_videos SET camera_mode_id='view'")
    recording=RecordingRepository(session_db).put(make_recording('c','camera',chapters))
    wire=evidence(recording)
    wire['left_endpoint']['interval_s']=[.119999,.120001]
    wire['right_endpoint']['interval_s']=[.159999,.160001]
    proof=BoundaryRepository(session_db).put(recording,wire,expected_sha256=digest(wire),expected_profile='fixture-cadence-v1',expected_verifier='fixture-verifier-v1')
    data=dict(schema='posetrak.time-map.v1',required_capabilities=['frame-ledger-v1','support-intervals-v1','spatial-reference-v1'],
        policy=dict(id='qualified',allow_interpolation=False,allow_extrapolation=False),videos={})
    for n,c in enumerate(chapters):
        data['videos'][c.source_video_id]=dict(camera_id='camera',mode_id=None,source_sha256=c.ledger.source_sha256,ledger=c.ledger.to_dict(),
            models=[dict(id='clock',pts_segment=0,rate=1.,offset_s=n*.16,source_kind='manual',
                reference=dict(id='fixture-reference',kind='integration_center',location=[0.,0.],epoch_id='fixture-epoch'),
                uncertainty=dict(covariance=None,systematic_status='unknown'))],
            intervals=[dict(first_frame=0,end_frame=4,model_id='clock',support='observed-supported',evidence='manual_anchor')])
    return recording,proof,data


def test_recording_format_is_explicit_and_capability_gated(session_db,selected):
    recording,proof,data=selected
    policy=import_recording_policy(session_db,'c',data,(recording,),{recording.id:(proof.id,)},verify_sources=False)
    repository=SyncConfigRepository(session_db)
    with pytest.raises(RecordingError) as caught:repository.load(policy.config_id)
    assert caught.value.code=='unsupported_capability'
    assert repository.load_recording(policy.config_id)==policy
    with pytest.raises(UnsupportedSyncFormat):repository.load_policy(policy.config_id)
    with pytest.raises(UnsupportedSyncFormat):repository.load_legacy(policy.config_id,consumer='legacy image decoder')
    with pytest.raises(Exception,match='explicit recording binding'):policy.clock()
    children=tuple(producer(data,c.source_video_id) for c in recording.chapters)
    clock=policy.bind_recording(recording.id,children)
    assert clock.time_for_frame(clock.index.address(4)).time_s==.16


def test_single_file_camera_keeps_its_explicit_file_route(session_db,selected):
    recording,proof,data=selected
    single=chapter(2)
    session_db.execute("INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,sha256,actual_fps) VALUES ('v2','c','other-camera','absent',0,3,?,25)",(single.ledger.source_sha256,))
    value=deepcopy(data['videos']['v0'])
    value.update(camera_id='other-camera',ledger=single.ledger.to_dict(),source_sha256=single.ledger.source_sha256)
    data['videos']['v2']=value
    policy=import_recording_policy(session_db,'c',data,(recording,),{recording.id:(proof.id,)},verify_sources=False)
    assert policy.file_video_ids==('v2',)
    assert len(policy.selections)==1
    assert policy.selections[0].index.recording.camera_instance_id=='camera'


def test_missing_edge_selection_rolls_back_new_config(session_db,selected):
    recording,proof,data=selected
    count=session_db.execute('SELECT count(*) FROM sync_configs').fetchone()[0]
    with pytest.raises(RecordingError,match='Complete proof'):
        import_recording_policy(session_db,'c',data,(recording,),{recording.id:()},verify_sources=False)
    assert session_db.execute('SELECT count(*) FROM sync_configs').fetchone()[0]==count


@pytest.mark.parametrize('change', ['endpoint','reference','epoch'])
def test_contradictory_child_clock_does_not_inherit_supported_proof(session_db,selected,change):
    recording,proof,data=selected
    model=data['videos']['v1']['models'][0]
    if change=='endpoint':model['offset_s']+=.04
    elif change=='reference':model['reference']['id']='different-reference'
    else:model['reference']['epoch_id']='different-epoch'
    with pytest.raises(RecordingError):
        import_recording_policy(session_db,'c',data,(recording,),{recording.id:(proof.id,)},verify_sources=False)
    assert session_db.execute('SELECT count(*) FROM sync_configs').fetchone()[0]==0
