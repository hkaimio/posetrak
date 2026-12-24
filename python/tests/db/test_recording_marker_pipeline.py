# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Raw chapter-local producers, camera-wide finalisation and guarded admission."""
import sqlite3
import pytest

from posetrak.analysis.native_source import NativeSourceError
from posetrak.analysis.decoder_configuration import DecoderConfiguration
from posetrak.calibration.fiducial_markers import ArucoDetector
from posetrak.db.detection_producers import prepare_recording_marker_job
from posetrak.db.recording_policy import RecordingBindingRepository
from posetrak.detection.policy_markers import run_native_markers, MarkerRunSettings
from posetrak.detection.marker_pipeline import MarkerDetectionPipeline
from posetrak.sync.job import ProducerBindingError
from posetrak.sync.recording import RecordingError
from app.pose.finalise import finalise_object_to_db
from .recording_marker_fixture import seed_recording_session


def run(conn,f,*,end=2.39,step=5,cap=None):
    job=prepare_recording_marker_job(conn,'capture',f.config_id)
    settings=MarkerRunSettings(('10','11','12'),'DICT_4X4_1000',0,end,step,None,None,f.object_id,'body')
    done=[]
    result=run_native_markers(conn,job,ArucoDetector(dictionary='DICT_4X4_1000'),settings,
        decoder_config=DecoderConfiguration.for_machine(resource_cap=cap),camera_done=lambda n,total:done.append((n,total)))
    assert done==[(1,3),(2,3),(3,3)]
    return result,job


@pytest.mark.parametrize('mixed',[False,True])
def test_encoded_producer_and_finaliser_keep_distinct_index_spaces(tmp_path,mixed):
    f=seed_recording_session(tmp_path,mixed=mixed)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory=sqlite3.Row
        public = MarkerDetectionPipeline(conn,'capture',f.config_id,0,2.39,
            marker_ids=['10','11','12'],dictionary='DICT_4X4_1000',
            capture_object_id=f.object_id,marker_body_definition_id='body')
        assert public._policy_job.policy.config_id == f.config_id
        assert conn.execute('SELECT count(*) FROM detection_runs').fetchone()[0]==0
        result,job=run(conn,f)
        assert result.status=='complete' and result.frames==36
        assert result.cameras==('camera0','camera1','camera2')
        assert conn.execute('SELECT count(*) FROM detection_recording_spaces').fetchone()[0]==(2 if mixed else 3)
        right=[r[0] for r in conn.execute("SELECT video_frame FROM detection_keypoints WHERE shot_video_id='video0-right' ORDER BY video_frame")]
        assert right==[3,8,13,18,23]
        seq=finalise_object_to_db(conn,result.run_id)
        assert conn.execute('SELECT count(*) FROM sync_recording_spaces WHERE sequence_id=?',(seq,)).fetchone()[0]==(2 if mixed else 3)
        for camera in range(3):
            rows=conn.execute('SELECT video_frame,timestamp_s FROM pose_observations WHERE sequence_id=? AND camera_instance_id=? ORDER BY video_frame',(seq,f'camera{camera}')).fetchall()
            assert [r[0] for r in rows]==list(range(0,60,5))
            assert [r[1] for r in rows]==pytest.approx([n*.04 for n in range(0,60,5)])
        conn.commit()


def test_videos_side_by_side_detect_the_same_rows_as_one_at_a_time(tmp_path):
    f=seed_recording_session(tmp_path)
    rows=[]
    for cap in (1,8):  # a cap under four threads a video runs one video at a time
        with sqlite3.connect(f.path) as conn:
            result,_=run(conn,f,cap=cap)
            rows.append(conn.execute('SELECT shot_video_id,video_frame,track_id,region_type,keypoints FROM detection_keypoints '
                'WHERE detection_run_id=? ORDER BY shot_video_id,video_frame,track_id',(result.run_id,)).fetchall())
    assert rows[0] and rows[0]==rows[1]


def test_unsupported_bridge_refuses_before_any_run_but_component_window_works(tmp_path):
    f=seed_recording_session(tmp_path,supported=False)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory=sqlite3.Row
        with pytest.raises(RecordingError) as caught:run(conn,f)
        assert caught.value.code=='unsupported_boundary'
        assert conn.execute('SELECT count(*) FROM detection_runs').fetchone()[0]==0
        result,job=run(conn,f,end=.8)
        seq=finalise_object_to_db(conn,result.run_id)
        assert conn.execute('SELECT max(video_frame) FROM pose_observations WHERE sequence_id=?',(seq,)).fetchone()[0]==15


@pytest.mark.parametrize('missing',['parent','child'])
def test_missing_producer_binding_prevents_partial_finalisation(tmp_path,missing):
    f=seed_recording_session(tmp_path)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory=sqlite3.Row
        result,job=run(conn,f)
        if missing=='parent':
            conn.execute('DROP TRIGGER immutable_detection_recording_spaces_delete')
            conn.execute('DELETE FROM detection_recording_spaces WHERE recording_id=?',(f.recordings[0].id,))
        else:
            conn.execute("DELETE FROM detection_video_spaces WHERE shot_video_id='video0-right'")
        conn.commit()
        with pytest.raises((RecordingError,ProducerBindingError)):
            finalise_object_to_db(conn,result.run_id)
        assert conn.execute('SELECT count(*) FROM pose_observation_sequences').fetchone()[0]==0
        assert conn.execute('SELECT count(*) FROM pose_observations').fetchone()[0]==0
        assert conn.execute('SELECT count(*) FROM sync_recording_spaces').fetchone()[0]==0


@pytest.mark.parametrize('mixed',[False,True])
def test_native_reader_uses_recording_parents_without_media(tmp_path,mixed):
    from .test_native_marker_pipeline import reader
    from posetrak.db.timed_observations import build_sync_job
    f=seed_recording_session(tmp_path,mixed=mixed)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory=sqlite3.Row
        result,job=run(conn,f)
        seq=finalise_object_to_db(conn,result.run_id)
        typed=build_sync_job(conn,seq)
        assert len(typed.recording_clocks)==(2 if mixed else 3)
        native=typed.clock_for_camera('camera0').time_for_frame(
            typed.clock_for_camera('camera0').index.address(35))
        assert native.native.frame_address.ordinal==3 and native.address.ordinal==35
        conn.commit()
    hidden=[]
    try:
        for media in f.media:
            path=media.path
            original=path.rename(path.with_suffix('.hidden'))
            hidden.append((path,original))
        output=reader(f,seq)
        assert output['input_frames']==36 and output['kept_frames']==36
        assert sorted({r['frame'] for r in output['observations']})==list(range(0,60,5))
        assert all(r['time']==pytest.approx(r['frame']*.04) for r in output['observations'])
    finally:
        for path,hidden_path in hidden:hidden_path.rename(path)


@pytest.mark.parametrize('missing',['sequence-parent','detection-parent','child'])
def test_native_reader_refuses_incomplete_persisted_ownership(tmp_path,missing):
    import os,subprocess
    from posetrak.db.timed_observations import build_sync_job
    f=seed_recording_session(tmp_path)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory=sqlite3.Row
        result,job=run(conn,f)
        seq=finalise_object_to_db(conn,result.run_id)
        if missing=='child':
            conn.execute("DELETE FROM sync_observation_spaces WHERE shot_video_id='video0-right'")
        else:
            table='sync_recording_spaces' if missing=='sequence-parent' else 'detection_recording_spaces'
            conn.execute(f'DROP TRIGGER immutable_{table}_delete')
            conn.execute(f'DELETE FROM {table} WHERE recording_id=?',(f.recordings[0].id,))
        conn.commit()
        with pytest.raises((RecordingError,ProducerBindingError)):
            build_sync_job(conn,seq)
    output=subprocess.run([os.environ['POSETRAK_MARKER_READER'],str(f.path),seq,f.config_id],
                           capture_output=True,text=True,timeout=60)
    assert output.returncode==1
    assert 'producer' in output.stderr or 'parent' in output.stderr


def test_native_reader_refuses_window_extended_across_unsupported_edge(tmp_path):
    import os,subprocess
    from posetrak.db.timed_observations import build_sync_job
    f=seed_recording_session(tmp_path,supported=False)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory=sqlite3.Row
        result,job=run(conn,f,end=.8)
        seq=finalise_object_to_db(conn,result.run_id)
        conn.execute('UPDATE pose_observation_sequences SET time_end_s=2.39 WHERE id=?',(seq,))
        conn.commit()
        with pytest.raises(RecordingError) as caught:build_sync_job(conn,seq)
        assert caught.value.code=='unsupported_boundary'
    output=subprocess.run([os.environ['POSETRAK_MARKER_READER'],str(f.path),seq,f.config_id],
                           capture_output=True,text=True,timeout=60)
    assert output.returncode==1 and 'unsupported' in output.stderr.lower()



def test_public_marker_pipeline_refuses_unsupported_bridge_before_native_scan(tmp_path,monkeypatch):
    from posetrak.analysis.native_source import NativeSource
    f=seed_recording_session(tmp_path,supported=False)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory=sqlite3.Row
        pipeline=MarkerDetectionPipeline(conn,'capture',f.config_id,0,2.39,
            marker_ids=['10','11','12'],dictionary='DICT_4X4_1000',
            capture_object_id=f.object_id,marker_body_definition_id='body')
        def unexpected_scan(*args,**kwargs):
            pytest.fail('Unsupported recording window reached media decoding')
        monkeypatch.setattr(NativeSource,'scan',unexpected_scan)
        with pytest.raises(RecordingError) as caught:pipeline.run()
        assert caught.value.code=='unsupported_boundary'
        assert conn.execute('SELECT count(*) FROM detection_runs').fetchone()[0]==0


def test_marker_runs_with_a_listed_decoded_or_stored_frame_list_detect_the_same(tmp_path, monkeypatch):
    def refused(*args, **kwargs):
        raise NativeSourceError('no list', 'frame_mismatch')

    f=seed_recording_session(tmp_path)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory=sqlite3.Row
        said=set()
        def detect():
            texts=[]
            public=MarkerDetectionPipeline(conn,'capture',f.config_id,0,2.39,marker_ids=['10','11','12'],
                dictionary='DICT_4X4_1000',capture_object_id=f.object_id,marker_body_definition_id='body')
            run_id=public.run(on_prepare=lambda camera,text:texts.append(text)).detection_run_id
            said.clear()
            said.update(text.rpartition(': ')[2] for text in texts)
            return [tuple(r) for r in conn.execute('SELECT shot_video_id,video_frame,keypoints '
                'FROM detection_keypoints WHERE detection_run_id=? ORDER BY 1,2',(run_id,))]
        first=detect()
        assert 'frame list read' in said and 'checking video' not in said
        with monkeypatch.context() as patch:
            patch.setattr('posetrak.analysis.native_source.packet_index',refused)
            assert detect()==first!=[]
            assert 'checking video' in said and 'using stored frame list' not in said
        assert detect()==first
        assert 'using stored frame list' in said
        assert not {'checking video','frame list read'} & said


def test_dots_are_refused_for_a_camera_with_several_files(tmp_path):
    f=seed_recording_session(tmp_path)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory=sqlite3.Row
        with pytest.raises(ValueError,match='one video file per camera'):
            MarkerDetectionPipeline(conn,'capture',f.config_id,0,2.39,detect_coded=False,
                                    detect_dots_for_cameras={'camera0'})
        assert conn.execute('SELECT count(*) FROM detection_runs').fetchone()[0]==0
