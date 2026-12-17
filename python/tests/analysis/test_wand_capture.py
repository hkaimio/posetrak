# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Capture transaction, real process failure and source authentication checks."""
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import os
import av
import numpy as np
import pytest
from posetrak.analysis import wand_capture as runner


@pytest.fixture
def capture(tmp_path):
    pytest.importorskip('sync_device.wand_decoder')
    camera=dict(id='fixture',width=160,height=160,coordinates='native-distorted-pixels',K=[[200,0,80],[0,200,80],[0,0,1]],distortion=[0]*5,provenance='fixture',readout_ms=None)
    target=dict(schema='sync-device.wand-target.v1',id='fixture',dictionary='DICT_4X4_1000',waveform='ring12-prbs17-32ms',markers=[dict(id=51,corners=[[-.07,.07,0],[.07,.07,0],[.07,-.07,0],[-.07,-.07,0]])],banks=[dict(id=1,marker_id=51,points=[[i*.01,-.1,0] for i in range(14)])],provenance='fixture')
    videos=[];sources={}
    for i in range(3):
        path=tmp_path/f'camera{i}.mkv'
        with av.open(str(path),'w') as container:
            stream=container.add_stream('ffv1',rate=30);stream.width=stream.height=160;stream.pix_fmt='bgr0'
            for n in range(12):
                frame=av.VideoFrame.from_ndarray(np.zeros((160,160,3),np.uint8),format='bgr24');frame.pts=n;frame.time_base=Fraction(1,30)
                for packet in stream.encode(frame):container.mux(packet)
            for packet in stream.encode():container.mux(packet)
        vid=f'v{i}';cam=f'c{i}'
        videos.append(dict(video_id=vid,camera_id=cam,chapter_index=0,path=str(path),camera_model=camera))
        sources[vid]=dict(sha256=runner.source_hash(path),camera_id=cam,chapter_index=0,camera_model=camera,mode_id='fixture',mode=dict(width=160,height=160,fps=30))
    request=dict(schema='sync-device.wand-decode-request.v1',emission_group_id='fixture',run_id=None,target=target,videos=videos)
    return request,sources,tmp_path/'published'


def run(capture,**kwargs):
    q,s,p=capture
    workers=min(3,os.process_cpu_count() or 1)
    return runner.analyze_reusable_wand_capture(q,sources=s,output=p,capture_id='fixture',workers=workers,resource_cap=workers,**kwargs)


def test_all_cameras_publish_atomically_and_cache_replays(capture):
    q,s,p=capture
    observed=[]
    candidate=run(capture,progress=lambda e:observed.append(p.exists()),cache=p.parent/'cache')
    assert observed and not any(observed)
    assert not candidate['selectable'] and candidate['admission']=='diagnostic_only'
    assert json.loads((p/'candidate.json').read_text())==candidate
    result=json.loads((p/'result.json').read_text())
    assert len(result['videos'])==3 and all(v['status']=='not_found' for v in result['videos'])
    assert all(v['file_metrics']['passes']==1 for v in result['videos'])
    warm=run((q,s,p.parent/'warm'),cache=p.parent/'cache')
    warmed=json.loads((p.parent/'warm/result.json').read_text())
    assert all(v['file_metrics']['marker_detections']==0 for v in warmed['videos'])
    # Runtime and cache provenance may differ, but their ledger identities do not.
    for vid in candidate['time_map']['videos']:
        assert candidate['time_map']['videos'][vid]['ledger']==warm['time_map']['videos'][vid]['ledger']
    with pytest.raises(FileExistsError):run(capture)


def assert_unpublished(output):
    assert not output.exists()
    for partial in output.parent.glob('.'+output.name+'-partial-*'):
        assert not (partial/'result.json').exists() and not (partial/'candidate.json').exists()


def test_real_worker_failure_stops_siblings_and_publishes_nothing(capture):
    q,s,p=capture
    path=Path(q['videos'][0]['path']);path.write_bytes(b'not a video');s['v0']['sha256']=runner.source_hash(path)
    with pytest.raises(RuntimeError,match='Wand worker'):run(capture)
    assert_unpublished(p)
    import multiprocessing
    assert not multiprocessing.active_children()


def test_live_cancellation_closes_siblings_without_publication(capture):
    q,s,p=capture;seen=[]
    with pytest.raises(InterruptedError):run(capture,cancelled=lambda:bool(seen),progress=lambda e:seen.append(e))
    assert_unpublished(p)
    import multiprocessing
    assert not multiprocessing.active_children()


def test_source_change_during_pass_is_rejected(capture):
    q,s,p=capture;path=Path(q['videos'][0]['path'])
    def frames(video):
        yield 1
        path.write_bytes(b'changed')
    guarded=runner.AuthenticatedFrames(frames,path,s['v0']['sha256'],lambda:False)
    with pytest.raises(ValueError,match='source changed'):list(guarded(None))
    assert_unpublished(p)


def test_mutation_after_workers_cannot_publish(capture,monkeypatch):
    q,s,p=capture
    original=runner._run_workers
    def mutate(*args):
        outcomes=original(*args);Path(q['videos'][0]['path']).write_bytes(b'changed');return outcomes
    monkeypatch.setattr(runner,'_run_workers',mutate)
    with pytest.raises(ValueError,match='source changed'):run(capture)
    assert_unpublished(p)


@pytest.mark.parametrize('case',['source','resource','camera','duplicate'])
def test_invalid_host_bindings_fail_before_run_creation(capture,case):
    q,s,p=capture
    if case=='source':s['v0']['sha256']='0'*64
    elif case=='camera':s['v0']['camera_id']='other'
    elif case=='duplicate':q['videos'][1]['path']=q['videos'][0]['path']
    else:
        with pytest.raises(ValueError):runner.analyze_reusable_wand_capture(q,sources=s,output=p,capture_id='fixture',workers=3,resource_cap=2)
        assert_unpublished(p);return
    with pytest.raises(ValueError):run(capture)
    assert_unpublished(p)


def moving_coded_video(path):
    """A lossless 18 s file of a moving coded wand; returns its target and camera."""
    import cv2
    from sync_device.row_clock import response
    from sync_device.sequence import bits,PERIOD
    from sync_device.wand_models import WandTarget,CameraModel
    marker=cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000),51,42)
    waveform=bits()
    with av.open(str(path),'w') as container:
        stream=container.add_stream('ffv1',rate=60);stream.width=240;stream.height=160;stream.pix_fmt='bgr0'
        for n in range(1080):
            t=n/60;device=t*1000+4123.;image=np.full((160,240,3),20,np.uint8)
            image[41:99,91:149]=255;image[49:91,99:141]=marker[:,:,None]
            levels=np.r_[response(np.array([[device]]),np.zeros((1,12)),5,0,.6)[0]*.92,
                int(waveform[int(np.floor(device/32))%PERIOD])*.35,(1-int(waveform[int(np.floor(device/32))%PERIOD]))*.35]
            for x,level in zip(np.linspace(61.5,178.5,14),levels):cv2.circle(image,(int(round(x)),103),3,(int(20+235*level),)*3,-1)
            image=cv2.warpAffine(image,np.float32([[1,0,round(5*np.sin(t))],[0,1,round(3*np.cos(t))]]),(240,160),borderValue=(20,20,20))
            frame=av.VideoFrame.from_ndarray(image,format='bgr24');frame.pts=n;frame.time_base=Fraction(1,60)
            for packet in stream.encode(frame):container.mux(packet)
        for packet in stream.encode():container.mux(packet)
    target=WandTarget.from_dict(dict(schema='sync-device.wand-target.v1',id='moving',dictionary='DICT_4X4_1000',waveform='ring12-prbs17-32ms',
        markers=[dict(id=51,corners=[[-.07,.07,0],[.07,.07,0],[.07,-.07,0],[-.07,-.07,0]])],
        banks=[dict(id=1,marker_id=51,points=np.c_[np.linspace(-.195,.195,14),np.full(14,-.11),np.zeros(14)].tolist())]))
    camera=CameraModel.from_dict(dict(id='fixture',width=240,height=160,K=[[300,0,120],[0,300,70],[0,0,1]],distortion=[0]*5,coordinates='native-distorted-pixels',readout_ms=0))
    return target,camera


def test_moving_coded_lossless_file_and_injected_paths_agree(tmp_path):
    """The fixture must actually decode a fine clock, not only return not_found."""
    api=pytest.importorskip('sync_device.analysis_contract')
    from sync_device.wand_models import VideoSpec,DecodeOptions
    from sync_device.wand_decode import FileFrames,FileMarkers
    from sync_device.wand_decoder import analyze_video
    from posetrak.analysis.reusable_wand import NativeWandFrames,NativeWandMarkers,analyze_reusable_wand_video
    from posetrak.analysis.decoder_configuration import DecoderConfiguration
    from posetrak.analysis.native_video import VideoFrames
    path=tmp_path/'moving.mkv'
    target,camera=moving_coded_video(path)
    sha=runner.source_hash(path);spec=VideoSpec('v','camera',sha,camera);options=DecodeOptions(training_windows=1,validation_windows=1)
    cli_markers=FileMarkers(target.dictionary)
    baseline=analyze_video(spec,target,FileFrames({'v':path},1),cli_markers,options=options,detector_fingerprint=cli_markers.fingerprint)
    config=DecoderConfiguration('FRAME',1,1,2)
    video=dict(video_id='v',camera_id='camera',source_sha256=sha,camera_model=camera.to_dict())
    markers=NativeWandMarkers(target.dictionary,'v',sha)
    host=analyze_reusable_wand_video(video,target.to_dict(),NativeWandFrames({'v':path},decoder_config=config),markers,options=options.to_dict())
    # Inject borrowed native packets through the same host translation boundary.
    source=NativeWandFrames({},native_frames=lambda _:VideoFrames(path,'v',decoder_config=config),decoder_config=config)
    injected=analyze_reusable_wand_video(video,target.to_dict(),source,NativeWandMarkers(target.dictionary,'v',sha),options=options.to_dict())
    assert baseline.result['status']==host.result['status']==injected.result['status']=='fine_decoded'
    for other in [host,injected]:
        assert other.native_index==baseline.native_index
        for mapping in ['traces','evidence']:
            a=getattr(baseline,mapping);b=getattr(other,mapping)
            assert a.keys()==b.keys() and all(np.array_equal(a[k],b[k],equal_nan=True) for k in a)
        a=deepcopy(baseline.result);b=deepcopy(other.result);a.pop('timings');b.pop('timings');assert a==b


def test_early_close_authenticates_mutation_and_closes_source(capture):
    q,s,p=capture;path=Path(q['videos'][0]['path']);closed=[]
    def frames(video):
        try:
            yield 1
            yield 2
        finally:
            closed.append(True);path.write_bytes(b'changed on close')
    iterator=iter(runner.AuthenticatedFrames(frames,path,s['v0']['sha256'],lambda:False)(None))
    assert next(iterator)==1
    with pytest.raises(ValueError,match='source changed'):iterator.close()
    assert closed==[True]


def test_the_scan_leaves_the_frame_index_of_each_file_for_the_session(capture, tmp_path):
    from posetrak.analysis import video_index
    from posetrak.db import video_indexes
    from posetrak.db.db import create_session
    q,s,p=capture
    conn=create_session(tmp_path/'session.db')
    conn.execute('PRAGMA foreign_keys = OFF')
    for v in q['videos']:
        conn.execute("INSERT INTO capture_videos (id,shot_id,camera_instance_id,file_path,"
            "first_video_frame,last_video_frame,actual_fps,sha256) VALUES (?,?,?,?,0,11,30,NULL)",
            (v['video_id'],'capture','camera',v['path']))
    conn.commit()
    provider=video_index.SessionIndexProvider(conn)
    recordings=[provider.record(v['video_id'],Path(v['path'])) for v in q['videos']]
    indexes=tmp_path/'indexes';indexes.mkdir()
    run(capture,frame_index_dir=indexes)
    for i,v in enumerate(q['videos']):
        assert video_index.publish_pass(recordings[i],indexes/f'video-{i:03}.npz',v['video_id'],
                                        s[v['video_id']]['sha256'])==''
        assert video_indexes.load_index(conn,v['video_id']).index==video_index.build_index(Path(v['path'])).index
    assert not list((p/'video-000').glob('*frame*'))  # the bundle holds no index file
