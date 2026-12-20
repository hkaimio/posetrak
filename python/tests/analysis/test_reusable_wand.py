# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Per-video reusable adapter identities, coverage and cache refusal."""
from fractions import Fraction
import json
from types import SimpleNamespace
import av
import cv2
import numpy as np
import pytest

from posetrak.analysis.decoder_configuration import DecoderConfiguration
from posetrak.analysis.native_video import VideoFrames
from posetrak.analysis.reusable_wand import NativeWandFrames, NativeWandMarkers, analyze_reusable_wand_video


@pytest.fixture
def api():
    return pytest.importorskip("sync_device.analysis_contract")


class Image:
    def __init__(self):
        self.array = np.full((160,160,3),255,np.uint8)
        q = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000),51,100)
        self.array[30:130,30:130] = q[:,:,None]
    def bgr(self, region=None):
        if region is None:return self.array
        x,y,w,h = region
        return self.array[y:y+h,x:x+w]


def packet(api, ordinal=0):
    return api.FrameInput(api.FrameReference("v",ordinal,1000+ordinal*100,Fraction(1,1000),160,160,"bgr24"),Image())


def provider(**kwargs):
    return NativeWandMarkers("DICT_4X4_1000","v","a"*64,**kwargs)


def test_full_and_roi_coverages_and_no_redundant_detection(api):
    frame = packet(api);full = provider();regional = provider()
    a = full(frame);b = regional.for_region(frame,(20,20,120,120))
    assert a.region is None and b.region == (20,20,120,120)
    assert len(a.observations)==len(b.observations)==1
    assert np.allclose(a.observations[0].corners,b.observations[0].corners)
    assert full.for_region(frame,(20,20,120,120)) is a and full.calls==1
    regional(frame)
    assert regional.calls==2
    with pytest.raises(ValueError,match="outside"):
        full.for_region(frame,(-2,0,20,20))


def test_source_qualified_cache_roundtrip_and_old_cache_refusal(api,tmp_path):
    p=provider();frame=packet(api);batch=p.for_region(frame,(20,20,120,120));path=tmp_path/'cache.json';p.save(path)
    q=provider();q.load(path)
    assert q.for_region(frame,(20,20,120,120))==batch and q.calls==0
    with pytest.raises(ValueError,match="provenance"):
        NativeWandMarkers("DICT_4X4_1000","v","b"*64).load(path)
    value=json.loads(path.read_text());value['schema']='posetrak.native-aruco-observations.v1';path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match="provenance"):q.load(path)
    assert q.calls==0 and len(q.cache)==1


@pytest.mark.parametrize("case",["duplicate","roi","coordinate","oversize"])
def test_malformed_cache_refused_without_replacing_existing(api,tmp_path,case):
    p=provider();frame=packet(api);p.for_region(frame,(20,20,120,120));path=tmp_path/'cache.json';p.save(path)
    value=json.loads(path.read_text())
    if case=='duplicate':value['entries'].append(value['entries'][0])
    elif case=='roi':value['entries'][0]['region']=[0,0,10,10]
    elif case=='coordinate':value['entries'][0]['markers'][0]['corners'][0]=[-1,0]
    else:value['padding']='x'*(p.max_bytes+1)
    path.write_text(json.dumps(value))
    before=list(p.cache)
    with pytest.raises(ValueError):p.load(path)
    assert list(p.cache)==before


def test_cache_entry_and_byte_caps(api):
    p=provider(cache_size=2,max_bytes=1500)
    for i in range(8):p(packet(api,i))
    assert len(p.cache)<=2 and p.cache_bytes<=1500 and p.calls==8
    p(packet(api,0));assert p.calls==9


def test_duplicate_marker_ids_reach_consumer(api):
    frame=packet(api);frame.image.array[:]=255
    marker=cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000),51,40)
    frame.image.array[60:100,10:50]=marker[:,:,None];frame.image.array[60:100,105:145]=marker[:,:,None]
    batch=provider()(frame)
    assert [m.marker_id for m in batch.observations]==[51,51]


def test_borrowed_images_close_source_on_cancel_or_early_close(api):
    closed=[];frames=[packet(api,i) for i in range(3)]
    def native(video):
        try:
            for f in frames:yield SimpleNamespace(reference=f.reference,image=f.image)
        finally:closed.append(True)
    config=DecoderConfiguration("FRAME",1,1,2)
    source=NativeWandFrames({},native_frames=native,decoder_config=config)
    iterator=iter(source(SimpleNamespace(video_id='v')));f=next(iterator)
    assert f.image is frames[0].image
    iterator.close();assert closed==[True]
    source.cancelled=lambda:True
    with pytest.raises(InterruptedError):list(source(SimpleNamespace(video_id='v')))
    assert closed==[True,True]


def test_missing_decoder_is_actionable(monkeypatch):
    import posetrak.analysis.reusable_wand as module
    def missing(name):raise ImportError(name)
    monkeypatch.setattr(module.importlib,'import_module',missing)
    with pytest.raises(RuntimeError,match='Install a compatible sync-device'):module._decoder_api()


def test_lossless_native_index_and_scientific_not_found_equivalence(api,tmp_path):
    from sync_device.wand_decode import FileFrames,FileMarkers
    from sync_device.wand_decoder import analyze_video
    from sync_device.wand_models import VideoSpec,CameraModel,WandTarget
    path=tmp_path/'native.mkv'
    with av.open(str(path),'w') as container:
        stream=container.add_stream('ffv1',rate=30);stream.width=stream.height=160;stream.pix_fmt='bgr0'
        for n in range(12):
            frame=av.VideoFrame.from_ndarray(Image().array,format='bgr24');frame.pts=n;frame.time_base=Fraction(1,30)
            for p in stream.encode(frame):container.mux(p)
        for p in stream.encode():container.mux(p)
    camera=dict(id='fixture',width=160,height=160,coordinates='native-distorted-pixels',K=[[200,0,80],[0,200,80],[0,0,1]],distortion=[0]*5,provenance='fixture',readout_ms=None)
    target=dict(schema='sync-device.wand-target.v1',id='fixture',dictionary='DICT_4X4_1000',waveform='ring12-prbs17-32ms',markers=[dict(id=51,corners=[[-.07,.07,0],[.07,.07,0],[.07,-.07,0],[-.07,-.07,0]])],banks=[dict(id=1,marker_id=51,points=[[i*.01,-.1,0] for i in range(14)])],provenance='fixture')
    video=dict(video_id='v',camera_id='c',source_sha256='a'*64,camera_model=camera)
    frames=NativeWandFrames({'v':path},decoder_config=DecoderConfiguration('FRAME',1,1,2));markers=provider()
    host=analyze_reusable_wand_video(video,target,frames,markers)
    cli_markers=FileMarkers(target['dictionary'])
    cli=analyze_video(VideoSpec('v','c','a'*64,CameraModel.from_dict(camera)),WandTarget.from_dict(target),FileFrames({'v':path},1),cli_markers,detector_fingerprint=cli_markers.fingerprint)
    assert host.native_index==cli.native_index and len(host.native_index)==12
    assert host.result['status']==cli.result['status']=='not_found'
    assert host.result['frame_index_fingerprint']==cli.result['frame_index_fingerprint']
    assert frames.metrics['passes']==1 and frames.metrics['decoded']==12
    for result in [host.result,cli.result]:result.pop('timings')
    assert host.result==cli.result



def test_incompatible_decoder_version_is_actionable(monkeypatch):
    import posetrak.analysis.reusable_wand as module
    monkeypatch.setattr(module.importlib, 'import_module', lambda name: SimpleNamespace(ALGORITHM='unsupported'))
    with pytest.raises(RuntimeError, match='Install a compatible sync-device'):
        module._decoder_api()


@pytest.mark.parametrize("case", ["hash", "video", "dictionary"])
def test_provider_is_bound_to_analyzed_source_and_dictionary(api, case):
    markers = provider()
    video = dict(video_id='v', source_sha256='a'*64)
    target = dict(dictionary='DICT_4X4_1000')
    if case == 'hash': video['source_sha256'] = 'b'*64
    elif case == 'video': video['video_id'] = 'other'
    else: target['dictionary'] = 'DICT_5X5_1000'
    def unopened(video): raise AssertionError('Source must not be opened')
    with pytest.raises(ValueError, match='Marker provider source/dictionary'):
        analyze_reusable_wand_video(video, target, unopened, markers)


def test_decoder_identity_follows_the_decoder_package_code(tmp_path):
    from posetrak.analysis.reusable_wand import decoder_identity

    package = tmp_path / "sync_device"
    package.mkdir()
    (package / "wand_decoder.py").write_text("ALGORITHM = 'x'\n")
    module = SimpleNamespace(__file__=str(package / "wand_decoder.py"), ALGORITHM="rigid-wand-row-clock-v2")
    first = decoder_identity(module)
    assert (first["package"], first["algorithm"]) == ("sync_device", "rigid-wand-row-clock-v2")
    (package / "wand_decoder.py").write_text("ALGORITHM = 'y'\n")
    assert decoder_identity(module)["sources_sha256"] != first["sources_sha256"]
