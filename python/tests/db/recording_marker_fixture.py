# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Encoded marker chapters with independent image and trajectory truth."""
from dataclasses import dataclass
from copy import deepcopy
from fractions import Fraction
import hashlib
import sqlite3

import av
import numpy as np

from posetrak.analysis.native_source import NativeSource
from posetrak.db.recordings import RecordingRepository
from posetrak.db.recording_boundaries import BoundaryRepository
from posetrak.db.recording_policy import import_recording_policy
from posetrak.db.time_maps import load_time_map
from posetrak.sync.recording import RecordingChapter, make_recording, digest
from .native_marker_fixture import image, RenderedVideo, seed_session
from .chapter_boundary_fixture import evidence


def render(path,camera,first,end,*,codec='ffv1'):
    hashes=[]
    with av.open(str(path),'w',format='matroska') as container:
        stream=container.add_stream(codec,rate=25)
        stream.width,stream.height=960,720
        stream.pix_fmt='bgr0' if codec=='ffv1' else 'yuv420p'
        stream.time_base=stream.codec_context.time_base=Fraction(1,1000)
        if codec!='ffv1':
            stream.bit_rate=3_000_000
            stream.codec_context.gop_size=10
            stream.codec_context.max_b_frames=2
        for sample in range(first,end):
            pixels,_=image(camera,sample,sample*.04)
            pixels[680:688,100+(sample%12)*8:108+(sample%12)*8]=255
            bit=((sample*17+3)^(sample>>2))&1
            pixels[700:708,220:228]=255 if bit else 0
            pixels[700:708,240:248]=0 if bit else 255
            hashes.append(hashlib.sha256(pixels.tobytes()).hexdigest())
            frame=av.VideoFrame.from_ndarray(pixels,format='bgr24')
            frame.pts=(sample-first)*40
            frame.time_base=Fraction(1,1000)
            for packet in stream.encode(frame):container.mux(packet)
        for packet in stream.encode():container.mux(packet)
    return RenderedVideo(path,camera,0,tuple(range(first,end)),tuple((n-first)*40 for n in range(first,end)),tuple(hashes))


@dataclass(frozen=True)
class RecordingFixture:
    path: object
    config_id: str
    object_id: str
    recordings: tuple
    media: tuple
    document: dict


def seed_recording_session(root,*,supported=True,codec='ffv1',mixed=False):
    root.mkdir(parents=True,exist_ok=True)
    left=tuple(render(root/f'camera{c}-left.mkv',c,0,64 if mixed and c==2 else 32,codec=codec) for c in range(3))
    base=seed_session(root,left)
    rights=tuple(render(root/f'camera{c}-right.mkv',c,32,64,codec=codec) for c in range(2 if mixed else 3))
    recordings,proofs=[],{}
    with sqlite3.connect(base.path) as conn:
        conn.row_factory=sqlite3.Row
        data=load_time_map(conn,base.config_id).document
        originals=deepcopy(data['videos'])
        data['videos']={}
        for camera in range(3):
            vid=f'video{camera}'
            sources=[(vid,left[camera],0)]
            if not (mixed and camera==2):
                right=rights[camera]
                right_vid=vid+'-right'
                conn.execute('INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps,camera_mode_id,intrinsics_calibration_id) VALUES (?,\'capture\',?,?,0,31,25,\'mode\',\'intrinsics\')',
                             (right_vid,f'camera{camera}',str(right.path)))
                sources.append((right_vid,right,1.28))
            chapters=[]
            for source_id,media,offset in sources:
                native=NativeSource(media.path,source_id).scan()
                v=deepcopy(originals[vid])
                v.update(ledger=native.ledger.to_dict(),source_sha256=native.ledger.source_sha256)
                v['models'][0].update(offset_s=offset,rate=1.)
                v['models'][0]['reference'].update(id='fixture-reference',epoch_id='fixture-epoch')
                v['intervals']=[dict(first_frame=0,end_frame=len(native.identities),model_id='clock',support='observed-supported',evidence='manual_anchor')]
                data['videos'][source_id]=v
                chapters.append(RecordingChapter(source_id,native.ledger,960,720))
            if len(chapters)==1:continue
            r=RecordingRepository(conn).put(make_recording('capture',f'camera{camera}',chapters))
            wire=evidence(r)
            wire['left_endpoint']['interval_s']=[1.239999,1.240001]
            wire['right_endpoint']['interval_s']=[1.279999,1.280001]
            for side,chapter,ordinal in [('left_endpoint',chapters[0],31),('right_endpoint',chapters[1],0)]:
                source=next(m for sid,m,_ in sources if sid==chapter.source_video_id)
                ns=NativeSource(source.path,chapter.source_video_id)
                index=ns.scan()
                for frame in ns.selected(index,[ordinal]):
                    wire[side]['image_sha256']=hashlib.sha256(frame.image.bgr().tobytes()).hexdigest()
            if not supported:
                wire['uncertainty_kind']='unknown'
                wire['locks_qualified']=False
                for side in ('left_endpoint','right_endpoint'):wire[side]['interval_s']=None
            proof=BoundaryRepository(conn).put(r,wire,expected_sha256=digest(wire),expected_profile='fixture-cadence-v1',expected_verifier='fixture-verifier-v1')
            recordings.append(r)
            proofs[r.id]=(proof.id,)
        policy=import_recording_policy(conn,'capture',data,recordings,proofs)
        conn.commit()
    return RecordingFixture(base.path,policy.config_id,base.object_id,tuple(recordings),tuple(left)+tuple(rights),data)
