# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Create a disposable, DB-only five-camera fixture for native reader benchmarks."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from posetrak.db.db import create_session
from posetrak.db.time_maps import import_time_map
from posetrak.sync.time_map import make_ledger


def create_fixture(path, frames):
    conn = create_session(path)
    conn.execute('PRAGMA foreign_keys=OFF')
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('session','fixture')")
    conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('capture','session',1)")
    conn.execute("INSERT INTO camera_models(id,manufacturer,model_name) VALUES ('model','fixture','fixture')")
    conn.execute("INSERT INTO camera_modes(id,camera_model_id,width_px,height_px,nominal_fps) VALUES ('mode','model',100,100,120)")
    conn.execute("INSERT INTO intrinsics_calibrations(id,camera_mode_id,calibrated_at,fx,fy,cx,cy,image_width,image_height) VALUES ('intrinsics','mode','fixture',100,100,50,50,100,100)")
    conn.execute("INSERT INTO extrinsic_calibrations(id,session_id,calibrated_at) VALUES ('extrinsics','session','fixture')")
    document = dict(schema='posetrak.time-map.v1',required_capabilities=['frame-ledger-v1','support-intervals-v1','spatial-reference-v1'],policy={'id':'fixture'},videos={})
    for camera in range(5):
        video = f'video{camera}'; instance = f'camera{camera}'; sha = hashlib.sha256(instance.encode()).hexdigest()
        conn.execute("INSERT INTO camera_instances(id,camera_model_id,label) VALUES (?,'model',?)",(instance,instance))
        conn.execute("INSERT INTO extrinsic_entries(extrinsic_calibration_id,camera_instance_id,R,t) VALUES ('extrinsics',?,?,?)",(instance,struct.pack('<9d',1,0,0,0,1,0,0,0,1),struct.pack('<3d',0,0,0)))
        conn.execute("INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps,camera_mode_id,intrinsics_calibration_id) VALUES (?,'capture',?,'missing.mp4',0,?,120,'mode','intrinsics')",(video,instance,frames-1))
        ledger = make_ledger(sha,[dict(ordinal=n,pts=n,time_base='1/120',pts_segment=0) for n in range(frames)],decoder='native-fixture')
        document['videos'][video] = dict(camera_id=instance,source_sha256=sha,mode_id='mode',ledger=ledger,models=[dict(id='clock',pts_segment=0,rate=1.,offset_s=0.,source_kind='manual',reference={'id':'shared-fixture','kind':'beacon_effective','location':[50.,50.]},uncertainty={'covariance':None,'systematic_status':'unknown'})],intervals=[dict(first_frame=0,end_frame=frames,model_id='clock',support='observed-supported',evidence='manual_anchor')])
    config = import_time_map(conn,'capture',document,verify_sources=False)
    conn.execute("INSERT INTO pose_observation_sequences(id,shot_id,sync_config_id,time_start_s,time_end_s,pixels_are_undistorted) VALUES ('seq','capture',?,0,?,0)",(config,frames/120))
    for source in ('body','kp_candidates'):
        for index,name in enumerate(('test:parent','test:child')):
            conn.execute("INSERT INTO pose_sequence_keypoints(sequence_id,obs_source,keypoint_idx,name,source) VALUES ('seq',?,?,?,'test')",(source,index,name))
    blobs = dict(body=struct.pack('<6f',10,20,1,10,80,1),dots=struct.pack('<i18f',2,10,20,3,1,2,2,0,0,1,10,80,3,1,2,2,0,0,2),kp_candidates=struct.pack('<ii12f',2,6,0,10,20,1,0,1,1,10,80,1,0,2))
    for camera in range(5):
        video = f'video{camera}'; instance = f'camera{camera}'; ledger = document['videos'][video]['ledger']
        verification = json.dumps(dict(source_sha256=ledger['source_sha256'],validation_method='synthetic-canonical-fixture'))
        conn.execute('INSERT INTO sync_observation_spaces VALUES (?,?,?,?,?)',('seq',video,ledger['id'],ledger['id'],verification))
        for source,blob in blobs.items():
            conn.executemany("INSERT INTO pose_observations(sequence_id,camera_instance_id,video_frame,person_id,source,timestamp_s,kp_blob) VALUES ('seq',?,?,0,?,12345,?)",((instance,n,source,blob) for n in range(frames)))
    conn.commit();conn.close()
    summary=dict(config_id=config,cameras=5,frames_per_camera=frames,total_frames=frames*5,sources=list(blobs),points_per_source_frame=2,expected=dict(labelled_observations=frames*10,dot_candidates=frames*10,keypoint_candidates=frames*10,choice_frames=frames*5,choice_rows=frames*10))
    path.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--frames',type=int,default=72000)
    args=parser.parse_args()
    if args.frames < 2: parser.error('At least two frames are required')
    create_fixture(args.output,args.frames)
