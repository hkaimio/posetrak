# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Generated recording decode, tracker equivalence and database-only transfer."""
from contextlib import contextmanager
from dataclasses import replace
import sqlite3

import pytest

from app.pose.finalise import finalise_object_to_db
from posetrak.db.db import create_session
from posetrak.db.time_maps import import_time_map, load_time_map
from posetrak.db.trial_export import export_trials, AnchorSpec, ExportScope
from posetrak.db.transfer_plan import TransferError
from posetrak.db.timed_observations import build_sync_job
from .recording_marker_fixture import seed_recording_session,render
from .native_marker_fixture import seed_session
from posetrak.detection.marker_pipeline import MarkerDetectionPipeline
from .test_native_marker_pipeline import detect,reader,tracker


def compare_tracker(left,right):
    assert left['metadata']==right['metadata']
    for name in ('states','diagnostics','projected'):
        assert len(left[name])==len(right[name])
    for a,b in zip(left['states'],right['states']):
        assert a[:4]==b[:4]
        assert a[4]==pytest.approx(b[4],rel=1e-9,abs=1e-9)
        assert a[5]==pytest.approx(b[5],rel=1e-9,abs=1e-9)
    for a,b in zip(left['diagnostics'],right['diagnostics']):
        for x,y in zip(a,b):
            assert (x is None and y is None) or x==pytest.approx(y,rel=1e-9,abs=1e-9)
    for a,b in zip(left['projected'],right['projected']):
        assert a[0]==b[0]
        assert a[1]==pytest.approx(b[1],rel=1e-9,abs=1e-9,nan_ok=True)


def compare_observations(left,right):
    assert len(left)==len(right)
    for a,b in zip(left,right):
        assert (a['camera'],a['frame'],a['marker'])==(b['camera'],b['frame'],b['marker'])
        assert a['time']==pytest.approx(b['time'],rel=1e-9,abs=1e-9)
        assert a['xy']==pytest.approx(b['xy'],rel=1e-9,abs=1e-9)


@contextmanager
def hidden_media(media):
    renamed=[]
    try:
        for item in media:
            path=item.path
            hidden=path.with_suffix('.unavailable')
            path.rename(hidden)
            renamed.append((path,hidden))
        yield
    finally:
        for path,hidden in renamed:hidden.rename(path)


def recording(root):
    f=seed_recording_session(root)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory=sqlite3.Row
        pipeline=MarkerDetectionPipeline(conn,'capture',f.config_id,0,2.39,
            marker_ids=['10','11','12'],dictionary='DICT_4X4_1000',frame_step=1,
            capture_object_id=f.object_id,marker_body_definition_id='body')
        completed=[]
        result=pipeline.run(on_camera_done=lambda n,total:completed.append((n,total)))
        assert completed==[(1,3),(2,3),(3,3)]
        assert result.cameras_processed==['camera0','camera1','camera2']
        sequence=finalise_object_to_db(conn,result.detection_run_id)
        conn.execute("INSERT INTO trials(id,capture_id,name,time_start_s,time_end_s) VALUES ('trial','capture','generated',0,2.39)")
        conn.commit()
    return f,sequence


def single_file(root):
    root.mkdir()
    media=tuple(render(root/f'camera{n}.mkv',n,0,64) for n in range(3))
    f=seed_session(root,media)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory=sqlite3.Row
        doc=load_time_map(conn,f.config_id).document
        for video in doc['videos'].values():
            video['intervals']=[dict(first_frame=0,end_frame=64,model_id='clock',
                                     support='observed-supported',evidence='manual_anchor')]
        config=import_time_map(conn,'capture',doc,verify_sources=False)
        f=replace(f,config_id=config)
        result=detect(conn,f)
        sequence=finalise_object_to_db(conn,result.detection_run_id)
        conn.commit()
    return f,sequence,media


def test_decode_to_tracker_matches_single_file_with_media_hidden_and_trial_transfer(tmp_path):
    f,sequence=recording(tmp_path/'chapters')
    single,single_seq,media=single_file(tmp_path/'single')
    baseline=tracker(single,single_seq,tmp_path/'single-track')
    expected=reader(single,single_seq)['observations']
    with hidden_media((*f.media,*media)):
        observed=reader(f,sequence)['observations']
        compare_observations(observed,expected)
        tracked=tracker(f,sequence,tmp_path/'recording-track')
        compare_tracker(baseline,tracked)
        destination=tmp_path/'export.db'
        dst=create_session(destination)
        try:
            with sqlite3.connect(f.path) as src:
                src.row_factory=sqlite3.Row
                plan=export_trials(src,dst,AnchorSpec(trial_ids=['trial']),scope=ExportScope.FULL)
                assert plan
            build_sync_job(dst,sequence)
            assert dst.execute('SELECT count(*) FROM sync_recording_spaces').fetchone()[0]==3
            assert not dst.execute('PRAGMA foreign_key_check').fetchall()
        finally:dst.close()
        transferred=replace(f,path=destination)
        assert reader(transferred,sequence)['observations']==observed
        compare_tracker(tracked,tracker(transferred,sequence,tmp_path/'transfer-track'))


@pytest.mark.parametrize('case',['missing-child','conflicting-proof','skipped-dependency'])
def test_recording_transfer_refuses_bad_closure_without_destination_changes(tmp_path,case):
    f,sequence=recording(tmp_path/'source')
    dst=create_session(tmp_path/'destination.db')
    try:
        before=tuple(dst.iterdump())
        changes=dst.total_changes
        with sqlite3.connect(f.path) as src,hidden_media(f.media):
            src.row_factory=sqlite3.Row
            if case=='missing-child':
                src.execute('DROP TRIGGER immutable_recording_chapters_delete')
                src.execute('DELETE FROM recording_chapters WHERE recording_id=? AND position=1',(f.recordings[0].id,))
            elif case=='conflicting-proof':
                src.execute('DROP TRIGGER immutable_recording_boundary_verifications_update')
                src.execute('UPDATE recording_boundary_verifications SET delta_upper=100')
            src.commit()
            with pytest.raises(TransferError) as caught:
                export_trials(src,dst,AnchorSpec(trial_ids=['trial']),scope=ExportScope.FULL,
                    skip_tables={'recording_chapters'} if case=='skipped-dependency' else set())
            assert caught.value.code==('incomplete_skip' if case=='skipped-dependency' else 'invalid_dependency')
            assert {'missing-child':'Recording digest/count mismatch',
                    'conflicting-proof':'Boundary proof column/digest mismatch',
                    'skipped-dependency':'Cannot skip required policy dependency table recording_chapters'}[case] in str(caught.value)
        assert tuple(dst.iterdump())==before and dst.total_changes==changes
        assert not dst.in_transaction
    finally:dst.close()
