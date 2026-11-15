# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Recording clocks preserve child domains and refuse unsupported bridges."""
from copy import deepcopy

import pytest

from posetrak.sync.boundary_evidence import BoundaryDecision
from posetrak.sync.job import SyncJobContext
from posetrak.sync.recording import RecordingChapter, RecordingIndex, RecordingError, make_recording, native_ledger
from posetrak.sync.recording_clock import RecordingClock
from posetrak.sync.time_map import TimeMap
from posetrak.sync.wire import make_ledger
from .test_time_maps import document
from .test_sync_job import producer


def clock(*, supported=True, right_offset=1.0):
    data = document()
    base = data['videos'].pop('video')
    for n in range(2):
        value = deepcopy(base)
        ledger = make_ledger(str(n+1)*64, base['ledger']['frames'], decoder='fixture-native')
        value.update(ledger=ledger, source_sha256=ledger['source_sha256'])
        value['models'][0].update(rate=1.0, offset_s=right_offset if n else 0.0)
        value['intervals'] = [dict(first_frame=0,end_frame=100,model_id='clock',support='observed-supported',evidence='manual_anchor')]
        data['videos'][f'v{n}'] = value
    timeline = TimeMap(data)
    children = tuple(SyncJobContext.build(timeline,(producer(data,f'v{n}'),),config_id='config').bind_video(f'v{n}') for n in range(2))
    recording = make_recording('capture','camera',tuple(RecordingChapter(k,native_ledger(v['ledger']),3840,2160) for k,v in data['videos'].items()))
    decision = BoundaryDecision('supported' if supported else 'unsupported', 'contiguous_optical' if supported else 'unknown_uncertainty', None,None,None,None)
    return RecordingClock(RecordingIndex(recording),children,(decision,))


def test_frame_queries_retain_native_proof_across_reset_and_global_ordinal():
    c = clock()
    first = c.time_for_frame(c.index.address(99))
    second = c.time_for_frame(c.index.address(100))
    assert first.time_s == pytest.approx(.99) and second.time_s == 1.0
    assert first.native.frame_address.video_id == 'v0' and first.native.frame_address.ordinal == 99
    assert second.native.frame_address.video_id == 'v1' and second.native.frame_address.ordinal == 0
    assert second.address.ordinal == 100
    assert second.native.uncertainty.evaluated_clock_variance_s2 is None
    assert second.to_dict()['recording_address']['ordinal'] == 100


def test_supported_shared_time_selection_and_directional_queries():
    c = clock()
    assert c.frame_at_time(.994).address.ordinal == 99
    assert c.frame_at_time(.996).address.ordinal == 100
    assert c.frame_at_time(.996,mode='at_or_before').address.ordinal == 99
    assert c.frame_at_time(1.01).address.ordinal == 101
    c.require_window(.5,1.5)
    c.require_transition(c.index.address(99),c.index.address(100))


def test_unsupported_edge_does_not_invalidate_independent_sides_or_bridge_gap():
    c = clock(supported=False)
    assert c.time_for_frame(c.index.address(99)).usable
    assert c.time_for_frame(c.index.address(100)).usable
    assert not c.frame_at_time(.995).usable
    assert c.frame_at_time(1.01).address.ordinal == 101
    with pytest.raises(RecordingError,match='Unsupported recording boundary'):
        c.require_transition(c.index.address(99),c.index.address(100))
    with pytest.raises(RecordingError):
        c.require_window(.5,1.5)
    c.require_window(.1,.9)


def test_overlapping_unsupported_components_refuse_inverse_ambiguity():
    c = clock(supported=False,right_offset=.5)
    assert not c.frame_at_time(.75).usable
    assert str(c.frame_at_time(.75).reason) == 'ambiguous_time_domain'


def test_recording_foreign_address_refused():
    a,b = clock(),clock(right_offset=2.)
    from dataclasses import replace
    with pytest.raises(RecordingError):
        a.time_for_frame(replace(b.index.address(0),index_space_id='other'))


@pytest.mark.parametrize('window',[(.9,.995),(.995,1.1)])
def test_unsupported_gap_cannot_be_entered_by_a_partial_window(window):
    with pytest.raises(RecordingError) as caught:
        clock(supported=False).require_window(*window)
    assert caught.value.code == 'unsupported_boundary'
