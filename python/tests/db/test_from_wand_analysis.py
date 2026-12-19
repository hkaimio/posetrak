# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Source-qualified multi-bank compilation without importing the decoder."""
from copy import deepcopy
from fractions import Fraction
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from posetrak.db.sync_storage import encode_model, decode_model, encode_interval, decode_interval
from posetrak.sync.from_analysis import fingerprint
from posetrak.sync.from_wand_analysis import (
    _held_out_prediction_limits,
    _compile_domain_intervals,
    compile_wand_candidate,
    validate_wand_bundle,
)
from posetrak.sync.time_map import TimeMap


@pytest.fixture
def bundle():
    banks = [1, 2]
    target = dict(schema="sync-device.wand-target.v1", id="wand", dictionary="DICT_4X4_1000",
                  waveform="ring12-prbs17-32ms", provenance="characterized",
                  markers=[dict(id=i, corners=[[0,0,i], [1,0,i], [1,-1,i], [0,-1,i]]) for i in banks],
                  banks=[dict(id=i, marker_id=i, points=[[j*.03, -.2, i] for j in range(14)]) for i in banks])
    camera = dict(id="cal", width=100, height=100, coordinates="native-distorted-pixels",
                  K=[[100,0,50],[0,100,50],[0,0,1]], distortion=[0,0,0,0,0], provenance="measured", readout_ms=None)
    ordinals = np.r_[np.arange(20), np.arange(40, 80)]
    t = ordinals/10
    phase = np.full((60, 2), .2)
    accepted = np.ones((60, 2), bool); accepted[4] = False
    phase[35] = [2., 0.]
    reliable = accepted.copy(); reliable[35] = False
    codes = np.ones(60, np.int64); codes[4] = 0; codes[35] = 2
    ranges = []
    for n, c in zip(ordinals, codes):
        reason = ["no_usable_phase", "observed", "contradiction"][c]
        if ranges and ranges[-1]["end_frame"] == n and ranges[-1]["reason"] == reason:
            ranges[-1]["end_frame"] = int(n)+1
        else:
            ranges.append(dict(first_frame=int(n), end_frame=int(n)+1, pts_segment=0, reason=reason))
    clock = dict(rate=1.00001, offset_s=2.,
        reference=dict(kind="wand-image-row-model", native_y=50., native_height=100, coordinates="native-distorted-pixels"),
        contributors=[dict(bank=i, physical_order=list(range(14))) for i in banks],
        response=dict(rate=1.00001, offset_ms=2000., optimizer_success=True, reference_row=.5,
                      readout_ms=7., exposure_ms=4., bank_indices={"1":0,"2":1}, gammas=[.5,.5]),
        uncertainty=dict(covariance=None, systematic_status="unknown", physical_accuracy_bound_s=None))
    validation = dict(shape_accepted_frames=40, span_s=3.9, raw_abs_residual_p50_p95_ms=[.2,.2],
                      raw_over_1ms_frames=0, bank_contradiction_frames=1,
                      coarse_cycle=dict(separated=True, distinct_symbols=100, best_shift_ms=0, margin=.2,
                                        hypotheses=[dict(shift_ms=0,agreement=1.),dict(shift_ms=12,agreement=.8)]
                                        +[dict(shift_ms=i,agreement=.7) for i in [-48,-36,-24,-12,24,36,48]]))
    domain = dict(pts_segment=0, status="fine_decoded", clock=clock, candidate_clock=deepcopy(clock),
                  banks={str(i):dict(status="modeled", physical_order=list(range(14))) for i in banks},
                  evidence_ranges=ranges, bank_bias_status="uncalibrated", validation=validation,
                  quality=dict(observed_frames=58, contradiction_frames=1))
    video = dict(video_id="video", camera_id="camera", chapter_index=0, source_sha256="a"*64,
                 camera_model=camera, native_frame_count=100,
                 frame_index_fingerprint=fingerprint(dict(frames=[[i,i,"1/10",0] for i in range(100)])),
                 windows=[dict(pts_segment=0,start_s=0.,end_s=2.,role="train"),
                          dict(pts_segment=0,start_s=4.,end_s=8.,role="validation")],
                 native_domains=[dict(pts_segment=0,first_frame=0,end_frame=100,first_pts=0,last_pts=99,
                                      first_time_base="1/10",last_time_base="1/10")],
                 file_producer=dict(name="sync-device.pyav-native-order.v1",pyav="test",image_transform="native-v1"),
                 domains=[domain],status="fine_decoded")
    request = dict(schema="sync-device.wand-decode-request.v1", emission_group_id="run-group",run_id=None,
                   target=target,videos=[dict(video_id="video",camera_id="camera",chapter_index=0,path="missing.mp4",camera_model=camera)])
    result = dict(schema="sync-device.wand-decode-result.v1",complete=True,admission="diagnostic_only",
                  algorithm="rigid-wand-row-clock-v2",request_sha256=fingerprint(request),
                  target=target,target_sha256=fingerprint(target),emission_group_id="run-group",run_id=None,
                  detector_fingerprint="b"*64,
                  options=dict(scan_interval_s=.25,window_s=6.,training_fraction=.6,training_windows=3,
                               validation_windows=2,min_cores=3,patch_size=7,use_roi=True),
                  timeline=dict(kind="beacon-relative",units="seconds",absolute_time_verified=False,
                                repeated_waveform_period_s=12582.816,whole_waveform_cycle_known=False),videos=[video])
    indexes = dict(video=dict(ordinals=np.arange(100),pts=np.arange(100),domains=np.zeros(100,np.int64),
                              time_base_numerators=np.ones(100,np.int64),time_base_denominators=np.full(100,10,np.int64)))
    evidence = dict(video=dict(domain0_ordinals=ordinals,domain0_domains=np.zeros(60,np.int64),domain0_times=t,
        domain0_training=ordinals<20,domain0_shape_accepted=accepted,domain0_phase_residual_ms=phase,
        domain0_reliable=reliable,domain0_support_code=codes))
    sources = dict(video=dict(sha256="a"*64,camera_id="camera",chapter_index=0,camera_model=camera,
                             mode_id="mode",mode=dict(width=100,height=100,fps=10)))
    return request, result, dict(sources=sources,indexes=indexes,evidence=evidence)


def compile_bundle(bundle, **kwargs):
    q, r, args = bundle
    return compile_wand_candidate(q, r, **args, capture_id="capture", **kwargs)


@pytest.mark.parametrize("degrees", [90, 180, 270])
def test_rotated_video_states_sensor_rows_and_picture_view(bundle, degrees):
    request, result, args = bundle
    video = result["videos"][0]
    for owner in (request["videos"][0], video, args["sources"]["video"]):
        owner["camera_model"] = dict(owner["camera_model"], width=160)
    args["sources"]["video"]["mode"] = dict(width=160, height=100, fps=10)
    rows = 160 if degrees in (90, 270) else 100
    request["videos"][0]["image_rotation_deg"] = degrees
    result["request_sha256"] = fingerprint(request)
    for domain in video["domains"]:
        for clock in (domain["clock"], domain.get("candidate_clock")):
            if clock is not None:
                clock["reference"].update(native_y=rows / 2, native_height=rows)
    candidate = compile_bundle(bundle)
    compiled = candidate["time_map"]["videos"]["video"]
    assert compiled["ledger"]["transform_id"] == f"native-rot{degrees}-v1"
    if rows != 100:  # a clock referenced to other rows than the stated rotation gives
        request["videos"][0]["image_rotation_deg"] = 0
        result["request_sha256"] = fingerprint(request)
        with pytest.raises(ValueError, match="timing reference"):
            compile_bundle(bundle)


def test_joint_reference_and_native_support(bundle, monkeypatch):
    monkeypatch.setitem(sys.modules, "sync_device", None)
    before = fingerprint(bundle[1])
    candidate = compile_bundle(bundle, epoch_shift_s=-2.)
    assert not candidate["selectable"] and candidate["admission"] == "diagnostic_only"
    timeline = TimeMap(candidate["time_map"])
    estimate = timeline.time_for_frame(timeline.address("video", 10))
    assert estimate.usable and estimate.time_s == pytest.approx(1.00001)
    assert estimate.reference_kind == "wand-image-row-model"
    assert estimate.reference_location == (50.,50.)
    assert estimate.uncertainty.covariance is None
    assert estimate.uncertainty.systematic_status == "unknown"
    for ordinal, reason in [(4,"no_usable_phase"),(25,"unselected"),(55,"contradiction"),(90,"unselected")]:
        estimate = timeline.time_for_frame(timeline.address("video", ordinal))
        assert estimate.usable
        if reason == "contradiction":
            assert estimate.support_kind == "unqualified"
        elif ordinal == 25:
            # Frame 25 lies within the extrapolation distance tested from the fit.
            assert estimate.support_kind == "predicted"
        else:
            assert estimate.support_kind in {"predicted", "unqualified"}
    model = candidate["time_map"]["videos"]["video"]["models"][0]
    assert len(model["reference"]["contributors"]) == 2
    assert "temporal_calibration" not in model
    assert model["effective_image_response"]["readout_ms"] == 7.
    assert fingerprint(bundle[1]) == before
    assert compile_bundle(bundle)["id"] != candidate["id"]


def test_normalized_storage_preserves_joint_reference(bundle):
    doc = compile_bundle(bundle)["time_map"]
    v = doc["videos"]["video"]
    for model in v["models"]:
        decoded = decode_model(json.dumps(encode_model(model)), model["id"], model["pts_segment"])
        assert decoded == model
    for interval in v["intervals"]:
        decoded = decode_interval(json.dumps(encode_interval(interval)), interval["first_frame"],
                                  interval["end_frame"],interval.get("model_id"),interval["support_kind"])
        assert decoded == interval


@pytest.mark.parametrize("case", [
    "source", "camera", "mode", "request", "target", "duplicate-video", "domain", "index",
    "timestamp", "time-base", "bounds", "evidence-ordinal", "evidence-time", "evidence-domain",
    "role", "window-overlap", "support", "ranges", "held-out", "coarse", "coarse-margin",
    "order", "contributor", "reference", "uncertainty", "response", "status", "empty-evidence",
    "unknown-array", "algorithm", "epoch", "options", "nan", "reliable-conflict", "chapter", "weak-coarse",
])
def test_rejects_inconsistent_bundle(bundle, case):
    q, r, args = bundle; v = r["videos"][0]; d = v["domains"][0]; c = d["clock"]
    e = args["evidence"]["video"]; ix = args["indexes"]["video"]
    if case == "source": args["sources"]["video"]["sha256"] = "c"*64
    elif case == "camera": args["sources"]["video"]["camera_id"] = "other"
    elif case == "mode": args["sources"]["video"]["mode_id"] = None
    elif case == "request": r["request_sha256"] = "0"*64
    elif case == "target": r["target_sha256"] = "0"*64
    elif case == "duplicate-video": r["videos"].append(deepcopy(v))
    elif case == "domain": v["domains"].append(deepcopy(d))
    elif case == "index": ix["ordinals"][10] = 9
    elif case == "timestamp": ix["pts"][10] = 9
    elif case == "time-base": ix["time_base_denominators"][3] = 0
    elif case == "bounds": v["native_domains"][0]["end_frame"] = 90
    elif case == "evidence-ordinal": e["domain0_ordinals"][2] = 100
    elif case == "evidence-time": e["domain0_times"][2] += .001
    elif case == "evidence-domain": e["domain0_domains"][2] = 1
    elif case == "role": e["domain0_training"][22] = True
    elif case == "window-overlap": v["windows"][0]["end_s"] = 5.
    elif case == "support": e["domain0_support_code"][4] = 1
    elif case == "ranges": d["evidence_ranges"][0]["end_frame"] += 1
    elif case == "held-out": d["validation"]["raw_abs_residual_p50_p95_ms"] = [0.,0.]
    elif case == "coarse": d["validation"]["coarse_cycle"]["separated"] = False
    elif case == "coarse-margin": d["validation"]["coarse_cycle"]["margin"] = .4
    elif case == "order": c["contributors"][0]["physical_order"][13] = 12
    elif case == "contributor": c["contributors"][0]["bank"] = 3
    elif case == "reference": c["reference"]["native_y"] = 0
    elif case == "uncertainty": c["uncertainty"]["systematic_status"] = "verified"
    elif case == "response": c["response"]["offset_ms"] = 1000.
    elif case == "status": d["status"] = "coarse_only"
    elif case == "empty-evidence": args["evidence"]["video"] = {}
    elif case == "unknown-array": e["domain1_ordinals"] = np.array([1])
    elif case == "algorithm": r["algorithm"] = "unknown"
    elif case == "epoch": r["emission_group_id"] = "other"
    elif case == "options": r["options"]["window_s"] = 20.
    elif case == "nan": c["rate"] = float("nan")
    elif case == "reliable-conflict": e["domain0_reliable"][35,1] = True
    elif case == "chapter": v["chapter_index"] = 1
    elif case == "weak-coarse":
        cycle=d["validation"]["coarse_cycle"]
        cycle["hypotheses"][0]["agreement"]=.94
        cycle["margin"]=.14
    with pytest.raises(ValueError):
        compile_bundle(bundle)


def test_coarse_only_cannot_create_fine_support(bundle):
    q,r,args = bundle; v=r["videos"][0]; d=v["domains"][0]
    v["status"] = d["status"] = "coarse_only"; d["clock"] = d["candidate_clock"] = None
    candidate = compile_bundle(bundle)
    assert candidate["time_map"]["videos"]["video"]["models"] == []
    assert candidate["time_map"]["videos"]["video"]["intervals"] == []


def test_distortion_shape_normalization(bundle):
    q,r,args=bundle
    q["videos"][0]["camera_model"]=deepcopy(q["videos"][0]["camera_model"])
    q["videos"][0]["camera_model"]["distortion"]=[[0],[0],[0],[0],[0]]
    del q["videos"][0]["camera_model"]["readout_ms"]
    r["request_sha256"]=fingerprint(q)
    compile_bundle(bundle)


def test_ambiguous_fit_preserves_candidate_without_usable_model(bundle):
    q,r,args=bundle; v=r["videos"][0]; d=v["domains"][0]
    v["status"]=d["status"]="ambiguous"; d["clock"]=None
    d["candidate_clock"]["response"]["optimizer_success"]=False
    assert compile_bundle(bundle)["time_map"]["videos"]["video"]["models"] == []


def test_removed_selected_frame_is_not_silently_accepted(bundle):
    e=bundle[2]["evidence"]["video"]
    for key in e:
        e[key]=np.delete(e[key],10,axis=0)
    with pytest.raises(ValueError,match="window/role"):
        compile_bundle(bundle)


def test_three_cameras_keep_relative_offsets_and_one_epoch_shift(bundle):
    q,r,args=bundle
    for n in [2,3]:
        vid=f"video{n}"; cam=f"camera{n}"
        v=deepcopy(r["videos"][0]); v.update(video_id=vid,camera_id=cam)
        for field in ["clock","candidate_clock"]:
            v["domains"][0][field]["offset_s"]+=n
            v["domains"][0][field]["response"]["offset_ms"]+=n*1000
        r["videos"].append(v)
        rq=deepcopy(q["videos"][0]);rq.update(video_id=vid,camera_id=cam);q["videos"].append(rq)
        for field in args:
            args[field][vid]=deepcopy(args[field]["video"])
        args["sources"][vid]["camera_id"]=cam
    r["request_sha256"]=fingerprint(q)
    candidate=compile_bundle(bundle,epoch_shift_s=-100.)
    models=[v["models"][0] for v in candidate["time_map"]["videos"].values()]
    assert [m["offset_s"] for m in models]==[-98.,-96.,-95.]
    assert len({m["reference"]["id"] for m in models})==1
    assert candidate["selectable"] is False


def test_native_reset_remains_separate_without_fabricated_clock(bundle):
    q,r,args=bundle;v=r["videos"][0];ix=args["indexes"]["video"]
    ix["domains"][50:]=1;ix["pts"][50:]-=50
    v["frame_index_fingerprint"]=fingerprint(dict(frames=[[i,int(ix["pts"][i]),"1/10",int(ix["domains"][i])] for i in range(100)]))
    v["native_domains"]=[dict(pts_segment=d,first_frame=d*50,end_frame=(d+1)*50,first_pts=0,last_pts=49,first_time_base="1/10",last_time_base="1/10") for d in [0,1]]
    v["windows"]=[];v["status"]="not_found"
    v["domains"]=[dict(pts_segment=d,status="not_found",clock=None,candidate_clock=None,banks={},evidence_ranges=[]) for d in [0,1]]
    args["evidence"]["video"]={}
    doc=compile_bundle(bundle)["time_map"]
    assert doc["videos"]["video"]["models"]==[]
    assert doc["videos"]["video"]["ledger"]["frames"][50]["pts_segment"]==1


def test_joint_reference_native_frame_queries_match_cpp(bundle):
    binary=os.environ.get("POSETRAK_TIME_MAP_CONFORMANCE")
    if not binary:
        pytest.skip("Set POSETRAK_TIME_MAP_CONFORMANCE to the built conformance executable")
    doc=compile_bundle(bundle)["time_map"];timeline=TimeMap(doc)
    queries=[]; expected=[]
    for ordinal in [0,4,10,25,55,79,90]:
        address=timeline.address("video",ordinal)
        queries.append(dict(kind="frame",address=address.to_dict()))
        expected.append(timeline.time_for_frame(address).to_dict())
    completed=subprocess.run([binary],input=json.dumps([dict(document=doc,queries=queries)]),text=True,capture_output=True,check=True)
    from .test_time_map_conformance import compare
    compare(expected,json.loads(completed.stdout))


def test_candidate_identity_binds_raw_evidence(bundle):
    a=compile_bundle(bundle)
    bundle[2]["evidence"]["video"]["domain0_phase_residual_ms"][0]=.3
    b=compile_bundle(bundle)
    assert a["id"] != b["id"]
    assert a["time_map"]["provenance"]["evidence_sha256"] != b["time_map"]["provenance"]["evidence_sha256"]


def test_held_out_envelope_uses_fit_anchors_and_non_circular_bank_quality():
    ordinals = np.arange(7, dtype=np.int64)
    training = np.isin(ordinals, [0, 6])
    accepted = np.ones((7, 2), dtype=bool)
    phase = np.full((7, 2), 0.2)
    phase[2] = [1.5, -1.5]  # bad optical agreement; do not count as model failure
    phase[3] = [1.5, 1.5]  # coherent banks, but absolute model residual fails 1 ms
    support_code = np.zeros(7, dtype=np.int64)  # held-out eligibility must not use this
    support_code[training] = 1
    evidence = {
        "domain0_ordinals": ordinals,
        "domain0_training": training,
        "domain0_support_code": support_code,
        "domain0_shape_accepted": accepted,
        "domain0_phase_residual_ms": phase,
    }
    rows = [
        {"ordinal": int(i), "pts": 2 * int(i), "time_base": "1/1"}
        for i in ordinals
    ]
    domain = {
        "pts_segment": 0,
        "clock": {"rate": 1.0},
        # This broad observed span includes held-out rows. It must not define
        # the fit anchors used to measure held-out distance.
        "evidence_ranges": [
            {"reason": "observed", "first_frame": 0, "end_frame": 7}
        ],
    }

    limits = _held_out_prediction_limits(domain, rows, evidence)
    assert limits["anchors"] == [0.0, 12.0]
    assert limits["interpolation_distance_s"] == pytest.approx(4.0)
    assert limits["interpolation_gap_s"] == pytest.approx(12.0)
    assert limits["evidence"] == "held_out_fit_anchor_bank_coherence_max_v2"
    # Held-out observed frames at ordinals 1 and 5 cannot serve as anchors.
    domain["evidence_ranges"] = [
        {"reason": "observed", "first_frame": 0, "end_frame": 2},
        {"reason": "observed", "first_frame": 5, "end_frame": 7},
    ]
    spans = _compile_domain_intervals(
        domain, [dict(row, pts_segment=0) for row in rows], evidence
    )
    interior = next(span for span in spans if span["first_frame"] == 2)
    assert interior["support_kind"] == "predicted"
    assert interior["anchor_pts_s"] == limits["anchors"]
    assert interior["tested_bracketing_gap_limit_s"] == 12.0

def test_shared_wire_helpers_preserve_value_error_compatibility():
    from posetrak.sync import from_wand_analysis, wire
    from posetrak.sync.values import SyncLoadError

    assert from_wand_analysis.require is wire.require
    assert from_wand_analysis.finite is wire.finite
    with pytest.raises(ValueError) as rejected:
        from_wand_analysis.require(False, "Rejected wand evidence")
    assert type(rejected.value) is SyncLoadError
    assert str(rejected.value) == "$: Rejected wand evidence"
    assert rejected.value.code == "invalid_time_map"
    assert rejected.value.path == "$"


def _frame_pair_document(bundle):
    document = compile_bundle(bundle)["time_map"]
    second = deepcopy(document["videos"]["video"])
    second["camera_id"] = "camera2"
    second["models"][0]["offset_s"] += .25
    document["videos"]["video2"] = second
    return document


def _assert_unknown_uncertainty(value):
    assert value["usable"] is True
    assert value["reference_kind"] == "wand-image-row-model"
    assert value["calibration_status"] == "image-derived-unverified"
    uncertainty = value["uncertainty"]
    assert uncertainty["covariance"] is None
    assert uncertainty["evaluated_clock_variance_s2"] is None
    assert uncertainty["systematic_status"] == "unknown"
    assert uncertainty["physical_accuracy_bound_s"] is None


def test_frame_pair_inputs_preserve_unknown_uncertainty(bundle):
    timeline = TimeMap(_frame_pair_document(bundle))
    left = timeline.time_for_frame(timeline.address("video", 10)).to_dict()
    right = timeline.time_for_frame(timeline.address("video2", 10)).to_dict()
    assert right["time_s"] - left["time_s"] == pytest.approx(.25)
    _assert_unknown_uncertainty(left)
    _assert_unknown_uncertainty(right)


def test_qualified_uncertainty_policy_is_explicitly_unsupported(bundle):
    from posetrak.sync.values import SyncLoadError

    timeline = TimeMap(_frame_pair_document(bundle))
    address = timeline.address("video", 10)
    with pytest.raises(SyncLoadError, match="Unsupported policy option"):
        timeline.time_for_frame(address, policy={"require_qualified_uncertainty": True})


def test_native_frame_pair_inputs_preserve_unknown_uncertainty(bundle):
    binary = os.environ.get("POSETRAK_TIME_MAP_CONFORMANCE")
    if not binary:
        pytest.skip("Set POSETRAK_TIME_MAP_CONFORMANCE to the built conformance executable")
    document = _frame_pair_document(bundle)
    timeline = TimeMap(document)
    queries = [dict(kind="frame", address=timeline.address(vid, 10).to_dict())
               for vid in ["video", "video2"]]
    completed = subprocess.run([binary], input=json.dumps([dict(document=document, queries=queries)]),
                               text=True, capture_output=True, check=True)
    left, right = json.loads(completed.stdout)
    assert right["time_s"] - left["time_s"] == pytest.approx(.25)
    _assert_unknown_uncertainty(left)
    _assert_unknown_uncertainty(right)


def test_native_qualified_uncertainty_policy_is_explicitly_unsupported(bundle):
    binary = os.environ.get("POSETRAK_TIME_MAP_CONFORMANCE")
    if not binary:
        pytest.skip("Set POSETRAK_TIME_MAP_CONFORMANCE to the built conformance executable")
    document = _frame_pair_document(bundle)
    timeline = TimeMap(document)
    query = dict(kind="frame", address=timeline.address("video", 10).to_dict(),
                 policy={"require_qualified_uncertainty": True})
    completed = subprocess.run([binary], input=json.dumps([dict(document=document, queries=[query])]),
                               text=True, capture_output=True)
    assert completed.returncode != 0
    assert "Unsupported policy option" in completed.stderr


@pytest.fixture
def coverage_bundle(bundle):
    q, r, args = deepcopy(bundle)
    q["options"] = dict(coverage_profile="stop-aware-v2", coverage_extra_frames=40)
    r["options"].update(q["options"])
    r["request_sha256"] = fingerprint(q)
    v = r["videos"][0]
    v["windows"][1].update(coverage_profile="stop-aware-v2", purpose="stop-coverage",
                             end_s=float(np.nextafter(7.9, np.inf)))
    v["coverage_selection"] = dict(profile="stop-aware-v2", frame_budget=40,
                                    base_frames=20, extra_frames=40)
    return q, r, args


def test_stop_coverage_profile_uses_fit_anchor_extrapolation_evidence(coverage_bundle):
    candidate = compile_bundle(coverage_bundle)
    timeline = TimeMap(candidate["time_map"])
    assert not candidate["selectable"]
    assert timeline.time_for_frame(timeline.address("video", 79)).usable
    # Frame 80 is farther from the training anchor than the last held-out frame.
    assert timeline.time_for_frame(timeline.address("video", 80)).support_kind == "unqualified"
    assert timeline.time_for_frame(timeline.address("video", 55)).support_kind == "unqualified"
    assert set(i["support_kind"] for i in candidate["time_map"]["videos"]["video"]["intervals"]) == {
        "observed", "predicted", "unqualified"}
    for video_id, video in timeline.videos.items():
        full = [timeline.time_for_frame(timeline.address(video_id, n)).time_s
                for n in range(len(video.ledger.frames))]
        np.testing.assert_array_equal(timeline.frame_times(video_id), np.array(full, float))


@pytest.mark.parametrize("case", ["profile", "v1", "unknown-option", "missing-profile",
    "negative-budget", "boolean-budget", "under-budget", "metadata-budget", "metadata-count",
    "metadata-profile", "metadata-missing", "training", "untagged", "window-profile",
    "overlap", "exclusive-end", "wrong-native-membership"])
def test_stop_coverage_profile_refuses_inconsistent_contract(coverage_bundle, case):
    q, r, args = coverage_bundle
    v = r["videos"][0]; w = v["windows"][1]
    if case == "profile": q["options"]["coverage_profile"] = "invented"
    elif case == "v1": q["options"]["coverage_profile"] = "stop-aware-v1"
    elif case == "unknown-option": q["options"]["accept_unchecked"] = True
    elif case == "missing-profile": del q["options"]["coverage_profile"]
    elif case == "negative-budget": q["options"]["coverage_extra_frames"] = -1
    elif case == "boolean-budget": q["options"]["coverage_extra_frames"] = True
    elif case == "under-budget": q["options"]["coverage_extra_frames"] = 39; v["coverage_selection"]["frame_budget"] = 39
    elif case == "metadata-budget": v["coverage_selection"]["frame_budget"] = 41
    elif case == "metadata-count": v["coverage_selection"]["extra_frames"] = 39
    elif case == "metadata-profile": v["coverage_selection"]["profile"] = "invented"
    elif case == "metadata-missing": del v["coverage_selection"]
    elif case == "training": w["role"] = "train"
    elif case == "untagged": del w["coverage_profile"]; del w["purpose"]
    elif case == "window-profile": w["coverage_profile"] = "stop-aware-v1"
    elif case == "overlap": v["windows"].append(dict(w))
    elif case == "exclusive-end": w["end_s"] = 7.9
    elif case == "wrong-native-membership": w["start_s"] = float(np.nextafter(4., np.inf))
    r["options"] = dict(r["options"], **q["options"])
    r["request_sha256"] = fingerprint(q)
    with pytest.raises(ValueError): compile_bundle((q, r, args))


def test_default_profile_refuses_coverage_metadata(bundle):
    bundle[1]["videos"][0]["coverage_selection"] = dict(profile="stop-aware-v2")
    with pytest.raises(ValueError, match="requires a profile"): compile_bundle(bundle)


def test_default_window_membership_keeps_nextafter_native_endpoint(bundle):
    bundle[1]["videos"][0]["windows"][0]["end_s"] = float(np.nextafter(1.9, np.inf))
    timeline = TimeMap(compile_bundle(bundle)["time_map"])
    assert timeline.time_for_frame(timeline.address("video", 19)).usable


@pytest.mark.parametrize("options", [None, [], "stop-aware-v2"])
def test_decoder_options_require_mapping(bundle, options):
    q, r, _ = bundle
    q["options"] = options
    r["request_sha256"] = fingerprint(q)
    with pytest.raises(ValueError, match="options must be a mapping"):
        compile_bundle(bundle)

@pytest.mark.parametrize('producer',["posetrak.pyav-native-order.v1","sync-device.pyav-native-order.v1"])
def test_native_producer_identity_is_explicit_and_preserved(bundle,producer):
    request,result,args=bundle
    result['videos'][0]['file_producer']['name']=producer
    candidate=compile_bundle(bundle)
    ledger=candidate['time_map']['videos']['video']['ledger']
    assert ledger['decoder']==producer+'/pyav-test'
    assert candidate['selectable'] is False


def test_unknown_native_producer_is_refused(bundle):
    request,result,args=bundle
    result['videos'][0]['file_producer']['name']='unregistered.decoder'
    with pytest.raises(ValueError,match='Qualified native producer'):compile_bundle(bundle)

@pytest.mark.parametrize("exact_anchor", [True, False])
def test_predicted_gap_requirement_matches_native(bundle, exact_anchor):
    doc = compile_bundle(bundle)["time_map"]
    video = doc["videos"]["video"]
    interval = next(i for i in video["intervals"] if i["support_kind"] == "observed")
    first = interval["first_frame"]
    row = video["ledger"]["frames"][first]
    pts = float(Fraction(row["pts"]) * Fraction(row["time_base"]))
    interval.update(
        end_frame=first + 1,
        support_kind="predicted",
        tested_distance_limit_s=1.0,
        anchor_pts_s=[pts - 1, pts if exact_anchor else pts + 1],
    )
    video["intervals"] = [interval]
    if exact_anchor:
        TimeMap(doc)
    else:
        with pytest.raises(ValueError, match="Bracketed predictions require a tested gap limit"):
            TimeMap(doc)
    binary = os.environ.get("POSETRAK_TIME_MAP_CONFORMANCE")
    if binary:
        native = subprocess.run(
            [binary], input=json.dumps([dict(document=doc, queries=[])]),
            text=True, capture_output=True,
        )
        if exact_anchor:
            assert native.returncode == 0, native.stderr
        else:
            assert "Bracketed predictions require a tested gap limit" in native.stderr

@pytest.mark.parametrize("case", [
    "fractional", "huge", "nan", "infinite", "negative", "reversed",
    "duplicate", "overlap", "unknown_support", "wrong_limits", "capability",
])
def test_malformed_interval_documents_rejected_by_both_readers(bundle, case):
    doc = compile_bundle(bundle)["time_map"]
    video = doc["videos"]["video"]
    interval = next(row for row in video["intervals"] if row["support_kind"] == "observed")
    video["intervals"] = [interval]
    if case == "fractional":
        interval["first_frame"] += .5
    elif case == "huge":
        interval["end_frame"] = 2**32 + interval["end_frame"]
    elif case in {"nan", "infinite"}:
        interval["anchor_pts_s"] = [float("nan" if case == "nan" else "inf")]
    elif case == "negative":
        interval["first_frame"] = -1
    elif case == "reversed":
        interval["end_frame"] = interval["first_frame"]
    elif case == "duplicate":
        video["intervals"].append(dict(interval))
    elif case == "overlap":
        video["intervals"].append(dict(interval, first_frame=interval["end_frame"] - 1))
    elif case == "unknown_support":
        interval["support_kind"] = "future"
    elif case == "wrong_limits":
        interval.update(support_kind="predicted", anchor_pts_s=[1.0])
    elif case == "capability":
        doc.setdefault("required_capabilities", []).append("unknown-required-capability")
    with pytest.raises(ValueError):
        TimeMap(doc)
    binary = os.environ.get("POSETRAK_TIME_MAP_CONFORMANCE")
    if binary:
        native = subprocess.run(
            [binary], input=json.dumps([dict(document=doc, queries=[])]),
            text=True, capture_output=True,
        )
        assert native.returncode != 0

def test_wire_extensions_remain_readable_in_both_readers(bundle):
    doc = compile_bundle(bundle)["time_map"]
    doc["videos"]["video"]["intervals"][0]["future_metadata"] = {"extension": True}
    TimeMap(doc)
    binary = os.environ.get("POSETRAK_TIME_MAP_CONFORMANCE")
    if binary:
        native = subprocess.run(
            [binary], input=json.dumps([dict(document=doc, queries=[])]),
            text=True, capture_output=True,
        )
        assert native.returncode == 0, native.stderr
