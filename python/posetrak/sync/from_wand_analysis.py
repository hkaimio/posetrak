# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Validate native multi-bank wand evidence and compile non-selectable candidates.

The caller supplies independently resolved capture sources. No optional decoder,
media reader, database or capture daemon is imported at this boundary.
"""
from copy import deepcopy
from fractions import Fraction
import hashlib
import math

import numpy as np

from .from_analysis import fingerprint, REQUIRED_CAPABILITIES
from .time_map import TimeMap
from .wire import make_ledger

RESULT_SCHEMA = "sync-device.wand-decode-result.v1"
CANDIDATE_SCHEMA = "posetrak.wand-sync-candidate.v1"
ALGORITHM = "rigid-wand-row-clock-v2"
STATES = ("fine_decoded", "ambiguous", "coarse_only", "not_found")


def require(value, message):
    if not value:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def array(value, shape, kind, name):
    result = np.asarray(value)
    require(result.shape == shape and result.dtype.kind in kind, "Invalid " + name)
    return result


def camera_model(value):
    value = deepcopy(value)
    dist = np.asarray(value["distortion"])
    require(dist.ndim == 1 or (dist.ndim == 2 and 1 in dist.shape), "Invalid OpenCV distortion vector")
    value["distortion"] = dist.reshape(-1).tolist()
    value.setdefault("readout_ms", None)
    value.setdefault("provenance", "unspecified")
    return value


def numeric_fingerprint(values):
    """Bind array payloads as well as their JSON summaries to candidate identity."""
    digest = hashlib.sha256()
    for video, arrays in sorted(values.items()):
        for name, value in sorted(arrays.items()):
            a = np.ascontiguousarray(value)
            digest.update(fingerprint([video, name, a.dtype.str, list(a.shape)]).encode())
            digest.update(a.tobytes())
    return digest.hexdigest()


def _target(value):
    require(value.get("schema") == "sync-device.wand-target.v1"
            and value.get("waveform") == "ring12-prbs17-32ms", "Unsupported wand target/waveform")
    require(bool(value.get("id")) and bool(value.get("dictionary")), "Target identity/dictionary required")
    markers = value.get("markers", [])
    ids = [m["id"] for m in markers]
    require(ids and all(type(i) is int and i >= 0 for i in ids)
            and len(set(ids)) == len(ids), "Distinct marker identities required")
    for marker in markers:
        q = array(marker["corners"], (4, 3), "if", "marker corners")
        require(np.isfinite(q).all() and np.linalg.norm(np.cross(q[3]-q[0], q[1]-q[0])) > 1e-10,
                "Invalid marker geometry")
    banks = value.get("banks", [])
    bid = [b["id"] for b in banks]
    require(bid and bid == sorted(bid) and len(set(bid)) == len(bid)
            and all(type(i) is int and i > 0 for i in bid), "Ordered distinct bank identities required")
    require(len({b["marker_id"] for b in banks}) == len(banks), "Distinct bank face markers required")
    for bank in banks:
        q = array(bank["points"], (14, 3), "if", "fourteen LED centres")
        require(bank["marker_id"] in ids and np.isfinite(q).all()
                and np.min(np.linalg.norm(np.diff(q, axis=0), axis=1)) > 1e-6, "Invalid LED geometry")
    return bid


def _index(index, video):
    n = video["native_frame_count"]
    require(type(n) is int and n >= 2, "Complete native index required")
    ordinals = array(index["ordinals"], (n,), "iu", "native ordinals")
    pts = array(index["pts"], (n,), "iu", "native PTS")
    domains = array(index["domains"], (n,), "iu", "native domains")
    nums = array(index["time_base_numerators"], (n,), "iu", "time-base numerators")
    dens = array(index["time_base_denominators"], (n,), "iu", "time-base denominators")
    require(np.array_equal(ordinals, np.arange(n)) and (nums > 0).all() and (dens > 0).all(),
            "Incomplete native index or invalid time base")
    rows, times, native = [], [], []
    previous, domain = None, -1
    for i in range(n):
        d, p = int(domains[i]), int(pts[i])
        require(-(2**63) < p < 2**63, "Native PTS outside signed range")
        tb = Fraction(int(nums[i]), int(dens[i])); t = p*tb
        if d != domain:
            require(d == domain+1, "Invalid native domain sequence")
            if native:
                native[-1].update(end_frame=i, last_pts=rows[-1][1], last_time_base=rows[-1][2])
            native.append(dict(pts_segment=d, first_frame=i, first_pts=p, first_time_base=str(tb)))
            previous, domain = None, d
        require(previous is None or t > previous, "Non-increasing native PTS")
        previous = t
        rows.append([i, p, str(tb), d]); times.append(float(t))
    native[-1].update(end_frame=n, last_pts=rows[-1][1], last_time_base=rows[-1][2])
    require(video["frame_index_fingerprint"] == fingerprint(dict(frames=rows)), "Native index fingerprint mismatch")
    require(video["native_domains"] == native, "Native domain bounds mismatch")
    frames = [dict(ordinal=i, pts=p, time_base=tb, pts_segment=d) for i, p, tb, d in rows]
    producer = video.get("file_producer", {})
    require(producer.get("name") == "sync-device.pyav-native-order.v1"
            and producer.get("image_transform") == "native-v1" and bool(producer.get("pyav")),
            "Qualified native producer required")
    ledger = make_ledger(video["source_sha256"], frames,
                         decoder=producer["name"]+"/pyav-"+producer["pyav"])
    return ledger, np.asarray(times), domains


def _clock(clock, video, banks, diagnostics, *, validated):
    require(finite(clock.get("rate")) and clock["rate"] > 0 and finite(clock.get("offset_s")),
            "Invalid affine clock")
    height = video["camera_model"]["height"]
    require(clock["reference"] == dict(kind="wand-image-row-model", native_y=height/2,
            native_height=height, coordinates="native-distorted-pixels"), "Unexpected joint timing reference")
    contributors = clock.get("contributors", [])
    ids = [c["bank"] for c in contributors]
    require(ids and len(ids) == len(set(ids)) and set(ids) <= set(banks), "Invalid clock contributors")
    for c in contributors:
        order = c["physical_order"]
        require(order in (list(range(14)), list(reversed(range(14))))
                and all(type(i) is int for i in order), "Invalid physical LED order/roles")
        d = diagnostics[str(c["bank"])]
        require(d.get("status") == "modeled" and d.get("physical_order") == order,
                "Contributor/bank diagnostics mismatch")
    u = clock["uncertainty"]
    require(u.get("covariance") is None and u.get("systematic_status") == "unknown"
            and u.get("physical_accuracy_bound_s") is None, "Image evidence cannot certify physical uncertainty")
    response = clock["response"]
    require(type(response.get("optimizer_success")) is bool
            and (not validated or response["optimizer_success"])
            and response.get("rate") == clock["rate"]
            and math.isclose(response["offset_ms"]/1000, clock["offset_s"], abs_tol=1e-12)
            and response.get("reference_row") == .5, "Clock/response mismatch")
    require(finite(response.get("readout_ms")) and 0 <= response["readout_ms"] <= 12
            and finite(response.get("exposure_ms")) and .5 <= response["exposure_ms"] <= 11.5,
            "Invalid effective row response")
    require(response.get("bank_indices") == {str(b): i for i, b in enumerate(ids)}, "Response contributor order mismatch")
    require(len(response.get("gammas", [])) == len(ids)
            and all(finite(g) and g > 0 for g in response["gammas"]), "Invalid bank responses")
    return ids


def _evidence(domain, video, values, times, native_domains, banks):
    d = domain["pts_segment"]; prefix = f"domain{d}_"
    keys = {k[len(prefix):] for k in values if k.startswith(prefix)}
    if not keys:
        require(not domain["evidence_ranges"] and domain["clock"] is None
                and domain["status"] != "fine_decoded", "Fine outcome requires per-frame evidence")
        return
    require(keys == {"ordinals", "domains", "times", "training", "shape_accepted",
                     "phase_residual_ms", "reliable", "support_code"}, "Unexpected evidence arrays")
    e = {k: np.asarray(values[prefix+k]) for k in keys}
    n = len(e["ordinals"]); shape = (n, len(banks))
    ords = array(e["ordinals"], (n,), "iu", "evidence ordinals")
    require(n > 0 and (ords < len(times)).all() and (ords >= 0).all()
            and (np.diff(ords.astype(np.int64)) > 0).all(), "Invalid evidence addresses")
    ds = array(e["domains"], (n,), "iu", "evidence domains")
    t = array(e["times"], (n,), "f", "evidence times")
    require((ds == d).all() and np.array_equal(ds, native_domains[ords])
            and np.isfinite(t).all() and np.allclose(t, times[ords], rtol=0, atol=1e-10),
            "Evidence/native frame mismatch")
    train = array(e["training"], (n,), "b", "training roles")
    accepted = array(e["shape_accepted"], shape, "b", "shape acceptance")
    reliable = array(e["reliable"], shape, "b", "reliability")
    phase = array(e["phase_residual_ms"], shape, "f", "phase residuals")
    code = array(e["support_code"], (n,), "iu", "support codes")
    require(np.isin(code, [0, 1, 2]).all() and np.isfinite(phase[accepted]).all()
            and (abs(phase[accepted]) <= 6.000001).all(), "Invalid phase/support evidence")
    require((~reliable | (accepted & (abs(phase) <= 1))).all()
            and np.array_equal(code == 1, reliable.any(1)), "Fabricated observed support")
    selected = np.zeros(n, int); roles = np.zeros(n, bool)
    expected = np.zeros(len(times), bool)
    for w in video["windows"]:
        if w["pts_segment"] == d:
            mask = (t >= w["start_s"]-1e-10) & (t < w["end_s"]-1e-10)
            selected += mask; roles[mask] = w["role"] == "train"
            expected |= (native_domains == d) & (times >= w["start_s"]-1e-10) & (times < w["end_s"]-1e-10)
    require((selected == 1).all() and np.array_equal(train, roles)
            and np.array_equal(ords, np.flatnonzero(expected)), "Evidence window/role mismatch")
    ranges = []
    for ordinal, c in zip(ords, code):
        reason = ("no_usable_phase", "observed", "contradiction")[int(c)]
        if ranges and ranges[-1]["end_frame"] == ordinal and ranges[-1]["reason"] == reason:
            ranges[-1]["end_frame"] = int(ordinal)+1
        else:
            ranges.append(dict(first_frame=int(ordinal), end_frame=int(ordinal)+1, pts_segment=d, reason=reason))
    require(domain["evidence_ranges"] == ranges, "Evidence ranges disagree with frame support")
    quality = domain.get("quality", {})
    require(quality.get("observed_frames") == int((code == 1).sum())
            and quality.get("contradiction_frames") == int((code == 2).sum()), "Evidence counts mismatch")
    if domain["clock"] is None:
        return
    raw = np.full(n, np.nan); disagreement = np.zeros(n, bool)
    for i in range(n):
        v = phase[i, accepted[i]]
        if len(v):
            unwrapped = v[0]+(v-v[0]+6) % 12-6
            raw[i] = (np.median(unwrapped)+6) % 12-6
            disagreement[i] = np.max(abs((v[:, None]-v[None, :]+6) % 12-6)) > 1
    require(not reliable[disagreement].any(), "Contradictory banks cannot supply observed support")
    contributors = {c["bank"] for c in domain["clock"]["contributors"]}
    require(not accepted[:, [b not in contributors for b in banks]].any(), "Evidence from an unmodeled bank")
    val = ~train & np.isfinite(raw); errors = raw[val]; summary = domain["validation"]
    require(len(errors) >= 30 and np.ptp(t[val]) >= 3, "Insufficient held-out fine evidence")
    percentiles = np.quantile(abs(errors), [.5, .95])
    require(percentiles[1] <= 1 and np.allclose(summary["raw_abs_residual_p50_p95_ms"], percentiles, rtol=0, atol=1e-9)
            and summary["shape_accepted_frames"] == int(val.sum())
            and math.isclose(summary["span_s"], float(np.ptp(t[val])), abs_tol=1e-9)
            and summary["raw_over_1ms_frames"] == int((abs(errors) > 1).sum())
            and summary["bank_contradiction_frames"] == int((~train & disagreement).sum()),
            "Held-out diagnostics mismatch")
    cycle = summary["coarse_cycle"]
    hypotheses = cycle.get("hypotheses", [])
    require(cycle.get("separated") is True and type(cycle.get("distinct_symbols")) is int
            and cycle["distinct_symbols"] >= 24 and len(hypotheses) == 9,
            "Fine clock requires separated coarse evidence")
    scores = [h["agreement"] for h in hypotheses]
    shifts = [h["shift_ms"] for h in hypotheses]
    require(all(finite(s) and 0 <= s <= 1 for s in scores) and scores == sorted(scores, reverse=True)
            and all(type(s) is int for s in shifts) and set(shifts) == set(range(-48, 49, 12))
            and shifts[0] == cycle["best_shift_ms"] == 0 and scores[0] >= .95
            and finite(cycle.get("margin")) and cycle["margin"] >= .05
            and math.isclose(cycle["margin"], scores[0]-scores[1], abs_tol=1e-9), "Invalid coarse cycle diagnostics")


def validate_wand_bundle(request, result, *, sources, indexes, evidence):
    """Validate a decoded bundle against independently resolved capture inputs.

    sources maps video IDs to host source SHA256, camera/chapter/mode identity and
    resolved camera_model. indexes/evidence are numeric mappings, not file paths.
    Artifact authentication and media hashing remain the host's responsibility.
    """
    try:
        return _validate(request, result, sources, indexes, evidence)
    except (KeyError, TypeError, IndexError, OverflowError) as error:
        raise ValueError("Malformed wand bundle: " + str(error)) from error


def _validate(request, result, sources, indexes, evidence):
    fingerprint(request); fingerprint(result)
    require(request.get("schema") == "sync-device.wand-decode-request.v1"
            and result.get("schema") == RESULT_SCHEMA and result.get("complete") is True
            and result.get("algorithm") == ALGORITHM and result.get("admission") == "diagnostic_only",
            "Unsupported diagnostic wand protocol/algorithm")
    require(result.get("request_sha256") == fingerprint(request), "Decoder request fingerprint mismatch")
    target = deepcopy(request["target"])
    target.setdefault("provenance", "unspecified")
    for field in ("markers", "banks"):
        target[field] = sorted(target[field], key=lambda v: v["id"])
    require(sha(result.get("target_sha256")) and result["target_sha256"] == fingerprint(result["target"])
            and result["target"] == target, "Target fingerprint mismatch")
    banks = _target(result["target"])
    defaults = dict(scan_interval_s=.25, window_s=6., training_fraction=.6, training_windows=3,
                    validation_windows=2, min_cores=3, patch_size=7, use_roi=True)
    require(set(request.get("options", {})) <= set(defaults), "Unknown decoder options")
    defaults.update(request.get("options", {}))
    require(result.get("options") == defaults, "Decoder options mismatch")
    require(all(finite(defaults[k]) for k in ("scan_interval_s", "window_s", "training_fraction"))
            and 0 < defaults["scan_interval_s"] <= 1 and defaults["window_s"] >= 4
            and .3 <= defaults["training_fraction"] <= .75
            and all(type(defaults[k]) is int and defaults[k] > 0
                    for k in ("training_windows", "validation_windows", "min_cores"))
            and type(defaults["patch_size"]) is int and defaults["patch_size"] >= 3
            and defaults["patch_size"] % 2 == 1 and type(defaults["use_roi"]) is bool, "Invalid decoder options")
    require(isinstance(request.get("emission_group_id"), str) and request["emission_group_id"]
            and result.get("emission_group_id") == request["emission_group_id"]
            and "run_id" in request and "run_id" in result and result["run_id"] == request["run_id"]
            and (request["run_id"] is None or (isinstance(request["run_id"], str) and request["run_id"])),
            "Emission identity mismatch")
    require(result["timeline"] == dict(kind="beacon-relative", units="seconds", absolute_time_verified=False,
            repeated_waveform_period_s=12582.816, whole_waveform_cycle_known=False), "Unsupported emission timeline")
    requested = {v["video_id"]: v for v in request["videos"]}
    videos = result["videos"]
    require(requested and len(requested) == len(request["videos"])
            and len(videos) == len(requested) and len({v["video_id"] for v in videos}) == len(videos)
            and {v["video_id"] for v in videos} == set(requested)
            and set(sources) == set(indexes) == set(evidence) == set(requested), "Distinct complete source outcomes required")
    require(sha(result.get("detector_fingerprint")), "Detector provenance required")
    chapters = {}; ledgers = {}
    for video in videos:
        vid = video["video_id"]; r = requested[vid]; source = sources[vid]
        require(isinstance(vid, str) and vid and isinstance(video["camera_id"], str) and video["camera_id"],
                "Source/camera identities required")
        require(sha(video["source_sha256"]) and source["sha256"] == video["source_sha256"], "Source fingerprint mismatch")
        for field in ("camera_id", "chapter_index"):
            require(video[field] == r[field] == source[field], "Source camera/chapter/calibration mismatch")
        require(video["camera_model"] == camera_model(r["camera_model"]) == camera_model(source["camera_model"]),
                "Source camera/chapter/calibration mismatch")
        require(type(video["chapter_index"]) is int and video["chapter_index"] >= 0
                and bool(source.get("mode_id")) and isinstance(source.get("mode"), dict)
                and source["mode"], "Explicit chapter and native camera mode required")
        c = video["camera_model"]
        require(type(c["width"]) is int and c["width"] > 0 and type(c["height"]) is int and c["height"] > 0
                and c["coordinates"] == "native-distorted-pixels" and bool(c["id"]), "Native camera model required")
        k = array(c["K"], (3, 3), "if", "camera matrix")
        dist = np.asarray(c["distortion"])
        require(np.isfinite(k).all() and k[0, 0] > 0 and k[1, 1] > 0 and np.allclose(k[2], [0, 0, 1])
                and dist.ndim == 1 and len(dist) in (4, 5, 8, 12, 14) and np.isfinite(dist).all(), "Invalid intrinsics")
        chapters.setdefault(video["camera_id"], []).append(video["chapter_index"])
        ledger, times, domains = _index(indexes[vid], video); ledgers[vid] = ledger
        expected_domains = sorted(set(map(int, domains)))
        require([d["pts_segment"] for d in video["domains"]] == expected_domains, "Missing/duplicate domain outcomes")
        for i, w in enumerate(video["windows"]):
            require(type(w["pts_segment"]) is int and w["pts_segment"] in expected_domains
                    and finite(w["start_s"]) and finite(w["end_s"]) and w["start_s"] < w["end_s"]
                    and w["role"] in ("train", "validation"), "Invalid selected window")
            require(all(w["pts_segment"] != p["pts_segment"] or w["end_s"] <= p["start_s"]
                        or w["start_s"] >= p["end_s"] for p in video["windows"][:i]), "Overlapping training/validation windows")
        allowed = set()
        for domain in video["domains"]:
            require(type(domain["pts_segment"]) is int and domain["status"] in STATES
                    and (domain["clock"] is not None) == (domain["status"] == "fine_decoded"),
                    "Domain clock/status mismatch")
            for name in ("clock", "candidate_clock"):
                if domain.get(name) is not None:
                    _clock(domain[name], video, banks, domain["banks"], validated=domain["status"] == "fine_decoded")
            if domain["clock"] is not None:
                require(domain["clock"] == domain.get("candidate_clock") and domain.get("bank_bias_status") == "uncalibrated",
                        "Joint model/bank uncertainty mismatch")
            prefix = f'domain{domain["pts_segment"]}_'
            allowed.update(k for k in evidence[vid] if k.startswith(prefix))
            _evidence(domain, video, evidence[vid], times, domains, banks)
        require(allowed == set(evidence[vid]), "Evidence contains an unknown PTS domain")
        status = next((s for s in STATES[:-1] if any(d["status"] == s for d in video["domains"])), "not_found")
        require(video["status"] == status, "Video/domain status mismatch")
    for camera in chapters:
        order = [v["chapter_index"] for v in request["videos"] if v["camera_id"] == camera]
        require(order == list(range(len(order))), "Chapters must be explicitly ordered and contiguous")
    return ledgers


def compile_wand_candidate(request, result, *, sources, indexes, evidence, capture_id, epoch_shift_s=0.):
    """Compile observed support only, with no persistence or selection authority."""
    require(isinstance(capture_id, str) and capture_id and finite(epoch_shift_s), "Capture and finite epoch shift required")
    ledgers = validate_wand_bundle(request, result, sources=sources, indexes=indexes, evidence=evidence)
    payloads = dict(indexes_sha256=numeric_fingerprint(indexes), evidence_sha256=numeric_fingerprint(evidence))
    identity = fingerprint(dict(result=result, sources=sources, capture_id=capture_id, epoch_shift_s=epoch_shift_s,
                                compiler="wand-observed-only-v1", **payloads))
    provenance = dict(capture_id=capture_id, emission_group_id=result["emission_group_id"], run_id=result["run_id"],
                      epoch_shift_s=epoch_shift_s, target_sha256=result["target_sha256"], analysis_sha256=fingerprint(result),
                      request_sha256=result["request_sha256"], algorithm=result["algorithm"], candidate_id=identity,
                      admission="diagnostic_only", physical_accuracy_verified=False, **payloads)
    document = dict(schema="posetrak.time-map.v1", required_capabilities=list(REQUIRED_CAPABILITIES),
                    policy=dict(id="wand-observed-only-v1", allow_interpolation=False, allow_extrapolation=False,
                                allow_reference_approximation=False, allow_coarse=False),
                    provenance=provenance, videos={})
    for video in result["videos"]:
        vid = video["video_id"]; models = []; spans = []
        for domain in video["domains"]:
            clock = domain["clock"]; mid = f'wand-domain-{domain["pts_segment"]}'
            if clock is not None:
                ref = dict(id="wand-joint:"+fingerprint(dict(group=result["emission_group_id"], run=result["run_id"],
                           target=result["target_sha256"])), kind="wand-image-row-model", location=[video["camera_model"]["width"]/2,
                           video["camera_model"]["height"]/2], calibration_status="image-derived-unverified",
                           emission_group_id=result["emission_group_id"], run_id=result["run_id"],
                           native_reference=deepcopy(clock["reference"]), contributors=deepcopy(clock["contributors"]))
                models.append(dict(id=mid, pts_segment=domain["pts_segment"], source_kind="optical", rate=clock["rate"],
                    offset_s=clock["offset_s"]+epoch_shift_s, reference=ref, uncertainty=deepcopy(clock["uncertainty"]),
                    effective_image_response=deepcopy(clock["response"]), bank_bias_status=domain["bank_bias_status"]))
            for span in domain["evidence_ranges"]:
                item = dict(first_frame=span["first_frame"], end_frame=span["end_frame"])
                if clock is not None and span["reason"] == "observed":
                    item.update(model_id=mid, support="observed-supported", evidence="optical_fine")
                else:
                    item.update(support="invalid", reason=span["reason"] if clock is not None else domain["status"])
                spans.append(item)
        intervals = []; last = 0
        for span in sorted(spans, key=lambda s: s["first_frame"]):
            require(last <= span["first_frame"], "Overlapping domain evidence")
            if last < span["first_frame"]:
                intervals.append(dict(first_frame=last, end_frame=span["first_frame"], support="invalid", reason="unselected"))
            intervals.append(span); last = span["end_frame"]
        if last < video["native_frame_count"]:
            intervals.append(dict(first_frame=last, end_frame=video["native_frame_count"], support="invalid", reason="unselected"))
        document["videos"][vid] = dict(camera_id=video["camera_id"], source_sha256=video["source_sha256"],
            mode_id=sources[vid]["mode_id"], mode_fingerprint=fingerprint(sources[vid]["mode"]),
            outcome=video["status"], ledger=ledgers[vid], models=models, intervals=intervals,
            camera_model=deepcopy(video["camera_model"]), chapter_index=video["chapter_index"])
    TimeMap(document)
    return dict(schema=CANDIDATE_SCHEMA, id=identity, capture_id=capture_id, admission="diagnostic_only",
                selectable=False, qualification_required=["capture-connectivity", "relative-reference", "coverage-policy"],
                time_map=document)
