# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Validate native multi-bank wand evidence and compile non-selectable candidates.

The caller supplies independently resolved capture sources. No optional decoder,
media reader, database or capture daemon is imported at this boundary.
"""

from copy import deepcopy
from bisect import bisect_left, bisect_right
from fractions import Fraction
import hashlib
import math
from types import MappingProxyType

import numpy as np

from .from_analysis import fingerprint, REQUIRED_CAPABILITIES
from .time_map import TimeMap
from .values import NATIVE_VIEWS
from .wire import finite, make_ledger, require

RESULT_SCHEMA = "sync-device.wand-decode-result.v1"
CANDIDATE_SCHEMA = "posetrak.wand-sync-candidate.v1"
ALGORITHM = "rigid-wand-row-clock-v2"
STATES = ("fine_decoded", "ambiguous", "coarse_only", "not_found")

# These coarse limits check the producer's declared hypothesis search and scores.
# They do not regenerate PRBS observations or independently acquire the clock.
V2_COARSE_AGREEMENT_MIN = 0.95
V2_COARSE_MARGIN_MIN = 0.05
V2_COARSE_SYMBOLS_MIN = 24
V2_COARSE_SHIFTS_MS = tuple(range(-48, 49, 12))
V2_COARSE_HYPOTHESIS_COUNT = 9

# These limits check saved residuals, support masks and held-out summaries.
# They do not rerun LED localization, response fitting or image-phase decoding.
V2_HELD_OUT_FRAMES_MIN = 30
V2_HELD_OUT_SPAN_MIN_S = 3.0
V2_HELD_OUT_P95_MAX_MS = 1.0
V2_PHASE_GATE_MS = 6.0
V2_PHASE_TOLERANCE_MS = 0.000001
V2_RING_PERIOD_MS = 12.0
V2_OBSERVED_GATE_MS = 1.0

# These bounds check fitted response metadata, not physical sensor calibration.
V2_READOUT_RANGE_MS = (0.0, 12.0)
V2_EXPOSURE_RANGE_MS = (0.5, 11.5)

# These options check reproducible request/result configuration, not whether
# the producer chose scientifically sufficient frames for an arbitrary capture.
V2_DEFAULT_OPTIONS = MappingProxyType(
    dict(
        scan_interval_s=0.25,
        window_s=6.0,
        training_fraction=0.6,
        training_windows=3,
        validation_windows=2,
        min_cores=3,
        patch_size=7,
        use_roi=True,
    )
)
V2_COVERAGE_PROFILES = MappingProxyType(
    {"stop-aware-v2": MappingProxyType(dict(coverage_extra_frames=960))}
)
V2_SCAN_INTERVAL_MAX_S = 1.0
V2_WINDOW_MIN_S = 4.0
V2_TRAINING_FRACTION_RANGE = (0.3, 0.75)
V2_PATCH_SIZE_MIN = 3

# A domain without a fine clock gets a coarse clock from the wand's code locks in its training windows.
# The code is read on a 1 ms grid. Measured against fine clocks of the same cameras, single locks lie
# -2 to +6 ms from the fine clock (a common bias of about +2 ms, partly the mid-image reference row
# against a 3.8 ms readout), and a clock of the median lock at nominal rate stays within 1.6-6.1 ms of
# the fine clock over 2.5 min takes. Locks must come from two windows and agree to the 8 ms that already
# joins banks of one camera. Its stated tolerance is 5 ms near the locks and grows by the clock drift
# the nominal rate leaves out: measured GoPro clocks run at -2 to -10 ppm and an action camera at
# +36 to +38 ppm, so the bound is 50 ppm.
COARSE_MIN_WINDOWS = 2
COARSE_MAX_SPREAD_S = 0.008
COARSE_TOLERANCE_S = 0.005
COARSE_DRIFT_BOUND = 50e-6
# A lock counted for a coarse clock or its check: the bounds of a confident independent acquisition.
COARSE_LOCK_AGREEMENT_MIN = 0.9
COARSE_LOCK_MARGIN_MIN = 0.1

ALGORITHM_CHECKS = MappingProxyType(
    {
        ALGORITHM: MappingProxyType(
            dict(
                coarse_agreement_min=V2_COARSE_AGREEMENT_MIN,
                coarse_margin_min=V2_COARSE_MARGIN_MIN,
                coarse_symbols_min=V2_COARSE_SYMBOLS_MIN,
                coarse_shifts_ms=V2_COARSE_SHIFTS_MS,
                coarse_hypothesis_count=V2_COARSE_HYPOTHESIS_COUNT,
                held_out_frames_min=V2_HELD_OUT_FRAMES_MIN,
                held_out_span_min_s=V2_HELD_OUT_SPAN_MIN_S,
                held_out_p95_max_ms=V2_HELD_OUT_P95_MAX_MS,
                phase_gate_ms=V2_PHASE_GATE_MS,
                phase_tolerance_ms=V2_PHASE_TOLERANCE_MS,
                ring_period_ms=V2_RING_PERIOD_MS,
                observed_gate_ms=V2_OBSERVED_GATE_MS,
                readout_range_ms=V2_READOUT_RANGE_MS,
                exposure_range_ms=V2_EXPOSURE_RANGE_MS,
                default_options=V2_DEFAULT_OPTIONS,
                coverage_profiles=V2_COVERAGE_PROFILES,
                scan_interval_max_s=V2_SCAN_INTERVAL_MAX_S,
                window_min_s=V2_WINDOW_MIN_S,
                training_fraction_range=V2_TRAINING_FRACTION_RANGE,
                patch_size_min=V2_PATCH_SIZE_MIN,
            )
        )
    }
)


def sha(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def array(value, shape, kind, name):
    result = np.asarray(value)
    require(result.shape == shape and result.dtype.kind in kind, "Invalid " + name)
    return result


def camera_model(value):
    value = deepcopy(value)
    dist = np.asarray(value["distortion"])
    require(
        dist.ndim == 1 or (dist.ndim == 2 and 1 in dist.shape),
        "Invalid OpenCV distortion vector",
    )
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
            digest.update(
                fingerprint([video, name, a.dtype.str, list(a.shape)]).encode()
            )
            digest.update(a.tobytes())
    return digest.hexdigest()


def _target(value):
    require(
        value.get("schema") == "sync-device.wand-target.v1"
        and value.get("waveform") == "ring12-prbs17-32ms",
        "Unsupported wand target/waveform",
    )
    require(
        bool(value.get("id")) and bool(value.get("dictionary")),
        "Target identity/dictionary required",
    )
    markers = value.get("markers", [])
    ids = [m["id"] for m in markers]
    require(
        ids
        and all(type(i) is int and i >= 0 for i in ids)
        and len(set(ids)) == len(ids),
        "Distinct marker identities required",
    )
    for marker in markers:
        q = array(marker["corners"], (4, 3), "if", "marker corners")
        require(
            np.isfinite(q).all()
            and np.linalg.norm(np.cross(q[3] - q[0], q[1] - q[0])) > 1e-10,
            "Invalid marker geometry",
        )
    banks = value.get("banks", [])
    bid = [b["id"] for b in banks]
    require(
        bid
        and bid == sorted(bid)
        and len(set(bid)) == len(bid)
        and all(type(i) is int and i > 0 for i in bid),
        "Ordered distinct bank identities required",
    )
    require(
        len({b["marker_id"] for b in banks}) == len(banks),
        "Distinct bank face markers required",
    )
    for bank in banks:
        q = array(bank["points"], (14, 3), "if", "fourteen LED centres")
        require(
            bank["marker_id"] in ids
            and np.isfinite(q).all()
            and np.min(np.linalg.norm(np.diff(q, axis=0), axis=1)) > 1e-6,
            "Invalid LED geometry",
        )
    return bid


def _index(index, video, rotation):
    n = video["native_frame_count"]
    require(type(n) is int and n >= 2, "Complete native index required")
    ordinals = array(index["ordinals"], (n,), "iu", "native ordinals")
    pts = array(index["pts"], (n,), "iu", "native PTS")
    domains = array(index["domains"], (n,), "iu", "native domains")
    nums = array(index["time_base_numerators"], (n,), "iu", "time-base numerators")
    dens = array(index["time_base_denominators"], (n,), "iu", "time-base denominators")
    require(
        np.array_equal(ordinals, np.arange(n))
        and (nums > 0).all()
        and (dens > 0).all(),
        "Incomplete native index or invalid time base",
    )
    rows, times, native = [], [], []
    previous, domain = None, -1
    for i in range(n):
        d, p = int(domains[i]), int(pts[i])
        require(-(2**63) < p < 2**63, "Native PTS outside signed range")
        tb = Fraction(int(nums[i]), int(dens[i]))
        t = p * tb
        if d != domain:
            require(d == domain + 1, "Invalid native domain sequence")
            if native:
                native[-1].update(
                    end_frame=i, last_pts=rows[-1][1], last_time_base=rows[-1][2]
                )
            native.append(
                dict(pts_segment=d, first_frame=i, first_pts=p, first_time_base=str(tb))
            )
            previous, domain = None, d
        require(previous is None or t > previous, "Non-increasing native PTS")
        previous = t
        rows.append([i, p, str(tb), d])
        times.append(float(t))
    native[-1].update(end_frame=n, last_pts=rows[-1][1], last_time_base=rows[-1][2])
    require(
        video["frame_index_fingerprint"] == fingerprint(dict(frames=rows)),
        "Native index fingerprint mismatch",
    )
    require(video["native_domains"] == native, "Native domain bounds mismatch")
    frames = [
        dict(ordinal=i, pts=p, time_base=tb, pts_segment=d) for i, p, tb, d in rows
    ]
    producer = video.get("file_producer", {})
    require(
        producer.get("name") in ("sync-device.pyav-native-order.v1", "posetrak.pyav-native-order.v1")
        and producer.get("image_transform") == "native-v1"
        and bool(producer.get("pyav")),
        "Qualified native producer required",
    )
    ledger = make_ledger(
        video["source_sha256"],
        frames,
        decoder=producer["name"] + "/pyav-" + producer["pyav"],
        transform_id=NATIVE_VIEWS[rotation],
    )
    return ledger, np.asarray(times), domains


def _check_clock(clock, video, banks, diagnostics, checks, *, validated):
    require(
        finite(clock.get("rate"))
        and clock["rate"] > 0
        and finite(clock.get("offset_s")),
        "Invalid affine clock",
    )
    # The sensor rows of a picture turned by a quarter run along its columns.
    quarter = video.get("image_rotation_deg", 0) in (90, 270)
    height = video["camera_model"]["width" if quarter else "height"]
    require(
        clock["reference"]
        == dict(
            kind="wand-image-row-model",
            native_y=height / 2,
            native_height=height,
            coordinates="native-distorted-pixels",
        ),
        "Unexpected joint timing reference",
    )
    contributors = clock.get("contributors", [])
    ids = [c["bank"] for c in contributors]
    require(
        ids and len(ids) == len(set(ids)) and set(ids) <= set(banks),
        "Invalid clock contributors",
    )
    for c in contributors:
        order = c["physical_order"]
        require(
            order in (list(range(14)), list(reversed(range(14))))
            and all(type(i) is int for i in order),
            "Invalid physical LED order/roles",
        )
        d = diagnostics[str(c["bank"])]
        require(
            d.get("status") == "modeled" and d.get("physical_order") == order,
            "Contributor/bank diagnostics mismatch",
        )
    u = clock["uncertainty"]
    require(
        u.get("covariance") is None
        and u.get("systematic_status") == "unknown"
        and u.get("physical_accuracy_bound_s") is None,
        "Image evidence cannot certify physical uncertainty",
    )
    response = clock["response"]
    require(
        type(response.get("optimizer_success")) is bool
        and (not validated or response["optimizer_success"])
        and response.get("rate") == clock["rate"]
        and math.isclose(response["offset_ms"] / 1000, clock["offset_s"], abs_tol=1e-12)
        and response.get("reference_row") == 0.5,
        "Clock/response mismatch",
    )
    require(
        finite(response.get("readout_ms"))
        and checks["readout_range_ms"][0]
        <= response["readout_ms"]
        <= checks["readout_range_ms"][1]
        and finite(response.get("exposure_ms"))
        and checks["exposure_range_ms"][0]
        <= response["exposure_ms"]
        <= checks["exposure_range_ms"][1],
        "Invalid effective row response",
    )
    require(
        response.get("bank_indices") == {str(b): i for i, b in enumerate(ids)},
        "Response contributor order mismatch",
    )
    require(
        len(response.get("gammas", [])) == len(ids)
        and all(finite(g) and g > 0 for g in response["gammas"]),
        "Invalid bank responses",
    )
    return ids


def _read_evidence(domain, values, times, native_domains, banks, checks):
    d = domain["pts_segment"]
    prefix = f"domain{d}_"
    keys = {k[len(prefix) :] for k in values if k.startswith(prefix)}
    if not keys:
        require(
            not domain["evidence_ranges"]
            and domain["clock"] is None
            and domain["status"] != "fine_decoded",
            "Fine outcome requires per-frame evidence",
        )
        return
    require(
        keys
        == {
            "ordinals",
            "domains",
            "times",
            "training",
            "shape_accepted",
            "phase_residual_ms",
            "reliable",
            "support_code",
        },
        "Unexpected evidence arrays",
    )
    e = {k: np.asarray(values[prefix + k]) for k in keys}
    n = len(e["ordinals"])
    shape = (n, len(banks))
    ords = array(e["ordinals"], (n,), "iu", "evidence ordinals")
    require(
        n > 0
        and (ords < len(times)).all()
        and (ords >= 0).all()
        and (np.diff(ords.astype(np.int64)) > 0).all(),
        "Invalid evidence addresses",
    )
    ds = array(e["domains"], (n,), "iu", "evidence domains")
    t = array(e["times"], (n,), "f", "evidence times")
    require(
        (ds == d).all()
        and np.array_equal(ds, native_domains[ords])
        and np.isfinite(t).all()
        and np.allclose(t, times[ords], rtol=0, atol=1e-10),
        "Evidence/native frame mismatch",
    )
    train = array(e["training"], (n,), "b", "training roles")
    accepted = array(e["shape_accepted"], shape, "b", "shape acceptance")
    reliable = array(e["reliable"], shape, "b", "reliability")
    phase = array(e["phase_residual_ms"], shape, "f", "phase residuals")
    code = array(e["support_code"], (n,), "iu", "support codes")
    require(
        np.isin(code, [0, 1, 2]).all()
        and np.isfinite(phase[accepted]).all()
        and (
            abs(phase[accepted])
            <= checks["phase_gate_ms"] + checks["phase_tolerance_ms"]
        ).all(),
        "Invalid phase/support evidence",
    )
    require(
        (~reliable | (accepted & (abs(phase) <= checks["observed_gate_ms"]))).all()
        and np.array_equal(code == 1, reliable.any(1)),
        "Fabricated observed support",
    )
    return e


def _check_evidence_windows(domain, video, e, times, native_domains):
    d = domain["pts_segment"]
    ords, train = e["ordinals"], e["training"]
    # Membership uses the canonical native index, including one-ULP half-open ends.
    t = times[ords]
    n = len(ords)
    selected = np.zeros(n, int)
    roles = np.zeros(n, bool)
    expected = np.zeros(len(times), bool)
    for w in video["windows"]:
        if w["pts_segment"] == d:
            mask = (t >= w["start_s"]) & (t < w["end_s"])
            selected += mask
            roles[mask] = w["role"] == "train"
            expected |= (
                (native_domains == d)
                & (times >= w["start_s"])
                & (times < w["end_s"])
            )
    require(
        (selected == 1).all()
        and np.array_equal(train, roles)
        and np.array_equal(ords, np.flatnonzero(expected)),
        "Evidence window/role mismatch",
    )


def _check_evidence_support(domain, e):
    d = domain["pts_segment"]
    ords, code = e["ordinals"], e["support_code"]
    ranges = []
    for ordinal, c in zip(ords, code):
        reason = ("no_usable_phase", "observed", "contradiction")[int(c)]
        if (
            ranges
            and ranges[-1]["end_frame"] == ordinal
            and ranges[-1]["reason"] == reason
        ):
            ranges[-1]["end_frame"] = int(ordinal) + 1
        else:
            ranges.append(
                dict(
                    first_frame=int(ordinal),
                    end_frame=int(ordinal) + 1,
                    pts_segment=d,
                    reason=reason,
                )
            )
    require(
        domain["evidence_ranges"] == ranges,
        "Evidence ranges disagree with frame support",
    )
    quality = domain.get("quality", {})
    require(
        quality.get("observed_frames") == int((code == 1).sum())
        and quality.get("contradiction_frames") == int((code == 2).sum()),
        "Evidence counts mismatch",
    )


def _raw_phase_summary(domain, e, banks, checks):
    phase, accepted, reliable = (
        e["phase_residual_ms"],
        e["shape_accepted"],
        e["reliable"],
    )
    n = len(phase)
    half = checks["phase_gate_ms"]
    period = checks["ring_period_ms"]
    raw = np.full(n, np.nan)
    disagreement = np.zeros(n, bool)
    for i in range(n):
        v = phase[i, accepted[i]]
        if len(v):
            unwrapped = v[0] + (v - v[0] + half) % period - half
            raw[i] = (np.median(unwrapped) + half) % period - half
            disagreement[i] = (
                np.max(abs((v[:, None] - v[None, :] + half) % period - half))
                > checks["observed_gate_ms"]
            )
    require(
        not reliable[disagreement].any(),
        "Contradictory banks cannot supply observed support",
    )
    contributors = {c["bank"] for c in domain["clock"]["contributors"]}
    require(
        not accepted[:, [b not in contributors for b in banks]].any(),
        "Evidence from an unmodeled bank",
    )
    return raw, disagreement


def _check_held_out_summary(summary, e, raw, disagreement, checks):
    t, train = e["times"], e["training"]
    val = ~train & np.isfinite(raw)
    errors = raw[val]
    require(
        len(errors) >= checks["held_out_frames_min"]
        and np.ptp(t[val]) >= checks["held_out_span_min_s"],
        "Insufficient held-out fine evidence",
    )
    percentiles = np.quantile(abs(errors), [0.5, 0.95])
    require(
        percentiles[1] <= checks["held_out_p95_max_ms"]
        and np.allclose(
            summary["raw_abs_residual_p50_p95_ms"], percentiles, rtol=0, atol=1e-9
        )
        and summary["shape_accepted_frames"] == int(val.sum())
        and math.isclose(summary["span_s"], float(np.ptp(t[val])), abs_tol=1e-9)
        and summary["raw_over_1ms_frames"]
        == int((abs(errors) > checks["observed_gate_ms"]).sum())
        and summary["bank_contradiction_frames"] == int((~train & disagreement).sum()),
        "Held-out diagnostics mismatch",
    )


def _check_coarse_cycle(cycle, checks):
    hypotheses = cycle.get("hypotheses", [])
    require(
        cycle.get("separated") is True
        and type(cycle.get("distinct_symbols")) is int
        and cycle["distinct_symbols"] >= checks["coarse_symbols_min"]
        and len(hypotheses) == checks["coarse_hypothesis_count"],
        "Fine clock requires separated coarse evidence",
    )
    scores = [h["agreement"] for h in hypotheses]
    shifts = [h["shift_ms"] for h in hypotheses]
    require(
        all(finite(s) and 0 <= s <= 1 for s in scores)
        and scores == sorted(scores, reverse=True)
        and all(type(s) is int for s in shifts)
        and set(shifts) == set(checks["coarse_shifts_ms"])
        and shifts[0] == cycle["best_shift_ms"] == 0
        and scores[0] >= checks["coarse_agreement_min"]
        and finite(cycle.get("margin"))
        and cycle["margin"] >= checks["coarse_margin_min"]
        and math.isclose(cycle["margin"], scores[0] - scores[1], abs_tol=1e-9),
        "Invalid coarse cycle diagnostics",
    )


def _check_evidence(domain, video, values, times, native_domains, banks, checks):
    e = _read_evidence(domain, values, times, native_domains, banks, checks)
    if e is None:
        return
    _check_evidence_windows(domain, video, e, times, native_domains)
    _check_evidence_support(domain, e)
    if domain["clock"] is None:
        return
    raw, disagreement = _raw_phase_summary(domain, e, banks, checks)
    _check_held_out_summary(domain["validation"], e, raw, disagreement, checks)
    _check_coarse_cycle(domain["validation"]["coarse_cycle"], checks)


def _check_protocol(request, result):
    fingerprint(request)
    fingerprint(result)
    require(
        request.get("schema") == "sync-device.wand-decode-request.v1"
        and result.get("schema") == RESULT_SCHEMA
        and result.get("complete") is True
        and result.get("algorithm") in tuple(ALGORITHM_CHECKS)
        and result.get("admission") == "diagnostic_only",
        "Unsupported diagnostic wand protocol/algorithm",
    )
    require(
        result.get("request_sha256") == fingerprint(request),
        "Decoder request fingerprint mismatch",
    )
    target = deepcopy(request["target"])
    target.setdefault("provenance", "unspecified")
    for field in ("markers", "banks"):
        target[field] = sorted(target[field], key=lambda v: v["id"])
    require(
        sha(result.get("target_sha256"))
        and result["target_sha256"] == fingerprint(result["target"])
        and result["target"] == target,
        "Target fingerprint mismatch",
    )
    banks = _target(result["target"])
    return banks, ALGORITHM_CHECKS[result["algorithm"]]


def _check_options(request, result, checks):
    defaults = dict(checks["default_options"])
    supplied = request.get("options", {})
    require(isinstance(supplied, dict), "Decoder options must be a mapping")
    profile = supplied.get("coverage_profile")
    if "coverage_profile" in supplied:
        require(isinstance(profile, str) and profile in checks["coverage_profiles"], "Unknown coverage profile")
        defaults.update(checks["coverage_profiles"][profile])
        defaults["coverage_profile"] = profile
    if "quick" in supplied:
        require(supplied["quick"] is True and profile is None
                and all("quick" in v for v in result["videos"]), "Not a quick analysis")
        defaults["quick"] = True
    require(set(supplied) <= set(defaults), "Unknown decoder options")
    defaults.update(supplied)
    require(result.get("options") == defaults, "Decoder options mismatch")
    require(
        all(
            finite(defaults[k])
            for k in ("scan_interval_s", "window_s", "training_fraction")
        )
        and 0 < defaults["scan_interval_s"] <= checks["scan_interval_max_s"]
        and defaults["window_s"] >= checks["window_min_s"]
        and checks["training_fraction_range"][0]
        <= defaults["training_fraction"]
        <= checks["training_fraction_range"][1]
        and all(
            type(defaults[k]) is int and defaults[k] > 0
            for k in ("training_windows", "validation_windows", "min_cores")
        )
        and type(defaults["patch_size"]) is int
        and defaults["patch_size"] >= checks["patch_size_min"]
        and defaults["patch_size"] % 2 == 1
        and type(defaults["use_roi"]) is bool,
        "Invalid decoder options",
    )
    if profile is not None:
        require(type(defaults["coverage_extra_frames"]) is int and defaults["coverage_extra_frames"] >= 0,
                "Invalid coverage frame budget")
    return defaults


def _check_emission(request, result):
    require(
        isinstance(request.get("emission_group_id"), str)
        and request["emission_group_id"]
        and result.get("emission_group_id") == request["emission_group_id"]
        and "run_id" in request
        and "run_id" in result
        and result["run_id"] == request["run_id"]
        and (
            request["run_id"] is None
            or (isinstance(request["run_id"], str) and request["run_id"])
        ),
        "Emission identity mismatch",
    )
    require(
        result["timeline"]
        == dict(
            kind="beacon-relative",
            units="seconds",
            absolute_time_verified=False,
            repeated_waveform_period_s=12582.816,
            whole_waveform_cycle_known=False,
        ),
        "Unsupported emission timeline",
    )


def _check_outcomes(request, result, sources, indexes, evidence):
    requested = {v["video_id"]: v for v in request["videos"]}
    videos = result["videos"]
    require(
        requested
        and len(requested) == len(request["videos"])
        and len(videos) == len(requested)
        and len({v["video_id"] for v in videos}) == len(videos)
        and {v["video_id"] for v in videos} == set(requested)
        and set(sources) == set(indexes) == set(evidence) == set(requested),
        "Distinct complete source outcomes required",
    )
    require(sha(result.get("detector_fingerprint")), "Detector provenance required")
    return requested


def _bind_source(video, requested, source):
    vid = video["video_id"]
    r = requested
    require(
        isinstance(vid, str)
        and vid
        and isinstance(video["camera_id"], str)
        and video["camera_id"],
        "Source/camera identities required",
    )
    require(
        sha(video["source_sha256"]) and source["sha256"] == video["source_sha256"],
        "Source fingerprint mismatch",
    )
    for field in ("camera_id", "chapter_index"):
        require(
            video[field] == r[field] == source[field],
            "Source camera/chapter/calibration mismatch",
        )
    require(
        video["camera_model"]
        == camera_model(r["camera_model"])
        == camera_model(source["camera_model"]),
        "Source camera/chapter/calibration mismatch",
    )
    require(
        type(video["chapter_index"]) is int
        and video["chapter_index"] >= 0
        and bool(source.get("mode_id"))
        and isinstance(source.get("mode"), dict)
        and source["mode"],
        "Explicit chapter and native camera mode required",
    )


def _check_camera_model(video):
    c = video["camera_model"]
    require(
        type(c["width"]) is int
        and c["width"] > 0
        and type(c["height"]) is int
        and c["height"] > 0
        and c["coordinates"] == "native-distorted-pixels"
        and bool(c["id"]),
        "Native camera model required",
    )
    k = array(c["K"], (3, 3), "if", "camera matrix")
    dist = np.asarray(c["distortion"])
    require(
        np.isfinite(k).all()
        and k[0, 0] > 0
        and k[1, 1] > 0
        and np.allclose(k[2], [0, 0, 1])
        and dist.ndim == 1
        and len(dist) in (4, 5, 8, 12, 14)
        and np.isfinite(dist).all(),
        "Invalid intrinsics",
    )


def _check_windows(video, expected_domains, times, native_domains, options):
    extra = np.zeros(len(times), bool)
    base = np.zeros(len(times), bool)
    for i, w in enumerate(video["windows"]):
        require(
            type(w["pts_segment"]) is int
            and w["pts_segment"] in expected_domains
            and finite(w["start_s"])
            and finite(w["end_s"])
            and w["start_s"] < w["end_s"]
            and w["role"] in ("train", "validation"),
            "Invalid selected window",
        )
        tagged = "coverage_profile" in w or w.get("purpose") == "stop-coverage"
        if tagged:
            require(options.get("coverage_profile") is not None
                    and w.get("coverage_profile") == options["coverage_profile"]
                    and w.get("purpose") == "stop-coverage" and w["role"] == "validation",
                    "Invalid coverage window profile/role")
        mask = ((native_domains == w["pts_segment"]) & (times >= w["start_s"]) & (times < w["end_s"]))
        if tagged:
            extra |= mask
        else:
            base |= mask
        require(
            all(
                w["pts_segment"] != p["pts_segment"]
                or w["end_s"] <= p["start_s"]
                or w["start_s"] >= p["end_s"]
                for p in video["windows"][:i]
            ),
            "Overlapping training/validation windows",
        )


    profile = options.get("coverage_profile")
    if profile is None:
        require("coverage_selection" not in video, "Coverage metadata requires a profile")
    else:
        meta = video.get("coverage_selection", {})
        require(meta.get("profile") == profile
                and type(meta.get("frame_budget")) is int
                and meta["frame_budget"] == options["coverage_extra_frames"]
                and type(meta.get("base_frames")) is int and meta["base_frames"] == int(base.sum())
                and type(meta.get("extra_frames")) is int and meta["extra_frames"] == int(extra.sum())
                and int(extra.sum()) <= options["coverage_extra_frames"], "Coverage frame budget/metadata mismatch")


def _check_domain_clocks(domain, video, banks, checks):
    require(
        type(domain["pts_segment"]) is int
        and domain["status"] in STATES
        and (domain["clock"] is not None) == (domain["status"] == "fine_decoded"),
        "Domain clock/status mismatch",
    )
    for name in ("clock", "candidate_clock"):
        if domain.get(name) is not None:
            _check_clock(
                domain[name],
                video,
                banks,
                domain["banks"],
                checks,
                validated=domain["status"] == "fine_decoded",
            )
    if domain["clock"] is not None:
        require(
            domain["clock"] == domain.get("candidate_clock")
            and domain.get("bank_bias_status") == "uncalibrated",
            "Joint model/bank uncertainty mismatch",
        )


def _check_video_domains(video, values, times, domains, banks, checks, options):
    expected_domains = sorted(set(map(int, domains)))
    require(
        [d["pts_segment"] for d in video["domains"]] == expected_domains,
        "Missing/duplicate domain outcomes",
    )
    _check_windows(video, expected_domains, times, domains, options)
    allowed = set()
    for domain in video["domains"]:
        _check_domain_clocks(domain, video, banks, checks)
        prefix = f"domain{domain['pts_segment']}_"
        allowed.update(k for k in values if k.startswith(prefix))
        _check_evidence(domain, video, values, times, domains, banks, checks)
    require(allowed == set(values), "Evidence contains an unknown PTS domain")
    status = next(
        (s for s in STATES[:-1] if any(d["status"] == s for d in video["domains"])),
        "not_found",
    )
    require(video["status"] == status, "Video/domain status mismatch")


def _validate(request, result, sources, indexes, evidence):
    banks, checks = _check_protocol(request, result)
    options = _check_options(request, result, checks)
    _check_emission(request, result)
    requested = _check_outcomes(request, result, sources, indexes, evidence)
    chapters = {}
    ledgers = {}
    for video in result["videos"]:
        vid = video["video_id"]
        _bind_source(video, requested[vid], sources[vid])
        _check_camera_model(video)
        chapters.setdefault(video["camera_id"], []).append(video["chapter_index"])
        rotation = requested[vid].get("image_rotation_deg", 0)
        require(rotation in NATIVE_VIEWS, "Unsupported image rotation")
        ledger, times, domains = _index(indexes[vid], video, rotation)
        ledgers[vid] = ledger
        _check_video_domains(dict(video, image_rotation_deg=rotation), evidence[vid], times,
                             domains, banks, checks, options)
    for camera in chapters:
        order = [
            v["chapter_index"] for v in request["videos"] if v["camera_id"] == camera
        ]
        require(
            order == list(range(len(order))),
            "Chapters must be explicitly ordered and contiguous",
        )
    return ledgers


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


def _compile_model(domain, video, result, epoch_shift_s):
    clock = domain["clock"]
    mid = f"wand-domain-{domain['pts_segment']}"
    ref = dict(
        id="wand-joint:"
        + fingerprint(
            dict(
                group=result["emission_group_id"],
                run=result["run_id"],
                target=result["target_sha256"],
            )
        ),
        kind="wand-image-row-model",
        location=[
            video["camera_model"]["width"] / 2,
            video["camera_model"]["height"] / 2,
        ],
        calibration_status="image-derived-unverified",
        emission_group_id=result["emission_group_id"],
        run_id=result["run_id"],
        native_reference=deepcopy(clock["reference"]),
        contributors=deepcopy(clock["contributors"]),
    )
    return dict(
        id=mid,
        pts_segment=domain["pts_segment"],
        source_kind="optical",
        rate=clock["rate"],
        offset_s=clock["offset_s"] + epoch_shift_s,
        reference=ref,
        uncertainty=deepcopy(clock["uncertainty"]),
        effective_image_response=deepcopy(clock["response"]),
        bank_bias_status=domain["bank_bias_status"],
    )


def confident_lock(acquisition):
    """Whether a coarse code acquisition is a lock confident enough to time a camera by.

    Args:
        acquisition: The producer's coarse acquisition record of one window and bank.

    Returns:
        True for a locked acquisition at nominal rate with enough agreeing symbols.
    """
    return (
        acquisition.get("locked") is True
        and acquisition.get("camera_rate") == 1.0
        and finite(acquisition.get("camera_offset_ms"))
        and acquisition.get("agreement", 0) >= COARSE_LOCK_AGREEMENT_MIN
        and acquisition.get("margin", 0) >= COARSE_LOCK_MARGIN_MIN
        and acquisition.get("used_symbols", 0) >= V2_COARSE_SYMBOLS_MIN
    )


def coarse_clock(domain, video):
    """The coarse clock of a domain without a fine clock, or None.

    Args:
        domain: One domain outcome of the decode result.
        video: The video outcome that holds it, for its training windows and bank attempts.

    Returns:
        None when the domain has a fine clock or its locks do not qualify; else a dict with
        ``offset_s`` (median lock, nominal rate, before any epoch shift), ``locks`` (sorted
        ``(start_s, offset_s, bank)``), ``spread_s`` and ``reference_pts_s`` (mean lock time).
    """
    if domain["clock"] is not None:
        return None
    train = {(w["start_s"], w["end_s"]) for w in video["windows"]
             if w["pts_segment"] == domain["pts_segment"] and w["role"] == "train"}
    locks = []
    for c in domain.get("coarse_candidates", ()):
        start, end = c["response_window_s"]
        attempts = domain["banks"].get(str(c["bank"]), {}).get("attempts", [])
        # A candidate counts only as the record of its own training attempt. That starts at the first frame of its
        # window, which itself may start between two frames.
        require(any(a["start_s"] == start and a["end_s"] == end and a.get("coarse") == c["acquisition"]
                    for a in attempts) and any(
                        first - 1e-9 <= start < last and math.isclose(end - start, last - first, abs_tol=1e-6)
                        for first, last in train),
                "Coarse candidate without its training attempt")
        acquisition = c["acquisition"]
        if not confident_lock(acquisition):
            continue
        offset = acquisition["camera_offset_ms"] / 1000 - start
        require(math.isclose(offset, c["offset_s"], abs_tol=1e-9), "Coarse candidate offset mismatch")
        locks.append((start, offset, c["bank"]))
    locks.sort()
    if len({start for start, _, _ in locks}) < COARSE_MIN_WINDOWS:
        return None
    offsets = [offset for _, offset, _ in locks]
    spread = max(offsets) - min(offsets)
    if spread > COARSE_MAX_SPREAD_S + 1e-9:
        return None
    return dict(offset_s=float(np.median(offsets)), locks=locks, spread_s=spread,
                reference_pts_s=float(np.mean([start for start, _, _ in locks])))


def _compile_coarse_model(domain, video, result, epoch_shift_s, coarse):
    """The time-map clock model of a coarse clock (see :func:`coarse_clock`)."""
    banks = sorted({bank for _, _, bank in coarse["locks"]})
    orders = {c["bank"]: c["physical_order"] for c in domain["coarse_candidates"]}
    # The model shares the joint reference identity, so every camera stays in one emission epoch. A
    # code lock has no image-row reference of its own: its native reference is None.
    clock = dict(
        reference=None,
        contributors=[dict(bank=b, physical_order=orders[b]) for b in banks],
        rate=1.0,
        offset_s=coarse["offset_s"],
        uncertainty=dict(covariance=None, systematic_status="unknown", physical_accuracy_bound_s=None,
                         reason="Coarse code locks bound the time only to the interval's stated tolerance"),
        response=None,
    )
    model = _compile_model(dict(domain, clock=clock), video, result, epoch_shift_s)
    model.pop("effective_image_response")
    model["coarse_locks"] = [dict(start_s=start, offset_s=offset + epoch_shift_s, bank=bank)
                             for start, offset, bank in coarse["locks"]]
    return model


def _compile_coarse_intervals(domain, frames, coarse):
    rows = [row for row in frames if row["pts_segment"] == domain["pts_segment"]]
    if not rows:
        return []
    return [dict(first_frame=rows[0]["ordinal"], end_frame=rows[-1]["ordinal"] + 1,
                 model_id=f"wand-domain-{domain['pts_segment']}", support_kind="coarse",
                 evidence="optical_coarse",
                 anchor_pts_s=sorted({start for start, _, _ in coarse["locks"]}),
                 tolerance_s=COARSE_TOLERANCE_S, tolerance_growth_s_per_s=COARSE_DRIFT_BOUND,
                 tolerance_reference_pts_s=coarse["reference_pts_s"])]


def _held_out_prediction_limits(domain, domain_rows, evidence, *, minimum_banks=2):
    """Return limits from held-out evidence relative to clock-fit anchors.

    Held-out observations must not serve as their own test anchors, and their
    eligibility must not depend on the absolute residual being tested. Require
    two accepted banks that agree with one another; the common residual of
    those banks is then the independent model-error measurement.
    """
    if not evidence or domain["clock"] is None:
        return {}
    dom = domain["pts_segment"]
    prefix = f"domain{dom}_"
    keys = ("ordinals", "training", "support_code", "shape_accepted", "phase_residual_ms")
    if any(prefix + key not in evidence for key in keys):
        return {}
    ordinals = np.asarray(evidence[prefix + "ordinals"], dtype=np.int64)
    training = np.asarray(evidence[prefix + "training"], dtype=bool)
    support_code = np.asarray(evidence[prefix + "support_code"], dtype=np.int64)
    # Only observations used by the fitting split are clock anchors here.
    # Held-out observed spans may later be runtime anchors, but cannot validate
    # their own distance envelope.
    anchor_ordinals = sorted(
        set(int(n) for n in ordinals[training & (support_code == 1)])
    )
    # Only run endpoints can bracket a held-out or non-observed frame.
    # Keep the wire anchor list compact without changing either distance.
    anchor_ordinals = [
        ordinal for i, ordinal in enumerate(anchor_ordinals)
        if i == 0 or i == len(anchor_ordinals) - 1
        or ordinal != anchor_ordinals[i - 1] + 1
        or ordinal != anchor_ordinals[i + 1] - 1
    ]
    rows_by_ordinal = {row["ordinal"]: row for row in domain_rows}
    anchor_pts = sorted(float(Fraction(rows_by_ordinal[n]["pts"]) * Fraction(rows_by_ordinal[n]["time_base"]))
                        for n in anchor_ordinals if n in rows_by_ordinal)
    if not anchor_pts:
        return {}
    tested = {"interpolation": [], "before": [], "after": []}
    for i, ordinal in enumerate(ordinals):
        if training[i]:
            continue
        accepted = evidence[prefix + "shape_accepted"][i]
        q = evidence[prefix + "phase_residual_ms"][i, accepted]
        if len(q) < minimum_banks:
            continue
        unwrapped = q[0] + (q - q[0] + 6) % 12 - 6
        # Bank-to-bank agreement is invariant to the common clock residual.
        if minimum_banks > 1 and float(np.ptp(unwrapped)) > 1.0 + 1e-9:
            continue
        error = abs(float((np.median(unwrapped) + 6) % 12 - 6))
        row = rows_by_ordinal.get(int(ordinal))
        if row is None:
            continue
        pts = float(Fraction(row["pts"]) * Fraction(row["time_base"]))
        before = [a for a in anchor_pts if a <= pts]
        after = [a for a in anchor_pts if a >= pts]
        rate = domain["clock"]["rate"]
        if before and after and before[-1] < after[0]:
            gap = (after[0] - before[-1]) * rate
            distance = min(pts - before[-1], after[0] - pts) * rate
            tested["interpolation"].append((distance, gap, error))
        elif pts < anchor_pts[0]:
            tested["before"].append(((anchor_pts[0] - pts) * rate, error))
        elif pts > anchor_pts[-1]:
            tested["after"].append(((pts - anchor_pts[-1]) * rate, error))

    def radius(rows, distance_index=0):
        if not rows:
            return None
        passed = [row[distance_index] for row in rows if row[-1] <= 1.0 + 1e-9]
        failed = [row[distance_index] for row in rows if row[-1] > 1.0 + 1e-9]
        if not passed:
            return None
        if failed:
            passed_before_failure = [value for value in passed if value < min(failed)]
            return max(passed_before_failure) if passed_before_failure else None
        return max(passed)

    interpolation_distance = radius(tested["interpolation"])
    gap_rows = [(gap, error) for distance, gap, error in tested["interpolation"]
                if interpolation_distance is not None
                and distance <= interpolation_distance + 1e-9]
    gap_limit = radius(gap_rows)
    return {
        "anchors": anchor_pts,
        "interpolation_distance_s": interpolation_distance,
        "interpolation_gap_s": gap_limit,
        "extrapolation_before_s": radius(tested["before"]),
        "extrapolation_after_s": radius(tested["after"]),
        "evidence": "held_out_fit_anchor_bank_coherence_max_v2",
    }


def _compile_domain_intervals(domain, frames, prediction_evidence=None):
    clock = domain["clock"]
    mid = f"wand-domain-{domain['pts_segment']}"
    spans = []
    observed = []
    for span in domain["evidence_ranges"]:
        if span["reason"] == "observed":
            observed.append((span["first_frame"], span["end_frame"]))
    if clock is None:
        return spans

    domain_rows = [row for row in frames if row["pts_segment"] == domain["pts_segment"]]
    if not domain_rows:
        return spans
    first, end = domain_rows[0]["ordinal"], domain_rows[-1]["ordinal"] + 1
    limits = _held_out_prediction_limits(domain, domain_rows, prediction_evidence)
    anchors = limits.get("anchors", [])
    contradictions = [(span["first_frame"], span["end_frame"])
                     for span in domain["evidence_ranges"] if span["reason"] == "contradiction"]
    labels = []
    observed_index = 0
    contradiction_index = 0
    for ordinal in range(first, end):
        while observed_index < len(observed) and observed[observed_index][1] <= ordinal:
            observed_index += 1
        if (observed_index < len(observed)
                and observed[observed_index][0] <= ordinal < observed[observed_index][1]):
            labels.append(("observed", "optical_fine", None, None))
            continue
        while (contradiction_index < len(contradictions)
               and contradictions[contradiction_index][1] <= ordinal):
            contradiction_index += 1
        if (contradiction_index < len(contradictions)
                and contradictions[contradiction_index][0] <= ordinal < contradictions[contradiction_index][1]):
            labels.append(("unqualified", "none", None, None))
            continue
        pts = float(Fraction(frames[ordinal]["pts"]) * Fraction(frames[ordinal]["time_base"]))
        high_index = bisect_left(anchors, pts)
        low_index = bisect_right(anchors, pts) - 1
        low = anchors[low_index] if low_index >= 0 else None
        high = anchors[high_index] if high_index < len(anchors) else None
        nearest = (min(abs(pts - anchors[i]) for i in {low_index, high_index} if 0 <= i < len(anchors))
                   * clock["rate"] if anchors else None)
        if low is not None and high is not None and low < high:
            gap = (high - low) * clock["rate"]
            distance_limit = limits.get("interpolation_distance_s")
            gap_limit = limits.get("interpolation_gap_s")
            ok = (distance_limit is not None and gap_limit is not None
                  and nearest <= distance_limit + 1e-9
                  and gap <= gap_limit + 1e-9)
            mode = "interpolation"
        else:
            mode = "before" if low is None else "after"
            limit = limits.get(f"extrapolation_{mode}_s")
            ok = limit is not None and nearest is not None and nearest <= limit + 1e-9
            distance_limit, gap_limit = limit, None
        if ok:
            labels.append(("predicted", limits["evidence"], distance_limit, gap_limit))
        else:
            has_test = distance_limit is not None or gap_limit is not None
            labels.append(("unqualified", limits["evidence"] if has_test else "none",
                           distance_limit, gap_limit))
    start = first
    while start < end:
        kind, evidence_name, distance_limit, gap_limit = labels[start-first]
        stop = start + 1
        while stop < end and labels[stop-first] == labels[start-first]:
            stop += 1
        span = dict(first_frame=start, end_frame=stop, model_id=mid,
                    support_kind=kind, evidence=evidence_name)
        if kind != "observed":
            span.update(anchor_pts_s=anchors, reason="outside_tested_envelope")
        if kind in ("predicted", "unqualified") and distance_limit is not None:
            span["tested_distance_limit_s"] = distance_limit
        if kind in ("predicted", "unqualified") and gap_limit is not None:
            span["tested_bracketing_gap_limit_s"] = gap_limit
        spans.append(span)
        start = stop
    return spans


def _complete_intervals(spans, frame_count):
    intervals = sorted(spans, key=lambda s: s["first_frame"])
    last = 0
    for span in intervals:
        require(last <= span["first_frame"], "Overlapping domain evidence")
        last = span["end_frame"]
    return intervals


def _compile_video(video, result, source, ledger, epoch_shift_s, evidence):
    models = []
    spans = []
    for domain in video["domains"]:
        if domain["clock"] is not None:
            models.append(_compile_model(domain, video, result, epoch_shift_s))
        coarse = coarse_clock(domain, video)
        if coarse is not None:
            models.append(_compile_coarse_model(domain, video, result, epoch_shift_s, coarse))
            spans.extend(_compile_coarse_intervals(domain, ledger["frames"], coarse))
        spans.extend(_compile_domain_intervals(domain, ledger["frames"], evidence[video["video_id"]]))
    intervals = _complete_intervals(spans, video["native_frame_count"])
    return dict(
        camera_id=video["camera_id"],
        source_sha256=video["source_sha256"],
        mode_id=source["mode_id"],
        mode_fingerprint=fingerprint(source["mode"]),
        outcome=video["status"],
        ledger=ledger,
        models=models,
        intervals=intervals,
        camera_model=deepcopy(video["camera_model"]),
        chapter_index=video["chapter_index"],
    )


def _compile_document(result, sources, ledgers, provenance, epoch_shift_s, evidence):
    document = dict(
        schema="posetrak.time-map.v2",
        required_capabilities=list(REQUIRED_CAPABILITIES),
        policy=dict(
            id="wand-tested-prediction-v3",
            allow_reference_approximation=False,
        ),
        provenance=provenance,
        videos={},
    )

    for video in result["videos"]:
        vid = video["video_id"]
        document["videos"][vid] = _compile_video(
            video, result, sources[vid], ledgers[vid], epoch_shift_s, evidence
        )
    TimeMap(document)
    return document


def compile_wand_candidate(
    request, result, *, sources, indexes, evidence, capture_id, epoch_shift_s=0.0
):
    """Compile evidence-labelled frame times, with no persistence or selection authority."""
    require(
        isinstance(capture_id, str) and capture_id and finite(epoch_shift_s),
        "Capture and finite epoch shift required",
    )
    ledgers = validate_wand_bundle(
        request, result, sources=sources, indexes=indexes, evidence=evidence
    )
    payloads = dict(
        indexes_sha256=numeric_fingerprint(indexes),
        evidence_sha256=numeric_fingerprint(evidence),
    )
    # The identity names the compiler. One that adds coarse clocks has its own name, so the same
    # analysis compiled with and without them never shares an identity; a map without them keeps
    # the plain name and the same identity.
    coarse = any(coarse_clock(d, v) is not None for v in result["videos"] for d in v["domains"])
    identity = fingerprint(
        dict(
            result=result,
            sources=sources,
            capture_id=capture_id,
            epoch_shift_s=epoch_shift_s,
            compiler="wand-tested-prediction-v3" + ("-coarse-v1" if coarse else ""),
            **payloads,
        )
    )
    provenance = dict(
        capture_id=capture_id,
        emission_group_id=result["emission_group_id"],
        run_id=result["run_id"],
        epoch_shift_s=epoch_shift_s,
        target_sha256=result["target_sha256"],
        analysis_sha256=fingerprint(result),
        request_sha256=result["request_sha256"],
        algorithm=result["algorithm"],
        candidate_id=identity,
        admission="diagnostic_only",
        physical_accuracy_verified=False,
        **payloads,
    )
    document = _compile_document(result, sources, ledgers, provenance, epoch_shift_s, evidence)
    return dict(
        schema=CANDIDATE_SCHEMA,
        id=identity,
        capture_id=capture_id,
        admission="diagnostic_only",
        selectable=False,
        qualification_required=[
            "capture-connectivity",
            "relative-reference",
            "coverage-policy",
        ],
        time_map=document,
    )
