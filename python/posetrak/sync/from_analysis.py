# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Compile neutral optical evidence into Posetrak-owned policy clock documents."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math

from .time_map import TimeMap, SCHEMA
from .identity import frame_ledger_id

TIME_MAP_SCHEMA = SCHEMA
REQUIRED_CAPABILITIES = ["frame-ledger-v1", "support-intervals-v1", "spatial-reference-v1"]
RESULT_SCHEMA_V2 = "sync-device.capture-analysis-result.v2"
NEUTRAL_SCHEMA = "sync-device.capture-analysis-result.v3"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _require(value, message):
    if not value:
        raise ValueError(message)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_observed_result(request, result):
    """Validate the producer protocol without importing the optional decoder."""
    _require(request.get("schema") == "sync-device.capture-analysis-request.v1", "Unsupported analysis request")
    _require(result.get("schema") == "sync-device.capture-analysis-result.v1", "Unsupported observed result")
    _require(result.get("capture_id") == request.get("capture_id"), "Analysis capture identity mismatch")
    _require(result.get("request_sha256") == fingerprint(request), "Analysis request fingerprint mismatch")
    _require("run_id" in request and bool(request.get("emission_group_id"))
             and bool(request.get("waveform_profile")), "Explicit emission epoch required")
    videos = request.get("videos", [])
    requested = {v["video_id"]: v for v in videos}
    _require(bool(requested) and len(requested) == len(videos), "Distinct requested videos required")
    chapters = {}
    for video in videos:
        _require(video.get("collection_state") == "complete" and isinstance(video.get("mode"), dict)
                 and bool(video["mode"]), "Completed source/mode required")
        chapters.setdefault(video["camera_id"], []).append(video.get("chapter_index"))
    _require(all(order == list(range(len(order))) for order in chapters.values()),
             "Chapters must be ordered and contiguous")
    outcomes = result.get("videos", [])
    _require(len(outcomes) == len(requested) and {v["video_id"] for v in outcomes} == set(requested),
             "Every requested video requires one outcome")
    policy = request.get("policy", {})
    selected = policy.get("export_camera_ids", [])
    _require(len(selected) == len(set(selected)) and set(selected) <= {v["camera_id"] for v in videos},
             "Analysis camera selection mismatch")
    _require(policy.get("bank_policy") in {"require_common", "allow_uncalibrated"}, "Explicit bank policy required")
    _require(_finite(policy.get("epoch_shift_s", 0)), "Finite epoch shift required")
    for outcome in outcomes:
        source = requested[outcome["video_id"]]
        _require(source["camera_id"] == outcome.get("camera_id"), "Analysis camera identity mismatch")
        _require(outcome.get("status") in {"fine_decoded", "coarse_only", "ambiguous", "not_found", "failed"},
                 "Unknown analysis outcome")
        sha = outcome.get("source_sha256", "")
        _require(isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha),
                 "Analysis source fingerprint required")
        _require(isinstance(outcome.get("diagnostics"), dict), "Analysis diagnostics required")
        segments = outcome.get("segments", [])
        _require(outcome["status"] != "fine_decoded" or bool(segments), "Fine outcome requires evidence")
        previous = {}
        for segment in segments:
            _require(segment.get("emission_group_id") == request.get("emission_group_id")
                     and segment.get("run_id") == request.get("run_id"), "Analysis emission epoch mismatch")
            _require(segment.get("support") == "measured", "Only measured segments can supply observed support")
            domain = segment.get("pts_segment_id", 0)
            _require(type(domain) is int and domain >= 0, "Invalid analysis PTS domain")
            a, b = segment["pts_interval_s"]
            _require(_finite(a) and _finite(b) and previous.get(domain, -math.inf) <= a < b,
                     "Invalid/overlapping analysis segment")
            previous[domain] = b
            _require(type(segment.get("identity_chain_bank")) is int and segment["identity_chain_bank"] > 0,
                     "Analysis bank identity required")
            for x, y in segment.get("evidence_pts_s", []):
                _require(_finite(x) and _finite(y) and a <= x < y <= b, "Analysis evidence outside segment")
            clock = segment["clock"]
            _require(_finite(clock.get("rate")) and clock["rate"] > 0 and _finite(clock.get("offset_s")),
                     "Invalid analysis affine clock")
            _require(isinstance(segment.get("uncertainty"), dict), "Analysis uncertainty required")
    fingerprint(result)
    return result


def compile_time_map(envelope):
    """Compile a neutral result; source bytes are verified by the ingestion importer."""
    _require(envelope.get("schema") == NEUTRAL_SCHEMA, "Unsupported neutral analysis result")
    request, result, indexes = envelope["request"], envelope["observed_result"], envelope["native_indexes"]
    validate_observed_result(request, result)
    _require(envelope.get("capture_id") == request["capture_id"]
             and envelope.get("request_sha256") == fingerprint(request), "Neutral envelope identity mismatch")
    _require(set(indexes) == {v["video_id"] for v in request["videos"]}, "Native index coverage mismatch")
    bridges = envelope.get("gap_qualifications", {})
    _require(set(bridges) <= set(indexes), "Gap qualification video mismatch")
    outcomes = {v["video_id"]: v for v in result["videos"]}
    requests = {v["video_id"]: v for v in request["videos"]}
    for video_id, items in bridges.items():
        for bridge in items:
            if bridge.get("status") != "qualified":
                continue
            source = outcomes[video_id]
            _require(bridge.get("source_sha256") == source["source_sha256"], "Gap qualification source mismatch")
            li, ri = bridge["left_segment_index"], bridge["right_segment_index"]
            _require(type(li) is int and type(ri) is int and 0 <= li < ri < len(source["segments"]),
                     "Gap qualification segment identity mismatch")
            left, right = source["segments"][li], source["segments"][ri]
            bank = left["identity_chain_bank"]
            _require(right["identity_chain_bank"] == bank
                     and bridge.get("reference_id") == f"{request['emission_group_id']}:bank{bank}",
                     "Gap qualification reference/epoch mismatch")
            _require(left.get("pts_segment_id", 0) == right.get("pts_segment_id", 0) == bridge["pts_segment"],
                     "Gap qualification crosses PTS domains")
            brackets = bridge.get("independent_brackets", [])
            _require(len(brackets) == 2, "Independent bracket evidence required")
            for bracket in brackets:
                _require(bracket.get("source_sha256") == source["source_sha256"]
                         and bracket.get("pts_segment") == bridge["pts_segment"]
                         and bracket.get("emission_group_id") == request["emission_group_id"]
                         and bracket.get("reference_id") == f"bank{bank}"
                         and bracket.get("mode_id") == fingerprint(requests[video_id]["mode"])
                         and bracket.get("waveform_id") == request["waveform_profile"]
                         and bracket.get("independently_locked") is True,
                         "Gap bracket source/epoch/reference binding mismatch")
            a, b = bridge["gap_pts_s"]
            _require(_finite(a) and _finite(b) and a < b, "Invalid bridge interval")
            l, r = (bracket["clock"] for bracket in brackets)
            for clock in (l, r, bridge["clock"]):
                _require(_finite(clock.get("rate")) and clock["rate"] > 0 and _finite(clock.get("offset_s")),
                         "Invalid bridge clock")
            rate = ((r["rate"]*b+r["offset_s"])-(l["rate"]*a+l["offset_s"]))/(b-a)
            offset = l["rate"]*a+l["offset_s"]-rate*a
            _require(math.isclose(rate, bridge["clock"]["rate"], rel_tol=1e-12, abs_tol=1e-12)
                     and math.isclose(offset, bridge["clock"]["offset_s"], rel_tol=1e-12, abs_tol=1e-12),
                     "Bridge clock does not match independent bracket endpoints")
    compiled = _compile_policy_result(request, result, indexes, bridges=bridges)["time_map"]
    TimeMap(compiled)
    return compiled


def canonical_ledger(index):
    frames = [{"ordinal": row["frame"], "pts": row["pts"], "time_base": row["time_base"],
               "pts_segment": row.get("pts_segment", 0)} for row in index["frames"]]
    if len(frames) < 2:
        raise ValueError("Canonical ledger requires two native frames")
    previous, domain = None, -1
    for ordinal, row in enumerate(frames):
        if type(row["ordinal"]) is not int or row["ordinal"] != ordinal or type(row["pts"]) is not int or type(row["pts_segment"]) is not int:
            raise ValueError("Invalid native frame identity")
        base = Fraction(row["time_base"])
        if base <= 0:
            raise ValueError("Invalid native time base")
        value = row["pts"]*base
        if row["pts_segment"] != domain:
            if row["pts_segment"] != domain+1:
                raise ValueError("Invalid native clock-domain ordering")
            domain, previous = row["pts_segment"], None
        if previous is not None and value <= previous:
            raise ValueError("Ambiguous native frame timestamps")
        previous = value
    ledger = {"source_sha256": index["sha256"], "decoder": "sync-device.index_video.v1/pyav-presentation-order",
              "stream_index": 0, "transform_id": "native-v1", "frames": frames, "translations": []}
    return dict(ledger, id=frame_ledger_id(ledger))


def _compile_policy_result(request, result, indexes, *, bridges=None):
    """Preserve every camera outcome; gaps need separately qualified brackets.

    ``bridges`` maps video IDs to same-source independent-bracket decisions.
    This function never turns a candidate clock or nominal FPS into support.
    """
    validate_observed_result(request, result)
    bridges = bridges or {}
    epoch_shift = request["policy"].get("epoch_shift_s", 0.)
    common_bank = None
    strict_banks = request["policy"]["bank_policy"] == "require_common"
    if strict_banks:
        selected = set(request["policy"]["export_camera_ids"])
        banks = [{s["identity_chain_bank"] for s in v["segments"]} for v in result["videos"]
                 if v["camera_id"] in selected and v["segments"]]
        common = set.intersection(*banks) if banks else set()
        if banks and not common:
            raise ValueError("No common bank reference for the selected fine-timing cameras")
        if common:
            def coverage(bank):
                return sum(s["pts_interval_s"][1]-s["pts_interval_s"][0] for v in result["videos"]
                           if v["camera_id"] in selected for s in v["segments"] if s["identity_chain_bank"] == bank)
            common_bank = max(common, key=lambda bank: (coverage(bank), -bank))
    timeline = {"schema": TIME_MAP_SCHEMA, "required_capabilities": REQUIRED_CAPABILITIES,
                "policy": {"id": "optical-bracketed-v1", "allow_interpolation": True,
                           "allow_extrapolation": False, "allow_reference_approximation": False},
                "provenance": {"capture_id": result["capture_id"], "request_sha256": result["request_sha256"],
                               "analysis_version": result["algorithm_version"], "epoch_shift_s": epoch_shift,
                               "bank_policy": request["policy"]["bank_policy"], "common_bank_reference": common_bank,
                               "optical_acquisition_envelope": {"fine_relative_rate_search": .0008,
                                   "unsupported_native_pts_scales": "Require a different acquisition fitter; readers support positive non-unit scales"}}, "videos": {}}
    requests = {v["video_id"]: v for v in request["videos"]}
    for outcome in result["videos"]:
        video_id = outcome["video_id"]
        source = requests[video_id]
        index = indexes[video_id]
        if index["sha256"] != outcome["source_sha256"]:
            raise ValueError("Canonical index source fingerprint mismatch")
        ledger = canonical_ledger(index)
        models, spans = [], []
        for number, segment in enumerate(outcome["segments"]):
            model_id = f"observed-{number}"
            bank = segment["identity_chain_bank"]
            locations = next(b["centers"] for b in outcome["diagnostics"]["banks"] if b["identity_chain_bank"] == bank)
            reference = {"id": f'{request["emission_group_id"]}:bank{bank}', "kind": "beacon_effective",
                         "location": [sum(p[i] for p in locations)/len(locations) for i in (0,1)],
                         "calibration_status": "uncalibrated-row-optics"}
            models.append({"id": model_id, "pts_segment": segment["pts_segment_id"], "source_kind": "optical",
                           **segment["clock"], "reference": reference, "uncertainty": segment["uncertainty"]})
            models[-1]["offset_s"] += epoch_shift
            start, end = segment["pts_interval_s"]
            ordinals = [r["ordinal"] for r in ledger["frames"] if r["pts_segment"] == segment["pts_segment_id"]
                        and start-1e-12 <= float(Fraction(r["pts"])*Fraction(r["time_base"])) <= end+1e-12]
            if ordinals:
                span = {"first_frame": ordinals[0], "end_frame": ordinals[-1]+1, "model_id": model_id,
                        "support": "observed-supported", "evidence": "optical_fine"}
                if strict_banks and bank != common_bank:
                    span.update(support="invalid", reason="uncalibrated_reference" if common_bank is not None else "no_selected_reference")
                spans.append(span)
        for number, bridge in enumerate(bridges.get(video_id, [])):
            if bridge.get("status") != "qualified":
                continue
            # The producer binds the qualification to the observed source/reference.
            required = ("source_sha256", "pts_segment", "reference_id", "left_segment_index", "right_segment_index")
            if any(key not in bridge for key in required) or bridge["source_sha256"] != index["sha256"]:
                raise ValueError("Bridge source/reference provenance required")
            bridge = dict(bridge,
                          left_model_id=f"observed-{bridge['left_segment_index']}",
                          right_model_id=f"observed-{bridge['right_segment_index']}")
            left = next(m for m in models if m["id"] == bridge["left_model_id"])
            right = next(m for m in models if m["id"] == bridge["right_model_id"])
            if left["reference"] != right["reference"] or left["reference"]["id"] != bridge["reference_id"]:
                raise ValueError("Cannot bridge an uncalibrated reference change")
            if strict_banks and (common_bank is None or not bridge["reference_id"].endswith(f":bank{common_bank}")):
                raise ValueError("Bridge reference is outside the selected common bank")
            model_id = f"bridge-{number}"
            model = deepcopy(left); model.update(bridge["clock"], id=model_id)
            model["offset_s"] += epoch_shift
            model["uncertainty"].update(covariance=None, unknown_reason="Bridge clock covariance not estimated")
            models.append(model)
            a, b = bridge["gap_pts_s"]
            ordinals = [r["ordinal"] for r in ledger["frames"] if r["pts_segment"] == bridge["pts_segment"]
                        and a <= float(Fraction(r["pts"])*Fraction(r["time_base"])) < b]
            if ordinals:
                spans.append({"first_frame": ordinals[0], "end_frame": ordinals[-1]+1, "model_id": model_id,
                              "support": "interpolated", "evidence": "none", "qualification": bridge})
        spans.sort(key=lambda interval: interval["first_frame"])
        intervals, last = [], 0
        for span in spans:
            if span["first_frame"] < last:
                raise ValueError("Overlapping policy support")
            if last < span["first_frame"]:
                intervals.append({"first_frame": last, "end_frame": span["first_frame"], "support": "invalid",
                                  "reason": "outside_qualified_support"})
            intervals.append(span); last = span["end_frame"]
        if last < len(ledger["frames"]):
            intervals.append({"first_frame": last, "end_frame": len(ledger["frames"]), "support": "invalid",
                              "reason": "coarse_only" if outcome["status"] == "coarse_only" else "outside_qualified_support"})
        timeline["videos"][video_id] = {"camera_id": outcome["camera_id"], "source_sha256": outcome["source_sha256"],
            "mode_id": source["mode_id"], "mode_fingerprint": fingerprint(source["mode"]), "outcome": outcome["status"],
            "ledger": ledger, "models": models, "intervals": intervals}
    return {"schema": RESULT_SCHEMA_V2, "capture_id": result["capture_id"], "request_sha256": result["request_sha256"],
            "required_capabilities": REQUIRED_CAPABILITIES, "time_map": timeline,
            "observed_result": deepcopy(result)}


def compile_chapter_boundary(recording, document, *, expected_sha256, expected_profile, expected_verifier):
    """Validate producer optical evidence; never decode a beacon or infer a join from FPS."""
    from .boundary_evidence import validate_evidence, classify_boundary

    evidence = validate_evidence(recording, document, expected_sha256=expected_sha256,
                                 expected_profile=expected_profile, expected_verifier=expected_verifier)
    return evidence, classify_boundary(evidence)
