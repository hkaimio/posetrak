# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Qualification records for immutable diagnostic wand candidates."""

from itertools import combinations
from dataclasses import asdict
from .values import emission_epoch
import numpy as np
from .from_analysis import fingerprint
from .from_wand_analysis import compile_wand_candidate
from .time_map import TimeMap
from .wand_clock_validation import validate_clock_validation

SCHEMA = "posetrak.wand-qualification.v2"


def _intersect(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        a = max(left[i][0], right[j][0])
        b = min(left[i][1], right[j][1])
        if a < b:
            result.append([a, b])
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return result


def _overlapping_spans(spans):
    ordered = sorted(spans)
    return any(b[0] <= a[1] + 1e-12 for a, b in zip(ordered, ordered[1:]))


def qualify_wand_candidate(
    candidate, request, result, *, sources, indexes, evidence, clock_validation=None
):
    """Recompile evidence before qualification; never promote a support interval.

    Local rejected frames remain unqualified. A producer-computed removal check
    and independent coarse evidence can qualify the remaining clock. Pair edges
    use held-out observed frames only; the two-millisecond limit follows from
    the existing one-millisecond bound on each side, not a new relaxed fit gate.
    """
    rebuilt = compile_wand_candidate(
        request,
        result,
        sources=sources,
        indexes=indexes,
        evidence=evidence,
        capture_id=candidate["capture_id"],
        epoch_shift_s=candidate["time_map"]["provenance"]["epoch_shift_s"],
    )
    if rebuilt != candidate:
        raise ValueError("Diagnostic candidate differs from validated evidence. Rebuild a new candidate from the original inputs.")
    if (
        candidate["admission"] != "diagnostic_only"
        or candidate["selectable"] is not False
    ):
        raise ValueError("Immutable diagnostic candidate required")
    checked = validate_clock_validation(
        candidate, request, result, sources, indexes, evidence, clock_validation
    )
    timeline = TimeMap(candidate["time_map"])
    cameras = {}
    samples = {}
    spans = {}
    issues = []
    local_rejections = []
    excluded_intervals = []
    requested = sorted({v["camera_id"] for v in request["videos"]})
    if len(requested) < 3:
        issues.append("at_least_three_requested_cameras_required")
    if len(requested) != len(request["videos"]):
        raise ValueError(
            "Observed qualification requires exactly one chapter-specific video per camera"
        )
    shift = candidate["time_map"]["provenance"]["epoch_shift_s"]
    epochs = set()
    references = set()
    for video in result["videos"]:
        vid = video["video_id"]
        cam = video["camera_id"]
        n = video["native_frame_count"]
        reasons = {}
        counts = {"observed": 0, "predicted": 0, "unqualified": 0}
        runs = {kind: {"count": 0, "longest_frames": 0, "longest_s": 0.0}
                for kind in counts}
        previous_kind = None
        run_start = 0
        for ordinal in range(n):
            estimate = timeline.time_for_frame(timeline.address(vid, ordinal))
            kind = estimate.support_kind.value if estimate.usable else "unqualified"
            counts[kind] += 1
            if not estimate.usable:
                reason = estimate.to_dict()["reason"]
                reasons[reason] = reasons.get(reason, 0) + 1
            elif kind == "unqualified":
                reason = estimate.to_dict()["reason"]
                reasons[reason] = reasons.get(reason, 0) + 1
            if kind != previous_kind:
                if previous_kind is not None:
                    length = ordinal - run_start
                    runs[previous_kind]["count"] += 1
                    runs[previous_kind]["longest_frames"] = max(
                        runs[previous_kind]["longest_frames"], length
                    )
                    a = timeline.time_for_frame(timeline.address(vid, run_start))
                    b = timeline.time_for_frame(timeline.address(vid, ordinal - 1))
                    if a.time_s is not None and b.time_s is not None:
                        runs[previous_kind]["longest_s"] = max(
                            runs[previous_kind]["longest_s"], b.time_s - a.time_s
                        )
                previous_kind, run_start = kind, ordinal
        if previous_kind is not None:
            length = n - run_start
            runs[previous_kind]["count"] += 1
            runs[previous_kind]["longest_frames"] = max(runs[previous_kind]["longest_frames"], length)
            a = timeline.time_for_frame(timeline.address(vid, run_start))
            b = timeline.time_for_frame(timeline.address(vid, n - 1))
            if a.time_s is not None and b.time_s is not None:
                runs[previous_kind]["longest_s"] = max(runs[previous_kind]["longest_s"], b.time_s - a.time_s)
        contradictions = sum(
            int(
                np.count_nonzero(
                    evidence[vid].get(
                        f"domain{d['pts_segment']}_support_code", np.array([])
                    )
                    == 2
                )
            )
            for d in video["domains"]
        )
        native = indexes[vid]
        times = (
            native["pts"]
            * native["time_base_numerators"]
            / native["time_base_denominators"]
        )
        steps = np.diff(times)
        same_domain = np.diff(native["domains"]) == 0
        cadence = (
            float(np.median(steps[same_domain & (steps > 0)]))
            if np.any(same_domain & (steps > 0))
            else 0.0
        )
        camera_spans = []
        held = []
        wire = candidate["time_map"]["videos"][vid]
        for model in wire["models"]:
            epochs.add(
                fingerprint(
                    asdict(
                        emission_epoch(
                            model,
                            model["reference"],
                            candidate["time_map"]["provenance"],
                        )
                    )
                )
            )
            references.add(model["reference"]["id"])
        for interval in wire["intervals"]:
            if interval["support_kind"] != "observed":
                continue
            first, last = interval["first_frame"], interval["end_frame"] - 1
            if last <= first:
                continue
            a = timeline.time_for_frame(timeline.address(vid, first))
            b = timeline.time_for_frame(timeline.address(vid, last))
            if a.usable and b.usable:
                camera_spans.append([a.time_s, b.time_s])
        domain_outcomes = []
        for d in video["domains"]:
            dom = d["pts_segment"]
            prefix = f"domain{dom}_"
            rejected = [
                dict(r) for r in d["evidence_ranges"] if r["reason"] == "contradiction"
            ]
            blocked = []
            validation_record = None
            if d["status"] != "fine_decoded" or d["clock"] is None:
                blocked.append(
                    "insufficient_calibration"
                    if d["status"] == "not_found"
                    else "unresolved_clock_or_coarse_only"
                )
            if any(
                b.get("status") == "epoch_contradiction" for b in d["banks"].values()
            ):
                blocked.append("unresolved_epoch_contradiction")
            if checked is not None:
                validation_record = checked["records"].get((vid, dom))
                if validation_record is None:
                    blocked.append(f"missing:clock-validation.domains.{vid}.{dom}")
                else:
                    blocked.extend(validation_record["reasons"])
            elif rejected:
                blocked.append(
                    "missing:clock-validation.json/refit_result,refit_evidence,independent_coarse_checks"
                )
            classification = (
                (
                    "insufficient_calibration"
                    if "insufficient_calibration" in blocked
                    else "unresolved_clock_epoch_contradiction"
                )
                if blocked
                else "local_rejection"
                if rejected
                else "clean"
            )
            domain_outcomes.append(
                dict(
                    pts_segment=dom,
                    classification=classification,
                    reasons=blocked,
                    rejected_intervals=rejected,
                    validation=validation_record,
                )
            )
            issues.extend(f"{cam}:domain{dom}:{reason}" for reason in blocked)
            if rejected and not blocked:
                local_rejections.append(f"{cam}:domain{dom}:local_rejection")
            clock = d["clock"]
            prefix = f"domain{d['pts_segment']}_"
            if clock is None:
                continue
            ev = evidence[vid]
            ords = ev[prefix + "ordinals"]
            mask = ~ev[prefix + "training"] & (ev[prefix + "support_code"] == 1)
            for row in np.flatnonzero(mask):
                accepted = ev[prefix + "shape_accepted"][row]
                q = ev[prefix + "phase_residual_ms"][row, accepted]
                if not len(q):
                    continue
                q = q[0] + (q - q[0] + 6) % 12 - 6
                residual = float((np.median(q) + 6) % 12 - 6)
                ordinal = int(ords[row])
                stamp = times[ordinal] * clock["rate"] + clock["offset_s"] + shift
                held.append((float(stamp), residual))
        if _overlapping_spans(camera_spans):
            issues.append(f"{cam}:ambiguous_time_domain")
        spans[cam] = sorted(camera_spans)
        samples[cam] = (np.array(sorted(held), float).reshape(-1, 2), cadence)
        fine = video["status"] == "fine_decoded" and all(
            d["status"] == "fine_decoded" for d in video["domains"]
        )
        mapped_times = [timeline.time_for_frame(timeline.address(vid, i)).time_s for i in range(n)]
        observed_spans = sorted(spans[cam])
        spans_unanchored = []
        if observed_spans and mapped_times and mapped_times[0] is not None and mapped_times[-1] is not None:
            spans_unanchored.append(max(0.0, observed_spans[0][0] - mapped_times[0]))
            spans_unanchored.extend(
                max(0.0, right[0] - left[1])
                for left, right in zip(observed_spans, observed_spans[1:])
            )
            spans_unanchored.append(max(0.0, mapped_times[-1] - observed_spans[-1][1]))
        largest_unanchored = max(spans_unanchored, default=(
            mapped_times[-1] - mapped_times[0]
            if mapped_times and mapped_times[0] is not None and mapped_times[-1] is not None
            else None
        ))
        limit_rows = {}
        for interval in wire["intervals"]:
            if interval.get("tested_distance_limit_s") is not None or interval.get("tested_bracketing_gap_limit_s") is not None:
                row = dict(
                    support_kind=interval["support_kind"],
                    tested_distance_limit_s=interval.get("tested_distance_limit_s"),
                    tested_bracketing_gap_limit_s=interval.get("tested_bracketing_gap_limit_s"),
                    evidence=interval.get("evidence"),
                )
                limit_rows[tuple(sorted(row.items()))] = row
        limits = list(limit_rows.values())
        cameras[cam] = dict(
            video_id=vid,
            outcome=video["status"],
            native_frames=n,
            observed_frames=counts["observed"],
            predicted_frames=counts["predicted"],
            unqualified_frames=counts["unqualified"],
            unsupported_frames=counts["unqualified"],
            support_runs=runs,
            largest_unanchored_span_s=largest_unanchored,
            tested_limits=limits,
            unsupported_reasons=reasons,
            contradictory_frames=contradictions,
            all_domains_fine=fine,
            observed_spans_s=spans[cam],
            domains=domain_outcomes,
        )
        if not fine:
            issues.append(f"{cam}:not_fine_decoded")
        if not counts["observed"]:
            issues.append(f"{cam}:no_observed_support")
        for interval in wire["intervals"]:
            if interval["support_kind"] == "unqualified":
                excluded_intervals.append(dict(camera_id=cam, video_id=vid, **interval))
    pairs, connected = _comparison_graph(requested, samples)
    refit_pairs = None
    refit_connected = None
    if checked is not None:
        refit_samples = _refit_samples(clock_validation, indexes, samples, shift)
        refit_pairs, refit_connected = _comparison_graph(requested, refit_samples)
        if not refit_connected:
            issues.append("held_out_refit_comparison_graph_disconnected")
    if not connected:
        issues.append("held_out_comparison_graph_disconnected")
    sets = list(combinations(requested, 2)) + (
        [tuple(requested)] if len(requested) > 2 else []
    )
    common = []
    for camera_set in sets:
        intervals = spans[camera_set[0]]
        for cam in camera_set[1:]:
            intervals = _intersect(intervals, spans[cam])
        common.append(
            dict(
                cameras=list(camera_set),
                observed_spans_s=intervals,
                total_span_s=sum(b - a for a, b in intervals),
                longest_span_s=max((b - a for a, b in intervals), default=0.0),
            )
        )
    full_common = next(
        (r["observed_spans_s"] for r in common if r["cameras"] == requested), []
    )
    if not full_common:
        issues.append("no_common_observed_span")
    if len(epochs) != 1 or len(references) != 1:
        issues.append("incompatible_emission_epoch_or_reference")
    status = "needs-attention" if issues else "partial" if local_rejections else "ready"
    record = dict(
        schema=SCHEMA,
        policy="interval-tested-prediction-v2",
        selectable=not issues,
        local_rejections=local_rejections,
        excluded_intervals=excluded_intervals,
        validation_evidence_id=checked["id"] if checked else None,
        candidate_id=candidate["id"],
        candidate_sha256=fingerprint(candidate),
        capture_id=candidate["capture_id"],
        analysis_sha256=fingerprint(result),
        sources_sha256=fingerprint(sources),
        requested_cameras=requested,
        status=status,
        reasons=issues or local_rejections,
        cameras=cameras,
        pairs=pairs,
        refit_pairs=refit_pairs,
        refit_connected_comparison_graph=refit_connected,
        connected_comparison_graph=connected,
        common_usable_spans=common,
        relative_reference=dict(
            status="image-derived-unverified",
            reference_ids=sorted(references),
            epoch_ids=sorted(epochs),
        ),
        uncertainty=dict(covariance=None, physical_systematic=None, status="unknown"),
        meaning="Observed and tested predicted frame times are usable; unqualified times remain candidate-only. Physical uncertainty stays unknown and is not certified.",
    )
    record["id"] = fingerprint(record)
    return record


def _comparison_graph(requested, samples):
    pairs = []
    adj = {c: set() for c in requested}
    for a, b in combinations(requested, 2):
        left, ca = samples[a]
        right, cb = samples[b]
        count = 0
        span = 0.0
        p95 = None
        maximum = None
        tolerance = 0.5 * max(ca, cb) + 0.001
        if len(left) and len(right):
            j = np.searchsorted(right[:, 0], left[:, 0]).clip(0, len(right) - 1)
            lower = (j - 1).clip(0, len(right) - 1)
            j = np.where(
                abs(right[lower, 0] - left[:, 0]) < abs(right[j, 0] - left[:, 0]),
                lower,
                j,
            )
            ok = abs(right[j, 0] - left[:, 0]) <= tolerance
            count = int(ok.sum())
            if count:
                delta = abs(left[ok, 1] - right[j[ok], 1])
                p95 = float(np.quantile(delta, 0.95))
                maximum = float(delta.max())
                span = float(np.ptp(left[ok, 0]))
        connected = (
            count >= 30 and span >= 3 and maximum is not None and maximum <= 2.0 + 1e-12
        )
        if connected:
            adj[a].add(b)
            adj[b].add(a)
        pairs.append(
            dict(
                cameras=[a, b],
                matched_held_out_observed_frames=count,
                span_s=span,
                matching_tolerance_s=tolerance,
                raw_residual_difference_p95_ms=p95,
                maximum_ms=maximum,
                comparison_edge=connected,
            )
        )
    seen = set()
    todo = [requested[0]] if requested else []
    while todo:
        c = todo.pop()
        if c not in seen:
            seen.add(c)
            todo.extend(adj[c] - seen)
    connected = len(seen) == len(requested) and len(requested) >= 3
    return pairs, connected


def _refit_samples(validation, indexes, original_samples, shift):
    samples = {}
    for v in validation["manifest"]["refit_result"]["videos"]:
        vid = v["video_id"]
        cam = v["camera_id"]
        held = []
        ev = validation["evidence"][vid]
        ix = indexes[vid]
        times = ix["pts"] * ix["time_base_numerators"] / ix["time_base_denominators"]
        for d in v["domains"]:
            if d["clock"] is None:
                continue
            clock = d["clock"]
            prefix = f"domain{d['pts_segment']}_"
            selected = ~ev[prefix + "training"] & (ev[prefix + "support_code"] == 1)
            for i in np.flatnonzero(selected):
                phases = ev[prefix + "phase_residual_ms"][
                    i, ev[prefix + "shape_accepted"][i]
                ]
                if not len(phases):
                    continue
                unwrapped = phases[0] + (phases - phases[0] + 6) % 12 - 6
                residual = float((np.median(unwrapped) + 6) % 12 - 6)
                ordinal = int(ev[prefix + "ordinals"][i])
                held.append(
                    (
                        float(
                            times[ordinal] * clock["rate"] + clock["offset_s"] + shift
                        ),
                        residual,
                    )
                )
        samples[cam] = (
            np.asarray(sorted(held), float).reshape(-1, 2),
            original_samples[cam][1],
        )
    return samples
