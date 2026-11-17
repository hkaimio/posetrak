# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Pure observed-only admission records for immutable diagnostic wand candidates."""

from itertools import combinations
from dataclasses import asdict
from .values import emission_epoch
import numpy as np
from .from_analysis import fingerprint
from .from_wand_analysis import compile_wand_candidate
from .time_map import TimeMap

SCHEMA = "posetrak.wand-qualification.v1"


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


def qualify_wand_candidate(candidate, request, result, *, sources, indexes, evidence):
    """Recompile evidence before qualification; never promote a support interval.

    A camera with any contradictory evidence cannot be ready. Such analyses may
    be retained for inspection, but group selection must refuse them. Pair edges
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
        raise ValueError("Diagnostic candidate differs from validated evidence")
    if (
        candidate["admission"] != "diagnostic_only"
        or candidate["selectable"] is not False
    ):
        raise ValueError("Immutable diagnostic candidate required")
    timeline = TimeMap(candidate["time_map"])
    cameras = {}
    samples = {}
    spans = {}
    issues = []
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
        observed = 0
        for ordinal in range(n):
            estimate = timeline.time_for_frame(timeline.address(vid, ordinal))
            observed += int(estimate.usable)
            if not estimate.usable:
                reason = estimate.to_dict()["reason"]
                reasons[reason] = reasons.get(reason, 0) + 1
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
            if interval["support"] != "observed-supported":
                continue
            first, last = interval["first_frame"], interval["end_frame"] - 1
            if last <= first:
                continue
            a = timeline.time_for_frame(timeline.address(vid, first))
            b = timeline.time_for_frame(timeline.address(vid, last))
            if a.usable and b.usable:
                camera_spans.append([a.time_s, b.time_s])
        for d in video["domains"]:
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
        cameras[cam] = dict(
            video_id=vid,
            outcome=video["status"],
            native_frames=n,
            observed_frames=observed,
            unsupported_frames=n - observed,
            unsupported_reasons=reasons,
            contradictory_frames=contradictions,
            all_domains_fine=fine,
            observed_spans_s=spans[cam],
        )
        if not fine:
            issues.append(f"{cam}:not_fine_decoded")
        if contradictions:
            issues.append(f"{cam}:contradictory_evidence")
        if not observed:
            issues.append(f"{cam}:no_observed_support")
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
            )
        )
    full_common = next(
        (r["observed_spans_s"] for r in common if r["cameras"] == requested), []
    )
    if not full_common:
        issues.append("no_common_observed_span")
    if len(epochs) != 1 or len(references) != 1:
        issues.append("incompatible_emission_epoch_or_reference")
    severe = (
        any("contradictory" in r or "ambiguous_time_domain" in r for r in issues)
        or "incompatible_emission_epoch_or_reference" in issues
        or len(requested) < 3
        or any(v["outcome"] == "ambiguous" for v in cameras.values())
    )
    status = (
        "ready"
        if not issues
        else "needs-attention"
        if severe or not any(c["observed_frames"] for c in cameras.values())
        else "partial"
    )
    record = dict(
        schema=SCHEMA,
        policy="observed-only-v1",
        candidate_id=candidate["id"],
        candidate_sha256=fingerprint(candidate),
        capture_id=candidate["capture_id"],
        analysis_sha256=fingerprint(result),
        sources_sha256=fingerprint(sources),
        requested_cameras=requested,
        status=status,
        reasons=issues,
        cameras=cameras,
        pairs=pairs,
        connected_comparison_graph=connected,
        common_usable_spans=common,
        relative_reference=dict(
            status="image-derived-unverified",
            reference_ids=sorted(references),
            epoch_ids=sorted(epochs),
        ),
        uncertainty=dict(covariance=None, physical_systematic=None, status="unknown"),
        meaning="Observed-only storage; selection requires ready and explicit acceptance of unknown uncertainty. No physical accuracy certification.",
    )
    record["id"] = fingerprint(record)
    return record
