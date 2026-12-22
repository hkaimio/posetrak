# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Qualification records for immutable diagnostic wand candidates."""

from itertools import combinations
from dataclasses import asdict
from .values import emission_epoch
import numpy as np
from .from_analysis import fingerprint
from .from_wand_analysis import coarse_clock, compile_wand_candidate
from .qualification_text import survey_note
from .time_map import TimeMap
from .wand_clock_validation import validate_clock_validation

SCHEMA = "posetrak.wand-qualification.v2"
# Timing level of a camera: fine (wand phase, within 1 ms where observed), coarse (wand code locks
# only, within the stated tolerance of its intervals) or none (no time in the map).
LEVELS = ("fine", "coarse", "none")
# Two cameras can be compared with each other; which one is wrong when they disagree takes a third.
MIN_TIMED_CAMERAS = 2
# A domain whose rejected frames are both rare overall and never bunched is reported like a clean one
# ("sparse_rejection"). The share keeps a handful of stray frames from labelling a camera, while staying
# well under the 5 % the held-out p95 test already tolerates; the per-second count separates stray frames
# from a burst, which a low share alone cannot (a burst in a long take is still a low share). Rejected
# frames stay unqualified and shown either way.
SPARSE_REJECTION_MAX_SHARE = 0.02
SPARSE_REJECTION_MAX_PER_SECOND = 12


# Two cameras are compared from this many shared check frames over this many seconds, and may differ this much.
COMPARED_FRAMES, COMPARED_SPAN_S, COMPARED_LIMIT_MS = 30, 3.0, 2.0


def _too_little(pair):
    """Whether two cameras share too few check frames to compare them, and none that disagrees."""
    return ((pair["matched_held_out_observed_frames"] < COMPARED_FRAMES or pair["span_s"] < COMPARED_SPAN_S)
            and (pair["maximum_ms"] or 0) <= COMPARED_LIMIT_MS)


def selects_itself(qualification):
    """Whether a timing can become the capture's without a person deciding.

    Args:
        qualification: The stored qualification record.

    Returns:
        True when it is ready, or when its only notes are that its two cameras share no moment to compare
        them at, or that a camera has no fine timing.
    """
    if qualification.get("status") != "partial":
        return qualification.get("status") == "ready"
    levels = qualification.get("camera_levels") or {}
    # A strip that has moved is of a bank that no timed camera reads.
    return all(code in ("not_compared", "leds_not_at_survey") or levels.get(code.split(":")[0], "fine") != "fine"
               for code in qualification["reasons"])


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


def rejection_load(rejected_ordinals, decoded, window):
    """Share of decoded frames rejected, and the most rejected frames in any *window* native frames.

    Args:
        rejected_ordinals: Native ordinals of the rejected frames.
        decoded: Number of observed plus contradicted frames.
        window: Window length in native frames (one second).

    Returns:
        ``(share, most_in_window)``; both 0 when nothing is rejected.
    """
    ords = np.sort(np.asarray(rejected_ordinals, int))
    if not len(ords):
        return 0.0, 0
    last = np.searchsorted(ords, ords + window, side="left")
    return len(ords) / max(decoded, 1), int((last - np.arange(len(ords))).max())


def _displaced_banks(videos):
    """The banks of a static target whose LEDs are beside their surveyed places.

    Args:
        videos: The videos of a decode result; ``led_check`` of one whose code could not be read says where each
            bank's LEDs are (:func:`posetrak.analysis.quick_wand.led_check`).

    Returns:
        Bank ids as text: those that a camera sees beside their places and none reads or sees in place, as a
        wrong lens or a wrong pose displaces them for one camera only.
    """
    checks = [(bank, c) for v in videos for bank, c in v.get("led_check", {}).items()]
    in_place = {str(c["bank"]) for v in videos for d in v["domains"] if d["clock"] for c in d["clock"]["contributors"]}
    in_place |= {bank for bank, c in checks if c["shift"] == 0 and not c["displaced"]}
    return {bank for bank, c in checks if c["displaced"]} - in_place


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

    Each camera gets a level (``LEVELS``). A camera with no time in the map is
    reported, not fatal: the capture is selectable when at least two cameras
    have a time, the fine cameras form one comparison graph and share an
    observed span (two that share too little to compare are noted instead), and no clock
    in the map is contradicted. A clock the checks contradict blocks selection, since the
    map would hand its times to consumers.

    Args:
        candidate: The immutable diagnostic candidate.
        request: Decode request the result answers.
        result: Decode result.
        sources: Host source bindings by video id.
        indexes: Native frame indexes by video id.
        evidence: Numeric evidence by video id.
        clock_validation: Optional producer-computed refit and coarse checks.

    Returns:
        The qualification record, with ``id`` its own fingerprint.

    Raises:
        ValueError: The candidate does not follow from the evidence, or is not diagnostic.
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
    notes = []
    levels = {}
    local_rejections = []
    excluded_intervals = []
    displaced = _displaced_banks(result["videos"])
    if displaced:
        notes.append("leds_not_at_survey")
    requested = sorted({v["camera_id"] for v in request["videos"]})
    if len(requested) < MIN_TIMED_CAMERAS:
        issues.append("at_least_two_requested_cameras_required")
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
        counts = {"observed": 0, "predicted": 0, "coarse": 0, "unqualified": 0}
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
        if not counts["coarse"]:
            del runs["coarse"]  # present only with coarse frames: records without them compare equal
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
        domain_levels = []
        for d in video["domains"]:
            dom = d["pts_segment"]
            prefix = f"domain{dom}_"
            rejected = [
                dict(r) for r in d["evidence_ranges"] if r["reason"] == "contradiction"
            ]
            blocked = []
            validation_record = None
            if d["status"] != "fine_decoded" or d["clock"] is None:
                level = "coarse" if coarse_clock(d, video) is not None else "none"
                domain_levels.append(level)
                if checked is not None and level == "coarse":
                    validation_record = checked["records"].get((vid, dom))
                    if validation_record is None:
                        blocked.append(f"missing:clock-validation.domains.{vid}.{dom}")
                    else:
                        blocked.extend(validation_record["reasons"])
                elif level == "coarse":
                    blocked.append("missing:clock-validation.json/coarse_checks")
                else:
                    notes.append(f"{cam}:domain{dom}:" + (
                        video["quick"]["reason"] if video.get("quick", {}).get("reason")
                        else "insufficient_calibration" if d["status"] == "not_found"
                        else "unresolved_clock_or_coarse_only"))
                domain_outcomes.append(dict(pts_segment=dom, level=level,
                                            classification="coarse" if level == "coarse" else "no_timing",
                                            reasons=blocked, rejected_intervals=[],
                                            validation=validation_record))
                issues.extend(f"{cam}:domain{dom}:{reason}" for reason in blocked)
                continue
            domain_levels.append("fine")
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
            codes = evidence[vid].get(prefix + "support_code", np.array([]))
            share, per_window = rejection_load(
                evidence[vid][prefix + "ordinals"][codes == 2] if len(codes) else [],
                int(np.count_nonzero((codes == 1) | (codes == 2))),
                max(1, round(1 / cadence)) if cadence > 0 else n,
            )
            sparse = bool(rejected) and (
                share <= SPARSE_REJECTION_MAX_SHARE
                and per_window <= SPARSE_REJECTION_MAX_PER_SECOND
            )
            classification = (
                (
                    "insufficient_calibration"
                    if "insufficient_calibration" in blocked
                    else "unresolved_clock_epoch_contradiction"
                )
                if blocked
                else "sparse_rejection"
                if sparse
                else "local_rejection"
                if rejected
                else "clean"
            )
            domain_outcomes.append(
                dict(
                    pts_segment=dom,
                    level="fine",
                    classification=classification,
                    reasons=blocked,
                    rejected_intervals=rejected,
                    rejected_share=share,
                    most_rejected_in_one_second=per_window,
                    validation=validation_record,
                )
            )
            issues.extend(f"{cam}:domain{dom}:{reason}" for reason in blocked)
            if rejected and not blocked and not sparse:
                local_rejections.append(f"{cam}:domain{dom}:local_rejection")
            clock = d["clock"]
            prefix = f"domain{d['pts_segment']}_"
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
        timed = [level for level in domain_levels if level != "none"]
        level = "none" if not timed else "coarse" if "coarse" in timed else "fine"
        levels[cam] = level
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
            level=level,
            outcome=video["status"],
            native_frames=n,
            observed_frames=counts["observed"],
            predicted_frames=counts["predicted"],
            coarse_frames=counts["coarse"],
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
        if "quick" in video:  # present only then: records without it compare equal
            cameras[cam]["quick"] = True
        if level != "fine":
            notes.append(f"{cam}:{level}_timing")
            if "quick" in video:
                notes.append(f"{cam}:only_quick")
            if video.get("led_check") and not displaced & video["led_check"].keys():
                notes.append(f"{cam}:code_not_read")
        elif not counts["observed"]:
            issues.append(f"{cam}:no_observed_support")
        for interval in wire["intervals"]:
            if interval["support_kind"] == "unqualified":
                excluded_intervals.append(dict(camera_id=cam, video_id=vid, **interval))
    # The phase comparison and the common observed span are over the fine cameras; a coarse camera
    # is checked by its own held-out code locks instead.
    fine_cameras = [c for c in requested if levels.get(c) == "fine"]
    if sum(levels.get(c, "none") != "none" for c in requested) < MIN_TIMED_CAMERAS:
        issues.append("fewer_than_two_timed_cameras")
    pairs, connected = _comparison_graph(fine_cameras, samples)
    # Two cameras with too little footage in common cannot contradict each other either.
    not_compared = len(fine_cameras) == 2 and _too_little(pairs[0])
    refit_pairs = None
    refit_connected = None
    if checked is not None:
        refit_samples = _refit_samples(clock_validation, indexes, samples, shift)
        refit_pairs, refit_connected = _comparison_graph(fine_cameras, refit_samples)
        not_compared = not_compared and _too_little(refit_pairs[0])
        if not refit_connected and not not_compared:
            issues.append("held_out_refit_comparison_graph_disconnected")
    if not_compared:
        notes.append("not_compared")
    elif not connected:
        issues.append("held_out_comparison_graph_disconnected")
    sets = list(combinations(fine_cameras, 2)) + (
        [tuple(fine_cameras)] if len(fine_cameras) > 2 else []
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
        (r["observed_spans_s"] for r in common if r["cameras"] == fine_cameras),
        spans[fine_cameras[0]] if len(fine_cameras) == 1 else [],
    )
    if fine_cameras and not full_common and not not_compared:
        issues.append("no_common_observed_span")
    if len(epochs) != 1 or len(references) != 1:
        issues.append("incompatible_emission_epoch_or_reference")
    status = "needs-attention" if issues else "partial" if local_rejections or notes else "ready"
    note = survey_note(request["target"])
    record = dict(
        schema=SCHEMA,
        policy="interval-tested-prediction-v3",
        selectable=not issues,
        local_rejections=local_rejections,
        excluded_intervals=excluded_intervals,
        validation_evidence_id=checked["id"] if checked else None,
        candidate_id=candidate["id"],
        candidate_sha256=fingerprint(candidate),
        **({"target_note": note} if note else {}),  # present only then, as "quick" above
        capture_id=candidate["capture_id"],
        analysis_sha256=fingerprint(result),
        sources_sha256=fingerprint(sources),
        requested_cameras=requested,
        status=status,
        reasons=issues + notes if issues else local_rejections + notes,
        camera_levels={c: levels.get(c, "none") for c in requested},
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
            count >= COMPARED_FRAMES and span >= COMPARED_SPAN_S and maximum <= COMPARED_LIMIT_MS + 1e-12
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
    connected = len(seen) == len(requested)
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
