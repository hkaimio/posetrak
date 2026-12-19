# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Resolve refinement input ranges against an immutable capture time map."""

from dataclasses import dataclass
from math import isfinite

from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.wand_analysis import selected_wand_config_id


@dataclass(frozen=True)
class NativeRange:
    pts_segment: int
    first_frame: int
    end_frame: int


def refinement_input(session, capture_id, parent_id, start_s, end_s):
    """Return the parent and its native half-open ranges on shared time."""
    if not all(isinstance(t, (int, float)) and isfinite(t) for t in (start_s, end_s)):
        raise ValueError("Refinement requires finite start and end times")
    if start_s >= end_s:
        raise ValueError("Refinement start must be earlier than its end")
    owner = session.execute("SELECT shot_id FROM sync_configs WHERE id=?", (parent_id,)).fetchone()
    if owner is None or owner[0] != capture_id:
        raise ValueError("Refinement parent must belong to the capture")
    if selected_wand_config_id(session, capture_id) != parent_id:
        raise ValueError("Refinement parent must be the selected capture synchronization")
    parent = SyncConfigRepository(session).load_policy(parent_id)
    return parent, native_refinement_ranges(parent.clock(), start_s, end_s)


def native_refinement_ranges(clock, start_s, end_s):
    """Map a shared-time range to consecutive ordinals within each native PTS domain."""
    earliest, latest = float("inf"), float("-inf")
    result = {}
    for video_id, video in clock.videos.items():
        ranges = []
        for frame in video.ledger.frames:
            estimate = clock.time_for_frame(clock.address(video_id, frame.ordinal))
            if not estimate.usable:
                continue
            stamp = estimate.time_s
            earliest = min(earliest, stamp)
            latest = max(latest, stamp)
            # A refinement adds observed frames to a fine clock; a camera timed by coarse code
            # locks has none to add to.
            if not start_s <= stamp < end_s or estimate.support_kind == "coarse":
                continue
            segment = frame.pts_segment
            ordinal = frame.ordinal
            if ranges and ranges[-1].pts_segment == segment and ranges[-1].end_frame == ordinal:
                ranges[-1] = NativeRange(segment, ranges[-1].first_frame, ordinal + 1)
            else:
                ranges.append(NativeRange(segment, ordinal, ordinal + 1))
        if ranges:
            result[video_id] = tuple(ranges)
    if not result or start_s < earliest or end_s > latest:
        raise ValueError("Refinement range is outside the capture timing")
    return result

def refine(session, capture_id, parent_id, start_s, end_s, *, request, sources, output,
           workers, resource_cap, trial_id=None, set_effective=False, progress=lambda event: None,
           cancelled=lambda: False, first_pass_dir=None):
    """Run the existing native analyser, then publish a sparse observed overlay."""
    from dataclasses import asdict
    from copy import deepcopy

    from .wand_capture import analyze_reusable_wand_capture
    from posetrak.db.time_maps import import_time_map
    from posetrak.db.trial_sync import set_trial_effective_config
    from posetrak.db.wand_analysis import _bindings, _transaction, read_wand_bundle
    from posetrak.sync.time_map import TimeMap

    if set_effective and trial_id is None:
        raise ValueError("--set-effective requires a trial")
    parent, ranges = refinement_input(session, capture_id, parent_id, start_s, end_s)
    original = parent.clock()
    request = deepcopy(request)
    if set(ranges) != {v["video_id"] for v in request["videos"]}:
        raise ValueError("Refinement requires native range coverage for every requested camera")
    request["options"] = dict(request.get("options", {}))
    request["options"].pop("coverage_profile", None)
    request["options"].pop("coverage_extra_frames", None)
    for video in request["videos"]:
        video["refinement_native_ranges"] = [asdict(r) for r in ranges[video["video_id"]]]

    bindings = _bindings(session, capture_id, sources)
    analyze_reusable_wand_capture(
        request, sources=sources, output=output, capture_id=capture_id,
        workers=workers, resource_cap=resource_cap, progress=progress, cancelled=cancelled,
        first_pass_dir=first_pass_dir,
    )
    values, _, files = read_wand_bundle(output)
    measurement = TimeMap(values["candidate"]["time_map"])
    document, diagnostics = build_refinement_overlay(
        original, measurement, ranges, parent_id, values["result"], output,
    )
    from posetrak.sync.from_analysis import fingerprint
    document["provenance"]["refinement_bundle_sha256"] = fingerprint(files)
    with _transaction(session, "publish_trial_refinement"):
        if selected_wand_config_id(session, capture_id) != parent_id:
            raise ValueError("Selected capture synchronization changed during refinement")
        if bindings != _bindings(session, capture_id, sources):
            raise ValueError("Capture source bindings changed during refinement")
        config = import_time_map(session, capture_id, document, verify_sources=False)
        if set_effective:
            set_trial_effective_config(session, trial_id, config, "Wand trial refinement")
        # Checked last, so a cancel at any earlier point rolls the publication back.
        if cancelled():
            raise InterruptedError("Wand refinement cancelled; nothing was published")
    return dict(sync_config_id=config, parent_sync_config_id=parent_id,
                trial_id=trial_id, effective=set_effective, cameras=diagnostics)


def _require_equivalent_ledgers(parent, measured, video_id):
    from posetrak.sync.identity import frame_ledger_id

    def refuse(field):
        raise ValueError(f"Refinement native ledger differs from parent for {video_id}: {field}")

    for label, ledger in (("parent", parent), ("measurement", measured)):
        if ledger["id"] != frame_ledger_id(ledger):
            refuse(f"{label}.id")
    for field in ("source_sha256", "stream_index", "transform_id"):
        if parent[field] != measured[field]:
            refuse(field)
    first, second = parent["frames"], measured["frames"]
    if len(first) != len(second):
        refuse("frames.length")
    for index, (a, b) in enumerate(zip(first, second)):
        for field in ("time_base", "ordinal", "pts", "pts_segment"):
            if a[field] != b[field]:
                refuse(f"frames[{index}].{field}")
    if parent["translations"] != measured["translations"]:
        refuse("translations")


def build_refinement_overlay(parent, measurement, ranges, parent_id, result, bundle):
    """Only promote measured frames that agree with the unchanged parent clock."""
    import numpy as np
    from pathlib import Path

    from posetrak.sync.from_wand_analysis import V2_OBSERVED_GATE_MS

    base_doc = parent.document
    measured_doc = measurement.document
    prior = base_doc["provenance"]
    check = measured_doc["provenance"]
    for field in ("emission_group_id", "run_id", "target_sha256"):
        if prior.get(field) != check.get(field):
            raise ValueError(f"Refinement differs from parent in {field}")
    shift = float(prior["epoch_shift_s"]) - float(check["epoch_shift_s"])
    document = {**base_doc, "videos": {}, "provenance": {
        **prior, "parent_sync_config_id": parent_id, "refinement_overlay": True,
        "refinement_candidate_id": check["candidate_id"],
    }}
    diagnostics = {}
    clock_changes = {}
    results = {v["video_id"]: (i, v) for i, v in enumerate(result["videos"])}
    labels = ("observed", "predicted", "unqualified")
    gate = V2_OBSERVED_GATE_MS
    for vid, spans in ranges.items():
        base = base_doc["videos"][vid]
        measured = measured_doc["videos"][vid]
        _require_equivalent_ledgers(base["ledger"], measured["ledger"], vid)
        index, video_result = results[vid]
        before = dict.fromkeys(labels, 0)
        after = dict.fromkeys(labels, 0)
        deltas = []
        replacements = []
        clock_changes[vid] = []
        base_intervals = iter(base["intervals"])
        interval = next(base_intervals, None)
        with np.load(Path(bundle) / f"video-{index:03d}" / "evidence.npz", allow_pickle=False) as data:
            known = {}
            for domain in video_result["domains"]:
                key = f"domain{domain['pts_segment']}_"
                if key + "ordinals" not in data:
                    continue
                for ordinal, code, phase, reliable in zip(
                    data[key + "ordinals"], data[key + "support_code"],
                    data[key + "phase_residual_ms"], data[key + "reliable"],
                ):
                    known[int(ordinal)] = (code, min(abs(phase[reliable]), default=float("inf")))
            for span in spans:
                samples = []
                for frame in range(span.first_frame, span.end_frame):
                    if frame not in known:
                        raise ValueError(f"Refinement did not measure requested native range for {vid}")
                    while interval is not None and interval["end_frame"] <= frame:
                        interval = next(base_intervals, None)
                    old = parent.time_for_frame(parent.address(vid, frame))
                    new = measurement.time_for_frame(measurement.address(vid, frame))
                    if not new.usable:
                        raise ValueError(f"Refinement did not establish a clock for {vid}, frame {frame}")
                    delta = (new.time_s + shift - old.time_s) * 1000.0
                    if abs(delta) > gate:
                        raise ValueError(f"Refinement disagrees with parent for {vid}, frame {frame}: {delta:.3f} ms")
                    deltas.append(delta)
                    samples.append((old.time_s, delta))
                    state = old.support_kind.value
                    before[state] += 1
                    code, residual = known[frame]
                    if (state != "observed" and new.support_kind.value == "observed"
                            and code == 1 and abs(delta) + residual <= gate
                            and interval["support_kind"] != "observed"):
                        if (replacements and replacements[-1]["end_frame"] == frame
                                and replacements[-1]["first_frame"] >= interval["first_frame"]):
                            replacements[-1]["end_frame"] += 1
                        else:
                            replacements.append(dict(first_frame=frame, end_frame=frame + 1,
                                model_id=interval["model_id"], support_kind="observed",
                                evidence="optical_fine"))
                        state = "observed"
                    after[state] += 1
                lo, offset = samples[0]
                hi, last = samples[-1]
                slope = (last - offset) / (hi - lo) if hi > lo else 0.0
                clock_changes[vid].append(dict(
                    pts_segment=span.pts_segment, start_s=lo, end_s=hi,
                    start_delta_ms=offset, measured_rate_change_ppm=slope * 1000.0,
                ))
        diagnostic = dict(before=before, after=after, min_clock_delta_ms=min(deltas),
                          max_clock_delta_ms=max(deltas), ranges=clock_changes[vid],
                          relative_delta_ms={})
        diagnostics[vid] = diagnostic
        if replacements:
            document["videos"][vid] = {**base, "intervals": replacements}
    from itertools import combinations
    for left, right in combinations(clock_changes, 2):
        differences = []
        for a in clock_changes[left]:
            for b in clock_changes[right]:
                start = max(a["start_s"], b["start_s"])
                end = min(a["end_s"], b["end_s"])
                if start > end:
                    continue
                for t in (start, end):
                    da = a["start_delta_ms"] + (t - a["start_s"]) * a["measured_rate_change_ppm"] / 1000
                    db = b["start_delta_ms"] + (t - b["start_s"]) * b["measured_rate_change_ppm"] / 1000
                    differences.append(abs(da - db))
        if differences:
            worst = max(differences)
            if worst > gate:
                raise ValueError(f"Refinement relative offsets disagree for {left}/{right}: {worst:.3f} ms")
            diagnostics[left]["relative_delta_ms"][right] = worst
            diagnostics[right]["relative_delta_ms"][left] = worst
    if not document["videos"]:
        raise ValueError("Refinement found no additional observed frames within the parent gate")
    return document, diagnostics
