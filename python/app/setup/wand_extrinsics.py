# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Observed-clock selection of stationary wand stops across camera subsets."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Sequence

from posetrak.sync.time_map import TimeMap
from posetrak.sync.values import FrameAddress, SupportKind

from app.setup.box_video import StationaryRun


@dataclass(frozen=True)
class CameraRunBinding:
    camera: str
    video_id: str
    index_space_id: str
    run: StationaryRun
    frame_period_s: float


@dataclass(frozen=True)
class ClockGuard:
    seconds: float | None
    source: str = "empirical tested clock bound"


@dataclass(frozen=True)
class StopFrame:
    camera: str
    address: FrameAddress
    time_s: float
    support_kind: SupportKind


@dataclass(frozen=True)
class StopIntersection:
    start_s: float
    end_s: float
    representative_s: float
    frames: tuple[StopFrame, ...]
    pair_spread_s: float
    cameras: tuple[str, ...]
    guard_sources: tuple[str, ...]
    support_mix: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class StopExclusion:
    camera: str
    frame_range: tuple[int, int]
    reason: str


@dataclass(frozen=True)
class StopSelection:
    intersections: tuple[StopIntersection, ...]
    exclusions: tuple[StopExclusion, ...]
    unique_stop_count: int
    refusal_reasons: tuple[str, ...] = ()

    @property
    def support_mix_by_subset(self) -> tuple[tuple[tuple[str, ...], tuple[tuple[str, int], ...]], ...]:
        mixes: dict[tuple[str, ...], dict[str, int]] = {}
        for stop in self.intersections:
            counts = mixes.setdefault(stop.cameras, {})
            for support, count in stop.support_mix:
                counts[support] = counts.get(support, 0) + count
        return tuple((subset, tuple(sorted(counts.items()))) for subset, counts in sorted(mixes.items()))


def select_stationary_stop_intersections(
    camera_runs: Mapping[str, Sequence[CameraRunBinding]],
    clock: TimeMap,
    *,
    guards: Mapping[str, ClockGuard] | None = None,
    provisional_guard_s: float = 0.015,
    minimum_run_s: float = 0.10,
    minimum_cameras: int = 3,
    accepted_support_kinds: Sequence[SupportKind | str] = (
        SupportKind.OBSERVED, SupportKind.PREDICTED, SupportKind.UNQUALIFIED),
) -> StopSelection:
    """Intersect stationary runs and select nearest native frames on permitted clocks.

    Run endpoints and candidate frames are mapped by their native ordinal via the
    immutable typed time map. The caller explicitly chooses eligible support classes;
    every class of a fine clock is accepted by default, coarse timing is not: a camera timed
    only by the wand's code is too loose to intersect stationary runs with the others. Unsupported frames with
    no model remain ineligible. A missing per-camera bound uses the provisional guard.
    """
    if minimum_cameras < 2 or provisional_guard_s < 0 or minimum_run_s < 0:
        raise ValueError("invalid stop-selection limits")
    guards = guards or {}
    accepted_support = frozenset(SupportKind(kind) for kind in accepted_support_kinds)
    if not accepted_support:
        raise ValueError("at least one timing support class must be accepted")
    exclusions: list[StopExclusion] = []
    eligible: dict[str, list[tuple]] = {}
    for camera, runs in camera_runs.items():
        eligible[camera] = []
        for binding in runs:
            if binding.camera != camera:
                exclusions.append(StopExclusion(camera, (binding.run.first_frame, binding.run.last_frame), "wrong_camera_identity"))
                continue
            if binding.video_id not in clock.videos or clock.videos[binding.video_id].ledger.id != binding.index_space_id:
                exclusions.append(StopExclusion(camera, (binding.run.first_frame, binding.run.last_frame), "wrong_source_identity"))
                continue
            if binding.frame_period_s <= 0:
                exclusions.append(StopExclusion(camera, (binding.run.first_frame, binding.run.last_frame), "invalid_frame_period"))
                continue
            points = []
            reason = None
            for sample in binding.run.samples:
                try:
                    address = clock.address(binding.video_id, sample.frame_idx)
                except (KeyError, ValueError, IndexError):
                    reason = "wrong_source_identity"
                    break
                points.append((None, address))
            if reason is None and len({p[1].pts_segment for p in points}) > 1:
                reason = "pts_reset_or_nonmonotonic_time"
            if reason is None:
                edge_estimates = [clock.time_for_frame(points[0][1]), clock.time_for_frame(points[-1][1])]
                for estimate in edge_estimates:
                    if not estimate.usable or estimate.support_kind not in accepted_support:
                        reason = "unsupported_timing" if not estimate.usable else f"{estimate.support_kind.value}_timing_excluded"
                        break
                if reason is None:
                    points = [(edge_estimates[0].time_s, points[0][1]), (edge_estimates[1].time_s, points[-1][1])]
                    if points[1][0] <= points[0][0]:
                        reason = "pts_reset_or_nonmonotonic_time"
            if reason is not None:
                exclusions.append(StopExclusion(camera, (binding.run.first_frame, binding.run.last_frame), reason))
                continue
            guard = guards.get(camera)
            if guard is None or guard.seconds is None:
                guard_s, guard_source = provisional_guard_s, f"provisional {provisional_guard_s * 1000:g} ms guard (no tested bound)"
            else:
                guard_s, guard_source = guard.seconds, guard.source
            if guard_s < 0:
                raise ValueError("clock guards must be non-negative")
            start, end = points[0][0] + guard_s, points[-1][0] - guard_s
            if end - start < minimum_run_s:
                exclusions.append(StopExclusion(camera, (binding.run.first_frame, binding.run.last_frame), "run_too_short_after_guard"))
                continue
            eligible[camera].append((start, end, binding, points, guard_source,
                points[0][1].ordinal, points[-1][1].ordinal))

    intersections: list[StopIntersection] = []
    names = sorted(eligible)
    for size in range(minimum_cameras, len(names) + 1):
        for subset in combinations(names, size):
            combinations_of_runs = [eligible[c] for c in subset]
            if any(not rows for rows in combinations_of_runs):
                continue
            # A single physical interval can intersect multiple stationary runs if a
            # dropped detection split one camera's scan; enumerate only overlapping tuples.
            def visit(i, chosen):
                # Adding a run can only shorten the common overlap, and nothing is
                # recorded before that test, so a short partial tuple ends its branch.
                if chosen and min(r[1] for r in chosen) - max(r[0] for r in chosen) < minimum_run_s:
                    return
                if i < len(subset):
                    for row in combinations_of_runs[i]:
                        visit(i + 1, chosen + [row])
                    return
                start = max(row[0] for row in chosen)
                end = min(row[1] for row in chosen)
                representative = (start + end) / 2
                selected = []
                for camera, row in zip(subset, chosen):
                    binding = row[2]
                    try:
                        nearest = clock.frame_at_time(binding.video_id, representative, selection="nearest")
                    except (KeyError, ValueError, TypeError):
                        exclusions.append(StopExclusion(camera, (binding.run.first_frame, binding.run.last_frame), "unsupported_timing"))
                        return
                    address = nearest.frame_address
                    if not nearest.usable or nearest.support_kind not in accepted_support:
                        reason = ("unsupported_timing" if not nearest.usable else
                                  f"{nearest.support_kind.value}_timing_excluded")
                        exclusions.append(StopExclusion(camera, (binding.run.first_frame, binding.run.last_frame), reason))
                        return
                    if address is None or address.index_space_id != binding.index_space_id:
                        exclusions.append(StopExclusion(camera, (binding.run.first_frame, binding.run.last_frame), "wrong_source_identity"))
                        return
                    if not row[5] <= address.ordinal <= row[6]:
                        exclusions.append(StopExclusion(camera, (binding.run.first_frame, binding.run.last_frame), "representative_outside_stationary_run"))
                        return
                    verified = clock.time_for_frame(address)
                    if not verified.usable or verified.support_kind not in accepted_support:
                        reason = ("unsupported_timing" if not verified.usable else
                                  f"{verified.support_kind.value}_timing_excluded")
                        exclusions.append(StopExclusion(camera, (binding.run.first_frame, binding.run.last_frame), reason))
                        return
                    period = binding.frame_period_s
                    if (verified.time_s is None or not (start <= verified.time_s <= end)
                            or abs(verified.time_s - representative) > period):
                        exclusions.append(StopExclusion(camera, (binding.run.first_frame, binding.run.last_frame), "frame_selection_outside_guard"))
                        return
                    selected.append(StopFrame(camera, address, verified.time_s, verified.support_kind))
                times = [frame.time_s for frame in selected]
                spread = max(times) - min(times)
                if spread > max(row[2].frame_period_s for row in chosen):
                    return
                support_counts = {}
                for frame in selected:
                    support_counts[frame.support_kind.value] = support_counts.get(frame.support_kind.value, 0) + 1
                intersections.append(StopIntersection(start, end, representative, tuple(selected), spread,
                    tuple(subset), tuple(row[4] for row in chosen), tuple(sorted(support_counts.items()))))
            visit(0, [])

    intersections.sort(key=lambda x: (x.start_s, x.end_s, x.cameras))
    # Count one physical stop once even if a four-camera interval also appears in
    # several three-camera subsets. Keep all subset evidence for diagnostics.
    clusters: list[list[StopIntersection]] = []
    for item in intersections:
        match = next((group for group in clusters if max(item.start_s, min(x.start_s for x in group))
                      <= min(item.end_s, max(x.end_s for x in group))), None)
        if match is None:
            clusters.append([item])
        else:
            match.append(item)
    refusals = []
    if not intersections:
        if sum(bool(eligible[camera]) for camera in eligible) < minimum_cameras:
            refusals.append("too_few_observable_cameras")
        if any("unsupported_timing" in item.reason or "timing_excluded" in item.reason for item in exclusions):
            refusals.append("unsupported_timing")
        if any(item.reason == "wrong_source_identity" for item in exclusions):
            refusals.append("incompatible_source_or_intrinsics_binding")
        if not refusals:
            refusals.append("empty_guarded_intersection")
    return StopSelection(tuple(intersections), tuple(exclusions), len(clusters), tuple(refusals))
