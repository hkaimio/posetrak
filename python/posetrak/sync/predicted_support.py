# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Wire-independent vocabulary and reference rules for predicted frame timing.

This is a stage-0 specification/evaluator. It does not read wire documents,
databases, media, ledgers, or the current v1 TimeMap classes.
"""

from dataclasses import dataclass
from enum import StrEnum
import math


class SupportKind(StrEnum):
    """Evidence supporting a usable candidate frame time."""

    OBSERVED = "observed"
    PREDICTED = "predicted"
    UNQUALIFIED = "unqualified"


class EstimateReason(StrEnum):
    """Stable, wire-independent qualification and refusal reasons."""

    NO_CLOCK_CANDIDATE = "no_clock_candidate"
    SOURCE_MAPPING_MISSING = "source_mapping_missing"
    SOURCE_MAPPING_AMBIGUOUS = "source_mapping_ambiguous"
    PTS_DOMAIN_MISMATCH = "pts_domain_mismatch"
    EPOCH_AMBIGUOUS = "epoch_ambiguous"
    EPOCH_INCOMPATIBLE = "epoch_incompatible"
    COARSE_ONLY = "coarse_only"
    CONTRADICTORY_MODEL = "contradictory_model"
    LEGACY_FRAME_UNSUPPORTED = "legacy_frame_unsupported"
    EXTRAPOLATION_NOT_TESTED = "extrapolation_not_tested"
    OUTSIDE_TESTED_ENVELOPE = "outside_tested_envelope"
    PAIR_ENVELOPE_MISSING = "pair_envelope_missing"
    PAIR_ENVELOPE_EXCEEDED = "pair_envelope_exceeded"


class UncertaintyState(StrEnum):
    """No numeric uncertainty is currently justified by the optical evidence."""

    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ConfigRefusal:
    """A hard config/run refusal; this is not a per-frame support state."""

    reason: EstimateReason


@dataclass(frozen=True, slots=True)
class FrameTimeEstimate:
    """Candidate shared time and evidence class for one source frame.

    A usable result always has finite `time_s` and a `support_kind`. A candidate
    outside tested support remains available as `unqualified`. Hard failures
    return ConfigRefusal instead. Physical/systematic uncertainty remain
    explicit unknown values, never numeric zero.
    """

    time_s: float
    support_kind: SupportKind
    nearest_anchor_distance_s: float | None = None
    bracketing_gap_s: float | None = None
    tested_distance_limit_s: float | None = None
    tested_bracketing_gap_limit_s: float | None = None
    reason: EstimateReason | None = None
    physical_uncertainty: UncertaintyState = UncertaintyState.UNKNOWN
    systematic_uncertainty: UncertaintyState = UncertaintyState.UNKNOWN


@dataclass(frozen=True, slots=True)
class PairTimeEstimate:
    """Relative B-minus-A timing with a separately tested pair envelope."""

    relative_offset_ms: float
    support_kind: SupportKind
    joint_anchor_distance_s: float | None = None
    joint_bracketing_gap_s: float | None = None
    tested_joint_bracketing_gap_limit_s: float | None = None
    reason: EstimateReason | None = None


@dataclass(frozen=True, slots=True)
class SourceFrameMapping:
    """Resolution of a sequence row to one source-native frame identity."""

    usable: bool
    source_frame_id: str | None
    use_build_time: bool
    reason: EstimateReason | None = None


def _refuse(reason: EstimateReason) -> ConfigRefusal:
    return ConfigRefusal(reason)


def evaluate_frame(
    *,
    query_s: float,
    affine_rate: float | None,
    affine_offset_s: float | None,
    anchors_s: tuple[float, ...] | list[float] = (),
    max_interpolation_gap_s: float | None = None,
    max_interpolation_anchor_distance_s: float | None = None,
    max_extrapolation_before_s: float | None = None,
    max_extrapolation_after_s: float | None = None,
    direct_observation: bool = False,
    source_match_count: int = 1,
    pts_domain_matches: bool = True,
    epoch_state: str = "resolved",
    model_quality: str = "fine",
    model_contradictory: bool = False,
    legacy_observed_only: bool = False,
    legacy_time_s: float | None = None,
    legacy_frame_supported: bool = True,
) -> FrameTimeEstimate | ConfigRefusal:
    """Evaluate one frame using explicit source, epoch, clock and holdout facts.

    All distances are seconds in the shared/reference timeline. Limits are
    inclusive. Only measured/tested envelopes qualify prediction.
    """
    if source_match_count == 0:
        return _refuse(EstimateReason.SOURCE_MAPPING_MISSING)
    if source_match_count != 1:
        return _refuse(EstimateReason.SOURCE_MAPPING_AMBIGUOUS)
    if not pts_domain_matches:
        return _refuse(EstimateReason.PTS_DOMAIN_MISMATCH)
    if epoch_state != "resolved":
        reason = (EstimateReason.EPOCH_AMBIGUOUS if epoch_state == "ambiguous"
                  else EstimateReason.EPOCH_INCOMPATIBLE)
        return _refuse(reason)
    if model_contradictory:
        return _refuse(EstimateReason.CONTRADICTORY_MODEL)
    if model_quality == "coarse_only":
        return _refuse(EstimateReason.COARSE_ONLY)

    if legacy_observed_only:
        if (not legacy_frame_supported or legacy_time_s is None
                or not math.isfinite(legacy_time_s)):
            return _refuse(EstimateReason.LEGACY_FRAME_UNSUPPORTED)
        return FrameTimeEstimate(float(legacy_time_s), SupportKind.OBSERVED,
                                 nearest_anchor_distance_s=0.0 if direct_observation else None,
                                 tested_distance_limit_s=0.0)

    if (affine_rate is None or affine_offset_s is None
            or not math.isfinite(query_s) or not math.isfinite(affine_rate)
            or not math.isfinite(affine_offset_s)):
        return _refuse(EstimateReason.NO_CLOCK_CANDIDATE)

    candidate = affine_rate * query_s + affine_offset_s
    if not math.isfinite(candidate):
        return _refuse(EstimateReason.NO_CLOCK_CANDIDATE)
    if direct_observation:
        return FrameTimeEstimate(candidate, SupportKind.OBSERVED,
                                 nearest_anchor_distance_s=0.0,
                                 tested_distance_limit_s=0.0)

    anchors = sorted(float(t) for t in anchors_s if math.isfinite(t))
    before = [t for t in anchors if t <= query_s]
    after = [t for t in anchors if t >= query_s]
    low = before[-1] if before else None
    high = after[0] if after else None

    if low is not None and high is not None:
        gap = high - low
        distance = min(query_s - low, high - query_s)
        distance_limit = max_interpolation_anchor_distance_s
        gap_limit = max_interpolation_gap_s
        if (gap_limit is not None and gap <= gap_limit
                and distance_limit is not None and distance <= distance_limit):
            return FrameTimeEstimate(candidate, SupportKind.PREDICTED, distance,
                                     gap, distance_limit, gap_limit)
        return FrameTimeEstimate(candidate, SupportKind.UNQUALIFIED, distance,
                                 gap, distance_limit, gap_limit,
                                 EstimateReason.OUTSIDE_TESTED_ENVELOPE)

    if low is None and high is not None:
        distance, limit = high - query_s, max_extrapolation_before_s
    elif high is None and low is not None:
        distance, limit = query_s - low, max_extrapolation_after_s
    else:
        distance, limit = None, None
    if distance is not None and limit is not None and distance <= limit:
        return FrameTimeEstimate(candidate, SupportKind.PREDICTED,
                                 distance, None, limit)
    reason = (EstimateReason.OUTSIDE_TESTED_ENVELOPE if limit is not None
              else EstimateReason.EXTRAPOLATION_NOT_TESTED)
    return FrameTimeEstimate(candidate, SupportKind.UNQUALIFIED, distance,
                             None, limit, None, reason)


def evaluate_pair_relative(
    camera_a: FrameTimeEstimate | ConfigRefusal,
    camera_b: FrameTimeEstimate | ConfigRefusal,
    *,
    query_s: float,
    joint_anchor_times_s: tuple[float, ...] | list[float],
    max_joint_bracketing_gap_s: float | None,
) -> PairTimeEstimate | ConfigRefusal:
    """Evaluate B-minus-A timing against independent joint-overlap evidence.

    The pair query is qualified only if joint-overlap anchors bracket it, their
    gap is within the pair-specific inclusive limit, and each camera estimate
    is itself qualified. Per-camera envelopes never substitute for this one.
    """
    if isinstance(camera_a, ConfigRefusal):
        return camera_a
    if isinstance(camera_b, ConfigRefusal):
        return camera_b
    delta_ms = (camera_b.time_s - camera_a.time_s) * 1000.0
    anchors = sorted(float(t) for t in joint_anchor_times_s if math.isfinite(t))
    before = [t for t in anchors if t <= query_s]
    after = [t for t in anchors if t >= query_s]
    if max_joint_bracketing_gap_s is None or not before or not after:
        return PairTimeEstimate(delta_ms, SupportKind.UNQUALIFIED,
                                reason=EstimateReason.PAIR_ENVELOPE_MISSING)
    low, high = before[-1], after[0]
    gap = high - low
    distance = min(query_s - low, high - query_s)
    if (gap > max_joint_bracketing_gap_s
            or camera_a.support_kind is SupportKind.UNQUALIFIED
            or camera_b.support_kind is SupportKind.UNQUALIFIED):
        return PairTimeEstimate(delta_ms, SupportKind.UNQUALIFIED, distance, gap,
                                max_joint_bracketing_gap_s,
                                EstimateReason.PAIR_ENVELOPE_EXCEEDED)
    return PairTimeEstimate(delta_ms, SupportKind.PREDICTED, distance, gap,
                            max_joint_bracketing_gap_s)


def resolve_source_frame_mapping(
    matches: tuple[str, ...] | list[str], *, legacy_sequence: bool = False,
    build_time_available: bool = True,
) -> SourceFrameMapping:
    """Resolve exact source identities; legacy fallback is build-time only."""
    if len(matches) == 1 and matches[0]:
        return SourceFrameMapping(True, matches[0], False)
    if not matches and legacy_sequence and build_time_available:
        return SourceFrameMapping(True, None, True)
    if not matches:
        return SourceFrameMapping(False, None, False, EstimateReason.SOURCE_MAPPING_MISSING)
    return SourceFrameMapping(False, None, False, EstimateReason.SOURCE_MAPPING_AMBIGUOUS)
