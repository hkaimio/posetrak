# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Immutable values consumed by synchronization queries."""

from dataclasses import dataclass, field, replace
from enum import StrEnum
from fractions import Fraction
from functools import lru_cache
import json
import math


class SyncLoadError(ValueError):
    def __init__(self, message, *, code="invalid_time_map", path="$"):
        super().__init__(f"{path}: {message}")
        self.code, self.path = code, path


class ReasonCode(StrEnum):
    OK = "ok"
    FRAME_ADDRESS_MISMATCH = "frame_address_mismatch"
    UNSUPPORTED_INTERVAL = "unsupported_interval"
    AMBIGUOUS_TIME_DOMAIN = "ambiguous_time_domain"
    CLOCK_RESET = "clock_reset"
    COARSE_ONLY = "coarse_only"
    CONTRADICTORY_EVIDENCE = "contradictory_evidence"
    OUTSIDE_TESTED_ENVELOPE = "outside_tested_envelope"
    TEMPORAL_CALIBRATION_REQUIRED = "temporal_calibration_required"
    TEMPORAL_CALIBRATION_MISMATCH = "temporal_calibration_mismatch"
    TEMPORAL_REFERENCE_UNKNOWN = "temporal_reference_unknown"
    EXPOSURE_CALIBRATION_REQUIRED = "exposure_calibration_required"
    COORDINATE_TRANSFORM_REQUIRED = "coordinate_transform_required"
    REFERENCE_APPROXIMATION = "reference_approximation"
    UNKNOWN_VIDEO = "unknown_video"
    LEGACY_UNQUALIFIED = "legacy_unqualified"
    UNVERIFIED_FRAME_INDEX_SPACE = "unverified_frame_index_space"
    LEGACY_SELECTION_MODE_UNSUPPORTED = "legacy_selection_mode_unsupported"
    OTHER_UNSUPPORTED = "other_unsupported"


@dataclass(frozen=True, slots=True)
class TimingReason:
    wire_reason: str

    @property
    def code(self):
        try:
            return ReasonCode(self.wire_reason)
        except ValueError:
            return ReasonCode.OTHER_UNSUPPORTED

    def __str__(self):
        return self.wire_reason

    def __eq__(self, other):
        return self.wire_reason == (other.wire_reason if isinstance(other, TimingReason) else other)

    def __hash__(self):
        return hash(self.wire_reason)


# Wire fields of a coarse interval: tolerance at the reference time (s), its growth with distance from
# it (s per s, the clock drift the nominal rate leaves out), and the reference native time (s).
COARSE_TOLERANCE_FIELDS = ("tolerance_s", "tolerance_growth_s_per_s", "tolerance_reference_pts_s")


class SupportKind(StrEnum):
    OBSERVED = "observed"
    PREDICTED = "predicted"
    # A clock from the wand's coarse code alone: offset from agreeing code locks, nominal rate. Usable to
    # within the interval's stated tolerance (milliseconds), not to the fine tier's one millisecond.
    COARSE = "coarse"
    UNQUALIFIED = "unqualified"


class SourceKind(StrEnum):
    OPTICAL = "optical"
    MANUAL = "manual"
    AUDIO = "audio"
    EXTERNAL_CLOCK = "external-clock"
    LEGACY = "legacy"


class SelectionMode(StrEnum):
    NEAREST = "nearest"
    AT_OR_BEFORE = "at_or_before"


def opaque(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Fields:
    """Read-only field access for metadata callers migrating from wire dictionaries."""

    __slots__ = ()

    def __getitem__(self, key):
        if not hasattr(self, key):
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)


_parse_time_base = lru_cache(maxsize=64)(Fraction)


def time_base_fraction(value):
    """``Fraction(value)``; a video has one time base on hundreds of thousands of rows and parsing it is slow."""
    return _parse_time_base(value) if type(value) is str else Fraction(value)


@dataclass(frozen=True, slots=True)
class NativeFrame(Fields):
    ordinal: int
    pts: int
    time_base: str
    pts_segment: int

    @property
    def exact_seconds(self):
        return self.pts * time_base_fraction(self.time_base)

    @property
    def seconds(self):
        # Integer true division is correctly rounded: the same float as float(exact_seconds).
        base = time_base_fraction(self.time_base)
        return self.pts * base.numerator / base.denominator

    def to_dict(self):
        return dict(
            ordinal=self.ordinal,
            pts=self.pts,
            time_base=self.time_base,
            pts_segment=self.pts_segment,
        )


@dataclass(frozen=True, slots=True)
class FrameAddress(Fields):
    video_id: str
    ordinal: int
    index_space_id: str
    pts: int | None = None
    time_base: str | None = None
    pts_segment: int | None = None

    def to_dict(self):
        return dict(
            video_id=self.video_id,
            ordinal=self.ordinal,
            index_space_id=self.index_space_id,
            pts=self.pts,
            time_base=self.time_base,
            pts_segment=self.pts_segment,
        )


# Image view of a video's native frames: the upright picture, which is the decoded picture
# turned clockwise by the key's degrees, the rotation the file states.
NATIVE_VIEWS = {0: "native-v1", 90: "native-rot90-v1", 180: "native-rot180-v1",
                270: "native-rot270-v1"}


@dataclass(frozen=True, slots=True)
class ImageLocation:
    u: float
    v: float
    coordinate_domain: str = "native-distorted-pixels"
    transform_id: str = "native-v1"
    footprint: tuple[float, float, float, float] | None = None

    def __post_init__(self):
        if self.footprint is not None:
            object.__setattr__(self, "footprint", tuple(self.footprint))


@dataclass(frozen=True, slots=True)
class TranslationRow(NativeFrame):
    canonical_ordinal: int

    def to_dict(self):
        return dict(
            ordinal=self.ordinal,
            pts=self.pts,
            time_base=self.time_base,
            pts_segment=self.pts_segment,
            canonical_ordinal=self.canonical_ordinal,
        )


@dataclass(frozen=True, slots=True)
class IndexSpace(Fields):
    id: str
    source_sha256: str
    decoder: str
    rows: tuple[TranslationRow, ...]

    def to_dict(self):
        return dict(
            id=self.id,
            source_sha256=self.source_sha256,
            decoder=self.decoder,
            rows=[row.to_dict() for row in self.rows],
        )


@dataclass(frozen=True, slots=True)
class FrameLedger(Fields):
    id: str
    source_sha256: str
    decoder: str
    stream_index: int
    transform_id: str
    frames: tuple[NativeFrame, ...]
    translations: tuple[IndexSpace, ...]

    def to_dict(self):
        return dict(
            id=self.id,
            source_sha256=self.source_sha256,
            decoder=self.decoder,
            stream_index=self.stream_index,
            transform_id=self.transform_id,
            frames=[row.to_dict() for row in self.frames],
            translations=[space.to_dict() for space in self.translations],
        )


@dataclass(frozen=True, slots=True)
class EmissionEpoch:
    emission_group_id: str | int | float | bool | None = None
    run_id: str | int | float | bool | None = None
    epoch_shift_s: float = 0.0
    epoch_id: str | int | float | bool | None = None


def emission_epoch(model=None, reference=None, provenance=None):
    model, reference, provenance = (v if isinstance(v, dict) else {} for v in
                                    (model, reference, provenance))
    values = (
        model.get("emission_group_id", reference.get("emission_group_id", provenance.get("emission_group_id"))),
        model.get("run_id", reference.get("run_id", provenance.get("run_id"))),
        model.get("epoch_shift_s", provenance.get("epoch_shift_s", 0.0)),
        reference.get("epoch_id", provenance.get("epoch_id")),
    )
    if any(v is not None and not isinstance(v, (str, int, float, bool)) for v in (values[0], values[1], values[3])):
        raise SyncLoadError("Epoch identities must be scalars", code="invalid_epoch")
    shift = values[2]
    if isinstance(shift, bool) or not isinstance(shift, (int, float)) or not math.isfinite(shift):
        raise SyncLoadError("Epoch shift must be finite seconds", code="invalid_epoch")
    if any(isinstance(v, float) and not math.isfinite(v) for v in values):
        raise SyncLoadError("Epoch identities must be finite", code="invalid_epoch")
    return EmissionEpoch(values[0], values[1], float(shift), values[3])


@dataclass(frozen=True, slots=True)
class TimeReference:
    id: str
    kind: str
    location: tuple[float, float] | None
    calibration_status: str
    epoch: EmissionEpoch
    wire_json: str = field(repr=False)

    def to_dict(self):
        return json.loads(self.wire_json)


@dataclass(frozen=True, slots=True)
class TimingUncertainty(Fields):
    covariance: tuple[tuple[float, float], tuple[float, float]] | None = None
    reference_pts_s: float | None = None
    systematic_status: str = "unknown"
    wire_json: str = field(default="{}", repr=False)
    evaluated_clock_variance_s2: float | None = None
    evaluated: bool = False
    readout_spread_s: float | None = None

    @classmethod
    def from_wire(cls, value):
        covariance = value.get("covariance")
        return cls(
            tuple(tuple(row) for row in covariance) if covariance is not None else None,
            value.get("reference_pts_s"),
            value.get("systematic_status", "unknown"),
            opaque(value),
        )

    def at_time(self, seconds):
        variance = None
        if self.covariance is not None:
            dt = seconds - self.reference_pts_s
            a, b = self.covariance
            variance = max(0.0, a[0] * dt * dt + 2 * a[1] * dt + b[1])
        return replace(self, evaluated_clock_variance_s2=variance, evaluated=True)

    def to_dict(self):
        value = json.loads(self.wire_json)
        if self.evaluated:
            value["evaluated_clock_variance_s2"] = self.evaluated_clock_variance_s2
        if self.readout_spread_s is not None:
            value["readout_spread_s"] = self.readout_spread_s
        return value


@dataclass(frozen=True, slots=True)
class ReadoutCalibration:
    id: str
    status: str
    mode_id: str | None
    transform_id: str | None
    row_s_per_pixel: float
    column_s_per_pixel: float
    integration_center_verified: bool
    exposure_verified: bool
    reference_to_integration_center_s: float | None
    exposure_duration_s: float | None


@dataclass(frozen=True, slots=True)
class ClockModel:
    id: str
    pts_segment: int
    rate: float
    offset_s: float
    source_kind: SourceKind
    reference: TimeReference
    uncertainty: TimingUncertainty
    temporal_calibration: ReadoutCalibration | None
    wire_json: str = field(repr=False)

    def time(self, row):
        return self.rate * row.seconds + self.offset_s

    def to_dict(self):
        return json.loads(self.wire_json)


@dataclass(frozen=True, slots=True)
class SupportInterval(Fields):
    first_frame: int
    end_frame: int
    model_id: str | None
    support_kind: SupportKind
    evidence: str
    reason: TimingReason
    anchor_pts_s: tuple[float, ...]
    tested_distance_limit_s: float | None
    tested_bracketing_gap_limit_s: float | None
    wire_json: str = field(repr=False)
    # Coarse support only: (tolerance at the reference time s, growth s per s, reference pts s).
    coarse_tolerance: tuple[float, float, float] | None = None

    def to_dict(self):
        return json.loads(self.wire_json)

    def tolerance_at(self, pts_s, rate):
        """Stated timing tolerance in seconds of a coarse interval at native time *pts_s*, else None."""
        if self.coarse_tolerance is None:
            return None
        base, growth, reference = self.coarse_tolerance
        return base + growth * abs(pts_s - reference) * rate


@dataclass(frozen=True, slots=True)
class Policy:
    id: str
    allow_reference_approximation: bool = False
    require_integration_interval: bool = False
    wire_json: str = field(default="{}", repr=False)


@dataclass(frozen=True, slots=True)
class CoordinateTransform:
    id: str
    from_domain: str
    matrix: tuple[tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True, slots=True)
class VideoTiming(Fields):
    video_id: str
    camera_id: str | None
    mode_id: str | None
    ledger: FrameLedger
    models: tuple[ClockModel, ...]
    intervals: tuple[SupportInterval, ...]
    coordinate_transforms: tuple[CoordinateTransform, ...]
    metadata_json: str = field(repr=False)

    def to_dict(self):
        value = json.loads(self.metadata_json)
        value.update(
            ledger=self.ledger.to_dict(),
            models=[m.to_dict() for m in self.models],
            intervals=[r.to_dict() for r in self.intervals],
        )
        return value


@dataclass(frozen=True, slots=True)
class TimeEstimate:
    usable: bool
    reason: TimingReason | str
    frame_address: FrameAddress | None = None
    time_s: float | None = None
    candidate_time_s: float | None = None
    integration_interval_s: tuple[float, float] | None = None
    reference_kind: str | None = None
    reference_location: tuple[float, float] | None = None
    reference_approximation: bool = False
    evidence: str = "none"
    support_kind: SupportKind | str | None = None
    calibration_status: str = "unknown"
    model_id: str | None = None
    reference_id: str | None = None
    policy_id: str | None = None
    uncertainty: TimingUncertainty | None = None
    selection_offset_s: float | None = None
    producer_ordinal: int | None = None
    nearest_anchor_distance_s: float | None = None
    bracketing_gap_s: float | None = None
    tested_distance_limit_s: float | None = None
    tested_bracketing_gap_limit_s: float | None = None
    tolerance_s: float | None = None  # stated bound of a coarse time, seconds; None for other support

    def __post_init__(self):
        if not isinstance(self.reason, TimingReason):
            object.__setattr__(self, "reason", TimingReason(self.reason))
        if self.support_kind is not None and not isinstance(self.support_kind, SupportKind):
            object.__setattr__(self, "support_kind", SupportKind(self.support_kind))
        # Compatibility constructors are boundary adapters; core queries pass typed values.
        if isinstance(self.frame_address, dict):
            object.__setattr__(self, "frame_address", FrameAddress(**self.frame_address))
        if isinstance(self.uncertainty, dict):
            value = self.uncertainty
            uncertainty = TimingUncertainty.from_wire(value)
            object.__setattr__(
                self,
                "uncertainty",
                replace(
                    uncertainty,
                    evaluated="evaluated_clock_variance_s2" in value,
                    evaluated_clock_variance_s2=value.get("evaluated_clock_variance_s2"),
                    readout_spread_s=value.get("readout_spread_s"),
                ),
            )
        for name in ("reference_location", "integration_interval_s"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, tuple(value))

    def to_dict(self):
        # Golden wire output keeps its existing fields; producer ordinals belong to bound clocks.
        return dict(
            usable=self.usable,
            reason=str(self.reason),
            frame_address=self.frame_address.to_dict() if self.frame_address else None,
            time_s=self.time_s,
            candidate_time_s=self.candidate_time_s,
            integration_interval_s=list(self.integration_interval_s)
            if self.integration_interval_s
            else None,
            reference_kind=self.reference_kind,
            reference_location=list(self.reference_location) if self.reference_location else None,
            reference_approximation=self.reference_approximation,
            evidence=self.evidence,
            support_kind=str(self.support_kind) if self.support_kind is not None else None,
            calibration_status=self.calibration_status,
            model_id=self.model_id,
            reference_id=self.reference_id,
            policy_id=self.policy_id,
            uncertainty=self.uncertainty.to_dict() if self.uncertainty else None,
            selection_offset_s=self.selection_offset_s,
            nearest_anchor_distance_s=self.nearest_anchor_distance_s,
            bracketing_gap_s=self.bracketing_gap_s,
            tested_distance_limit_s=self.tested_distance_limit_s,
            tested_bracketing_gap_limit_s=self.tested_bracketing_gap_limit_s,
        ) | ({} if self.tolerance_s is None else dict(tolerance_s=self.tolerance_s))

@dataclass(frozen=True, slots=True)
class ParsedTimeMap:
    epoch: EmissionEpoch
    required_capabilities: tuple[str, ...]
    metadata_json: str
    policy: Policy
    videos: tuple[VideoTiming, ...]


def policy_value(value):
    return Policy(
        value["id"],
        value.get("allow_reference_approximation", False),
        value.get("require_integration_interval", False),
        opaque(value),
    )


def model_value(model, provenance=None):
    ref = model["reference"]
    loc = ref.get("location")
    cal = model.get("temporal_calibration")
    calibration = None
    if cal is not None:
        calibration = ReadoutCalibration(
            cal["id"],
            cal["status"],
            cal.get("mode_id"),
            cal.get("transform_id"),
            cal["row_s_per_pixel"],
            cal["column_s_per_pixel"],
            cal.get("integration_center_verified", False),
            cal.get("exposure_verified", False),
            cal.get("reference_to_integration_center_s"),
            cal.get("exposure_duration_s"),
        )
    return ClockModel(
        model["id"],
        model["pts_segment"],
        model["rate"],
        model["offset_s"],
        SourceKind(model["source_kind"]),
        TimeReference(
            ref["id"],
            ref["kind"],
            tuple(loc) if loc is not None else None,
            ref.get("calibration_status", "unknown"),
            emission_epoch(model, ref, provenance),
            opaque(ref),
        ),
        TimingUncertainty.from_wire(model.get("uncertainty", {})),
        calibration,
        opaque(model),
    )


def interval_value(interval):
    return SupportInterval(
        interval["first_frame"],
        interval["end_frame"],
        interval.get("model_id"),
        SupportKind(interval["support_kind"]),
        interval.get("evidence", "none"),
        TimingReason(interval.get("reason", "ok")),
        tuple(interval.get("anchor_pts_s", ())),
        interval.get("tested_distance_limit_s"),
        interval.get("tested_bracketing_gap_limit_s"),
        opaque(interval),
        tuple(interval[k] for k in COARSE_TOLERANCE_FIELDS) if interval["support_kind"] == "coarse" else None,
    )
