# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Job-scoped producer binding and worker-owned typed clock handles."""

from dataclasses import dataclass, replace, field
import json
import math
from .time_map import TimeMap
from .values import (
    FrameAddress,
    ParsedTimeMap,
    SelectionMode,
    SupportKind,
    SyncLoadError,
    TimeEstimate,
    TimingReason,
    opaque,
)
from .wire import CAPABILITIES


class ProducerBindingError(SyncLoadError):
    pass


class SyncReferenceError(SyncLoadError):
    pass


@dataclass(frozen=True, slots=True)
class ConsumerRequirements:
    capabilities: tuple[str, ...] = tuple(sorted(CAPABILITIES))
    reference_kind: str | None = None
    reference_id: str | None = None
    epoch_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "capabilities", tuple(self.capabilities))


@dataclass(frozen=True, slots=True)
class ProducerBinding:
    video_id: str
    camera_id: str
    index_space_id: str
    canonical_ledger_id: str
    owner_kind: str
    owner_id: str
    image_transform_id: str
    verification: str


@dataclass(frozen=True, slots=True)
class FrameSupportRange:
    first_frame: int
    end_frame: int
    pts_segment: int
    support: SupportKind
    usable: bool
    reason: TimingReason
    shared_bounds_s: tuple[float, float] | None
    reference_id: str | None


@dataclass(frozen=True, slots=True)
class SyncJobContext:
    config_id: str
    configuration: ParsedTimeMap
    producers: tuple[ProducerBinding, ...]
    epoch: str
    reference_requirements: ConsumerRequirements

    @classmethod
    def build(cls, timeline, producers, *, config_id, requirements=None):
        requirements = requirements or ConsumerRequirements()
        producers = tuple(producers)
        if not config_id or not producers:
            raise ProducerBindingError(
                "Configuration and producer set required", code="missing_job_binding"
            )
        if len({p.video_id for p in producers}) != len(producers) or len(
            {p.camera_id for p in producers}
        ) != len(producers):
            raise ProducerBindingError(
                "Exactly one video per selected camera is required", code="ambiguous_producer"
            )
        if len({(p.owner_kind, p.owner_id) for p in producers}) != 1:
            raise ProducerBindingError(
                "One observation owner required per job", code="owner_mismatch"
            )
        metadata = json.loads(timeline.snapshot.metadata_json)
        if set(metadata.get("required_capabilities", ())) - set(requirements.capabilities):
            raise SyncLoadError(
                "Consumer lacks required timing capabilities", code="unsupported_capability"
            )
        provenance = metadata.get("provenance") or {}
        if not isinstance(provenance, dict):
            provenance = {}
        references = set()
        epochs = set()
        for binding in producers:
            video = timeline.videos.get(binding.video_id)
            if (
                video is None
                or video.camera_id != binding.camera_id
                or not binding.owner_id
                or binding.owner_kind != "sequence"
            ):
                raise ProducerBindingError(
                    "Producer video/camera/owner mismatch", code="producer_identity"
                )
            ledger = video.ledger
            if (
                binding.canonical_ledger_id != ledger.id
                or binding.image_transform_id != ledger.transform_id
            ):
                raise ProducerBindingError(
                    "Producer ledger/transform mismatch", code="producer_ledger"
                )
            if binding.index_space_id not in (
                ledger.id,
                *(space.id for space in ledger.translations),
            ):
                raise ProducerBindingError(
                    "Producer index space is unverified", code="unverified_index_space"
                )
            try:
                verification = json.loads(binding.verification)
            except (ValueError, TypeError) as error:
                raise ProducerBindingError(
                    "Invalid producer verification", code="invalid_verification"
                ) from error
            if (
                not isinstance(verification, dict)
                or verification.get("source_sha256") != ledger.source_sha256
                or not verification.get("validation_method")
            ):
                raise ProducerBindingError(
                    "Producer source verification mismatch", code="unverified_source"
                )
            for interval in video.intervals:
                if interval.model_id is None or interval.support == SupportKind.INVALID:
                    continue
                if not any(
                    timeline.time_for_frame(timeline.address(binding.video_id, n)).usable
                    for n in range(interval.first_frame, interval.end_frame)
                ):
                    continue
                model = next(m for m in video.models if m.id == interval.model_id)
                references.add((model.reference.id, model.reference.kind))
                details = json.loads(model.wire_json)
                ref = json.loads(model.reference.wire_json)
                epoch = opaque(
                    (
                        details.get(
                            "emission_group_id",
                            ref.get("emission_group_id", provenance.get("emission_group_id")),
                        ),
                        details.get("run_id", ref.get("run_id", provenance.get("run_id"))),
                        details.get("epoch_shift_s", provenance.get("epoch_shift_s", 0.0)),
                        ref.get("epoch_id", provenance.get("epoch_id")),
                    )
                )
                epochs.add(epoch)
        if len(references) > 1:
            raise SyncReferenceError(
                "Selected cameras have incompatible physical references", code="reference_mismatch"
            )
        if len(epochs) > 1:
            raise SyncReferenceError(
                "Selected cameras have incompatible emission epochs", code="epoch_mismatch"
            )
        if (
            requirements.reference_id is not None
            and references
            and any(ref[0] != requirements.reference_id for ref in references)
        ):
            raise SyncReferenceError(
                "Required physical reference mismatch", code="reference_mismatch"
            )
        if (
            requirements.reference_kind is not None
            and references
            and any(ref[1] != requirements.reference_kind for ref in references)
        ):
            raise SyncReferenceError(
                "Required temporal reference mismatch", code="reference_mismatch"
            )
        epoch = next(
            iter(epochs),
            opaque(
                (
                    provenance.get("emission_group_id"),
                    provenance.get("run_id"),
                    provenance.get("epoch_shift_s", 0.0),
                    provenance.get("epoch_id"),
                )
            ),
        )
        if requirements.epoch_id is not None and json.loads(epoch)[3] != requirements.epoch_id:
            raise SyncReferenceError("Required emission epoch mismatch", code="epoch_mismatch")
        return cls(config_id, timeline.snapshot, producers, epoch, requirements)

    def bind_video(self, video_id):
        binding = next((p for p in self.producers if p.video_id == video_id), None)
        if binding is None:
            raise ProducerBindingError(
                "Video is outside the job producer set", code="unknown_job_video"
            )
        return BoundFrameClock(self, binding, TimeMap.from_snapshot(self.configuration))


@dataclass(frozen=True, slots=True)
class BoundFrameClock:
    context: SyncJobContext
    producer_binding: ProducerBinding
    # Mutable inverse scratch belongs to this worker handle, never the shared snapshot.
    _evaluator: TimeMap = field(repr=False, compare=False)

    @property
    def video_id(self):
        return self.producer_binding.video_id

    def time_for_frame(self, producer_ordinal):
        result = self._evaluator.time_for_frame(
            FrameAddress(self.video_id, producer_ordinal, self.producer_binding.index_space_id)
        )
        return replace(result, producer_ordinal=producer_ordinal if result.frame_address else None)

    def time_for_observation(self, producer_ordinal, location):
        result = self._evaluator.time_for_observation(
            FrameAddress(self.video_id, producer_ordinal, self.producer_binding.index_space_id),
            location,
        )
        return replace(result, producer_ordinal=producer_ordinal if result.frame_address else None)

    def frame_at_time(self, shared_seconds, selection=SelectionMode.NEAREST):
        result = self._evaluator.frame_at_time(self.video_id, shared_seconds, selection=selection)
        if result.frame_address is None:
            return result
        producer = None
        ordinal = result.frame_address.ordinal
        video = self._evaluator.videos[self.video_id]
        if self.producer_binding.index_space_id == video.ledger.id:
            producer = ordinal
        else:
            space = next(
                t for t in video.ledger.translations if t.id == self.producer_binding.index_space_id
            )
            producer = next((r.ordinal for r in space.rows if r.canonical_ordinal == ordinal), None)
        return replace(result, producer_ordinal=producer)

    def support_intervals(self):
        """Canonical half-open ranges with optional closed bounds of their retained sample times."""
        ranges = []
        video = self._evaluator.videos[self.video_id]
        for row in video.ledger.frames:
            estimate = self._evaluator.time_for_frame(
                self._evaluator.address(self.video_id, row.ordinal)
            )
            signature = (
                row.pts_segment,
                estimate.support,
                estimate.usable,
                estimate.reason,
                estimate.reference_id,
            )
            bounds = (estimate.time_s, estimate.time_s) if estimate.usable else None
            if (
                ranges
                and (
                    ranges[-1].pts_segment,
                    ranges[-1].support,
                    ranges[-1].usable,
                    ranges[-1].reason,
                    ranges[-1].reference_id,
                )
                == signature
            ):
                previous = ranges[-1]
                if bounds is not None:
                    bounds = (previous.shared_bounds_s[0], estimate.time_s)
                ranges[-1] = replace(previous, end_frame=row.ordinal + 1, shared_bounds_s=bounds)
            else:
                ranges.append(
                    FrameSupportRange(
                        row.ordinal,
                        row.ordinal + 1,
                        row.pts_segment,
                        estimate.support,
                        estimate.usable,
                        estimate.reason,
                        bounds,
                        estimate.reference_id,
                    )
                )
        return tuple(ranges)


@dataclass(frozen=True, slots=True)
class SharedTimeWindow:
    start_s: float
    end_s: float

    def __post_init__(self):
        if math.isnan(self.start_s) or math.isnan(self.end_s) or self.start_s >= self.end_s:
            raise ValueError("Invalid shared-time window")

    def contains(self, time):
        return self.start_s <= time < self.end_s


@dataclass(frozen=True, slots=True)
class ObservationQuery:
    sequence_id: str
    person_id: int | None = None
    subject_id: str | None = None
    sources: tuple[str, ...] = ("body",)
    shared_window: SharedTimeWindow | None = None

    def __post_init__(self):
        if not self.sequence_id or (self.person_id is not None and self.subject_id is not None):
            raise ValueError("Sequence and mutually exclusive person/subject selector required")
        if self.person_id is not None and (type(self.person_id) is not int or self.person_id < 0):
            raise ValueError("Person index must be a nonnegative integer")
        if isinstance(self.sources, str):
            raise ValueError("Observation sources must be a sequence")
        object.__setattr__(self, "sources", tuple(self.sources))
        if not self.sources or len(set(self.sources)) != len(self.sources):
            raise ValueError("Nonempty distinct observation sources required")
        if self.shared_window is not None and not isinstance(self.shared_window, SharedTimeWindow):
            object.__setattr__(self, "shared_window", SharedTimeWindow(*self.shared_window))


@dataclass(frozen=True, slots=True)
class TimingCount:
    camera_id: str
    video_id: str
    reason: TimingReason
    input_frames: int


@dataclass(frozen=True, slots=True)
class TimingSample:
    video_id: str
    producer_ordinal: int
    estimate: TimeEstimate


@dataclass(frozen=True, slots=True)
class TimingReport:
    sequence_id: str
    reader: str
    input_frames: int
    kept_frames: int
    outside_window_frames: int
    counts: tuple[TimingCount, ...]
    estimate_samples: tuple[TimingSample, ...]
    samples_truncated: bool
