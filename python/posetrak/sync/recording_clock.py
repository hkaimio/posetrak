# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Worker-owned recording clocks over source-qualified chapter clocks."""

from dataclasses import dataclass
import math
from types import MappingProxyType

from .recording import CameraFrameAddress, RecordingIndex, RecordingError, require
from .values import SelectionMode, TimeEstimate


@dataclass(frozen=True, slots=True)
class RecordingEstimate:
    address: CameraFrameAddress | None
    native: TimeEstimate

    @property
    def usable(self):
        return self.native.usable

    @property
    def time_s(self):
        return self.native.time_s

    @property
    def reason(self):
        return self.native.reason

    def to_dict(self):
        return dict(recording_address=None if self.address is None else dict(
            recording_id=self.address.recording_id,
            index_space_id=self.address.index_space_id, ordinal=self.address.ordinal),
            native=self.native.to_dict())


class RecordingClock:
    """No synthetic PTS domain: every estimate retains its native child proof.

    A clock may query individual frames on either side of an unsupported edge.
    Window admission and shared-time seeking cannot bridge that edge. Image-only
    ordinal browsing uses RecordingIndex directly and reports the edge separately.
    """

    def __init__(self, index: RecordingIndex, children, boundaries):
        children, boundaries = tuple(children), tuple(boundaries)
        require(len(boundaries) == len(index.recording.chapters)-1,
                "Complete boundary selection required", "missing_boundary")
        bindings = [c.producer_binding for c in children]
        require(len(children) == len(index.recording.chapters)
                and len({b.video_id for b in bindings}) == len(bindings),
                "Complete distinct child clocks required", "producer_identity")
        by_video = {b.video_id: c for b, c in zip(bindings, children)}
        for chapter in index.recording.chapters:
            child = by_video.get(chapter.source_video_id)
            require(child is not None
                    and child.producer_binding.canonical_ledger_id == chapter.ledger.id
                    and child.producer_binding.index_space_id == chapter.ledger.id
                    and child.producer_binding.camera_id == index.recording.camera_instance_id,
                    "Recording child clock identity mismatch", "producer_identity")
        self.index, self.boundaries = index, boundaries
        self._children = MappingProxyType(by_video)
        self._components = self._component_ranges()

    def _component_ranges(self):
        slices = self.index.split_range(0, self.index.recording.frame_count)
        groups, current = [], []
        for position, part in enumerate(slices):
            if position and self.boundaries[position-1].status != "supported":
                groups.append(tuple(current))
                current = []
            child = self._children[part.source_video_id]
            ranges = tuple(r.shared_bounds_s for r in child.support_intervals()
                           if r.usable and r.shared_bounds_s is not None)
            if ranges:
                current.append((part, min(r[0] for r in ranges), max(r[1] for r in ranges)))
        groups.append(tuple(current))
        return tuple(g for g in groups if g)

    def time_for_frame(self, address):
        local = self.index.locate(address)
        child = self._children[local.source_video_id]
        return RecordingEstimate(address, child.time_for_frame(local.local_ordinal))

    def transitions(self, first, last):
        self.index.locate(first)
        self.index.locate(last)
        lo, hi = sorted((first.ordinal, last.ordinal))
        parts = self.index.split_range(lo, hi+1)
        return tuple(self.boundaries[p.position] for p in parts[:-1])

    def require_transition(self, first, last):
        for decision in self.transitions(first, last):
            require(decision.status == "supported",
                    f"Unsupported recording boundary: {decision.reason_code}",
                    "unsupported_boundary")

    def require_window(self, start, end):
        require(math.isfinite(start) and math.isfinite(end) and start < end,
                "Finite ordered shared-time window required", "invalid_window")
        touched = [g for g in self._components
                   if min(x[1] for x in g) < end and max(x[2] for x in g) >= start]
        require(len(touched) == 1,
                "Shared-time window crosses unsupported or ambiguous recording components",
                "unsupported_boundary" if touched else "unsupported_interval")
        group = touched[0]
        require((group[0][0].position == 0 or start >= min(x[1] for x in group))
                and (group[-1][0].position == len(self.boundaries)
                     or end <= max(x[2] for x in group)),
                "Shared-time window extends into an unsupported recording boundary",
                "unsupported_boundary")
        return tuple((p.global_first, p.global_end) for p, _, _ in touched[0])

    def frame_at_time(self, time_s, *, mode=SelectionMode.NEAREST):
        require(math.isfinite(time_s), "Finite shared time required", "invalid_time")
        mode = SelectionMode(mode)
        groups = [g for g in self._components
                  if min(x[1] for x in g) <= time_s <= max(x[2] for x in g)]
        if len(groups) != 1:
            reason = "ambiguous_time_domain" if groups else "unsupported_boundary"
            return RecordingEstimate(None, TimeEstimate(False, reason))
        candidates = []
        for part, lo, hi in groups[0]:
            if mode == SelectionMode.AT_OR_BEFORE and time_s < lo:
                continue
            target = min(max(time_s, lo), hi)
            estimate = self._children[part.source_video_id].frame_at_time(target, selection=mode)
            if not estimate.usable:
                continue
            n = estimate.producer_ordinal
            require(type(n) is int and part.local_first <= n < part.local_end,
                    "Inverse child address outside recording chapter", "producer_identity")
            address = self.index.address(part.global_first+n-part.local_first)
            if mode == SelectionMode.AT_OR_BEFORE and estimate.time_s > time_s:
                continue
            candidates.append(RecordingEstimate(address, estimate))
        if not candidates:
            return RecordingEstimate(None, TimeEstimate(False, "unsupported_interval"))
        if mode == SelectionMode.AT_OR_BEFORE:
            return max(candidates, key=lambda e: e.time_s)
        return min(candidates, key=lambda e: (abs(e.time_s-time_s), e.address.ordinal))
