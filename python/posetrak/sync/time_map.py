# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Typed native-frame queries; wire serialization is an explicit boundary."""

from bisect import bisect_left, bisect_right
from dataclasses import replace
import json
from types import MappingProxyType
from threading import get_ident
from .values import (
    FrameAddress,
    ImageLocation,
    Policy,
    SelectionMode,
    SupportKind,
    TimeEstimate,
    TimingReason,
    time_base_fraction,
)
from .parser import parse, policy_value
from .wire import (
    SCHEMA,
    CAPABILITIES,
    SUPPORTS,
    SOURCES,
    digest,
    finite,
    make_ledger,
    require,
    validate_translation,
)


class TimeMap:
    def __init__(self, document):
        self._snapshot = parse(document)
        self._videos = MappingProxyType({v.video_id: v for v in self._snapshot.videos})
        # The snapshot is immutable; this evaluator and its bounded scratch cache belong to one worker.
        self._worker_id = get_ident()
        self._inverse_cache = {}

    @classmethod
    def from_snapshot(cls, snapshot):
        instance = cls.__new__(cls)
        instance._snapshot = snapshot
        instance._videos = MappingProxyType({v.video_id: v for v in snapshot.videos})
        instance._worker_id = get_ident()
        instance._inverse_cache = {}
        return instance

    @property
    def snapshot(self):
        return self._snapshot

    @property
    def document(self):
        value = json.loads(self._snapshot.metadata_json)
        value.update(
            policy=json.loads(self._snapshot.policy.wire_json),
            videos={v.video_id: v.to_dict() for v in self._snapshot.videos},
        )
        return value

    @property
    def videos(self):
        return self._videos

    @property
    def policy(self):
        return self._snapshot.policy

    def _query_policy(self, extra):
        if extra is None:
            return self._snapshot.policy
        if isinstance(extra, Policy):
            return extra
        # Wire compatibility input is normalized at this boundary, not in DB measurement loops.
        default = json.loads(self._snapshot.policy.wire_json)
        merged = dict(default, **extra)
        from .wire import _WireValidator

        _WireValidator._policy(merged)
        flags = (
            "allow_reference_approximation",
            "require_integration_interval",
        )
        overrides = {
            key: merged[key] for key in flags if key in extra and merged[key] != default.get(key)
        }
        if overrides and "id" not in extra:
            merged["id"] += ":query-" + digest(overrides)[:16]
        return policy_value(merged)

    def address(self, video_id, ordinal):
        video = self._videos[video_id]
        require(
            type(ordinal) is int and 0 <= ordinal < len(video.ledger.frames),
            "Frame ordinal out of range",
        )
        row = video.ledger.frames[ordinal]
        return FrameAddress(
            video_id, ordinal, video.ledger.id, row.pts, row.time_base, row.pts_segment
        )

    def _canonical(self, address):
        video = self._videos.get(address.video_id)
        if video is None or type(address.ordinal) is not int or address.ordinal < 0:
            return None
        ordinal = address.ordinal
        if address.index_space_id != video.ledger.id:
            translation = next(
                (t for t in video.ledger.translations if t.id == address.index_space_id), None
            )
            if translation is None or ordinal >= len(translation.rows):
                return None
            ordinal = translation.rows[ordinal].canonical_ordinal
        if ordinal >= len(video.ledger.frames):
            return None
        row = video.ledger.frames[ordinal]
        if address.pts_segment is not None and address.pts_segment != row.pts_segment:
            return None
        if address.pts is not None and (
            address.time_base is None
            or address.pts * time_base_fraction(address.time_base) != row.exact_seconds
        ):
            return None
        return self.address(address.video_id, ordinal)

    def frame_times(self, video_id):
        """The ``time_s`` of :meth:`time_for_frame` for every frame ordinal of a video, NaN where it gives
        none. Without the rest of the estimate this takes a small part of the time."""
        video = self._videos[video_id]
        rows = video.ledger.frames
        models = {m.id: m for m in video.models}
        out = [float("nan")] * len(rows)
        for interval in reversed(video.intervals):          # the first interval of a frame counts
            model = models.get(interval.model_id)
            for ordinal in range(max(interval.first_frame, 0), min(interval.end_frame, len(rows))):
                out[ordinal] = float("nan") if model is None else model.time(rows[ordinal])
        return out

    def time_for_frame(self, address, *, policy=None):
        policy = self._query_policy(policy)
        canonical = self._canonical(address)
        if canonical is None:
            return TimeEstimate(False, "frame_address_mismatch", policy_id=policy.id)
        video = self._videos[canonical.video_id]
        row = video.ledger.frames[canonical.ordinal]
        interval = next(
            (r for r in video.intervals if r.first_frame <= canonical.ordinal < r.end_frame), None
        )
        model = next((m for m in video.models if interval and m.id == interval.model_id), None)
        if model is None:
            return TimeEstimate(
                False,
                interval.reason if interval else "unsupported_interval",
                frame_address=canonical,
                policy_id=policy.id,
            )
        pts_s = row.seconds
        time_s = model.time(row)
        reason = TimingReason("ok")
        support = interval.support_kind
        anchors = interval.anchor_pts_s
        high_index = bisect_left(anchors, pts_s)
        high = anchors[high_index] if high_index < len(anchors) else None
        low = high if high == pts_s else anchors[high_index - 1] if high_index else None
        distance = min(
            (abs(pts_s - anchor) * model.rate for anchor in (low, high) if anchor is not None),
            default=None,
        )
        if support == SupportKind.OBSERVED and distance is None:
            distance = 0.0
        gap = (high - low) * model.rate if low is not None and high is not None and low < high else None
        tested_distance = interval.tested_distance_limit_s
        tested_gap = interval.tested_bracketing_gap_limit_s
        if support == SupportKind.PREDICTED and (
            distance is None or tested_distance is None or distance > tested_distance
            or (gap is not None and (tested_gap is None or gap > tested_gap))
        ):
            support = SupportKind.UNQUALIFIED
        if support == SupportKind.UNQUALIFIED:
            reason = TimingReason(interval.reason.wire_reason if interval.reason.wire_reason != "ok"
                                  else "outside_tested_envelope")
        reference = model.reference
        return TimeEstimate(
            True,
            reason,
            canonical,
            time_s,
            None,
            reference_kind=reference.kind,
            reference_location=reference.location,
            evidence=interval.evidence,
            support_kind=support,
            calibration_status=reference.calibration_status,
            model_id=model.id,
            reference_id=reference.id,
            policy_id=policy.id,
            uncertainty=model.uncertainty.at_time(pts_s),
            nearest_anchor_distance_s=distance,
            bracketing_gap_s=gap,
            tested_distance_limit_s=tested_distance,
            tested_bracketing_gap_limit_s=tested_gap,
            tolerance_s=interval.tolerance_at(pts_s, model.rate),
        )

    def time_for_observation(self, address, location, *, policy=None):
        policy = self._query_policy(policy)
        result = self.time_for_frame(address, policy=policy)
        if not result.usable:
            return result
        require(finite(location.u) and finite(location.v), "Nonfinite image location")
        video = self._videos[address.video_id]
        model = next(m for m in video.models if m.id == result.model_id)
        cal = model.temporal_calibration

        def reject(reason, candidate=None):
            return replace(
                result,
                usable=False,
                reason=TimingReason(reason),
                time_s=None,
                candidate_time_s=result.time_s if candidate is None else candidate,
                support_kind=None,
            )

        if cal is None or cal.status != "calibrated":
            if policy.require_integration_interval:
                return reject("exposure_calibration_required")
            if policy.allow_reference_approximation:
                return replace(
                    result,
                    reason=TimingReason("reference_approximation"),
                    reference_approximation=True,
                )
            return reject("temporal_calibration_required")
        if video.mode_id is None or cal.mode_id != video.mode_id:
            return reject("temporal_calibration_mismatch")
        transform = None
        if (
            location.coordinate_domain != "native-distorted-pixels"
            or location.transform_id != "native-v1"
        ):
            transform = next(
                (
                    t
                    for t in video.coordinate_transforms
                    if t.id == location.transform_id and t.from_domain == location.coordinate_domain
                ),
                None,
            )
            if transform is None:
                return reject("coordinate_transform_required")

        def native(p):
            if transform is None:
                return p
            return tuple(sum(a * b for a, b in zip(row, (*p, 1))) for row in transform.matrix)

        point = native((location.u, location.v))
        ref = model.reference.location
        if ref is None or cal.transform_id != "native-v1":
            return reject("temporal_reference_unknown")

        def correction(p):
            return (p[0] - ref[0]) * cal.column_s_per_pixel + (p[1] - ref[1]) * cal.row_s_per_pixel

        time_s = result.time_s + correction(point)
        corners = (point,)
        if location.footprint is not None:
            x0, y0, x1, y1 = location.footprint
            require(
                all(finite(x) for x in location.footprint)
                and x0 <= location.u <= x1
                and y0 <= location.v <= y1,
                "Image location outside footprint",
            )
            corners = tuple(native((x, y)) for x in (x0, x1) for y in (y0, y1))
        spread = tuple(correction(p) for p in corners)
        uncertainty = replace(result.uncertainty, readout_spread_s=max(spread) - min(spread))
        result = replace(result, uncertainty=uncertainty)
        integration = None
        if cal.integration_center_verified:
            time_s += cal.reference_to_integration_center_s
        if cal.integration_center_verified and cal.exposure_verified:
            centre = cal.reference_to_integration_center_s
            exposure = cal.exposure_duration_s
            integration = (
                result.time_s + min(spread) + centre - exposure / 2,
                result.time_s + max(spread) + centre + exposure / 2,
            )
        if policy.require_integration_interval and integration is None:
            return reject("exposure_calibration_required", time_s)
        return replace(
            result,
            time_s=time_s,
            reference_kind="pixel_integration_center"
            if cal.integration_center_verified
            else "pixel_effective",
            reference_location=point,
            calibration_status="calibrated-relative-readout",
            integration_interval_s=integration,
        )

    def _frame_table(self, video_id, policy):
        """``(times, index -> estimate)`` of each monotonic run of frame times, without an image location.

        A frame has a time exactly when it is in a support interval, which names its clock model, so only the
        chosen frame's estimate is built.
        """
        video = self._videos[video_id]
        models = {m.id: m for m in video.models}
        frames = video.ledger.frames
        runs = []  # [first ordinal, times, reference of the last frame, its pts domain]
        for interval in video.intervals:
            model = models[interval.model_id]
            first = interval.first_frame
            times = [model.time(row) for row in frames[first:interval.end_frame]]
            ref = model.reference
            reference = ref.id, ref.kind, ref.location, ref.calibration_status
            domain = frames[first].pts_segment
            if runs:
                start, joined, previous_reference, previous_domain = runs[-1]
                if (start + len(joined) == first and previous_domain == domain
                        and previous_reference == reference and times[0] > joined[-1]):
                    joined.extend(times)
                    continue
            runs.append([first, times, reference, domain])
        return tuple(
            (times, lambda i, first=first: self.time_for_frame(self.address(video_id, first + i), policy=policy))
            for first, times, _, _ in runs
        )

    def _observation_table(self, video_id, reference, policy):
        """As :meth:`_frame_table` for the times at an image location, which readout calibration can refuse."""
        tables = []
        for interval in self._videos[video_id].intervals:
            estimates = []
            for ordinal in range(interval.first_frame, interval.end_frame):
                estimate = self.time_for_observation(self.address(video_id, ordinal), reference, policy=policy)
                if estimate.usable:
                    estimates.append(estimate)
            times = [e.time_s for e in estimates]
            if estimates and tables and tables[-1][1]:
                previous = tables[-1][1][-1]
                current = estimates[0]
                same_reference = all(
                    getattr(previous, key) == getattr(current, key)
                    for key in (
                        "reference_id",
                        "reference_kind",
                        "reference_location",
                        "calibration_status",
                    )
                )
                if (
                    previous.frame_address.ordinal + 1 == current.frame_address.ordinal
                    and previous.frame_address.pts_segment == current.frame_address.pts_segment
                    and same_reference
                    and current.time_s > previous.time_s
                ):
                    tables[-1][0].extend(times)
                    tables[-1][1].extend(estimates)
                    continue
            tables.append((times, estimates))
        return tuple((times, estimates.__getitem__) for times, estimates in tables)

    def frame_at_time(
        self, video_id, shared_time, *, selection=SelectionMode.NEAREST, reference=None, policy=None
    ):
        require(
            selection in ("nearest", "at_or_before") and finite(shared_time),
            "Invalid frame-selection query",
        )
        if video_id not in self._videos:
            return TimeEstimate(False, "unknown_video")
        policy = self._query_policy(policy)
        video = self._videos[video_id]
        if get_ident() != self._worker_id:
            raise RuntimeError("Inverse evaluator is confined to its owning worker")
        key = video_id, policy, reference
        if key not in self._inverse_cache:
            if len(self._inverse_cache) >= 8:
                self._inverse_cache.pop(next(iter(self._inverse_cache)))
            self._inverse_cache[key] = (
                self._frame_table(video_id, policy) if reference is None
                else self._observation_table(video_id, reference, policy)
            )
        tables = self._inverse_cache[key]
        candidates = []
        for times, estimate_at in tables:
            if not times or not times[0] - 1e-12 <= shared_time <= times[-1] + 1e-12:
                continue
            before = max(0, bisect_right(times, shared_time + 1e-12) - 1)
            chosen = before
            if (
                selection == "nearest"
                and before + 1 < len(times)
                and times[before + 1] - shared_time < shared_time - times[before] - 1e-12
            ):
                chosen += 1
            candidates.append(estimate_at(chosen))
        if len(candidates) != 1:
            return TimeEstimate(
                False,
                "ambiguous_time_domain" if candidates else "unsupported_interval",
                policy_id=policy.id,
            )
        result = candidates[0]
        return replace(result, selection_offset_s=result.time_s - shared_time)
