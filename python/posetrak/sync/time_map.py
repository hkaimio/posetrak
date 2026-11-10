# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Typed native-frame queries; wire serialization is an explicit boundary."""

from bisect import bisect_right
from dataclasses import replace
from fractions import Fraction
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
            "allow_interpolation",
            "allow_extrapolation",
            "allow_coarse",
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
            or address.pts * Fraction(address.time_base) != row.exact_seconds
        ):
            return None
        return self.address(address.video_id, ordinal)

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
        support = interval.support
        qualification = interval.qualification
        if support == SupportKind.INVALID:
            reason = interval.reason
        elif support in (SupportKind.INTERPOLATED, SupportKind.EXTRAPOLATED):
            enabled = (
                policy.allow_interpolation
                if support == SupportKind.INTERPOLATED
                else policy.allow_extrapolation
            )
            if (
                not enabled
                or qualification is None
                or not qualification.id
                or qualification.status != "qualified"
            ):
                reason = TimingReason(
                    "unqualified_interpolation"
                    if support == SupportKind.INTERPOLATED
                    else "unqualified_extrapolation"
                )
            elif support == SupportKind.INTERPOLATED:
                first, last = (
                    video.ledger.frames[interval.first_frame],
                    video.ledger.frames[interval.end_frame - 1],
                )
                span = float(last.exact_seconds - first.exact_seconds) * model.rate
                if not finite(qualification.max_gap_s) or span > qualification.max_gap_s + 1e-12:
                    reason = TimingReason("unqualified_interpolation")
            else:
                anchor = qualification.anchor_pts_s
                maximum = qualification.max_prediction_age_s
                if (
                    not finite(anchor)
                    or not finite(maximum)
                    or abs(pts_s - anchor) * model.rate > maximum
                ):
                    reason = TimingReason("unqualified_extrapolation")
        if interval.evidence == "conflicting":
            reason = TimingReason("contradictory_evidence")
        elif interval.evidence == "optical_coarse" and not policy.allow_coarse:
            reason = TimingReason("coarse_only")
        reference = model.reference
        return TimeEstimate(
            reason == "ok",
            reason,
            canonical,
            time_s if reason == "ok" else None,
            None if reason == "ok" else time_s,
            reference_kind=reference.kind,
            reference_location=reference.location,
            evidence=interval.evidence,
            support=support,
            calibration_status=reference.calibration_status,
            model_id=model.id,
            reference_id=reference.id,
            policy_id=policy.id,
            qualification_id=qualification.id if qualification else None,
            uncertainty=model.uncertainty.at_time(pts_s),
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
            tables = []
            for interval in video.intervals:
                estimates = []
                for ordinal in range(interval.first_frame, interval.end_frame):
                    address = self.address(video_id, ordinal)
                    estimate = (
                        self.time_for_observation(address, reference, policy=policy)
                        if reference
                        else self.time_for_frame(address, policy=policy)
                    )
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
            self._inverse_cache[key] = tuple(
                (tuple(times), tuple(estimates)) for times, estimates in tables
            )
        tables = self._inverse_cache[key]
        candidates = []
        for times, estimates in tables:
            if not estimates or not times[0] - 1e-12 <= shared_time <= times[-1] + 1e-12:
                continue
            before = max(0, bisect_right(times, shared_time + 1e-12) - 1)
            chosen = before
            if (
                selection == "nearest"
                and before + 1 < len(times)
                and times[before + 1] - shared_time < shared_time - times[before] - 1e-12
            ):
                chosen += 1
            candidates.append(estimates[chosen])
        if len(candidates) != 1:
            return TimeEstimate(
                False,
                "ambiguous_time_domain" if candidates else "unsupported_interval",
                policy_id=policy.id,
            )
        result = candidates[0]
        return replace(result, selection_offset_s=result.time_s - shared_time)
