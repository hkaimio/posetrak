# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Validated frame addresses, qualified clock support and spatial time references."""
from bisect import bisect_left, bisect_right
from copy import deepcopy
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
import math
from .identity import frame_ledger_id

SCHEMA = "posetrak.time-map.v1"
CAPABILITIES = {"frame-ledger-v1", "support-intervals-v1", "spatial-reference-v1"}
SUPPORTS = {"observed-supported", "interpolated", "extrapolated", "invalid"}
SOURCES = {"optical", "manual", "audio", "external-clock", "legacy"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class FrameAddress:
    video_id: str
    ordinal: int
    index_space_id: str
    pts: int | None = None
    time_base: str | None = None
    pts_segment: int | None = None


@dataclass(frozen=True)
class ImageLocation:
    u: float
    v: float
    coordinate_domain: str = "native-distorted-pixels"
    transform_id: str = "native-v1"
    footprint: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class TimeEstimate:
    usable: bool
    reason: str
    frame_address: dict | None = None
    time_s: float | None = None
    candidate_time_s: float | None = None
    integration_interval_s: list[float] | None = None
    reference_kind: str | None = None
    reference_location: list[float] | None = None
    reference_approximation: bool = False
    evidence: str = "none"
    support: str = "invalid"
    calibration_status: str = "unknown"
    model_id: str | None = None
    reference_id: str | None = None
    policy_id: str | None = None
    qualification_id: str | None = None
    uncertainty: dict | None = None
    selection_offset_s: float | None = None

    def to_dict(self):
        return asdict(self)


def make_ledger(source_sha256, frames, *, decoder, stream_index=0, transform_id="native-v1"):
    value = {"source_sha256": source_sha256, "decoder": decoder, "stream_index": stream_index,
             "transform_id": transform_id, "frames": frames, "translations": []}
    value["id"] = frame_ledger_id(value)
    return value


def validate_translation(ledger, rows, *, source_sha256, decoder):
    """Join a foreign decoder's actual timestamps to unique canonical rows.

    Missing/duplicate PTS cannot establish a unique match. Dropped prefix/inner
    frames are represented by an explicit per-row translation, never an offset guess.
    """
    require(source_sha256 == ledger["source_sha256"], "Frame translation source mismatch")
    canonical = {}
    for row in ledger["frames"]:
        key = row["pts_segment"], Fraction(row["pts"]) * Fraction(row["time_base"])
        require(key not in canonical, "Canonical PTS are not unique; additional frame evidence required")
        canonical[key] = row["ordinal"]
    mapped, previous = [], -1
    for ordinal, row in enumerate(rows):
        require(row.get("ordinal") == ordinal and row.get("pts") is not None, "Unverified foreign frame indexing")
        key = row["pts_segment"], Fraction(row["pts"]) * Fraction(row["time_base"])
        target = canonical.get(key)
        require(target is not None and target > previous, "Missing, repeated or nonmonotonic decoder frame match")
        mapped.append(dict(row, canonical_ordinal=target))
        previous = target
    require(bool(mapped), "Empty frame translation")
    value = {"source_sha256": source_sha256, "decoder": decoder, "rows": mapped}
    return dict(value, id=digest(value))


class TimeMap:
    def __init__(self, document):
        self._document = deepcopy(document)
        require(document.get("schema") == SCHEMA, "Unsupported time-map schema")
        require(set(document.get("required_capabilities", [])) <= CAPABILITIES, "Unsupported time-map capability")
        self._default_policy = self._document.get("policy", {})
        require(bool(self._default_policy.get("id")), "Time-map policy identity required")
        self._videos = self._document.get("videos", {})
        require(bool(self._videos), "Time map requires video outcomes")
        self._models, self._translations = {}, {}
        self._inverse_cache = {}
        for video_id, video in self._videos.items():
            require(isinstance(video_id, str) and bool(video_id), "Video identity required")
            ledger = video["ledger"]
            require(isinstance(ledger.get("source_sha256"), str) and bool(ledger["source_sha256"])
                    and ledger.get("source_sha256") == video.get("source_sha256") and bool(ledger.get("id")), "Ledger source/identity mismatch")
            require(isinstance(ledger.get("decoder"), str) and bool(ledger["decoder"])
                    and type(ledger.get("stream_index")) is int and ledger["stream_index"] >= 0
                    and isinstance(ledger.get("transform_id"), str) and bool(ledger["transform_id"]), "Ledger decoder/stream/transform provenance required")
            identity = {k: v for k, v in ledger.items() if k != "id"}
            identity["translations"] = []
            require(frame_ledger_id(ledger) == ledger["id"], "Canonical ledger identity mismatch")
            for transform in video.get("coordinate_transforms", {}).values():
                matrix = transform.get("matrix", [])
                require(bool(transform.get("from_domain")) and len(matrix) == 2
                        and all(len(row) == 3 and all(finite(x) for x in row) for row in matrix),
                        "Invalid image coordinate transform")
            rows = ledger["frames"]
            previous, domain = None, -1
            for ordinal, row in enumerate(rows):
                require(row["ordinal"] == ordinal and type(row["pts"]) is int and type(row["pts_segment"]) is int,
                        "Invalid canonical frame address")
                require(Fraction(row["time_base"]) > 0, "Invalid native time base")
                current = Fraction(row["pts"]) * Fraction(row["time_base"])
                if row["pts_segment"] != domain:
                    require(row["pts_segment"] == domain + 1, "Invalid PTS-domain sequence")
                    previous, domain = None, row["pts_segment"]
                require(previous is None or current > previous, "Non-increasing PTS inside a domain")
                previous = current
            require(len(rows) >= 2, "Ledger requires at least two native frames")
            translations = {}
            for translation in ledger.get("translations", []):
                checked = validate_translation(ledger, [{k: r[k] for k in ("ordinal", "pts", "time_base", "pts_segment")}
                                                       for r in translation["rows"]],
                                               source_sha256=translation["source_sha256"], decoder=translation["decoder"])
                require(checked == translation, "Unverified decoder translation")
                translations[translation["id"]] = translation["rows"]
            self._translations[video_id] = translations
            models = {}
            for model in video.get("models", []):
                require(isinstance(model.get("id"), str) and bool(model["id"])
                        and type(model.get("pts_segment")) is int and model["pts_segment"] >= 0, "Model identity/domain required")
                require(model["id"] not in models and finite(model["rate"]) and model["rate"] > 0 and finite(model["offset_s"]),
                        "Duplicate/invalid affine model")
                require(model.get("source_kind") in SOURCES and isinstance(model.get("reference", {}).get("id"), str)
                        and bool(model["reference"]["id"]), "Model source/reference required")
                reference = model["reference"]
                require(bool(reference.get("kind")), "Temporal reference convention required")
                if reference.get("location") is not None:
                    require(len(reference["location"]) == 2 and all(finite(x) for x in reference["location"]), "Invalid reference location")
                calibration = model.get("temporal_calibration")
                if calibration is not None:
                    require(all(key not in calibration or type(calibration[key]) is bool
                                for key in ("integration_center_verified", "exposure_verified")), "Calibration verification flags must be booleans")
                    require(bool(calibration.get("id")) and calibration.get("status") == "calibrated"
                            and finite(calibration.get("row_s_per_pixel")) and finite(calibration.get("column_s_per_pixel")), "Invalid readout calibration")
                    if calibration.get("integration_center_verified"):
                        require(finite(calibration.get("reference_to_integration_center_s")), "Integration reference correction required")
                    if calibration.get("exposure_verified"):
                        require(finite(calibration.get("exposure_duration_s")) and calibration["exposure_duration_s"] > 0, "Invalid exposure duration")
                uncertainty = model.get("uncertainty", {})
                covariance = uncertainty.get("covariance")
                if covariance is not None:
                    require(uncertainty.get("parameter_order") == ["rate", "time_at_reference_s"]
                            and uncertainty.get("parameter_units") == ["s/s", "s"] and finite(uncertainty.get("reference_pts_s")),
                            "Invalid covariance convention")
                    require(len(covariance) == 2 and all(len(r) == 2 for r in covariance)
                            and all(finite(x) for r in covariance for x in r)
                            and covariance[0][0] >= 0 and covariance[1][1] >= 0
                            and covariance[0][1] == covariance[1][0]
                            and covariance[0][0] * covariance[1][1] >= covariance[0][1] ** 2, "Invalid covariance")
                models[model["id"]] = model
            self._models[video_id] = models
            end = 0
            for interval in video.get("intervals", []):
                first, stop = interval["first_frame"], interval["end_frame"]
                require(type(first) is int and type(stop) is int and end <= first < stop <= len(rows), "Overlapping/invalid support interval")
                end = stop
                require(interval["support"] in SUPPORTS, "Unknown support state")
                if interval.get("model_id") is not None:
                    model = models[interval["model_id"]]
                    require(all(r["pts_segment"] == model["pts_segment"] for r in rows[first:stop]), "Clock interval crosses native PTS domains")
                else:
                    require(interval["support"] == "invalid", "Supported interval has no model")
        digest(self._document)
        self._policy(self._default_policy)

    @property
    def document(self):
        return deepcopy(self._document)

    @property
    def videos(self):
        return deepcopy(self._videos)

    @property
    def policy(self):
        return deepcopy(self._default_policy)

    @staticmethod
    def _policy(policy):
        require(isinstance(policy.get("id"), str) and bool(policy["id"]), "Policy identity required")
        require(set(policy) <= {"id", "allow_interpolation", "allow_extrapolation", "allow_coarse", "allow_reference_approximation", "require_integration_interval"}, "Unsupported policy option")
        for key in ("allow_interpolation", "allow_extrapolation", "allow_coarse", "allow_reference_approximation", "require_integration_interval"):
            require(key not in policy or type(policy[key]) is bool, "Policy flags must be booleans")
        return policy

    def _query_policy(self, extra):
        policy = self._policy(dict(self._default_policy, **(extra or {})))
        flags = ("allow_interpolation", "allow_extrapolation", "allow_coarse", "allow_reference_approximation", "require_integration_interval")
        overrides = {key: policy[key] for key in flags if key in (extra or {}) and policy[key] != self._default_policy.get(key)}
        if overrides and "id" not in extra:
            policy["id"] += ":query-" + digest(overrides)[:16]
        return policy

    def address(self, video_id, ordinal):
        video = self._videos[video_id]
        require(type(ordinal) is int and 0 <= ordinal < len(video["ledger"]["frames"]), "Frame ordinal out of range")
        row = video["ledger"]["frames"][ordinal]
        return FrameAddress(video_id, ordinal, video["ledger"]["id"], row["pts"], row["time_base"], row["pts_segment"])

    def _canonical(self, address):
        video = self._videos.get(address.video_id)
        if video is None or type(address.ordinal) is not int or address.ordinal < 0:
            return None
        ordinal = address.ordinal
        if address.index_space_id != video["ledger"]["id"]:
            translation = self._translations[address.video_id].get(address.index_space_id)
            if translation is None or ordinal >= len(translation):
                return None
            ordinal = translation[ordinal]["canonical_ordinal"]
        if ordinal >= len(video["ledger"]["frames"]):
            return None
        row = video["ledger"]["frames"][ordinal]
        if address.pts_segment is not None and address.pts_segment != row["pts_segment"]:
            return None
        if address.pts is not None:
            if address.time_base is None or Fraction(address.pts) * Fraction(address.time_base) != Fraction(row["pts"]) * Fraction(row["time_base"]):
                return None
        return self.address(address.video_id, ordinal)

    def time_for_frame(self, address, *, policy=None):
        policy = self._query_policy(policy or {})
        canonical = self._canonical(address)
        if canonical is None:
            return TimeEstimate(False, "frame_address_mismatch", policy_id=policy["id"])
        video = self._videos[canonical.video_id]
        row = video["ledger"]["frames"][canonical.ordinal]
        interval = next((v for v in video.get("intervals", []) if v["first_frame"] <= canonical.ordinal < v["end_frame"]), None)
        model = self._models[canonical.video_id].get(interval.get("model_id")) if interval else None
        if model is None:
            return TimeEstimate(False, interval.get("reason", "unsupported_interval") if interval else "unsupported_interval",
                                frame_address=asdict(canonical), policy_id=policy["id"])
        pts_s = float(Fraction(row["pts"]) * Fraction(row["time_base"]))
        time_s = model["rate"] * pts_s + model["offset_s"]
        support, reason = interval["support"], "ok"
        qualification = interval.get("qualification")
        if support == "invalid":
            reason = interval.get("reason", "unsupported_interval")
        elif support in ("interpolated", "extrapolated"):
            enabled = policy.get("allow_interpolation", True) if support == "interpolated" else policy.get("allow_extrapolation", False)
            if not enabled or not qualification or not qualification.get("id") or qualification.get("status") != "qualified":
                reason = "unqualified_" + ("interpolation" if support == "interpolated" else "extrapolation")
            elif support == "interpolated":
                first, last = video["ledger"]["frames"][interval["first_frame"]], video["ledger"]["frames"][interval["end_frame"]-1]
                span = float(Fraction(last["pts"])*Fraction(last["time_base"])-Fraction(first["pts"])*Fraction(first["time_base"])) * model["rate"]
                if not finite(qualification.get("max_gap_s")) or span > qualification["max_gap_s"] + 1e-12:
                    reason = "unqualified_interpolation"
            else:
                anchor = qualification.get("anchor_pts_s")
                maximum = qualification.get("max_prediction_age_s")
                if not finite(anchor) or not finite(maximum) or abs(pts_s-anchor)*model["rate"] > maximum:
                    reason = "unqualified_extrapolation"
        evidence = interval.get("evidence", "none")
        if evidence == "conflicting":
            reason = "contradictory_evidence"
        elif evidence == "optical_coarse" and not policy.get("allow_coarse", False):
            reason = "coarse_only"
        uncertainty = deepcopy(model.get("uncertainty", {}))
        covariance = uncertainty.get("covariance")
        variance = None
        if covariance is not None:
            dt = pts_s - uncertainty["reference_pts_s"]
            variance = max(0., covariance[0][0]*dt*dt + 2*covariance[0][1]*dt + covariance[1][1])
        uncertainty["evaluated_clock_variance_s2"] = variance
        reference = model["reference"]
        return TimeEstimate(reason == "ok", reason, asdict(canonical), time_s if reason == "ok" else None,
            None if reason == "ok" else time_s, reference_kind=reference["kind"], reference_location=reference.get("location"),
            evidence=evidence, support=support, calibration_status=reference.get("calibration_status", "unknown"),
            model_id=model["id"], reference_id=reference["id"], policy_id=policy["id"],
            qualification_id=qualification.get("id") if qualification else None, uncertainty=uncertainty)

    def time_for_observation(self, address, location, *, policy=None):
        result = self.time_for_frame(address, policy=policy)
        if not result.usable:
            return result
        require(finite(location.u) and finite(location.v), "Nonfinite image location")
        values = result.to_dict()
        video = self._videos[address.video_id]
        model = self._models[address.video_id][result.model_id]
        calibration = model.get("temporal_calibration")
        allowed = dict(self._default_policy, **(policy or {}))
        if not calibration or calibration.get("status") != "calibrated":
            if allowed.get("require_integration_interval", False):
                return TimeEstimate(**dict(values, usable=False, reason="exposure_calibration_required", time_s=None, candidate_time_s=result.time_s))
            if allowed.get("allow_reference_approximation", False):
                return TimeEstimate(**dict(values, reason="reference_approximation", reference_approximation=True))
            return TimeEstimate(**dict(values, usable=False, reason="temporal_calibration_required", time_s=None, candidate_time_s=result.time_s))
        if video.get("mode_id") is None or calibration.get("mode_id") != video["mode_id"]:
            return TimeEstimate(**dict(values, usable=False, reason="temporal_calibration_mismatch", time_s=None, candidate_time_s=result.time_s))
        point = [location.u, location.v]
        require(all(finite(v) for v in point), "Nonfinite image location")
        transform = None
        if location.coordinate_domain != "native-distorted-pixels" or location.transform_id != "native-v1":
            transform = video.get("coordinate_transforms", {}).get(location.transform_id)
            if not transform or transform.get("from_domain") != location.coordinate_domain:
                return TimeEstimate(**dict(values, usable=False, reason="coordinate_transform_required", time_s=None, candidate_time_s=result.time_s))
        def native(p):
            if transform is None:
                return p
            matrix = transform["matrix"]
            return [sum(a*b for a, b in zip(row, [*p, 1])) for row in matrix]
        point = native(point)
        ref = model["reference"].get("location")
        if ref is None or calibration.get("transform_id") != "native-v1":
            return TimeEstimate(**dict(values, usable=False, reason="temporal_reference_unknown", time_s=None, candidate_time_s=result.time_s))
        row, col = calibration["row_s_per_pixel"], calibration["column_s_per_pixel"]
        correction = lambda p: (p[0]-ref[0])*col + (p[1]-ref[1])*row
        time_s = result.time_s + correction(point)
        corners = [point]
        if location.footprint is not None:
            x0, y0, x1, y1 = location.footprint
            require(all(finite(x) for x in location.footprint) and x0 <= location.u <= x1 and y0 <= location.v <= y1, "Image location outside footprint")
            corners = [native([x, y]) for x in (x0, x1) for y in (y0, y1)]
        spread = [correction(p) for p in corners]
        values["uncertainty"]["readout_spread_s"] = max(spread)-min(spread)
        integration = None
        if calibration.get("integration_center_verified"):
            time_s += calibration["reference_to_integration_center_s"]
        if calibration.get("integration_center_verified") and calibration.get("exposure_verified"):
            centre = calibration["reference_to_integration_center_s"]
            exposure = calibration["exposure_duration_s"]
            integration = [result.time_s+min(spread)+centre-exposure/2, result.time_s+max(spread)+centre+exposure/2]
        if allowed.get("require_integration_interval") and integration is None:
            return TimeEstimate(**dict(values, usable=False, reason="exposure_calibration_required", time_s=None, candidate_time_s=time_s))
        return TimeEstimate(**dict(values, time_s=time_s, reference_kind="pixel_integration_center" if calibration.get("integration_center_verified") else "pixel_effective",
            reference_location=point, calibration_status="calibrated-relative-readout", integration_interval_s=integration))

    def frame_at_time(self, video_id, shared_time, *, selection="nearest", reference=None, policy=None):
        require(selection in ("nearest", "at_or_before") and finite(shared_time), "Invalid frame-selection query")
        video = self._videos.get(video_id)
        if video is None:
            return TimeEstimate(False, "unknown_video")
        effective_policy = self._query_policy(policy or {})
        key = video_id, digest(policy or {}), digest(asdict(reference)) if reference else None
        if key not in self._inverse_cache:
            if len(self._inverse_cache) >= 8:
                self._inverse_cache.pop(next(iter(self._inverse_cache)))
            tables = []
            for interval in video.get("intervals", []):
                estimates = []
                for ordinal in range(interval["first_frame"], interval["end_frame"]):
                    address = self.address(video_id, ordinal)
                    estimate = self.time_for_observation(address, reference, policy=policy) if reference else self.time_for_frame(address, policy=policy)
                    if estimate.usable:
                        estimates.append(estimate)
                times = [e.time_s for e in estimates]
                require(all(b > a for a, b in zip(times, times[1:])), "Nonmonotonic mapped frame times")
                if estimates and tables and tables[-1][1]:
                    previous = tables[-1][1][-1]
                    current = estimates[0]
                    same_reference = all(getattr(previous, key) == getattr(current, key) for key in
                                         ("reference_id", "reference_kind", "reference_location", "calibration_status"))
                    if (previous.frame_address["ordinal"]+1 == current.frame_address["ordinal"]
                            and previous.frame_address["pts_segment"] == current.frame_address["pts_segment"]
                            and same_reference and current.time_s > previous.time_s):
                        tables[-1][0].extend(times)
                        tables[-1][1].extend(estimates)
                        continue
                tables.append((times, estimates))
            self._inverse_cache[key] = tables
        candidates = []
        for times, estimates in self._inverse_cache[key]:
            if not estimates or not times[0]-1e-12 <= shared_time <= times[-1]+1e-12:
                continue
            before = max(0, bisect_right(times, shared_time+1e-12)-1)
            chosen = before
            if selection == "nearest" and before+1 < len(times) and times[before+1]-shared_time < shared_time-times[before]-1e-12:
                chosen += 1
            candidates.append(estimates[chosen])
        if len(candidates) != 1:
            return TimeEstimate(False, "ambiguous_time_domain" if candidates else "unsupported_interval", policy_id=effective_policy["id"])
        result = candidates[0]
        return TimeEstimate(**dict(result.to_dict(), selection_offset_s=result.time_s-shared_time))
