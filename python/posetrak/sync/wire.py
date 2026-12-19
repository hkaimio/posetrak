# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Wire-only validation and ledger/translation serialization helpers."""

from bisect import bisect_left
from fractions import Fraction
import hashlib
import json
import math
import operator
from .identity import frame_ledger_id
from .values import (
    SyncLoadError,
    ParsedTimeMap,
    VideoTiming,
    CoordinateTransform,
    FrameLedger,
    NativeFrame,
    TranslationRow,
    IndexSpace,
    model_value,
    emission_epoch,
    COARSE_TOLERANCE_FIELDS,
    interval_value,
    policy_value,
    opaque,
    time_base_fraction,
)

SCHEMA = "posetrak.time-map.v2"
CAPABILITIES = {"frame-ledger-v1", "support-intervals-v2", "spatial-reference-v1"}
SUPPORTS = {"observed", "predicted", "coarse", "unqualified"}
SOURCES = {"optical", "manual", "audio", "external-clock", "legacy"}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def require(value, message):
    if not value:
        raise SyncLoadError(message)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def make_ledger(source_sha256, frames, *, decoder, stream_index=0, transform_id="native-v1"):
    value = {
        "source_sha256": source_sha256,
        "decoder": decoder,
        "stream_index": stream_index,
        "transform_id": transform_id,
        "frames": frames,
        "translations": [],
    }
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
        require(
            key not in canonical, "Canonical PTS are not unique; additional frame evidence required"
        )
        canonical[key] = row["ordinal"]
    mapped, previous = [], -1
    for ordinal, row in enumerate(rows):
        require(
            row.get("ordinal") == ordinal and row.get("pts") is not None,
            "Unverified foreign frame indexing",
        )
        key = row["pts_segment"], Fraction(row["pts"]) * Fraction(row["time_base"])
        target = canonical.get(key)
        require(
            target is not None and target > previous,
            "Missing, repeated or nonmonotonic decoder frame match",
        )
        mapped.append(dict(row, canonical_ordinal=target))
        previous = target
    require(bool(mapped), "Empty frame translation")
    value = {"source_sha256": source_sha256, "decoder": decoder, "rows": mapped}
    return dict(value, id=digest(value))


class _WireValidator:
    def __init__(self, document):
        self._document = document
        require(document.get("schema") == SCHEMA, "Unsupported time-map schema")
        require(
            set(document.get("required_capabilities", [])) <= CAPABILITIES,
            "Unsupported time-map capability",
        )
        self._default_policy = self._document.get("policy", {})
        require(bool(self._default_policy.get("id")), "Time-map policy identity required")
        self._videos = self._document.get("videos", {})
        require(bool(self._videos), "Time map requires video outcomes")
        self._models, self._translations = {}, {}
        typed_videos = []
        for video_id, video in self._videos.items():
            require(isinstance(video_id, str) and bool(video_id), "Video identity required")
            ledger = video["ledger"]
            require(
                isinstance(ledger.get("source_sha256"), str)
                and bool(ledger["source_sha256"])
                and ledger.get("source_sha256") == video.get("source_sha256")
                and bool(ledger.get("id")),
                "Ledger source/identity mismatch",
            )
            require(
                isinstance(ledger.get("decoder"), str)
                and bool(ledger["decoder"])
                and type(ledger.get("stream_index")) is int
                and ledger["stream_index"] >= 0
                and isinstance(ledger.get("transform_id"), str)
                and bool(ledger["transform_id"]),
                "Ledger decoder/stream/transform provenance required",
            )
            identity = {k: v for k, v in ledger.items() if k != "id"}
            identity["translations"] = []
            require(frame_ledger_id(ledger) == ledger["id"], "Canonical ledger identity mismatch")
            for transform in video.get("coordinate_transforms", {}).values():
                matrix = transform.get("matrix", [])
                require(
                    bool(transform.get("from_domain"))
                    and len(matrix) == 2
                    and all(len(row) == 3 and all(finite(x) for x in row) for row in matrix),
                    "Invalid image coordinate transform",
                )
            rows = ledger["frames"]
            typed_rows = []
            # Float seconds of each row as NativeFrame.seconds gives them; None where not representable.
            seconds = []
            previous, domain = None, -1  # previous: (pts, time base) of the row before, in this domain
            # A ledger repeats one time base string on every row: parse and check it once per change.
            time_base, base = None, None
            for ordinal, row in enumerate(rows):
                require(
                    type(row["ordinal"]) is int
                    and row["ordinal"] == ordinal
                    and type(row["pts"]) is int
                    and type(row["pts_segment"]) is int,
                    "Invalid canonical frame address",
                )
                require(-(2**63) < row["pts"] < 2**63, "Native PTS outside signed integer range")
                require(row["pts_segment"] >= 0, "Invalid native PTS domain")
                if type(row["time_base"]) is not str or row["time_base"] != time_base:
                    base = time_base_fraction(row["time_base"])
                    require(base > 0, "Invalid native time base")
                    time_base = row["time_base"]
                if row["pts_segment"] != domain:
                    require(row["pts_segment"] == domain + 1, "Invalid PTS-domain sequence")
                    previous, domain = None, row["pts_segment"]
                require(
                    previous is None
                    or (row["pts"] > previous[0] if base is previous[1]
                        else row["pts"] * base > previous[0] * previous[1]),
                    "Non-increasing PTS inside a domain",
                )
                previous = row["pts"], base
                typed_rows.append(NativeFrame(**row))
                try:
                    seconds.append(row["pts"] * base.numerator / base.denominator)
                except OverflowError:
                    seconds.append(None)
            require(len(rows) >= 2, "Ledger requires at least two native frames")
            translations = {}
            for translation in ledger.get("translations", []):
                checked = validate_translation(
                    ledger,
                    [
                        {k: r[k] for k in ("ordinal", "pts", "time_base", "pts_segment")}
                        for r in translation["rows"]
                    ],
                    source_sha256=translation["source_sha256"],
                    decoder=translation["decoder"],
                )
                require(checked == translation, "Unverified decoder translation")
                translations[translation["id"]] = translation["rows"]
            self._translations[video_id] = translations
            models = {}
            for model in video.get("models", []):
                require(
                    isinstance(model.get("id"), str)
                    and bool(model["id"])
                    and type(model.get("pts_segment")) is int
                    and model["pts_segment"] >= 0,
                    "Model identity/domain required",
                )
                require(
                    model["id"] not in models
                    and finite(model["rate"])
                    and model["rate"] > 0
                    and finite(model["offset_s"]),
                    "Duplicate/invalid affine model",
                )
                require(
                    model.get("source_kind") in SOURCES
                    and isinstance(model.get("reference", {}).get("id"), str)
                    and bool(model["reference"]["id"]),
                    "Model source/reference required",
                )
                reference = model["reference"]
                require(bool(reference.get("kind")), "Temporal reference convention required")
                if reference.get("location") is not None:
                    require(
                        len(reference["location"]) == 2
                        and all(finite(x) for x in reference["location"]),
                        "Invalid reference location",
                    )
                calibration = model.get("temporal_calibration")
                if calibration is not None:
                    require(
                        all(
                            key not in calibration or type(calibration[key]) is bool
                            for key in ("integration_center_verified", "exposure_verified")
                        ),
                        "Calibration verification flags must be booleans",
                    )
                    require(
                        bool(calibration.get("id"))
                        and calibration.get("status") == "calibrated"
                        and finite(calibration.get("row_s_per_pixel"))
                        and finite(calibration.get("column_s_per_pixel")),
                        "Invalid readout calibration",
                    )
                    if calibration.get("integration_center_verified"):
                        require(
                            finite(calibration.get("reference_to_integration_center_s")),
                            "Integration reference correction required",
                        )
                    if calibration.get("exposure_verified"):
                        require(
                            finite(calibration.get("exposure_duration_s"))
                            and calibration["exposure_duration_s"] > 0,
                            "Invalid exposure duration",
                        )
                uncertainty = model.get("uncertainty", {})
                covariance = uncertainty.get("covariance")
                if covariance is not None:
                    require(
                        uncertainty.get("parameter_order") == ["rate", "time_at_reference_s"]
                        and uncertainty.get("parameter_units") == ["s/s", "s"]
                        and finite(uncertainty.get("reference_pts_s")),
                        "Invalid covariance convention",
                    )
                    require(
                        len(covariance) == 2
                        and all(len(r) == 2 for r in covariance)
                        and all(finite(x) for r in covariance for x in r)
                        and covariance[0][0] >= 0
                        and covariance[1][1] >= 0
                        and covariance[0][1] == covariance[1][0]
                        and covariance[0][0] * covariance[1][1] >= covariance[0][1] ** 2,
                        "Invalid covariance",
                    )
                models[model["id"]] = model
            self._models[video_id] = models
            typed_models = tuple(model_value(model, document.get("provenance")) for model in models.values())
            typed_intervals = []
            end = 0
            for interval in video.get("intervals", []):
                first, stop = interval["first_frame"], interval["end_frame"]
                require(
                    type(first) is int and type(stop) is int and end <= first < stop <= len(rows),
                    "Overlapping/invalid support interval",
                )
                end = stop
                require(interval["support_kind"] in SUPPORTS, "Unknown support kind")
                if interval.get("evidence") == "conflicting" or (
                        interval.get("evidence") == "optical_coarse") != (interval["support_kind"] == "coarse"):
                    require(
                        interval["support_kind"] == "unqualified",
                        "Contradictory or coarse evidence cannot claim qualified support",
                    )
                if interval["support_kind"] == "coarse":
                    require(all(finite(interval.get(k)) and interval[k] >= 0 for k in COARSE_TOLERANCE_FIELDS[:2])
                            and finite(interval.get(COARSE_TOLERANCE_FIELDS[2])),
                            "Coarse support requires a finite stated tolerance")
                model_id = interval.get("model_id")
                require(isinstance(model_id, str) and model_id in models,
                        "A candidate-time interval requires a clock model")
                model = models[model_id]
                rate, offset_s, segment = model["rate"], model["offset_s"], model["pts_segment"]
                previous_mapped = None
                for row, pts_s in zip(typed_rows[first:stop], seconds[first:stop]):
                    require(row.pts_segment == segment, "Clock interval crosses native PTS domains")
                    try:
                        if pts_s is None:
                            raise OverflowError("Frame time is not representable")
                        mapped = rate * pts_s + offset_s
                    except OverflowError as error:
                        raise SyncLoadError("Mapped time is not representable",
                            code="numeric_precision", path=f"$.videos.{video_id}.models.{model['id']}") from error
                    if not math.isfinite(mapped) or (previous_mapped is not None and mapped <= previous_mapped):
                        raise SyncLoadError("Nonmonotonic mapped frame times: precision loss",
                            code="numeric_precision", path=f"$.videos.{video_id}.models.{model['id']}")
                    previous_mapped = mapped
                anchors = interval.get("anchor_pts_s", [])
                require(isinstance(anchors, list) and (
                            all(map(math.isfinite, anchors)) if set(map(type, anchors)) <= {int, float}
                            else all(finite(t) for t in anchors)),
                        "Invalid support anchor times")
                require(
                    all(map(operator.lt, anchors, anchors[1:])),
                    "Support anchors must be strictly increasing",
                )
                for key in ("tested_distance_limit_s", "tested_bracketing_gap_limit_s"):
                    value = interval.get(key)
                    require(value is None or (finite(value) and value >= 0),
                            f"Invalid {key}")
                if interval["support_kind"] == "predicted":
                    require(bool(anchors) and interval.get("tested_distance_limit_s") is not None,
                            "Predicted intervals require tested anchors and a distance limit")
                    if interval.get("tested_bracketing_gap_limit_s") is None:
                        for pts in seconds[first:stop]:
                            high = bisect_left(anchors, pts)
                            require(
                                high == 0 or high == len(anchors) or anchors[high] == pts,
                                "Bracketed predictions require a tested gap limit",
                            )
                if interval["support_kind"] == "unqualified":
                    require(bool(interval.get("reason")), "Unqualified interval reason required")
                typed_intervals.append(interval_value(interval))
            typed_spaces = tuple(
                IndexSpace(
                    t["id"],
                    t["source_sha256"],
                    t["decoder"],
                    tuple(TranslationRow(**r) for r in t["rows"]),
                )
                for t in ledger.get("translations", ())
            )
            typed_ledger = FrameLedger(
                ledger["id"],
                ledger["source_sha256"],
                ledger["decoder"],
                ledger["stream_index"],
                ledger["transform_id"],
                tuple(typed_rows),
                typed_spaces,
            )
            transforms = tuple(
                CoordinateTransform(key, t["from_domain"], tuple(tuple(r) for r in t["matrix"]))
                for key, t in video.get("coordinate_transforms", {}).items()
            )
            metadata = opaque(
                {k: v for k, v in video.items() if k not in ("ledger", "models", "intervals")}
            )
            typed_videos.append(
                VideoTiming(
                    video_id,
                    video.get("camera_id"),
                    video.get("mode_id"),
                    typed_ledger,
                    typed_models,
                    tuple(typed_intervals),
                    transforms,
                    metadata,
                )
            )
        digest(self._document)
        self._policy(self._default_policy)
        self.snapshot = ParsedTimeMap(
            emission_epoch(provenance=document.get("provenance")),
            tuple(document.get("required_capabilities", ())),
            opaque({k: v for k, v in document.items() if k not in ("policy", "videos")}),
            policy_value(self._default_policy),
            tuple(typed_videos),
        )

    @staticmethod
    def _policy(policy):
        require(
            isinstance(policy.get("id"), str) and bool(policy["id"]), "Policy identity required"
        )
        require(
            set(policy)
            <= {
                "id",
                "allow_reference_approximation",
                "require_integration_interval",
            },
            "Unsupported policy option",
        )
        for key in (
            "allow_reference_approximation",
            "require_integration_interval",
        ):
            require(key not in policy or type(policy[key]) is bool, "Policy flags must be booleans")
        return policy


def validate_wire(document):
    if not isinstance(document, dict):
        raise SyncLoadError("Time-map document must be an object")
    try:
        return _WireValidator(document).snapshot
    except SyncLoadError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, IndexError, AttributeError) as error:
        raise SyncLoadError(str(error)) from error
