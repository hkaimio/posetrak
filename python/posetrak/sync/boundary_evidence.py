# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Producer optical evidence validation and conservative bridge compilation.

No pixels are decoded here. Empirical cold-locks and hypothesis intervals belong
in the sync-device producer; this module validates identities and compiles policy.
"""

from dataclasses import dataclass
import math

from .recording import RecordingIndex, canonical, digest, integer, require

SCHEMA = "sync-device.chapter-boundary-evidence.v1"
COMPILER = "posetrak.chapter-boundary-compiler.v1"


def text(value):
    return (
        isinstance(value, str)
        and bool(value)
        and all(33 <= ord(c) <= 126 for c in value)
    )


def finite(value):
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def bounds(value):
    require(
        value is None
        or isinstance(value, list)
        and len(value) == 2
        and all(finite(v) for v in value)
        and value[0] <= value[1],
        "Invalid evidence interval",
    )
    return tuple(float(v) for v in value) if value is not None else None


@dataclass(frozen=True, slots=True)
class GapHypothesis:
    kind: str
    interval: tuple[float, float] | None
    missing_min: int
    missing_max: int


@dataclass(frozen=True, slots=True)
class BoundaryEvidence:
    recording_id: str
    index_space_id: str
    left_position: int
    right_position: int
    evidence_kind: str
    verifier_version: str
    profile_version: str
    reference_key: str | None
    emission_epoch_key: str | None
    uncertainty_kind: str
    left_interval: tuple[float, float] | None
    right_interval: tuple[float, float] | None
    locks_qualified: bool
    cadence_verified: bool
    native_compatible: bool
    hypotheses: tuple[GapHypothesis, ...]
    sha256: str
    wire_json: str


@dataclass(frozen=True, slots=True)
class BoundaryDecision:
    status: str
    reason_code: str
    delta_lower: float | None
    delta_upper: float | None
    missing_min: int | None
    missing_max: int | None


def validate_evidence(
    recording, document, *, expected_sha256, expected_profile, expected_verifier
):
    fields = {
        "schema",
        "recording_id",
        "index_space_id",
        "left_position",
        "right_position",
        "evidence_kind",
        "verifier_version",
        "profile_version",
        "uncertainty_kind",
        "left_endpoint",
        "right_endpoint",
        "locks_qualified",
        "cadence_verified",
        "native_compatible",
        "hypotheses",
    }
    require(
        isinstance(document, dict)
        and set(document) == fields
        and document["schema"] == SCHEMA,
        "Unsupported boundary evidence fields/schema",
    )
    require(digest(document) == expected_sha256, "Boundary evidence digest mismatch")
    require(
        text(expected_profile)
        and text(expected_verifier)
        and document["profile_version"] == expected_profile
        and document["verifier_version"] == expected_verifier,
        "Boundary verifier/profile mismatch",
    )
    require(
        (document["recording_id"], document["index_space_id"])
        == (recording.id, recording.index_space_id),
        "Evidence recording identity mismatch",
    )
    left, right = document["left_position"], document["right_position"]
    require(
        integer(left)
        and integer(right)
        and right == left + 1
        and right < len(recording.chapters),
        "Evidence requires adjacent chapters",
    )
    require(
        document["evidence_kind"] in ("optical", "none")
        and document["uncertainty_kind"] in ("bounded", "unknown"),
        "Invalid evidence qualification",
    )
    for key in ("locks_qualified", "cadence_verified", "native_compatible"):
        require(type(document[key]) is bool, "Boolean evidence flag required")
    index = RecordingIndex(recording)
    cursor = sum(len(c.ledger.frames) for c in recording.chapters[:right])
    intervals = []
    references = []
    epochs = []
    for name, n in [("left_endpoint", cursor - 1), ("right_endpoint", cursor)]:
        endpoint = document[name]
        require(
            isinstance(endpoint, dict)
            and set(endpoint)
            == {
                "source_video_id",
                "source_sha256",
                "ledger_id",
                "ordinal",
                "pts",
                "time_base",
                "pts_segment",
                "image_sha256",
                "interval_s",
                "reference_key",
                "emission_epoch_key",
            },
            "Invalid boundary endpoint fields",
        )
        address = index.locate(index.address(n))
        chapter = recording.chapters[left if name == "left_endpoint" else right]
        require(
            endpoint["source_video_id"] == address.source_video_id
            and endpoint["source_sha256"] == chapter.ledger.source_sha256
            and endpoint["ledger_id"] == address.ledger_id
            and type(endpoint["ordinal"]) is int
            and endpoint["ordinal"] == address.local_ordinal
            and type(endpoint["pts"]) is int
            and endpoint["pts"] == address.pts
            and type(endpoint["pts_segment"]) is int
            and endpoint["pts_segment"] == address.pts_segment,
            "Boundary endpoint native identity mismatch",
        )
        try:
            require(
                isinstance(endpoint["time_base"], str)
                and endpoint["time_base"] == str(address.time_base),
                "Endpoint time base mismatch",
            )
        except (ValueError, ZeroDivisionError, TypeError) as error:
            raise ValueError("Endpoint time base mismatch") from error
        sha = endpoint["image_sha256"]
        require(
            isinstance(sha, str)
            and len(sha) == 64
            and all(c in "0123456789abcdef" for c in sha),
            "Endpoint image comparison digest required",
        )
        intervals.append(bounds(endpoint["interval_s"]))
        for key in ("reference_key", "emission_epoch_key"):
            require(
                endpoint[key] is None or text(endpoint[key]),
                "Invalid endpoint reference/epoch",
            )
        references.append(endpoint["reference_key"])
        epochs.append(endpoint["emission_epoch_key"])
    hypotheses = []
    require(isinstance(document["hypotheses"], list), "Hypotheses array required")
    for item in document["hypotheses"]:
        require(
            isinstance(item, dict)
            and set(item) == {"kind", "interval_s", "missing_min", "missing_max"},
            "Invalid hypothesis fields",
        )
        kind = item["kind"]
        require(
            kind in ("contiguous", "missing", "overlap", "cadence"),
            "Unknown gap hypothesis",
        )
        a, b = item["missing_min"], item["missing_max"]
        require(
            integer(a)
            and integer(b)
            and a <= b
            and (a == 1 if kind == "missing" else a == b == 0),
            "Invalid hypothesis missing bounds",
        )
        span = bounds(item["interval_s"])
        require(
            span is None or kind not in ("contiguous", "missing") or span[0] > 0,
            "Forward cadence hypotheses require positive gaps",
        )
        hypotheses.append(GapHypothesis(kind, span, a, b))
    kinds = [h.kind for h in hypotheses]
    require(
        len(kinds) == len(set(kinds))
        and {"contiguous", "missing", "overlap"} <= set(kinds),
        "Complete distinct gap hypotheses required",
    )
    return BoundaryEvidence(
        recording.id,
        recording.index_space_id,
        left,
        right,
        document["evidence_kind"],
        expected_verifier,
        expected_profile,
        references[0] if references[0] == references[1] else None,
        epochs[0] if epochs[0] == epochs[1] else None,
        document["uncertainty_kind"],
        *intervals,
        document["locks_qualified"],
        document["cadence_verified"],
        document["native_compatible"],
        tuple(hypotheses),
        expected_sha256,
        canonical(document),
    )


def classify_boundary(evidence):
    lo = hi = None
    if (
        evidence.evidence_kind == "optical"
        and evidence.reference_key is not None
        and evidence.emission_epoch_key is not None
        and evidence.uncertainty_kind == "bounded"
        and evidence.locks_qualified
        and evidence.left_interval is not None
        and evidence.right_interval is not None
    ):
        lo = evidence.right_interval[0] - evidence.left_interval[1]
        hi = evidence.right_interval[1] - evidence.left_interval[0]
        require(
            math.isfinite(lo) and math.isfinite(hi), "Endpoint subtraction overflow"
        )

    def unsupported(reason, minimum=None, maximum=None):
        return BoundaryDecision("unsupported", reason, lo, hi, minimum, maximum)

    if evidence.evidence_kind != "optical":
        return unsupported("no_optical_evidence")
    if not evidence.native_compatible:
        return unsupported("incompatible_native_evidence")
    if not evidence.reference_key or not evidence.emission_epoch_key:
        return unsupported("unknown_reference_or_epoch")
    if evidence.uncertainty_kind != "bounded":
        return unsupported("unknown_uncertainty")
    if not evidence.locks_qualified:
        return unsupported("unqualified_lock")
    if not evidence.cadence_verified:
        return unsupported("unverified_cadence")
    if lo is None:
        return unsupported("unresolved_gap")
    possible = [
        h
        for h in evidence.hypotheses
        if h.interval is None or max(lo, h.interval[0]) <= min(hi, h.interval[1])
    ]
    if len(possible) != 1:
        return unsupported("ambiguous_gap" if possible else "contradictory_evidence")
    hypothesis = possible[0]
    if hypothesis.interval is None or not (
        hypothesis.interval[0] <= lo <= hi <= hypothesis.interval[1]
    ):
        return unsupported("unresolved_gap")
    if hypothesis.kind == "contiguous":
        return BoundaryDecision("supported", "contiguous_optical", lo, hi, 0, 0)
    return unsupported(
        {
            "missing": "known_missing_sample",
            "overlap": "overlapping_samples",
            "cadence": "cadence_alternative",
        }[hypothesis.kind],
        hypothesis.missing_min,
        hypothesis.missing_max,
    )
