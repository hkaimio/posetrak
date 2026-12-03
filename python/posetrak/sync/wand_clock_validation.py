# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Pure validation of versioned, producer-computed rejected-frame fit evidence."""

import math
import numpy as np
from .from_analysis import fingerprint
from .from_wand_analysis import numeric_fingerprint, validate_wand_bundle

SCHEMA = "posetrak.wand-clock-validation.v1"
METHOD = "drop-original-contradictory-training-frames-v1"
NEIGHBORHOOD_METHOD = "drop-contradiction-neighborhood-training-frames-v1"


def binding(candidate, request, result, sources, indexes, evidence):
    return dict(
        candidate_sha256=fingerprint(candidate),
        request_sha256=fingerprint(request),
        result_sha256=fingerprint(result),
        sources_sha256=fingerprint(sources),
        indexes_sha256=numeric_fingerprint(indexes),
        evidence_sha256=numeric_fingerprint(evidence),
    )


def _validate_clock_validation(
    candidate, request, result, sources, indexes, evidence, validation
):
    if validation is None:
        return None
    m = validation["manifest"]
    if m.get("schema") != SCHEMA or m.get("method") not in (
        METHOD,
        NEIGHBORHOOD_METHOD,
    ):
        raise ValueError("Unsupported clock-validation evidence version/method")
    if m["binding"] != binding(candidate, request, result, sources, indexes, evidence):
        raise ValueError(
            "Clock validation does not bind this immutable candidate/evidence"
        )
    if m["trace_file_sha256"] != validation["trace_file_sha256"]:
        raise ValueError("Clock validation trace identity mismatch")
    alternate = m["refit_result"]
    alt_evidence = validation["evidence"]
    # The unchanged compiler validates the diagnostic refit, never selects its map.
    validate_wand_bundle(
        request, alternate, sources=sources, indexes=indexes, evidence=alt_evidence
    )
    if {k: v for k, v in alternate.items() if k != "videos"} != {
        k: v for k, v in result.items() if k != "videos"
    }:
        raise ValueError("Clock validation changed analysis identity")
    records = {}
    for v, av in zip(result["videos"], alternate["videos"]):
        vid = v["video_id"]
        if {k: x for k, x in v.items() if k not in ("domains", "status")} != {
            k: x for k, x in av.items() if k not in ("domains", "status")
        }:
            raise ValueError("Clock validation changed native source/window roles")
        for d, ad in zip(v["domains"], av["domains"]):
            dom = d["pts_segment"]
            prefix = f"domain{dom}_"
            old, new = evidence[vid], alt_evidence[vid]
            if prefix + "ordinals" not in old:
                continue
            for key in ("ordinals", "domains", "times", "training"):
                if not np.array_equal(old[prefix + key], new[prefix + key]):
                    raise ValueError(
                        "Clock validation changed frame addresses or held-out roles"
                    )
            drop = fitting_exclusions(old, prefix, m["method"])
            entry = m["domains"][vid][str(dom)]
            if (
                entry["excluded_training_ordinals"]
                != old[prefix + "ordinals"][drop].tolist()
            ):
                raise ValueError("Clock validation exclusion mask mismatch")
            if (
                new[prefix + "shape_accepted"][drop].any()
                or new[prefix + "reliable"][drop].any()
            ):
                raise ValueError("Rejected fitting frames were retained by refit")
            reasons = []
            delta = None
            envelope = None
            if ad["status"] != "fine_decoded" or ad["clock"] is None:
                reasons.append(
                    "insufficient_calibration"
                    if ad["status"] == "not_found"
                    else "unresolved_recalibration"
                )
            alternative_clock = ad.get("clock") or ad.get("candidate_clock")
            if d["clock"] is not None and alternative_clock is not None:
                a, b = d["clock"], alternative_clock
                ix = indexes[vid]
                take = ix["domains"] == dom
                t = (
                    ix["pts"][take]
                    * ix["time_base_numerators"][take]
                    / ix["time_base_denominators"][take]
                )
                changes = (
                    t[[0, -1]] * (b["rate"] - a["rate"]) * 1000
                    + (b["offset_s"] - a["offset_s"]) * 1000
                )
                delta = float(abs(changes).max())
                envelope = (
                    delta
                    + abs(b["response"]["readout_ms"] - a["response"]["readout_ms"]) / 2
                )
                # Same 1 ms observed tier; this is a stability check, not a physical bound.
                if envelope > 1.0 + 1e-9:
                    reasons.append("unstable_recalibration")
            clean = (
                old[prefix + "training"]
                & (old[prefix + "support_code"] == 1)
                & (new[prefix + "support_code"] == 1)
            )
            tt = old[prefix + "times"][clean]
            if len(tt) < 30 or np.ptp(tt) < 3:
                reasons.append("insufficient_clean_fitting_support")
            roles = set()
            unlocked = []
            locked = []
            for ci, c in enumerate(entry["coarse_checks"]):
                windows = [
                    w
                    for w in v["windows"]
                    if w["pts_segment"] == dom
                    and w["start_s"] == c["start_s"]
                    and w["end_s"] == c["end_s"]
                    and w["role"] == c["role"]
                ]
                if len(windows) != 1 or c["bank"] not in [
                    x["bank"] for x in (d.get("clock") or {}).get("contributors", [])
                ]:
                    raise ValueError("Coarse validation window/contributor mismatch")
                ords = np.asarray(c["ordinals"])
                allowed = old[prefix + "ordinals"][
                    (old[prefix + "times"] >= c["start_s"])
                    & (old[prefix + "times"] < c["end_s"])
                ]
                if (
                    len(ords) < 30
                    or len(set(ords.tolist())) != len(ords)
                    or not np.isin(ords, allowed).all()
                ):
                    raise ValueError("Invalid independent coarse sample addresses")
                ac = c["acquisition"]
                if ac.get("locked") is not True:
                    unlocked.append(
                        dict(
                            bank=c["bank"],
                            start_s=c["start_s"],
                            end_s=c["end_s"],
                            role=c["role"],
                            reason=ac.get("reason", "unqualified"),
                        )
                    )
                    continue
                rate, offset = ac.get("camera_rate"), ac.get("camera_offset_ms")
                if (
                    not all(
                        type(x) in (int, float) and math.isfinite(x)
                        for x in (rate, offset)
                    )
                    or rate <= 0
                    or not (24 <= ac.get("used_symbols", 0) <= len(ords))
                    or not (0.9 <= ac.get("agreement", 0) <= 1.0 + 1e-9)
                    or not (0.1 <= ac.get("margin", 0) <= 1.0 + 1e-9)
                ):
                    raise ValueError("Invalid confident independent coarse acquisition")
                clock = d["clock"]
                diff = offset - (
                    c["start_s"] * clock["rate"] * 1000 + clock["offset_s"] * 1000
                )
                # Existing full-code bank-join criterion, with no modulo-12 folding.
                if (
                    max(
                        abs(diff),
                        abs(
                            diff
                            + (c["end_s"] - c["start_s"])
                            * (rate - clock["rate"])
                            * 1000
                        ),
                    )
                    > 8.0 + 1e-9
                ):
                    reasons.append("independent_epoch_contradiction")
                roles.add(c["role"])
                locked.append(
                    dict(
                        bank=c["bank"],
                        start_s=c["start_s"],
                        role=c["role"],
                        offset_delta_ms=diff,
                    )
                )
            if roles != {"train", "validation"}:
                reasons.append("missing_independent_coarse_train_or_holdout")
            records[(vid, dom)] = dict(
                reasons=sorted(set(reasons)),
                max_reference_change_ms=delta,
                full_row_change_envelope_ms=envelope,
                clean_fitting_frames=len(tt),
                locked_coarse_checks=locked,
                unqualified_coarse_checks=unlocked,
                excluded_training_ordinals=entry["excluded_training_ordinals"],
            )
    return dict(
        records=records,
        id=fingerprint(
            dict(manifest=m, evidence_sha256=numeric_fingerprint(alt_evidence))
        ),
    )


def validate_clock_validation(*args, **kwargs):
    try:
        return _validate_clock_validation(*args, **kwargs)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError(
            "Malformed clock-validation evidence: " + str(error)
        ) from error


def fitting_exclusions(values, prefix, method):
    training = values[prefix + "training"]
    drop = training & (values[prefix + "support_code"] == 2)
    if method == METHOD:
        return drop
    if method != NEIGHBORHOOD_METHOD:
        raise ValueError("Unknown fixed exclusion method")
    times = values[prefix + "times"]
    seeds = times[drop]
    if not len(seeds):
        return drop
    upper = np.searchsorted(seeds, times).clip(0, len(seeds) - 1)
    lower = (upper - 1).clip(0, len(seeds) - 1)
    return training & (
        np.minimum(abs(times - seeds[upper]), abs(times - seeds[lower])) <= 0.25
    )
