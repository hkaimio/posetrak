// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace posetrak {
struct BoundaryInterval {
    double lower, upper;
};
struct BoundaryHypothesis {
    std::string kind;
    std::optional<BoundaryInterval> interval;
    std::int64_t missing_min, missing_max;
};
struct BoundaryEvidence {
    std::string evidence_kind;
    std::optional<std::string> reference_key, emission_epoch_key;
    std::string uncertainty_kind;
    std::optional<BoundaryInterval> left_interval, right_interval;
    bool locks_qualified, cadence_verified, native_compatible;
    std::vector<BoundaryHypothesis> hypotheses;
};
struct BoundaryDecision {
    std::string status, reason_code;
    std::optional<double> delta_lower, delta_upper;
    std::optional<std::int64_t> missing_min, missing_max;
};

/// Compile producer-qualified bounds, never pixels or a guessed frame cadence.
inline BoundaryDecision classify_boundary(BoundaryEvidence const& e) {
    std::optional<double> lo, hi;
    if (e.evidence_kind == "optical" && e.reference_key && e.emission_epoch_key &&
        e.uncertainty_kind == "bounded" && e.locks_qualified && e.left_interval &&
        e.right_interval) {
        lo = e.right_interval->lower - e.left_interval->upper;
        hi = e.right_interval->upper - e.left_interval->lower;
        if (!std::isfinite(*lo) || !std::isfinite(*hi))
            throw std::invalid_argument("Endpoint subtraction overflow");
    }
    auto unsupported = [&](std::string reason, std::optional<std::int64_t> a = std::nullopt,
                           std::optional<std::int64_t> b = std::nullopt) {
        return BoundaryDecision{"unsupported", std::move(reason), lo, hi, a, b};
    };
    if (e.evidence_kind != "optical")
        return unsupported("no_optical_evidence");
    if (!e.native_compatible)
        return unsupported("incompatible_native_evidence");
    if (!e.reference_key || !e.emission_epoch_key)
        return unsupported("unknown_reference_or_epoch");
    if (e.uncertainty_kind != "bounded")
        return unsupported("unknown_uncertainty");
    if (!e.locks_qualified)
        return unsupported("unqualified_lock");
    if (!e.cadence_verified)
        return unsupported("unverified_cadence");
    if (!lo)
        return unsupported("unresolved_gap");
    std::vector<BoundaryHypothesis const*> possible;
    for (auto const& h : e.hypotheses)
        if (!h.interval || std::max(*lo, h.interval->lower) <= std::min(*hi, h.interval->upper))
            possible.push_back(&h);
    if (possible.size() != 1)
        return unsupported(possible.empty() ? "contradictory_evidence" : "ambiguous_gap");
    auto const& h = *possible.front();
    if (!h.interval || !(h.interval->lower <= *lo && *hi <= h.interval->upper))
        return unsupported("unresolved_gap");
    if (h.kind == "contiguous")
        return {"supported", "contiguous_optical", lo, hi, 0, 0};
    auto reason = h.kind == "missing"   ? "known_missing_sample"
                  : h.kind == "overlap" ? "overlapping_samples"
                                        : "cadence_alternative";
    return unsupported(reason, h.missing_min, h.missing_max);
}
}  // namespace posetrak
