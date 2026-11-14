// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <posetrak/core/chapter_boundary.hpp>
#include <posetrak/core/recording_index.hpp>
#include <posetrak/core/time_map.hpp>

#include <nlohmann/json.hpp>

#include <set>

namespace posetrak {
namespace boundary_wire {
using J = nlohmann::json;
inline void require(bool ok) {
    if (!ok)
        throw std::invalid_argument("Invalid chapter boundary evidence");
}
inline void fields(J const& value, std::set<std::string> const& expected) {
    require(value.is_object());
    std::set<std::string> actual;
    for (auto const& item : value.items())
        actual.insert(item.key());
    require(actual == expected);
}
inline std::int64_t integer(J const& v) {
    require(v.is_number_integer() &&
            (!v.is_number_unsigned() ||
             v.get<std::uint64_t>() <=
                 static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())));
    return v.get<std::int64_t>();
}
inline std::optional<BoundaryInterval> interval(J const& value) {
    if (value.is_null())
        return std::nullopt;
    require(value.is_array() && value.size() == 2 && value[0].is_number() && value[1].is_number());
    auto lo = value[0].get<double>(), hi = value[1].get<double>();
    require(std::isfinite(lo) && std::isfinite(hi) && lo <= hi);
    return BoundaryInterval{lo, hi};
}
inline std::optional<std::string> identity(J const& value) {
    if (value.is_null())
        return std::nullopt;
    require(value.is_string() && !value.get<std::string>().empty());
    auto text = value.get<std::string>();
    require(
        std::all_of(text.begin(), text.end(), [](unsigned char c) { return c >= 33 && c <= 126; }));
    return text;
}
inline bool flag(J const& value) {
    require(value.is_boolean());
    return value.get<bool>();
}
}  // namespace boundary_wire

/// Validate a producer wire envelope against an already verified native recording.
inline BoundaryEvidence boundary_from_wire(nlohmann::json const& wire, RecordingIndex const& index,
                                           std::map<std::string, std::string> const& source_hashes,
                                           std::string const& expected_digest,
                                           std::string const& profile,
                                           std::string const& verifier) {
    using namespace boundary_wire;
    fields(wire, {"schema", "recording_id", "index_space_id", "left_position", "right_position",
                  "evidence_kind", "verifier_version", "profile_version", "uncertainty_kind",
                  "left_endpoint", "right_endpoint", "locks_qualified", "cadence_verified",
                  "native_compatible", "hypotheses"});
    require(wire.at("schema") == "sync-device.chapter-boundary-evidence.v1" &&
            canonical_content_id(wire) == expected_digest && identity(J(profile)).has_value() &&
            identity(J(verifier)).has_value() && wire.at("profile_version") == profile &&
            wire.at("verifier_version") == verifier);
    auto owner = index.address(0);
    require(wire.at("recording_id") == owner.recording_id &&
            wire.at("index_space_id") == owner.index_space_id);
    auto left = integer(wire.at("left_position")), right = integer(wire.at("right_position"));
    auto segments = index.split_range(0, index.frame_count());
    require(left >= 0 && left < std::numeric_limits<std::int64_t>::max() && right == left + 1 &&
            static_cast<std::uint64_t>(right) < segments.size());
    auto kind = wire.at("evidence_kind").get<std::string>();
    auto uncertainty = wire.at("uncertainty_kind").get<std::string>();
    require((kind == "optical" || kind == "none") &&
            (uncertainty == "bounded" || uncertainty == "unknown"));
    std::vector<std::optional<BoundaryInterval>> intervals;
    std::vector<std::optional<std::string>> refs, epochs;
    for (auto const& name : {"left_endpoint", "right_endpoint"}) {
        auto const& endpoint = wire.at(name);
        fields(endpoint, {"source_video_id", "source_sha256", "ledger_id", "ordinal", "pts",
                          "time_base", "pts_segment", "image_sha256", "interval_s", "reference_key",
                          "emission_epoch_key"});
        auto global = std::string(name) == "left_endpoint"
                          ? segments[static_cast<std::size_t>(left)].global_end - 1
                          : segments[static_cast<std::size_t>(right)].global_first;
        auto native = index.locate(index.address(global));
        require(endpoint.at("source_video_id") == native.video_id &&
                endpoint.at("ledger_id") == native.ledger_id &&
                endpoint.at("source_sha256") == source_hashes.at(native.video_id) &&
                integer(endpoint.at("ordinal")) == native.local_ordinal &&
                integer(endpoint.at("pts")) == native.native.pts &&
                integer(endpoint.at("pts_segment")) == native.native.pts_segment);
        auto tb = std::to_string(native.native.time_base_num);
        if (native.native.time_base_den != 1)
            tb += "/" + std::to_string(native.native.time_base_den);
        require(endpoint.at("time_base") == tb);
        auto hash = endpoint.at("image_sha256").get<std::string>();
        require(hash.size() == 64 &&
                hash.find_first_not_of("0123456789abcdef") == std::string::npos);
        intervals.push_back(interval(endpoint.at("interval_s")));
        refs.push_back(identity(endpoint.at("reference_key")));
        epochs.push_back(identity(endpoint.at("emission_epoch_key")));
    }
    BoundaryEvidence evidence{kind,
                              refs[0] == refs[1] ? refs[0] : std::nullopt,
                              epochs[0] == epochs[1] ? epochs[0] : std::nullopt,
                              uncertainty,
                              intervals[0],
                              intervals[1],
                              flag(wire.at("locks_qualified")),
                              flag(wire.at("cadence_verified")),
                              flag(wire.at("native_compatible")),
                              {}};
    auto const& items = wire.at("hypotheses");
    require(items.is_array());
    std::set<std::string> kinds;
    for (auto const& item : items) {
        fields(item, {"kind", "interval_s", "missing_min", "missing_max"});
        auto k = item.at("kind").get<std::string>();
        require(k == "contiguous" || k == "missing" || k == "overlap" || k == "cadence");
        auto a = integer(item.at("missing_min")), b = integer(item.at("missing_max"));
        require(a >= 0 && a <= b && (k == "missing" ? a == 1 : a == 0 && b == 0) &&
                kinds.insert(k).second);
        auto span = interval(item.at("interval_s"));
        require(!span || (k != "contiguous" && k != "missing") || span->lower > 0);
        evidence.hypotheses.push_back({k, span, a, b});
    }
    require(kinds.contains("contiguous") && kinds.contains("missing") && kinds.contains("overlap"));
    return evidence;
}
}  // namespace posetrak
