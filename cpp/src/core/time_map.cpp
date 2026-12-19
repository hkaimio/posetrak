// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/core/time_map.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace posetrak {
namespace {
using J = nlohmann::json;
std::string python_float(double value) {
    char buffer[64];
    auto converted =
        std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific);
    if (converted.ec != std::errc{})
        throw std::invalid_argument("Invalid canonical float");
    std::string text(buffer, converted.ptr);
    auto exponent_at = text.find('e');
    auto exponent = std::stoi(text.substr(exponent_at + 1));
    bool negative = text.front() == '-';
    auto digits = text.substr(negative ? 1 : 0, exponent_at - (negative ? 1 : 0));
    digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
    std::string result = negative ? "-" : "";
    // Python's shortest round-trip spelling switches to scientific notation
    // outside [-4,16), independently of the JSON library's formatting threshold.
    if (exponent >= -4 && exponent < 16) {
        auto position = exponent + 1;
        if (position <= 0)
            return result + "0." + std::string(-position, '0') + digits;
        if (static_cast<std::size_t>(position) >= digits.size())
            return result + digits + std::string(position - digits.size(), '0') + ".0";
        return result + digits.substr(0, position) + "." + digits.substr(position);
    }
    result += digits.front();
    if (digits.size() > 1)
        result += "." + digits.substr(1);
    result += exponent < 0 ? "e-" : "e+";
    auto power = std::to_string(std::abs(exponent));
    if (power.size() < 2)
        result += '0';
    return result + power;
}
std::string canonical_json(J const& value) {
    auto encoded = value.dump(-1, ' ', true);
    std::string result;
    result.reserve(encoded.size());
    bool quoted = false, escaped = false;
    for (std::size_t i = 0; i < encoded.size();) {
        unsigned char byte = encoded[i];
        if (!quoted && (byte == '-' || (byte >= '0' && byte <= '9'))) {
            auto end = i + 1;
            while (end < encoded.size() &&
                   (std::isdigit(static_cast<unsigned char>(encoded[end])) || encoded[end] == '.' ||
                    encoded[end] == 'e' || encoded[end] == 'E' || encoded[end] == '+' ||
                    encoded[end] == '-'))
                ++end;
            std::string_view number(encoded.data() + i, end - i);
            if (number.find_first_of(".eE") != std::string_view::npos) {
                double parsed;
                auto conversion =
                    std::from_chars(number.data(), number.data() + number.size(), parsed);
                if (conversion.ec != std::errc{} || conversion.ptr != number.data() + number.size())
                    throw std::invalid_argument("Invalid canonical float");
                result += python_float(parsed);
            } else {
                // Native ordinals/PTS stay exact integers, never pass through double.
                result.append(number);
            }
            i = end;
            continue;
        }
        if (byte == 0x7f)
            result += "\\u007f";
        else
            result += static_cast<char>(byte);
        if (quoted) {
            if (escaped)
                escaped = false;
            else if (byte == '\\')
                escaped = true;
            else if (byte == '"')
                quoted = false;
        } else if (byte == '"')
            quoted = true;
        ++i;
    }
    return result;
}

// Portable SHA-256 for canonical ledger/translation content identities.
std::string content_id(J const& value) {
    static constexpr uint32_t k[] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    auto text = canonical_json(value);
    std::vector<uint8_t> bytes(text.begin(), text.end());
    uint64_t bits = static_cast<uint64_t>(bytes.size()) * 8;
    bytes.push_back(0x80);
    while (bytes.size() % 64 != 56)
        bytes.push_back(0);
    for (int i = 7; i >= 0; --i)
        bytes.push_back(static_cast<uint8_t>(bits >> (i * 8)));
    std::array<uint32_t, 8> h{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    for (size_t block = 0; block < bytes.size(); block += 64) {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 4; ++j)
                w[i] = (w[i] << 8) | bytes[block + i * 4 + j];
        for (int i = 16; i < 64; ++i) {
            auto x = w[i - 15], y = w[i - 2];
            w[i] = w[i - 16] + (std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3)) + w[i - 7] +
                   (std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10));
        }
        auto [a, b, c, d, e, f, g, z] = h;
        for (int i = 0; i < 64; ++i) {
            uint32_t t1 = z + (std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25)) +
                          ((e & f) ^ (~e & g)) + k[i] + w[i];
            uint32_t t2 = (std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22)) +
                          ((a & b) ^ (a & c) ^ (b & c));
            z = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        std::array<uint32_t, 8> working{a, b, c, d, e, f, g, z};
        for (int i = 0; i < 8; ++i)
            h[i] += working[i];
    }
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (auto x : h)
        out << std::setw(8) << x;
    return out.str();
}
void require(bool ok, char const* message) {
    if (!ok)
        throw SyncLoadError(message);
}
bool finite(J const& v) {
    return v.is_number() && std::isfinite(v.get<double>());
}
std::pair<int64_t, int64_t> native_fraction(int64_t pts, std::string const& tb) {
    auto slash = tb.find('/');
    auto integer = [](std::string const& text) {
        size_t end = 0;
        auto value = std::stoll(text, &end);
        require(end == text.size(), "Native time base requires an integer ratio");
        return value;
    };
    int64_t n = integer(tb.substr(0, slash)),
            d = slash == std::string::npos ? 1 : integer(tb.substr(slash + 1));
    require(n > 0 && d > 0, "Invalid native time base");
    require(pts != std::numeric_limits<int64_t>::min(),
            "PTS outside supported exact integer range");
    auto factor = std::gcd(pts, d);
    pts /= factor;
    d /= factor;
    factor = std::gcd(n, d);
    n /= factor;
    d /= factor;
    require(pts == 0 || std::abs(pts) <= std::numeric_limits<int64_t>::max() / n,
            "PTS ratio outside supported exact integer range");
    return {pts * n, d};
}
std::pair<int64_t, int64_t> native_fraction(J const& r) {
    require(r.at("pts").is_number_integer(), "Native PTS must be an integer");
    require(!r.at("pts").is_number_unsigned() ||
                r.at("pts").get<std::uint64_t>() <=
                    static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()),
            "Native PTS outside signed integer range");
    return native_fraction(r.at("pts").get<int64_t>(), r.at("time_base").get<std::string>());
}
double seconds(J const& r) {
    auto [n, d] = native_fraction(r);
    return static_cast<double>(n) / static_cast<double>(d);
}
J result(bool usable, std::string const& reason) {
    return {{"usable", usable},
            {"reason", reason},
            {"frame_address", nullptr},
            {"time_s", nullptr},
            {"candidate_time_s", nullptr},
            {"integration_interval_s", nullptr},
            {"reference_kind", nullptr},
            {"reference_location", nullptr},
            {"reference_approximation", false},
            {"evidence", "none"},
            {"support_kind", nullptr},
            {"calibration_status", "unknown"},
            {"model_id", nullptr},
            {"reference_id", nullptr},
            {"policy_id", nullptr},
            {"nearest_anchor_distance_s", nullptr},
            {"bracketing_gap_s", nullptr},
            {"tested_distance_limit_s", nullptr},
            {"tested_bracketing_gap_limit_s", nullptr},
            {"uncertainty", nullptr},
            {"selection_offset_s", nullptr}};
}
J policy_for(J const& base, J const& extra) {
    J p = base;
    p.update(extra);
    J overrides = J::object();
    std::set<std::string> allowed{"id", "allow_reference_approximation",
                                  "require_integration_interval"};
    for (auto const& item : p.items())
        require(allowed.count(item.key()) != 0, "Unsupported policy option");
    require(p.at("id").is_string() && !p.at("id").get<std::string>().empty(),
            "Policy identity required");
    for (auto key : {"allow_reference_approximation", "require_integration_interval"}) {
        require(!p.contains(key) || p[key].is_boolean(), "Policy flags must be booleans");
        if (extra.contains(key) && base.value(key, J()) != p[key])
            overrides[key] = p[key];
    }
    if (!overrides.empty() && !extra.contains("id"))
        p["id"] =
            base.at("id").get<std::string>() + ":query-" + content_id(overrides).substr(0, 16);
    return p;
}
J const& model_for(J const& video, J const& id) {
    for (auto const& model : video.at("models"))
        if (model.at("id") == id)
            return model;
    throw std::invalid_argument("Missing clock model");
}
// Wire parsing/serialization helpers. None are called by typed measurement queries.
template <class T>
std::optional<T> optional_field(J const& value, char const* key) {
    if (!value.contains(key) || value[key].is_null())
        return std::nullopt;
    return value[key].get<T>();
}
NativeFrame parse_native_frame(J const& r) {
    auto [n, d] = native_fraction(r);
    return {r.at("ordinal").get<std::uint64_t>(),
            r.at("pts").get<std::int64_t>(),
            r.at("time_base").get<std::string>(),
            r.at("pts_segment").get<int>(),
            static_cast<double>(n) / static_cast<double>(d),
            n,
            d};
}
TimingPolicy parse_policy(J const& p) {
    return TimingPolicy({p.at("id").get<std::string>(),
                         p.value("allow_reference_approximation", false),
                         p.value("require_integration_interval", false), p.dump()});
}
J epoch_field(J const& object, char const* key, J fallback = nullptr) {
    return object.is_object() && object.contains(key) ? object.at(key) : fallback;
}
EpochIdentity epoch_identity(J const& value) {
    if (value.is_null())
        return std::monostate{};
    if (value.is_string())
        return value.get<std::string>();
    if (value.is_boolean())
        return value.get<bool>();
    require(finite(value), "Epoch identities must be finite scalar values");
    return value.get<double>();
}
EmissionEpoch parse_epoch(J const& model, J const& reference, J const& provenance) {
    auto shift = epoch_field(model, "epoch_shift_s", epoch_field(provenance, "epoch_shift_s", 0.));
    require(finite(shift), "Epoch shift must be finite seconds");
    return {
        epoch_identity(epoch_field(model, "emission_group_id",
                                   epoch_field(reference, "emission_group_id",
                                               epoch_field(provenance, "emission_group_id")))),
        epoch_identity(epoch_field(
            model, "run_id", epoch_field(reference, "run_id", epoch_field(provenance, "run_id")))),
        shift.get<double>(),
        epoch_identity(epoch_field(reference, "epoch_id", epoch_field(provenance, "epoch_id")))};
}
ClockModel parse_clock_model(J const& model, J const& provenance) {
    auto const& ref = model.at("reference");
    TimeReferenceData reference{ref.at("id").get<std::string>(), ref.at("kind").get<std::string>(),
                                optional_field<std::array<double, 2>>(ref, "location"),
                                ref.value("calibration_status", "unknown"), ref.dump()};
    reference.epoch = parse_epoch(model, ref, provenance);
    auto u = model.value("uncertainty", J::object());
    require(u.is_object(), "Uncertainty must be an object");
    TimingUncertaintyData uncertainty;
    uncertainty.covariance = optional_field<std::array<std::array<double, 2>, 2>>(u, "covariance");
    uncertainty.reference_pts_s = optional_field<double>(u, "reference_pts_s");
    uncertainty.systematic_status = u.value("systematic_status", "unknown");
    uncertainty.wire_json = u.dump();
    std::optional<ReadoutCalibration> calibration;
    if (model.contains("temporal_calibration") && !model["temporal_calibration"].is_null()) {
        auto const& c = model["temporal_calibration"];
        calibration =
            ReadoutCalibration{c.at("id").get<std::string>(),
                               c.at("status").get<std::string>(),
                               optional_field<std::string>(c, "mode_id"),
                               optional_field<std::string>(c, "transform_id"),
                               c.at("row_s_per_pixel").get<double>(),
                               c.at("column_s_per_pixel").get<double>(),
                               c.value("integration_center_verified", false),
                               c.value("exposure_verified", false),
                               optional_field<double>(c, "reference_to_integration_center_s"),
                               optional_field<double>(c, "exposure_duration_s")};
    }
    return ClockModel({model.at("id").get<std::string>(), model.at("pts_segment").get<int>(),
                       model.at("rate").get<double>(), model.at("offset_s").get<double>(),
                       source_kind(model.at("source_kind").get<std::string>()),
                       TimeReference(std::move(reference)),
                       TimingUncertainty(std::move(uncertainty)), std::move(calibration),
                       model.dump()});
}
SupportInterval parse_interval(J const& value) {
    std::vector<double> anchors = value.value("anchor_pts_s", std::vector<double>{});
    return SupportInterval(
        {value.at("first_frame").get<int>(), value.at("end_frame").get<int>(),
         optional_field<std::string>(value, "model_id"),
         support_kind(value.at("support_kind").get<std::string>()), value.value("evidence", "none"),
         TimingReason(value.value("reason", "ok")), std::move(anchors),
         optional_field<double>(value, "tested_distance_limit_s"),
         optional_field<double>(value, "tested_bracketing_gap_limit_s"), value.dump()});
}
IndexSpace parse_index_space(J const& value) {
    IndexSpaceData data{value.at("id").get<std::string>(),
                        value.at("source_sha256").get<std::string>(),
                        value.at("decoder").get<std::string>(),
                        {}};
    for (auto const& r : value.at("rows"))
        data.rows.push_back({parse_native_frame(r), r.at("canonical_ordinal").get<int>()});
    return IndexSpace(std::move(data));
}
ClockModelData const& typed_model(VideoTiming const& video, std::string const& id) {
    for (auto const& model : video.models)
        if (model.value().id == id)
            return model.value();
    throw SyncLoadError("Missing clock model");
}
TimeEstimate typed_reject(TimeEstimateData data, std::string const& reason) {
    data.usable = false;
    data.reason = TimingReason(reason);
    data.candidate_time_s = data.time_s;
    data.time_s.reset();
    data.support_kind.reset();
    return TimeEstimate(std::move(data));
}
FrameAddress parse_address(J const& a) {
    auto ordinal = a.at("ordinal").is_number_integer() ? a.at("ordinal").get<std::int64_t>() : -1;
    return FrameAddress(
        {a.at("video_id").get<std::string>(), ordinal, a.at("index_space_id").get<std::string>(),
         optional_field<std::int64_t>(a, "pts"), optional_field<std::string>(a, "time_base"),
         optional_field<int>(a, "pts_segment")});
}
ImageLocation parse_location(J const& loc) {
    return ImageLocation({loc.at("u").get<double>(), loc.at("v").get<double>(),
                          loc.value("coordinate_domain", "native-distorted-pixels"),
                          loc.value("transform_id", "native-v1"),
                          optional_field<std::array<double, 4>>(loc, "footprint")});
}
J frame_wire(NativeFrame const& r) {
    return {{"ordinal", r.ordinal},
            {"pts", r.pts},
            {"time_base", r.time_base},
            {"pts_segment", r.pts_segment}};
}
J ledger_wire(FrameLedger const& value) {
    auto const& ledger = value.value();
    auto frames = J::array(), translations = J::array();
    for (auto const& r : ledger.frames)
        frames.push_back(frame_wire(r));
    for (auto const& item : ledger.translations) {
        auto const& t = item.value();
        auto rows = J::array();
        for (auto const& row : t.rows) {
            auto r = frame_wire(row.native);
            r["canonical_ordinal"] = row.canonical_ordinal;
            rows.push_back(std::move(r));
        }
        translations.push_back({{"id", t.id},
                                {"source_sha256", t.source_sha256},
                                {"decoder", t.decoder},
                                {"rows", std::move(rows)}});
    }
    return {{"id", ledger.id},
            {"source_sha256", ledger.source_sha256},
            {"decoder", ledger.decoder},
            {"stream_index", ledger.stream_index},
            {"transform_id", ledger.transform_id},
            {"frames", std::move(frames)},
            {"translations", std::move(translations)}};
}
template <class T>
J optional_wire(std::optional<T> const& value) {
    return value ? J(*value) : J();
}

}  // namespace

std::string canonical_content_id(nlohmann::json const& value) {
    return content_id(value);
}

std::string frame_ledger_bytes(nlohmann::json const& ledger) {
    auto identity = ledger;
    identity.erase("id");
    identity["translations"] = J::array();
    return canonical_json(identity);
}
std::string frame_ledger_id(nlohmann::json const& ledger) {
    auto identity = ledger;
    identity.erase("id");
    identity["translations"] = J::array();
    return content_id(identity);
}

TimeMap::TimeMap(J document, std::string config_id) try
    : config_id_(std::move(config_id)), worker_id_(std::this_thread::get_id()) {
    auto const& document_ = document;
    std::vector<VideoTiming> typed_videos;
    require(document_.at("schema") == "posetrak.time-map.v2", "Unsupported time-map schema");
    std::set<std::string> capabilities{"frame-ledger-v1", "support-intervals-v2",
                                       "spatial-reference-v1"};
    for (auto const& c : document_.value("required_capabilities", J::array()))
        require(capabilities.count(c.get<std::string>()) != 0, "Unsupported time-map capability");
    require(!document_.at("policy").at("id").get<std::string>().empty(),
            "Policy identity required");
    policy_for(document_.at("policy"), J::object());
    require(!document_.at("videos").empty(), "Time map requires videos");
    for (auto const& video_item : document_.at("videos").items()) {
        auto const& video = video_item.value();
        auto const& ledger = video.at("ledger");
        require(!ledger.at("source_sha256").get<std::string>().empty() &&
                    ledger.at("source_sha256") == video.at("source_sha256") &&
                    !ledger.at("id").get<std::string>().empty(),
                "Ledger source/identity mismatch");
        require(ledger.at("decoder").is_string() &&
                    !ledger.at("decoder").get<std::string>().empty() &&
                    ledger.at("stream_index").is_number_integer() &&
                    ledger.at("stream_index").get<int>() >= 0 &&
                    ledger.at("transform_id").is_string() &&
                    !ledger.at("transform_id").get<std::string>().empty(),
                "Ledger decoder/stream/transform provenance required");
        require(frame_ledger_id(ledger) == ledger.at("id").get<std::string>(),
                "Canonical ledger identity mismatch");
        if (video.contains("coordinate_transforms"))
            for (auto const& t : video["coordinate_transforms"]) {
                auto const& m = t.at("matrix");
                require(!t.at("from_domain").get<std::string>().empty() && m.size() == 2,
                        "Invalid coordinate transform");
                for (auto const& row : m) {
                    require(row.size() == 3, "Invalid coordinate transform shape");
                    for (auto const& x : row)
                        require(finite(x), "Nonfinite coordinate transform");
                }
            }
        FrameLedgerData typed_ledger{ledger.at("id").get<std::string>(),
                                     ledger.at("source_sha256").get<std::string>(),
                                     ledger.at("decoder").get<std::string>(),
                                     ledger.at("stream_index").get<int>(),
                                     ledger.at("transform_id").get<std::string>(),
                                     {},
                                     {}};
        auto const& frames = ledger.at("frames");
        typed_ledger.frames.reserve(frames.size());
        require(frames.size() >= 2 &&
                    frames.size() <= static_cast<size_t>(std::numeric_limits<int>::max()),
                "Ledger frame count outside supported range");
        int domain = -1;
        double previous = 0;
        for (size_t i = 0; i < frames.size(); ++i) {
            auto const& r = frames[i];
            require(r.at("ordinal").is_number_integer() && r.at("ordinal") == i &&
                        r.at("pts").is_number_integer() && r.at("pts_segment").is_number_integer(),
                    "Invalid frame address");
            require(r.at("pts_segment").get<std::uint64_t>() <=
                        static_cast<std::uint64_t>(std::numeric_limits<int>::max()),
                    "Invalid native PTS domain");
            auto d = r.at("pts_segment").get<int>();
            auto typed_row = parse_native_frame(r);
            double s = typed_row.seconds;
            if (d != domain) {
                require(d == domain + 1, "Invalid PTS-domain sequence");
                domain = d;
            } else
                require(s > previous, "Non-increasing PTS inside a domain");
            previous = s;
            typed_ledger.frames.push_back(std::move(typed_row));
        }
        for (auto const& translation : ledger.value("translations", J::array())) {
            auto identity = translation;
            identity.erase("id");
            require(content_id(identity) == translation.at("id").get<std::string>(),
                    "Frame translation identity mismatch");
            require(translation.at("source_sha256") == ledger.at("source_sha256"),
                    "Translation source mismatch");
            int previous_ordinal = -1;
            for (size_t i = 0; i < translation.at("rows").size(); ++i) {
                auto const& r = translation.at("rows")[i];
                int ordinal = r.at("canonical_ordinal");
                require(r.at("ordinal") == i && ordinal > previous_ordinal &&
                            ordinal < static_cast<int>(frames.size()),
                        "Invalid translation ordering");
                auto const& canonical = frames[ordinal];
                require(r.at("pts_segment") == canonical.at("pts_segment") &&
                            native_fraction(r) == native_fraction(canonical),
                        "Unverified frame translation");
                previous_ordinal = ordinal;
            }
        }
        for (auto const& t : ledger.value("translations", J::array()))
            typed_ledger.translations.push_back(parse_index_space(t));
        std::vector<ClockModel> typed_models;
        std::set<std::string> ids;
        for (auto const& model : video.at("models")) {
            require(!model.at("id").get<std::string>().empty() &&
                        model.at("pts_segment").is_number_integer() &&
                        model.at("pts_segment").get<int>() >= 0,
                    "Model identity/domain required");
            require(ids.insert(model.at("id").get<std::string>()).second &&
                        finite(model.at("rate")) && model.at("rate").get<double>() > 0 &&
                        finite(model.at("offset_s")),
                    "Invalid affine model");
            std::set<std::string> sources{"optical", "manual", "audio", "external-clock", "legacy"};
            require(sources.count(model.at("source_kind").get<std::string>()) != 0 &&
                        !model.at("reference").at("id").get<std::string>().empty(),
                    "Model source/reference required");
            auto const& reference = model.at("reference");
            require(!reference.at("kind").get<std::string>().empty(),
                    "Temporal reference convention required");
            if (reference.contains("location") && !reference["location"].is_null())
                require(reference["location"].size() == 2 && finite(reference["location"][0]) &&
                            finite(reference["location"][1]),
                        "Invalid reference location");
            if (model.contains("temporal_calibration") &&
                !model["temporal_calibration"].is_null()) {
                auto const& c = model["temporal_calibration"];
                require(!c.at("id").get<std::string>().empty() && c.at("status") == "calibrated" &&
                            finite(c.at("row_s_per_pixel")) && finite(c.at("column_s_per_pixel")),
                        "Invalid readout calibration");
                if (c.value("integration_center_verified", false))
                    require(finite(c.at("reference_to_integration_center_s")),
                            "Integration reference correction required");
                if (c.value("exposure_verified", false))
                    require(finite(c.at("exposure_duration_s")) &&
                                c.at("exposure_duration_s").get<double>() > 0,
                            "Invalid exposure duration");
            }

            auto u = model.value("uncertainty", J::object());
            if (u.contains("covariance") && !u["covariance"].is_null()) {
                auto const& c = u["covariance"];
                require(u.at("parameter_order") == J({"rate", "time_at_reference_s"}) &&
                            u.at("parameter_units") == J({"s/s", "s"}) &&
                            finite(u.at("reference_pts_s")),
                        "Invalid covariance convention");
                require(c.size() == 2 && c[0].size() == 2 && c[1].size() == 2,
                        "Invalid covariance shape");
                for (auto const& row : c)
                    for (auto const& x : row)
                        require(finite(x), "Invalid covariance value");
                double a = c[0][0], b = c[0][1], d = c[1][1];
                require(a >= 0 && d >= 0 && c[0][1] == c[1][0] && a * d >= b * b,
                        "Invalid covariance");
            }
            typed_models.push_back(parse_clock_model(model, epoch_field(document, "provenance")));
        }
        std::vector<SupportInterval> typed_intervals;
        int end = 0;
        for (auto const& interval : video.at("intervals")) {
            auto const& first_field = interval.at("first_frame");
            auto const& stop_field = interval.at("end_frame");
            require(first_field.is_number_integer() && stop_field.is_number_integer() &&
                        first_field.get<double>() >= 0 && stop_field.get<double>() >= 0 &&
                        first_field.get<double>() <= static_cast<double>(frames.size()) &&
                        stop_field.get<double>() <= static_cast<double>(frames.size()),
                    "Overlapping/invalid support interval");
            int first = first_field, stop = stop_field;
            require(end <= first && first < stop && stop <= static_cast<int>(frames.size()),
                    "Overlapping/invalid support interval");
            end = stop;
            auto support = support_kind(interval.at("support_kind").get<std::string>());
            auto evidence = interval.value("evidence", std::string("none"));
            if (evidence == "conflicting" ||
                ((evidence == "optical_coarse") != (support == SupportKind::Coarse)))
                require(support == SupportKind::Unqualified,
                        "Contradictory or coarse evidence cannot claim qualified support");
            require(interval.contains("model_id") && interval["model_id"].is_string() &&
                        !interval["model_id"].get<std::string>().empty(),
                    "A candidate-time interval requires a clock model");
            auto const& model = model_for(video, interval["model_id"]);
            std::optional<double> previous_mapped;
            for (int i = first; i < stop; ++i) {
                auto const& row = typed_ledger.frames[i];
                require(row.pts_segment == model.at("pts_segment"),
                        "Clock interval crosses PTS domains");
                double mapped = model.at("rate").get<double>() * row.seconds +
                                model.at("offset_s").get<double>();
                if (!std::isfinite(mapped) || (previous_mapped && mapped <= *previous_mapped))
                    throw SyncLoadError("Nonmonotonic mapped frame times: precision loss",
                                        "numeric_precision",
                                        "$.videos." + video_item.key() + ".models." +
                                            model.at("id").get<std::string>());
                previous_mapped = mapped;
            }
            std::vector<double> anchors = interval.value("anchor_pts_s", std::vector<double>{});
            require(std::all_of(anchors.begin(), anchors.end(),
                                [](double x) { return std::isfinite(x); }),
                    "Invalid support anchor times");
            require(std::adjacent_find(anchors.begin(), anchors.end(),
                                       [](double left, double right) { return left >= right; }) ==
                        anchors.end(),
                    "Support anchors must be strictly increasing");
            auto distance_limit = optional_field<double>(interval, "tested_distance_limit_s");
            auto gap_limit = optional_field<double>(interval, "tested_bracketing_gap_limit_s");
            require(!distance_limit || (*distance_limit >= 0 && std::isfinite(*distance_limit)),
                    "Invalid tested distance limit");
            require(!gap_limit || (*gap_limit >= 0 && std::isfinite(*gap_limit)),
                    "Invalid tested bracketing-gap limit");
            if (support == SupportKind::Predicted) {
                require(!anchors.empty() && distance_limit,
                        "Predicted intervals require tested anchors and a distance limit");
                bool has_bracketed_query = false;
                for (int i = first; i < stop && !has_bracketed_query; ++i) {
                    auto const pts = typed_ledger.frames[i].seconds;
                    auto const high = std::lower_bound(anchors.begin(), anchors.end(), pts);
                    has_bracketed_query =
                        high != anchors.begin() && high != anchors.end() && *high != pts;
                }
                if (has_bracketed_query)
                    require(gap_limit.has_value(),
                            "Bracketed predictions require a tested gap limit");
            }
            if (support == SupportKind::Unqualified)
                require(interval.contains("reason") && interval["reason"].is_string() &&
                            !interval["reason"].get<std::string>().empty(),
                        "Unqualified interval reason required");
            typed_intervals.push_back(parse_interval(interval));
        }
        std::vector<CoordinateTransform> transforms;
        auto wire_transforms = video.value("coordinate_transforms", J::object());
        for (auto const& item : wire_transforms.items()) {
            auto const& t = item.value();
            transforms.push_back({item.key(), t.at("from_domain").get<std::string>(),
                                  t.at("matrix").get<std::array<std::array<double, 3>, 2>>()});
        }
        auto metadata = J::object();
        for (auto const& entry : video.items())
            if (entry.key() != "ledger" && entry.key() != "models" && entry.key() != "intervals")
                metadata[entry.key()] = entry.value();
        typed_videos.push_back({video_item.key(), optional_field<std::string>(video, "camera_id"),
                                optional_field<std::string>(video, "mode_id"),
                                FrameLedger(std::move(typed_ledger)), std::move(typed_models),
                                std::move(typed_intervals), std::move(transforms),
                                metadata.dump()});
    }
    auto metadata = J::object();
    for (auto const& entry : document.items())
        if (entry.key() != "policy" && entry.key() != "videos")
            metadata[entry.key()] = entry.value();
    snapshot_ = std::make_shared<ParsedTimeMap const>(
        ParsedTimeMap{metadata.dump(), parse_policy(document.at("policy")), std::move(typed_videos),
                      parse_epoch(nullptr, nullptr, epoch_field(document, "provenance")),
                      document.value("required_capabilities", std::vector<std::string>{})});
} catch (SyncLoadError const&) {
    throw;
} catch (std::exception const& error) {
    throw SyncLoadError(error.what());
}

TimingReason::TimingReason(std::string value)
    : code(ReasonCode::OtherUnsupported), wire_reason(std::move(value)) {
    static std::pair<char const*, ReasonCode> const known[] = {
        {"ok", ReasonCode::Ok},
        {"frame_address_mismatch", ReasonCode::FrameAddressMismatch},
        {"unsupported_interval", ReasonCode::UnsupportedInterval},
        {"ambiguous_time_domain", ReasonCode::AmbiguousTimeDomain},
        {"clock_reset", ReasonCode::ClockReset},
        {"coarse_only", ReasonCode::CoarseOnly},
        {"contradictory_evidence", ReasonCode::ContradictoryEvidence},
        {"outside_tested_envelope", ReasonCode::OutsideTestedEnvelope},
        {"temporal_calibration_required", ReasonCode::TemporalCalibrationRequired},
        {"temporal_calibration_mismatch", ReasonCode::TemporalCalibrationMismatch},
        {"temporal_reference_unknown", ReasonCode::TemporalReferenceUnknown},
        {"exposure_calibration_required", ReasonCode::ExposureCalibrationRequired},
        {"coordinate_transform_required", ReasonCode::CoordinateTransformRequired},
        {"reference_approximation", ReasonCode::ReferenceApproximation},
        {"unknown_video", ReasonCode::UnknownVideo},
        {"invalid_frame_index", ReasonCode::InvalidFrameIndex}};
    for (auto const& [text, reason] : known)
        if (wire_reason == text) {
            code = reason;
            break;
        }
}
std::string support_name(SupportKind kind) {
    switch (kind) {
        case SupportKind::Observed:
            return "observed";
        case SupportKind::Predicted:
            return "predicted";
        case SupportKind::Coarse:
            return "coarse";
        case SupportKind::Unqualified:
            return "unqualified";
    }
    throw SyncLoadError("Unknown support state");
}
SupportKind support_kind(std::string const& value) {
    if (value == "observed")
        return SupportKind::Observed;
    if (value == "predicted")
        return SupportKind::Predicted;
    if (value == "coarse")
        return SupportKind::Coarse;
    if (value == "unqualified")
        return SupportKind::Unqualified;
    throw SyncLoadError("Unknown support state");
}
SourceKind source_kind(std::string const& value) {
    if (value == "optical")
        return SourceKind::Optical;
    if (value == "manual")
        return SourceKind::Manual;
    if (value == "audio")
        return SourceKind::Audio;
    if (value == "external-clock")
        return SourceKind::ExternalClock;
    if (value == "legacy")
        return SourceKind::Legacy;
    throw SyncLoadError("Unknown clock source");
}
J to_wire(FrameAddress const& value) {
    auto const& a = value.value();
    return {{"video_id", a.video_id},
            {"ordinal", a.ordinal},
            {"index_space_id", a.index_space_id},
            {"pts", optional_wire(a.pts)},
            {"time_base", optional_wire(a.time_base)},
            {"pts_segment", optional_wire(a.pts_segment)}};
}
J to_wire(TimeEstimate const& value) {
    auto const& r = value.value();
    auto out = result(r.usable, r.reason.wire_reason);
    out["frame_address"] = r.frame_address ? to_wire(*r.frame_address) : J();
    out["time_s"] = optional_wire(r.time_s);
    out["candidate_time_s"] = optional_wire(r.candidate_time_s);
    out["integration_interval_s"] = optional_wire(r.integration_interval_s);
    out["reference_kind"] = optional_wire(r.reference_kind);
    out["reference_location"] = optional_wire(r.reference_location);
    out["reference_approximation"] = r.reference_approximation;
    out["evidence"] = r.evidence;
    out["support_kind"] = r.support_kind ? J(support_name(*r.support_kind)) : J();
    out["calibration_status"] = r.calibration_status;
    out["model_id"] = optional_wire(r.model_id);
    out["reference_id"] = optional_wire(r.reference_id);
    out["policy_id"] = optional_wire(r.policy_id);
    out["nearest_anchor_distance_s"] = optional_wire(r.nearest_anchor_distance_s);
    out["bracketing_gap_s"] = optional_wire(r.bracketing_gap_s);
    out["tested_distance_limit_s"] = optional_wire(r.tested_distance_limit_s);
    out["tested_bracketing_gap_limit_s"] = optional_wire(r.tested_bracketing_gap_limit_s);
    out["selection_offset_s"] = optional_wire(r.selection_offset_s);
    if (r.uncertainty) {
        auto const& u = r.uncertainty->value();
        auto wire = J::parse(u.wire_json);
        if (u.evaluated)
            wire["evaluated_clock_variance_s2"] = optional_wire(u.evaluated_clock_variance_s2);
        if (u.readout_spread_s)
            wire["readout_spread_s"] = *u.readout_spread_s;
        out["uncertainty"] = std::move(wire);
    }
    return out;
}
TimeMap::TimeMap(std::shared_ptr<ParsedTimeMap const> snapshot, std::string config_id)
    : snapshot_(std::move(snapshot)),
      config_id_(std::move(config_id)),
      worker_id_(std::this_thread::get_id()) {
    require(static_cast<bool>(snapshot_), "Timing snapshot required");
}
J TimeMap::document() const {
    auto out = J::parse(snapshot_->metadata_json);
    out["policy"] = J::parse(policy().value().wire_json);
    out["videos"] = J::object();
    for (auto const& v : snapshot_->videos) {
        auto item = J::parse(v.metadata_json);
        item["ledger"] = ledger_wire(v.ledger);
        item["models"] = J::array();
        for (auto const& m : v.models)
            item["models"].push_back(J::parse(m.value().wire_json));
        item["intervals"] = J::array();
        for (auto const& i : v.intervals)
            item["intervals"].push_back(J::parse(i.value().wire_json));
        out["videos"][v.video_id] = std::move(item);
    }
    return out;
}
J TimeMap::address(std::string const& id, int ordinal) const {
    return to_wire(canonical_address(id, ordinal));
}
J TimeMap::time_for_frame(J const& a, J const& extra) const {
    auto p = parse_policy(policy_for(J::parse(policy().value().wire_json), extra));
    return to_wire(estimate_frame(parse_address(a), &p));
}
J TimeMap::time_for_observation(J const& a, J const& location, J const& extra) const {
    auto p = parse_policy(policy_for(J::parse(policy().value().wire_json), extra));
    auto address = parse_address(a);
    auto frame = estimate_frame(address, &p);
    if (!frame.usable())
        return to_wire(frame);
    return to_wire(estimate_observation(address, parse_location(location), &p));
}
J TimeMap::frame_at_time(std::string const& id, double time, std::string const& selection,
                         J const& location, J const& extra) const {
    require(selection == "nearest" || selection == "at_or_before", "Invalid frame-selection query");
    auto p = parse_policy(policy_for(J::parse(policy().value().wire_json), extra));
    std::optional<ImageLocation> point;
    if (!location.is_null())
        point = parse_location(location);
    return to_wire(estimate_at_time(
        id, time, selection == "nearest" ? SelectionMode::Nearest : SelectionMode::AtOrBefore,
        point, &p));
}

// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
// Native typed queries. Wire parsing and serialization stay outside these functions.
VideoTiming const* TimeMap::video(std::string const& id) const {
    auto found = std::find_if(snapshot_->videos.begin(), snapshot_->videos.end(),
                              [&](auto const& v) { return v.video_id == id; });
    return found == snapshot_->videos.end() ? nullptr : &*found;
}
FrameAddress TimeMap::canonical_address(std::string const& id, int ordinal) const {
    auto v = video(id);
    require(v && ordinal >= 0 && ordinal < static_cast<int>(v->ledger.value().frames.size()),
            "Frame ordinal out of range");
    auto const& ledger = v->ledger.value();
    auto const& r = ledger.frames[ordinal];
    return FrameAddress({id, ordinal, ledger.id, r.pts, r.time_base, r.pts_segment});
}
TimeEstimate TimeMap::estimate_frame(FrameAddress const& address, TimingPolicy const* extra) const {
    auto const& p = extra ? extra->value() : policy().value();
    auto const& a = address.value();
    TimeEstimateData mismatch;
    mismatch.reason = TimingReason("frame_address_mismatch");
    mismatch.policy_id = p.id;
    auto v = video(a.video_id);
    if (!v || a.ordinal < 0)
        return TimeEstimate(std::move(mismatch));
    auto const& ledger = v->ledger.value();
    std::int64_t ordinal = a.ordinal;
    if (a.index_space_id != ledger.id) {
        bool found = false;
        for (auto const& item : ledger.translations) {
            auto const& t = item.value();
            if (t.id == a.index_space_id && ordinal < static_cast<std::int64_t>(t.rows.size())) {
                ordinal = t.rows[ordinal].canonical_ordinal;
                found = true;
                break;
            }
        }
        if (!found)
            return TimeEstimate(std::move(mismatch));
    }
    if (ordinal >= static_cast<std::int64_t>(ledger.frames.size()))
        return TimeEstimate(std::move(mismatch));
    auto const& row = ledger.frames[ordinal];
    if (a.pts_segment && *a.pts_segment != row.pts_segment)
        return TimeEstimate(std::move(mismatch));
    if (a.pts && (!a.time_base || native_fraction(*a.pts, *a.time_base) !=
                                      std::pair(row.numerator, row.denominator)))
        return TimeEstimate(std::move(mismatch));
    auto canonical = canonical_address(a.video_id, static_cast<int>(ordinal));
    SupportIntervalData const* interval = nullptr;
    for (auto const& span : v->intervals)
        if (span.value().first_frame <= ordinal && ordinal < span.value().end_frame) {
            interval = &span.value();
            break;
        }
    TimeEstimateData r;
    r.frame_address = canonical;
    r.policy_id = p.id;
    if (!interval || !interval->model_id) {
        r.reason = interval ? interval->reason : TimingReason("unsupported_interval");
        return TimeEstimate(std::move(r));
    }
    auto const& model = typed_model(*v, *interval->model_id);
    double pts = row.seconds, time = model.rate * pts + model.offset_s;
    std::string reason = interval->reason.wire_reason;
    double distance = std::numeric_limits<double>::infinity();
    std::optional<double> gap;
    double previous = -std::numeric_limits<double>::infinity();
    std::optional<double> low, high;
    for (double anchor : interval->anchor_pts_s) {
        distance = std::min(distance, std::abs(pts - anchor) * model.rate);
        if (anchor <= pts && anchor > previous) {
            previous = anchor;
            low = anchor;
        }
        if (anchor >= pts && (!high || anchor < *high))
            high = anchor;
    }
    if (interval->support == SupportKind::Observed && interval->anchor_pts_s.empty())
        distance = 0.;
    if (low && high && *low < *high)
        gap = (*high - *low) * model.rate;
    auto support = interval->support;
    if (support == SupportKind::Predicted &&
        (interval->anchor_pts_s.empty() || !interval->tested_distance_limit_s ||
         distance > *interval->tested_distance_limit_s ||
         (gap && (!interval->tested_bracketing_gap_limit_s ||
                  *gap > *interval->tested_bracketing_gap_limit_s)))) {
        support = SupportKind::Unqualified;
        reason = "outside_tested_envelope";
    } else if (support == SupportKind::Predicted) {
        reason = "ok";
    }
    if (support == SupportKind::Unqualified && reason == "ok")
        reason = "outside_tested_envelope";
    r.usable = true;
    r.reason = TimingReason(reason);
    r.time_s = time;
    auto const& reference = model.reference.value();
    r.support_kind = support;
    r.evidence = interval->evidence;
    r.reference_kind = reference.kind;
    r.reference_location = reference.location;
    r.calibration_status = reference.calibration_status;
    r.model_id = model.id;
    r.reference_id = reference.id;
    if (std::isfinite(distance))
        r.nearest_anchor_distance_s = distance;
    r.bracketing_gap_s = gap;
    r.tested_distance_limit_s = interval->tested_distance_limit_s;
    r.tested_bracketing_gap_limit_s = interval->tested_bracketing_gap_limit_s;
    auto uncertainty = model.uncertainty.value();
    uncertainty.evaluated = true;
    uncertainty.evaluated_clock_variance_s2.reset();
    if (uncertainty.covariance) {
        auto const& c = *uncertainty.covariance;
        double dt = pts - *uncertainty.reference_pts_s;
        uncertainty.evaluated_clock_variance_s2 =
            std::max(0., c[0][0] * dt * dt + 2 * c[0][1] * dt + c[1][1]);
    }
    r.uncertainty = TimingUncertainty(std::move(uncertainty));
    return TimeEstimate(std::move(r));
}
TimeEstimate TimeMap::estimate_observation(FrameAddress const& address,
                                           ImageLocation const& location,
                                           TimingPolicy const* extra) const {
    auto result = estimate_frame(address, extra);
    auto r = result.value();
    if (!r.usable)
        return result;
    auto const& p = extra ? extra->value() : policy().value();
    auto const& loc = location.value();
    require(std::isfinite(loc.u) && std::isfinite(loc.v), "Nonfinite image location");
    auto const& v = *video(address.value().video_id);
    auto const& m = typed_model(v, *r.model_id);
    auto const& calibration = m.temporal_calibration;
    if (!calibration || calibration->status != "calibrated") {
        if (p.require_integration_interval)
            return typed_reject(std::move(r), "exposure_calibration_required");
        if (p.allow_reference_approximation) {
            r.reason = TimingReason("reference_approximation");
            r.reference_approximation = true;
            return TimeEstimate(std::move(r));
        }
        return typed_reject(std::move(r), "temporal_calibration_required");
    }
    auto const& c = *calibration;
    if (!v.mode_id || c.mode_id != v.mode_id)
        return typed_reject(std::move(r), "temporal_calibration_mismatch");
    CoordinateTransform const* transform = nullptr;
    if (loc.transform_id != "native-v1" || loc.coordinate_domain != "native-distorted-pixels") {
        for (auto const& t : v.coordinate_transforms)
            if (t.id == loc.transform_id && t.from_domain == loc.coordinate_domain) {
                transform = &t;
                break;
            }
        if (!transform)
            return typed_reject(std::move(r), "coordinate_transform_required");
    }
    auto native = [&](double x, double y) {
        require(std::isfinite(x) && std::isfinite(y), "Nonfinite image location");
        if (!transform)
            return std::array<double, 2>{x, y};
        auto const& a = transform->matrix;
        return std::array<double, 2>{a[0][0] * x + a[0][1] * y + a[0][2],
                                     a[1][0] * x + a[1][1] * y + a[1][2]};
    };
    auto const& ref = m.reference.value().location;
    if (!ref || c.transform_id != std::optional<std::string>("native-v1"))
        return typed_reject(std::move(r), "temporal_reference_unknown");
    auto point = native(loc.u, loc.v);
    auto correction = [&](auto xy) {
        return (xy[0] - (*ref)[0]) * c.column_s_per_pixel + (xy[1] - (*ref)[1]) * c.row_s_per_pixel;
    };
    double offset = correction(point), minimum = offset, maximum = offset;
    if (loc.footprint) {
        auto f = *loc.footprint;
        require(f[0] <= loc.u && loc.u <= f[2] && f[1] <= loc.v && loc.v <= f[3],
                "Image location outside footprint");
        for (double x : {f[0], f[2]})
            for (double y : {f[1], f[3]}) {
                double dt = correction(native(x, y));
                minimum = std::min(minimum, dt);
                maximum = std::max(maximum, dt);
            }
    }
    auto uncertainty = r.uncertainty->value();
    uncertainty.readout_spread_s = maximum - minimum;
    r.uncertainty = TimingUncertainty(std::move(uncertainty));
    double base = *r.time_s, time = base + offset;
    bool integration = c.integration_center_verified && c.exposure_verified;
    if (c.integration_center_verified)
        time += *c.reference_to_integration_center_s;
    if (integration) {
        double centre = *c.reference_to_integration_center_s, exposure = *c.exposure_duration_s;
        r.integration_interval_s = std::array<double, 2>{base + minimum + centre - exposure / 2,
                                                         base + maximum + centre + exposure / 2};
    }
    if (p.require_integration_interval && !integration) {
        r.time_s = time;
        return typed_reject(std::move(r), "exposure_calibration_required");
    }
    r.time_s = time;
    r.reference_kind =
        c.integration_center_verified ? "pixel_integration_center" : "pixel_effective";
    r.reference_location = point;
    r.calibration_status = "calibrated-relative-readout";
    return TimeEstimate(std::move(r));
}
TimeEstimate TimeMap::estimate_at_time(std::string const& id, double time, SelectionMode selection,
                                       std::optional<ImageLocation> const& location,
                                       TimingPolicy const* extra) const {
    require(std::isfinite(time), "Invalid frame-selection query");
    auto v = video(id);
    if (!v) {
        TimeEstimateData r;
        r.reason = TimingReason("unknown_video");
        return TimeEstimate(std::move(r));
    }
    if (std::this_thread::get_id() != worker_id_)
        throw std::logic_error("Inverse evaluator is confined to its owning worker");
    auto const& p = extra ? *extra : policy();
    auto key =
        InverseKey{id, p.value(), location ? std::optional(location->value()) : std::nullopt};
    if (!inverse_cache_.count(key)) {
        if (inverse_cache_.size() >= 8)
            inverse_cache_.erase(inverse_cache_.begin());
        std::vector<InverseTable> tables;
        for (auto const& item : v->intervals) {
            auto const& span = item.value();
            std::vector<TimeEstimate> estimates;
            std::vector<double> times;
            for (int i = span.first_frame; i < span.end_frame; ++i) {
                auto a = canonical_address(id, i);
                auto r = location ? estimate_observation(a, *location, &p) : estimate_frame(a, &p);
                if (r.usable()) {
                    require(times.empty() || *r.time_s() > times.back(),
                            "Nonmonotonic mapped frame times");
                    times.push_back(*r.time_s());
                    estimates.push_back(std::move(r));
                }
            }
            if (!estimates.empty() && !tables.empty() && !tables.back().estimates.empty()) {
                auto const& previous = tables.back().estimates.back().value();
                auto const& current = estimates.front().value();
                bool same = previous.reference_id == current.reference_id &&
                            previous.reference_kind == current.reference_kind &&
                            previous.reference_location == current.reference_location &&
                            previous.calibration_status == current.calibration_status;
                if (previous.frame_address->value().ordinal + 1 ==
                        current.frame_address->value().ordinal &&
                    previous.frame_address->value().pts_segment ==
                        current.frame_address->value().pts_segment &&
                    same && times.front() > tables.back().times.back()) {
                    tables.back().times.insert(tables.back().times.end(), times.begin(),
                                               times.end());
                    tables.back().estimates.insert(tables.back().estimates.end(), estimates.begin(),
                                                   estimates.end());
                    continue;
                }
            }
            tables.push_back({std::move(times), std::move(estimates)});
        }
        inverse_cache_[key] = std::move(tables);
    }
    std::vector<TimeEstimate> candidates;
    for (auto const& table : inverse_cache_.at(key)) {
        auto const& times = table.times;
        if (times.empty() || time < times.front() - 1e-12 || time > times.back() + 1e-12)
            continue;
        auto before =
            std::upper_bound(times.begin(), times.end(), time + 1e-12) - times.begin() - 1;
        before = std::max<decltype(before)>(0, before);
        if (selection == SelectionMode::Nearest &&
            before + 1 < static_cast<decltype(before)>(times.size()) &&
            times[before + 1] - time < time - times[before] - 1e-12)
            ++before;
        auto r = table.estimates[before].value();
        r.selection_offset_s = times[before] - time;
        candidates.emplace_back(std::move(r));
    }
    if (candidates.size() == 1)
        return candidates.front();
    TimeEstimateData r;
    r.reason = TimingReason(candidates.empty() ? "unsupported_interval" : "ambiguous_time_domain");
    r.policy_id = p.value().id;
    return TimeEstimate(std::move(r));
}

}  // namespace posetrak
