// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/core/time_map.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace posetrak {
namespace {
using J = nlohmann::json;
std::string canonical_json(J const& value) {
    auto encoded = value.dump(-1, ' ', true);
    std::string result;
    for (unsigned char byte : encoded) {
        if (byte == 0x7f)
            result += "\\u007f";
        else
            result += static_cast<char>(byte);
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
        throw std::invalid_argument(message);
}
bool finite(J const& v) {
    return v.is_number() && std::isfinite(v.get<double>());
}
std::pair<int64_t, int64_t> native_fraction(J const& r) {
    auto tb = r.at("time_base").get<std::string>();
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
    auto pts = r.at("pts").get<int64_t>();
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
            {"support", "invalid"},
            {"calibration_status", "unknown"},
            {"model_id", nullptr},
            {"reference_id", nullptr},
            {"policy_id", nullptr},
            {"qualification_id", nullptr},
            {"uncertainty", nullptr},
            {"selection_offset_s", nullptr}};
}
J policy_for(J const& base, J const& extra) {
    J p = base;
    p.update(extra);
    J overrides = J::object();
    std::set<std::string> allowed{
        "id",           "allow_interpolation",           "allow_extrapolation",
        "allow_coarse", "allow_reference_approximation", "require_integration_interval"};
    for (auto const& item : p.items())
        require(allowed.count(item.key()) != 0, "Unsupported policy option");
    require(p.at("id").is_string() && !p.at("id").get<std::string>().empty(),
            "Policy identity required");
    for (auto key : {"allow_interpolation", "allow_extrapolation", "allow_coarse",
                     "allow_reference_approximation", "require_integration_interval"}) {
        require(!p.contains(key) || p[key].is_boolean(), "Policy flags must be booleans");
        if (extra.contains(key) && base.value(key, J()) != p[key])
            overrides[key] = p[key];
    }
    if (!overrides.empty() && !extra.contains("id"))
        p["id"] =
            base.at("id").get<std::string>() + ":query-" + content_id(overrides).substr(0, 16);
    return p;
}
J reject(J r, std::string const& reason) {
    r["usable"] = false;
    r["reason"] = reason;
    r["candidate_time_s"] = r["time_s"];
    r["time_s"] = nullptr;
    return r;
}
J const& model_for(J const& video, J const& id) {
    for (auto const& model : video.at("models"))
        if (model.at("id") == id)
            return model;
    throw std::invalid_argument("Missing clock model");
}
}  // namespace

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

TimeMap::TimeMap(J document) : document_(std::move(document)) {
    require(document_.at("schema") == "posetrak.time-map.v1", "Unsupported time-map schema");
    std::set<std::string> capabilities{"frame-ledger-v1", "support-intervals-v1",
                                       "spatial-reference-v1"};
    for (auto const& c : document_.value("required_capabilities", J::array()))
        require(capabilities.count(c.get<std::string>()) != 0, "Unsupported time-map capability");
    require(!document_.at("policy").at("id").get<std::string>().empty(),
            "Policy identity required");
    policy_for(document_.at("policy"), J::object());
    require(!document_.at("videos").empty(), "Time map requires videos");
    for (auto const& video : document_.at("videos")) {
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
        auto identity = ledger;
        identity.erase("id");
        identity["translations"] = J::array();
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
        auto const& frames = ledger.at("frames");
        require(frames.size() >= 2 &&
                    frames.size() <= static_cast<size_t>(std::numeric_limits<int>::max()),
                "Ledger frame count outside supported range");
        int domain = -1;
        double previous = 0;
        for (size_t i = 0; i < frames.size(); ++i) {
            auto const& r = frames[i];
            require(r.at("ordinal") == i && r.at("pts").is_number_integer() &&
                        r.at("pts_segment").is_number_integer(),
                    "Invalid frame address");
            auto d = r.at("pts_segment").get<int>();
            double s = seconds(r);
            if (d != domain) {
                require(d == domain + 1, "Invalid PTS-domain sequence");
                domain = d;
            } else
                require(s > previous, "Non-increasing PTS inside a domain");
            previous = s;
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
        }
        int end = 0;
        for (auto const& interval : video.at("intervals")) {
            int first = interval.at("first_frame"), stop = interval.at("end_frame");
            require(end <= first && first < stop && stop <= static_cast<int>(frames.size()),
                    "Overlapping/invalid support interval");
            end = stop;
            std::set<std::string> supports{"observed-supported", "interpolated", "extrapolated",
                                           "invalid"};
            require(supports.count(interval.at("support").get<std::string>()) != 0,
                    "Unknown support state");
            if (interval.contains("model_id") && !interval["model_id"].is_null()) {
                auto const& model = model_for(video, interval["model_id"]);
                for (int i = first; i < stop; ++i)
                    require(frames[i].at("pts_segment") == model.at("pts_segment"),
                            "Clock interval crosses PTS domains");
            } else
                require(interval.at("support") == "invalid", "Supported interval has no model");
        }
    }
}

J TimeMap::address(std::string const& video, int ordinal) const {
    auto const& ledger = document_.at("videos").at(video).at("ledger");
    require(ordinal >= 0 && ordinal < static_cast<int>(ledger.at("frames").size()),
            "Frame ordinal out of range");
    auto const& r = ledger.at("frames")[ordinal];
    return {{"video_id", video},
            {"ordinal", ordinal},
            {"index_space_id", ledger.at("id")},
            {"pts", r.at("pts")},
            {"time_base", r.at("time_base")},
            {"pts_segment", r.at("pts_segment")}};
}

J TimeMap::time_for_frame(J const& a, J const& extra) const {
    auto p = policy_for(document_.at("policy"), extra);
    auto mismatch = result(false, "frame_address_mismatch");
    mismatch["policy_id"] = p["id"];
    auto id = a.at("video_id").get<std::string>();
    if (!document_.at("videos").contains(id) || !a.at("ordinal").is_number_integer())
        return mismatch;
    auto const& video = document_.at("videos").at(id);
    auto const& ledger = video.at("ledger");
    if (a.at("ordinal") < 0 || a.at("ordinal") >= ledger.at("frames").size())
        return mismatch;
    int ordinal = a.at("ordinal");
    if (ordinal < 0)
        return mismatch;
    if (a.at("index_space_id") != ledger.at("id")) {
        bool found = false;
        for (auto const& t : ledger.value("translations", J::array()))
            if (t.at("id") == a.at("index_space_id") &&
                ordinal < static_cast<int>(t.at("rows").size())) {
                ordinal = t["rows"][ordinal]["canonical_ordinal"];
                found = true;
                break;
            }
        if (!found)
            return mismatch;
    }
    if (ordinal >= static_cast<int>(ledger.at("frames").size()))
        return mismatch;
    auto canonical = address(id, ordinal);
    auto const& row = ledger["frames"][ordinal];
    if (a.contains("pts_segment") && !a["pts_segment"].is_null() &&
        a["pts_segment"] != row["pts_segment"])
        return mismatch;
    if (a.contains("pts") && !a["pts"].is_null() &&
        (!a.contains("time_base") || a["time_base"].is_null() ||
         native_fraction(a) != native_fraction(row)))
        return mismatch;
    J interval;
    for (auto const& i : video.at("intervals"))
        if (i.at("first_frame").get<int>() <= ordinal && ordinal < i.at("end_frame").get<int>()) {
            interval = i;
            break;
        }
    if (interval.is_null() || !interval.contains("model_id") || interval["model_id"].is_null()) {
        auto r =
            result(false, interval.is_null() ? "unsupported_interval"
                                             : interval.value("reason", "unsupported_interval"));
        r["frame_address"] = canonical;
        r["policy_id"] = p["id"];
        return r;
    }
    auto const& model = model_for(video, interval["model_id"]);
    double pts = seconds(row), rate = model["rate"],
           time = rate * pts + model["offset_s"].get<double>();
    std::string support = interval["support"], reason = "ok";
    J q = interval.value("qualification", J());
    if (support == "invalid")
        reason = interval.value("reason", "unsupported_interval");
    else if (support == "interpolated" || support == "extrapolated") {
        bool interpolation = support == "interpolated";
        auto bad = interpolation ? "unqualified_interpolation" : "unqualified_extrapolation";
        if (!p.value(interpolation ? "allow_interpolation" : "allow_extrapolation",
                     interpolation) ||
            q.is_null() || !q.contains("id") || q["id"].is_null() || q["id"] == "" ||
            q.value("status", "") != "qualified")
            reason = bad;
        else if (interpolation) {
            double span = (seconds(ledger["frames"][interval["end_frame"].get<int>() - 1]) -
                           seconds(ledger["frames"][interval["first_frame"].get<int>()])) *
                          rate;
            if (!q.contains("max_gap_s") || !finite(q["max_gap_s"]) ||
                span > q["max_gap_s"].get<double>() + 1e-12)
                reason = bad;
        } else if (!q.contains("anchor_pts_s") || !finite(q["anchor_pts_s"]) ||
                   !q.contains("max_prediction_age_s") || !finite(q["max_prediction_age_s"]) ||
                   std::abs(pts - q["anchor_pts_s"].get<double>()) * rate >
                       q["max_prediction_age_s"].get<double>())
            reason = bad;
    }
    auto evidence = interval.value("evidence", "none");
    if (evidence == "conflicting")
        reason = "contradictory_evidence";
    else if (evidence == "optical_coarse" && !p.value("allow_coarse", false))
        reason = "coarse_only";
    auto r = result(reason == "ok", reason);
    auto const& ref = model["reference"];
    r["frame_address"] = canonical;
    r[reason == "ok" ? "time_s" : "candidate_time_s"] = time;
    r["support"] = support;
    r["evidence"] = evidence;
    r["reference_kind"] = ref["kind"];
    r["reference_location"] = ref.value("location", J());
    r["calibration_status"] = ref.value("calibration_status", "unknown");
    r["model_id"] = model["id"];
    r["reference_id"] = ref["id"];
    r["policy_id"] = p["id"];
    r["qualification_id"] = q.is_null() ? J() : q.value("id", J());
    auto u = model.value("uncertainty", J::object());
    u["evaluated_clock_variance_s2"] = nullptr;
    if (u.contains("covariance") && !u["covariance"].is_null()) {
        auto const& c = u["covariance"];
        double dt = pts - u["reference_pts_s"].get<double>();
        u["evaluated_clock_variance_s2"] =
            std::max(0., c[0][0].get<double>() * dt * dt + 2 * c[0][1].get<double>() * dt +
                             c[1][1].get<double>());
    }
    r["uncertainty"] = u;
    return r;
}

J TimeMap::time_for_observation(J const& a, J const& location, J const& extra) const {
    auto r = time_for_frame(a, extra);
    if (!r["usable"].get<bool>())
        return r;
    require(finite(location.at("u")) && finite(location.at("v")), "Nonfinite image location");
    auto p = policy_for(document_["policy"], extra);
    auto const& video = document_["videos"][a.at("video_id").get<std::string>()];
    auto const& model = model_for(video, r["model_id"]);
    if (!model.contains("temporal_calibration") ||
        model["temporal_calibration"].value("status", "") != "calibrated") {
        if (p.value("require_integration_interval", false))
            return reject(r, "exposure_calibration_required");
        if (p.value("allow_reference_approximation", false)) {
            r["reason"] = "reference_approximation";
            r["reference_approximation"] = true;
            return r;
        }
        return reject(r, "temporal_calibration_required");
    }
    auto const& c = model["temporal_calibration"];
    if (!video.contains("mode_id") || video["mode_id"].is_null() ||
        c.at("mode_id") != video["mode_id"])
        return reject(r, "temporal_calibration_mismatch");
    auto native = [&](double u, double v) -> std::pair<double, double> {
        require(std::isfinite(u) && std::isfinite(v), "Nonfinite image location");
        auto id = location.value("transform_id", "native-v1");
        auto domain = location.value("coordinate_domain", "native-distorted-pixels");
        if (id == "native-v1" && domain == "native-distorted-pixels")
            return {u, v};
        auto const& t = video.at("coordinate_transforms").at(id);
        auto const& m = t.at("matrix");
        require(t.at("from_domain") == domain, "Coordinate transform domain mismatch");
        return {m[0][0].get<double>() * u + m[0][1].get<double>() * v + m[0][2].get<double>(),
                m[1][0].get<double>() * u + m[1][1].get<double>() * v + m[1][2].get<double>()};
    };
    auto tid = location.value("transform_id", "native-v1"),
         domain = location.value("coordinate_domain", "native-distorted-pixels");
    if ((tid != "native-v1" || domain != "native-distorted-pixels") &&
        (!video.contains("coordinate_transforms") ||
         !video["coordinate_transforms"].contains(tid) ||
         video["coordinate_transforms"][tid].value("from_domain", "") != domain))
        return reject(r, "coordinate_transform_required");
    auto ref = model["reference"].value("location", J());
    if (ref.is_null() || c.value("transform_id", "") != "native-v1")
        return reject(r, "temporal_reference_unknown");
    double u = location.at("u"), v = location.at("v");
    auto point = native(u, v);
    auto correction = [&](std::pair<double, double> xy) {
        return (xy.first - ref[0].get<double>()) * c.at("column_s_per_pixel").get<double>() +
               (xy.second - ref[1].get<double>()) * c.at("row_s_per_pixel").get<double>();
    };
    double offset = correction(point), minimum = offset, maximum = offset;
    if (location.contains("footprint") && !location["footprint"].is_null()) {
        auto f = location["footprint"];
        double x0 = f[0], y0 = f[1], x1 = f[2], y1 = f[3];
        require(x0 <= u && u <= x1 && y0 <= v && v <= y1, "Image location outside footprint");
        for (double x : {x0, x1})
            for (double y : {y0, y1}) {
                double dt = correction(native(x, y));
                minimum = std::min(minimum, dt);
                maximum = std::max(maximum, dt);
            }
    }
    r["uncertainty"]["readout_spread_s"] = maximum - minimum;
    double base = r["time_s"], time = base + offset;
    bool integration =
        c.value("integration_center_verified", false) && c.value("exposure_verified", false);
    bool centre_known = c.value("integration_center_verified", false);
    if (centre_known)
        time += c.at("reference_to_integration_center_s").get<double>();
    if (integration) {
        double centre = c.at("reference_to_integration_center_s"),
               exposure = c.at("exposure_duration_s");
        r["integration_interval_s"] = {base + minimum + centre - exposure / 2,
                                       base + maximum + centre + exposure / 2};
    }
    if (p.value("require_integration_interval", false) && !integration) {
        r["time_s"] = time;
        return reject(r, "exposure_calibration_required");
    }
    r["time_s"] = time;
    r["reference_kind"] = centre_known ? "pixel_integration_center" : "pixel_effective";
    r["reference_location"] = {point.first, point.second};
    r["calibration_status"] = "calibrated-relative-readout";
    return r;
}

J TimeMap::frame_at_time(std::string const& video, double time, std::string const& selection,
                         J const& location, J const& extra) const {
    require(std::isfinite(time) && (selection == "nearest" || selection == "at_or_before"),
            "Invalid frame-selection query");
    if (!document_["videos"].contains(video))
        return result(false, "unknown_video");
    auto p = policy_for(document_["policy"], extra);
    auto key = J({video, location, p}).dump();
    std::lock_guard<std::mutex> lock(inverse_mutex_);
    if (!inverse_cache_.count(key)) {
        if (inverse_cache_.size() >= 8)
            inverse_cache_.erase(inverse_cache_.begin());
        std::vector<InverseTable> tables;
        for (auto const& interval : document_["videos"][video]["intervals"]) {
            std::vector<J> estimates;
            std::vector<double> times;
            for (int i = interval.at("first_frame"); i < interval.at("end_frame").get<int>(); ++i) {
                auto a = address(video, i);
                auto r = location.is_null() ? time_for_frame(a, extra)
                                            : time_for_observation(a, location, extra);
                if (r["usable"].get<bool>()) {
                    double t = r["time_s"];
                    require(times.empty() || t > times.back(), "Nonmonotonic mapped frame times");
                    times.push_back(t);
                    estimates.push_back(std::move(r));
                }
            }
            if (!estimates.empty() && !tables.empty() && !tables.back().estimates.empty()) {
                auto const& previous = tables.back().estimates.back();
                auto const& current = estimates.front();
                bool same_reference = true;
                for (auto field :
                     {"reference_id", "reference_kind", "reference_location", "calibration_status"})
                    if (previous[field] != current[field])
                        same_reference = false;
                if (previous["frame_address"]["ordinal"].get<int>() + 1 ==
                        current["frame_address"]["ordinal"].get<int>() &&
                    previous["frame_address"]["pts_segment"] ==
                        current["frame_address"]["pts_segment"] &&
                    same_reference && times.front() > tables.back().times.back()) {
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
    std::vector<J> candidates;
    for (auto const& table : inverse_cache_.at(key)) {
        auto const& times = table.times;
        auto const& estimates = table.estimates;
        if (times.empty() || time < times.front() - 1e-12 || time > times.back() + 1e-12)
            continue;
        auto before =
            std::upper_bound(times.begin(), times.end(), time + 1e-12) - times.begin() - 1;
        before = std::max<decltype(before)>(0, before);
        if (selection == "nearest" && before + 1 < static_cast<decltype(before)>(times.size()) &&
            times[before + 1] - time < time - times[before] - 1e-12)
            ++before;
        auto r = estimates[before];
        r["selection_offset_s"] = times[before] - time;
        candidates.push_back(std::move(r));
    }
    if (candidates.size() == 1)
        return candidates.front();
    auto r = result(false, candidates.empty() ? "unsupported_interval" : "ambiguous_time_domain");
    r["policy_id"] = p["id"];
    return r;
}
}  // namespace posetrak
