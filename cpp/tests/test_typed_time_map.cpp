// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/core/sync_job.hpp>

#include <catch2/catch_test_macros.hpp>

#include <fstream>
#include <future>
#include <limits>
#include <type_traits>
using namespace posetrak;
namespace {
nlohmann::json typed_document() {
    nlohmann::json fixture;
    std::ifstream("testdata/optical-neutral-v3.json") >> fixture;
    return fixture.at("expected_time_map");
}
}  // namespace
static_assert(!std::is_assignable_v<decltype((std::declval<FrameAddress const&>().value().pts)),
                                    std::optional<std::int64_t>>);
static_assert(!std::is_assignable_v<decltype((std::declval<TimeEstimate const&>().value().time_s)),
                                    std::optional<double>>);
static_assert(!std::is_assignable_v<
              decltype((std::declval<FrameLedger const&>().value().frames[0].pts)), std::int64_t>);
static_assert(std::is_same_v<decltype(std::declval<TimeMap const&>().estimate_frame(
                                 std::declval<FrameAddress const&>())),
                             TimeEstimate>);

TEST_CASE("Typed policy values own immutable frame identity and preserve wire serialization",
          "[time_map]") {
    auto doc = typed_document();
    TimeMap map(doc);
    auto a = map.canonical_address("a", 0);
    auto result = map.estimate_frame(a);
    REQUIRE(result.usable());
    CHECK(result.value().time_s == std::optional<double>(-.5));
    CHECK(result.frame_address()->value().ordinal == 0);
    REQUIRE(result.value().uncertainty);
    CHECK_FALSE(result.value().uncertainty->value().evaluated_clock_variance_s2);
    CHECK(map.document() == doc);
    doc["videos"]["a"]["ledger"]["frames"][0]["pts"] = 99999;
    CHECK(map.canonical_address("a", 0).value().pts == std::optional<std::int64_t>(1200));
    auto rejected = map.estimate_frame(FrameAddress({"a", 0, "unverified"}));
    CHECK_FALSE(rejected.usable());
    CHECK(rejected.reason().code == ReasonCode::FrameAddressMismatch);
}
TEST_CASE("Mapped precision collapse is rejected before native queries", "[time_map]") {
    auto doc = typed_document();
    doc["videos"]["a"]["models"][0]["offset_s"] = 1e16;
    try {
        TimeMap invalid(doc);
        FAIL("Unrepresentable clock was accepted");
    } catch (SyncLoadError const& error) {
        CHECK(error.code() == "numeric_precision");
        CHECK(error.path() == "$.videos.a.models.observed-0");
    }
}
TEST_CASE("Typed snapshots can be rebound without sharing inverse scratch", "[time_map]") {
    auto doc = typed_document();
    TimeMap map(doc);
    auto snapshot = map.snapshot();
    auto future = std::async(std::launch::async, [&] {
        bool rejected = false;
        try {
            (void)map.estimate_at_time("a", -.5);
        } catch (std::logic_error const&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("Cross-worker inverse query was accepted");
        TimeMap local(snapshot);
        return local.estimate_at_time("a", -.5);
    });
    auto result = future.get();
    REQUIRE(result.usable());
    CHECK(result.frame_address()->value().ordinal == 0);
    CHECK(snapshot == map.snapshot());
}
TEST_CASE("Typed unusable estimates preserve custom reasons and unknown uncertainty",
          "[time_map]") {
    auto doc = typed_document();
    TimeMap map(doc);
    auto result = map.estimate_frame(map.canonical_address("d", 0));
    CHECK_FALSE(result.usable());
    CHECK(result.reason().code == ReasonCode::OtherUnsupported);
    CHECK(result.reason().wire_reason == "uncalibrated_reference");
    REQUIRE(result.value().uncertainty);
    CHECK_FALSE(result.value().uncertainty->value().evaluated_clock_variance_s2);
    CHECK(to_wire(result)["reason"] == "uncalibrated_reference");
}

TEST_CASE("Native typed parse rejects identity coercion and malformed uncertainty", "[time_map]") {
    for (int kind = 0; kind < 4; ++kind) {
        auto doc = typed_document();
        auto& video = doc["videos"]["a"];
        auto& ledger = video["ledger"];
        if (kind == 0) {
            for (auto& row : ledger["frames"])
                row["pts_segment"] = -1;
            video["intervals"] = {{{"first_frame", 0}, {"end_frame", 241}, {"support", "invalid"}}};
        }
        if (kind == 1)
            ledger["frames"][0]["pts"] = std::numeric_limits<std::uint64_t>::max();
        if (kind == 2)
            ledger["frames"][0]["ordinal"] = 0.;
        if (kind == 3)
            video["models"][0]["uncertainty"] = nullptr;
        ledger["id"] = frame_ledger_id(ledger);
        CHECK_THROWS_AS(TimeMap(doc), SyncLoadError);
    }
}

TEST_CASE("Native timing jobs reject incompatible references and epochs at build", "[time_map]") {
    auto document = typed_document();
    auto& first = document["videos"]["a"];
    first["camera_id"] = "camera-a";
    // Keep a single usable physical reference within each producer.
    first["intervals"] = nlohmann::json::array({first["intervals"][0]});
    first["intervals"].push_back({{"first_frame", first["intervals"][0]["end_frame"]},
                                  {"end_frame", first["ledger"]["frames"].size()},
                                  {"support", "invalid"}});
    document["videos"]["copy"] = first;
    document["videos"]["copy"]["camera_id"] = "camera-copy";
    auto binding = [&](std::string const& id) {
        auto const& v = document["videos"][id];
        auto const& ledger = v["ledger"];
        return ProducerBinding({id, v["camera_id"], ledger["id"], ledger["id"], "sequence", "seq",
                                ledger["transform_id"],
                                nlohmann::json{{"source_sha256", ledger["source_sha256"]},
                                               {"validation_method", "fixture"}}
                                    .dump()});
    };
    auto bindings = std::vector{binding("a"), binding("copy")};
    auto job = SyncJobContext::build(TimeMap(document, "config"), bindings);
    CHECK(job.bind_video("a").time_for_frame(0).value().producer_ordinal == 0);
    CHECK(job.value().epoch.epoch_shift_s == 0.);
    CHECK(job.value()
              .configuration->videos.front()
              .models.front()
              .value()
              .reference.value()
              .epoch.epoch_shift_s == 0.);
    for (auto const& [field, code] :
         {std::pair{"id", "reference_mismatch"}, std::pair{"epoch_id", "epoch_mismatch"}}) {
        auto mismatch = document;
        mismatch["videos"]["copy"]["models"][0]["reference"][field] = "different";
        try {
            (void)SyncJobContext::build(TimeMap(mismatch, "config"), bindings);
            FAIL("Incompatible producer accepted");
        } catch (SyncReferenceError const& error) {
            CHECK(error.code() == code);
        }
    }
}
