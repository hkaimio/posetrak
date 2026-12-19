// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace posetrak {
class SyncLoadError : public std::invalid_argument {
   public:
    explicit SyncLoadError(std::string message, std::string code = "invalid_time_map",
                           std::string path = "$")
        : std::invalid_argument(path + ": " + message),
          code_(std::move(code)),
          path_(std::move(path)) {}
    std::string const& code() const { return code_; }
    std::string const& path() const { return path_; }

   private:
    std::string code_, path_;
};
enum class ReasonCode {
    Ok,
    FrameAddressMismatch,
    UnsupportedInterval,
    AmbiguousTimeDomain,
    ClockReset,
    CoarseOnly,
    ContradictoryEvidence,
    OutsideTestedEnvelope,
    TemporalCalibrationRequired,
    TemporalCalibrationMismatch,
    TemporalReferenceUnknown,
    ExposureCalibrationRequired,
    CoordinateTransformRequired,
    ReferenceApproximation,
    UnknownVideo,
    InvalidFrameIndex,
    OtherUnsupported
};
// Coarse: a clock from the wand's code locks alone, good to the interval's stated tolerance (ms).
enum class SupportKind { Observed, Predicted, Coarse, Unqualified };
enum class SourceKind { Optical, Manual, Audio, ExternalClock, Legacy };
enum class SelectionMode { Nearest, AtOrBefore };
struct TimingReason {
    ReasonCode code;
    std::string wire_reason;
    explicit TimingReason(std::string value = "unsupported_interval");
    bool operator==(TimingReason const&) const = default;
};
std::string support_name(SupportKind kind);
SupportKind support_kind(std::string const& value);
SourceKind source_kind(std::string const& value);

/// @brief Immutable publication of owned value data; replacing a handle never mutates its copies.
template <class Data>
class SyncValue {
   public:
    explicit SyncValue(Data value) : data_(std::make_shared<Data const>(std::move(value))) {}
    Data const& value() const { return *data_; }
    bool operator==(SyncValue const& other) const { return value() == other.value(); }

   protected:
    std::shared_ptr<Data const> data_;
};
struct FrameAddressData {
    std::string video_id;
    std::int64_t ordinal = -1;
    std::string index_space_id;
    std::optional<std::int64_t> pts;
    std::optional<std::string> time_base;
    std::optional<int> pts_segment;
    bool operator==(FrameAddressData const&) const = default;
};
using FrameAddress = SyncValue<FrameAddressData>;
struct ImageLocationData {
    double u = 0, v = 0;
    std::string coordinate_domain = "native-distorted-pixels";
    std::string transform_id = "native-v1";
    std::optional<std::array<double, 4>> footprint;
    auto operator<=>(ImageLocationData const&) const = default;
};
using ImageLocation = SyncValue<ImageLocationData>;
struct NativeFrame {
    std::uint64_t ordinal;
    std::int64_t pts;
    std::string time_base;
    int pts_segment;
    double seconds;
    std::int64_t numerator, denominator;
};
struct TranslationRow {
    NativeFrame native;
    int canonical_ordinal;
};
struct IndexSpaceData {
    std::string id, source_sha256, decoder;
    std::vector<TranslationRow> rows;
};
using IndexSpace = SyncValue<IndexSpaceData>;
struct FrameLedgerData {
    std::string id, source_sha256, decoder;
    int stream_index = 0;
    std::string transform_id;
    std::vector<NativeFrame> frames;
    std::vector<IndexSpace> translations;
};
using FrameLedger = SyncValue<FrameLedgerData>;
using EpochIdentity = std::variant<std::monostate, std::string, double, bool>;
struct EmissionEpoch {
    EpochIdentity emission_group_id, run_id;
    double epoch_shift_s = 0.;
    EpochIdentity epoch_id;
    bool operator==(EmissionEpoch const&) const = default;
};
struct TimeReferenceData {
    std::string id, kind;
    std::optional<std::array<double, 2>> location;
    std::string calibration_status = "unknown";
    std::string wire_json;
    EmissionEpoch epoch;
};
using TimeReference = SyncValue<TimeReferenceData>;
struct TimingUncertaintyData {
    std::optional<std::array<std::array<double, 2>, 2>> covariance;
    std::optional<double> reference_pts_s;
    std::string systematic_status = "unknown";
    std::string wire_json = "{}";
    std::optional<double> evaluated_clock_variance_s2;
    bool evaluated = false;
    std::optional<double> readout_spread_s;
};
using TimingUncertainty = SyncValue<TimingUncertaintyData>;
struct ReadoutCalibration {
    std::string id, status;
    std::optional<std::string> mode_id, transform_id;
    double row_s_per_pixel = 0, column_s_per_pixel = 0;
    bool integration_center_verified = false, exposure_verified = false;
    std::optional<double> reference_to_integration_center_s, exposure_duration_s;
};
struct ClockModelData {
    std::string id;
    int pts_segment;
    double rate, offset_s;
    SourceKind source_kind;
    TimeReference reference;
    TimingUncertainty uncertainty;
    std::optional<ReadoutCalibration> temporal_calibration;
    std::string wire_json;
};
using ClockModel = SyncValue<ClockModelData>;
struct SupportIntervalData {
    int first_frame, end_frame;
    std::optional<std::string> model_id;
    SupportKind support;
    std::string evidence = "none";
    TimingReason reason;
    std::vector<double> anchor_pts_s;
    std::optional<double> tested_distance_limit_s;
    std::optional<double> tested_bracketing_gap_limit_s;
    std::string wire_json;
};
using SupportInterval = SyncValue<SupportIntervalData>;
struct PolicyData {
    std::string id;
    bool allow_reference_approximation = false, require_integration_interval = false;
    std::string wire_json;
    auto operator<=>(PolicyData const&) const = default;
};
using TimingPolicy = SyncValue<PolicyData>;
struct CoordinateTransform {
    std::string id, from_domain;
    std::array<std::array<double, 3>, 2> matrix;
};
struct VideoTiming {
    std::string video_id;
    std::optional<std::string> camera_id, mode_id;
    FrameLedger ledger;
    std::vector<ClockModel> models;
    std::vector<SupportInterval> intervals;
    std::vector<CoordinateTransform> coordinate_transforms;
    std::string metadata_json;
};
struct ParsedTimeMap {
    std::string metadata_json;
    TimingPolicy policy;
    std::vector<VideoTiming> videos;
    EmissionEpoch epoch;
    std::vector<std::string> required_capabilities;
};
struct TimeEstimateData {
    bool usable = false;
    TimingReason reason;
    std::optional<FrameAddress> frame_address;
    std::optional<std::int64_t> producer_ordinal;
    std::optional<double> time_s, candidate_time_s;
    std::optional<std::array<double, 2>> integration_interval_s;
    std::optional<std::string> reference_kind;
    std::optional<std::array<double, 2>> reference_location;
    bool reference_approximation = false;
    std::string evidence = "none";
    std::optional<SupportKind> support_kind;
    std::string calibration_status = "unknown";
    std::optional<std::string> model_id, reference_id, policy_id;
    std::optional<TimingUncertainty> uncertainty;
    std::optional<double> selection_offset_s;
    std::optional<double> nearest_anchor_distance_s, bracketing_gap_s;
    std::optional<double> tested_distance_limit_s, tested_bracketing_gap_limit_s;
};
class TimeEstimate : public SyncValue<TimeEstimateData> {
   public:
    using SyncValue::SyncValue;
    bool usable() const { return value().usable; }
    TimingReason const& reason() const { return value().reason; }
    std::optional<double> time_s() const { return value().time_s; }
    std::optional<FrameAddress> const& frame_address() const { return value().frame_address; }
};
}  // namespace posetrak
