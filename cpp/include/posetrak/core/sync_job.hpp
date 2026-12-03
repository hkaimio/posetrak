// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <posetrak/core/time_map.hpp>

namespace posetrak {
class ProducerBindingError : public SyncLoadError {
    using SyncLoadError::SyncLoadError;
};
class SyncReferenceError : public SyncLoadError {
    using SyncLoadError::SyncLoadError;
};

struct ConsumerRequirements {
    std::vector<std::string> capabilities{"frame-ledger-v1", "spatial-reference-v1",
                                          "support-intervals-v2"};
    std::optional<std::string> reference_kind, reference_id, epoch_id;
};
struct ProducerBindingData {
    std::string video_id, camera_id, index_space_id, canonical_ledger_id;
    std::string owner_kind, owner_id, image_transform_id, verification;
    std::optional<std::string> verification_source, verification_method;
};
class ProducerBinding : public SyncValue<ProducerBindingData> {
   public:
    explicit ProducerBinding(ProducerBindingData);
};

struct FrameSupportRangeData {
    int first_frame, end_frame, pts_segment;
    std::optional<SupportKind> support_kind;
    bool usable;
    TimingReason reason;
    std::optional<std::array<double, 2>> shared_bounds_s;
    std::optional<std::string> reference_id;
};
using FrameSupportRange = SyncValue<FrameSupportRangeData>;

struct RecordingBindingData;
class RecordingClock;
struct SyncJobData {
    std::string config_id;
    std::shared_ptr<ParsedTimeMap const> configuration;
    std::vector<ProducerBinding> producers;
    EmissionEpoch epoch;
    ConsumerRequirements reference_requirements;
    std::vector<std::shared_ptr<RecordingBindingData const>> recording_producers{};
};
class BoundFrameClock;
class SyncJobContext : public SyncValue<SyncJobData> {
   public:
    static SyncJobContext build(TimeMap const&, std::vector<ProducerBinding>,
                                ConsumerRequirements = {});
    BoundFrameClock bind_video(std::string const&) const;
    static SyncJobContext build_recordings(TimeMap const&, std::vector<ProducerBinding>,
                                           std::vector<std::shared_ptr<RecordingBindingData const>>,
                                           ConsumerRequirements = {});
    RecordingClock bind_recording(std::string const&) const;

   private:
    using SyncValue::SyncValue;
};

class BoundFrameClock {
   public:
    ProducerBinding const& producer_binding() const { return binding_; }
    TimeEstimate time_for_frame(std::int64_t producer_ordinal) const;
    TimeEstimate time_for_observation(std::int64_t producer_ordinal, ImageLocation const&) const;
    TimeEstimate frame_at_time(double shared_seconds, SelectionMode = SelectionMode::Nearest) const;
    /// Canonical half-open ranges with closed sample-time bounds, when usable.
    std::vector<FrameSupportRange> support_intervals() const;

   private:
    friend class SyncJobContext;
    BoundFrameClock(SyncJobContext const&, ProducerBinding);
    ProducerBinding binding_;
    // Inverse scratch is owned by this worker handle, never the shared snapshot.
    TimeMap evaluator_;
    FrameAddress address(std::int64_t) const;
};
}  // namespace posetrak
