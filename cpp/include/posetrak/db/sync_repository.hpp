// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <posetrak/core/camera.hpp>
#include <posetrak/core/recording_clock.hpp>
#include <posetrak/core/sync_job.hpp>

#include <sqlite3.h>

#include <variant>
namespace posetrak {
struct SyncLoadMetrics {
    std::size_t map_loads = 0, ledger_parses = 0, whole_document_comparisons = 0;
};
enum class SyncFormat { LegacyAnchors, PolicyTimeMap, PolicyRecordingMap };
struct SyncConfigSummary {
    std::string config_id, capture_id;
    SyncFormat format;
};
class UnsupportedSyncFormat : public SyncLoadError {
   public:
    UnsupportedSyncFormat(std::string const& config, std::string const& actual,
                          std::string const& requested = {}, std::string const& consumer = {});
    std::string const& config_id() const { return config_; }
    std::string const& actual_format() const { return actual_; }
    std::string const& requested_format() const { return requested_; }
    std::string const& consumer() const { return consumer_; }

   private:
    std::string config_, actual_, requested_, consumer_;
};
struct LegacyAnchor {
    std::string camera_id, video_id;
    SyncPoint point;
    double fps;
};
struct LegacyConfigData {
    std::string config_id, capture_id;
    std::vector<LegacyAnchor> anchors;
};
using LegacyConfig = SyncValue<LegacyConfigData>;
struct PolicyConfigData {
    std::string config_id, capture_id;
    std::shared_ptr<TimeMap const> clock;
};
using PolicyConfig = SyncValue<PolicyConfigData>;
struct RecordingPolicyConfigData {
    std::string config_id, capture_id;
    std::shared_ptr<TimeMap const> child_clock;
    std::vector<std::shared_ptr<RecordingSelectionData const>> selections;
    std::vector<std::string> file_video_ids;
};
using RecordingPolicyConfig = SyncValue<RecordingPolicyConfigData>;
ConsumerRequirements recording_requirements();
RecordingPolicyConfig load_recording_policy(sqlite3*, PolicyConfig const&,
                                            ConsumerRequirements const&);
using SyncConfig = std::variant<LegacyConfig, PolicyConfig, RecordingPolicyConfig>;

class SyncConfigRepository {
   public:
    explicit SyncConfigRepository(sqlite3* db, SyncLoadMetrics* metrics = nullptr)
        : db_(db), metrics_(metrics ? metrics : &local_metrics_) {}
    SyncConfigRepository(SyncConfigRepository const&) = delete;
    SyncConfigRepository& operator=(SyncConfigRepository const&) = delete;
    SyncConfigSummary inspect(std::string const& config) const;
    SyncConfig load(std::string const&, ConsumerRequirements const& = {});
    RecordingPolicyConfig load_recording(std::string const&,
                                         ConsumerRequirements const& = recording_requirements());
    LegacyConfig load_legacy(std::string const&, std::string const& consumer);
    PolicyConfig load_policy(std::string const&, ConsumerRequirements const& = {});

   private:
    LegacyConfig legacy(SyncConfigSummary const&);
    PolicyConfig policy(SyncConfigSummary const&, ConsumerRequirements const&);
    sqlite3* db_;
    SyncLoadMetrics local_metrics_;
    SyncLoadMetrics* metrics_;
};
}  // namespace posetrak
