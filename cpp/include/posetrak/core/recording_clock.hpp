// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <posetrak/core/chapter_boundary.hpp>
#include <posetrak/core/recording_index.hpp>
#include <posetrak/core/sync_job.hpp>

#include <map>

namespace posetrak {
struct RecordingSelectionData {
    std::string camera_id;
    std::shared_ptr<RecordingIndex const> index;
    std::vector<BoundaryDecision> boundaries;
};
struct RecordingBindingData {
    std::shared_ptr<RecordingSelectionData const> selection;
    std::vector<ProducerBinding> children;
};
struct RecordingTimeEstimate {
    std::optional<RecordingFrameAddress> address;
    TimeEstimate native;
};

/// Worker-local evaluators; the manifest, proof selection and child snapshots are immutable.
class RecordingClock {
   public:
    RecordingClock(SyncJobContext const&, std::shared_ptr<RecordingBindingData const>);
    RecordingTimeEstimate time_for_frame(RecordingFrameAddress const&) const;
    RecordingTimeEstimate frame_at_time(double, SelectionMode = SelectionMode::Nearest) const;
    void require_window(double start, double end) const;
    void require_transition(RecordingFrameAddress const&, RecordingFrameAddress const&) const;
    RecordingSelectionData const& selection() const { return *binding_->selection; }

   private:
    struct Piece {
        RecordingSlice slice;
        double lower, upper;
    };
    struct Component {
        std::int64_t first_position, last_position;
        std::vector<Piece> pieces;
    };
    std::shared_ptr<RecordingBindingData const> binding_;
    std::map<std::string, BoundFrameClock> children_;
    std::vector<Component> components_;
    static RecordingTimeEstimate unavailable(std::string);
};
}  // namespace posetrak
