// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/core/recording_clock.hpp>

#include <cmath>
#include <limits>

namespace posetrak {
SyncJobContext SyncJobContext::build_recordings(
    TimeMap const& timeline, std::vector<ProducerBinding> files,
    std::vector<std::shared_ptr<RecordingBindingData const>> recordings,
    ConsumerRequirements requirements) {
    if (recordings.empty())
        throw ProducerBindingError("Recording job has no recording parents", "missing_recording");
    auto representatives = files;
    std::set<std::string> camera_ids;
    for (auto const& f : files)
        camera_ids.insert(f.value().camera_id);
    for (auto const& binding : recordings) {
        if (!binding || !binding->selection || !binding->selection->index ||
            binding->children.empty())
            throw ProducerBindingError("Incomplete recording producer", "producer_identity");
        auto const& selection = *binding->selection;
        auto slices = selection.index->split_range(0, selection.index->frame_count());
        if (binding->children.size() != slices.size() ||
            selection.boundaries.size() + 1 != slices.size() ||
            !camera_ids.insert(selection.camera_id).second ||
            selection.index->frame_count() > std::numeric_limits<int>::max())
            throw ProducerBindingError("Incomplete, ambiguous or oversized recording producer",
                                       "producer_identity");
        std::set<std::string> ids;
        for (auto const& p : binding->children) {
            auto const& child = p.value();
            if (!ids.insert(child.video_id).second || child.camera_id != selection.camera_id)
                throw ProducerBindingError("Recording child camera mismatch", "producer_identity");
            auto part = std::find_if(slices.begin(), slices.end(),
                                     [&](auto const& s) { return s.video_id == child.video_id; });
            if (part == slices.end())
                throw ProducerBindingError("Unknown recording child", "producer_identity");
            auto local = selection.index->locate(selection.index->address(part->global_first));
            if (child.canonical_ledger_id != local.ledger_id ||
                child.index_space_id != local.ledger_id)
                throw ProducerBindingError("Recording child index is not canonical",
                                           "producer_ledger");
        }
        representatives.push_back(binding->children.front());
    }
    auto base = SyncJobContext::build(timeline, representatives, requirements);
    for (auto const& binding : recordings)
        for (auto const& p : binding->children) {
            auto child = SyncJobContext::build(timeline, {p}, requirements);
            if (p.value().owner_id != representatives.front().value().owner_id ||
                child.value().epoch != base.value().epoch)
                throw ProducerBindingError("Recording child observation owner or epoch mismatch",
                                           "owner_mismatch");
        }
    auto data = base.value();
    data.producers = std::move(files);
    data.recording_producers = std::move(recordings);
    return SyncJobContext(std::move(data));
}

RecordingClock SyncJobContext::bind_recording(std::string const& id) const {
    for (auto const& binding : value().recording_producers)
        if (binding->selection->index->address(0).recording_id == id)
            return RecordingClock(*this, binding);
    throw ProducerBindingError("Recording is outside this observation job", "producer_identity");
}

RecordingClock::RecordingClock(SyncJobContext const& context,
                               std::shared_ptr<RecordingBindingData const> binding)
    : binding_(std::move(binding)) {
    TimeMap timeline(context.value().configuration, context.value().config_id);
    for (auto const& p : binding_->children) {
        auto child = SyncJobContext::build(timeline, {p}, context.value().reference_requirements);
        children_.emplace(p.value().video_id, child.bind_video(p.value().video_id));
    }
    Component component{0, 0, {}};
    auto const& selection = *binding_->selection;
    for (auto const& part : selection.index->split_range(0, selection.index->frame_count())) {
        if (part.position && selection.boundaries[part.position - 1].status != "supported") {
            if (!component.pieces.empty())
                components_.push_back(std::move(component));
            component = Component{part.position, part.position, {}};
        }
        component.last_position = part.position;
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (auto const& range : children_.at(part.video_id).support_intervals())
            if (range.value().usable && range.value().shared_bounds_s) {
                lo = std::min(lo, (*range.value().shared_bounds_s)[0]);
                hi = std::max(hi, (*range.value().shared_bounds_s)[1]);
            }
        if (lo <= hi)
            component.pieces.push_back({part, lo, hi});
    }
    if (!component.pieces.empty())
        components_.push_back(std::move(component));
}

RecordingTimeEstimate RecordingClock::time_for_frame(RecordingFrameAddress const& address) const {
    auto local = binding_->selection->index->locate(address);
    return {address, children_.at(local.video_id).time_for_frame(local.local_ordinal)};
}

void RecordingClock::require_transition(RecordingFrameAddress const& a,
                                        RecordingFrameAddress const& b) const {
    auto const& index = *binding_->selection->index;
    index.locate(a);
    index.locate(b);
    auto parts =
        index.split_range(std::min(a.ordinal, b.ordinal), std::max(a.ordinal, b.ordinal) + 1);
    for (std::size_t n = 0; n + 1 < parts.size(); ++n)
        if (selection().boundaries[parts[n].position].status != "supported")
            throw ProducerBindingError("Unsupported recording boundary: " +
                                           selection().boundaries[parts[n].position].reason_code,
                                       "unsupported_boundary");
}

void RecordingClock::require_window(double start, double end) const {
    if (!std::isfinite(start) || !std::isfinite(end) || !(start < end))
        throw ProducerBindingError("Finite ordered recording window required", "invalid_window");
    std::size_t count = 0;
    for (auto const& c : components_) {
        auto lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (auto const& p : c.pieces) {
            lo = std::min(lo, p.lower);
            hi = std::max(hi, p.upper);
        }
        if (lo < end && hi >= start) {
            ++count;
            if ((c.first_position && start < lo) ||
                (c.last_position + 1 <
                     static_cast<std::int64_t>(selection().boundaries.size() + 1) &&
                 end > hi))
                throw ProducerBindingError("Window extends into unsupported recording boundary",
                                           "unsupported_boundary");
        }
    }
    if (count != 1)
        throw ProducerBindingError("Window crosses unsupported or ambiguous recording components",
                                   "unsupported_boundary");
}

RecordingTimeEstimate RecordingClock::unavailable(std::string reason) {
    TimeEstimateData data;
    data.reason = TimingReason(std::move(reason));
    return {std::nullopt, TimeEstimate(std::move(data))};
}

RecordingTimeEstimate RecordingClock::frame_at_time(double seconds, SelectionMode mode) const {
    if (!std::isfinite(seconds))
        return unavailable("unsupported_interval");
    Component const* selected = nullptr;
    for (auto const& c : components_) {
        auto lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (auto const& p : c.pieces) {
            lo = std::min(lo, p.lower);
            hi = std::max(hi, p.upper);
        }
        if (lo <= seconds && seconds <= hi) {
            if (selected)
                return unavailable("ambiguous_time_domain");
            selected = &c;
        }
    }
    if (!selected)
        return unavailable("unsupported_boundary");
    std::optional<RecordingTimeEstimate> best;
    for (auto const& p : selected->pieces) {
        if (mode == SelectionMode::AtOrBefore && seconds < p.lower)
            continue;
        auto estimate = children_.at(p.slice.video_id)
                            .frame_at_time(std::clamp(seconds, p.lower, p.upper), mode);
        if (!estimate.usable() || !estimate.value().producer_ordinal)
            continue;
        auto n = *estimate.value().producer_ordinal;
        if (n < p.slice.local_first || n >= p.slice.local_end)
            throw ProducerBindingError("Inverse child index is outside its chapter",
                                       "producer_identity");
        RecordingTimeEstimate candidate{
            selection().index->address(p.slice.global_first + n - p.slice.local_first), estimate};
        if (mode == SelectionMode::AtOrBefore && *estimate.time_s() > seconds)
            continue;
        if (!best ||
            (mode == SelectionMode::AtOrBefore
                 ? *estimate.time_s() > *best->native.time_s()
                 : std::pair{std::abs(*estimate.time_s() - seconds), candidate.address->ordinal} <
                       std::pair{std::abs(*best->native.time_s() - seconds),
                                 best->address->ordinal}))
            best = std::move(candidate);
    }
    return best ? *best : unavailable("unsupported_interval");
}
}  // namespace posetrak
