// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/core/sync_job.hpp>

#include <algorithm>
#include <set>

namespace posetrak {
namespace {
TimeEstimate with_producer(TimeEstimate const& estimate, std::optional<std::int64_t> ordinal) {
    auto data = estimate.value();
    data.producer_ordinal = data.frame_address ? ordinal : std::nullopt;
    return TimeEstimate(std::move(data));
}
}  // namespace

SyncJobContext SyncJobContext::build(TimeMap const& timeline,
                                     std::vector<ProducerBinding> producers,
                                     ConsumerRequirements requirements) {
    if (timeline.config_id().empty() || producers.empty())
        throw ProducerBindingError("Configuration and producer set required",
                                   "missing_job_binding");
    for (auto const& capability : timeline.snapshot()->required_capabilities)
        if (std::find(requirements.capabilities.begin(), requirements.capabilities.end(),
                      capability) == requirements.capabilities.end())
            throw SyncLoadError("Consumer lacks required timing capabilities",
                                "unsupported_capability");
    std::set<std::string> videos, cameras;
    std::optional<std::pair<std::string, std::string>> reference;
    std::optional<EmissionEpoch> epoch;
    for (auto const& producer : producers) {
        auto const& p = producer.value();
        if (!videos.insert(p.video_id).second || !cameras.insert(p.camera_id).second)
            throw ProducerBindingError("Exactly one video per selected camera is required",
                                       "ambiguous_producer");
        if (p.owner_id != producers.front().value().owner_id)
            throw ProducerBindingError("One observation owner required per job", "owner_mismatch");
        auto video = timeline.video(p.video_id);
        if (!video || video->camera_id != p.camera_id || p.owner_id.empty() ||
            p.owner_kind != "sequence")
            throw ProducerBindingError("Producer video/camera/owner mismatch", "producer_identity");
        auto const& ledger = video->ledger.value();
        if (p.canonical_ledger_id != ledger.id || p.image_transform_id != ledger.transform_id)
            throw ProducerBindingError("Producer ledger/transform mismatch", "producer_ledger");
        if (p.index_space_id != ledger.id &&
            std::none_of(ledger.translations.begin(), ledger.translations.end(),
                         [&](auto const& space) { return space.value().id == p.index_space_id; }))
            throw ProducerBindingError("Producer index space is unverified",
                                       "unverified_index_space");
        if (p.verification_source != ledger.source_sha256 || !p.verification_method ||
            p.verification_method->empty())
            throw ProducerBindingError("Producer source verification mismatch",
                                       "unverified_source");

        for (auto const& interval : video->intervals) {
            auto const& span = interval.value();
            if (!span.model_id || span.support == SupportKind::Invalid)
                continue;
            bool usable = false;
            for (int frame = span.first_frame; frame < span.end_frame && !usable; ++frame)
                usable =
                    timeline.estimate_frame(timeline.canonical_address(p.video_id, frame)).usable();
            if (!usable)
                continue;
            auto const& model =
                std::find_if(video->models.begin(), video->models.end(), [&](auto const& m) {
                    return m.value().id == *span.model_id;
                })->value();
            auto const& ref = model.reference.value();
            auto pair = std::pair{ref.id, ref.kind};
            if ((reference && *reference != pair) ||
                (requirements.reference_id && *requirements.reference_id != ref.id) ||
                (requirements.reference_kind && *requirements.reference_kind != ref.kind))
                throw SyncReferenceError("Selected cameras have incompatible physical references",
                                         "reference_mismatch");
            reference = std::move(pair);
            auto candidate = ref.epoch;
            if (epoch && *epoch != candidate)
                throw SyncReferenceError("Selected cameras have incompatible emission epochs",
                                         "epoch_mismatch");
            epoch = std::move(candidate);
        }
    }
    if (!epoch)
        epoch = timeline.snapshot()->epoch;
    if (requirements.epoch_id && epoch->epoch_id != EpochIdentity(*requirements.epoch_id))
        throw SyncReferenceError("Required emission epoch mismatch", "epoch_mismatch");
    return SyncJobContext({timeline.config_id(), timeline.snapshot(), std::move(producers), *epoch,
                           std::move(requirements)});
}

BoundFrameClock SyncJobContext::bind_video(std::string const& id) const {
    for (auto const& producer : value().producers)
        if (producer.value().video_id == id)
            return BoundFrameClock(*this, producer);
    throw ProducerBindingError("Video is outside the job producer set", "unknown_job_video");
}

BoundFrameClock::BoundFrameClock(SyncJobContext const& context, ProducerBinding binding)
    : binding_(std::move(binding)),
      evaluator_(context.value().configuration, context.value().config_id) {}

FrameAddress BoundFrameClock::address(std::int64_t ordinal) const {
    auto const& b = binding_.value();
    return FrameAddress({b.video_id, ordinal, b.index_space_id, {}, {}, {}});
}

TimeEstimate BoundFrameClock::time_for_frame(std::int64_t ordinal) const {
    return with_producer(evaluator_.estimate_frame(address(ordinal)), ordinal);
}

TimeEstimate BoundFrameClock::time_for_observation(std::int64_t ordinal,
                                                   ImageLocation const& location) const {
    return with_producer(evaluator_.estimate_observation(address(ordinal), location), ordinal);
}

TimeEstimate BoundFrameClock::frame_at_time(double seconds, SelectionMode mode) const {
    auto const& b = binding_.value();
    auto estimate = evaluator_.estimate_at_time(b.video_id, seconds, mode);
    if (!estimate.frame_address())
        return estimate;
    auto ordinal = estimate.frame_address()->value().ordinal;
    auto const& ledger = evaluator_.video(b.video_id)->ledger.value();
    if (b.index_space_id == ledger.id)
        return with_producer(estimate, ordinal);
    for (auto const& space : ledger.translations)
        if (space.value().id == b.index_space_id)
            for (auto const& row : space.value().rows)
                if (row.canonical_ordinal == ordinal)
                    return with_producer(estimate, row.native.ordinal);
    return estimate;
}

std::vector<FrameSupportRange> BoundFrameClock::support_intervals() const {
    auto const& id = binding_.value().video_id;
    std::vector<FrameSupportRange> ranges;
    std::optional<FrameSupportRangeData> pending;
    for (auto const& row : evaluator_.video(id)->ledger.value().frames) {
        int n = static_cast<int>(row.ordinal);
        auto estimate = evaluator_.estimate_frame(evaluator_.canonical_address(id, n));
        auto const& e = estimate.value();
        if (pending && pending->pts_segment == row.pts_segment && pending->support == e.support &&
            pending->usable == e.usable && pending->reason == e.reason &&
            pending->reference_id == e.reference_id) {
            pending->end_frame = n + 1;
            if (e.usable)
                (*pending->shared_bounds_s)[1] = *e.time_s;
        } else {
            if (pending)
                ranges.emplace_back(std::move(*pending));
            std::optional<std::array<double, 2>> bounds;
            if (e.usable)
                bounds = std::array{*e.time_s, *e.time_s};
            pending = FrameSupportRangeData{n,        n + 1,    row.pts_segment, e.support,
                                            e.usable, e.reason, bounds,          e.reference_id};
        }
    }
    if (pending)
        ranges.emplace_back(std::move(*pending));
    return ranges;
}
}  // namespace posetrak
