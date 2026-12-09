// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace posetrak {
struct RecordingNativeFrame {
    std::int64_t pts, time_base_num, time_base_den, pts_segment;
    bool operator==(RecordingNativeFrame const&) const = default;
};
struct RecordingChapter {
    std::string video_id, ledger_id, transform_id;
    std::vector<RecordingNativeFrame> frames;
};
struct RecordingFrameAddress {
    std::string recording_id, index_space_id;
    std::int64_t ordinal;
    bool operator==(RecordingFrameAddress const&) const = default;
};
struct ChapterFrameAddress {
    std::string video_id, ledger_id;
    std::int64_t local_ordinal;
    RecordingNativeFrame native;
    std::string transform_id;
    bool operator==(ChapterFrameAddress const&) const = default;
};
struct RecordingSlice {
    std::int64_t position;
    std::string video_id;
    std::int64_t local_first, local_end, global_first, global_end;
};

/// Exact number-only mapping over a prevalidated, immutable recording snapshot.
class RecordingIndex {
   public:
    RecordingIndex(std::string recording_id, std::string index_space_id,
                   std::vector<RecordingChapter> chapters)
        : id_(std::move(recording_id)),
          space_(std::move(index_space_id)),
          chapters_(std::move(chapters)) {
        check(!id_.empty() && !space_.empty() && !chapters_.empty());
        for (std::size_t n = 0; n < chapters_.size(); ++n) {
            auto& c = chapters_[n];
            check(!c.video_id.empty() && !c.ledger_id.empty() && !c.transform_id.empty() &&
                  !c.frames.empty() && !positions_.contains(c.video_id));
            starts_.push_back(count_);
            check(c.frames.size() <=
                  static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max() - count_));
            count_ += static_cast<std::int64_t>(c.frames.size());
            positions_[c.video_id] = n;
            std::int64_t domain = -1;
            for (auto& f : c.frames) {
                check(f.time_base_num > 0 && f.time_base_den > 0 && f.pts_segment >= 0 &&
                      f.pts_segment >= domain);
                auto divisor = std::gcd(f.time_base_num, f.time_base_den);
                f.time_base_num /= divisor;
                f.time_base_den /= divisor;
                domain = f.pts_segment;
            }
        }
    }
    std::int64_t frame_count() const { return count_; }
    RecordingFrameAddress address(std::int64_t n) const {
        check(n >= 0 && n < count_);
        return {id_, space_, n};
    }
    ChapterFrameAddress locate(RecordingFrameAddress const& a) const {
        check(a.recording_id == id_ && a.index_space_id == space_);
        address(a.ordinal);
        auto p = static_cast<std::size_t>(
            std::upper_bound(starts_.begin(), starts_.end(), a.ordinal) - starts_.begin() - 1);
        auto const& c = chapters_[p];
        auto n = a.ordinal - starts_[p];
        return {c.video_id, c.ledger_id, n, c.frames[static_cast<std::size_t>(n)], c.transform_id};
    }
    RecordingFrameAddress camera_address(ChapterFrameAddress const& a) const {
        auto it = positions_.find(a.video_id);
        check(it != positions_.end());
        auto p = it->second;
        check(a.local_ordinal >= 0 &&
              static_cast<std::uint64_t>(a.local_ordinal) < chapters_[p].frames.size());
        auto result = address(starts_[p] + a.local_ordinal);
        check(locate(result) == a);
        return result;
    }
    std::vector<RecordingSlice> split_range(std::int64_t first, std::int64_t end) const {
        check(first >= 0 && first <= end && end <= count_);
        std::vector<RecordingSlice> result;
        if (first == end)
            return result;
        auto p = static_cast<std::size_t>(std::upper_bound(starts_.begin(), starts_.end(), first) -
                                          starts_.begin() - 1);
        for (; p < chapters_.size() && starts_[p] < end; ++p) {
            auto a = std::max(first, starts_[p]);
            auto b =
                std::min(end, starts_[p] + static_cast<std::int64_t>(chapters_[p].frames.size()));
            result.push_back({static_cast<std::int64_t>(p), chapters_[p].video_id, a - starts_[p],
                              b - starts_[p], a, b});
        }
        return result;
    }

   private:
    static void check(bool condition) {
        if (!condition)
            throw std::invalid_argument("Invalid recording frame address or map");
    }
    std::string id_, space_;
    std::vector<RecordingChapter> chapters_;
    std::vector<std::int64_t> starts_;
    std::map<std::string, std::size_t> positions_;
    std::int64_t count_ = 0;
};
}  // namespace posetrak
