# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Compatibility surfaces that retain policy enforcement and legacy provenance."""

from warnings import deprecated
from dataclasses import replace
from .time_map import FrameAddress, ImageLocation, TimeEstimate
from .values import TimingUncertainty


class PolicySyncTable:
    def __init__(self, timeline):
        self.timeline = timeline
        self.policy_aware = True

    @deprecated("Use SyncJobContext.bind_video and BoundFrameClock for new callers", category=None)
    def lookup(self, timestamp_s, shot_video_id, *, selection="nearest", index_space_id=None):
        if index_space_id != self.ledger(shot_video_id)["id"]:
            raise ValueError(
                "unverified_frame_index_space: select frames using the canonical decoder ledger"
            )
        estimate = self.timeline.frame_at_time(shot_video_id, timestamp_s, selection=selection)
        return estimate.frame_address["ordinal"] if estimate.usable else None

    @deprecated("Use SyncJobContext.bind_video and BoundFrameClock for new callers", category=None)
    def frame_to_global_time(self, frame_idx, shot_video_id, *, index_space_id=None):
        if index_space_id is None:
            raise ValueError(
                "unverified_frame_index_space: optical/policy observations need producer index metadata"
            )
        estimate = self.timeline.time_for_frame(
            FrameAddress(shot_video_id, frame_idx, index_space_id)
        )
        return estimate.time_s if estimate.usable else None

    def video_ids(self):
        return list(self.timeline.videos)

    def time_range(self):
        times = []
        for video_id, video in self.timeline.videos.items():
            for interval in video.get("intervals", []):
                for ordinal in (interval["first_frame"], interval["end_frame"] - 1):
                    estimate = self.timeline.time_for_frame(
                        self.timeline.address(video_id, ordinal)
                    )
                    if estimate.usable:
                        times.append(estimate.time_s)
        return (min(times), max(times)) if times else None

    def ledger(self, video_id):
        return self.timeline.videos[video_id]["ledger"]


class LegacyTimeMapAdapter:
    """Structured access without retroactively certifying an old anchor map."""

    def __init__(self, table):
        self.table = table

    def time_for_frame(self, address, *, policy=None):
        if address.index_space_id != "legacy-unverified":
            return TimeEstimate(False, "unverified_frame_index_space")
        time = self.table.frame_to_global_time(address.ordinal, address.video_id)
        return TimeEstimate(
            time is not None,
            "legacy_unqualified",
            frame_address=address,
            time_s=time,
            reference_kind="legacy-unspecified",
            support="legacy",
            evidence="legacy_anchor",
            uncertainty=TimingUncertainty(
                wire_json='{"systematic_status":"unknown"}', evaluated=True
            ),
        )

    def time_for_observation(self, address, location, *, policy=None):
        estimate = self.time_for_frame(address)
        return replace(
            estimate,
            usable=False,
            reason="temporal_reference_unknown",
            candidate_time_s=estimate.time_s,
            time_s=None,
        )

    def frame_at_time(self, video_id, shared_time, *, selection="nearest", **kwargs):
        if selection != "nearest":
            return TimeEstimate(False, "legacy_selection_mode_unsupported")
        ordinal = self.table.lookup(shared_time, video_id)
        if ordinal is None:
            return TimeEstimate(False, "unsupported_interval")
        estimate = self.time_for_frame(FrameAddress(video_id, ordinal, "legacy-unverified"))
        return replace(estimate, selection_offset_s=estimate.time_s - shared_time)
