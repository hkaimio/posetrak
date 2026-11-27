# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0
"""Policy timing queries for verified native video ordinals."""

from posetrak.db.sync_repository import POLICY, SyncConfigRepository
from posetrak.sync.job import ProducerBindingError
from posetrak.sync.values import SupportKind, TimeEstimate


class PolicyFrames:
    def __init__(self, policy):
        self.policy = policy
        self._clock = policy.clock()

    def time_of_ordinal(self, video_id: str, ordinal: int) -> TimeEstimate:
        video = self._clock.videos.get(video_id)
        if video is None or not 0 <= ordinal < len(video.ledger.frames):
            return TimeEstimate(False, "frame_address_mismatch")
        return self._clock.time_for_frame(self._clock.address(video_id, ordinal))

    def ordinal_at_time(self, video_id: str, shared_time_s: float) -> TimeEstimate:
        return self._clock.frame_at_time(video_id, shared_time_s)

    def frame_to_global_time(self, ordinal: int, video_id: str) -> float | None:
        estimate = self.time_of_ordinal(video_id, ordinal)
        if estimate.usable and estimate.support_kind in (SupportKind.OBSERVED, SupportKind.PREDICTED):
            return estimate.time_s
        return None


def load_frame_timing(conn, config_id, *, consumer):
    repository = SyncConfigRepository(conn)
    if repository._header(config_id)[1] == POLICY:
        return PolicyFrames(repository.load_policy(config_id))
    return repository.load_legacy(config_id, consumer=consumer).table()


def require_detection_sources(conn, run_id, frames):
    from posetrak.db.detection_producers import DetectionProducerRepository

    row = conn.execute(
        "SELECT shot_id,sync_config_id,status FROM detection_runs WHERE id=?", (run_id,)
    ).fetchone()
    if row is None or tuple(row) != (frames.policy.capture_id, frames.policy.config_id, "complete"):
        raise ProducerBindingError("A completed detection run on the selected policy is required",
                                   code="producer_identity")
    producers = DetectionProducerRepository(conn).load(run_id, frames.policy)
    if not producers:
        raise ProducerBindingError("Missing native producer metadata; legacy detections cannot be promoted",
                                   code="unverified_index_space")
    actual = {p.video_id for p in producers}
    used = {row[0] for row in conn.execute(
        "SELECT DISTINCT shot_video_id FROM detection_keypoints WHERE detection_run_id=?", (run_id,)
    )}
    if not used <= actual:
        raise ProducerBindingError("Missing native producer metadata for detection video",
                                   code="unverified_index_space")
    return producers
