# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0
"""Policy timing queries for verified native video ordinals."""

from dataclasses import dataclass

import numpy as np

from posetrak.db.sync_repository import POLICY, SyncConfigRepository
from posetrak.sync.job import ProducerBindingError
from posetrak.sync.values import SupportKind, TimeEstimate


class PolicyFrames:
    def __init__(self, policy):
        self.policy = policy
        self._clock = policy.clock()
        # kept: the map of a policy does not change, a query costs tens of microseconds, and comparing
        # tracklets asks for the same frames many thousands of times
        self._times: dict[str, list[float]] = {}
        self._ordinals: dict[tuple[str, float], int | None] = {}

    def time_of_ordinal(self, video_id: str, ordinal: int) -> TimeEstimate:
        video = self._clock.videos.get(video_id)
        if video is None or not 0 <= ordinal < len(video.ledger.frames):
            return TimeEstimate(False, "frame_address_mismatch")
        return self._clock.time_for_frame(self._clock.address(video_id, ordinal))

    def ordinal_at_time(self, video_id: str, shared_time_s: float) -> TimeEstimate:
        return self._clock.frame_at_time(video_id, shared_time_s)

    def frame_to_global_time(self, ordinal: int, video_id: str) -> float | None:
        if video_id not in self._times:
            if video_id not in self._clock.videos:
                return None
            self._times[video_id] = self._clock.frame_times(video_id)
        times = self._times[video_id]
        if not 0 <= ordinal < len(times):
            return None
        t = times[ordinal]
        return None if t != t else t

    def frame_range(self, video_id: str, t0: float, t1: float) -> tuple[int, int] | None:
        """(first, last) frame ordinal of a video with a time in [t0, t1], or None."""
        self.frame_to_global_time(0, video_id)
        times = np.array(self._times[video_id])
        inside = np.flatnonzero((times >= t0) & (times <= t1))
        return (int(inside[0]), int(inside[-1])) if inside.size else None

    def lookup(self, shared_time_s: float, video_id: str) -> int | None:
        """Native ordinal at a shared time, in the argument order of ``SyncTable.lookup``."""
        key = video_id, shared_time_s
        if key not in self._ordinals:
            estimate = self.ordinal_at_time(video_id, shared_time_s)
            self._ordinals[key] = estimate.frame_address.ordinal if estimate.usable else None
        return self._ordinals[key]


SUPPORT_ORDER = (SupportKind.OBSERVED, SupportKind.PREDICTED, SupportKind.COARSE, SupportKind.UNQUALIFIED)


@dataclass(frozen=True, eq=False)
class CameraTiming:
    """Shared time and support of every native frame of one camera."""

    models: tuple  # the camera's clock models
    times_s: np.ndarray  # per ordinal; NaN where the map gives no time
    kinds: np.ndarray  # per ordinal: index into SUPPORT_ORDER, -1 where no time

    def counts(self, range_s=None, kinds_shown=len(SUPPORT_ORDER)):
        """Return (frames per SUPPORT_ORDER entry, frames without a time).

        *kinds_shown* is larger for a window that has kinds of its own after those of SUPPORT_ORDER.

        With a half-open shared-time range only frames timed inside it are
        counted, and the second value is None: a frame without a time cannot be
        placed in or outside a range.
        """
        kinds, untimed = self.kinds, int((self.kinds < 0).sum())
        if range_s is not None:
            kinds = kinds[(self.times_s >= range_s[0]) & (self.times_s < range_s[1])]
            untimed = None
        return tuple(int((kinds == i).sum()) for i in range(kinds_shown)), untimed

    @property
    def level(self):
        """Timing level: "fine", "coarse" (a clock from the wand's code locks only), "manual" (a person's) or "none"."""
        if not self.models:
            return "none"
        if any(m.source_kind == "manual" for m in self.models):
            return "manual"
        return "coarse" if any("coarse_locks" in m.to_dict() for m in self.models) else "fine"


def detection_ordinals(timing: CameraTiming, camera_label: str, start_s: float,
                       end_s: float) -> tuple[int, ...]:
    """Select a half-open range after validating the entire camera timeline."""
    missing = np.flatnonzero(~np.isfinite(timing.times_s))
    if missing.size:
        ranges = np.split(missing, np.flatnonzero(np.diff(missing) != 1) + 1)
        labels = ", ".join(f"[{r[0]}, {r[-1] + 1})" for r in ranges)
        raise ValueError(f"Camera {camera_label} has no shared time for native ordinal ranges {labels}")
    return tuple(map(int, np.flatnonzero((timing.times_s >= start_s) & (timing.times_s < end_s))))


def shared_range(timings):
    """(earliest, latest) shared time of any timed frame of any camera, or None.

    *timings* maps video ids to ``CameraTiming``.
    """
    finite = [t.times_s[np.isfinite(t.times_s)] for t in timings.values()]
    finite = [t for t in finite if t.size]
    if not finite:
        return None
    return float(min(t.min() for t in finite)), float(max(t.max() for t in finite))


def camera_timing(clock, video_id) -> CameraTiming:
    video = clock.videos[video_id]
    times = np.full(len(video.ledger.frames), np.nan)
    kinds = np.full(len(video.ledger.frames), -1, dtype=np.int8)
    for ordinal in range(len(times)):
        estimate = clock.time_for_frame(clock.address(video_id, ordinal))
        if estimate.usable:
            times[ordinal] = estimate.time_s
            kinds[ordinal] = SUPPORT_ORDER.index(estimate.support_kind)
    return CameraTiming(video.models, times, kinds)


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
