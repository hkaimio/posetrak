# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Legacy manual anchors and their compatibility interpolation."""

from dataclasses import dataclass
from warnings import deprecated
import bisect
import logging

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SyncPoint:
    """One sync anchor: a (frame, timestamp) pair for a single camera video."""

    camera_instance_id: str
    shot_video_id: str
    video_frame: int
    timestamp_s: float


@dataclass(frozen=True)
class SyncAnchorObservation:
    """One video's observation of a shared sync event."""

    id: str
    sync_anchor_id: str
    shot_video_id: str
    video_frame: int
    subframe: float = 0.0


class SyncTable:
    """Piecewise-linear timestamp → frame index mapping for each shot video.

    Mirrors the lookup algorithm used by visualize_tracking.py but indexed
    by ``shot_video_id`` rather than camera label.
    """

    def __init__(
        self,
        points: list[SyncPoint],
        fps_by_video: dict[str, float],
    ) -> None:
        # Build per-video sorted anchor lists
        self._tables: dict[str, tuple[list[float], list[int], float]] = {}
        grouped: dict[str, list[SyncPoint]] = {}
        for pt in points:
            grouped.setdefault(pt.shot_video_id, []).append(pt)

        for vid_id, pts in grouped.items():
            pts_sorted = sorted(pts, key=lambda p: p.timestamp_s)
            timestamps = [p.timestamp_s for p in pts_sorted]
            frames = [p.video_frame for p in pts_sorted]
            fps = fps_by_video.get(vid_id, 0.0)
            self._tables[vid_id] = (timestamps, frames, fps)

    @deprecated("Use SyncJobContext.bind_video and BoundFrameClock for new callers", category=None)
    def lookup(self, timestamp_s: float, shot_video_id: str) -> int | None:
        """Return the video frame index for *shot_video_id* at *timestamp_s*.

        Uses the local fps of the enclosing anchor interval rather than the
        globally stored fps so that per-segment drift is handled correctly.
        Returns ``None`` if no sync data is available for this video.
        """
        if shot_video_id not in self._tables:
            return None
        timestamps, frames, fps = self._tables[shot_video_id]
        if not timestamps:
            return None

        idx = bisect.bisect_right(timestamps, timestamp_s)

        if len(timestamps) == 1:
            anchor_ts, anchor_frame = timestamps[0], frames[0]
            local_fps = fps
        elif idx == 0:
            anchor_ts, anchor_frame = timestamps[0], frames[0]
            dt = timestamps[1] - timestamps[0]
            local_fps = (frames[1] - frames[0]) / dt if dt > 0 else fps
        elif idx >= len(timestamps):
            anchor_ts, anchor_frame = timestamps[-1], frames[-1]
            dt = timestamps[-1] - timestamps[-2]
            local_fps = (frames[-1] - frames[-2]) / dt if dt > 0 else fps
        else:
            anchor_ts, anchor_frame = timestamps[idx - 1], frames[idx - 1]
            dt = timestamps[idx] - timestamps[idx - 1]
            local_fps = (frames[idx] - frames[idx - 1]) / dt if dt > 0 else fps

        if local_fps > 0:
            frame = anchor_frame + round((timestamp_s - anchor_ts) * local_fps)
            return frame
        # No usable fps: snap to nearest anchor
        if idx == 0:
            return frames[0]
        if idx >= len(timestamps):
            return frames[-1]
        if abs(timestamps[idx] - timestamp_s) < abs(timestamps[idx - 1] - timestamp_s):
            return frames[idx]
        return frames[idx - 1]

    @deprecated("Use SyncJobContext.bind_video and BoundFrameClock for new callers", category=None)
    def frame_to_global_time(self, frame_idx: int, shot_video_id: str) -> float | None:
        """Return the approximate global timestamp for a local frame index.

        Uses the local fps of the enclosing anchor interval (same as ``lookup``)
        so that per-segment drift is handled correctly.
        Returns ``None`` if no sync data is available for the video.
        """
        if shot_video_id not in self._tables:
            return None
        timestamps, frames, fps = self._tables[shot_video_id]
        if not timestamps:
            return None

        if len(frames) == 1:
            anchor_ts, anchor_frame = timestamps[0], frames[0]
            local_fps = fps
        else:
            # Bisect on frame index to find the enclosing interval.
            # frames is sorted by timestamp; for well-formed sync data it is
            # also monotonically increasing in frame index.
            idx = bisect.bisect_right(frames, frame_idx)
            if idx == 0:
                anchor_ts, anchor_frame = timestamps[0], frames[0]
                dt = timestamps[1] - timestamps[0]
                local_fps = (frames[1] - frames[0]) / dt if dt > 0 else fps
            elif idx >= len(frames):
                anchor_ts, anchor_frame = timestamps[-1], frames[-1]
                dt = timestamps[-1] - timestamps[-2]
                local_fps = (frames[-1] - frames[-2]) / dt if dt > 0 else fps
            else:
                anchor_ts, anchor_frame = timestamps[idx - 1], frames[idx - 1]
                dt = timestamps[idx] - timestamps[idx - 1]
                local_fps = (frames[idx] - frames[idx - 1]) / dt if dt > 0 else fps

        if local_fps <= 0:
            _log.debug(
                "frame_to_global_time vid=%.8s frame=%d -> anchor_ts=%.4f (no fps)",
                shot_video_id,
                frame_idx,
                anchor_ts,
            )
            return float(anchor_ts)

        t = float(anchor_ts) + (frame_idx - anchor_frame) / local_fps
        _log.debug(
            "frame_to_global_time vid=%.8s frame=%d anchor=(%.4f, %d) local_fps=%.4f -> t=%.4f",
            shot_video_id,
            frame_idx,
            anchor_ts,
            anchor_frame,
            local_fps,
            t,
        )
        return t

    def video_ids(self) -> list[str]:
        return list(self._tables.keys())

    def time_range(self) -> tuple[float, float] | None:
        """Return (min_timestamp, max_timestamp) across all videos, or None if empty."""
        all_ts: list[float] = []
        for timestamps, _frames, _fps in self._tables.values():
            all_ts.extend(timestamps)
        if not all_ts:
            return None
        return (min(all_ts), max(all_ts))


@dataclass(frozen=True, slots=True)
class LegacyVideo:
    video_id: str
    capture_id: str | None
    camera_id: str | None
    file_path: str | None
    fps: float | None


@dataclass(frozen=True, slots=True)
class LegacyRecord:
    columns: tuple[str, ...]
    values: tuple[object, ...]

    def __getitem__(self, key):
        return self.values[self.columns.index(key)] if isinstance(key, str) else self.values[key]

    def __iter__(self):
        return iter(self.values)

    def keys(self):
        return self.columns
