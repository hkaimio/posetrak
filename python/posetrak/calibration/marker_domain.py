# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Headless marker geometry and cross-camera observation values."""
from dataclasses import dataclass, field
import numpy as np

@dataclass
class ObsPoint:
    """One distorted-pixel control-point observation and its source frame ordinal."""
    frame_idx: int
    px: float
    py: float


@dataclass
class ControlPoint:
    name: str
    # distorted pixel observations per camera; solver undistorts before use
    obs: dict[str, ObsPoint] = field(default_factory=dict)
    # if set, this point's 3D position is fixed in the BA
    world_xyz: np.ndarray | None = None


@dataclass
class MarkerGroup:
    """One marker with corner observations grouped by video."""
    marker_id: str
    size: float | None = None  # None = unknown; corners contribute as free points only
    # Dictionary identity is retained for redetection of the solved marker body.
    dictionary: str = "DICT_4X4_50"
    obs: dict[str, dict[int, ObsPoint]] = field(default_factory=dict)  # video_id -> {corner_index: ObsPoint}

    def cameras_observing(self) -> set[str]:
        """video_ids with all 4 corners observed (partial detections don't count)."""
        return {vid for vid, corners in self.obs.items() if len(corners) == 4}

    def as_control_points(self) -> list["ControlPoint"]:
        """Represent this marker's 4 corners as independent free ControlPoints.

        This is how *every* detected marker -- known size or not -- helps
        constrain camera poses during the ordinary SIFT+CP bundle
        adjustment: each corner becomes its own DLT-triangulated free point,
        reusing the existing, unmodified free-CP machinery instead of new
        solver code. A marker observed by fewer than 2 cameras degrades
        gracefully here for free, the same way any other single-observation
        free CP already does (skipped by run_bundle_adjustment's own
        ``len(solved_obs) >= 2`` check) -- no special-casing needed.
        """
        cps = []
        for corner_idx in range(4):
            cp = ControlPoint(name=f"aruco_{self.marker_id}_c{corner_idx}")
            for vid, corners in self.obs.items():
                obs = corners.get(corner_idx)
                if obs is not None:
                    cp.obs[vid] = obs
            cps.append(cp)
        return cps


def marker_local_corners(size: float) -> np.ndarray:
    """Square-marker offsets in top-left, top-right, bottom-right, bottom-left order."""
    half = size / 2.0
    return np.array([
        [-half, half, 0.0],
        [half, half, 0.0],
        [half, -half, 0.0],
        [-half, -half, 0.0],
    ], dtype=np.float64)
