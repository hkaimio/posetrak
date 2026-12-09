# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""joint.py — several subjects over the same dots.

A person holding an object shares the pictures of their dots, so proposals and the review put the
slots of all of them side by side: a tracklet gets at most one slot among them. A slot is then
named by a *key*: its marker name, or ``<subject>/<marker>`` where several of the subjects have a
marker of that name. A joint is named ``<subject id>:<joint>``, since two skeletons share bone
names.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

_MISSING = np.full((4, 4), np.nan)


def slot_keys(slots: dict[str, list[str]], names: dict[str, str]) -> dict[tuple[str, str], str]:
    """(subject id, marker name) -> key, for the marker names of each subject in *slots*; *names*
    are the subjects'."""
    count = Counter(marker for markers in slots.values() for marker in markers)
    return {(subject, marker): marker if count[marker] == 1 else f"{names[subject]}/{marker}"
            for subject, markers in slots.items() for marker in markers}


def joint_key(subject_id: str, joint: str) -> str:
    return f"{subject_id}:{joint}"


class JointPose:
    """The joint frames of several tracked subjects as of one skeleton.

    Stands in for a :class:`posetrak.markers.bones.BodyPose` where only :meth:`joint_frames` is
    used. At a time one subject's run has no pose for, its frames are NaN, so that its slots are
    not visible there.
    """

    def __init__(self, poses: dict, joints: dict[str, set[str]]) -> None:
        """*poses* is a BodyPose per subject id, *joints* the joints asked of each."""
        self.poses, self.joints = poses, joints

    def joint_frames(self, t: float) -> dict[str, np.ndarray] | None:
        found = {subject: pose.joint_frames(t) for subject, pose in self.poses.items()}
        if all(frames is None for frames in found.values()):
            return None
        return {joint_key(subject, j): _MISSING if frames is None else frames[j]
                for subject, frames in found.items() for j in self.joints[subject]}
