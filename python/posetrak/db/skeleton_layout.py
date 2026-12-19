# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""skeleton_layout.py — Parse skeleton YAML and provide state-vector indexing + FK.

This module mirrors the C++ SkeletonLayout class for use in Python analysis scripts.
It parses the skeleton YAML, assigns DOF indices to joints (including prismatic
scale-group followers), and provides:

  - decode_state_blob()     : bytes → dict with pos, quat, joint_angles, velocities
  - compute_marker_positions(): decoded state → {marker_name: world_pos_3d}
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def _euler_zyx_to_rot(angles: np.ndarray) -> np.ndarray:
    """[z, y, x] radians → R = Rx(x) @ Ry(y) @ Rz(z)."""
    z, y, x = float(angles[0]), float(angles[1]), float(angles[2])
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    return np.array([
        [cy * cz,             -cy * sz,              sy   ],
        [sx * sy * cz + cx * sz, -sx * sy * sz + cx * cz, -sx * cy],
        [-cx * sy * cz + sx * sz,  cx * sy * sz + sx * cz,  cx * cy],
    ])


def _axis_angle_to_rot(vec: np.ndarray) -> np.ndarray:
    """Rodrigues: vec = axis * angle → 3×3 rotation matrix."""
    angle = float(np.linalg.norm(vec))
    if angle < 1e-10:
        return np.eye(3)
    ax = vec / angle
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    x, y, z = ax
    return np.array([
        [t * x * x + c,   t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c,   t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c  ],
    ])


def _quat_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Unit quaternion [w, x, y, z] → 3×3 rotation matrix."""
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-10:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z),  2 * (x * y - w * z),   2 * (x * z + w * y)],
        [2 * (x * y + w * z),    1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),    2 * (y * z + w * x),   1 - 2 * (x * x + y * y)],
    ])


def _axis_angle_to_quat(vec: np.ndarray) -> tuple[float, float, float, float]:
    """Axis-angle vector → (w, x, y, z) quaternion."""
    angle = float(np.linalg.norm(vec))
    if angle < 1e-10:
        return 1.0, 0.0, 0.0, 0.0
    ax = vec / angle
    half = angle / 2.0
    s = math.sin(half)
    return math.cos(half), s * ax[0], s * ax[1], s * ax[2]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class JointInfo:
    name: str
    joint_type: str          # 'revolute', 'spherical', 'fixed', 'prismatic', 'root'
    state_index: int         # index into joint_angles portion of state vector (-1 if no slot)
    storage_dof: int         # storage slots in state vector (0 for followers / fixed)
    is_scale_follower: bool  # True if this prismatic shares a leader's state slot
    active_mask: list        # which of [x,y,z] are free DOFs (for SPHERICAL)
    axis: np.ndarray         # for revolute: rotation axis
    offset: np.ndarray       # translation from parent in parent frame
    rest_orientation: np.ndarray  # ZYX euler [z,y,x] radians
    bone_tip_offset: np.ndarray   # for visualization
    parent: Optional[str]


@dataclass
class MarkerInfo:
    name: str
    parent: str
    local_pos: np.ndarray    # 3-vector in parent joint frame
    openpose_keypoint: Optional[int]  # COCO keypoint ID
    track: Optional[str] = None       # input track of a physical marker
    landmark: Optional[str] = None    # model-qualified keypoint name, e.g. 'soma77:LeftHand'


# ---------------------------------------------------------------------------
# SkeletonLayout
# ---------------------------------------------------------------------------

class SkeletonLayout:
    """Parses skeleton YAML and provides DOF indexing and FK computation."""

    def __init__(self, yaml_content: str):
        data = yaml.safe_load(yaml_content)
        self._joints: list[JointInfo] = []
        self._joint_by_name: dict[str, JointInfo] = {}
        self._markers: list[MarkerInfo] = []
        self._n_dof: int = 0
        self._root_name: str = ""

        self._parse(data)

    def _parse(self, data: dict) -> None:
        joints_data = data.get("joints", [])

        # ---- Build scale_group maps ----
        scale_group_joints: dict[str, str] = {}   # joint_name → group_name
        scale_group_limits: dict[str, list] = {}  # group_name → [min, max]
        for sg in data.get("scale_groups", []):
            gname = sg["name"]
            limits = sg.get("limits", [0.0, 1.0])
            scale_group_limits[gname] = limits
            for jn in sg.get("joints", []):
                scale_group_joints[jn] = gname

        # ---- Track scale group leaders ----
        # group_name → state_index of the leader prismatic
        scale_group_leader_idx: dict[str, int] = {}

        n_dof = 0

        for jd in joints_data:
            name = jd["name"]
            parent = jd.get("parent") or None
            jtype = jd.get("type", "ball").lower()

            offset_raw = jd.get("offset") or [0.0, 0.0, 0.0]
            offset = np.array(offset_raw, dtype=float)

            ori_raw = jd.get("orientation") or [0.0, 0.0, 0.0]
            rest_orientation = np.array(ori_raw, dtype=float)

            tip_raw = jd.get("bone_tip_offset")
            bone_tip = np.array(tip_raw, dtype=float) if tip_raw else np.zeros(3)

            axis_raw = jd.get("axis")
            axis = np.array(axis_raw, dtype=float) if axis_raw else np.array([1.0, 0.0, 0.0])

            # ---- Insert prismatic for scale group if applicable ----
            if name in scale_group_joints and parent is not None:
                gname = scale_group_joints[name]
                pris_name = f"prismatic_{name}"
                if gname not in scale_group_leader_idx:
                    # First time: this is the leader
                    leader_idx = n_dof
                    scale_group_leader_idx[gname] = leader_idx
                    pris_info = JointInfo(
                        name=pris_name,
                        joint_type="prismatic",
                        state_index=leader_idx,
                        storage_dof=1,
                        is_scale_follower=False,
                        active_mask=[True],
                        axis=np.array([1.0, 0.0, 0.0]),
                        offset=np.zeros(3),
                        rest_orientation=np.zeros(3),
                        bone_tip_offset=np.zeros(3),
                        parent=parent,
                    )
                    n_dof += 1
                else:
                    # Follower: shares the leader's state index
                    leader_idx = scale_group_leader_idx[gname]
                    pris_info = JointInfo(
                        name=pris_name,
                        joint_type="prismatic",
                        state_index=leader_idx,
                        storage_dof=0,
                        is_scale_follower=True,
                        active_mask=[True],
                        axis=np.array([1.0, 0.0, 0.0]),
                        offset=np.zeros(3),
                        rest_orientation=np.zeros(3),
                        bone_tip_offset=np.zeros(3),
                        parent=parent,
                    )
                self._joints.append(pris_info)
                self._joint_by_name[pris_name] = pris_info

            # ---- Process the joint itself ----
            if parent is None:
                # Root joint: no state slot
                jinfo = JointInfo(
                    name=name,
                    joint_type="root",
                    state_index=-1,
                    storage_dof=0,
                    is_scale_follower=False,
                    active_mask=[],
                    axis=axis,
                    offset=offset,
                    rest_orientation=rest_orientation,
                    bone_tip_offset=bone_tip,
                    parent=None,
                )
                self._root_name = name
            elif jtype in ("fixed",):
                jinfo = JointInfo(
                    name=name,
                    joint_type="fixed",
                    state_index=-1,
                    storage_dof=0,
                    is_scale_follower=False,
                    active_mask=[],
                    axis=axis,
                    offset=offset,
                    rest_orientation=rest_orientation,
                    bone_tip_offset=bone_tip,
                    parent=parent,
                )
            elif jtype == "revolute":
                jinfo = JointInfo(
                    name=name,
                    joint_type="revolute",
                    state_index=n_dof,
                    storage_dof=1,
                    is_scale_follower=False,
                    active_mask=[True],
                    axis=axis,
                    offset=offset,
                    rest_orientation=rest_orientation,
                    bone_tip_offset=bone_tip,
                    parent=parent,
                )
                n_dof += 1
            elif jtype in ("ball", "spherical"):
                # Determine active DOFs from limits
                limits = jd.get("limits", {})
                active_mask = []
                for axis_key in ("x", "y", "z"):
                    if axis_key in limits:
                        lmin, lmax = limits[axis_key]
                        locked = abs(lmax - lmin) <= 1e-4
                        active_mask.append(not locked)
                    else:
                        active_mask.append(True)
                jinfo = JointInfo(
                    name=name,
                    joint_type="spherical",
                    state_index=n_dof,
                    storage_dof=3,  # ALWAYS 3, even if some DOFs locked
                    is_scale_follower=False,
                    active_mask=active_mask,
                    axis=axis,
                    offset=offset,
                    rest_orientation=rest_orientation,
                    bone_tip_offset=bone_tip,
                    parent=parent,
                )
                n_dof += 3
            elif jtype == "prismatic":
                # Standalone prismatic (not scale-group) — treat as fixed
                jinfo = JointInfo(
                    name=name,
                    joint_type="prismatic",
                    state_index=-1,
                    storage_dof=0,
                    is_scale_follower=False,
                    active_mask=[],
                    axis=axis,
                    offset=offset,
                    rest_orientation=rest_orientation,
                    bone_tip_offset=bone_tip,
                    parent=parent,
                )
            else:
                # Unknown type — treat as fixed
                jinfo = JointInfo(
                    name=name,
                    joint_type="fixed",
                    state_index=-1,
                    storage_dof=0,
                    is_scale_follower=False,
                    active_mask=[],
                    axis=axis,
                    offset=offset,
                    rest_orientation=rest_orientation,
                    bone_tip_offset=bone_tip,
                    parent=parent,
                )

            self._joints.append(jinfo)
            self._joint_by_name[name] = jinfo

        self._n_dof = n_dof
        self._main_slots = self._main_group_slots(data, joints_data)

        # ---- Parse markers ----
        for md in data.get("markers", []):
            mname = md["name"]
            mparent = md.get("parent", "")
            offset_raw = md.get("offset") or [0.0, 0.0, 0.0]
            local_pos = np.array(offset_raw, dtype=float)
            coco_id = md.get("openpose_keypoint")
            self._markers.append(MarkerInfo(
                name=mname,
                parent=mparent,
                local_pos=local_pos,
                openpose_keypoint=coco_id,
                track=md.get("track"),
                landmark=md.get("landmark"),
            ))

    def _main_group_slots(self, data: dict, joints_data: list) -> np.ndarray:
        """Full-layout state slots of the ``main`` group's DOFs, in the group layout's order.

        The tracker's group layout (C++ ``SkeletonLayout::from_groups``) walks the joints in
        skeleton order and keeps those named in the ``main`` group's ``joints`` list, or, when
        the skeleton has no ``main`` group entry, those whose own ``group`` is ``main``.

        Args:
            data: Parsed skeleton YAML.
            joints_data: Its ``joints`` list.

        Returns:
            Slot indices, ascending; empty when the skeleton defines no ``main`` group.
        """
        main = next((g for g in data.get("groups") or [] if g.get("name") == "main"), None)
        if main is not None:
            names = set(main.get("joints") or [])
        else:
            names = {jd["name"] for jd in joints_data if jd.get("group") == "main"}
        slots: list[int] = []
        for ji in self._joints:
            if ji.name in names and ji.state_index >= 0 and not ji.is_scale_follower:
                slots.extend(range(ji.state_index, ji.state_index + ji.storage_dof))
        return np.array(slots, dtype=int)

    # -----------------------------------------------------------------------
    # Public properties
    # -----------------------------------------------------------------------

    @property
    def n_dof(self) -> int:
        return self._n_dof

    @property
    def joints(self) -> list:
        return [j for j in self._joints if j.joint_type not in ("root", "fixed")]

    @property
    def bone_pairs(self) -> list[tuple[str, str]]:
        """Return (parent_name, child_name) joint pairs for skeleton line drawing.

        Prismatic joints (bone-length scale groups) are skipped; their children
        connect directly to the nearest non-prismatic ancestor.
        """
        pairs = []
        for ji in self._joints:
            if ji.parent is None or ji.joint_type == "prismatic":
                continue
            parent_name = ji.parent
            while parent_name:
                p_ji = self._joint_by_name.get(parent_name)
                if p_ji is None or p_ji.joint_type != "prismatic":
                    break
                parent_name = p_ji.parent
            if parent_name and parent_name in self._joint_by_name:
                pairs.append((parent_name, ji.name))
        return pairs

    @property
    def bone_tips(self) -> dict[str, np.ndarray]:
        """End of each joint's bone, in the joint's own frame, for joints that have a bone.

        A bone ends at the origin of the child that continues it: the child whose offset points
        most nearly along ``bone_tip_offset``, if within about 25 degrees of it. A skeleton
        whose offsets were calibrated keeps the template's tip offsets, so the two can differ
        by several centimetres (a calibrated shin starts 5 cm beyond the thigh's tip offset);
        the child's origin is where the next bone actually starts. A joint without such a
        child (a hand's end, a foot) ends at its ``bone_tip_offset``.

        Returns:
            Joint name to the bone's end point (3,), metres; joints with a zero
            ``bone_tip_offset`` are left out.
        """
        children: dict[str, list[np.ndarray]] = {}
        for ji in self._joints:
            if ji.joint_type == "prismatic":
                continue
            parent = ji.parent
            # A scale group's slider sits at its parent's origin with no rotation of its own.
            while (parent in self._joint_by_name and self._joint_by_name[parent].joint_type == "prismatic"
                   and not np.any(self._joint_by_name[parent].offset)):
                parent = self._joint_by_name[parent].parent
            if parent:
                children.setdefault(parent, []).append(ji.offset)
        tips = {}
        for ji in self._joints:
            tip = ji.bone_tip_offset
            if ji.joint_type == "prismatic" or not np.any(tip):
                continue
            u = tip / np.linalg.norm(tip)
            best = max(children.get(ji.name, []), default=None,
                       key=lambda o: o @ u / (np.linalg.norm(o) + 1e-12))
            if best is not None and best @ u > 0.9 * np.linalg.norm(best):
                tip = best
            tips[ji.name] = tip
        return tips

    @property
    def markers(self) -> list:
        return [
            {"name": m.name, "parent": m.parent, "local_pos": m.local_pos,
             "openpose_keypoint": m.openpose_keypoint, "track": m.track,
             "landmark": m.landmark}
            for m in self._markers
        ]

    def root_joint_name(self) -> str:
        return self._root_name

    # -----------------------------------------------------------------------
    # State blob decoding
    # -----------------------------------------------------------------------

    def decode_state_blob(self, blob: bytes) -> dict:
        """Decode a little-endian float64 state blob.

        Returns dict with keys:
          pos         : np.ndarray shape (3,)   root position
          axis_angle  : np.ndarray shape (3,)   root orientation as axis-angle
          quat        : np.ndarray shape (4,)   [w, x, y, z]
          joint_angles: dict {joint_name: np.ndarray shape (3,)} — angle_x/y/z
          root_vel    : np.ndarray shape (3,)
          root_angvel : np.ndarray shape (3,)
          joint_vels  : dict {joint_name: np.ndarray shape (3,)}

        A run whose hand groups got no observation stores only the ``main`` group's state
        (``12 + 2 * n_main`` doubles); it is expanded to the full layout with every other joint
        at rest (zero angle, zero velocity). Any other size is refused.

        Raises:
            ValueError: The blob is neither a full nor a main-group-only state.
        """
        n = self._n_dof
        expected = (12 + 2 * n) * 8
        values = np.frombuffer(blob, dtype="<f8") if len(blob) % 8 == 0 else None
        m = len(self._main_slots)
        if len(blob) == (12 + 2 * m) * 8 and 0 < m < n:
            full = np.zeros(12 + 2 * n)
            full[:6] = values[:6]
            full[6 + self._main_slots] = values[6 : 6 + m]
            full[6 + n : 12 + n] = values[6 + m : 12 + m]
            full[12 + n + self._main_slots] = values[12 + m :]
            values = full
        elif len(blob) != expected:
            raise ValueError(
                f"State blob size mismatch: got {len(blob)} bytes, "
                f"expected {expected} (n_dof={n})"
            )

        pos = values[0:3].copy()
        axis_angle_raw = values[3:6].copy()

        # Convert axis-angle → quaternion
        w, x, y, z = _axis_angle_to_quat(axis_angle_raw)
        quat = np.array([w, x, y, z])

        joint_angles_flat = values[6 : 6 + n].copy()
        root_vel = values[6 + n : 9 + n].copy()
        root_angvel = values[9 + n : 12 + n].copy()
        joint_vels_flat = values[12 + n : 12 + 2 * n].copy()

        # Map flat arrays to per-joint dicts
        joint_angles: dict[str, np.ndarray] = {}
        joint_vels: dict[str, np.ndarray] = {}

        for ji in self._joints:
            if ji.state_index < 0 or ji.is_scale_follower:
                continue
            if ji.joint_type in ("spherical",) or (ji.joint_type == "ball"):
                ang = joint_angles_flat[ji.state_index : ji.state_index + 3]
                vel = joint_vels_flat[ji.state_index : ji.state_index + 3]
                joint_angles[ji.name] = ang.copy()
                joint_vels[ji.name] = vel.copy()
            elif ji.joint_type in ("revolute", "prismatic"):
                a = joint_angles_flat[ji.state_index]
                v = joint_vels_flat[ji.state_index]
                joint_angles[ji.name] = np.array([a, 0.0, 0.0])
                joint_vels[ji.name] = np.array([v, 0.0, 0.0])

        return {
            "pos": pos,
            "axis_angle": axis_angle_raw,
            "quat": quat,
            "joint_angles": joint_angles,
            "root_vel": root_vel,
            "root_angvel": root_angvel,
            "joint_vels": joint_vels,
        }

    # -----------------------------------------------------------------------
    # Forward kinematics
    # -----------------------------------------------------------------------

    def compute_joint_transforms(self, decoded_state: dict) -> dict[str, np.ndarray]:
        """Compute 4×4 world transforms for all joints via FK.

        Parameters
        ----------
        decoded_state:
            Output of decode_state_blob().

        Returns
        -------
        dict mapping joint_name → 4×4 homogeneous transform (world frame).
        """
        pos = decoded_state["pos"]
        quat = decoded_state["quat"]
        joint_angles = decoded_state["joint_angles"]

        transforms: dict[str, np.ndarray] = {}

        def process(ji: JointInfo) -> np.ndarray:
            if ji.name in transforms:
                return transforms[ji.name]

            T = np.eye(4)

            if ji.joint_type == "root":
                w, x, y, z = quat
                R_quat = _quat_to_rot(w, x, y, z)
                R_rest = _euler_zyx_to_rot(ji.rest_orientation)
                T[:3, :3] = R_quat @ R_rest
                T[:3, 3] = pos
            else:
                parent_ji = self._joint_by_name.get(ji.parent)
                if parent_ji is None:
                    T_parent = np.eye(4)
                else:
                    T_parent = process(parent_ji)

                R_rest = _euler_zyx_to_rot(ji.rest_orientation)
                jtype = ji.joint_type

                if jtype == "spherical":
                    angles = joint_angles.get(ji.name, np.zeros(3))
                    R_anim = _axis_angle_to_rot(angles)
                elif jtype == "revolute":
                    angles = joint_angles.get(ji.name, np.zeros(3))
                    R_anim = _axis_angle_to_rot(ji.axis * angles[0])
                else:
                    # fixed, prismatic — identity animation
                    R_anim = np.eye(3)

                T[:3, :3] = R_rest @ R_anim
                T[:3, 3] = ji.offset
                T = T_parent @ T

            transforms[ji.name] = T
            return T

        for ji in self._joints:
            process(ji)

        return transforms

    def compute_marker_positions(self, decoded_state: dict) -> dict[str, np.ndarray]:
        """Compute world-space marker positions via FK.

        Parameters
        ----------
        decoded_state:
            Output of decode_state_blob().

        Returns
        -------
        dict mapping marker_name → world position np.ndarray shape (3,).
        """
        transforms = self.compute_joint_transforms(decoded_state)
        result: dict[str, np.ndarray] = {}

        for m in self._markers:
            T = transforms.get(m.parent)
            if T is None:
                continue
            world_pos = T[:3, :3] @ m.local_pos + T[:3, 3]
            result[m.name] = world_pos

        return result

    # -----------------------------------------------------------------------
    # Helpers for CSV-compatible output
    # -----------------------------------------------------------------------

    def decoded_to_root_pose_row(self, step: int, timestamp: float, decoded: dict) -> dict:
        """Convert decoded state to a root_pose.csv-compatible dict."""
        pos = decoded["pos"]
        quat = decoded["quat"]
        vel = decoded["root_vel"]
        angvel = decoded["root_angvel"]
        return {
            "frame": step,
            "timestamp": timestamp,
            "pos_x": pos[0], "pos_y": pos[1], "pos_z": pos[2],
            "quat_w": quat[0], "quat_x": quat[1], "quat_y": quat[2], "quat_z": quat[3],
            "vel_x": vel[0], "vel_y": vel[1], "vel_z": vel[2],
            "omega_x": angvel[0], "omega_y": angvel[1], "omega_z": angvel[2],
        }

    def decoded_to_joint_angle_rows(self, step: int, timestamp: float, decoded: dict) -> list:
        """Convert decoded state to joint_angles.csv-compatible list of dicts.

        Scale followers are skipped. Each joint produces one row per DOF group.
        """
        rows = []
        joint_angles = decoded["joint_angles"]
        joint_vels = decoded["joint_vels"]

        for ji in self._joints:
            if ji.is_scale_follower:
                continue
            if ji.state_index < 0:
                continue
            if ji.joint_type not in ("spherical", "revolute", "prismatic"):
                continue

            angles = joint_angles.get(ji.name, np.zeros(3))
            vels = joint_vels.get(ji.name, np.zeros(3))

            rows.append({
                "frame": step,
                "timestamp": timestamp,
                "joint_name": ji.name,
                "angle_x": float(angles[0]),
                "angle_y": float(angles[1]),
                "angle_z": float(angles[2]),
                "velocity_x": float(vels[0]),
                "velocity_y": float(vels[1]),
                "velocity_z": float(vels[2]),
            })

        return rows

    # -----------------------------------------------------------------------
    # Covariance diagonal decoding
    # -----------------------------------------------------------------------

    def decode_cov_diag(self, blob: bytes) -> dict:
        """Decode a cov_diag blob into per-joint angle and velocity std deviations.

        The error-state layout mirrors the C++ UKF error-state vector:
          [root_pos(3), root_ori(3), joint_pos(K), root_vel(3), root_angvel(3), joint_vel(K)]
        where K = total active joint DOF count (sum over non-fixed joints).

        Returns a dict with:
          root_pos_std   : np.ndarray(3)  — position std dev [m]
          root_ori_std   : np.ndarray(3)  — orientation std dev [rad]
          root_vel_std   : np.ndarray(3)
          root_angvel_std: np.ndarray(3)
          joint_angle_std: {joint_name: np.ndarray(3)} — std dev for [x,y,z];
                           inactive axes carry 0.0
          joint_vel_std  : {joint_name: np.ndarray(3)}
        """
        values = np.sqrt(np.maximum(
            np.frombuffer(blob, dtype="<f8"), 0.0
        ))  # sqrt(variance) = std dev; clamp negatives from numerical noise

        root_n = 6  # root pos(3) + ori(3) in error state
        total = len(values)
        # total = 2*(root_n + K)  →  K = total/2 - root_n
        K = total // 2 - root_n

        root_pos_std = values[0:3].copy()
        root_ori_std = values[3:6].copy()
        joint_pos_flat = values[6:6 + K].copy()
        root_vel_std = values[6 + K:6 + K + 3].copy()
        root_angvel_std = values[6 + K + 3:6 + K + 6].copy()
        joint_vel_flat = values[6 + K + 6:6 + 2 * K + 6].copy()

        joint_angle_std: dict[str, np.ndarray] = {}
        joint_vel_std: dict[str, np.ndarray] = {}

        error_idx = 0
        for ji in self._joints:
            if ji.joint_type in ("root", "fixed") or ji.state_index < 0 or ji.is_scale_follower:
                continue

            if ji.joint_type == "revolute":
                active_count = 1
                pos_std = np.array([
                    joint_pos_flat[error_idx] if error_idx < len(joint_pos_flat) else 0.0,
                    0.0, 0.0,
                ])
                vel_std = np.array([
                    joint_vel_flat[error_idx] if error_idx < len(joint_vel_flat) else 0.0,
                    0.0, 0.0,
                ])
            elif ji.joint_type in ("spherical",):
                active_count = int(sum(ji.active_mask))
                pos_std = np.zeros(3)
                vel_std = np.zeros(3)
                partial = 0
                for axis_i, active in enumerate(ji.active_mask[:3]):
                    if active:
                        if error_idx + partial < len(joint_pos_flat):
                            pos_std[axis_i] = joint_pos_flat[error_idx + partial]
                        if error_idx + partial < len(joint_vel_flat):
                            vel_std[axis_i] = joint_vel_flat[error_idx + partial]
                        partial += 1
            elif ji.joint_type == "prismatic":
                active_count = 1
                pos_std = np.array([
                    joint_pos_flat[error_idx] if error_idx < len(joint_pos_flat) else 0.0,
                    0.0, 0.0,
                ])
                vel_std = np.array([
                    joint_vel_flat[error_idx] if error_idx < len(joint_vel_flat) else 0.0,
                    0.0, 0.0,
                ])
            else:
                continue

            joint_angle_std[ji.name] = pos_std
            joint_vel_std[ji.name] = vel_std
            error_idx += active_count

        return {
            "root_pos_std": root_pos_std,
            "root_ori_std": root_ori_std,
            "root_vel_std": root_vel_std,
            "root_angvel_std": root_angvel_std,
            "joint_angle_std": joint_angle_std,
            "joint_vel_std": joint_vel_std,
        }

    def decoded_cov_to_joint_std_rows(self, step: int, timestamp: float,
                                      decoded_cov: dict) -> list:
        """Convert decoded covariance to per-joint std-dev rows.

        Each row: frame, timestamp, joint_name, std_x, std_y, std_z,
                  vel_std_x, vel_std_y, vel_std_z
        """
        rows = []
        for name, pos_std in decoded_cov["joint_angle_std"].items():
            vel_std = decoded_cov["joint_vel_std"].get(name, np.zeros(3))
            rows.append({
                "frame": step,
                "timestamp": timestamp,
                "joint_name": name,
                "std_x": float(pos_std[0]),
                "std_y": float(pos_std[1]),
                "std_z": float(pos_std[2]),
                "vel_std_x": float(vel_std[0]),
                "vel_std_y": float(vel_std[1]),
                "vel_std_z": float(vel_std[2]),
            })
        return rows
