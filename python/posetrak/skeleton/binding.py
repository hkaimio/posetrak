# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""binding.py — whether a skeleton has a marker for the keypoints of a pose sequence.

Mirrors the binding rule of the C++ ``SessionReader::load_observations`` for one question: does any marker
of the skeleton bind to any slot of the sequence's keypoint manifest? A run that binds nothing would only
fail later with "all keypoints filtered out"; :func:`missing_pose_models` lets the command line name the
missing pose model before it starts the tracker.
"""
from __future__ import annotations

import sqlite3

import yaml

from posetrak.detection.pose_models import COCO133_HAND_BASE, HAND21_NAMES, HAND_SIDE


def missing_pose_models(conn: sqlite3.Connection, sequence_id: str, skeleton_yaml: str) -> list[str] | None:
    """The pose models of the sequence's manifest if the skeleton binds none of its slots, else None.

    None is also returned for a sequence without manifest rows, whose layout is the implied COCO-133 one
    that the tracker reads itself.
    """
    rows = conn.execute(
        "SELECT obs_source, keypoint_idx, name, source FROM pose_sequence_keypoints WHERE sequence_id = ?",
        (sequence_id,),
    ).fetchall()
    if not rows:
        return None
    markers = yaml.safe_load(skeleton_yaml).get("markers") or []
    landmarks = {m["landmark"] for m in markers if m.get("landmark")}
    coco_ids = {m["openpose_keypoint"] for m in markers if m.get("openpose_keypoint") is not None}
    for obs_source, idx, name, source in rows:
        if name in landmarks or (":" not in name and f"{source}:{name}" in landmarks):
            return None
        if source == "coco133" and obs_source not in ("hand_l", "hand_r") and idx in coco_ids:
            return None
        if source == "hand21" and obs_source in ("hand_l", "hand_r"):
            side = "left" if obs_source == "hand_l" else "right"
            if COCO133_HAND_BASE[side] + idx in coco_ids:
                return None
    return sorted({source for *_, source in rows})


def unfed_markers(conn: sqlite3.Connection, sequence_id: str, markers: list[dict]) -> set[str]:
    """Names of the markerless keypoint markers that no slot of the sequence can feed.

    *markers* are skeleton marker mappings (``name``, ``landmark``, ``openpose_keypoint``, ``track``). A marker
    with a ``track`` is a physical one and is never listed. Empty for a sequence whose primary row has no
    manifest, which has the implied COCO layout. A hand row without manifest rows has the implied COCO-133 hand
    slots, if the sequence holds such a row.
    """
    rows = conn.execute(
        "SELECT obs_source, keypoint_idx, name, source FROM pose_sequence_keypoints "
        "WHERE sequence_id = ? AND obs_source != 'kp_candidates'",
        (sequence_id,),
    ).fetchall()
    layers = {r[0] for r in rows}
    if not layers - set(HAND_SIDE):
        return set()
    names: set[str] = set()
    coco_ids: set[int] = set()
    for obs_source, idx, name, source in rows:
        names.add(name if ":" in name else f"{source}:{name}")
        if obs_source not in HAND_SIDE:
            if source == "coco133":
                coco_ids.add(idx)
        elif source == "hand21":
            coco_ids.add(COCO133_HAND_BASE[HAND_SIDE[obs_source]] + idx)
    for obs_source, side in HAND_SIDE.items():
        if obs_source not in layers and conn.execute(
            "SELECT 1 FROM pose_observations WHERE sequence_id = ? AND source IN (?, ?) LIMIT 1",
            (sequence_id, obs_source, f"{obs_source}.refined"),
        ).fetchone():
            coco_ids.update(range(COCO133_HAND_BASE[side], COCO133_HAND_BASE[side] + len(HAND21_NAMES)))
    return {m["name"] for m in markers
            if not m.get("track") and m.get("landmark") not in names and m.get("openpose_keypoint") not in coco_ids}


def missing_pose_model_message(models: list[str]) -> str:
    return (f"The skeleton has no marker bound to the keypoints of this sequence (pose model: {', '.join(models)}). "
            f"Add the pose model's markers to the skeleton with 'posetrak skeleton compose --base SKELETON "
            f"--marker-set {models[0]}', or track the sequence with a skeleton that has them.")
