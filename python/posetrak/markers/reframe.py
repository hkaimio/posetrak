# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""reframe.py — express a rigid marker body in another body frame.

A marker body (corners of coded markers, centres and normals of reflective dots) is stored in the
frame of its own definition. Choosing another frame, for example one whose axes follow the body's
physical features, changes nothing physical: only the numbers, and the meaning of the body's pose.
With ``[R | o]`` the new frame in the old one (columns of ``R`` are the new axes, ``o`` the new
origin), a point is ``p_old = o + R p_new`` and the pose of the new frame in the world is
``R_world' = R_world R``, ``t_world' = t_world + R_world o``. World positions of every marker are
unchanged when the pose is changed with the frame.

The operation never edits: it returns new YAML texts, which are stored as new rows (marker bodies,
skeletons and placement sets are append-only).
"""
from __future__ import annotations

import dataclasses
import sqlite3
from dataclasses import dataclass

import numpy as np
import yaml

from posetrak.db.manage_marker_body import insert_marker_body
from posetrak.db.manage_skeleton import import_skeleton_str
from posetrak.markers.placements import Row, load_set, write_set


@dataclass(frozen=True)
class Frame:
    """A new frame in the old one: ``p_old = origin + rotation @ p_new``."""

    rotation: np.ndarray   # (3, 3), columns are the new x, y and z axes in old coordinates
    origin: np.ndarray     # (3,), the new origin in old coordinates

    def point(self, p) -> np.ndarray:
        """Old-frame point (or (n, 3) points) in the new frame."""
        return (np.asarray(p, dtype=float) - self.origin) @ self.rotation

    def vector(self, v) -> np.ndarray:
        """Old-frame direction (or (n, 3) directions) in the new frame."""
        return np.asarray(v, dtype=float) @ self.rotation


@dataclass(frozen=True)
class FrameReport:
    """What :func:`frame_from_planes` found, in old-frame numbers."""

    frame: Frame
    normal_angle_deg: float     # angle between the two marker plane normals
    axis_off_perpendicular_deg: float  # how far the axis was from perpendicular to the new z


def plane_of(corners) -> tuple[np.ndarray, np.ndarray]:
    """(centre, unit normal) of the best-fit plane of marker *corners* (4, 3). The normal faces the
    way the marker's corner order (top-left, top-right, bottom-right, bottom-left) does."""
    c = np.asarray(corners, dtype=float)
    centre = c.mean(axis=0)
    normal = np.linalg.svd(c - centre)[2][-1]
    facing = np.cross(c[3] - c[0], c[1] - c[0])
    return centre, normal if normal @ facing >= 0 else -normal


def frame_from_planes(corners_a, corners_b, axis_from, axis_to) -> FrameReport:
    """The frame whose z is the line where the planes of two markers meet and whose y-z plane
    holds the direction *axis_from* to *axis_to* (points in old coordinates).

    z = unit(n_a x n_b); y is the axis direction without its z component; x = y x z; the origin
    is the point of the planes' intersection line nearest to the centre of marker a.

    Raises
    ------
    ValueError
        If the planes are parallel, or the axis is along z.
    """
    ca, na = plane_of(corners_a)
    cb, nb = plane_of(corners_b)
    z = np.cross(na, nb)
    if np.linalg.norm(z) < 1e-6:
        raise ValueError("the two marker planes are parallel: they have no intersection line")
    z /= np.linalg.norm(z)
    axis = np.asarray(axis_to, dtype=float) - np.asarray(axis_from, dtype=float)
    axis /= np.linalg.norm(axis)
    y = axis - (axis @ z) * z
    if np.linalg.norm(y) < 1e-6:
        raise ValueError("the axis is along the planes' intersection line")
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    # the point on both planes with z . p = z . ca
    origin = np.linalg.solve(np.array([na, nb, z]), np.array([na @ ca, nb @ cb, z @ ca]))
    angle = np.degrees(np.arccos(np.clip(abs(na @ nb), 0.0, 1.0)))
    return FrameReport(Frame(np.column_stack([x, y, z]), origin), float(angle),
                       float(np.degrees(np.arcsin(np.clip(abs(axis @ z), 0.0, 1.0)))))


def frame_from_blade(corners_a, corners_b, blade_from, blade_to, ref_point, behind: float) -> FrameReport:
    """The blade-first frame: y is exactly the direction *blade_from* to *blade_to* (two points on
    a straight blade, pointing to its tip) and the origin lies on the line through them, *behind*
    metres toward *blade_from* of *ref_point* measured along y (so the junction of blade and hilt is
    the origin when *ref_point* is *behind* in front of it).

    z is the direction where the two marker planes meet (n_a x n_b) without its y component; x = y x z.
    The blade line is therefore the new Y axis.

    Raises
    ------
    ValueError
        If the planes are parallel, or the blade is along their intersection line.
    """
    na, nb = plane_of(corners_a)[1], plane_of(corners_b)[1]
    z = np.cross(na, nb)
    if np.linalg.norm(z) < 1e-6:
        raise ValueError("the two marker planes are parallel: they have no intersection line")
    z /= np.linalg.norm(z)
    p0, p1 = np.asarray(blade_from, dtype=float), np.asarray(blade_to, dtype=float)
    y = (p1 - p0) / np.linalg.norm(p1 - p0)
    zc = z - (z @ y) * y
    if np.linalg.norm(zc) < 1e-6:
        raise ValueError("the blade is along the planes' intersection line")
    zc /= np.linalg.norm(zc)
    origin = p1 + y * ((np.asarray(ref_point, dtype=float) @ y - behind) - p1 @ y)
    return FrameReport(Frame(np.column_stack([np.cross(y, zc), y, zc]), origin),
                       float(np.degrees(np.arccos(np.clip(abs(na @ nb), 0.0, 1.0)))),
                       float(np.degrees(np.arcsin(np.clip(abs(y @ z), 0.0, 1.0)))))


def _vec(frame: Frame, v) -> list[float]:
    return [float(f"{a:.9g}") for a in frame.vector(v)]


def _pt(frame: Frame, p) -> list[float]:
    return [float(f"{a:.9g}") for a in frame.point(p)]


def reframe_marker_body_yaml(yaml_content: str, frame: Frame, name: str) -> str:
    """The marker body definition in *frame*, as YAML text named *name*. Corners, dot centres and
    explicit normals (and ``up`` and ``symmetry_axis`` where present) are re-expressed; everything
    else is kept."""
    doc = yaml.safe_load(yaml_content)
    doc["name"] = name
    if doc.get("symmetry_axis") is not None:
        doc["symmetry_axis"] = _vec(frame, doc["symmetry_axis"])
    for m in doc.get("markers") or []:
        if m.get("corners") is not None:
            m["corners"] = [_pt(frame, c) for c in m["corners"]]
        if m.get("center") is not None:
            m["center"] = _pt(frame, m["center"])
        for key in ("normal", "up"):
            if m.get(key) is not None:
                m[key] = _vec(frame, m[key])
    return yaml.safe_dump(doc, sort_keys=False)


def reframe_skeleton_yaml(yaml_content: str, frame: Frame, name: str, *,
                          marker_body_definition_id: str | None = None) -> str:
    """The skeleton of a rigid prop (one root joint) in *frame*: marker offsets and normals, and
    the root's locked axis, are re-expressed.

    Raises
    ------
    ValueError
        If the skeleton has more than one joint.
    """
    doc = yaml.safe_load(yaml_content)
    if len(doc["joints"]) != 1:
        raise ValueError("only a skeleton of a rigid prop, with one joint, can be re-expressed")
    doc["name"] = name
    root = doc["joints"][0]
    if (root.get("locked_dofs") or {}).get("axis") is not None:
        root["locked_dofs"]["axis"] = _vec(frame, root["locked_dofs"]["axis"])
    for m in doc.get("markers") or []:
        m["offset"] = _pt(frame, m["offset"])
        if m.get("normal") is not None:
            m["normal"] = _vec(frame, m["normal"])
    doc.pop("generated_from_marker_body", None)
    if marker_body_definition_id is not None:
        doc = {"name": doc.pop("name"), "units": doc.pop("units", "meters"),
               "generated_from_marker_body": marker_body_definition_id, **doc}
    return yaml.safe_dump(doc, sort_keys=False)


def reframe_rows(rows: list[Row], frame: Frame) -> list[Row]:
    """The placement rows with offsets and normals in *frame*; other fields as they were."""
    return [dataclasses.replace(
        r, offset=tuple(float(a) for a in frame.point(r.offset)),
        normal=None if r.normal is None else tuple(float(a) for a in frame.vector(r.normal))) for r in rows]


@dataclass(frozen=True)
class ReframeResult:
    report: FrameReport
    body_id: str
    skeleton_ids: dict[str, str]   # old skeleton id -> new
    set_ids: dict[str, str]        # old placement set id -> new


def reframe_in_session(session: sqlite3.Connection, body_id: str, name: str, markers: tuple[str, str],
                       axis: tuple[str, str], *, origin_behind: tuple[str, float] | None = None,
                       skeleton_ids: list[str] = (), set_ids: list[str] = (),
                       registry: sqlite3.Connection | None = None,
                       object_id: str | None = None) -> ReframeResult:
    """Store *body_id* in the frame of :func:`frame_from_planes` as a new body called *name*, and
    with it the skeletons *skeleton_ids* and the placement sets *set_ids* (each as a new set of the
    same subject whose parent is the old one, with the fit records carried over). The old rows stay.
    With *registry* the body is also stored there; with *object_id* that object is changed to use
    the new body.

    *markers* are the names of the two coded markers whose planes give z; *axis* the names of two
    dots, the axis pointing from the first to the second. Without *origin_behind* the frame is that
    of :func:`frame_from_planes`; with ``(dot, distance)`` it is the blade-first frame of
    :func:`frame_from_blade`, *axis* being the two dots on the blade (first to second = toward the
    tip) and the origin *distance* metres behind *dot* along y.
    """
    old_yaml = session.execute("SELECT yaml_content FROM marker_body_definitions WHERE id=?", (body_id,)).fetchone()
    if old_yaml is None:
        raise ValueError(f"the session has no marker body {body_id}")
    entries = {m["name"]: m for m in yaml.safe_load(old_yaml[0])["markers"]}
    try:
        corners = entries[markers[0]]["corners"], entries[markers[1]]["corners"]
        centres = entries[axis[0]]["center"], entries[axis[1]]["center"]
        if origin_behind is None:
            report = frame_from_planes(*corners, *centres)
        else:
            report = frame_from_blade(*corners, *centres, entries[origin_behind[0]]["center"], origin_behind[1])
    except KeyError as exc:
        raise ValueError(f"the body has no marker {exc.args[0]} with corners or a centre") from exc
    frame = report.frame
    with session:
        new_body = insert_marker_body(session, reframe_marker_body_yaml(old_yaml[0], frame, name), name=name,
                                      source=f"reframe of {body_id}")
        new_yaml = session.execute("SELECT yaml_content FROM marker_body_definitions WHERE id=?",
                                   (new_body,)).fetchone()[0]
        if registry is not None:
            insert_marker_body(registry, new_yaml, name=name, source=f"reframe of {body_id}")
            registry.commit()
        if object_id is not None:
            if session.execute("UPDATE capture_objects SET marker_body_definition_id=? WHERE id=?",
                               (new_body, object_id)).rowcount != 1:
                raise ValueError(f"the session has no object {object_id}")
    new_skeletons: dict[str, str] = {}

    def skeleton(old: str) -> str:
        if old not in new_skeletons:
            text, old_name = session.execute("SELECT yaml_content, name FROM skeletons WHERE id=?",
                                             (old,)).fetchone()
            new_skeletons[old] = import_skeleton_str(
                session, reframe_skeleton_yaml(text, frame, name, marker_body_definition_id=new_body),
                name=name, source=f"reframe of skeleton {old}")
        return new_skeletons[old]

    for old in skeleton_ids:
        skeleton(old)
    new_sets: dict[str, str] = {}
    for old in set_ids:
        head, rows = load_set(session, old)
        inputs = session.execute(
            "SELECT camera_instance_id, tracklet_id, first_frame, last_frame, marker_name FROM marker_fit_inputs"
            " WHERE set_id=? AND detection_run_id=?", (old, head.detection_run_id)).fetchall()
        range_ = None if head.time_start_s is None else (head.time_start_s, head.time_end_s)
        new_sets[old] = write_set(
            session, head.subject_id, "edit", skeleton(head.base_skeleton_id), reframe_rows(rows, frame),
            name=f"{head.name} in {name}", note=f"set {old} in the frame of {name}", parent_id=old,
            pose_run_id=head.pose_run_id, detection_run_id=head.detection_run_id, truth_id=head.truth_id,
            time_range=range_, fit_inputs=[tuple(r) for r in inputs])
    return ReframeResult(report, new_body, new_skeletons, new_sets)
