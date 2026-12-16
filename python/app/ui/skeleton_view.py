# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A tracking run's skeleton drawn as an armature, in an orbitable 3-D view and over camera images.

One painter routine (:func:`paint_scene`) draws for both: only the camera differs. The 3-D view
(:class:`SkeletonView3D`) uses a pinhole camera that the mouse moves (drag: orbit, right drag:
pan, wheel: zoom, double click: back to the subject). The person view's camera cells use each
real camera's calibration, distortion included, so the skeleton lands where the tracker put it
in the raw frame. Primitives are depth-sorted and drawn with QPainter (painter's algorithm),
which needs no 3-D library and keeps a few hundred primitives per frame well within
interactive rates; sorting whole primitives instead of pixels can draw two bones that cut into
each other in the wrong order where they meet.

A subject may also carry a skinned body mesh (:mod:`app.ui.body_model`), drawn see-through
over the armature.

The armature has an octahedral bone from each joint to the start of the child that continues
it (:attr:`SkeletonLayout.bone_tips`), oriented by the joint's frame so it shows the roll, and one
shaded ball at each joint, where a bone's end meets the next bone's start.

Markers and keypoints are coloured by kind (:data:`KIND_COLOURS`): body keypoints, hand
keypoints and markers (reflective dots, ArUco corners).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF, QRadialGradient
from PySide6.QtWidgets import QWidget

from posetrak.db.skeleton_layout import SkeletonLayout

_NEAR = 0.05  # m; points closer to a camera than this are not drawn

KIND_COLOURS = {
    "body": QColor(255, 200, 0),
    "hand": QColor(255, 80, 200),
    "marker": QColor(0, 200, 255),
}
_BONE = QColor(170, 175, 190)


@dataclass
class ViewCamera:
    """A camera that maps world points to image pixels.

    Attributes:
        R: World-to-camera rotation (3, 3).
        t: World-to-camera translation (3,), metres.
        K: Camera matrix (3, 3) of the image drawn on: the raw image when *dist* is set.
        size: Image width and height in pixels.
        dist: Distortion coefficients of the raw image, or None for a pinhole camera.
        fisheye: Whether *dist* is of OpenCV's fisheye model.
    """

    R: np.ndarray
    t: np.ndarray
    K: np.ndarray
    size: tuple[int, int]
    dist: np.ndarray | None = None
    fisheye: bool = False

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels and depths of world points.

        Args:
            X: World points (n, 3), metres.

        Returns:
            Pixels (n, 2) and depths along the optical axis (n,). A pixel of a point behind
            the near plane is meaningless; callers drop it by its depth.
        """
        X = np.asarray(X, float).reshape(-1, 3)
        depth = X @ self.R[2] + self.t[2]
        if self.dist is None:
            Xc = X @ self.R.T + self.t
            z = np.where(depth > _NEAR, depth, 1.0)[:, None]
            return (Xc[:, :2] / z) @ self.K[:2, :2].T + self.K[:2, 2], depth
        rvec = cv2.Rodrigues(self.R)[0]
        project = cv2.fisheye.projectPoints if self.fisheye else cv2.projectPoints
        px, _ = project(X.reshape(-1, 1, 3), rvec, self.t.reshape(3, 1), self.K, self.dist)
        return px.reshape(-1, 2), depth

    def centre(self) -> np.ndarray:
        """Camera centre in world coordinates."""
        return -self.R.T @ self.t


def orbit_camera(target: np.ndarray, yaw: float, pitch: float, distance: float,
                 size: tuple[int, int]) -> ViewCamera:
    """A pinhole camera looking at *target* from a point on a Z-up sphere around it.

    Args:
        target: Point looked at, world metres.
        yaw: Azimuth of the eye around Z, radians.
        pitch: Elevation of the eye above the XY plane, radians.
        distance: Eye to target, metres.
        size: Image width and height in pixels.

    Returns:
        The camera, with a vertical field of view of about 58 degrees.
    """
    eye = target + distance * np.array([math.cos(pitch) * math.cos(yaw),
                                        math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    z = (target - eye) / distance
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(z, x), z])
    f = 0.9 * size[1]
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
    return ViewCamera(R, -R @ eye, K, size)


# ---------------------------------------------------------------------------
# Primitives and drawing
# ---------------------------------------------------------------------------

def _octahedron(T: np.ndarray, tip: np.ndarray) -> list[np.ndarray]:
    """The eight triangles (3, 3) of an armature bone from the origin of *T* to its *tip*.

    Each triangle's corners run counter-clockwise seen from outside, so ``paint_scene`` can
    skip the ones facing away.

    The bone's waist lies a tenth of the way along it, its corners on the joint frame's axes
    that are most nearly perpendicular to the bone, so the bone shows the joint's roll.
    """
    length = float(np.linalg.norm(tip))
    u = tip / length
    side = T[:3, :3] @ np.eye(3)[int(np.argmin(np.abs(tip)))]
    v = side - u * (side @ (T[:3, :3] @ u))
    v /= np.linalg.norm(v)
    u = T[:3, :3] @ u
    w = np.cross(u, v)
    head, tail = T[:3, 3], T[:3, 3] + u * length
    waist = [head + 0.1 * length * (u + d) for d in (v, w, -v, -w)]
    centre = head + 0.1 * length * u
    tris = []
    for end in (head, tail):
        for i in range(4):
            tri = np.array([end, waist[i], waist[(i + 1) % 4]])
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            tris.append(tri if n @ (tri.mean(0) - centre) > 0 else tri[::-1].copy())
    return tris


def skeleton_primitives(layout: SkeletonLayout, tips: dict[str, np.ndarray],
                        transforms: dict[str, np.ndarray], *, armature: bool = True,
                        marker_kinds: dict[str, str] | None = None) -> list[tuple]:
    """Depth-sortable primitives of a posed skeleton.

    Args:
        layout: The skeleton.
        tips: End of each joint's bone in its own frame (``SkeletonLayout.bone_tips``).
        transforms: World transform of each joint (``SkeletonLayout.compute_joint_transforms``).
        armature: Include the octahedral bones and joint spheres.
        marker_kinds: Kind (a key of :data:`KIND_COLOURS`) of each marker to include, by name;
            markers not in it are left out.

    Returns:
        Tuples ``("tri", (3, 3) corners, colour)`` or ``("ball", (1, 3) centre, radius, colour)``.
    """
    prims = []
    if armature:
        # One ball per joint: a bone's tail is usually its child's head, so the ends are merged
        # by position (to the millimetre), and the ball takes the larger of the bones' radii.
        balls: dict[tuple, tuple[np.ndarray, float]] = {}
        for name, T in transforms.items():
            tip = tips.get(name)
            if tip is None:
                continue
            prims += [("tri", tri, _BONE) for tri in _octahedron(T, tip)]
            r = 0.07 * float(np.linalg.norm(tip))
            for end in (T[:3, 3], T[:3, :3] @ tip + T[:3, 3]):
                key = tuple(np.round(end * 1000).astype(int))
                if key not in balls or balls[key][1] < r:
                    balls[key] = (end, r)
        prims += [("ball", end[None], r, _BONE) for end, r in balls.values()]
    for m in layout.markers if marker_kinds else ():
        kind = marker_kinds.get(m["name"])
        T = transforms.get(m["parent"])
        if kind is not None and T is not None:
            prims.append(("ball", (T[:3, :3] @ m["local_pos"] + T[:3, 3])[None], 0.012,
                          KIND_COLOURS[kind]))
    return prims


def floor_lines(centre: np.ndarray, half: float = 3.0, step: float = 0.5) -> list[np.ndarray]:
    """Grid lines (2, 3) on the floor z = 0, *step* apart within *half* of *centre*."""
    c = np.round(np.asarray(centre[:2]) / step) * step
    lines = []
    for o in np.arange(-half, half + step / 2, step):
        lines.append(np.array([[c[0] + o, c[1] - half, 0], [c[0] + o, c[1] + half, 0]]))
        lines.append(np.array([[c[0] - half, c[1] + o, 0], [c[0] + half, c[1] + o, 0]]))
    return lines


def frustum_lines(cam: ViewCamera, depth: float = 0.3) -> list[np.ndarray]:
    """Edges (2, 3) of a camera's viewing pyramid, *depth* metres deep."""
    w, h = cam.size
    rays = np.linalg.inv(cam.K) @ np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1]], float)
    C = cam.centre()
    corners = (cam.R.T @ (rays * depth)).T + C
    return [np.array([C, k]) for k in corners] + [np.array([corners[i], corners[(i + 1) % 4]])
                                                   for i in range(4)]


def _pen(colour: QColor, width: float) -> QPen:
    """A pen *width* device pixels wide whatever the painter's scale (camera cells draw scaled)."""
    pen = QPen(colour, width)
    pen.setCosmetic(True)
    return pen


def _polyline(painter: QPainter, cam: ViewCamera, line: np.ndarray, samples: int = 24) -> None:
    """Draw a straight 3-D line as the curve a distorting camera sees, clipped at the near plane."""
    pts = line[0] + np.linspace(0, 1, samples)[:, None] * (line[1] - line[0])
    px, depth = cam.project(pts)
    path, pen_down = QPainterPath(), False
    for (x, y), d in zip(px, depth):
        if d <= _NEAR:
            pen_down = False
        elif pen_down:
            path.lineTo(x, y)
        else:
            path.moveTo(x, y)
            pen_down = True
    painter.drawPath(path)


def _shade(colour: QColor, k: float) -> QColor:
    return QColor(int(colour.red() * k), int(colour.green() * k), int(colour.blue() * k), colour.alpha())


def _sphere_brush(centre: QPointF, r: float, colour: QColor) -> QRadialGradient:
    """A brush that shades a disc of radius *r* at *centre* as a sphere lit from the upper left.

    Args:
        centre: The disc's centre, in the painter's coordinates.
        r: The disc's radius, in the painter's coordinates.
        colour: The sphere's colour.

    Returns:
        A radial gradient from a highlight off the centre to a dark rim.
    """
    g = QRadialGradient(centre, r, centre + QPointF(-0.35 * r, -0.35 * r))
    g.setColorAt(0.0, _shade(colour, 1.0).lighter(150))
    g.setColorAt(0.5, colour)
    g.setColorAt(1.0, _shade(colour, 0.35))
    return g


def paint_scene(painter: QPainter, cam: ViewCamera, prims: list[tuple],
                lines: list[tuple[np.ndarray, QColor]] = (),
                labels: list[tuple[np.ndarray, str]] = ()) -> None:
    """Draw lines, then depth-sorted primitives far to near, as camera *cam* sees them.

    The painter may be scaled: everything is placed in the camera's image pixels.

    Args:
        painter: Active painter whose coordinates are the camera's image pixels.
        cam: The camera.
        prims: From ``skeleton_primitives``.
        lines: World lines (2, 3) and their colours, drawn first and not sorted.
        labels: Texts drawn at world points.
    """
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    for line, colour in lines:
        painter.setPen(_pen(colour, 1))
        _polyline(painter, cam, line)
    for point, text in labels:
        px, d = cam.project(point)
        if d[0] > _NEAR:
            painter.setPen(QColor(230, 230, 230))
            painter.drawText(QPointF(*px[0]) + QPointF(4, -4), text)
    if not prims:
        return
    eye = cam.centre()
    f = cam.K[0, 0]
    # Points, depths and shading of all primitives at once: per-primitive numpy calls cost
    # several times more than the drawing itself.
    counts = np.array([len(p[1]) for p in prims])
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    all_px, all_depth = cam.project(np.concatenate([p[1] for p in prims]))
    mean_depth = np.add.reduceat(all_depth, starts) / counts
    visible = np.minimum.reduceat(all_depth, starts) > _NEAR
    # A ball sorts by its front surface, which is what the bones beside it meet: by its centre,
    # the near halves of the bone ends inside it would draw over it.
    radius = np.array([p[2] if p[0] == "ball" else 0.0 for p in prims])
    sort_depth = mean_depth - radius
    shade = np.ones(len(prims))
    tris = np.flatnonzero(counts == 3)
    if len(tris):
        pts = np.stack([prims[i][1] for i in tris])
        n = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
        view = eye - pts.mean(1)
        facing = (n * view).sum(1) / (np.linalg.norm(n, axis=1) * np.linalg.norm(view, axis=1) + 1e-12)
        shade[tris] = 0.35 + 0.65 * np.clip(facing, 0, 1)
        # A bone is a closed convex solid: its faces turned away are hidden by its own near
        # faces. Drawing them anyway lets the depth order of the two groups flip as the view
        # turns, which flickers.
        visible[tris[facing <= 0]] = False
    for i in sorted(np.flatnonzero(visible), key=lambda i: -sort_depth[i]):
        p = prims[i]
        colour = p[-1]
        px = all_px[starts[i]: starts[i] + counts[i]].tolist()
        painter.setPen(_pen(_shade(colour, 0.5), 0.6))
        if p[0] == "tri":
            painter.setBrush(_shade(colour, shade[i]))
            painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in px]))
        else:
            r = max(p[2] * f / mean_depth[i], 1.5)
            painter.setBrush(_sphere_brush(QPointF(*px[0]), r, colour))
            painter.drawEllipse(QPointF(*px[0]), r, r)
    painter.setBrush(Qt.BrushStyle.NoBrush)


# ---------------------------------------------------------------------------
# A run's subjects and cameras
# ---------------------------------------------------------------------------

@dataclass
class Subject:
    """One subject (person or object) of a tracking run.

    Attributes:
        layout: Its skeleton.
        states: Tracker state blob by ``tracking_results.tracker_step``.
        marker_kinds: Kind (a key of :data:`KIND_COLOURS`) of each marker whose prediction is
            shown, by marker name; markers the run had no observations for are left out.
        body: A body mesh fitted to the skeleton (``body_model.BodyRig``), or None.
    """

    layout: SkeletonLayout
    states: dict[int, bytes]
    marker_kinds: dict[str, str] = field(default_factory=dict)
    body: object = None

    def __post_init__(self):
        self.tips = self.layout.bone_tips

    def transforms(self, step: int) -> dict[str, np.ndarray] | None:
        """World transform (4, 4) of every joint at tracker step *step*, or None without a state."""
        blob = self.states.get(step)
        return None if blob is None else self.layout.compute_joint_transforms(
            self.layout.decode_state_blob(blob))


@dataclass
class TrackedScene:
    """What the armature views of one tracking run draw.

    Attributes:
        subjects: The run's subjects; the first is the one the view is about.
        cameras: Camera label and its projection into the raw (distorted) video image, by
            ``camera_instances.id``.
    """

    subjects: list[Subject]
    cameras: dict[str, tuple[str, ViewCamera]] = field(default_factory=dict)

    def __post_init__(self):
        self._cache: tuple | None = None
        self._body_cache: tuple | None = None

    def bodies(self, step: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """Posed body meshes, (vertices, faces), of the subjects that have one at step *step*.

        The last call's are reused, since every camera view draws the same step.
        """
        if self._body_cache is None or self._body_cache[0] != step:
            meshes = []
            for s in self.subjects:
                T = s.transforms(step) if s.body is not None else None
                if T is not None:
                    meshes.append((s.body.skin(T), s.body.model.faces))
            self._body_cache = (step, meshes)
        return self._body_cache[1]

    def primitives(self, step: int, *, armature: bool = True,
                   kinds: frozenset[str] = frozenset()) -> list[tuple]:
        """Primitives of every subject at tracker step *step*.

        Args:
            step: Tracker step.
            armature: Include the bones.
            kinds: Kinds of marker predictions to include.

        Returns:
            Primitives for :func:`paint_scene`; the last call's are reused, since every camera
            view draws the same step.
        """
        key = (step, armature, kinds)
        if self._cache is None or self._cache[0] != key:
            prims = []
            for s in self.subjects:
                T = s.transforms(step)
                if T is not None:
                    shown = {n: k for n, k in s.marker_kinds.items() if k in kinds}
                    prims += skeleton_primitives(s.layout, s.tips, T, armature=armature,
                                                 marker_kinds=shown)
            self._cache = (key, prims)
        return self._cache[1]


# ---------------------------------------------------------------------------
# The 3-D view
# ---------------------------------------------------------------------------

class SkeletonView3D(QWidget):
    """A tracking run's skeleton, the floor and the cameras, seen from a camera the mouse orbits."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene: TrackedScene | None = None
        self.step: int | None = None
        self.shown: frozenset[str] = frozenset({"skeleton", "mesh", "predicted", *KIND_COLOURS})
        self.yaw, self.pitch, self.distance = -2.2, 0.35, 5.0
        self.target: np.ndarray | None = None
        self._floor: list[np.ndarray] = []
        self._drag = None
        self.setMinimumSize(240, 200)

    def set_scene(self, scene: TrackedScene | None) -> None:
        """Show *scene*; the view centres on its subject at the next step shown."""
        self.scene, self.target = scene, None
        self.update()

    def show_step(self, step: int | None) -> None:
        """Pose the skeleton at tracker step *step*; None: not tracked at this time."""
        self.step = step
        if self.target is None:
            self.recentre()
        self.update()

    def set_layers(self, shown: frozenset[str]) -> None:
        """Draw what *shown* names: ``"skeleton"``, ``"mesh"`` (the body mesh), ``"predicted"``
        and marker kinds."""
        self.shown = shown
        self.update()

    def recentre(self) -> None:
        """Look at the first subject's root at the current step."""
        T = None if self.scene is None or self.step is None else self.scene.subjects[0].transforms(self.step)
        if T is not None:
            root = T[self.scene.subjects[0].layout.root_joint_name()]
            self.target = np.array([root[0, 3], root[1, 3], 1.0])
            self._floor = floor_lines(self.target)

    def camera(self) -> ViewCamera:
        """The orbit camera at the widget's current size."""
        target = np.array([0.0, 0.0, 1.0]) if self.target is None else self.target
        return orbit_camera(target, self.yaw, self.pitch, self.distance, (self.width(), self.height()))

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(40, 42, 48))
        if self.scene is not None:
            cams = self.scene.cameras.values()
            lines = [(line, QColor(90, 92, 100)) for line in self._floor]
            lines += [(line, QColor(80, 170, 255)) for _, c in cams for line in frustum_lines(c)]
            prims = [] if self.step is None else self.scene.primitives(
                self.step, armature="skeleton" in self.shown,
                kinds=frozenset(self.shown & KIND_COLOURS.keys()) if "predicted" in self.shown
                else frozenset())
            cam = self.camera()
            paint_scene(p, cam, prims, lines, [(c.centre(), label) for label, c in cams])
            if self.step is not None and "mesh" in self.shown:
                from app.ui.body_model import paint_mesh
                for vertices, faces in self.scene.bodies(self.step):
                    paint_mesh(p, cam, vertices, faces)
            if self.step is None:
                p.setPen(QColor(200, 200, 200))
                p.drawText(self.rect().adjusted(6, 6, -6, -6),
                           Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
                           "Not tracked at this time")
        p.end()

    def mousePressEvent(self, e):
        self._drag = (e.position(), e.button())

    def mouseDoubleClickEvent(self, _e):
        self.recentre()
        self.update()

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        d = e.position() - self._drag[0]
        if self._drag[1] == Qt.MouseButton.LeftButton:
            self.yaw -= d.x() * 0.01
            self.pitch = float(np.clip(self.pitch + d.y() * 0.01, -1.5, 1.5))
        elif self.target is not None:
            cam = self.camera()
            s = self.distance / cam.K[0, 0]
            self.target = self.target - cam.R[0] * d.x() * s + cam.R[1] * d.y() * s
        self._drag = (e.position(), self._drag[1])
        self.update()

    def mouseReleaseEvent(self, _e):
        self._drag = None

    def wheelEvent(self, e):
        self.distance = float(np.clip(self.distance * 0.999 ** e.angleDelta().y(), 0.5, 50))
        self.update()
