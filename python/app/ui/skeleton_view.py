# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A tracking run's skeleton in an orbitable 3-D view and projected over a camera's video.

Prototype viewer. Run it with::

    python -m app.ui.skeleton_view SESSION_DB RUN_ID [--raw] [--camera LABEL] [--time T]

Both views draw the same primitives with one painter routine; only the camera differs. The
orbit view uses a pinhole camera that the mouse moves (drag: orbit, right drag: pan, wheel:
zoom). The video view uses the real camera's calibration, distortion included, so the skeleton
lands where the tracker put it in the raw frame. Primitives are depth-sorted and drawn with
QPainter (painter's algorithm), which needs no 3-D library and keeps a few hundred primitives
per frame well within interactive rates.

The skeleton is drawn in the style of an armature: an octahedral bone from each joint along
its ``bone_tip_offset``, oriented by the joint's frame, with spheres at both ends. The
mannequin draws a capsule per bone with a radius set by the bone's name.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel,
                               QMainWindow, QPushButton, QSlider, QSplitter, QVBoxLayout,
                               QWidget)

from posetrak.db.skeleton_layout import SkeletonLayout

_NEAR = 0.05  # m; points closer to a camera than this are not drawn

# Mannequin capsule radius (m) by bone name prefix; the first matching prefix wins.
_RADII = (("hips", 0.13), ("spine1", 0.13), ("spine2", 0.14), ("neck", 0.05), ("head", 0.085),
          ("shoulder", 0.045), ("upper_arm", 0.05), ("forearm", 0.04), ("hand", 0.035),
          ("thumb", 0.011), ("f_", 0.009), ("thigh", 0.075), ("shin", 0.055), ("foot", 0.045),
          ("toe", 0.03))
_WOOD = QColor(214, 178, 128)
_BONE = QColor(170, 175, 190)
_MARKER = QColor(255, 140, 0)


def _radius(name: str, length: float) -> float:
    """Capsule radius of the mannequin bone *name*, or a seventh of its *length* if unlisted."""
    return next((r for prefix, r in _RADII if name.startswith(prefix)), length / 7)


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


@dataclass
class SceneCamera:
    """A calibrated camera of the run, with the video it recorded.

    Attributes:
        label: Camera label.
        camera: Its projection into the raw (distorted) video image.
        video_id: ``capture_videos.id`` of its video, or None.
        video_path: Path of that video, or None.
    """

    label: str
    camera: ViewCamera
    video_id: str | None = None
    video_path: str | None = None


@dataclass
class RunScene:
    """One subject of a tracking run, ready to be posed at any of its steps.

    Attributes:
        layout: The run's skeleton.
        times: Time of each step (n,), seconds on the run's shared timeline.
        states: Tracker state blob of each step.
        cameras: The run's cameras.
        frames: Maps a time to a video's frame ordinal (``lookup(t, video_id)``), or None
            when the run's timing gives no frame for a time.
    """

    layout: SkeletonLayout
    times: np.ndarray
    states: list[bytes]
    cameras: list[SceneCamera] = field(default_factory=list)
    frames: object = None

    def transforms(self, step: int) -> dict[str, np.ndarray]:
        """World transform (4, 4) of every joint at step index *step*."""
        return self.layout.compute_joint_transforms(self.layout.decode_state_blob(self.states[step]))

    def step_at(self, t: float) -> int:
        """Index of the step nearest time *t*."""
        i = int(np.clip(np.searchsorted(self.times, t), 1, len(self.times) - 1))
        return i if abs(self.times[i] - t) < abs(self.times[i - 1] - t) else i - 1


def load_run_scene(session_db: str, run_id: str, smoothed: bool = True) -> RunScene:
    """Load person 0 of a tracking run, its cameras and its frame timing from a session DB.

    Args:
        session_db: Path of the session database; opened read-only.
        run_id: ``tracking_runs.id``.
        smoothed: Load the RTS-smoothed states, else the forward filter's.

    Returns:
        The scene.

    Raises:
        ValueError: The run has no stored states of the kind asked for.
    """
    from posetrak.db.load_session import _load_skeleton_yaml_for_run, load_cameras_from_session

    conn = sqlite3.connect(f"file:{session_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        run = conn.execute(
            "SELECT tr.extrinsic_calibration_id, tr.sync_config_id, s.id AS sequence_id, s.shot_id, "
            "c.session_id FROM tracking_runs tr "
            "JOIN pose_observation_sequences s ON s.id = tr.observation_sequence_id "
            "JOIN captures c ON c.id = s.shot_id WHERE tr.id = ?", (run_id,)).fetchone()
        layout = SkeletonLayout(_load_skeleton_yaml_for_run(conn, run_id))
        rows = conn.execute(
            "SELECT timestamp_s, state FROM tracking_results WHERE run_id = ? AND person_id = 0 "
            "AND is_smoothed = ? ORDER BY timestamp_s", (run_id, int(smoothed))).fetchall()
        if not rows:
            raise ValueError(f"Run {run_id} has no {'smoothed ' if smoothed else ''}states")
        videos = {r["camera_instance_id"]: (r["id"], r["file_path"]) for r in conn.execute(
            "SELECT id, camera_instance_id, file_path FROM capture_videos WHERE shot_id = ?",
            (run["shot_id"],))}
        frames = None
        try:
            from posetrak.db.timed_observations import load_sequence_frames
            frames = load_sequence_frames(conn, run["sequence_id"], run["sync_config_id"])
        except Exception as error:  # legacy or unverified timing: the 3-D view still works
            print(f"No video frames for this run's timing: {error}", file=sys.stderr)
    finally:
        conn.close()
    cameras = []
    for c in load_cameras_from_session(session_db, run["extrinsic_calibration_id"], run["session_id"]):
        K = c["K_orig"]
        view = ViewCamera(c["R"], c["t"], K, (round(2 * K[0, 2]), round(2 * K[1, 2])),
                          c["dist"].reshape(1, -1), c["fisheye"])
        video_id, path = videos.get(c["camera_instance_id"], (None, None))
        cameras.append(SceneCamera(c["label"], view, video_id, path))
    return RunScene(layout, np.array([r["timestamp_s"] for r in rows]),
                    [bytes(r["state"]) for r in rows], cameras, frames)


# ---------------------------------------------------------------------------
# Primitives and drawing
# ---------------------------------------------------------------------------

def _octahedron(T: np.ndarray, tip: np.ndarray) -> list[np.ndarray]:
    """The eight triangles (3, 3) of an armature bone from the origin of *T* to its *tip*.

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
    return [np.array([end, waist[i], waist[(i + 1) % 4]]) for end in (head, tail) for i in range(4)]


def skeleton_primitives(layout: SkeletonLayout, tips: dict[str, np.ndarray],
                        transforms: dict[str, np.ndarray], *, armature: bool = True,
                        mannequin: bool = False, markers: bool = True) -> list[tuple]:
    """Depth-sortable primitives of a posed skeleton.

    Args:
        layout: The skeleton.
        tips: Bone tip offset of each joint, in its own frame.
        transforms: World transform of each joint (``SkeletonLayout.compute_joint_transforms``).
        armature: Include the octahedral bones and joint spheres.
        mannequin: Include a capsule per bone.
        markers: Include the skeleton's markers.

    Returns:
        Tuples ``("tri", (3, 3) corners, colour)``, ``("capsule", (2, 3) ends, radius, colour)``
        or ``("ball", (1, 3) centre, radius, colour)``.
    """
    prims = []
    for name, T in transforms.items():
        tip = tips.get(name)
        if tip is None or not np.any(tip):
            continue
        length = float(np.linalg.norm(tip))
        ends = np.array([T[:3, 3], T[:3, :3] @ tip + T[:3, 3]])
        if mannequin:
            prims.append(("capsule", ends, _radius(name, length), _WOOD))
        if armature:
            prims += [("tri", tri, _BONE) for tri in _octahedron(T, tip)]
            prims += [("ball", e[None], 0.07 * length, _BONE) for e in ends]
    if markers:
        for m in layout.markers:
            T = transforms.get(m["parent"])
            if T is not None:
                prims.append(("ball", (T[:3, :3] @ m["local_pos"] + T[:3, 3])[None], 0.012, _MARKER))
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


def paint_scene(painter: QPainter, cam: ViewCamera, prims: list[tuple],
                lines: list[tuple[np.ndarray, QColor]] = (),
                labels: list[tuple[np.ndarray, str]] = ()) -> None:
    """Draw lines, then depth-sorted primitives far to near, as camera *cam* sees them.

    Args:
        painter: Active painter on an image of the camera's size.
        cam: The camera.
        prims: From ``skeleton_primitives``.
        lines: World lines (2, 3) and their colours, drawn first and not sorted.
        labels: Texts drawn at world points.
    """
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    for line, colour in lines:
        painter.setPen(QPen(colour, 1))
        _polyline(painter, cam, line)
    for point, text in labels:
        px, d = cam.project(point)
        if d[0] > _NEAR:
            painter.setPen(QColor(230, 230, 230))
            painter.drawText(QPointF(*px[0]) + QPointF(4, -4), text)
    eye = cam.centre()
    f = cam.K[0, 0]
    if not prims:
        return
    # Points, depths and shading of all primitives at once: per-primitive numpy calls cost
    # several times more than the drawing itself.
    counts = np.array([len(p[1]) for p in prims])
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    all_px, all_depth = cam.project(np.concatenate([p[1] for p in prims]))
    mean_depth = np.add.reduceat(all_depth, starts) / counts
    visible = np.minimum.reduceat(all_depth, starts) > _NEAR
    shade = np.ones(len(prims))
    tris = np.flatnonzero(counts == 3)
    if len(tris):
        pts = np.stack([prims[i][1] for i in tris])
        n = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
        view = eye - pts.mean(1)
        shade[tris] = 0.35 + 0.65 * np.abs((n * view).sum(1)) / (
            np.linalg.norm(n, axis=1) * np.linalg.norm(view, axis=1) + 1e-12)
    for i in sorted(np.flatnonzero(visible), key=lambda i: -mean_depth[i]):
        p = prims[i]
        kind, colour = p[0], p[-1]
        px = all_px[starts[i]: starts[i] + counts[i]].tolist()
        if kind == "tri":
            painter.setPen(QPen(_shade(colour, 0.5), 0.6))
            painter.setBrush(_shade(colour, shade[i]))
            painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in px]))
        elif kind == "capsule":
            width = 2 * p[2] * f / mean_depth[i]
            for w, c in ((width + 2, _shade(colour, 0.55)), (width, colour)):
                painter.setPen(QPen(c, w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(QPointF(*px[0]), QPointF(*px[1]))
        else:
            r = max(p[2] * f / mean_depth[i], 1.5)
            painter.setPen(QPen(_shade(colour, 0.5), 0.6))
            painter.setBrush(colour)
            painter.drawEllipse(QPointF(*px[0]), r, r)
    painter.setBrush(Qt.BrushStyle.NoBrush)


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------

class _SceneState:
    """What both views draw: the scene, the current step and the drawing options."""

    def __init__(self, scene: RunScene):
        self.scene = scene
        self.step = 0
        self.armature, self.mannequin = True, True
        self.tips = _tips(scene.layout)

    def primitives(self) -> list[tuple]:
        return skeleton_primitives(self.scene.layout, self.tips, self.scene.transforms(self.step),
                                   armature=self.armature, mannequin=self.mannequin)


def _tips(layout: SkeletonLayout) -> dict[str, np.ndarray]:
    """Bone tip offset of every joint of *layout* that has a non-zero one."""
    return {j.name: j.bone_tip_offset for j in layout._joints if np.any(j.bone_tip_offset)}


class OrbitView(QWidget):
    """The scene seen from a camera the mouse orbits around the subject."""

    def __init__(self, state: _SceneState, parent=None):
        super().__init__(parent)
        self._state = state
        self.yaw, self.pitch, self.distance = -2.2, 0.35, 5.0
        self.target = np.zeros(3)
        self._drag = None
        self.setMinimumSize(320, 240)
        root = state.scene.transforms(0)[state.scene.layout.root_joint_name()]
        self.target = np.array([root[0, 3], root[1, 3], 1.0])
        self._floor = floor_lines(self.target)

    def camera(self) -> ViewCamera:
        """The orbit camera at the widget's current size."""
        return orbit_camera(self.target, self.yaw, self.pitch, self.distance, (self.width(), self.height()))

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(40, 42, 48))
        cam = self.camera()
        lines = [(line, QColor(90, 92, 100)) for line in self._floor]
        lines += [(line, QColor(80, 170, 255)) for c in self._state.scene.cameras
                  for line in frustum_lines(c.camera)]
        labels = [(c.camera.centre(), c.label) for c in self._state.scene.cameras]
        paint_scene(p, cam, self._state.primitives(), lines, labels)
        p.end()

    def mousePressEvent(self, e):
        self._drag = (e.position(), e.button())

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        d = e.position() - self._drag[0]
        if self._drag[1] == Qt.MouseButton.LeftButton:
            self.yaw -= d.x() * 0.01
            self.pitch = float(np.clip(self.pitch + d.y() * 0.01, -1.5, 1.5))
        else:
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


class VideoView(QWidget):
    """The skeleton projected with a real camera's calibration over that camera's video frame."""

    def __init__(self, state: _SceneState, parent=None):
        super().__init__(parent)
        self._state = state
        self.camera_index = 0
        self.frame: np.ndarray | None = None
        self._frame_key = None
        self.setMinimumSize(320, 240)

    def load_frame(self) -> None:
        """Decode the current camera's video frame at the current step, if it has one."""
        scene = self._state.scene
        if not scene.cameras:
            return
        cam = scene.cameras[self.camera_index]
        ordinal = None
        if scene.frames is not None and cam.video_id and cam.video_path:
            ordinal = scene.frames.lookup(float(scene.times[self._state.step]), cam.video_id)
        key = (cam.video_path, ordinal)
        if key == self._frame_key:
            return
        self._frame_key, self.frame = key, None
        if ordinal is not None:
            from posetrak.detection.frame_source import iter_frames_at
            for _, img in iter_frames_at(cam.video_path, [ordinal]):
                self.frame = img
        self.update()

    def render_image(self) -> QImage:
        """The frame, or a grey image of the camera's size, with the skeleton drawn over it."""
        cam = self._state.scene.cameras[self.camera_index].camera
        if self.frame is not None:
            h, w = self.frame.shape[:2]
            img = QImage(self.frame.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()
        else:
            img = QImage(*cam.size, QImage.Format.Format_RGB888)
            img.fill(QColor(60, 60, 60))
        p = QPainter(img)
        p.setOpacity(0.65)  # the subject stays visible under the skeleton
        paint_scene(p, cam, self._state.primitives())
        p.end()
        return img

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.GlobalColor.black)
        if self._state.scene.cameras:
            img = self.render_image().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation)
            p.drawImage((self.width() - img.width()) // 2, (self.height() - img.height()) // 2, img)
        p.end()


class SkeletonViewWindow(QMainWindow):
    """Orbit view and video view of one tracking run, with a time slider."""

    def __init__(self, scene: RunScene, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Posetrak skeleton view")
        self.state = _SceneState(scene)
        self.orbit = OrbitView(self.state)
        self.video = VideoView(self.state)
        split = QSplitter()
        split.addWidget(self.orbit)
        split.addWidget(self.video)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, len(scene.times) - 1)
        self.slider.valueChanged.connect(self.set_step)
        self.time_label = QLabel()
        self.play = QPushButton("Play")
        self.play.setCheckable(True)
        self.play.toggled.connect(self._toggle_play)
        self.cameras = QComboBox()
        self.cameras.addItems([c.label for c in scene.cameras])
        self.cameras.currentIndexChanged.connect(self._set_camera)
        boxes = []
        for text, attr in (("Armature", "armature"), ("Mannequin", "mannequin")):
            box = QCheckBox(text)
            box.setChecked(getattr(self.state, attr))
            box.toggled.connect(lambda on, a=attr: self._set_option(a, on))
            boxes.append(box)

        bar = QHBoxLayout()
        for w in (self.play, self.slider, self.time_label, *boxes, QLabel("Camera:"), self.cameras):
            bar.addWidget(w)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.addWidget(split, 1)
        layout.addLayout(bar)
        self.setCentralWidget(body)

        # A frame is decoded only once the slider rests: decoding takes tens of milliseconds.
        self._decode = QTimer(self, singleShot=True, interval=150)
        self._decode.timeout.connect(self.video.load_frame)
        self._timer = QTimer(self, interval=33)
        self._timer.timeout.connect(self._advance)
        self.set_step(0)

    def set_step(self, step: int) -> None:
        """Show step index *step* in both views."""
        self.state.step = step
        if self.slider.value() != step:
            self.slider.setValue(step)
        self.time_label.setText(f"{self.state.scene.times[step]:.3f} s")
        self.orbit.update()
        self.video.update()
        if not self._timer.isActive():
            self._decode.start()

    def _set_camera(self, index: int) -> None:
        self.video.camera_index = index
        self.video.load_frame()
        self.video.update()

    def _set_option(self, attr: str, on: bool) -> None:
        setattr(self.state, attr, on)
        self.orbit.update()
        self.video.update()

    def _toggle_play(self, on: bool) -> None:
        if on:
            self._play_from = (self.state.scene.times[self.state.step], cv2.getTickCount())
            self._timer.start()
        else:
            self._timer.stop()
            self._decode.start()

    def _advance(self) -> None:
        t0, ticks = self._play_from
        t = t0 + (cv2.getTickCount() - ticks) / cv2.getTickFrequency()
        if t > self.state.scene.times[-1]:
            self.play.setChecked(False)
            return
        self.set_step(self.state.scene.step_at(t))


def main(argv: list[str] | None = None) -> int:
    """Open the viewer on a tracking run of a session database."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("session_db")
    parser.add_argument("run_id")
    parser.add_argument("--raw", action="store_true", help="the forward filter's states, not smoothed")
    parser.add_argument("--camera", help="label of the camera shown under the skeleton")
    parser.add_argument("--time", type=float, help="time to open at, seconds")
    parser.add_argument("--screenshot", help="save both views to this path prefix and exit")
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication(sys.argv)
    scene = load_run_scene(args.session_db, args.run_id, smoothed=not args.raw)
    window = SkeletonViewWindow(scene)
    labels = [c.label for c in scene.cameras]
    if args.camera in labels:
        window.cameras.setCurrentIndex(labels.index(args.camera))
    if args.time is not None:
        window.set_step(scene.step_at(args.time))
    window.resize(1600, 800)
    if args.screenshot:
        window.show()
        window.video.load_frame()
        app.processEvents()
        window.orbit.grab().save(f"{args.screenshot}-orbit.png")
        window.video.render_image().save(f"{args.screenshot}-video.png")
        return 0
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
