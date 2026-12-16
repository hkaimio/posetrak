# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A skinned human body mesh posed by a tracked skeleton, drawn with QPainter.

The body comes from a small ``.npz`` exported once, offline, from a parametric body model (the
export needs the model's own package and torch; this module needs only numpy). The file holds:

- ``vertices`` (V, 3) float, metres, and ``faces`` (F, 3) int: the rest (bind) mesh, Y up, facing
  +Z, as a Posetrak skeleton's rest pose is;
- ``weight_index`` (V, k) int and ``weight_value`` (V, k) float: the k strongest skin weights of
  each vertex, summing to 1;
- ``bone_names`` (B,), ``bone_parents`` (B,) int (-1 for the root, parents before children) and
  ``bone_rest`` (B, 4, 4) float: each bone's world frame in the bind pose, metres;
- optionally ``coarse_vertex_ids`` (V', ) int into ``vertices`` and ``coarse_faces`` (F', 3) int
  into those: a coarser mesh on a subset of the vertices, which is what the views draw.

Posing (:class:`BodyRig`). A table (:data:`MAPPINGS`) ties model bones to Posetrak joints. A mapped
bone's head is put at its joint's origin, and the bone is turned with its joint's rotation from
the skeleton's rest pose. The model's bind pose is usually not the skeleton's rest pose (an A
pose against a T pose), so each mapped bone is first turned, once, by the smallest rotation
that lays the model's bone (head to the head of the bone it continues into) along the
skeleton's bone (``SkeletonLayout.bone_tips``) at rest. The same bone is scaled along its own
length to the skeleton's bone length, so the mesh takes the subject's proportions segment by
segment, with the model's girth; a bone of a leaf joint (head, toes, finger tips) keeps its
length, since the skeleton's is only its template's tip offset. Every unmapped bone (twist, end and face bones, extra spine
and metacarpal bones) moves rigidly with its parent. The mesh is then skinned with linear
blend skinning.

Drawing (:func:`paint_mesh`). Every vertex is projected through the view's camera, distortion
included, so in a camera cell the mesh lands exactly where the tracker's model puts it in the
raw image; only the straight edges of each small triangle ignore the distortion. Triangles
turned away are skipped, the rest drawn far to near into an image layer, which is laid over
the view with an opacity, so the body is uniformly see-through instead of darker where it
overlaps itself.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPolygonF

from posetrak.db.skeleton_layout import SkeletonLayout

# Model bone -> (Posetrak joint, model bone whose head ends the bone, or None for no direction).
# SOMA-X (NVIDIA, SOMA_template_rig.usda): its finger bone 1 is the metacarpal inside the palm,
# so the skeleton's first phalanx maps to its bone 2.
_SOMA_FINGERS = {
    f"{side}Hand{finger}{i}": (f"{pt}.0{i - 1}.{s}", f"{side}Hand{finger}{i + 1 if i < 4 else 'End'}")
    for side, s in (("Left", "L"), ("Right", "R"))
    for finger, pt in (("Index", "f_index"), ("Middle", "f_middle"), ("Ring", "f_ring"), ("Pinky", "f_pinky"))
    for i in (2, 3, 4)
} | {
    f"{side}HandThumb{i}": (f"thumb.0{i}.{s}", f"{side}HandThumb{i + 1 if i < 3 else 'End'}")
    for side, s in (("Left", "L"), ("Right", "R")) for i in (1, 2, 3)
}
_SOMA_LIMBS = {
    f"{side}{bone}": (f"{joint}.{s}", f"{side}{tail}")
    for side, s in (("Left", "L"), ("Right", "R"))
    for bone, joint, tail in (("Shoulder", "shoulder", "Arm"), ("Arm", "upper_arm", "ForeArm"),
                              ("ForeArm", "forearm", "Hand"), ("Hand", "hand", "HandMiddle2"),
                              ("Leg", "thigh", "Shin"), ("Shin", "shin", "Foot"),
                              ("Foot", "foot", "ToeBase"), ("ToeBase", "toe", "ToeEnd"))
}
SOMA_MAPPING = {
    "Hips": ("hips", None),
    "Spine1": ("spine1", "Chest"),   # the skeleton's two spine bones span SOMA's three
    "Chest": ("spine2", "Neck1"),
    "Neck1": ("neck1", "Neck2"),
    "Neck2": ("neck2", "Head"),
    "Head": ("head", "HeadEnd"),
} | _SOMA_LIMBS | _SOMA_FINGERS

# Anny (NAVER LABS Europe, ``anny`` rig, exported by tools/export_anny_body.py, which adds a
# ``<bone>_end`` tail to each leaf bone). Its fingerN-1..3 are the phalanges (finger1 the thumb),
# its metacarpals ride on the wrist. Five spine bones cover the skeleton's hips segment and two
# spine bones: spine05 rides on the pelvis, spine03 on spine04 and spine01 on spine02. Of its three
# neck bones neck02 rides on neck01. Of the five toes only the middle one follows the toe
# joint; the others ride on the foot.
_ANNY_FINGERS = {
    f"finger{n}-{i}.{s}": (f"{pt}.0{i}.{s}", f"finger{n}-{i + 1}.{s}" if i < 3 else f"finger{n}-3.{s}_end")
    for s in ("L", "R")
    for n, pt in ((1, "thumb"), (2, "f_index"), (3, "f_middle"), (4, "f_ring"), (5, "f_pinky"))
    for i in (1, 2, 3)
}
_ANNY_LIMBS = {
    f"{bone}.{s}": (f"{joint}.{s}", f"{tail}.{s}")
    for s in ("L", "R")
    for bone, joint, tail in (("clavicle", "shoulder", "upperarm01"), ("upperarm01", "upper_arm", "lowerarm01"),
                              ("lowerarm01", "forearm", "wrist"), ("wrist", "hand", "finger3-1"),
                              ("upperleg01", "thigh", "lowerleg01"), ("lowerleg01", "shin", "foot"),
                              ("foot", "foot", "toe3-1"), ("toe3-1", "toe", "toe3-2"))
}
ANNY_MAPPING = {
    "root": ("hips", None),
    "spine04": ("spine1", "spine02"),
    "spine02": ("spine2", "neck01"),
    "neck01": ("neck1", "neck03"),
    "neck03": ("neck2", "head"),
    "head": ("head", "head_end"),
} | _ANNY_LIMBS | _ANNY_FINGERS

MAPPINGS = {"soma": SOMA_MAPPING, "anny": ANNY_MAPPING}

BODY_MODEL_ENV = "POSETRAK_BODY_MODEL"


def find_body_model() -> Path | None:
    """The body model file named by ``$POSETRAK_BODY_MODEL``, if it exists."""
    path = os.environ.get(BODY_MODEL_ENV)
    return Path(path) if path and Path(path).is_file() else None


@dataclass
class BodyModel:
    """A rest mesh with its skin weights and bones (see the module docstring for the file).

    Attributes:
        vertices: Rest vertices (V, 3), metres.
        faces: Triangles (F, 3), indices into *vertices*.
        weight_index: Bones of each vertex's weights (V, k).
        weight_value: The weights (V, k), summing to 1 per vertex.
        bone_names: Bone names (B,).
        bone_parents: Parent index of each bone (B,), -1 for the root.
        bone_rest: World frame of each bone in the bind pose (B, 4, 4).
    """

    vertices: np.ndarray
    faces: np.ndarray
    weight_index: np.ndarray
    weight_value: np.ndarray
    bone_names: list[str]
    bone_parents: np.ndarray
    bone_rest: np.ndarray

    @classmethod
    def load(cls, path: str | Path, coarse: bool = True) -> BodyModel:
        """Read a body model file.

        Args:
            path: The ``.npz``.
            coarse: Keep only the coarse mesh, when the file has one.

        Returns:
            The model.
        """
        z = np.load(path)
        keep = z["coarse_vertex_ids"] if coarse and "coarse_vertex_ids" in z.files else None
        faces = z["coarse_faces"] if keep is not None else z["faces"]
        sel = slice(None) if keep is None else keep
        return cls(z["vertices"][sel].astype(np.float64), faces.astype(np.int64),
                   z["weight_index"][sel].astype(np.int64), z["weight_value"][sel].astype(np.float64),
                   [str(n) for n in z["bone_names"]], z["bone_parents"].astype(np.int64),
                   z["bone_rest"].astype(np.float64))

    def mapping(self) -> dict[str, tuple[str, str | None]]:
        """The entry of :data:`MAPPINGS` whose bones this model has, or an empty mapping."""
        names = set(self.bone_names)
        return next((m for m in MAPPINGS.values() if set(m) <= names), {})


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation (3, 3) that turns direction *a* onto direction *b*."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-9:  # opposite: half a turn about any axis perpendicular to a
        axis = np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


class BodyRig:
    """A body model fitted to one skeleton and posed by its joint transforms.

    Args:
        model: The body.
        layout: The skeleton that drives it.
        mapping: Model bone to (skeleton joint, model bone ending it); bones whose joint the
            skeleton lacks are left unmapped. Defaults to the model's entry of :data:`MAPPINGS`.

    Attributes:
        mapped: Model bone index to skeleton joint name, for the bones that follow a joint.
        rest_lengths: Model bone length in the bind pose, by mapped bone index (with a tail).
        fitted_lengths: The skeleton's bone length the bone was scaled to, by the same index.
    """

    def __init__(self, model: BodyModel, layout: SkeletonLayout,
                 mapping: dict[str, tuple[str, str | None]] | None = None):
        self.model = model
        mapping = model.mapping() if mapping is None else mapping
        index = {n: i for i, n in enumerate(model.bone_names)}
        rest = layout.compute_joint_transforms(
            {"pos": np.zeros(3), "quat": np.array([1.0, 0, 0, 0]), "joint_angles": {}})
        joints = rest.keys()
        has_child = {j.parent for j in layout.joints}
        tips = layout.bone_tips
        heads = model.bone_rest[:, :3, 3]
        self.mapped: dict[int, str] = {}
        self.rest_lengths: dict[int, float] = {}
        self.fitted_lengths: dict[int, float] = {}
        # Per mapped bone: the rotation from the skeleton's rest frame (3, 3), which is applied
        # after the joint's own rotation, and the bone's rest head (3,).
        self._fit: dict[int, np.ndarray] = {}
        self._rest_rot: dict[str, np.ndarray] = {}
        for bone, (joint, tail) in mapping.items():
            b = index.get(bone)
            if b is None or joint not in joints:
                continue
            self.mapped[b] = joint
            self._rest_rot[joint] = rest[joint][:3, :3]
            fit = np.eye(3)
            if tail is not None and tail in index and joint in tips:
                d = heads[index[tail]] - heads[b]
                e = rest[joint][:3, :3] @ tips[joint]
                u = d / np.linalg.norm(d)
                # A leaf joint's bone length is only the template's tip offset, not measured.
                s = np.linalg.norm(e) / np.linalg.norm(d) if joint in has_child else 1.0
                fit = _rotation_between(d, e) @ (np.eye(3) + (s - 1) * np.outer(u, u))
                self.rest_lengths[b] = float(np.linalg.norm(d))
                self.fitted_lengths[b] = float(np.linalg.norm(d) * s)
            self._fit[b] = fit
        if not self.mapped:
            raise ValueError("no bone of the body model maps to a joint of this skeleton")
        self._root = next(iter(self.mapped))  # what the model's root follows when unmapped

    def bone_matrices(self, transforms: dict[str, np.ndarray]) -> np.ndarray:
        """Skinning matrices (B, 3, 4): bind-pose world point to posed world point, per bone.

        Args:
            transforms: World transform (4, 4) of each skeleton joint.

        Returns:
            One affine map per model bone.
        """
        m = self.model
        G = np.zeros((len(m.bone_names), 3, 4))
        heads = m.bone_rest[:, :3, 3]
        done = np.zeros(len(G), bool)
        for b, joint in self.mapped.items():
            T = transforms[joint]
            M = T[:3, :3] @ self._rest_rot[joint].T @ self._fit[b]
            G[b, :, :3] = M
            G[b, :, 3] = T[:3, 3] - M @ heads[b]
            done[b] = True
        for b in range(len(G)):  # parents come before their children
            if not done[b]:
                p = m.bone_parents[b]
                G[b] = G[p] if p >= 0 else G[self._root]
                done[b] = True
        return G

    def skin(self, transforms: dict[str, np.ndarray]) -> np.ndarray:
        """Posed vertices (V, 3), world metres, for the skeleton's joint transforms."""
        G = self.bone_matrices(transforms)
        m = self.model
        v = m.vertices
        out = np.zeros_like(v)
        for k in range(m.weight_index.shape[1]):
            Gk = G[m.weight_index[:, k]]
            w = m.weight_value[:, k, None]
            out += w * (np.einsum("vij,vj->vi", Gk[:, :, :3], v) + Gk[:, :, 3])
        return out


BODY_COLOUR = QColor(225, 180, 150)
# Over video a skin tone disappears into the people and the room; a saturated blue does not.
OVERLAY_COLOUR = QColor(70, 120, 255)


def paint_mesh(painter: QPainter, cam, vertices: np.ndarray, faces: np.ndarray,
               colour: QColor = BODY_COLOUR, opacity: float = 0.55) -> None:
    """Draw a triangle mesh, shaded and see-through, as camera *cam* sees it.

    Args:
        painter: Active painter whose coordinates are the camera's image pixels; it may be
            scaled.
        cam: A ``skeleton_view.ViewCamera``.
        vertices: World vertices (V, 3), metres.
        faces: Triangles (F, 3), counter-clockwise seen from outside.
        colour: Colour of a face that looks straight at the camera.
        opacity: Opacity of the whole mesh.
    """
    from app.ui.skeleton_view import _NEAR

    px, depth = cam.project(vertices)
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    view = cam.centre() - tri.mean(1)
    facing = (n * view).sum(1) / (np.linalg.norm(n, axis=1) * np.linalg.norm(view, axis=1) + 1e-12)
    keep = np.flatnonzero((facing > 0) & (depth[faces].min(1) > _NEAR))
    if not len(keep):
        return
    keep = keep[np.argsort(-depth[faces[keep]].mean(1))]
    # Shade in a few steps, so the brush changes only where the step does.
    level = np.round((0.35 + 0.65 * facing[keep]) * 16).astype(int)
    corners = px[faces[keep]].tolist()

    # The layer covers the painter's viewport (the widget) in its logical pixels and is drawn with
    # the painter's world transform only: the device transform also holds the screen's pixel
    # ratio and, on screen, the widget's offset in its window, which the composite adds again.
    ratio = painter.device().devicePixelRatio()
    viewport = painter.viewport()
    layer = QImage(round(viewport.width() * ratio), round(viewport.height() * ratio),
                   QImage.Format.Format_ARGB32_Premultiplied)
    layer.setDevicePixelRatio(ratio)
    layer.fill(Qt.GlobalColor.transparent)
    # No antialiasing: neighbouring triangles' half-covered edge pixels would let the faces
    # behind show through every seam.
    lp = QPainter(layer)
    lp.setWorldTransform(painter.worldTransform())
    lp.setPen(Qt.PenStyle.NoPen)
    last = None
    for lv, c in zip(level.tolist(), corners):
        if lv != last:
            k = lv / 16
            lp.setBrush(QColor(int(colour.red() * k), int(colour.green() * k), int(colour.blue() * k)))
            last = lv
        lp.drawPolygon(QPolygonF([QPointF(x, y) for x, y in c]))
    lp.end()
    painter.save()
    painter.resetTransform()
    painter.setOpacity(painter.opacity() * opacity)
    painter.drawImage(QPointF(0, 0), layer)
    painter.restore()
