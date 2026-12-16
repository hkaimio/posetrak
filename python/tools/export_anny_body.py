# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Export an Anny body to the body model file the person view draws.

Anny (NAVER LABS Europe, pypi ``anny``; code Apache-2.0, its MakeHuman-derived mesh and
blend shapes CC0 1.0) is a MakeHuman body whose shape is set by phenotype sliders (gender, age,
muscle, weight, height, proportions, each 0..1). Only the ``makehuman`` topology and its
reduced ``notoes_collapse10pc`` are used; the ``smplx`` topology is non-commercial and must not
be. This script writes the ``.npz`` that ``app.ui.body_model.BodyModel`` reads: rest mesh, the
four strongest skin weights per vertex, bone names, parents and rest frames, in metres, Y up,
facing +Z (Anny is Z up and faces -Y). Point ``$POSETRAK_BODY_MODEL`` at the result.

The coarse mesh is Anny's own reduced topology, not a subset of the full mesh's vertices, so
its vertices are appended after the full mesh's: ``faces`` use only the first part,
``coarse_vertex_ids`` name the appended part. Both topologies share the 104-bone ``anny`` rig
and the same bone rest frames.

Anny's leaf bones (finger tips, head, toe tips, eyes) have no bone at their tail, so each gets an
extra bone named ``<bone>_end`` without skin weights, along the bone (its rest frame's y axis)
to the farthest vertex it moves most: that end gives the viewer the leaf bone's direction.

With ``--skeleton`` the age, height and proportions sliders are first fitted to a Posetrak
skeleton's bone lengths (the bones ``app.ui.body_model.ANNY_MAPPING`` maps with a tail): least
squares on the length error in metres, so the long bones dominate and the finger and neck
bones, whose segmentation differs from the skeleton's, barely count. The viewer still scales
each bone to the skeleton afterwards; the fit makes that scaling, and so the distortion of the
mesh, smaller. Gender, weight and muscle are set with ``--phenotype``, not fitted: weight and
muscle barely change a bone's length, and a fitted gender runs to an end of its range to trade
arm against leg length.

It needs ``anny`` (which brings torch) and PySide6 (for the mapping table), so run it in a
separate environment, not the application's, with ``python/`` on ``sys.path``::

    python export_anny_body.py OUT.npz [--skeleton SKELETON.yaml] [--phenotype weight=0.6 ...]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WEIGHTS_PER_VERTEX = 4
SLIDERS = ("gender", "age", "muscle", "weight", "height", "proportions")
FITTED = ("age", "height", "proportions")
COARSE_TOPOLOGY = "notoes_collapse10pc"
# Anny (Z up, facing -Y) to Posetrak (Y up, facing +Z); the subject's left stays +X.
TO_POSETRAK = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])


def _model(topology: str):
    import anny

    return anny.Anny(rig="anny", topology=topology, phenotype_blendshapes="original").to(torch.float64)


def _coefficients(model, sliders: dict[str, torch.Tensor | float]):
    return model.get_phenotype_blendshape_coefficients(**sliders)


def fit_phenotype(model, skeleton_yaml: str, fixed: dict[str, float]) -> tuple[dict[str, float], list[tuple]]:
    """Fit the length sliders to a skeleton's bone lengths.

    Args:
        model: The full Anny model.
        skeleton_yaml: The Posetrak skeleton.
        fixed: Slider values that are not fitted.

    Returns:
        All slider values, and per fitted bone (Anny bone, joint, subject length, model length
        with the default sliders, model length after the fit), metres.
    """
    from app.ui.body_model import ANNY_MAPPING
    from posetrak.db.skeleton_layout import SkeletonLayout

    layout = SkeletonLayout(skeleton_yaml)
    rest = layout.compute_joint_transforms(
        {"pos": np.zeros(3), "quat": np.array([1.0, 0, 0, 0]), "joint_angles": {}})
    tips = layout.bone_tips
    has_child = {j.parent for j in layout.joints}
    index = {n: i for i, n in enumerate(model.bone_labels)}
    pairs, target = [], []
    for bone, (joint, tail) in ANNY_MAPPING.items():
        if tail in index and joint in tips and joint in has_child:
            pairs.append((index[bone], index[tail], bone, joint))
            target.append(float(np.linalg.norm(rest[joint][:3, :3] @ tips[joint])))
    head_i = torch.tensor([p[0] for p in pairs])
    tail_i = torch.tensor([p[1] for p in pairs])
    target_t = torch.tensor(target, dtype=torch.float64)

    def lengths(sliders):
        heads = model.get_rest_model(_coefficients(model, sliders))["rest_bone_heads"][0]
        return torch.linalg.norm(heads[tail_i] - heads[head_i], dim=1)

    with torch.no_grad():
        before = lengths(dict(fixed)).numpy()
    raw = torch.zeros(len(FITTED), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        sliders = dict(fixed) | {k: torch.sigmoid(raw[i])[None] for i, k in enumerate(FITTED)}
        loss = torch.mean((lengths(sliders) - target_t) ** 2)
        loss.backward()
        opt.step()
    values = dict(fixed) | {k: torch.sigmoid(raw[i]).item() for i, k in enumerate(FITTED)}
    with torch.no_grad():
        after = lengths(values).numpy()
    rows = [(p[2], p[3], t, b, a) for p, t, b, a in zip(pairs, target, before, after)]
    return values, rows


def _end_bones(names, parents, poses, vertices, strongest):
    """Rest frames (n, 4, 4), names and parents of a tail bone for each leaf bone.

    Args:
        names: Bone names (B,).
        parents: Parent of each bone (B,).
        poses: Bone rest frames (B, 4, 4), the bone along its y axis.
        vertices: Rest vertices (V, 3), in the frames' coordinates.
        strongest: The bone each vertex follows most (V,).

    Returns:
        The tail bones' rest frames, names and parents.
    """
    leaves = sorted(set(range(len(names))) - set(int(p) for p in parents))
    frames = []
    for b in leaves:
        axis, head = poses[b, :3, 1], poses[b, :3, 3]
        reach = (vertices[strongest == b] - head) @ axis
        frame = poses[b].copy()
        frame[:3, 3] = head + axis * max(float(reach.max(initial=0.0)), 0.01)
        frames.append(frame)
    return np.array(frames), [f"{names[b]}_end" for b in leaves], leaves


def export(out: Path, sliders: dict[str, float]) -> None:
    """Write the body model file for the given slider values.

    Args:
        out: The ``.npz`` to write.
        sliders: Phenotype slider values; missing ones are Anny's default 0.5.
    """
    parts = []
    for topology in ("anny", COARSE_TOPOLOGY):
        model = _model(topology)
        with torch.no_grad():
            r = model.get_rest_model(_coefficients(model, sliders))
        weights = model.vertex_bone_weights.numpy()
        bones = model.vertex_bone_indices.numpy()
        order = np.argsort(-weights, axis=1)[:, :WEIGHTS_PER_VERTEX]
        value = np.take_along_axis(weights, order, 1)
        value /= value.sum(1, keepdims=True)
        parts.append((r["rest_vertices"][0].numpy() @ TO_POSETRAK.T, model.get_triangular_faces().numpy(),
                      np.take_along_axis(bones, order, 1), value, r["rest_bone_poses"][0].numpy()))
    (v, f, wi, wv, poses), (cv, cf, cwi, cwv, _) = parts
    rest = poses.copy()
    rest[:, :3, :] = TO_POSETRAK @ poses[:, :3, :]
    ends, end_names, end_parents = _end_bones(model.bone_labels, model.bone_parents, rest, v, wi[:, 0])
    rest = np.concatenate([rest, ends])
    names = list(model.bone_labels) + end_names
    parents = list(np.asarray(model.bone_parents)) + end_parents
    np.savez_compressed(
        out, vertices=np.vstack([v, cv]).astype(np.float32), faces=f.astype(np.int32),
        weight_index=np.vstack([wi, cwi]).astype(np.int16), weight_value=np.vstack([wv, cwv]).astype(np.float32),
        bone_names=np.array(names), bone_parents=np.asarray(parents, np.int32),
        bone_rest=rest.astype(np.float32),
        coarse_vertex_ids=np.arange(len(v), len(v) + len(cv), dtype=np.int32), coarse_faces=cf.astype(np.int32),
        phenotype=np.array([sliders.get(k, 0.5) for k in SLIDERS], np.float32), phenotype_names=np.array(SLIDERS))
    print(f"{out}: {len(v)} vertices ({len(cv)} coarse), {len(f)} triangles ({len(cf)} coarse), "
          f"{len(rest)} bones; " + ", ".join(f"{k} {sliders.get(k, 0.5):.3f}" for k in SLIDERS))


def main() -> None:
    """Parse the command line, fit if asked, and export."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--skeleton", type=Path, help="Posetrak skeleton YAML to fit the length sliders to")
    parser.add_argument("--phenotype", nargs="*", default=[], metavar="NAME=VALUE",
                        help=f"slider values, 0..1, of {', '.join(SLIDERS)}")
    args = parser.parse_args()
    sliders = {k: float(v) for k, v in (s.split("=") for s in args.phenotype)}
    unknown = set(sliders) - set(SLIDERS)
    if unknown:
        parser.error(f"unknown sliders {sorted(unknown)}")
    if args.skeleton:
        fixed = {k: v for k, v in sliders.items() if k not in FITTED}
        sliders, rows = fit_phenotype(_model("anny"), args.skeleton.read_text(encoding="utf-8"), fixed)
        print(f"{'bone':16s} {'joint':14s} subject  default  fitted")
        for bone, joint, t, b, a in rows:
            print(f"{bone:16s} {joint:14s} {t:.3f}  {b:.3f} {b / t - 1:+.0%}  {a:.3f} {a / t - 1:+.0%}")
        for name, k in (("default", 3), ("fitted", 4)):
            for which, sel in (("all bones", rows), ("bones over 10 cm", [r for r in rows if r[2] > 0.1])):
                e = np.array([r[k] / r[2] - 1 for r in sel])
                print(f"{name}, {which}: relative length error rms {np.sqrt(np.mean(e ** 2)):.1%}, "
                      f"max {np.max(np.abs(e)):.1%}")
    export(args.out, sliders)


if __name__ == "__main__":
    main()
