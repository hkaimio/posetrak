# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Export SOMA-X's neutral body to the body model file the person view draws.

SOMA-X (NVIDIA, code and assets Apache-2.0) ships the shape and mesh in ``SOMA_neutral.npz``
and the rig (bind pose, bind shape, skin weights) in ``SOMA_template_rig.usda``. This script
reads both and writes the small ``.npz`` that ``app.ui.body_model.BodyModel`` reads: rest mesh
and its coarse level of detail, the four strongest skin weights per vertex, bone names,
parents and bind frames, in metres. Point ``$POSETRAK_BODY_MODEL`` at the result.

It needs the ``py-soma-x`` package (which brings torch) and ``usd-core``, so run it in a
separate environment, not the application's::

    python export_soma_body.py ASSETS_DIR OUT.npz

ASSETS_DIR holds the two files above (Hugging Face ``nvidia/SOMA-X``, revision ``v0.3.3``).
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix
from soma.io import load_rig_from_usd

WEIGHTS_PER_VERTEX = 4


def export(assets: Path, out: Path) -> None:
    """Write the body model file.

    Args:
        assets: Directory with ``SOMA_neutral.npz`` and ``SOMA_template_rig.usda``.
        out: The ``.npz`` to write.

    Raises:
        ValueError: If the assets are not in centimetres, Y up and facing +Z, or the rig's
            mesh does not match the neutral mesh.
    """
    core = np.load(assets / "SOMA_neutral.npz")
    meta = json.loads(str(core["metadata"]))
    if (meta["units"], meta["up_axis"], meta["forward_axis"]) != ("centimeters", "+Y", "+Z"):
        raise ValueError(f"unexpected SOMA conventions: {meta['units']}, {meta['up_axis']}, {meta['forward_axis']}")
    rig = load_rig_from_usd(assets / "SOMA_template_rig.usda")
    verts = np.asarray(rig["bind_shape"], np.float64) / 100.0
    if verts.shape != core["mean"].shape:
        raise ValueError(f"rig mesh {verts.shape} is not the neutral mesh {core['mean'].shape}")
    parents = np.asarray(rig["joint_parent_ids"], np.int32).copy()
    parents[0] = -1  # SOMA's root names itself as its parent
    bind = np.asarray(rig["bind_pose_world"], np.float64).copy()
    bind[:, :3, 3] /= 100.0
    weights = csc_matrix((rig["skinning_weights_data"], rig["skinning_weights_indices"],
                          rig["skinning_weights_indptr"]), shape=tuple(rig["skinning_weights_shape"])).toarray()
    if weights.shape[0] != len(verts):
        weights = weights.T
    index = np.argsort(-weights, axis=1)[:, :WEIGHTS_PER_VERTEX]
    value = np.take_along_axis(weights, index, 1)
    value /= value.sum(1, keepdims=True)
    np.savez_compressed(
        out, vertices=verts.astype(np.float32), faces=core["triangles"].astype(np.int32),
        weight_index=index.astype(np.int16), weight_value=value.astype(np.float32),
        bone_names=np.array([str(n) for n in rig["joint_names"]]), bone_parents=parents,
        bone_rest=bind.astype(np.float32),
        coarse_vertex_ids=core["lod_mid_to_low"].astype(np.int32),
        coarse_faces=core["triangles_low"].astype(np.int32))
    print(f"{out}: {len(verts)} vertices ({len(core['lod_mid_to_low'])} coarse), "
          f"{len(core['triangles'])} triangles ({len(core['triangles_low'])} coarse), {len(parents)} bones")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
