# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""blender_project_armature.py — PROTOTYPE: project an armature's bone heads
through the scene's ``cam_*`` cameras (Blender's own camera model) at given
frames and write the pixels to JSON, to check a camera/video setup against
2D data (see check_blender_alignment.py).

    blender --background SCENE.blend --python blender_project_armature.py -- \\
        ARMATURE OUT.json 2,500,3000

Pixels are in the camera's render resolution (the proxy video size), origin
top-left, y down. ``null`` when the bone is behind the camera.
"""

import json
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view

arm_name, out, frames = sys.argv[sys.argv.index("--") + 1:][:3]
arm = bpy.data.objects[arm_name]
scene = bpy.context.scene
W, H = scene.render.resolution_x, scene.render.resolution_y
cams = [o for o in bpy.data.objects if o.type == "CAMERA" and o.name.startswith("cam_")]
result = {"width": W, "height": H, "frames": {}}
for f in (int(x) for x in frames.split(",")):
    scene.frame_set(f)
    bpy.context.view_layer.update()
    heads = {pb.name: arm.matrix_world @ pb.head for pb in arm.pose.bones}
    entry = {"bones": {n: [p.x, p.y, p.z] for n, p in heads.items()}, "cams": {}}
    parents = {pb.name: (pb.parent.name if pb.parent else None) for pb in arm.pose.bones}
    entry["parents"] = parents
    for cam in cams:
        px = {}
        for n, p in heads.items():
            v = world_to_camera_view(scene, cam, p)
            px[n] = None if v.z <= 0 else [v.x * W, (1.0 - v.y) * H]
        entry["cams"][cam.name[4:]] = px
    result["frames"][str(f)] = entry
json.dump(result, open(out, "w"))
print("wrote", out)
