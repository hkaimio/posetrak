# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""blender_add_cameras.py — PROTOTYPE: add a tracking run's real cameras to a
Blender scene, placed in the tracker's world frame (= the Blender world of a
default BVH import) with the field of view and principal point of each
camera's undistorted intrinsics.

Run inside Blender, which needs bpy:

    blender --background IN.blend --python blender_add_cameras.py -- \\
        CAMERAS.json --save OUT.blend

``CAMERAS.json`` is written by make_blender_proxy_videos.py (per camera:
label, proxy width/height, fx/fy/cx/cy in proxy pixels, ``matrix_world``).
Cameras are named ``cam_<label>``; a rerun replaces them. The scene render
resolution is set to the proxy size, so the camera view frames the video
exactly. Blender has one pixel aspect per scene, so fy is not represented
separately from fx (they differ by well under 1 %).

Video backgrounds are added by blender_add_video_backgrounds.py.
"""

import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

SENSOR_WIDTH_MM = 36.0  # only the ratio to the lens matters


def add_cameras(config_path: Path) -> list[str]:
    cams = json.loads(Path(config_path).read_text(encoding="utf-8"))
    created = []
    for c in cams:
        name, data_name = f"cam_{c['label']}", f"camdata_{c['label']}"
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
        if data_name in bpy.data.cameras:
            bpy.data.cameras.remove(bpy.data.cameras[data_name])

        w, h = c["width"], c["height"]
        cam_data = bpy.data.cameras.new(data_name)
        cam_data.sensor_fit = "HORIZONTAL"
        cam_data.sensor_width = SENSOR_WIDTH_MM
        cam_data.lens = c["fx"] * SENSOR_WIDTH_MM / w
        cam_data.clip_end = 100.0
        # Lens shift is a fraction of the larger image dimension; positive x
        # moves the window right of the axis (principal point left of centre),
        # positive y up (principal point below centre, as image y points down).
        cam_data.shift_x = (w / 2.0 - c["cx"]) / max(w, h)
        cam_data.shift_y = (c["cy"] - h / 2.0) / max(w, h)

        obj = bpy.data.objects.new(name, cam_data)
        bpy.context.scene.collection.objects.link(obj)
        obj.matrix_world = Matrix(c["matrix_world"])
        created.append(name)
        print(f"Added {name}: lens={cam_data.lens:.2f} mm, {w}x{h}, loc={tuple(round(x, 3) for x in obj.location)}")

    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = cams[0]["width"], cams[0]["height"]
    scene.render.resolution_percentage = 100
    return created


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    add_cameras(Path(argv[0]))
    if "--save" in argv:
        out = argv[argv.index("--save") + 1]
        bpy.ops.wm.save_as_mainfile(filepath=out)
        print(f"Saved -> {out}")
