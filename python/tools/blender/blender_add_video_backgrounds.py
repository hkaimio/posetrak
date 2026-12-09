# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""blender_add_video_backgrounds.py — PROTOTYPE: attach each camera's
undistorted proxy video (make_blender_proxy_videos.py) as that camera's
background, so looking through the camera shows the animation over the footage.

Run inside Blender after blender_add_cameras.py:

    blender --background IN.blend --python blender_add_video_backgrounds.py -- \\
        MANIFEST.json --save OUT.blend [--first-frame 2]

Timing: proxy frame k is the video frame at the time of tracker step k+1, and
a BVH exported with its rest frame has the rest pose at frame 1 and step 1 at
frame 2, so each clip starts at scene frame 2 (``--first-frame``; use 1 for a
BVH exported without the rest frame). The proxies already hold one frame per
tracker step, so no speed change is needed however the real camera rates
differ.
"""

import json
import sys
from pathlib import Path

import bpy

def add_video_backgrounds(manifest_path: Path, first_frame: int = 2) -> None:
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    for entry in manifest:
        cam_name = f"cam_{entry['label']}"
        cam_obj = bpy.data.objects.get(cam_name)
        if cam_obj is None:
            print(f"WARNING: no camera object {cam_name!r} -- run blender_add_cameras.py first")
            continue

        clip_path = str(Path(entry["proxy_path"]).resolve())
        clip = bpy.data.movieclips.load(clip_path)
        # Datablock-level (Blender 5.x's MovieClipUser dropped frame_start/
        # frame_offset entirely -- confirmed by introspecting its actual RNA
        # properties, which are now just frame_current/proxy_render_size/
        # use_render_undistorted): "global scene frame at which this clip's
        # own frame 0 plays" -- applies uniformly to every user of this
        # clip, background image here and the compositor's Movie Clip node
        # alike.
        clip.frame_start = first_frame
        clip.frame_offset = 0

        cam_data = cam_obj.data
        cam_data.show_background_images = True
        # Clear any previous background images on this camera (re-run safety).
        while cam_data.background_images:
            cam_data.background_images.remove(cam_data.background_images[0])
        bg = cam_data.background_images.new()
        bg.source = "MOVIE_CLIP"
        bg.clip = clip
        bg.clip_user.use_render_undistorted = False  # already undistorted by our own proxy step
        bg.alpha = 1.0
        bg.display_depth = "BACK"

        print(f"{cam_name}: background <- {clip_path}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    first = int(argv[argv.index("--first-frame") + 1]) if "--first-frame" in argv else 2
    add_video_backgrounds(Path(argv[0]), first)
    if "--save" in argv:
        out = argv[argv.index("--save") + 1]
        bpy.ops.wm.save_as_mainfile(filepath=out)
        print(f"Saved -> {out}")
