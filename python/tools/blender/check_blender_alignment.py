# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""check_blender_alignment.py — PROTOTYPE: check a Blender scene built with
make_blender_proxy_videos.py + blender_add_cameras.py against the tracker's
2D observations, and write overlay stills.

Plain Python. Input is the JSON of blender_project_armature.py (bone heads
projected through the scene's cameras at some BVH frames). Each BVH frame f
(first tracked frame ``--first-frame``, default 2) is tracker step
f - first_frame + 1. Per camera it compares the projected bone head of every
marker that sits at a joint origin (|offset| < 1 cm) with the marker's stored
observation of that step (``tracking_obs_results``, mode 0, undistorted pixels
of the full-size image), with the BVH frame also shifted by -2..+2 to show
that the timing minimum is at zero. Offsets are in full-size undistorted
pixels. Overlays: the proxy video frame with bones (green) and observations
(red).

    python check_blender_alignment.py --session S.db --run 8a6913b3 \
        --projections P.json --proxies DIR --out-dir DIR [--stills 2,3600,7201]
"""

import argparse
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--projections", required=True)
    ap.add_argument("--proxies", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--first-frame", type=int, default=2)
    ap.add_argument("--stills", default="")
    ap.add_argument("--full-width", type=int, default=3840)
    a = ap.parse_args()

    c = sqlite3.connect(f"file:{a.session}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    run = c.execute("SELECT * FROM tracking_runs WHERE id LIKE ? || '%'", (a.run,)).fetchone()
    cams, mrks = json.loads(run["active_camera_ids"]), json.loads(run["marker_names"])
    sk = yaml.safe_load(c.execute("SELECT yaml_content FROM skeletons WHERE id=?",
                                  (run["skeleton_id"],)).fetchone()[0])
    joint_markers = {m["name"]: m["parent"] for m in sk["markers"]
                     if m["name"] in mrks and max(abs(x) for x in m["offset"]) < 0.01}
    proj = json.load(open(a.projections))
    scale = a.full_width / proj["width"]
    person = c.execute("SELECT MIN(person_id) FROM tracking_results WHERE run_id=?", (run["id"],)).fetchone()[0]

    def obs(step):
        r = c.execute("SELECT obs_blob FROM tracking_obs_results WHERE run_id=? AND person_id=? AND tracker_step=?",
                      (run["id"], person, step)).fetchone()
        return np.frombuffer(r[0], dtype=np.float32).reshape(len(cams), len(mrks), 8) if r else None

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = sorted(int(f) for f in proj["frames"])
    rows = {}  # (cam, shift) -> list of offsets
    for f in frames:
        for d in (-2, -1, 0, 1, 2):
            g = f + d
            if str(g) not in proj["frames"]:
                continue
            ob = obs(f - a.first_frame + 1)
            if ob is None:
                continue
            for ci, cam in enumerate(cams):
                px = proj["frames"][str(g)]["cams"][cam]
                for mi, m in enumerate(mrks):
                    bone = joint_markers.get(m)
                    o = ob[ci, mi]
                    if bone is None or px.get(bone) is None or o[7] != 0 or np.isnan(o[0]) or o[5] != 1:
                        continue
                    rows.setdefault((cam, d), []).append(
                        np.hypot(px[bone][0] * scale - o[0], px[bone][1] * scale - o[1]))
    print(f"markers at joint origins: {len(joint_markers)}; frames {frames}")
    print("camera, shift(frames): n, median px, mean px  (inlier observations, full-size pixels)")
    for cam in cams:
        for d in (-2, -1, 0, 1, 2):
            v = rows.get((cam, d), [])
            if v:
                print(f"{cam:16s} {d:+d}: n={len(v):4d} median={np.median(v):6.1f} mean={np.mean(v):6.1f}")
    allv = [x for (cam, d), v in rows.items() if d == 0 for x in v]
    print(f"ALL shift 0: n={len(allv)} median={np.median(allv):.1f} mean={np.mean(allv):.1f}")
    for d in (-2, -1, 0, 1, 2):
        v = [x for (cam, dd), vv in rows.items() if dd == d for x in vv]
        print(f"ALL shift {d:+d}: n={len(v)} median={np.median(v):.1f} mean={np.mean(v):.1f}")

    for f in (int(x) for x in a.stills.split(",") if x):
        ob = obs(f - a.first_frame + 1)
        for ci, cam in enumerate(cams):
            cap = cv2.VideoCapture(str(Path(a.proxies) / f"{cam}_proxy.mp4"))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f - a.first_frame)
            ok, img = cap.read()
            cap.release()
            if not ok:
                continue
            px = proj["frames"][str(f)]["cams"][cam]
            par = proj["frames"][str(f)]["parents"]
            for b, p in px.items():
                q = px.get(par[b]) if par[b] else None
                if p and q:
                    cv2.line(img, tuple(int(x) for x in p), tuple(int(x) for x in q), (0, 255, 0), 2)
            for mi, m in enumerate(mrks):
                o = ob[ci, mi] if ob is not None else None
                if o is not None and o[7] == 0 and not np.isnan(o[0]):
                    cv2.circle(img, (int(o[0] / scale), int(o[1] / scale)), 5,
                               (0, 0, 255) if o[5] == 1 else (0, 165, 255), -1)
            cv2.imwrite(str(out / f"{cam}_f{f:04d}.png"), img)


if __name__ == "__main__":
    main()
