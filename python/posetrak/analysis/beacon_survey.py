# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Survey a static timing beacon from a still moment of the capture.

A static beacon is a rigid board of LED banks, each bound to an ArUco tag, that stays
in one place for the whole take. Its geometry is surveyed without a calibration video:
while a known marker body (the unlit T-wand by default) rests in view, the cameras and
the beacon tags are solved statically from the median ArUco corners of the still
moment, and each bank's LEDs are triangulated from their centres in a max-minus-min
image of the same moment, in which the blinking LEDs are the only things that change.

The result is a target file in the sync-device wand target format with
``"static": true``: one marker per tag and one bank of 14 LEDs per tag, in the frame
of the resting marker body. A bank is refused when fewer than two cameras find its
LEDs, or when an LED's reprojection error exceeds a quarter of the LED pitch in some
camera's image: the decoder follows each LED within 0.35 of a pitch of where the
target puts it, so a larger error would cost it LEDs.

LED order: LED 0 is the end of the strip on its tag's left, the side of the tag's
corners 0 and 3 seen face on, unless the bank is marked reversed.
"""

from dataclasses import dataclass, field
import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks

TARGET_SCHEMA = "sync-device.wand-target.v1"
WAVEFORM = "ring12-prbs17-32ms"
LEDS_PER_BANK = 14  # the sync-device target format's bank size
MAX_RESIDUAL_PITCH = 0.25  # refuse an LED reprojected further than this share of the pitch
MIN_CORNER_FRAMES = 3  # a marker counts in a camera when detected in at least this many frames


class SurveyRefused(ValueError):
    """The survey cannot give a trustworthy target; the message says why."""


@dataclass
class StillView:
    """What one camera saw during the still moment.

    Attributes:
        camera: The camera's name, for the report.
        K: 3x3 camera matrix, native distorted pixels.
        distortion: OpenCV distortion vector.
        corners: Marker id -> median corners (4x2 pixels) over the frames that saw it.
        lit: Per-pixel brightness change over the moment (max minus min), float array.
        frames: Frames read.
    """

    camera: str
    K: np.ndarray
    distortion: np.ndarray
    corners: dict
    lit: np.ndarray
    frames: int = 0


@dataclass
class BankResult:
    """One surveyed bank and its checks."""

    bank_id: int
    tag_id: int
    cameras: list
    points: np.ndarray | None = None  # 14x3, metres, body frame
    rms_px: dict = field(default_factory=dict)  # camera -> LED reprojection rms
    max_residual_pitch: float = math.nan  # worst LED error over the image pitch
    pitch_mm: tuple = (math.nan, math.nan, math.nan)  # min, median, max
    length_mm: float = math.nan  # LED 0 to LED 13
    straightness_mm: float = math.nan  # off-line rms
    refusal: str | None = None


def square_corners(size):
    """A square marker's corners in its own frame, OpenCV ArUco order (top left first)."""
    h = size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)


def read_still(path, start_s, end_s, dictionary, *, corner_every=6):
    """Median ArUco corners and the max-minus-min image of a file's still moment.

    Args:
        path: The video file.
        start_s: Start of the moment, seconds from the start of the file.
        end_s: Its end.
        dictionary: ArUco dictionary name, such as ``DICT_4X4_1000``.
        corner_every: Detect markers in every this many frames; every frame feeds the image.

    Returns:
        (corners, lit, frames): marker id -> median 4x2 corners over the frames that saw it
        at least ``MIN_CORNER_FRAMES`` times; float32 image of the smallest colour channel
        of max minus min; frames read.

    Raises:
        ValueError: If no frame of the range can be read.
    """
    import av

    from posetrak.analysis.native_video import frame_rotation, rotate

    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)),
        cv2.aruco.DetectorParameters())
    seen, high, low, frames = {}, None, None, 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        origin = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        container.seek(int((origin + start_s) / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            t = float(frame.pts * frame.time_base) - origin
            if t < start_s - 1e-6:
                continue
            if t > end_s:
                break
            image = rotate(frame.to_ndarray(format="bgr24"),
                           frame_rotation(container, stream, frame, str(path)))
            high = image.copy() if high is None else np.maximum(high, image, out=high)
            low = image.copy() if low is None else np.minimum(low, image, out=low)
            if frames % corner_every == 0:
                found, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
                for quad, marker in zip(found, [] if ids is None else ids.ravel()):
                    seen.setdefault(int(marker), []).append(quad.reshape(4, 2))
            frames += 1
    if high is None:
        raise ValueError(f"{path}: no frame between {start_s} s and {end_s} s")
    lit = (high.astype(np.int16) - low).min(axis=2).astype(np.float32)
    corners = {k: np.median(v, axis=0) for k, v in seen.items() if len(v) >= MIN_CORNER_FRAMES}
    return corners, lit, frames


def _project(points, pose, view):
    return cv2.projectPoints(np.asarray(points, float).reshape(-1, 3), pose[:3], pose[3:],
                             view.K, view.distortion)[0].reshape(-1, 2)


def _pnp(object_points, image_points, view, flags=cv2.SOLVEPNP_SQPNP):
    ok, rvec, tvec = cv2.solvePnP(object_points, image_points, view.K, view.distortion, flags=flags)
    if not ok:
        return None
    ok, rvec, tvec = cv2.solvePnP(object_points, image_points, view.K, view.distortion,
                                  rvec, tvec, True)
    return np.r_[rvec.ravel(), tvec.ravel()]


def _compose(camera_pose, local_pose):
    """World pose of a thing seen at *local_pose* (thing -> camera) by a camera at *camera_pose*."""
    Rc = cv2.Rodrigues(camera_pose[:3])[0]
    R = cv2.Rodrigues(local_pose[:3])[0]
    return np.r_[cv2.Rodrigues(Rc.T @ R)[0].ravel(), Rc.T @ (local_pose[3:] - camera_pose[3:])]


def _tag_points(pose, size):
    R = cv2.Rodrigues(pose[:3])[0]
    return square_corners(size) @ R.T + pose[3:6]


def solve_static(views, body, tag_ids, tag_size, *, free_size=False):
    """Camera poses and tag poses from the median corners of a still moment.

    The world is the marker body's frame. Cameras that see the body are posed from it,
    tags from the cameras that see them, and further cameras from the tags they see; a
    joint least-squares fit over all corners then refines every pose.

    Args:
        views: ``StillView`` per camera.
        body: Marker id -> 4x3 corners of the resting marker body, metres.
        tag_ids: The beacon's tag ids.
        tag_size: Their side, metres.
        free_size: Fit each tag's side too (to check the given size).

    Returns:
        (camera poses, tag corners, tag sizes, rms): camera name -> world-to-camera
        (rvec, t) as a 6-vector; tag id -> 4x3 world corners; tag id -> side;
        (camera, marker id) -> corner reprojection rms in pixels. Cameras and tags that
        cannot be reached are left out.

    Raises:
        SurveyRefused: If no camera sees the marker body.
    """
    obs = {(v.camera, k): q for v in views for k, q in v.corners.items()
           if k in body or k in tag_ids}
    by_name = {v.camera: v for v in views}
    cams, tags = {}, {}
    for v in views:
        ids = [k for k in v.corners if k in body]
        if ids:
            pose = _pnp(np.concatenate([body[k] for k in ids]),
                        np.concatenate([v.corners[k] for k in ids]), v)
            if pose is not None:
                cams[v.camera] = pose
    if not cams:
        raise SurveyRefused("No camera sees the resting marker body")
    square = square_corners(tag_size)
    while True:
        grown = False
        for (camera, k), q in obs.items():
            if k in tag_ids and k not in tags and camera in cams:
                local = _pnp(square, q, by_name[camera], cv2.SOLVEPNP_IPPE_SQUARE)
                if local is not None:
                    tags[k] = _compose(cams[camera], local)
                    grown = True
        for v in views:
            ids = [k for k in v.corners if k in tags]
            if v.camera not in cams and ids:
                pose = _pnp(np.concatenate([_tag_points(tags[k], tag_size) for k in ids]),
                            np.concatenate([v.corners[k] for k in ids]), v)
                if pose is not None:
                    cams[v.camera] = pose
                    grown = True
        if not grown:
            break
    cam_names, tag_list = sorted(cams), sorted(tags)
    keys = [key for key in obs if key[0] in cams and (key[1] in body or key[1] in tags)]
    width = 7 if free_size else 6

    def unpack(x):
        c = {n: x[6 * i:6 * i + 6] for i, n in enumerate(cam_names)}
        o = 6 * len(cam_names)
        t = {k: x[o + width * i:o + width * (i + 1)] for i, k in enumerate(tag_list)}
        return c, t

    def world(k, t):
        if k in body:
            return body[k]
        return _tag_points(t[k], t[k][6] if free_size else tag_size)

    def residuals(x):
        c, t = unpack(x)
        return np.concatenate([(_project(world(k, t), c[n], by_name[n]) - obs[(n, k)]).ravel()
                               for n, k in keys])

    x0 = np.concatenate([cams[n] for n in cam_names]
                        + [np.r_[tags[k], tag_size] if free_size else tags[k] for k in tag_list])
    fit = least_squares(residuals, x0, loss="soft_l1", f_scale=1.0)
    c, t = unpack(fit.x)
    rms = {}
    for n, k in keys:
        e = _project(world(k, t), c[n], by_name[n]) - obs[(n, k)]
        rms[(n, k)] = float(np.sqrt((e ** 2).sum(1).mean()))
    sizes = {k: float(t[k][6]) if free_size else tag_size for k in tag_list}
    return c, {k: world(k, t) for k in tag_list}, sizes, rms


def led_centres(lit, tag_quad, other_quads=(), *, reach=4.0, count=LEDS_PER_BANK):
    """The image centres of one bank's LEDs near its tag, in bank order.

    The lit pixels within *reach* tag sides of the tag, and nearer to it than to any
    other beacon tag the camera sees, form a line; its brightness profile has one peak
    per LED. Each peak is refined to the centroid of the lit pixels around it.

    Args:
        lit: Max-minus-min image.
        tag_quad: The bank's tag corners in this image (4x2).
        other_quads: The other beacon tags seen in this image.
        reach: Search radius in tag sides.
        count: LEDs per bank.

    Returns:
        count x 2 centres ordered from the tag's left (corners 0, 3) to its right, or
        None when the line does not show *count* LEDs.
    """
    q = np.asarray(tag_quad, float)
    centre = q.mean(0)
    side = float(np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]))
    h, w = lit.shape
    r = int(reach * side)
    x0, y0 = max(0, int(centre[0]) - r), max(0, int(centre[1]) - r)
    x1, y1 = min(w, int(centre[0]) + r + 1), min(h, int(centre[1]) + r + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xs - centre[0], ys - centre[1])
    mask = (d <= r) & (d > 0.75 * side)  # the tag itself does not blink
    for other in other_quads:
        oc = np.asarray(other, float).mean(0)
        mask &= d < np.hypot(xs - oc[0], ys - oc[1])
    roi = np.where(mask, lit[y0:y1, x0:x1], 0.0)
    if roi.max() <= 0:
        return None
    # The strip is the heaviest group of bright pixels once neighbouring LEDs are joined;
    # single bright pixels elsewhere (noise, reflections) would tilt the line and stretch it.
    bright = (roi > 0.5 * roi.max()).astype(np.uint8)
    joint = max(3, int(0.3 * side)) | 1
    labels = cv2.connectedComponents(cv2.dilate(bright, np.ones((joint, joint), np.uint8)))[1]
    weight = np.bincount(labels.ravel(), roi.ravel() * bright.ravel())
    weight[0] = 0
    sel = (labels == weight.argmax()) & (bright > 0)
    pts = np.c_[xs[sel], ys[sel]].astype(float)
    wts = roi[sel]
    mean = np.average(pts, 0, wts)
    u = np.linalg.svd((pts - mean) * np.sqrt(wts)[:, None], full_matrices=False)[2][0]
    t = (pts - mean) @ u
    span = t.max() - t.min()
    if span <= 0:
        return None
    pitch = span / (count - 0.5)
    normal = np.array([-u[1], u[0]])
    band = max(3, int(round(0.05 * side)))
    step = 0.5
    ts = np.arange(t.min() - pitch / 2, t.max() + pitch / 2, step)
    offsets = np.arange(-band, band + 1)
    samples = mean + ts[:, None, None] * u + offsets[None, :, None] * normal
    px = np.clip(np.rint(samples[..., 0]).astype(int), 0, w - 1)
    py = np.clip(np.rint(samples[..., 1]).astype(int), 0, h - 1)
    profile = gaussian_filter1d(lit[py, px].max(axis=1), 2)
    peaks, _ = find_peaks(profile, distance=max(1, int(0.6 * pitch / step)))
    if len(peaks) < count:
        return None
    peaks = np.sort(peaks[np.argsort(-profile[peaks])[:count]])
    out = []
    radius = max(2, int(0.4 * pitch))
    for i in peaks:
        c = mean + ts[i] * u
        cx, cy = int(round(c[0])), int(round(c[1]))
        gx0, gy0 = max(0, cx - radius), max(0, cy - radius)
        win = lit[gy0:cy + radius + 1, gx0:cx + radius + 1]
        weight = np.clip(win - 0.5 * win.max(), 0, None)
        if weight.sum() <= 0:
            return None
        gy, gx = np.mgrid[gy0:gy0 + win.shape[0], gx0:gx0 + win.shape[1]]
        out.append([(gx * weight).sum() / weight.sum(), (gy * weight).sum() / weight.sum()])
    out = np.array(out)
    return out[np.argsort(out @ (q[1] - q[0]))]


def triangulate(rays, poses, views):
    """One point seen by several cameras: linear start, then reprojection least squares.

    Args:
        rays: Camera name -> 2-vector pixel position.
        poses: Camera name -> 6-vector pose.
        views: Camera name -> ``StillView``.

    Returns:
        (point, camera name -> 2-vector reprojection error in pixels).
    """
    rows = []
    for n, p in rays.items():
        x, y = cv2.undistortPoints(np.asarray(p, float).reshape(1, 1, 2), views[n].K,
                                   views[n].distortion).ravel()
        P = np.c_[cv2.Rodrigues(poses[n][:3])[0], poses[n][3:]]
        rows += [x * P[2] - P[0], y * P[2] - P[1]]
    X = np.linalg.svd(np.array(rows))[2][-1]
    X = X[:3] / X[3]

    def residuals(point):
        return np.concatenate([_project(point, poses[n], views[n])[0] - p for n, p in rays.items()])

    X = least_squares(residuals, X).x
    return X, {n: _project(X, poses[n], views[n])[0] - p for n, p in rays.items()}


def survey(views, body, banks, tag_size, *, dictionary, reversed_banks=(), target_id, provenance):
    """Survey a static beacon from the still views of its cameras.

    Args:
        views: ``StillView`` per camera.
        body: Marker id -> 4x3 corners of the resting marker body, metres.
        banks: Bank id -> tag id.
        tag_size: Tag side, metres.
        dictionary: The tags' ArUco dictionary name.
        reversed_banks: Bank ids whose LED 0 is on the tag's right.
        target_id: The target's identity.
        provenance: Its provenance text.

    Returns:
        (target, report): the target document, or None when a bank is refused, and the
        report as a dict (``render_report`` puts it in words).

    Raises:
        SurveyRefused: If no camera sees the marker body.
    """
    tag_ids = set(banks.values())
    if len(tag_ids) != len(banks):
        raise SurveyRefused("Each bank needs its own tag")
    poses, tag_corners, _, rms = solve_static(views, body, tag_ids, tag_size)
    _, _, free_sizes, _ = solve_static(views, body, tag_ids, tag_size, free_size=True)
    by_name = {v.camera: v for v in views}
    results = []
    for bank_id, tag in sorted(banks.items()):
        found = {}
        for v in views:
            if v.camera not in poses or tag not in v.corners:
                continue
            others = [q for k, q in v.corners.items() if k in tag_ids and k != tag]
            centres = led_centres(v.lit, v.corners[tag], others)
            if centres is not None:
                found[v.camera] = centres[::-1] if bank_id in reversed_banks else centres
        result = BankResult(bank_id, tag, sorted(found))
        results.append(result)
        if tag not in tag_corners:
            result.refusal = "no camera sees its tag"
            continue
        if len(found) < 2:
            result.refusal = f"LEDs found by {len(found)} camera(s), 2 needed"
            continue
        points, errors = [], {n: [] for n in found}
        for i in range(LEDS_PER_BANK):
            X, e = triangulate({n: c[i] for n, c in found.items()}, poses, by_name)
            points.append(X)
            for n in found:
                errors[n].append(np.linalg.norm(e[n]))
        points = np.array(points)
        worst = 0.0
        for n, c in found.items():
            image_pitch = float(np.median(np.linalg.norm(np.diff(c, axis=0), axis=1)))
            worst = max(worst, max(errors[n]) / image_pitch)
            result.rms_px[n] = float(np.sqrt(np.mean(np.square(errors[n]))))
        gaps = np.linalg.norm(np.diff(points, axis=0), axis=1) * 1000
        centred = points - points.mean(0)
        direction = np.linalg.svd(centred)[2][0]
        off = centred - np.outer(centred @ direction, direction)
        result.points = points
        result.max_residual_pitch = worst
        result.pitch_mm = (float(gaps.min()), float(np.median(gaps)), float(gaps.max()))
        result.length_mm = float(np.linalg.norm(points[-1] - points[0]) * 1000)
        result.straightness_mm = float(np.sqrt((np.linalg.norm(off, axis=1) ** 2).mean()) * 1000)
        if worst > MAX_RESIDUAL_PITCH:
            result.refusal = (f"LED reprojection error {worst:.2f} of the pitch, "
                              f"more than {MAX_RESIDUAL_PITCH}")
    report = dict(
        cameras={n: dict(frames=by_name[n].frames, posed=n in poses) for n in sorted(by_name)},
        marker_rms_px={f"{n} {k}": round(v, 3) for (n, k), v in sorted(rms.items())},
        tag_size_m=tag_size,
        fitted_tag_sizes_m={k: round(v, 4) for k, v in sorted(free_sizes.items())},
        banks=[dict(bank=r.bank_id, tag=r.tag_id, cameras=r.cameras,
                    rms_px={n: round(v, 3) for n, v in r.rms_px.items()},
                    max_residual_pitch=round(r.max_residual_pitch, 3),
                    pitch_mm=[round(v, 1) for v in r.pitch_mm], length_mm=round(r.length_mm, 1),
                    straightness_mm=round(r.straightness_mm, 2), refusal=r.refusal)
               for r in results],
    )
    if any(r.refusal for r in results):
        return None, report
    target = dict(
        schema=TARGET_SCHEMA, id=target_id, dictionary=dictionary, waveform=WAVEFORM,
        provenance=provenance, static=True,
        markers=[dict(id=k, corners=tag_corners[k].tolist()) for k in sorted(tag_ids)],
        banks=[dict(id=r.bank_id, marker_id=r.tag_id, points=r.points.tolist()) for r in results],
    )
    return target, report


def render_report(report):
    """The survey report in words, one line per finding."""
    lines = []
    for n, c in report["cameras"].items():
        lines.append(f"camera {n}: {c['frames']} frames" + ("" if c["posed"] else ", not posed"))
    lines.append("marker corner rms px: " + ", ".join(
        f"{k} {v:.2f}" for k, v in report["marker_rms_px"].items()))
    lines.append(f"tag sizes fitted (given {report['tag_size_m'] * 100:.1f} cm): " + ", ".join(
        f"{k} {v * 100:.1f} cm" for k, v in report["fitted_tag_sizes_m"].items()))
    for b in report["banks"]:
        head = f"bank {b['bank']} (tag {b['tag']}), cameras {', '.join(b['cameras']) or 'none'}: "
        if b["rms_px"]:
            head += ("LED rms px " + ", ".join(f"{n} {v:.2f}" for n, v in b["rms_px"].items())
                     + f"; worst {b['max_residual_pitch']:.2f} pitch; pitch mm "
                     + "/".join(f"{v:.1f}" for v in b["pitch_mm"])
                     + f" (min/median/max); length {b['length_mm']:.0f} mm; "
                     f"straightness {b['straightness_mm']:.1f} mm rms")
        if b["refusal"]:
            head += ("; " if b["rms_px"] else "") + "REFUSED: " + b["refusal"]
        lines.append(head)
    return "\n".join(lines)
