# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Survey a static timing beacon from a still moment of the capture or a walk around it.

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

The walkaround survey (``read_walkaround``, ``survey_walkaround``) needs one camera instead:
it is walked around the beacon with every LED lit, the camera pose of each sharp frame and the
tags' poses are fitted together to the tag corners, and each LED is triangulated over the frames
with the camera poses held fixed. Its target is in the frame of the tag of the lowest bank
number.

LED order: LED 0 is the end of the strip on its tag's left, the side of the tag's
corners 0 and 3 seen face on, unless the bank is marked reversed.
"""

from dataclasses import dataclass, field
import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from posetrak.sync.qualification_text import ACCEPTED_SURVEY
from scipy.signal import find_peaks

TARGET_SCHEMA = "sync-device.wand-target.v1"
WAVEFORM = "ring12-prbs17-32ms"
LEDS_PER_BANK = 14  # the sync-device target format's bank size
MAX_RESIDUAL_PITCH = 0.25  # refuse an LED reprojected further than this share of the pitch
# A person may accept a survey up to here. The decoder holds an LED only within about this distance of its surveyed
# place. On rendered videos of a strip whose survey is wrong by up to 0.30 at one end the timing stays as it was, and
# from 0.35 near cameras do not read the code: a worse survey loses cameras, and does not shift their times.
MAX_ACCEPTED_PITCH = 0.30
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
    led_error_pitch: np.ndarray | None = None  # 14x2, median and largest error of each LED over the image pitch
    over_limit: bool = False  # accepted with an error over MAX_RESIDUAL_PITCH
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
        win = lit[gy0:max(gy0, cy + radius + 1), gx0:max(gx0, cx + radius + 1)]
        if win.size == 0:  # the peak lies outside the image
            return None
        weight = np.clip(win - 0.5 * win.max(), 0, None)
        if weight.sum() <= 0:
            return None
        gy, gx = np.mgrid[gy0:gy0 + win.shape[0], gx0:gx0 + win.shape[1]]
        out.append([(gx * weight).sum() / weight.sum(), (gy * weight).sum() / weight.sum()])
    out = np.array(out)
    return out[np.argsort(out @ (q[1] - q[0]))]


def _led_error_refusal(errors, high, accept):
    """Whether a bank's LED errors are too large, and which LEDs they are.

    Args:
        errors: 14 x 2: per LED the median error and the high one that the limit is for, in LED pitches.
        high: What the high one is, in words.
        accept: Accept errors up to ``MAX_ACCEPTED_PITCH``.

    Returns:
        (why the bank is refused or None, whether it is accepted over the normal limit).
    """
    worst = float(np.max(errors[:, 1]))
    if worst <= MAX_RESIDUAL_PITCH:
        return None, False
    if accept and worst <= MAX_ACCEPTED_PITCH:
        return None, True
    limit = MAX_ACCEPTED_PITCH if accept else MAX_RESIDUAL_PITCH
    leds = ", ".join(f"LED {i} (median {m:.2f}, {high} {e:.2f})"
                     for i, (m, e) in enumerate(errors) if e > limit)
    return (f"LED reprojection error {worst:.3g} of the pitch, more than {limit:g}: {leds}. Possible causes to "
            "check: an end of the LED strip is loose, bright reflections beside the row, blurred pictures"), False


def _accepted(provenance, banks):
    """A target's provenance, with the errors of the banks that were accepted over the normal limit.

    The decoder passes on only the fields of a target that it knows, and the provenance is the one that takes
    words; :func:`~posetrak.sync.qualification_text.survey_note` finds them there.

    Args:
        provenance: The provenance text.
        banks: The report's banks.
    """
    over = [f"bank {b['bank']} {b['max_residual_pitch']:.2f}" for b in banks if b["over_limit"]]
    return provenance + (f"; {ACCEPTED_SURVEY} {MAX_RESIDUAL_PITCH:g} of the LED spacing: {', '.join(over)}"
                         if over else "")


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


def survey(views, body, banks, tag_size, *, dictionary, reversed_banks=(), target_id, provenance,
           accept_led_error=False):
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
        accept_led_error: Accept LED errors up to ``MAX_ACCEPTED_PITCH``; the target's provenance says so.

    Returns:
        (target, report): the target document, or None when a bank is refused, and the
        report as a dict (``render_report`` puts it in words).

    Raises:
        SurveyRefused: If no camera sees the marker body.
    """
    tag_ids = set(banks.values())
    if len(tag_ids) != len(banks):
        raise SurveyRefused("Each bank needs its own marker")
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
            result.refusal = "no camera sees its marker"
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
        ratios = []
        for n, c in found.items():
            image_pitch = float(np.median(np.linalg.norm(np.diff(c, axis=0), axis=1)))
            ratios.append(np.array(errors[n]) / image_pitch)
            result.rms_px[n] = float(np.sqrt(np.mean(np.square(errors[n]))))
        gaps = np.linalg.norm(np.diff(points, axis=0), axis=1) * 1000
        centred = points - points.mean(0)
        direction = np.linalg.svd(centred)[2][0]
        off = centred - np.outer(centred @ direction, direction)
        result.points = points
        result.led_error_pitch = np.stack([np.median(ratios, axis=0), np.max(ratios, axis=0)], axis=1)
        result.max_residual_pitch = float(result.led_error_pitch[:, 1].max())
        result.pitch_mm = (float(gaps.min()), float(np.median(gaps)), float(gaps.max()))
        result.length_mm = float(np.linalg.norm(points[-1] - points[0]) * 1000)
        result.straightness_mm = float(np.sqrt((np.linalg.norm(off, axis=1) ** 2).mean()) * 1000)
        result.refusal, result.over_limit = _led_error_refusal(result.led_error_pitch, "largest", accept_led_error)
    report = dict(
        cameras={n: dict(frames=by_name[n].frames, posed=n in poses) for n in sorted(by_name)},
        marker_rms_px={f"{n} {k}": round(v, 3) for (n, k), v in sorted(rms.items())},
        tag_size_m=tag_size,
        fitted_tag_sizes_m={k: round(v, 4) for k, v in sorted(free_sizes.items())},
        banks=[dict(bank=r.bank_id, tag=r.tag_id, cameras=r.cameras,
                    rms_px={n: round(v, 3) for n, v in r.rms_px.items()},
                    max_residual_pitch=round(r.max_residual_pitch, 3), over_limit=r.over_limit,
                    led_error_pitch=None if r.led_error_pitch is None else r.led_error_pitch.round(3).tolist(),
                    pitch_mm=[round(v, 1) for v in r.pitch_mm], length_mm=round(r.length_mm, 1),
                    straightness_mm=round(r.straightness_mm, 2), refusal=r.refusal)
               for r in results],
    )
    if any(r.refusal for r in results):
        return None, report
    target = dict(
        schema=TARGET_SCHEMA, id=target_id, dictionary=dictionary, waveform=WAVEFORM,
        provenance=_accepted(provenance, report["banks"]), static=True,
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
    lines.append(f"marker sizes fitted (given {report['tag_size_m'] * 100:.1f} cm): " + ", ".join(
        f"{k} {v * 100:.1f} cm" for k, v in report["fitted_tag_sizes_m"].items()))
    for b in report["banks"]:
        head = f"bank {b['bank']} (marker {b['tag']}), cameras {', '.join(b['cameras']) or 'none'}: "
        if b["rms_px"]:
            head += ("LED rms px " + ", ".join(f"{n} {v:.2f}" for n, v in b["rms_px"].items())
                     + f"; worst {b['max_residual_pitch']:.2f} pitch; pitch mm "
                     + "/".join(f"{v:.1f}" for v in b["pitch_mm"])
                     + f" (min/median/max); length {b['length_mm']:.0f} mm; "
                     f"straightness {b['straightness_mm']:.1f} mm rms")
        if b["over_limit"]:
            head += f"; ACCEPTED over the normal limit of {MAX_RESIDUAL_PITCH:g} pitch"
        if b["refusal"]:
            head += ("; " if b["rms_px"] else "") + "REFUSED: " + b["refusal"]
        lines.append(head)
    return "\n".join(lines)


# ------------------------------------------------------------------ is the survey still right?

PLACE_TOLERANCE = 0.3  # a light this near to a surveyed LED, in pitches, is that LED
PLACE_REACH = 3.5  # lights are searched this many pitches beyond the ends of the row
MIN_LIGHT_PICTURES = 3  # a light seen in fewer pictures does not count
MIN_ROW_LIGHTS = 12  # fewer separate lights do not show where a row of 14 is
MIN_BETWEEN = 3  # so many lights between the places of a row, as on a strip bent at one end, displace it
MIN_PLACE_PITCH_PX = 8.0  # LEDs closer together run into each other


def _row_places(points, row):
    """Pixel positions in the coordinates of a row of LEDs seen in the image.

    Args:
        points: N x 2 pixels.
        row: 14 x 2 pixels of the LEDs.

    Returns:
        N x 2: the position along the row, 0 at the first LED and 13 at the last, and the distance from the
        row in pitches.
    """
    along = (row[-1] - row[0]) / np.linalg.norm(row[-1] - row[0])
    across = np.array([-along[1], along[0]])
    pitch = float(np.median(np.linalg.norm(np.diff(row, axis=0), axis=1)))
    t, s = (points - row[0]) @ along, (row - row[0]) @ along
    place = np.interp(t, s, np.arange(LEDS_PER_BANK, dtype=float))
    place += np.minimum(t, 0) / pitch + np.maximum(t - s[-1], 0) / pitch
    return np.c_[place, ((points - row[0]) @ across - np.interp(t, s, (row - row[0]) @ across)) / pitch]


def _lights_off_places(sightings):
    """Whether the lights of a row are beside its surveyed places.

    A row moved by a whole LED still has a light at nearly every place and is not told from one that is in place;
    where its code is shows that (:func:`posetrak.analysis.quick_wand.code_shift`).

    Args:
        sightings: N x 3: picture number, position along the row and distance from it (:func:`_row_places`).

    Returns:
        ``dict(displaced, lights, at_places, between)``: whether a row of separate lights is seen and too few of
        them are at a place or too many between two; how many separate lights there are; how many of the 14
        places have one; and how many are between two places.
    """
    def pictures(rows, place, off):
        return len(np.unique(rows[np.hypot(rows[:, 1] - place, rows[:, 2] - off) <= PLACE_TOLERANCE, 0]))

    lights, between, rest = 0, 0, sightings
    while len(rest):  # the most often seen light first, then what is not part of it
        counts = [pictures(rest, *place) for place in rest[:, 1:]]
        best = int(np.argmax(counts))
        if counts[best] < MIN_LIGHT_PICTURES:
            break
        place = rest[best, 1]
        lights += 1
        between += 0 < place < LEDS_PER_BANK - 1 and abs(place - round(place)) > PLACE_TOLERANCE
        rest = rest[abs(rest[:, 1] - place) > 0.6]
    at = sum(pictures(sightings, k, 0.0) >= MIN_LIGHT_PICTURES for k in range(LEDS_PER_BANK))
    return dict(displaced=lights >= MIN_ROW_LIGHTS and (at < MIN_ROW_LIGHTS - 1 or between >= MIN_BETWEEN),
                lights=lights, at_places=at, between=int(between))


def led_places(images, target, K, distortion):
    """Where a static beacon's lights are, against where its survey puts them, from single pictures of a take.

    The camera and the beacon stay still, so the markers' median corners give the pose, from the markers
    alone: a pose helped by the LEDs would follow a strip that has moved. Lights found near each bank's row in all
    pictures together are compared with the surveyed places. A light counts when several pictures show it at
    the same place, so passing things do not.

    Args:
        images: Pictures (BGR) spread over the take.
        target: The target document.
        K: 3x3 camera matrix, native distorted pixels.
        distortion: OpenCV distortion vector.

    Returns:
        Bank id -> ``(row, found, first)`` for the banks whose marker was seen in several pictures and stayed in place:
        the surveyed LEDs' pixels (14 x 2), what :func:`_lights_off_places` says with the number of
        ``pictures``, and the number of the first picture that shows the marker. LEDs too close together in the picture give no lights.
    """
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, target["dictionary"])), params)
    K, distortion = np.asarray(K, float), np.asarray(distortion, float).ravel()
    corners = {m["id"]: np.array(m["corners"], float) for m in target["markers"]}
    seen = {bank["id"]: [] for bank in target["banks"]}  # bank -> (picture number, corners, spots)

    def row_of(bank, quad):
        found = cv2.solvePnPGeneric(corners[bank["marker_id"]], quad, K, distortion, flags=cv2.SOLVEPNP_IPPE)
        if not found[0]:
            return None, 0.0
        row = cv2.projectPoints(np.array(bank["points"], float), found[1][0], found[2][0], K, distortion)[0]
        return row.reshape(-1, 2), float(np.median(np.linalg.norm(np.diff(row.reshape(-1, 2), axis=0), axis=1)))

    for number, image in enumerate(images):
        found, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        quads = dict(zip(() if ids is None else (int(k) for k in ids.ravel()), found))
        for bank in target["banks"]:
            if bank["marker_id"] not in quads:
                continue
            quad = quads[bank["marker_id"]].reshape(4, 2).astype(float)
            row, pitch = row_of(bank, quad)
            if row is None or not np.isfinite(row).all() or pitch < MIN_PLACE_PITCH_PX:
                seen[bank["id"]].append((number, quad, np.zeros((0, 2))))
                continue
            low = np.maximum(0, row.min(0) - (PLACE_REACH + 1) * pitch).astype(int)
            high = np.maximum(0, row.max(0) + (PLACE_REACH + 1) * pitch).astype(int)
            crop = image[low[1]:high[1], low[0]:high[0]]
            spots = np.zeros((0, 2))
            if min(crop.shape[:2]) > 2:
                # As long as the marker surveys' kernel is on a marker with this pitch.
                spots = _spot_peaks(_spot_map(crop.min(axis=2), 4 * pitch))[0] + low
            seen[bank["id"]].append((number, quad, spots))
    result = {}
    for bank in target["banks"]:
        rows = seen[bank["id"]]
        if len(rows) < MIN_LIGHT_PICTURES:
            continue
        quads = np.array([q for _, q, _ in rows])
        row, pitch = row_of(bank, np.median(quads, axis=0))
        still = np.median(np.abs(quads - np.median(quads, axis=0)).max(axis=(1, 2))) <= PLACE_TOLERANCE * pitch / 2
        if row is None or not still or not np.isfinite(row).all():
            continue
        places = np.concatenate([np.c_[np.full(len(s), i), _row_places(s, row)] for i, _, s in rows])
        near = (np.abs(places[:, 2]) <= 1.2) & (np.abs(places[:, 1] - 6.5) <= 6.5 + PLACE_REACH)
        result[bank["id"]] = row, dict(_lights_off_places(places[near]), pictures=len(rows)), rows[0][0]
    return result


# ------------------------------------------------------------------ one-camera walkaround

MIN_WALK_FRAMES = 8  # frames in which a bank's 14 LEDs must agree
MIN_DIRECTIONS = 3  # distinct viewing directions a bank needs ...
DIRECTION_STEP_DEG = 5.0  # ... at least this far apart
MIN_SPREAD_DEG = 15.0  # widest angle between two of a bank's viewing directions
OUTLIER_PITCH = 0.5  # a sighting further than this share of the pitch is not the LED
MIN_INLIER_SHARE = 0.5  # an LED whose sightings agree less often than this refuses its bank
# Views further off the normal of a bank's tag do not place or judge its LEDs. From the side the row
# looks turned against its tag: the worst LED is off by about 0.1 pitch in views up to 55 deg, 0.25 at
# 60 to 65 and 0.4 at 70 to 75, because the image pitch shrinks and because the error in pixels grows
# two to three times. A few such views would decide the 95th percentile of a beacon that is fine where
# cameras stand. The angle is the tag's, as a row of LEDs has no normal of its own: a tag turned by x
# deg against the strip's face lets in views up to 60 + x deg off that face on one side and 60 - x on
# the other, and a large x shows as a larger LED error on the first.
MAX_LED_VIEW_DEG = 60.0
LED_REACH = 4.0  # LEDs are searched, and must lie, within this many tag sides of their tag


@dataclass
class Walkaround:
    """What one camera saw walking around a static beacon with all its LEDs lit.

    Attributes:
        frames: Sharp sampled frames that show a known tag; corners undistorted.
        leds: Per entry of *frames*, bank id -> 14x2 undistorted LED centres in the order
            ``walk_leds`` gives (from the tag's left), for each bank whose LEDs were found.
        sampled: Frames sampled.
        blurred: Sampled frames refused as blurred.
        without_tags: Sampled frames without a known tag.
        blur_px: Per entry of *frames*, its tags' edge width (``edge_width_px``).
    """

    frames: list
    leds: list
    sampled: int = 0
    blurred: int = 0
    without_tags: int = 0
    blur_px: list = field(default_factory=list)


def edge_width_px(gray, quad):
    """How many pixels a tag's black-white edges take: 2 to 3 when sharp, more when blurred.

    The tag's contrast (5th to 95th percentile) over its steepest gradient (99th percentile)
    inside the tag's bounding box; a step blurred over w pixels has a gradient of contrast / w.
    The gradient is taken across columns and across rows apart and the flatter one counts, as
    motion blurs only the edges across the motion.

    Args:
        gray: The frame, single channel.
        quad: The tag's corners (4x2), native pixels.

    Returns:
        The edge width in pixels, infinite for a tag without contrast.
    """
    q = np.asarray(quad, float)
    h, w = gray.shape
    x0, y0 = np.clip(np.floor(q.min(0)).astype(int), 0, [w, h])
    x1, y1 = np.clip(np.ceil(q.max(0)).astype(int) + 1, 0, [w, h])
    roi = gray[y0:y1, x0:x1].astype(np.float32)
    if roi.shape[0] < 3 or roi.shape[1] < 3:
        return math.inf
    lo, hi = np.percentile(roi, [5, 95])
    gy, gx = np.gradient(roi)
    peak = min(float(np.percentile(np.abs(gx), 99)), float(np.percentile(np.abs(gy), 99)))
    return (hi - lo) / peak if peak > 0 else math.inf


SPOT_KERNEL = 0.15  # line kernel length in tag sides: longer than an LED spot, shorter than an edge
SPOT_WORK_SIDE = 100.0  # spots are found where the tag side is at most this many pixels
SPOT_LEVEL = 40  # least top-hat response of a candidate LED spot, grey levels
MAX_SPOTS = 400  # the strongest candidate spots kept per tag
ROW_ANGLE_DEG = 15.0  # a row runs at most this far from its tag's top edge, in the tag's plane
ROW_TOLERANCE = 0.25  # a spot belongs to the row within this share of the pitch of its place
ROW_MAX_RESIDUAL = 0.12  # rms distance of a row's spots from an even line, in pitches
ROW_END_SHARE = 0.9  # a spot one pitch beyond a row's end at least this bright makes the row ambiguous


def _line_kernels(length):
    """Line structuring elements of *length* pixels in eight directions, 22.5 degrees apart."""
    kernels, c = [], (length - 1) / 2
    for angle in np.radians(np.arange(0, 180, 22.5)):
        d = np.array([np.cos(angle), np.sin(angle)]) * c
        k = np.zeros((length, length), np.uint8)
        cv2.line(k, tuple(np.rint(c - d).astype(int)), tuple(np.rint(c + d).astype(int)), 1, 1)
        kernels.append(k)
    return kernels


def _spot_map(channel, side):
    """What is brighter than its surroundings in every direction: the smallest white top-hat of
    *channel* with line kernels of ``SPOT_KERNEL`` tag sides in eight directions.

    Spots stay; bright areas (paper, walls, windows) and thin bright edges (a lit plank edge, a
    cable), into which the kernel along them fits, go. A round kernel keeps such edges, and they
    can outshine the LEDs.

    Args:
        channel: One 8-bit channel.
        side: The tag side in this image, pixels.

    Returns:
        The response, same shape and type as *channel*.
    """
    out = None
    for kernel in _line_kernels(max(3, int(SPOT_KERNEL * side)) | 1):
        hat = cv2.morphologyEx(channel, cv2.MORPH_TOPHAT, kernel)
        out = hat if out is None else np.minimum(out, hat)
    return out


def _spot_peaks(spot):
    """Local maxima of the lightly smoothed *spot* map of at least ``SPOT_LEVEL``.

    Returns:
        (N x 2 pixel positions, N responses), the ``MAX_SPOTS`` strongest.
    """
    smooth = cv2.GaussianBlur(spot.astype(np.float32), (0, 0), 1.0)
    ys, xs = np.nonzero((smooth >= cv2.dilate(smooth, np.ones((5, 5), np.uint8))) & (smooth >= SPOT_LEVEL))
    values = smooth[ys, xs]
    keep = np.argsort(-values)[:MAX_SPOTS]
    return np.c_[xs, ys][keep].astype(float), values[keep]


def _even_row(points, brightness, max_pitch):
    """The 14 points that form a bank's row, ordered from the tag's left.

    *points* are in the tag's plane (tag sides, x along its top edge). A strip parallel to that
    edge maps there to a line parallel to x with its LEDs evenly spaced, from any viewpoint and at
    any distance of the strip from the tag's plane: central projection onto a plane parallel to a
    line scales the line uniformly. So every pair of points at most ``ROW_ANGLE_DEG`` off x seeds
    a row, grown one pitch at a time with the pitch refitted, and kept when it has 14 points with
    an rms off an even line of at most ``ROW_MAX_RESIDUAL`` pitch. A row is refused as ambiguous
    when a point one pitch beyond either end is nearly as bright as its LEDs: a longer row, or this
    one shifted by an LED. The strip's end caps and glow past its connector are dimmer. Of the
    rows left, the brightest wins.

    Args:
        points: N x 2 candidate spots in the tag's plane.
        brightness: N core brightnesses of the spots.
        max_pitch: Longest pitch to consider, tag sides.

    Returns:
        14 indices into *points*, or None.
    """
    from scipy.spatial import cKDTree

    if len(points) < LEDS_PER_BANK:
        return None
    tree = cKDTree(points)
    slope = math.tan(math.radians(ROW_ANGLE_DEG))
    pairs = tree.query_pairs(max_pitch, output_type="ndarray")
    if not len(pairs):
        return None
    pairs = np.r_[pairs, pairs[:, ::-1]]
    step = points[pairs[:, 1]] - points[pairs[:, 0]]
    ok = (step[:, 0] > 0) & (np.abs(step[:, 1]) <= slope * step[:, 0])
    first, step = pairs[ok, 0], step[ok]
    chain = [first, pairs[ok, 1]]
    for k in range(2, LEDS_PER_BANK):
        distance, nearest = tree.query(points[first] + k * step)
        hit = distance < ROW_TOLERANCE * np.hypot(step[:, 0], step[:, 1])
        first, nearest = first[hit], nearest[hit]
        chain = [c[hit] for c in chain] + [nearest]
        step = (points[nearest] - points[first]) / k
        if not len(first):
            return None
    index = np.arange(LEDS_PER_BANK)
    best = None
    for row in np.unique(np.array(chain).T, axis=0):
        if len(set(row)) != LEDS_PER_BANK:
            continue
        (dx, dy), origin = np.polyfit(index, points[row], 1)
        pitch = math.hypot(dx, dy)
        if dx <= 0 or abs(dy) > slope * dx:
            continue
        line = origin + np.outer(index, [dx, dy])
        if np.sqrt(np.mean(np.sum((points[row] - line) ** 2, axis=1))) > ROW_MAX_RESIDUAL * pitch:
            continue
        level = float(np.median(brightness[row]))
        beyond = tree.query_ball_point(np.array([origin - [dx, dy], origin + LEDS_PER_BANK * np.array([dx, dy])]),
                                       ROW_TOLERANCE * pitch)
        if any(brightness[i] >= ROW_END_SHARE * level for near in beyond for i in near):
            continue
        if best is None or level > best[0]:
            best = (level, list(row))
    return None if best is None else best[1]


def _refine_centres(channel, centres):
    """Each centre moved, twice, to the centroid of what is brighter than the middle of the
    darkest and brightest value within 0.4 of the pitch around it."""
    h, w = channel.shape
    radius = max(2, int(0.4 * float(np.median(np.linalg.norm(np.diff(centres, axis=0), axis=1)))))
    out = []
    for c in np.asarray(centres, float):
        for _ in range(2):
            cx, cy = int(round(c[0])), int(round(c[1]))
            x0, y0 = max(0, cx - radius), max(0, cy - radius)
            win = channel[y0:min(h, cy + radius + 1), x0:min(w, cx + radius + 1)].astype(np.float32)
            if win.size == 0:
                break
            weight = np.clip(win - 0.5 * (float(win.max()) + float(win.min())), 0, None)
            if weight.sum() <= 0:
                break
            gy, gx = np.mgrid[y0:y0 + win.shape[0], x0:x0 + win.shape[1]]
            c = np.array([(gx * weight).sum(), (gy * weight).sum()]) / weight.sum()
        out.append(c)
    return np.array(out)


def walk_leds(image, quads, banks):
    """Each bank's LED centres in one frame with all LEDs lit.

    A bank's strip runs parallel to its tag's top edge, above or below it, within ``LED_REACH``
    tag sides. Candidate spots (``_spot_map``) are taken from both the brightest and the darkest
    colour channel: a coloured diffuser around the LEDs saturates the brightest channel, in which
    the LEDs then vanish, while their white cores still stand out in the darkest. The search runs
    on a copy reduced so the tag side is at most ``SPOT_WORK_SIDE`` pixels, as LED spots stay a
    few pixels wide there. Every seen tag is blanked; the spots are mapped into the bank's tag
    plane and ``_even_row`` picks the row, ranking spots by their core brightness in the darkest
    channel. The centres are refined at full resolution in the darkest channel, in which the
    halo around a core does not pull them.

    Args:
        image: The frame, BGR, native pixels.
        quads: Marker id -> 4x2 corners in this frame, of every known marker seen.
        banks: Bank id -> tag id.

    Returns:
        Bank id -> 14x2 native-pixel centres from the tag's left, for each bank found.
    """
    h, w = image.shape[:2]
    unit_square = np.float32([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    max_pitch = 2 * LED_REACH / (LEDS_PER_BANK - 1)
    found = {}
    for bank, tag in banks.items():
        if tag not in quads:
            continue
        q = np.asarray(quads[tag], float)
        side = float(np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]))
        r = int((LED_REACH + 0.5) * side)
        cx, cy = q.mean(0).astype(int)
        x0, y0, x1, y1 = max(0, cx - r), max(0, cy - r), min(w, cx + r + 1), min(h, cy + r + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        b, g, red = cv2.split(image[y0:y1, x0:x1])
        bright, dark = cv2.max(cv2.max(b, g), red), cv2.min(cv2.min(b, g), red)
        scale = min(1.0, SPOT_WORK_SIDE / side)

        def reduced(channel):
            return channel if scale == 1.0 else cv2.resize(channel, None, fx=scale, fy=scale,
                                                           interpolation=cv2.INTER_AREA)

        spot = np.maximum(_spot_map(reduced(bright), side * scale), _spot_map(reduced(dark), side * scale))
        offset = np.array([x0, y0], float)
        for quad in quads.values():  # tags hold no LEDs; their cells and corners are spots too
            grown = (np.asarray(quad, float) - np.mean(quad, 0)) * 1.1 + np.mean(quad, 0) - offset
            cv2.fillConvexPoly(spot, np.rint(grown * scale).astype(np.int32), 0)
        spots, _ = _spot_peaks(spot)
        if len(spots) < LEDS_PER_BANK:
            continue
        spots = (spots + 0.5) / scale - 0.5
        to_tag = cv2.getPerspectiveTransform(np.float32(q - offset), unit_square)
        plane = cv2.perspectiveTransform(spots.reshape(-1, 1, 2), to_tag).reshape(-1, 2)
        near = np.hypot(plane[:, 0], plane[:, 1]) < LED_REACH
        spots, plane = spots[near], plane[near]
        core = cv2.GaussianBlur(dark, (0, 0), 1.5)
        brightness = core[np.clip(np.rint(spots[:, 1]).astype(int), 0, core.shape[0] - 1),
                          np.clip(np.rint(spots[:, 0]).astype(int), 0, core.shape[1] - 1)].astype(float)
        row = _even_row(plane, brightness, max_pitch)
        if row is not None:
            found[bank] = _refine_centres(dark, spots[row]) + offset
    return found


def _sample_frames(path, banks, marker_ids, dictionary, first_frame, last_frame, stride, max_blur_px,
                   image_size):
    """Tags and LEDs of every *stride*-th frame in [*first_frame*, *last_frame*) of one video.

    Args:
        path: The video file.
        banks: Bank id -> tag id.
        marker_ids: Every marker id to keep.
        dictionary: ArUco dictionary name.
        first_frame: First frame to sample.
        last_frame: Frame to stop before.
        stride: Use every this many frames.
        max_blur_px: Refuse a frame whose tags' median edge width is wider than this.
        image_size: (width, height) the frames must have, None if unknown.

    Returns:
        Per sampled frame in order: None without a known tag, the edge width when blurred, else
        (frame index, marker id -> 4x2 corners, bank id -> 14x2 LED centres, edge width) in
        native pixels.

    Raises:
        ValueError: If the frames are not *image_size*.
    """
    from posetrak.detection.frame_source import iter_frames

    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params)
    samples = []
    for index, image in iter_frames(str(path), first_frame, last_frame, stride):
        if image_size and tuple(image_size) != (image.shape[1], image.shape[0]):
            raise ValueError(f"{path}: frames are {image.shape[1]}x{image.shape[0]}, the intrinsics "
                             f"are for {image_size[0]}x{image_size[1]}; use the calibration of the "
                             "camera in the mode that filmed the video")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, ids, _ = detector.detectMarkers(gray)
        quads = {int(k): q.reshape(4, 2).astype(float)
                 for q, k in zip(found, [] if ids is None else ids.ravel()) if int(k) in marker_ids}
        if not quads:
            samples.append(None)
            continue
        blur = float(np.median([edge_width_px(gray, q) for q in quads.values()]))
        if blur > max_blur_px:
            samples.append(blur)
            continue
        samples.append((index, quads, walk_leds(image, quads, banks), blur))
    return samples


def _sample_frames_in_worker(*args):
    """``_sample_frames`` in a pool process, OpenCV single-threaded: the processes fill the cores."""
    cv2.setNumThreads(1)
    return _sample_frames(*args)


def _video_frames(path):
    """The number of frames of a video, from its header or else its duration; None if neither."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.frames:
            return int(stream.frames)
        if stream.duration and stream.average_rate:
            return int(round(float(stream.duration * stream.time_base) * float(stream.average_rate)))
    return None


def default_walk_workers():
    """Processes ``read_walkaround`` uses by default: one per core, at most eight."""
    import os

    return max(1, min(8, os.cpu_count() or 1))


def read_walkaround(path, state, banks, marker_ids, dictionary, *, stride=5, first_frame=0,
                    last_frame=None, max_blur_px=4.0, image_size=None, workers=None,
                    log=lambda message: None):
    """Sample a walkaround video: sharp frames, their tag corners and LED centres.

    With more than one worker the sampled frames are split into consecutive parts, a few per
    worker, that separate processes decode from their nearest keyframe on: one process decodes a
    4K video at about a fifth of its frame rate, and every frame has to be decoded, not only the
    sampled ones, as the others are references of later frames.

    Args:
        path: The video file.
        state: The camera's intrinsics (``CamCalibState``), to undistort pixel positions.
        banks: Bank id -> tag id.
        marker_ids: Every marker id to keep: the beacon tags and any anchors.
        dictionary: ArUco dictionary name.
        stride: Use every this many frames.
        first_frame: First frame to sample.
        last_frame: Frame to stop before; None for the end.
        max_blur_px: Refuse a frame whose tags' edges are wider than this (``edge_width_px``,
            median over the frame's known tags).
        image_size: (width, height) the intrinsics were calibrated for, None if unknown.
        workers: Processes to read with; None for ``default_walk_workers``, 1 for this one.
        log: Called with a progress line at a time.

    Returns:
        A ``Walkaround``; marker ids are strings, as the camera track uses them.

    Raises:
        ValueError: If the frames are not *image_size*.
    """
    from app.setup.extrinsics_solver import _undistort_pts
    from posetrak.calibration.video_marker_body import FrameObservation

    workers = default_walk_workers() if workers is None else max(1, workers)
    end = last_frame
    if workers > 1 and end is None:
        end = _video_frames(path)
    starts = list(range(first_frame, end, stride)) if end is not None else []
    parts = []
    if workers > 1 and len(starts) >= 2 * workers:
        bounds = np.linspace(0, len(starts), min(len(starts), 4 * workers) + 1).astype(int)
        parts = [(starts[a], starts[b] if b < len(starts) else (last_frame or 10**9))
                 for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    args = (path, banks, set(marker_ids), dictionary)
    rest = (stride, max_blur_px, image_size)
    if not parts:
        results = [_sample_frames(*args, first_frame, last_frame or 10**9, *rest)]
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        log(f"  reading {len(starts)} frames in {len(parts)} parts with {workers} processes")
        with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_sample_frames_in_worker, *args, a, b, *rest) for a, b in parts]
            results, done = [], 0
            for future in futures:
                results.append(future.result())
                done += len(results[-1])
                log(f"  {done} frames sampled")
    walk = Walkaround([], [])
    for sample in (s for part in results for s in part):
        walk.sampled += 1
        if sample is None:
            walk.without_tags += 1
        elif not isinstance(sample, tuple):
            walk.blurred += 1
        else:
            index, quads, leds, blur = sample
            walk.frames.append(FrameObservation(index, {str(k): _undistort_pts(q, state)
                                                        for k, q in quads.items()}))
            walk.leds.append({b: _undistort_pts(c, state) for b, c in leds.items()})
            walk.blur_px.append(blur)
    log(f"{walk.sampled} frames sampled: {len(walk.frames)} used, {walk.blurred} blurred, "
        f"{walk.without_tags} without markers")
    return walk


def _triangulate_views(poses, pixels, K, pitch):
    """One static point seen in many frames, robust to sightings that are not the point.

    A linear start from all sightings, a soft-L1 fit, then plain fits on the sightings within
    ``OUTLIER_PITCH`` of the frame's LED pitch.

    Args:
        poses: Per sighting (R, t), world to camera.
        pixels: Nx2 undistorted pixels.
        K: Camera matrix of the undistorted pixels.
        pitch: N image LED pitches, pixels.

    Returns:
        (point, N errors in pixels, N inlier flags).
    """
    R = np.array([p[0] for p in poses])
    t = np.array([p[1] for p in poses])
    P = np.einsum("ij,njk->nik", K, np.concatenate([R, t[:, :, None]], axis=2))
    rows = np.concatenate([pixels[:, :1] * P[:, 2] - P[:, 0], pixels[:, 1:] * P[:, 2] - P[:, 1]])
    X = np.linalg.svd(rows)[2][-1]
    X = X[:3] / X[3] if abs(X[3]) > 1e-12 else np.zeros(3)

    def errors(point):
        cam = np.einsum("nij,j->ni", R, point) + t
        uv = (cam @ K.T)[:, :2] / np.where(cam[:, 2:] > 1e-6, cam[:, 2:], 1e-6)
        return uv - pixels

    inlier = np.ones(len(poses), bool)
    X = least_squares(lambda p: errors(p).ravel(), X, loss="soft_l1", f_scale=1.0).x
    for _ in range(3):
        e = np.linalg.norm(errors(X), axis=1)
        new = e <= OUTLIER_PITCH * pitch
        if new.sum() < 2:
            break
        inlier = new
        X = least_squares(lambda p: errors(p)[inlier].ravel(), X).x
    return X, np.linalg.norm(errors(X), axis=1), inlier


def _fit_bank(poses, centres, K, pitch):
    """Triangulate a bank's LEDs over its frames, twice: the second time only from the frames
    in which most LEDs agreed, so a frame whose row is something else drops out whole.

    Args:
        poses: Per frame (R, t), world to camera.
        centres: Frames x 14 x 2 undistorted LED centres, in bank order.
        K: Camera matrix of the undistorted pixels.
        pitch: Per frame image LED pitch, pixels.

    Returns:
        (14x3 points, 14 x frames errors over the pitch, 14 x frames agreeing flags,
        frames flags: most LEDs agree).
    """
    n = len(poses)
    used = np.ones(n, bool)
    for _ in range(2):
        index = np.flatnonzero(used)
        fits = [_triangulate_views([poses[j] for j in index], centres[index, i], K, pitch[index])
                for i in range(LEDS_PER_BANK)]
        points = np.array([f[0] for f in fits])
        ratios = np.full((LEDS_PER_BANK, n), np.nan)
        ratios[:, index] = np.array([f[1] for f in fits]) / pitch[index]
        inliers = np.zeros((LEDS_PER_BANK, n), bool)
        inliers[:, index] = np.array([f[2] for f in fits])
        agree = inliers.mean(0) > 0.5
        if agree.sum() < 2:
            break
        used = agree
    return points, ratios, inliers, used


def _directions(points_from, centres, step_deg=DIRECTION_STEP_DEG):
    """(widest angle in degrees, count of directions at least *step_deg* apart) of the rays
    from *points_from* to the camera *centres*."""
    rays = centres - points_from
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    spread = float(np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1, 1)))) if len(rays) else 0.0
    kept, cos_step = [], math.cos(math.radians(step_deg))
    for r in rays:
        if all(r @ k < cos_step for k in kept):
            kept.append(r)
    return spread, len(kept)


def survey_walkaround(walk, K, banks, tag_size, *, dictionary, anchors=None, reversed_banks=(),
                      target_id, provenance, accept_led_error=False, log=lambda message: None):
    """Survey a static beacon from one camera walked around it with all LEDs lit.

    The camera pose of every frame and the pose of every tag (and anchor) are fitted together
    to the tag corners (``solve_camera_track``), in the frame of the tag of the lowest bank
    number; the tag size fixes the scale. Each LED is then triangulated over the frames that
    found its bank from at most ``MAX_LED_VIEW_DEG`` off its tag's normal, the camera poses
    held fixed. Steeper views still pose the camera, and the report counts them (``frames_steep``).

    A bank is refused when its tag is not linked to the reference tag by frames that see
    both (directly or through anchors), when its LEDs agree in fewer than
    ``MIN_WALK_FRAMES`` frames or are seen from fewer than ``MIN_DIRECTIONS`` directions
    ``DIRECTION_STEP_DEG`` apart or a spread under ``MIN_SPREAD_DEG``, when an LED's
    sightings agree within ``OUTLIER_PITCH`` pitch less than ``MIN_INLIER_SHARE`` of the
    time, when the 95th percentile of an LED's agreeing errors exceeds
    ``MAX_RESIDUAL_PITCH`` of the pitch, or when the row lies more than ``LED_REACH`` tag
    sides from its tag (LEDs of something else).

    Args:
        walk: From ``read_walkaround``.
        K: Camera matrix of the undistorted pixels.
        banks: Bank id -> tag id.
        tag_size: Tag side, metres.
        dictionary: The tags' ArUco dictionary name.
        anchors: Marker id -> side, metres, of further still markers that link the tags.
        reversed_banks: Bank ids whose LED 0 is on the tag's right.
        target_id: The target's identity.
        provenance: Its provenance text.
        accept_led_error: Accept LED errors up to ``MAX_ACCEPTED_PITCH``; the target's provenance says so.
        log: Called with a progress line at a time.

    Returns:
        (target, report): the target document, or None when a bank is refused, and the
        report as a dict (``render_walkaround_report`` puts it in words).

    Raises:
        SurveyRefused: If the banks do not have tags of their own, or no frame can be posed.
    """
    from posetrak.calibration.video_marker_body import FrameObservation, solve_camera_track

    tag_ids = set(banks.values())
    if len(tag_ids) != len(banks):
        raise SurveyRefused("Each bank needs its own marker")
    anchors = {str(k): v for k, v in (anchors or {}).items() if int(k) not in tag_ids}
    sizes = {**anchors, **{str(k): tag_size for k in tag_ids}}
    reference = str(banks[min(banks)])
    frames = [FrameObservation(f.frame, {k: q for k, q in f.markers.items() if k in sizes})
              for f in walk.frames]
    try:
        track = solve_camera_track(frames, sizes, K, reference, log=log)
    except ValueError as error:
        raise SurveyRefused(f"No frame can be posed: {error}") from None
    poses = track.camera_poses
    marker_rms = {}
    for marker in track.marker_poses:
        mask = np.array([m == marker for _, m in track.detections])
        marker_rms[marker] = (int(mask.sum()), float(np.sqrt(np.mean(track.rms_px[mask] ** 2))))
    results = []
    for bank_id, tag in sorted(banks.items()):
        views = [(f, leds[bank_id]) for f, leds in enumerate(walk.leds) if bank_id in leds and f in poses]
        result = dict(bank=bank_id, tag=tag, frames_found=len(views), frames_steep=0, frames_used=0,
                      spread_deg=0.0, directions=0, rms_px=math.nan, max_residual_pitch=math.nan,
                      inlier_share=math.nan, pitch_mm=[math.nan] * 3, length_mm=math.nan,
                      straightness_mm=math.nan, led_error_pitch=None, over_limit=False, refusal=None, points=None)
        results.append(result)
        if str(tag) not in track.marker_poses:
            result["refusal"] = (f"marker {tag} is not linked to marker {reference} by frames that see "
                                 "both; add anchor markers that link them")
            continue
        R_tag, t_tag = track.marker_poses[str(tag)]  # the tag's axes (x right, y up, z out) and centre
        rays = np.array([-poses[f][0].T @ poses[f][1] - t_tag for f, _ in views]).reshape(-1, 3)
        facing = rays @ R_tag[:, 2] >= math.cos(math.radians(MAX_LED_VIEW_DEG)) * np.linalg.norm(rays, axis=1)
        views = [view for view, ok in zip(views, facing) if ok]
        result["frames_steep"] = int((~facing).sum())
        if len(views) < MIN_WALK_FRAMES:
            steep = f" at most {MAX_LED_VIEW_DEG:g} deg off the marker's face" if result["frames_steep"] else ""
            result["refusal"] = f"LEDs found in {len(views)} frame(s){steep}, {MIN_WALK_FRAMES} needed"
            continue
        frame_poses = [poses[f] for f, _ in views]
        centres = np.array([c[::-1] if bank_id in reversed_banks else c for _, c in views])
        pitch = np.median(np.linalg.norm(np.diff(centres, axis=1), axis=2), axis=1)
        points, ratios, inliers, used = _fit_bank(frame_poses, centres, K, pitch)
        camera_centres = np.array([-R.T @ t for R, t in frame_poses])
        spread, directions = _directions(points.mean(0), camera_centres[used])
        agreeing = inliers & used
        gaps = np.linalg.norm(np.diff(points, axis=0), axis=1) * 1000
        centred = points - points.mean(0)
        axis = np.linalg.svd(centred)[2][0]
        off = centred - np.outer(centred @ axis, axis)
        share = float(agreeing.sum(1).min() / max(1, used.sum()))
        led_errors = np.array([np.percentile(r[ok], (50, 95)) if ok.any() else (math.inf, math.inf)
                               for r, ok in zip(ratios, agreeing)])
        errors_px = (ratios * pitch)[agreeing]
        result.update(
            frames_used=int(used.sum()), spread_deg=spread, directions=directions,
            rms_px=float(np.sqrt(np.mean(errors_px ** 2))), max_residual_pitch=float(led_errors[:, 1].max()),
            led_error_pitch=led_errors.round(3).tolist(),
            inlier_share=share, pitch_mm=[float(gaps.min()), float(np.median(gaps)), float(gaps.max())],
            length_mm=float(np.linalg.norm(points[-1] - points[0]) * 1000),
            straightness_mm=float(np.sqrt((np.linalg.norm(off, axis=1) ** 2).mean()) * 1000),
            points=points)
        distance = float(np.linalg.norm(points.mean(0) - t_tag))
        if used.sum() < MIN_WALK_FRAMES:
            result["refusal"] = f"LEDs agree in {int(used.sum())} frame(s), {MIN_WALK_FRAMES} needed"
        elif directions < MIN_DIRECTIONS or spread < MIN_SPREAD_DEG:
            result["refusal"] = (f"seen from {directions} direction(s) {DIRECTION_STEP_DEG:g} deg apart "
                                 f"over {spread:.1f} deg; {MIN_DIRECTIONS} directions over "
                                 f"{MIN_SPREAD_DEG:g} deg needed")
        elif distance > LED_REACH * tag_size:
            result["refusal"] = (f"LEDs lie {distance:.2f} m from marker {tag}, more than "
                                 f"{LED_REACH:g} marker sides: not this marker's bank")
        elif share < MIN_INLIER_SHARE:
            result["refusal"] = (f"an LED agrees in {share:.0%} of its frames, "
                                 f"{MIN_INLIER_SHARE:.0%} needed")
        else:
            result["refusal"], result["over_limit"] = _led_error_refusal(
                led_errors, "95th percentile", accept_led_error)
    report = dict(
        frames=dict(sampled=walk.sampled, used=len(walk.frames), blurred=walk.blurred,
                    without_tags=walk.without_tags, posed=len(poses),
                    median_blur_px=round(float(np.median(walk.blur_px)), 2) if walk.blur_px else None),
        reference_tag=int(reference),
        marker_rms_px={k: dict(frames=n, rms=round(v, 3)) for k, (n, v) in sorted(marker_rms.items())},
        tag_size_m=tag_size,
        banks=[{k: (round(v, 3) if isinstance(v, float) else
                    [round(x, 1) for x in v] if k == "pitch_mm" else v)
                for k, v in r.items() if k != "points"} for r in results],
    )
    if any(r["refusal"] for r in results):
        return None, report
    corners = {k: (track.marker_poses[str(k)][0] @ square_corners(tag_size).T).T
               + track.marker_poses[str(k)][1] for k in tag_ids}
    target = dict(
        schema=TARGET_SCHEMA, id=target_id, dictionary=dictionary, waveform=WAVEFORM,
        provenance=_accepted(provenance, report["banks"]), static=True,
        markers=[dict(id=k, corners=corners[k].tolist()) for k in sorted(tag_ids)],
        banks=[dict(id=r["bank"], marker_id=r["tag"], points=r["points"].tolist()) for r in results],
    )
    return target, report


def render_walkaround_report(report):
    """The walkaround survey report in words, one line per finding."""
    f = report["frames"]
    lines = [f"frames: {f['sampled']} sampled, {f['used']} sharp with markers, {f['blurred']} blurred, "
             f"{f['without_tags']} without markers, {f['posed']} posed"
             + (f", marker edges {f['median_blur_px']:.1f} px (median)" if f.get("median_blur_px") else "")
             + f"; frame of marker {report['reference_tag']}",
             "marker corner rms px: " + ", ".join(
                 f"{k} {v['rms']:.2f} ({v['frames']} frames)" for k, v in report["marker_rms_px"].items())]
    for b in report["banks"]:
        head = f"bank {b['bank']} (marker {b['tag']}): LEDs found in {b['frames_found']} frames"
        if b["frames_steep"]:
            head += f", {b['frames_steep']} left out (more than {MAX_LED_VIEW_DEG:g} deg off the marker's face)"
        if b["frames_used"]:
            head += (f", {b['frames_used']} used; spread {b['spread_deg']:.0f} deg over "
                     f"{b['directions']} directions; LED rms {b['rms_px']:.2f} px; worst "
                     f"{b['max_residual_pitch']:.2f} pitch (p95); agreeing {b['inlier_share']:.0%} "
                     "(least LED); pitch mm " + "/".join(f"{v:.1f}" for v in b["pitch_mm"])
                     + f" (min/median/max); length {b['length_mm']:.0f} mm; "
                     f"straightness {b['straightness_mm']:.1f} mm rms")
        if b["over_limit"]:
            head += f"; ACCEPTED over the normal limit of {MAX_RESIDUAL_PITCH:g} pitch"
        if b["refusal"]:
            head += "; REFUSED: " + b["refusal"]
        lines.append(head)
    return "\n".join(lines)
