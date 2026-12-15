# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Keypoint errors learned from a tracking run whose pose the reflective dots alone determine.

A tracking run that uses dots but no keypoint (a *reference*) gives the pose of the body independent of the
pose model. Against it, every keypoint detection of the same sequence has a measurable error. Two things
are fitted from those errors:

* **Bias**, per keypoint: the median offset of the triangulated keypoint from the skeleton's keypoint marker,
  in the marker's parent joint frame. Added to the marker's offset it gives a skeleton whose keypoints sit
  where the detector puts them. On SOMA-77 the biases reach 2-5 cm (trunk keypoints behind the modelled
  ones, hips low and back, clavicles toward the midline, hand-crop finger bases out along the hand).
* **Noise table** (C++ ``KeypointNoiseModel``): per keypoint class and confidence bin, the robust spread of
  the image error about the bias-corrected keypoint as ``sigma_scale_px * crop_scale + sigma_const_px``, a
  per-keypoint factor, and a minimum confidence below which detections are mostly outliers.

The errors are mostly slow and pose-dependent (on SOMA-77 about 90 % of the variance is slower than 4 Hz),
so the table describes the spread of a single detection, not of its average over time.

Only keypoints whose reference position the dots fix are fitted: those on a joint of the skeleton's main
group (the body and the hands' base) and those at the origin of a joint attached to one (a finger's first
joint). A reference without hand keypoints leaves the finger joints in their rest pose, so keypoints further
out along a finger cannot be judged and keep the tracker's default noise.
"""

from __future__ import annotations

import datetime
import json
import sqlite3
from dataclasses import dataclass, field

import numpy as np
import yaml

from posetrak.db.intrinsics import undistort_pixels
from posetrak.db.skeleton_layout import SkeletonLayout
from posetrak.subject.body import Cameras, load_cameras
from posetrak.subject.triangulate import robust_triangulate

#: A detection this far (cm, at the keypoint's depth) from the reference is an outlier.
OUTLIER_CM = 15.0
#: A confidence bin with a larger share of outliers is not used.
MAX_OUTLIER_SHARE = 0.3
#: Triangulation for the bias uses bins with at most this outlier share.
BIAS_OUTLIER_SHARE = 0.05
#: Quantiles (%) of a class's confidences that become its bin edges: fine where the outliers are.
EDGE_QUANTILES = (0.5, 1, 2, 4, 8, 15, 30, 60)
#: Fewest samples for a bias or a per-keypoint factor.
MIN_SAMPLES = 200
#: A detection is matched to a reference step within this time (s).
MATCH_S = 0.004


@dataclass
class Reference:
    """Pose of one subject of a keypoint-free tracking run.

    Attributes:
        run_id: ``tracking_runs.id``.
        sequence_id: The run's pose observation sequence.
        person: Subject index in the run and in the sequence.
        skeleton_yaml: The run's skeleton.
        layout: Parsed skeleton.
        times: Step times (s), shape (T,).
        joints: World transform of every joint, ``{name: (T, 4, 4)}``.
    """

    run_id: str
    sequence_id: str
    person: int
    skeleton_yaml: str
    layout: SkeletonLayout
    times: np.ndarray
    joints: dict[str, np.ndarray]


@dataclass
class Binding:
    """A keypoint slot of the sequence bound to a skeleton marker.

    Attributes:
        source: ``pose_observations.source`` of the slot (``body``, ``hand_l``, ``hand_r``).
        index: Slot in the keypoint blob.
        landmark: Model-qualified landmark, as in the manifest and on the marker.
        marker: Skeleton marker name.
        parent: The marker's parent joint.
        offset: Marker position in the parent joint frame (m).
        klass: Keypoint class: the model, plus " hand" for keypoints on a hand.
    """

    source: str
    index: int
    landmark: str
    marker: str
    parent: str
    offset: np.ndarray
    klass: str


@dataclass
class Fit:
    """What :func:`fit_keypoint_model` measured.

    Attributes:
        bias: Offset correction per landmark in the parent joint frame (m).
        model: The noise table as the JSON object ``tracker_configs.keypoint_noise_model`` stores.
        rows: One summary per class and bin, and per fitted keypoint, for printing.
    """

    bias: dict[str, np.ndarray] = field(default_factory=dict)
    model: dict = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)


def load_reference(conn: sqlite3.Connection, run_id: str, t0: float | None = None, t1: float | None = None,
                   every: int = 2) -> Reference:
    """Joint transforms of a tracking run, smoothed states where the run has them.

    Args:
        conn: Session database.
        run_id: Full ``tracking_runs.id``.
        t0: First time (s) to load; None = the run's start.
        t1: Last time (s); None = the run's end.
        every: Use every n-th step.

    Returns:
        The reference pose of subject 0.

    Raises:
        ValueError: The run does not exist or has no states in the range.
    """
    run = conn.execute("SELECT observation_sequence_id, skeleton_id FROM tracking_runs WHERE id = ?",
                       (run_id,)).fetchone()
    if run is None:
        raise ValueError(f"no tracking run {run_id}")
    trp = conn.execute("SELECT person_id, skeleton_id FROM tracking_run_persons WHERE run_id = ? "
                       "ORDER BY person_id LIMIT 1", (run_id,)).fetchone()
    person, skeleton_id = (trp[0], trp[1] or run[1]) if trp else (0, run[1])
    skeleton_yaml = conn.execute("SELECT yaml_content FROM skeletons WHERE id = ?", (skeleton_id,)).fetchone()[0]
    smoothed = conn.execute("SELECT 1 FROM tracking_results WHERE run_id = ? AND person_id = ? AND is_smoothed = 1 "
                            "LIMIT 1", (run_id, person)).fetchone() is not None
    rows = conn.execute(
        "SELECT timestamp_s, state FROM tracking_results WHERE run_id = ? AND person_id = ? AND is_smoothed = ? "
        "AND timestamp_s BETWEEN ? AND ? ORDER BY tracker_step",
        (run_id, person, int(smoothed), -1e18 if t0 is None else t0, 1e18 if t1 is None else t1)).fetchall()[::every]
    if not rows:
        raise ValueError(f"run {run_id} has no states in the range")
    layout = _state_layout(skeleton_yaml, len(rows[0][1]))
    joints: dict[str, np.ndarray] = {}
    for i, (_, blob) in enumerate(rows):
        for n, T in layout.compute_joint_transforms(layout.decode_state_blob(blob)).items():
            joints.setdefault(n, np.zeros((len(rows), 4, 4)))[i] = T
    return Reference(run_id, run[0], person, skeleton_yaml, layout, np.array([r[0] for r in rows]), joints)


def _state_layout(skeleton_yaml: str, blob_bytes: int) -> SkeletonLayout:
    """Layout whose state blob has *blob_bytes* bytes.

    A run whose hand groups had no observation at all (every keypoint gated off, no dot on the
    fingers) stores the ``main`` group's state only; its finger joints are then held at rest.

    Args:
        skeleton_yaml: The run's skeleton.
        blob_bytes: Size of one of the run's state blobs.

    Returns:
        The full layout, or one with every joint outside ``main`` fixed.
    """
    layout = SkeletonLayout(skeleton_yaml)
    if (12 + 2 * layout.n_dof) * 8 == blob_bytes:
        return layout
    skeleton = yaml.safe_load(skeleton_yaml)
    main = _main_joints(skeleton)
    for j in skeleton["joints"]:
        if j["name"] not in main:
            j["type"] = "fixed"
    return SkeletonLayout(yaml.safe_dump(skeleton, sort_keys=False))


def _main_joints(skeleton: dict) -> set[str]:
    """Joints of the skeleton's ``main`` group (every joint when it has no groups)."""
    for g in skeleton.get("groups") or []:
        if g.get("name") == "main":
            return set(g.get("joints") or [])
    return {j["name"] for j in skeleton.get("joints") or []}


def bindings(conn: sqlite3.Connection, ref: Reference) -> list[Binding]:
    """Keypoint slots of the reference's sequence whose marker position the dots fix.

    Args:
        conn: Session database.
        ref: The reference run.

    Returns:
        One binding per referenced slot; slots of finger keypoints beyond a finger's first joint are left out.
    """
    skeleton = yaml.safe_load(ref.skeleton_yaml)
    main = _main_joints(skeleton)
    jparent = {j["name"]: j.get("parent") for j in skeleton.get("joints") or []}
    has_child_stage = {jparent[j] for j in jparent if j not in main and jparent[j] in main}
    by_landmark = {m["landmark"]: m for m in ref.layout.markers if m["landmark"]}
    out = []
    for source, index, name in conn.execute(
            "SELECT obs_source, keypoint_idx, name FROM pose_sequence_keypoints WHERE sequence_id = ? "
            "ORDER BY obs_source, keypoint_idx", (ref.sequence_id,)):
        m = by_landmark.get(name)
        if m is None:
            continue
        parent, offset = m["parent"], np.asarray(m["local_pos"], float)
        at_finger_base = jparent.get(parent) in main and np.linalg.norm(offset) < 0.01
        if parent not in main and not at_finger_base:
            continue
        on_hand = parent not in main or parent in has_child_stage
        klass = name.split(":", 1)[0] + (" hand" if on_hand else "")
        out.append(Binding(source, index, name, m["name"], parent, offset, klass))
    return out


def _cameras(conn: sqlite3.Connection, session_path: str, ref: Reference) -> Cameras:
    """Cameras of the reference run's extrinsic calibration."""
    extrinsics, session_id = conn.execute(
        "SELECT tr.extrinsic_calibration_id, c.session_id FROM tracking_runs tr "
        "JOIN pose_observation_sequences s ON s.id = tr.observation_sequence_id "
        "JOIN captures c ON c.id = s.shot_id WHERE tr.id = ?", (ref.run_id,)).fetchone()
    return load_cameras(session_path, extrinsics, session_id)


def load_detections(conn: sqlite3.Connection, ref: Reference, cams: Cameras, sources: set[str]) -> dict:
    """Detections of the reference's sequence matched to its steps.

    Raw detector output: keypoints edited by hand are not detector errors and are not applied.

    Args:
        conn: Session database.
        ref: The reference run.
        cams: Cameras, in the order of the returned camera axis.
        sources: ``pose_observations.source`` values to load.

    Returns:
        ``{source: (xy (T, C, K, 2) undistorted px, NaN where absent, conf (T, C, K), scale (T, C))}``.
    """
    undistorted = conn.execute("SELECT pixels_are_undistorted FROM pose_observation_sequences WHERE id = ?",
                               (ref.sequence_id,)).fetchone()[0]
    out = {}
    T = len(ref.times)
    for source in sources:
        xy = conf = None
        scale = np.full((T, len(cams.ids)), np.nan)
        for ci, cam in enumerate(cams.ids):
            rows = conn.execute(
                "SELECT timestamp_s, kp_blob, COALESCE(noise_scale, 1.0) FROM pose_observations "
                "WHERE sequence_id = ? AND camera_instance_id = ? AND source = ? AND person_id = ? "
                "AND timestamp_s BETWEEN ? AND ? ORDER BY timestamp_s",
                (ref.sequence_id, cam, source, ref.person, ref.times[0] - 1, ref.times[-1] + 1)).fetchall()
            if not rows:
                continue
            ts = np.array([r[0] for r in rows])
            kp = np.stack([np.frombuffer(bytes(r[1]), "<f4").reshape(-1, 3) for r in rows]).astype(float)
            if xy is None:
                xy = np.full((T, len(cams.ids), kp.shape[1], 2), np.nan)
                conf = np.zeros((T, len(cams.ids), kp.shape[1]))
            i = np.clip(np.searchsorted(ts, ref.times), 1, len(ts) - 1)
            i = np.where(np.abs(ts[i - 1] - ref.times) < np.abs(ts[i] - ref.times), i - 1, i)
            ok = np.abs(ts[i] - ref.times) <= MATCH_S
            pts = kp[i[ok], :, :2]
            if not undistorted and len(pts):
                pts = undistort_pixels(pts, cams.K_orig[ci], cams.dist[ci][:4] if cams.fisheye[ci] else cams.dist[ci],
                                       cams.K[ci], cams.fisheye[ci])
            xy[ok, ci] = pts
            conf[ok, ci] = kp[i[ok], :, 2]
            scale[ok, ci] = [rows[j][2] for j in i[ok]]
        if xy is not None:
            out[source] = (xy, conf, scale)
    return out


def _world(ref: Reference, b: Binding, offset: np.ndarray) -> np.ndarray:
    """World position (T, 3) of a marker at *offset* in its parent joint frame."""
    T = ref.joints[b.parent]
    return np.einsum("tij,j->ti", T[:, :3, :3], offset) + T[:, :3, 3]


def _robust_std(x: np.ndarray) -> float:
    """Median absolute deviation as a standard deviation."""
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _edges(conf: np.ndarray) -> list[float]:
    """Bin edges of a class's confidences at :data:`EDGE_QUANTILES`."""
    return sorted({round(float(np.percentile(conf, q)), 2) for q in EDGE_QUANTILES} - {0.0})


def _bins(edges: list[float], conf: np.ndarray) -> np.ndarray:
    """Bin index of each confidence (bins below the first edge, between edges, from the last edge)."""
    return np.searchsorted(np.asarray(edges), conf, side="right")


def _fit_scale_line(scale: np.ndarray, error_px: np.ndarray) -> tuple[float, float]:
    """Spread of the image error as ``a * scale + b`` with a, b >= 0.

    The inliers are split into crop-scale quintiles; each gives a robust spread (both axes) at its median
    scale, and the line is fitted to them by non-negative least squares weighted by their counts.

    Args:
        scale: Crop scale of each inlier (N,).
        error_px: Image error of each inlier (N, 2).

    Returns:
        (a, b): px per unit crop scale and constant px.
    """
    from scipy.optimize import nnls

    q = np.unique(np.quantile(scale, np.linspace(0, 1, 6)))
    groups = np.clip(np.searchsorted(q, scale, side="right") - 1, 0, max(len(q) - 2, 0))
    xs, ys, ws = [], [], []
    for g in np.unique(groups):
        s = groups == g
        if s.sum() < 20:
            continue
        xs.append(np.median(scale[s]))
        ys.append(np.sqrt((_robust_std(error_px[s, 0]) ** 2 + _robust_std(error_px[s, 1]) ** 2) / 2))
        ws.append(np.sqrt(s.sum()))
    if len(xs) < 2:
        spread = np.sqrt((_robust_std(error_px[:, 0]) ** 2 + _robust_std(error_px[:, 1]) ** 2) / 2)
        return float(spread / max(np.median(scale), 1e-6)), 0.0
    A = np.stack([np.array(xs), np.ones(len(xs))], 1) * np.array(ws)[:, None]
    (a, b), _ = nnls(A, np.array(ys) * np.array(ws))
    return float(a), float(b)


def fit_noise_table(klass: np.ndarray, conf: np.ndarray, scale: np.ndarray, error_px: np.ndarray,
                    error_cm: np.ndarray, landmark: np.ndarray) -> tuple[dict, dict, list[dict]]:
    """Noise table from image errors of detections against the bias-corrected keypoints.

    Args:
        klass: Class name of each detection (N,).
        conf: Detection confidence (N,).
        scale: Crop scale (N,).
        error_px: Image error (N, 2), undistorted px.
        error_cm: Error at the keypoint's depth (N,), cm.
        landmark: Landmark of each detection (N,).

    Returns:
        The table's classes and keypoints, and summary rows per class and bin.
    """
    classes, keypoints, rows = {}, {}, []
    for k in sorted(set(klass)):
        s = klass == k
        c = conf[s]
        edges = _edges(c)
        b = _bins(edges, c)
        inl = error_cm[s] < OUTLIER_CM
        lows = [-np.inf] + edges
        p_out, scale_px, const_px = [], [], []
        for i in range(len(edges) + 1):
            sel = b == i
            n = int(sel.sum())
            p_out.append(float((~inl[sel]).mean()) if n else 1.0)
            a, c0 = _fit_scale_line(scale[s][sel & inl], error_px[s][sel & inl]) if (sel & inl).sum() >= 20 \
                else (None, 0.0)
            scale_px.append(a)
            const_px.append(c0)
        # The minimum confidence: from the lowest bin from which every bin is mostly inliers.
        keep = len(edges) + 1
        while keep > 0 and p_out[keep - 1] <= MAX_OUTLIER_SHARE and scale_px[keep - 1] is not None:
            keep -= 1
        min_conf = 0.0 if keep == 0 else float(lows[keep])
        for i in range(keep):
            scale_px[i] = None
        classes[k] = {"confidence_edges": edges,
                      "sigma_scale_px": [None if v is None else round(v, 3) for v in scale_px],
                      "sigma_const_px": [round(v, 3) for v in const_px], "min_confidence": min_conf,
                      "outlier_share": [round(v, 4) for v in p_out]}
        for i in range(len(edges) + 1):
            rows.append({"class": k, "confidence": f">= {lows[i]:g}" if i else f"< {edges[0]:g}" if edges else "all",
                         "detections": int((b == i).sum()), "outliers %": round(100 * p_out[i], 1),
                         "sigma px": "dropped" if scale_px[i] is None else
                         f"{scale_px[i]:.2f} x scale + {const_px[i]:.2f}"})
        # Per keypoint: robust spread of the error in units of the class's sigma.
        sig = _class_sigma(classes[k], c, scale[s])
        use = inl & np.isfinite(sig)
        for lm in sorted(set(landmark[s])):
            sel = use & (landmark[s] == lm)
            if sel.sum() < MIN_SAMPLES:
                continue
            z = error_px[s][sel] / sig[sel, None]
            keypoints[lm] = {"class": k, "factor": round(float(np.sqrt((_robust_std(z[:, 0]) ** 2 +
                                                                        _robust_std(z[:, 1]) ** 2) / 2)), 3)}
    return classes, keypoints, rows


def _class_sigma(cls: dict, conf: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The class's sigma (factor 1) for each detection; NaN where it is not used."""
    b = _bins(cls["confidence_edges"], conf)
    a = np.array([np.nan if v is None else v for v in cls["sigma_scale_px"]])[b]
    sig = a * scale + np.array(cls["sigma_const_px"])[b]
    sig[conf < cls["min_confidence"]] = np.nan
    return sig


def fit_keypoint_model(conn: sqlite3.Connection, session_path: str, run_id: str, *, t0: float | None = None,
                       t1: float | None = None, skip_s: float = 3.0, every: int = 2) -> tuple[Fit, Reference]:
    """Fit keypoint biases and the noise table from a keypoint-free reference run.

    Args:
        conn: Session database.
        session_path: Its path (cameras are read through it).
        run_id: Full id of the reference run.
        t0: Start of the time range (s); None = the run's start.
        t1: End of the range; None = the run's end.
        skip_s: Seconds left out at the start: a run without keypoints starts from the rest pose.
        every: Use every n-th reference step.

    Returns:
        The fit and the reference it was made on.

    Raises:
        ValueError: No keypoint of the sequence is bound to a referenced marker.
    """
    ref = load_reference(conn, run_id, t0, t1, every)
    keep = ref.times >= ref.times[0] + skip_s
    ref.times = ref.times[keep]
    ref.joints = {n: T[keep] for n, T in ref.joints.items()}
    binds = bindings(conn, ref)
    if not binds:
        raise ValueError("no keypoint of the sequence is bound to a marker the dots fix")
    cams = _cameras(conn, session_path, ref)
    det = load_detections(conn, ref, cams, {b.source for b in binds})
    fx = cams.K[:, 0, 0]

    def errors(offsets: dict[str, np.ndarray]):
        """Image errors of every detection against the markers at *offsets*."""
        cols = {k: [] for k in ("klass", "landmark", "conf", "scale", "dx", "dy", "cm")}
        for b in binds:
            if b.source not in det:
                continue
            xy, conf, scale = det[b.source]
            X = _world(ref, b, offsets.get(b.landmark, b.offset))
            Xc = np.einsum("cij,tj->tci", cams.R, X) + cams.t[None]
            uv = np.einsum("cij,tcj->tci", cams.K, Xc)
            uv = uv[..., :2] / uv[..., 2:3]
            d = xy[:, :, b.index] - uv
            ok = np.isfinite(d[..., 0]) & (conf[:, :, b.index] > 0) & (Xc[..., 2] > 0.3) & np.isfinite(scale)
            n = int(ok.sum())
            cols["klass"].append(np.full(n, b.klass, object))
            cols["landmark"].append(np.full(n, b.landmark, object))
            cols["conf"].append(conf[:, :, b.index][ok])
            cols["scale"].append(scale[ok])
            cols["dx"].append(d[..., 0][ok])
            cols["dy"].append(d[..., 1][ok])
            cols["cm"].append((np.hypot(d[..., 0], d[..., 1]) * Xc[..., 2] / fx[None] * 100)[ok])
        return {k: np.concatenate(v) for k, v in cols.items()}

    # Confidences where a class is almost free of outliers, for triangulating the bias.
    e0 = errors({})
    tri_conf = {}
    for k in set(e0["klass"]):
        s = e0["klass"] == k
        c = e0["conf"][s]
        edges = _edges(c)
        b = _bins(edges, c)
        out = e0["cm"][s] >= OUTLIER_CM
        lows = [0.0] + edges
        j = len(edges) + 1  # the lowest bin from which every bin is almost free of outliers
        while j > 0 and (b == j - 1).any() and out[b == j - 1].mean() <= BIAS_OUTLIER_SHARE:
            j -= 1
        tri_conf[k] = lows[j] if j <= len(edges) else np.inf

    fit = Fit()
    for b in binds:
        if b.source not in det:
            continue
        xy, conf, _ = det[b.source]
        use = (conf[:, :, b.index] >= tri_conf.get(b.klass, np.inf)) & np.isfinite(xy[:, :, b.index, 0])
        X = robust_triangulate(xy[:, :, b.index], use, cams.P, max_error_px=25.0, min_cameras=3)
        r = X - _world(ref, b, b.offset)
        rloc = np.einsum("tji,tj->ti", ref.joints[b.parent][:, :3, :3], r)
        good = np.isfinite(rloc[:, 0]) & (np.linalg.norm(r, axis=1) < 0.10)
        if good.sum() >= MIN_SAMPLES:
            fit.bias[b.landmark] = np.median(rloc[good], axis=0)

    e = errors({b.landmark: b.offset + fit.bias[b.landmark] for b in binds if b.landmark in fit.bias})
    classes, keypoints, fit.rows = fit_noise_table(e["klass"], e["conf"], e["scale"],
                                                  np.stack([e["dx"], e["dy"]], 1), e["cm"], e["landmark"])
    for b in binds:
        if b.landmark in keypoints:
            delta = fit.bias.get(b.landmark)
            keypoints[b.landmark]["bias_mm"] = None if delta is None else [round(float(v) * 1000, 1) for v in delta]
    fit.model = {"classes": classes, "keypoints": keypoints}
    return fit, ref


def provenance(conn: sqlite3.Connection, ref: Reference, skip_s: float) -> dict:
    """Where a fit came from, for the ``fitted_from`` entry of the table.

    Args:
        conn: Session database.
        ref: The reference run the fit was made on.
        skip_s: Seconds left out at the reference's start.

    Returns:
        Reference run, sequence, trial, skeleton, time range and the time of the fit.
    """
    trial = conn.execute(
        "SELECT t.id, t.name FROM trials t JOIN pose_observation_sequences s ON s.shot_id = t.capture_id "
        "WHERE s.id = ? AND t.time_start_s <= ? AND t.time_end_s >= ? ORDER BY t.time_start_s DESC LIMIT 1",
        (ref.sequence_id, float(ref.times[0]), float(ref.times[-1]))).fetchone()
    skeleton_id = conn.execute("SELECT COALESCE(trp.skeleton_id, tr.skeleton_id) FROM tracking_runs tr "
                               "LEFT JOIN tracking_run_persons trp ON trp.run_id = tr.id AND trp.person_id = ? "
                               "WHERE tr.id = ?", (ref.person, ref.run_id)).fetchone()[0]
    return {"reference_run": ref.run_id, "sequence": ref.sequence_id, "person": ref.person,
            "trial": None if trial is None else {"id": trial[0], "name": trial[1]},
            "reference_skeleton": skeleton_id, "time_range_s": [round(float(ref.times[0]), 3),
                                                                round(float(ref.times[-1]), 3)],
            "skipped_start_s": skip_s, "steps": int(len(ref.times)),
            "fitted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}


def corrected_skeleton(base_yaml: str, ref: Reference, bias: dict[str, np.ndarray], name: str) -> tuple[str, int]:
    """A skeleton whose keypoint markers are moved by the fitted bias.

    A marker is moved when its landmark has a bias and its parent joint is the one the bias was measured in.

    Args:
        base_yaml: Skeleton to correct.
        ref: The reference the bias was measured on (for the parent joints).
        bias: Offset correction per landmark (m).
        name: Name written into the skeleton.

    Returns:
        The new YAML and the number of markers moved.
    """
    data = yaml.safe_load(base_yaml)
    parent = {m["landmark"]: m["parent"] for m in ref.layout.markers if m["landmark"]}
    moved = 0
    for m in data.get("markers") or []:
        lm = m.get("landmark")
        if lm in bias and m.get("parent") == parent.get(lm):
            m["offset"] = [round(float(a + d), 6) for a, d in zip(m["offset"], bias[lm])]
            moved += 1
    data["name"] = name
    return yaml.safe_dump(data, sort_keys=False), moved


def table_json(fit: Fit, origin: dict) -> str:
    """The noise table with its provenance, as stored in ``tracker_configs.keypoint_noise_model``.

    Args:
        fit: A fit.
        origin: :func:`provenance` of it.

    Returns:
        JSON text.
    """
    return json.dumps({**fit.model, "fitted_from": origin})
