# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tools: get_filter_stats, get_observation_gaps."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np

from posetrak.db.run_status import forward_steps, observation_blobs

from app.mcp.db import (
    OBS_ACTUAL_X, OBS_ACTUAL_Y, OBS_MAHAL, OBS_OUTLIER, OBS_PAD, OBS_PRED_X, OBS_PRED_Y,
    OBS_USED,
    decode_obs_blob,
    get_marker_groups,
    get_run_cameras,
    get_run_markers,
    get_run_stages,
    get_steps_in_range,
    marker_indices,
    short_label,
)

_NIS_HIGH = 1.5   # filter is overconfident (surprised by observations)
_NIS_LOW  = 0.3   # filter is very underconfident (accepting everything)
_COV_COND_WARN = 1_000_000
_GAP_HIGHLIGHT = 30  # pixels


def _per_stage_obs_summary(
    conn: sqlite3.Connection, run_id: str, start_s: float, end_s: float, stages
) -> list[str]:
    """Bucket obs_blob entries by skeleton group for each hierarchical stage.

    NIS and cov_condition_number are filter-instance-wide scalars that only
    exist for the parent (see get_filter_stats' own docstring) -- a child
    stage's own observation quality has to come from obs_blob instead, which
    does have per-marker granularity. Reports n_present/n_inlier/n_outlier
    and mean Mahalanobis distance over inliers, per stage.
    """
    run = conn.execute(
        "SELECT skeleton_id FROM tracking_runs WHERE id = ?", (run_id,)
    ).fetchone()
    if run is None:
        return []
    marker_groups = get_marker_groups(conn, run["skeleton_id"])
    camera_ids, _ = get_run_cameras(conn, run_id)
    marker_names = get_run_markers(conn, run_id)
    n_cam, n_mrk = len(camera_ids), len(marker_names)
    steps = get_steps_in_range(conn, run_id, start_s, end_s)

    lines: list[str] = ["", "Per-stage observation summary (from obs_blob, not NIS):"]
    for stage in stages:
        group = stage["group_name"]
        group_marker_idx = [
            i for i, m in enumerate(marker_names) if group in marker_groups.get(m, [])
        ]
        if not group_marker_idx:
            lines.append(f"  {group:<10} (no markers found for this group)")
            continue

        n_present = n_inlier = n_outlier = 0
        mahal_sum = 0.0
        for step, _ts in steps:
            obs_row = conn.execute(
                "SELECT obs_blob FROM tracking_obs_results "
                "WHERE run_id = ? AND person_id = 0 AND tracker_step = ?",
                (run_id, step),
            ).fetchone()
            if obs_row is None:
                continue
            blob = decode_obs_blob(obs_row["obs_blob"], n_cam, n_mrk)
            for midx in group_marker_idx:
                for ci in range(n_cam):
                    ax = blob[ci, midx, OBS_ACTUAL_X]
                    if np.isnan(ax):
                        continue
                    n_present += 1
                    if blob[ci, midx, OBS_USED] > 0.5:
                        n_inlier += 1
                        mahal_sum += blob[ci, midx, OBS_MAHAL]
                    elif blob[ci, midx, OBS_OUTLIER] > 0.5:
                        n_outlier += 1

        mean_mahal = mahal_sum / n_inlier if n_inlier else 0.0
        lines.append(
            f"  {group:<10} status={stage['status']:<9} "
            f"present={n_present:>6} inlier={n_inlier:>6} outlier={n_outlier:>5} "
            f"mean_mahal(inliers)={mean_mahal:.2f}"
        )
    return lines


@dataclass(frozen=True)
class CameraStats:
    label: str
    steps_observed: int | None  # forward steps with any observation by the camera
    outlier_share: float | None  # rejected observations / present observations


@dataclass(frozen=True)
class RunStats:
    """Whole-run summary of the forward pass. None means unknown, never zero."""

    steps: int
    lost_steps: int | None
    nis_steps: int  # steps with a NIS value and a positive DOF
    nis_dof_median: float | None
    nis_dof_p95: float | None
    cameras: tuple[CameraStats, ...]  # empty when per-camera figures cannot be read


def _camera_stats(conn: sqlite3.Connection, run_id: str) -> tuple[CameraStats, ...]:
    try:
        _, names = get_run_cameras(conn, run_id)
        labels = list(names.values())
        n_markers = len(get_run_markers(conn, run_id))
        counts = np.zeros((len(labels), 3), dtype=np.int64)  # steps observed, present, outliers
        blobs = 0
        # ponytail: reads every blob of the run on the caller's thread; move to a
        # worker if opening long runs becomes slow.
        for blob in observation_blobs(conn, run_id):
            obs = decode_obs_blob(blob, len(labels), n_markers)
            present = np.isfinite(obs[:, :, OBS_ACTUAL_X])
            outlier = present & (obs[:, :, OBS_OUTLIER] > 0.5)
            counts += np.stack((present.any(axis=1), present.sum(axis=1), outlier.sum(axis=1)), axis=1)
            blobs += 1
    except (ValueError, TypeError):
        return ()  # no camera or marker list, or blobs that do not match them
    return tuple(
        CameraStats(label, seen if blobs else None, outliers / present if present else None)
        for label, (seen, present, outliers) in zip(labels, counts.tolist()))


def run_stats(conn: sqlite3.Connection, run_id: str) -> RunStats:
    steps = forward_steps(conn, run_id)
    nis = [r["nis_value"] / r["nis_dof"] for r in steps if r["nis_value"] is not None and r["nis_dof"]]
    known_lost = [r["tracking_lost"] for r in steps if r["tracking_lost"] is not None]
    return RunStats(
        steps=len(steps),
        lost_steps=sum(map(bool, known_lost)) if known_lost else None,
        nis_steps=len(nis),
        nis_dof_median=float(np.median(nis)) if nis else None,
        nis_dof_p95=float(np.percentile(nis, 95)) if nis else None,
        cameras=_camera_stats(conn, run_id),
    )


def get_filter_stats(
    conn: sqlite3.Connection,
    run_id: str,
    start_s: float,
    end_s: float,
) -> str:
    rows = conn.execute(
        """SELECT tracker_step, timestamp_s, n_inlier_observations,
                  cov_condition_number, nis_value, nis_dof, tracking_lost
           FROM tracking_results
           WHERE run_id = ? AND person_id = 0 AND is_smoothed = 0
             AND timestamp_s BETWEEN ? AND ?
           ORDER BY tracker_step""",
        (run_id, start_s, end_s),
    ).fetchall()

    if not rows:
        return f"No tracking results found between {start_s}s and {end_s}s."

    # Anomaly detection
    high_nis: list[tuple[float, float]] = []  # (ts, nis_dof)
    low_nis: list[tuple[float, float]] = []
    ill_cond: list[tuple[float, float]] = []

    lines: list[str] = []
    lines.append(
        f"{'step':>5} {'ts':>7} | {'NIS/DOF':>8} {'n_inlier':>9} {'cov_cond':>12} | flags"
    )
    lines.append("-" * 58)

    for r in rows:
        nis_dof = r["nis_value"] / r["nis_dof"] if r["nis_dof"] else 0.0
        flags = []
        if r["tracking_lost"]:
            flags.append("LOST")
        if nis_dof > _NIS_HIGH:
            flags.append(f"NIS↑{nis_dof:.2f}")
            high_nis.append((r["timestamp_s"], nis_dof))
        elif nis_dof < _NIS_LOW and nis_dof > 0:
            flags.append(f"NIS↓{nis_dof:.2f}")
            low_nis.append((r["timestamp_s"], nis_dof))
        cond = r["cov_condition_number"] or 0
        if cond > _COV_COND_WARN:
            flags.append(f"cond={cond:.1e}")
            ill_cond.append((r["timestamp_s"], cond))

        lines.append(
            f"{r['tracker_step']:>5} {r['timestamp_s']:>7.3f} | "
            f"{nis_dof:>8.3f} {r['n_inlier_observations']:>9} {cond:>12.0f} | "
            f"{'  '.join(flags)}"
        )

    # Summary
    summary: list[str] = []
    if high_nis:
        ts_range = f"{high_nis[0][0]:.2f}s–{high_nis[-1][0]:.2f}s"
        summary.append(
            f"NIS/DOF > {_NIS_HIGH} at {len(high_nis)} steps ({ts_range}): "
            f"filter is OVERCONFIDENT — observations are surprising it. "
            f"The state has likely drifted from reality."
        )
    if low_nis:
        ts_range = f"{low_nis[0][0]:.2f}s–{low_nis[-1][0]:.2f}s"
        summary.append(
            f"NIS/DOF < {_NIS_LOW} at {len(low_nis)} steps ({ts_range}): "
            f"filter is very UNDERCONFIDENT — measurement_noise_std may be too large."
        )
    if ill_cond:
        ts_range = f"{ill_cond[0][0]:.2f}s–{ill_cond[-1][0]:.2f}s"
        summary.append(
            f"Covariance condition number > 1e6 at {len(ill_cond)} steps ({ts_range}): "
            f"ill-conditioned — depth direction may be underdetermined."
        )

    header = [
        f"Filter statistics: {start_s}s – {end_s}s  ({len(rows)} steps)",
        "",
    ]
    stages = get_run_stages(conn, run_id, person_id=0)
    if stages:
        header.append(
            "NOTE: this run is hierarchical (has child stages). NIS/DOF and "
            "cov_condition_number below reflect the PARENT (body-only) filter "
            "instance only -- see the per-stage section at the end for the "
            "child stages' own observation quality."
        )
        header.append("")
    if summary:
        header.append("Anomaly summary:")
        for s in summary:
            header.append(f"  • {s}")
        header.append("")

    footer = _per_stage_obs_summary(conn, run_id, start_s, end_s, stages) if stages else []

    return "\n".join(header + lines + footer)


def get_observation_gaps(
    conn: sqlite3.Connection,
    run_id: str,
    start_s: float,
    end_s: float,
    markers: list[str],
    stride: int = 3,
) -> str:
    """Show actual vs predicted pixel positions and the gap for specified markers.

    Gaps ≥ 30px are flagged with *. Only steps where at least one camera has
    an observation for the marker are shown.
    """
    camera_ids, cam_names = get_run_cameras(conn, run_id)
    marker_names = get_run_markers(conn, run_id)
    n_cam = len(camera_ids)
    n_mrk = len(marker_names)

    try:
        midx_map = marker_indices(marker_names, markers)
    except ValueError as e:
        return str(e)

    steps = get_steps_in_range(conn, run_id, start_s, end_s)
    if not steps:
        return f"No steps found between {start_s}s and {end_s}s."

    cam_labels = [short_label(cam_names[cid]) for cid in camera_ids]

    sections: list[str] = []
    sections.append(
        f"Observation gaps: {start_s}s – {end_s}s  (every {stride} steps, gaps ≥{_GAP_HIGHLIGHT}px "
        f"flagged *; status 'r' = reconstructed from a hierarchical-solver child stage's "
        f"PAIR_DIFF observation rather than measured directly)"
    )

    for mname in markers:
        midx = midx_map[mname]
        sections.append(f"\n=== {mname} ===")
        sections.append(
            f"{'step':>5} {'ts':>7} | {'camera':<10} {'act_x':>6} {'act_y':>6} "
            f"{'pred_x':>7} {'pred_y':>7} {'gap':>6} {'status'}"
        )
        sections.append("-" * 65)

        for i, (step, ts) in enumerate(steps):
            if i % stride != 0:
                continue
            obs_row = conn.execute(
                "SELECT obs_blob FROM tracking_obs_results "
                "WHERE run_id = ? AND person_id = 0 AND tracker_step = ?",
                (run_id, step),
            ).fetchone()
            if obs_row is None:
                continue

            blob = decode_obs_blob(obs_row["obs_blob"], n_cam, n_mrk)
            found_any = False
            for ci, cid in enumerate(camera_ids):
                ax = blob[ci, midx, OBS_ACTUAL_X]
                if np.isnan(ax):
                    continue
                found_any = True
                ay = blob[ci, midx, OBS_ACTUAL_Y]
                px = blob[ci, midx, OBS_PRED_X]
                py = blob[ci, midx, OBS_PRED_Y]
                used = blob[ci, midx, OBS_USED]
                outlier = blob[ci, midx, OBS_OUTLIER]
                reconstructed = blob[ci, midx, OBS_PAD] > 0.5
                gap = np.sqrt((ax - px) ** 2 + (ay - py) ** 2)
                flag = "*" if gap >= _GAP_HIGHLIGHT else " "
                status = "I" if used > 0.5 else ("x" if outlier > 0.5 else "?")
                if reconstructed:
                    status += "r"

                sections.append(
                    f"{step:>5} {ts:>7.3f} | {cam_labels[ci]:<10} "
                    f"{ax:>6.0f} {ay:>6.0f} {px:>7.0f} {py:>7.0f} "
                    f"{gap:>5.0f}{flag} {status}"
                )

            if not found_any:
                sections.append(f"{step:>5} {ts:>7.3f} | (no observations)")

    return "\n".join(sections)


def get_assignment_trace(
    conn: sqlite3.Connection,
    run_id: str,
    start_s: float,
    end_s: float,
    marker: str | None = None,
) -> str:
    """Every (candidate, marker-slot) pair the dot-assignment phase costed, per step.

    Reads tracking_assignment_trace, which only has rows for a run made with
    --trace-assignment-start/--trace-assignment-end covering this range (see
    posetrak-tracker track --help) -- an empty result usually means the run
    wasn't traced here, not that nothing was considered.

    Shows, for every candidate a camera saw that step: which slot it was
    costed against, its raw and post-modifier Mahalanobis cost, which
    CostModifier excluded it (if any -- tracklet_continuity/
    candidate_ownership/reacquisition_gate/cross_view_corroboration), and
    whether it won that camera's Hungarian solve ('WON'). A slot with no WON
    row that step had every candidate gated out or excluded -- distinguishes
    "nothing detected" from "something was detected and lost the race" in a
    way tracking_obs_results/get_observation_gaps cannot.
    """
    marker_names = get_run_markers(conn, run_id)
    camera_ids, cam_names = get_run_cameras(conn, run_id)
    cam_labels = {i: short_label(cam_names[cid]) for i, cid in enumerate(camera_ids)}

    marker_filter_idx: int | None = None
    if marker is not None:
        marker_filter_idx = marker_indices(marker_names, [marker])[marker]

    steps = get_steps_in_range(conn, run_id, start_s, end_s)
    if not steps:
        return f"No steps found between {start_s}s and {end_s}s."
    step_set = {s for s, _ in steps}

    query = (
        "SELECT tracker_step, camera_idx, candidate_row, tracklet_id, candidate_x, "
        "candidate_y, marker_idx, mahal_cost, final_cost, excluded_by, in_final_assignment "
        "FROM tracking_assignment_trace WHERE run_id = ? AND person_id = 0 "
        "AND tracker_step BETWEEN ? AND ? ORDER BY tracker_step, camera_idx, marker_idx, "
        "candidate_row"
    )
    rows = conn.execute(query, (run_id, min(step_set), max(step_set))).fetchall()
    rows = [r for r in rows if r["tracker_step"] in step_set]
    if marker_filter_idx is not None:
        rows = [r for r in rows if r["marker_idx"] == marker_filter_idx]

    if not rows:
        return (
            f"No assignment-trace rows between {start_s}s and {end_s}s for run {run_id}. "
            "Either nothing was traced in this range (re-run with "
            "--trace-assignment-start/--trace-assignment-end covering it), or every "
            "camera had zero dot candidates that step."
        )

    sections = [
        f"Dot-assignment trace: {start_s}s - {end_s}s"
        + (f", marker={marker}" if marker else ""),
        f"{'step':>5} {'camera':<10} {'slot':<16} {'row':>3} {'tracklet':>8} "
        f"{'x':>7} {'y':>7} {'raw_cost':>9} {'cost':>9} {'excluded_by':<24} {'won'}",
        "-" * 110,
    ]
    for r in rows:
        slot_name = marker_names[r["marker_idx"]] if r["marker_idx"] < len(marker_names) else "?"
        cam_label = cam_labels.get(r["camera_idx"], f"cam{r['camera_idx']}")
        won = "WON" if r["in_final_assignment"] else ""
        sections.append(
            f"{r['tracker_step']:>5} {cam_label:<10} {slot_name:<16} {r['candidate_row']:>3} "
            f"{r['tracklet_id']:>8} {r['candidate_x']:>7.1f} {r['candidate_y']:>7.1f} "
            f"{r['mahal_cost']:>9.2f} {r['final_cost']:>9.2f} {r['excluded_by']:<24} {won}"
        )
    return "\n".join(sections)
