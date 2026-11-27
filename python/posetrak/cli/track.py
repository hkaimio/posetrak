# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""track.py — CLI commands for listing and exporting tracking runs."""
from __future__ import annotations

import datetime
import json
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

import click

from posetrak.cli._output import fail, print_record, print_table
from posetrak.db.db import generate_id, open_session, resolve_id_prefix
from posetrak.db.manage_config import resolve_default_tracker_config
from posetrak.export.bvh import export_bvh
from posetrak.export.gltf import export_gltf
from posetrak.export.usd import export_usd
from posetrak.skeleton.binding import missing_pose_model_message, missing_pose_models
from posetrak.tracker.runner import (
    MultiPersonResult,
    PersonRunSpec,
    TrackerResult,
    default_binary_path,
    run_multi_person_tracker,
    run_tracker,
)


# ---------------------------------------------------------------------------
# Group
# ---------------------------------------------------------------------------


@click.group("track")
def track_group() -> None:
    """List and export tracking runs."""


# ---------------------------------------------------------------------------
# Config helpers for track run
# ---------------------------------------------------------------------------

# Defaults match the RunTrackerWidget UI defaults.
_CONFIG_DEFAULTS: dict = {
    "process_noise_std": 0.1,
    "process_noise_vel_std": 0.5,
    "velocity_half_life_s": 0.25,
    "measurement_noise_std": 60.0,
    "pose_noise_std": 0.0,
    "outlier_threshold": 4.0,
    "tracker_fps": 120.0,
    "use_relative_observations": 0,
    "relative_min_confidence": None,
    "cross_pair_max_px": None,
    "cross_pair_max_n": None,
    "velocity_mode_camera_ids": None,
}


@dataclass(frozen=True)
class RunTiming:
    """The timing a tracker run on one sequence is pinned to."""

    sync_config_id: str | None
    # Shared-time range passed to the tracker; None leaves the range to the tracker, because
    # the sequence's stored range is on a different configuration than the run's.
    start_s: float | None
    end_s: float | None


def resolve_run_timing(
    conn: sqlite3.Connection,
    sequence_id: str,
    sync_config: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
) -> RunTiming:
    """Timing of a run on a sequence: *sync_config* (id prefix) if given, else the effective
    configuration of the sequence's trial, else the one the sequence was built on.

    Raises ValueError if the sequence is unknown or *sync_config* does not belong to its capture.
    """
    from posetrak.db.trial_sync import trial_effective_config

    sequence = conn.execute(
        "SELECT pos.sync_config_id, pos.shot_id, pos.time_start_s, pos.time_end_s, dr.trial_id"
        " FROM pose_observation_sequences pos"
        " LEFT JOIN detection_runs dr ON dr.id = pos.detection_run_id"
        " WHERE pos.id = ?",
        (sequence_id,),
    ).fetchone()
    if sequence is None:
        raise ValueError(f"Sequence '{sequence_id}' not found.")
    effective = trial_effective_config(conn, sequence["trial_id"]) if sequence["trial_id"] else None
    config_id = effective or sequence["sync_config_id"]
    if sync_config is not None:
        config_id = resolve_id_prefix(conn, "sync_configs", sync_config)
        selected = conn.execute("SELECT shot_id FROM sync_configs WHERE id=?", (config_id,)).fetchone()
        if selected is None or selected[0] != sequence["shot_id"]:
            raise ValueError("--sync-config must belong to the sequence's capture.")
    same = config_id == sequence["sync_config_id"]
    return RunTiming(
        config_id,
        start_s if start_s is not None else (sequence["time_start_s"] if same else None),
        end_s if end_s is not None else (sequence["time_end_s"] if same else None),
    )


def _get_sequence_cameras(conn: sqlite3.Connection, sync_config_id: str, sequence_id: str) -> list[str]:
    """Return contributing camera labels in tracker index order."""
    rows = conn.execute(
        "SELECT DISTINCT ci.label"
        " FROM capture_videos sv"
        " JOIN captures sh ON sh.id = sv.shot_id"
        " JOIN sync_configs scfg ON scfg.shot_id = sh.id"
        " JOIN camera_instances ci ON ci.id = sv.camera_instance_id"
        " WHERE scfg.id = ?"
        " AND EXISTS (SELECT 1 FROM pose_observations po"
        " WHERE po.sequence_id = ? AND po.camera_instance_id = ci.id)"
        " ORDER BY ci.label ASC",
        (sync_config_id, sequence_id),
    ).fetchall()
    return [r["label"] for r in rows]


def _build_run_config(
    conn: sqlite3.Connection,
    *,
    base_config_id: str | None,
    process_noise_std: float | None,
    process_noise_vel_std: float | None,
    velocity_half_life_s: float | None,
    measurement_noise_std: float | None,
    pose_noise_std: float | None,
    outlier_threshold: float | None,
    tracker_fps: float | None,
    use_relative_obs: bool,
    relative_min_conf: float | None,
    cross_pair_radius: float | None,
    cross_pair_max_n: int | None,
    velocity_cam_labels: list[str] | None,
    sequence_cameras: list[str],
) -> str:
    """Insert a tracker_configs row into *conn* and return its ID.

    Starts from ``_CONFIG_DEFAULTS``, overlays the base config if provided,
    then overlays any non-None CLI arguments.
    """
    vals = dict(_CONFIG_DEFAULTS)

    if base_config_id is not None:
        row = conn.execute(
            "SELECT * FROM tracker_configs WHERE id = ?", (base_config_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"Config '{base_config_id}' not found in session DB.")
        for col in _CONFIG_DEFAULTS:
            db_val = row[col]
            if db_val is not None:
                vals[col] = db_val

    # Apply CLI overrides
    if process_noise_std is not None:
        vals["process_noise_std"] = process_noise_std
    if process_noise_vel_std is not None:
        vals["process_noise_vel_std"] = process_noise_vel_std
    if velocity_half_life_s is not None:
        vals["velocity_half_life_s"] = velocity_half_life_s
    if measurement_noise_std is not None:
        vals["measurement_noise_std"] = measurement_noise_std
    if pose_noise_std is not None:
        vals["pose_noise_std"] = pose_noise_std
    if outlier_threshold is not None:
        vals["outlier_threshold"] = outlier_threshold
    if tracker_fps is not None:
        vals["tracker_fps"] = tracker_fps
    if use_relative_obs:
        vals["use_relative_observations"] = 1
    if relative_min_conf is not None:
        vals["relative_min_confidence"] = relative_min_conf
    if cross_pair_radius is not None:
        vals["cross_pair_max_px"] = cross_pair_radius if cross_pair_radius > 0 else None
    if cross_pair_max_n is not None:
        vals["cross_pair_max_n"] = cross_pair_max_n

    if velocity_cam_labels is not None:
        label_to_idx = {label: i for i, label in enumerate(sequence_cameras)}
        unknown = [lb for lb in velocity_cam_labels if lb not in label_to_idx]
        if unknown:
            raise ValueError(
                f"Unknown velocity camera labels: {unknown}. "
                f"Available: {sequence_cameras}"
            )
        indices = sorted(label_to_idx[lb] for lb in velocity_cam_labels)
        vals["velocity_mode_camera_ids"] = json.dumps(indices) if indices else None

    config_id = generate_id()
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with conn:
        conn.execute(
            "INSERT INTO tracker_configs"
            " (id, name, parent_id, created_at,"
            "  process_noise_std, process_noise_vel_std, velocity_half_life_s,"
            "  measurement_noise_std, pose_noise_std, outlier_threshold, tracker_fps,"
            "  velocity_mode_camera_ids, use_relative_observations, relative_min_confidence,"
            "  cross_pair_max_px, cross_pair_max_n)"
            " VALUES (?, 'cli-run', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                config_id, base_config_id, now,
                vals["process_noise_std"],
                vals["process_noise_vel_std"],
                vals["velocity_half_life_s"],
                vals["measurement_noise_std"],
                vals["pose_noise_std"],
                vals["outlier_threshold"],
                vals["tracker_fps"],
                vals["velocity_mode_camera_ids"],
                vals["use_relative_observations"],
                vals["relative_min_confidence"],
                vals["cross_pair_max_px"],
                vals["cross_pair_max_n"],
            ),
        )
        if base_config_id is not None:
            _copy_remaining_config_columns(conn, base_config_id, config_id)
            _copy_config_stages(conn, base_config_id, config_id)
    return config_id


def _copy_config_stages(conn: sqlite3.Connection, base_config_id: str, new_config_id: str) -> None:
    """Copy the base config's tracker_config_stages rows, so a run made from a hierarchical
    config is hierarchical (the presence of stage rows selects hierarchical mode)."""
    cols = [r[1] for r in conn.execute("PRAGMA table_info(tracker_config_stages)") if r[1] != "tracker_config_id"]
    conn.execute(
        f"INSERT INTO tracker_config_stages (tracker_config_id, {', '.join(cols)})"
        f" SELECT ?, {', '.join(cols)} FROM tracker_config_stages WHERE tracker_config_id = ?",
        (new_config_id, base_config_id),
    )


def _copy_remaining_config_columns(
    conn: sqlite3.Connection, base_config_id: str, new_config_id: str,
) -> None:
    """Carry every tracker_configs column the run row did not set itself (dot
    assignment, streak, segmentation-mask settings, ...) over from the base
    config, so a run made from a base config uses all of its settings and
    columns added later are not silently dropped. Columns the CLI overrides
    (_CONFIG_DEFAULTS) and the row's own identity columns are left alone."""
    own = set(_CONFIG_DEFAULTS) | {
        "id", "name", "parent_id", "created_at", "notes",
        "velocity_mode_camera_ids", "use_relative_observations", "relative_min_confidence",
        "cross_pair_max_px", "cross_pair_max_n",
    }
    cols = [r[1] for r in conn.execute("PRAGMA table_info(tracker_configs)") if r[1] not in own]
    if not cols:
        return
    assignments = ", ".join(
        f"{c} = (SELECT {c} FROM tracker_configs WHERE id = :base)" for c in cols
    )
    conn.execute(
        f"UPDATE tracker_configs SET {assignments} WHERE id = :new",
        {"base": base_config_id, "new": new_config_id},
    )


def _window_choice_changes(
    *,
    kp_choice: str | None,
    support_window: float | None,
    delta: float | None,
    beta: float | None,
    gamma: float | None,
    rounds: int | None,
    skip_cameras: tuple[str, ...],
    sequence_cameras: list[str],
    strict_filter: bool | None,
    strict_window: int | None,
    strict_min_fraction: float | None,
    mask_weight: float | None,
    mask_window: float | None,
    mask_classes: str | None,
    strict_classes: str | None = None,
    switch_penalty: float | None = None,
    jump_box: float | None = None,
) -> dict[str, float | int | str]:
    """The tracker_configs columns the windowed-choice options of ``track run`` set (only those given)."""
    import json

    changes: dict[str, float | int | str] = {}
    if kp_choice is not None:
        changes["kp_candidate_choice"] = kp_choice
    for column, value in (
        ("kp_choice_support_window_s", support_window), ("kp_choice_delta", delta), ("kp_choice_beta", beta),
        ("kp_choice_gamma", gamma), ("kp_choice_rounds", rounds), ("kp_strict_filter_window_frames", strict_window),
        ("kp_strict_filter_min_fraction", strict_min_fraction), ("kp_mask_term_weight", mask_weight),
        ("kp_mask_term_window_s", mask_window), ("kp_mask_term_classes", mask_classes),
        ("kp_strict_filter_classes", strict_classes), ("kp_choice_switch_penalty", switch_penalty),
        ("kp_choice_jump_box", jump_box),
    ):
        if value is not None:
            changes[column] = value
    if strict_filter is not None:
        changes["kp_strict_filter"] = int(strict_filter)
    if skip_cameras:
        unknown = [c for c in skip_cameras if c not in sequence_cameras]
        if unknown:
            raise click.ClickException(f"--kp-skip-camera {unknown}: not a camera of the sequence {sequence_cameras}.")
        changes["kp_choice_skip_camera_ids"] = json.dumps([sequence_cameras.index(c) for c in skip_cameras])
    from posetrak.detection.kp_choice_model import KEYPOINT_CLASSES

    for option, classes in (("--kp-mask-classes", mask_classes), ("--kp-strict-classes", strict_classes)):
        bad = [c for c in (classes or "").split(",") if c and c not in KEYPOINT_CLASSES]
        if bad:
            raise click.ClickException(f"{option} {bad}: the classes are {', '.join(KEYPOINT_CLASSES)}.")
    return changes


def _uses_window_choice(conn: sqlite3.Connection, config_id: str) -> bool:
    """Whether the run's config takes keypoint candidates with the windowed choice."""
    row = conn.execute(
        "SELECT kp_candidates_enabled, kp_candidate_choice FROM tracker_configs WHERE id = ?", (config_id,)).fetchone()
    return bool(row["kp_candidates_enabled"]) and row["kp_candidate_choice"] == "window"


def window_choice_problem(conn: sqlite3.Connection, config_id: str, *, seg_run: str | None) -> str | None:
    """Why the run's windowed choice cannot start: a mask option without the segmentation it reads."""
    row = conn.execute(
        "SELECT kp_strict_filter, kp_mask_term_weight FROM tracker_configs WHERE id = ?", (config_id,)).fetchone()
    if (row["kp_strict_filter"] or row["kp_mask_term_weight"]) and seg_run is None:
        return "The strict mask filter and the mask term of the windowed choice need --seg-run: the masks to read."
    return None


def prepare_window_choice(
    conn: sqlite3.Connection, sequence_id: str, out_path: Path, model_file: str | None = None,
) -> tuple[Path | None, float, str | None]:
    """The windowed choice's model file (None if the pose model has no neighbour limits),
    the pose model's confidence scale, and the pose model."""
    from app.pose.finalise import conf_scale_for_model
    from posetrak.detection.kp_choice_model import write_choice_model

    pose_model = conn.execute(
        "SELECT pose_model FROM pose_observation_sequences WHERE id = ?", (sequence_id,)).fetchone()["pose_model"]
    path = Path(model_file) if model_file else write_choice_model(pose_model, out_path / "kp_choice_model.csv")
    return path, conf_scale_for_model(pose_model or ""), pose_model


def _apply_assignment_options(
    conn: sqlite3.Connection,
    config_id: str,
    *,
    candidates: bool | None,
    strict_mask: bool,
    mask_min_fraction: float | None,
    mask_window: int | None,
    multi_view_agreement: bool,
    agreement_px: float | None,
    agreement_factor: float | None,
    kp_peak_weight: float | None = None,
    kp_tracklet_multiplier: float | None = None,
    choice: dict[str, float | int | str] | None = None,
) -> None:
    """Set the keypoint-candidate and candidate-assignment settings a ``track run`` option names on the run's config.

    Each option changes only its own columns; a value the base config already holds is kept unless the option
    gives one. Strict mask adherence is the segmentation-mask modifier of the shared assignment, multi-view
    agreement its cross-view corroboration: the same ``dot_*`` settings dots use.
    """
    row = conn.execute("SELECT * FROM tracker_configs WHERE id = ?", (config_id,)).fetchone()
    changes: dict[str, float | int] = {}
    if candidates is not None:
        changes["kp_candidates_enabled"] = int(candidates)
    if kp_peak_weight is not None:
        changes["kp_candidate_peak_weight"] = kp_peak_weight
    if kp_tracklet_multiplier is not None:
        changes["kp_candidate_tracklet_multiplier"] = kp_tracklet_multiplier
    changes.update(choice or {})
    if strict_mask:
        changes["dot_seg_mask_enabled"] = 1
        changes["dot_seg_mask_min_tracklet_fraction"] = (
            mask_min_fraction if mask_min_fraction is not None else row["dot_seg_mask_min_tracklet_fraction"] or 0.5)
        if mask_window is not None:
            changes["dot_seg_mask_tracklet_window"] = mask_window
    if multi_view_agreement:
        changes["dot_cross_view_corroboration_px"] = (
            agreement_px if agreement_px is not None else row["dot_cross_view_corroboration_px"] or 12.0)
        changes["dot_corroboration_gate_multiplier"] = (
            agreement_factor if agreement_factor is not None else row["dot_corroboration_gate_multiplier"] or 4.0)
    if changes:
        with conn:
            conn.execute(
                f"UPDATE tracker_configs SET {', '.join(f'{c} = ?' for c in changes)} WHERE id = ?",
                (*changes.values(), config_id))


# ---------------------------------------------------------------------------
# track run
# ---------------------------------------------------------------------------


@track_group.command("run")
@click.option("--sequence", required=True, help="Pose observation sequence ID (prefix accepted).")
@click.option("--skeleton", required=True, help="Skeleton ID (prefix accepted).")
@click.option("--sync-config", "sync_config", default=None,
              help="Immutable timing config for this run (defaults to the sequence's build-time config).")
@click.option("--config", "base_config_id", default=None, help="Base tracker config ID (prefix accepted). Defaults used when omitted.")
@click.option("--output-dir", default=None, help="Output directory. Default: <session-dir>/posetrak_results/<capture>/<skeleton>/tracking")
@click.option("--person-id", default=0, show_default=True, type=int, help="Person index.")
@click.option("--start-time", default=None, type=float, help="Override sequence start time (s).")
@click.option("--end-time", default=None, type=float, help="Override sequence end time (s).")
@click.option("--no-smooth", is_flag=True, default=False, help="Disable RTS smoothing.")
@click.option("--binary", default=None, help="Path to posetrak-tracker binary.")
@click.option("--seg-run", "seg_run", default=None, help="Segmentation (seg_quality_runs) ID (prefix accepted) whose masks gate dot-assignment trust for the tracked subject; needs the tracker config's dot_seg_mask_enabled. The subject's mask label is looked up in the subject registry.")
@click.option("--seg-revision", "seg_revision", default=None, type=int, help="Revision of --seg-run's masks to read (default: the newest saved revision at the start of the run). Pass the revision a tracking run recorded to reproduce it after the masks were edited.")
@click.option("--trace-steps", "trace_steps", nargs=2, type=int, default=None, metavar="FIRST LAST", help="Record the full dot-assignment decision trace (every candidate considered per marker slot, its cost, what excluded it, whether it won) for tracker steps FIRST..LAST (inclusive) into tracking_assignment_trace. Keep the range narrow. Step 0 is the run's start time; steps follow the tracker frame rate.")
@click.option("--seg-label", "seg_label", default=None, type=int, help="Override the mask label looked up for --seg-run (e.g. for a label not yet mapped to a subject).")
@click.option("--dot-detection-run", "dot_detection_run", default=None, help="Detection run (prefix accepted) whose dot tracklet ids the decisions below refer to; needed with --dot-edits-trial or --dot-proposals.")
@click.option("--dot-edits-trial", "dot_edits_trial", default=None, help="Trial ID (prefix accepted) whose dot-assignment review decisions (assign / forbid / reject / other, from the review tool) the tracker follows for whole dot tracklets.")
@click.option("--dot-proposals", "dot_proposals", is_flag=True, default=False, help="Also use the newest automatic dot-to-slot proposals of --dot-detection-run: a high-confidence proposal is followed like a review decision, any other makes its slot cheaper; a review decision overrides a proposal.")
@click.option("--candidates/--no-candidates", "candidates", default=None, help="Take the sequence's keypoint candidates (detect run --candidates) instead of its fixed body observations for the markers bound to the pose model, choosing among them with the tracker's prediction. Default: the base config's setting, off if it has none. Hand stages keep their refined-hand observations.")
@click.option("--kp-peak-weight", "kp_peak_weight", default=None, type=float, help="Weight of ln(peak) in the assignment cost of a keypoint candidate (cost = distance^2 + ln det S - weight * ln(peak)). Default: the base config's, else 0.")
@click.option("--kp-tracklet-multiplier", "kp_tracklet_multiplier", default=None, type=float, help="Divisor of the distance^2 of a keypoint candidate that continues the tracklet of the same marker's previous step. Default: the base config's, else 1 (off).")
@click.option("--kp-choice", "kp_choice", type=click.Choice(["window", "step"]), default=None, help="How keypoint candidates are chosen (with --candidates): 'window' chooses them over a time window before tracking, from the candidates, the other cameras and the skeleton neighbours alone (and the masks, if asked), and feeds the picks to the filter; 'step' lets the tracker's prediction choose at each step. Default: the base config's, else 'step'.")
@click.option("--kp-support-window", "kp_support_window", default=None, type=float, help="With --kp-choice window: half width (s) of the window the neighbour and cross-camera support are averaged over along a tracklet. Default: the base config's, else 1.0.")
@click.option("--kp-delta", "kp_delta", default=None, type=float, help="With --kp-choice window: weight of the cross-camera support. Default: the base config's, else 1.0.")
@click.option("--kp-beta", "kp_beta", default=None, type=float, help="With --kp-choice window: weight of the multi-camera consensus flag. Default: the base config's, else 0.3.")
@click.option("--kp-gamma", "kp_gamma", default=None, type=float, help="With --kp-choice window: weight of the heatmap peak. Default: the base config's, else 0.2.")
@click.option("--kp-rounds", "kp_rounds", default=None, type=int, help="With --kp-choice window: number of scoring rounds. Default: the base config's, else 3.")
@click.option("--kp-skip-camera", "kp_skip_cameras", multiple=True, help="With --kp-choice window: camera label that keeps its fixed observations (a wide-lens camera, say) and takes no part in the choice. Repeatable.")
@click.option("--kp-strict-filter/--no-kp-strict-filter", "kp_strict_filter", default=None, help="With --kp-choice window: drop a candidate unless enough of the detections of its tracklet around its frame lie on the tracked person's own mask (needs --seg-run). Default: the base config's, else off.")
@click.option("--kp-strict-window", "kp_strict_window", default=None, type=int, help="With --kp-strict-filter: half width (video frames) of the window. Default: the base config's, else 10.")
@click.option("--kp-strict-min-fraction", "kp_strict_min_fraction", default=None, type=float, help="With --kp-strict-filter: smallest share of the detections that must lie on the mask. Default: the base config's, else 0.5.")
@click.option("--kp-strict-classes", "kp_strict_classes", default=None, help="With --kp-strict-filter: comma-separated keypoint classes the filter applies to (body, hands, feet). Default: the base config's, else body.")
@click.option("--kp-switch-penalty", "kp_switch_penalty", default=None, type=float, help="With --kp-choice window: score lost by a change of candidate (another tracklet, or a jump) between consecutive frames in the chain of picks; 0 = every frame takes its best score on its own. Default: the base config's, else 0.")
@click.option("--kp-jump-box", "kp_jump_box", default=None, type=float, help="With --kp-switch-penalty: box heights between consecutive frames above which a move of the pick is a change. Default: the base config's, else 0.04.")
@click.option("--kp-mask-weight", "kp_mask_weight", default=None, type=float, help="With --kp-choice window: weight of the soft mask term in the score (+1 on the person's mask, -1 on another person's; needs --seg-run). Default: the base config's, else 0 (off).")
@click.option("--kp-mask-window", "kp_mask_window", default=None, type=float, help="With --kp-mask-weight: half width (s) of the window the mask term is averaged over. Default: the base config's, else 2.0.")
@click.option("--kp-mask-classes", "kp_mask_classes", default=None, help="With --kp-mask-weight: comma-separated keypoint classes the term applies to (body, hands, feet). Default: the base config's, else body.")
@click.option("--kp-choice-model", "kp_choice_model", default=None, type=click.Path(exists=True, dir_okay=False), help="With --kp-choice window: use this choice model file (neighbour limits and keypoint classes, see posetrak.detection.kp_choice_model) instead of the pose model's shipped table.")
@click.option("--kp-choice-dump", "kp_choice_dump", default=None, type=click.Path(), help="Diagnostics: write every keypoint candidate of the windowed choice, with its consensus flag and whether it was picked, to this CSV file.")
@click.option("--strict-mask", "strict_mask", is_flag=True, default=False, help="Use a candidate or dot only if its tracklet lies on the tracked subject's own mask for enough of the recent steps (needs --seg-run).")
@click.option("--mask-min-fraction", "mask_min_fraction", default=None, type=float, help="With --strict-mask: smallest share of recent steps a tracklet must lie on the subject's mask. Default: the base config's, else 0.5.")
@click.option("--mask-window", "mask_window", default=None, type=int, help="With --strict-mask: number of recent steps the share is taken over. Default: the base config's, else 60.")
@click.option("--multi-view-agreement", "multi_view_agreement", is_flag=True, default=False, help="Prefer a candidate when another camera's candidate for the same marker lies on its epipolar line.")
@click.option("--agreement-px", "agreement_px", default=None, type=float, help="With --multi-view-agreement: epipolar tolerance (px). Default: the base config's, else 12.")
@click.option("--agreement-factor", "agreement_factor", default=None, type=float, help="With --multi-view-agreement: factor the cost of an agreeing candidate is divided by. Default: the base config's, else 4.")
# Config parameter overrides
@click.option("--process-noise-std", default=None, type=float, help="Process noise std (rad/s²). Default 0.1.")
@click.option("--process-vel-noise-std", default=None, type=float, help="Velocity process noise std. Default 0.5.")
@click.option("--vel-half-life", default=None, type=float, help="Velocity decay half-life (s). Default 0.25.")
@click.option("--calib-noise-std", default=None, type=float, help="Calibration (extrinsic) noise std (px). Default 60.")
@click.option("--pose-noise-std", default=None, type=float, help="Pose estimation noise std (px). Default 0.")
@click.option("--outlier-threshold", default=None, type=float, help="Mahalanobis outlier threshold (sigma). Default 4.")
@click.option("--tracker-fps", default=None, type=float, help="Target tracker frame rate (Hz). Default 120.")
@click.option("--use-relative-obs", is_flag=True, default=False, help="Enable child-minus-parent relative observations.")
@click.option("--relative-min-conf", default=None, type=float, help="Min keypoint confidence for relative pairs. Default 0.5.")
@click.option("--cross-pair-radius", default=None, type=float, help="Cross-pair spatial radius (px). 0 or omit = disabled.")
@click.option("--cross-pair-max-n", default=None, type=int, help="Max cross-pairs per frame per camera. Default 10.")
@click.option("--velocity-cameras", default=None, help="Comma-separated camera labels to run in velocity mode.")
@click.pass_context
def cmd_run(
    ctx: click.Context,
    sequence: str,
    skeleton: str,
    sync_config: str | None,
    base_config_id: str | None,
    output_dir: str | None,
    person_id: int,
    start_time: float | None,
    end_time: float | None,
    no_smooth: bool,
    binary: str | None,
    seg_run: str | None,
    seg_revision: int | None,
    trace_steps: tuple[int, int] | None,
    seg_label: int | None,
    dot_detection_run: str | None,
    dot_edits_trial: str | None,
    dot_proposals: bool,
    candidates: bool | None,
    kp_peak_weight: float | None,
    kp_tracklet_multiplier: float | None,
    kp_choice: str | None,
    kp_choice_model: str | None,
    kp_choice_dump: str | None,
    kp_support_window: float | None,
    kp_delta: float | None,
    kp_beta: float | None,
    kp_gamma: float | None,
    kp_rounds: int | None,
    kp_skip_cameras: tuple[str, ...],
    kp_strict_filter: bool | None,
    kp_strict_window: int | None,
    kp_strict_min_fraction: float | None,
    kp_mask_weight: float | None,
    kp_mask_window: float | None,
    kp_mask_classes: str | None,
    kp_strict_classes: str | None,
    kp_switch_penalty: float | None,
    kp_jump_box: float | None,
    strict_mask: bool,
    mask_min_fraction: float | None,
    mask_window: int | None,
    multi_view_agreement: bool,
    agreement_px: float | None,
    agreement_factor: float | None,
    process_noise_std: float | None,
    process_vel_noise_std: float | None,
    vel_half_life: float | None,
    calib_noise_std: float | None,
    pose_noise_std: float | None,
    outlier_threshold: float | None,
    tracker_fps: float | None,
    use_relative_obs: bool,
    relative_min_conf: float | None,
    cross_pair_radius: float | None,
    cross_pair_max_n: int | None,
    velocity_cameras: str | None,
) -> None:
    """Run the tracker binary on a pose observation sequence.

    Creates a tracker_configs row in the session DB from the supplied parameters
    (or from the base --config if given), then invokes the posetrak-tracker
    binary as a subprocess.  Prints tracking_run_id to stdout on success.

    Example:

        posetrak -s session.db track run \\
            --sequence <seq-id> --skeleton <skel-id> \\
            --calib-noise-std 40 --outlier-threshold 5
    """
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'track run'.")

    try:
        conn = open_session(Path(session_path))
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))

    # Resolve IDs
    try:
        sequence_id = resolve_id_prefix(conn, "pose_observation_sequences", sequence)
    except ValueError as exc:
        fail(str(exc))

    try:
        skeleton_id = resolve_id_prefix(conn, "skeletons", skeleton)
    except ValueError as exc:
        fail(str(exc))

    if base_config_id is not None:
        try:
            base_config_id = resolve_id_prefix(conn, "tracker_configs", base_config_id)
        except ValueError as exc:
            fail(str(exc))

    # Sequence info (capture label)
    seq_row = conn.execute(
        "SELECT sh.label, sh.capture_number"
        " FROM pose_observation_sequences pos"
        " JOIN captures sh ON sh.id = pos.shot_id"
        " WHERE pos.id = ?",
        (sequence_id,),
    ).fetchone()
    if seq_row is None:
        fail(f"Sequence '{sequence_id}' not found.")
    try:
        timing = resolve_run_timing(conn, sequence_id, sync_config, start_time, end_time)
    except ValueError as exc:
        fail(str(exc))
    run_sync_config_id = timing.sync_config_id
    if run_sync_config_id:
        click.echo(f"Sync configuration: {run_sync_config_id}", err=True)
    models = missing_pose_models(
        conn, sequence_id, conn.execute("SELECT yaml_content FROM skeletons WHERE id = ?", (skeleton_id,)).fetchone()[0])
    if models:
        fail(missing_pose_model_message(models))

    # Cameras (for velocity-cameras resolution)
    seq_cameras: list[str] = []
    if run_sync_config_id:
        seq_cameras = _get_sequence_cameras(conn, run_sync_config_id, sequence_id)

    vel_cam_labels: list[str] | None = None
    if velocity_cameras:
        vel_cam_labels = [c.strip() for c in velocity_cameras.split(",") if c.strip()]

    # Build config row
    try:
        config_id = _build_run_config(
            conn,
            base_config_id=base_config_id,
            process_noise_std=process_noise_std,
            process_noise_vel_std=process_vel_noise_std,
            velocity_half_life_s=vel_half_life,
            measurement_noise_std=calib_noise_std,
            pose_noise_std=pose_noise_std,
            outlier_threshold=outlier_threshold,
            tracker_fps=tracker_fps,
            use_relative_obs=use_relative_obs,
            relative_min_conf=relative_min_conf,
            cross_pair_radius=cross_pair_radius,
            cross_pair_max_n=cross_pair_max_n,
            velocity_cam_labels=vel_cam_labels,
            sequence_cameras=seq_cameras,
        )
    except ValueError as exc:
        fail(str(exc))

    if strict_mask and seg_run is None:
        fail("--strict-mask needs --seg-run: the masks of the segmentation to hold the tracklets against.")
    if (mask_min_fraction is not None or mask_window is not None) and not strict_mask:
        fail("--mask-min-fraction and --mask-window need --strict-mask.")
    if (agreement_px is not None or agreement_factor is not None) and not multi_view_agreement:
        fail("--agreement-px and --agreement-factor need --multi-view-agreement.")
    choice_changes = _window_choice_changes(
        kp_choice=kp_choice, support_window=kp_support_window, delta=kp_delta, beta=kp_beta, gamma=kp_gamma,
        rounds=kp_rounds, skip_cameras=kp_skip_cameras, sequence_cameras=seq_cameras, strict_filter=kp_strict_filter,
        strict_window=kp_strict_window, strict_min_fraction=kp_strict_min_fraction, mask_weight=kp_mask_weight,
        mask_window=kp_mask_window, mask_classes=kp_mask_classes, strict_classes=kp_strict_classes,
        switch_penalty=kp_switch_penalty, jump_box=kp_jump_box)
    _apply_assignment_options(
        conn, config_id, candidates=candidates, strict_mask=strict_mask, mask_min_fraction=mask_min_fraction,
        mask_window=mask_window, multi_view_agreement=multi_view_agreement, agreement_px=agreement_px,
        agreement_factor=agreement_factor, kp_peak_weight=kp_peak_weight, kp_tracklet_multiplier=kp_tracklet_multiplier,
        choice=choice_changes)
    window_choice = _uses_window_choice(conn, config_id)
    if window_choice and (problem := window_choice_problem(conn, config_id, seg_run=seg_run)):
        fail(problem)

    # Default output dir
    if output_dir:
        out_path = Path(output_dir)
    else:
        capture_label = seq_row["label"] or f"capture{seq_row['capture_number']:03d}"
        skel_name_row = conn.execute(
            "SELECT name FROM skeletons WHERE id = ?", (skeleton_id,)
        ).fetchone()
        skel_name = (skel_name_row["name"] if skel_name_row else "skeleton").replace(" ", "_")
        out_path = Path(session_path).parent / "posetrak_results" / capture_label / skel_name / "tracking"

    seg_run_id: str | None = None
    if seg_run is not None:
        try:
            seg_run_id = resolve_id_prefix(conn, "seg_quality_runs", seg_run)
        except ValueError as exc:
            fail(str(exc))
        if seg_label is None:
            from posetrak.db.manage_subject import seg_mask_label_for_sequence

            seg_label = seg_mask_label_for_sequence(conn, seg_run_id, sequence_id, person_id)
            if seg_label is None:
                fail(
                    "The tracked subject has no mask label in segmentation "
                    f"{seg_run_id}; pass --seg-label, or map the label to the subject "
                    "in the segmentation panel."
                )
        # Pinned here, at the start of the run, so a save made in the segmentation panel meanwhile
        # does not change what the run reads; the tracker records it with the run.
        from posetrak.db.seg_revisions import newest_closed_revision

        newest = newest_closed_revision(conn, seg_run_id)
        if newest is None:
            fail(f"Segmentation {seg_run_id} has no saved mask revision.")
        if seg_revision is None:
            seg_revision = newest
        elif not 0 <= seg_revision <= newest:
            # An open revision is above every saved one; reading it would see an unsaved edit.
            fail(f"--seg-revision {seg_revision}: the saved revisions of {seg_run_id} go up to {newest}.")
        click.echo(f"Segmentation: {seg_run_id} (label {seg_label}, revision {seg_revision})", err=True)
    elif seg_label is not None or seg_revision is not None:
        fail("--seg-label and --seg-revision need --seg-run.")

    rules_path: Path | None = None
    if dot_edits_trial is not None or dot_proposals:
        if dot_detection_run is None:
            fail("--dot-edits-trial and --dot-proposals need --dot-detection-run.")
        try:
            detection_run_id = resolve_id_prefix(conn, "detection_runs", dot_detection_run)
            edits_trial_id = (resolve_id_prefix(conn, "trials", dot_edits_trial)
                              if dot_edits_trial is not None else None)
        except ValueError as exc:
            fail(str(exc))
        from posetrak.markers.review import export_tracklet_rules

        out_path.mkdir(parents=True, exist_ok=True)
        rules_path = out_path / "tracklet_assignments.csv"
        n_rules = export_tracklet_rules(conn, edits_trial_id, detection_run_id, rules_path,
                                        use_proposals=dot_proposals)
        click.echo(f"Tracklet decisions: {n_rules} rules -> {rules_path}", err=True)

    out_path.mkdir(parents=True, exist_ok=True)
    choice_model_path: Path | None = None
    kp_confidence_scale: float | None = None
    if window_choice:
        choice_model_path, kp_confidence_scale, pose_model = prepare_window_choice(
            conn, sequence_id, out_path, kp_choice_model)
        if choice_model_path is None:
            click.echo(f"Note: pose model '{pose_model}' has no neighbour limits; the windowed choice has no skeleton support.", err=True)
    conn.close()

    # Binary path
    binary_path = Path(binary) if binary else default_binary_path()
    if not binary_path.exists():
        fail(
            f"Tracker binary not found: {binary_path}\n"
            "Build with: meson setup optbuild --buildtype=release && meson compile -C optbuild"
        )

    click.echo(f"Sequence:   {sequence_id}", err=True)
    click.echo(f"Skeleton:   {skeleton_id}", err=True)
    click.echo(f"Config:     {config_id}", err=True)
    click.echo(f"Output dir: {out_path}", err=True)
    click.echo(f"Binary:     {binary_path}", err=True)
    click.echo("", err=True)

    result: TrackerResult = run_tracker(
        Path(session_path),
        sequence_id,
        skeleton_id,
        config_id,
        out_path,
        sync_config_id=run_sync_config_id,
        binary_path=binary_path,
        person_id=person_id,
        start_time=timing.start_s,
        end_time=timing.end_s,
        smooth=not no_smooth,
        seg_run_id=seg_run_id,
        seg_mask_label=seg_label,
        seg_revision=seg_revision,
        tracklet_assignments_path=rules_path,
        kp_choice_model_path=choice_model_path,
        kp_confidence_scale=kp_confidence_scale,
        kp_choice_dump_path=Path(kp_choice_dump) if kp_choice_dump else None,
        trace_assignment_steps=trace_steps,
        on_progress=lambda line: click.echo(line, err=True),
    )

    if result.exit_code != 0:
        sys.exit(result.exit_code)

    if result.run_id:
        click.echo(result.run_id)
    else:
        click.echo("(no tracking_run_id emitted by binary)", err=True)


# ---------------------------------------------------------------------------
# track run-persons
# ---------------------------------------------------------------------------


@dataclass
class ResolvedPerson:
    name: str
    sequence_id: str
    skeleton_id: str
    time_start_s: float
    time_end_s: float
    seed_position: tuple[float, float, float] | None = None


def resolve_trial_persons(
    conn: sqlite3.Connection, trial_id: str, names: list[str]
) -> list[ResolvedPerson]:
    """Resolve *names* -- this trial's capture's ``capture_persons`` -- to
    the (sequence, skeleton, time range) a ``--person`` 4-tuple needs.

    A scripted equivalent of ``RunTrackerWidget``'s capture-persons people
    table (config-improvements design doc, "Person model": E, CLI): each
    name must have exactly one detection run's observations in this trial
    to auto-select from (matching by ``capture_person_id``, falling back to
    an exact ``person_name`` match for pre-migration rows), and a
    ``default_skeleton_id`` set -- both ambiguity and a missing default are
    reported per-name rather than picked arbitrarily, since a script has no
    one to ask. Use the lower-level ``--person <seq> <skel> <config> <id>``
    flag directly for anything this can't resolve unambiguously.

    Raises
    ------
    ValueError
        If *trial_id* doesn't exist, a name isn't a defined person for this
        trial's capture, that person has no default skeleton, or that
        person's observations in this trial are missing or ambiguous.
    """
    trial_row = conn.execute(
        "SELECT capture_id FROM trials WHERE id = ?", (trial_id,)
    ).fetchone()
    if trial_row is None:
        raise ValueError(f"trial not found: {trial_id!r}")
    capture_id = trial_row["capture_id"]

    resolved: list[ResolvedPerson] = []
    for name in names:
        person_row = conn.execute(
            "SELECT id, default_skeleton_id FROM capture_persons"
            " WHERE capture_id = ? AND name = ?",
            (capture_id, name),
        ).fetchone()
        if person_row is None:
            raise ValueError(
                f"No person named {name!r} defined for this trial's capture "
                f"({capture_id!r}). Define one via CapturePanel's Persons "
                "section first."
            )
        if not person_row["default_skeleton_id"]:
            raise ValueError(
                f"Person {name!r} has no default skeleton set. Set one via "
                "CapturePanel's Persons section, or use --person directly."
            )

        seq_rows = conn.execute(
            "SELECT pos.id AS seq_id, pos.time_start_s, pos.time_end_s"
            " FROM detection_runs dr"
            " JOIN pose_observation_sequences pos ON pos.detection_run_id = dr.id"
            " JOIN sequence_persons sp ON sp.sequence_id = pos.id"
            " WHERE dr.trial_id = ? AND sp.person_id = 0"
            "   AND (sp.capture_person_id = ?"
            "        OR (sp.capture_person_id IS NULL AND sp.person_name = ?))"
            " ORDER BY dr.created_at DESC",
            (trial_id, person_row["id"], name),
        ).fetchall()
        if not seq_rows:
            raise ValueError(
                f"No detection-run observations for {name!r} in trial {trial_id!r}."
            )
        if len(seq_rows) > 1:
            raise ValueError(
                f"Ambiguous: {len(seq_rows)} detection runs have observations "
                f"for {name!r} in trial {trial_id!r}. Use --person <seq> <skel> "
                "<config> <id> directly to pick one."
            )
        seq_row = seq_rows[0]
        skeleton_row = conn.execute(
            "SELECT yaml_content FROM skeletons WHERE id = ?", (person_row["default_skeleton_id"],)).fetchone()
        models = missing_pose_models(conn, seq_row["seq_id"], skeleton_row[0]) if skeleton_row else None
        if models:
            raise ValueError(f"{name!r}: {missing_pose_model_message(models)}")
        resolved.append(ResolvedPerson(
            name=name,
            sequence_id=seq_row["seq_id"],
            skeleton_id=person_row["default_skeleton_id"],
            time_start_s=seq_row["time_start_s"],
            time_end_s=seq_row["time_end_s"],
        ))
    return resolved


def resolve_trial_objects(
    conn: sqlite3.Connection,
    trial_id: str,
    specs: list[tuple[str, str, tuple[float, float, float] | None]],
) -> list[ResolvedPerson]:
    """Resolve ``(object name, skeleton id or prefix, seed position)`` triples
    to what a ``--person`` 4-tuple needs.

    An object has no default skeleton the way a person does (a prop's
    tracking skeleton is generated from its marker body and imported
    separately), so the skeleton is given explicitly. The object's sequence is
    the one finalised from its detection run in this trial; several is
    ambiguous and reported rather than picked.

    Raises
    ------
    ValueError
        If the trial or a skeleton is unknown, a name is not a capture object
        of this trial's capture, or its sequence in this trial is missing or
        ambiguous.
    """
    trial_row = conn.execute("SELECT capture_id FROM trials WHERE id = ?", (trial_id,)).fetchone()
    if trial_row is None:
        raise ValueError(f"trial not found: {trial_id!r}")
    capture_id = trial_row["capture_id"]

    resolved: list[ResolvedPerson] = []
    for name, skeleton, seed in specs:
        object_row = conn.execute(
            "SELECT id FROM capture_objects WHERE capture_id = ? AND name = ?", (capture_id, name)
        ).fetchone()
        if object_row is None:
            raise ValueError(f"No object named {name!r} defined for this trial's capture ({capture_id!r}).")
        skeleton_id = resolve_id_prefix(conn, "skeletons", skeleton)
        seq_rows = conn.execute(
            "SELECT pos.id AS seq_id, pos.time_start_s, pos.time_end_s"
            " FROM detection_runs dr"
            " JOIN pose_observation_sequences pos ON pos.detection_run_id = dr.id"
            " WHERE dr.trial_id = ? AND dr.capture_object_id = ?"
            " ORDER BY dr.created_at DESC",
            (trial_id, object_row["id"]),
        ).fetchall()
        if not seq_rows:
            raise ValueError(
                f"No finalised sequence for object {name!r} in trial {trial_id!r}. An object's sequence "
                "belongs to a trial through its detection run: detect it with --trial <trial> "
                "(`detect run` or `detect import-2d`), then `sequence finalise-object`."
            )
        if len(seq_rows) > 1:
            raise ValueError(
                f"Ambiguous: {len(seq_rows)} sequences exist for object {name!r} in trial "
                f"{trial_id!r}. Use --person <seq> <skel> <config> <id> directly to pick one."
            )
        resolved.append(ResolvedPerson(
            name=name,
            sequence_id=seq_rows[0]["seq_id"],
            skeleton_id=skeleton_id,
            time_start_s=seq_rows[0]["time_start_s"],
            time_end_s=seq_rows[0]["time_end_s"],
            seed_position=seed,
        ))
    return resolved


@track_group.command("run-persons")
@click.option("--trial", "trial_id", required=True, help="Trial ID (prefix accepted).")
@click.option(
    "--persons", default="",
    help="Comma-separated capture_persons names to track together (e.g. Alice,Bob).",
)
@click.option(
    "--object", "objects", multiple=True,
    help="NAME=SKELETON[@X,Y,Z]: a capture object to track alongside the persons, "
         "with the ID (or prefix) of its tracking skeleton and, optionally, an initial "
         "root position in metres. An object whose only markers are anonymous dots "
         "needs the position (e.g. ball=1a2b3c4d@0.0,-0.97,1.1). Repeat for several "
         "objects.",
)
@click.option("--start-time", type=float, default=None,
              help="Start of the tracked range in seconds. Default: the latest start of the subjects' sequences.")
@click.option("--end-time", type=float, default=None,
              help="End of the tracked range in seconds. Default: the earliest end of the subjects' sequences.")
@click.option(
    "--config", "base_config_id", default=None,
    help="Base tracker config ID (prefix accepted). Defaults to the trial's own "
         "resolved default (see 'Default tracker config' in the trial/capture panels).",
)
@click.option("--sync-config", "sync_config", default=None,
              help="Immutable timing config for this run (defaults to each sequence's build-time config).")
@click.option("--output-dir", default=None, help="Output directory. Default: <session-dir>/posetrak_results/<capture>/<trial>/tracking")
@click.option("--no-smooth", is_flag=True, default=False, help="Disable RTS smoothing.")
@click.option("--binary", default=None, help="Path to posetrak-tracker binary.")
@click.pass_context
def cmd_run_persons(
    ctx: click.Context,
    trial_id: str,
    persons: str,
    objects: tuple[str, ...],
    start_time: float | None,
    end_time: float | None,
    base_config_id: str | None,
    sync_config: str | None,
    output_dir: str | None,
    no_smooth: bool,
    binary: str | None,
) -> None:
    """Run the tracker for named persons and objects in a trial, resolved automatically.

    Higher-level alternative to 'track run': resolves each of --persons'
    comma-separated names against this trial's capture's capture_persons
    (see CapturePanel's Persons section) to a sequence/skeleton instead of
    requiring the caller to already know them, and each --object NAME=SKELETON
    pair against the capture's capture_objects. All subjects are tracked
    together, and dots they share are assigned jointly, each dot to at most
    one subject. Additive to the existing --person 4-tuple mechanism
    (cli/track.cpp), not a replacement -- use 'track run' directly for
    anything this can't resolve unambiguously.

    Example:

        posetrak -s session.db track run-persons \\
            --trial <trial-id> --persons Alice \\
            --object ball=<skeleton-id>@0.0,-0.97,1.1
    """
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'track run-persons'.")

    try:
        conn = open_session(Path(session_path))
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))

    try:
        trial_id = resolve_id_prefix(conn, "trials", trial_id)
    except ValueError as exc:
        fail(str(exc))

    names = [n.strip() for n in persons.split(",") if n.strip()]
    object_specs: list[tuple[str, str, tuple[float, float, float] | None]] = []
    for item in objects:
        name, sep, rest = item.partition("=")
        skeleton, at, position = rest.partition("@")
        seed = None
        if at:
            try:
                x, y, z = (float(v) for v in position.split(","))
                seed = (x, y, z)
            except ValueError:
                fail(f"--object position must be X,Y,Z in metres, got {position!r}.")
        if not sep or not name.strip() or not skeleton.strip():
            fail(f"--object expects NAME=SKELETON[@X,Y,Z], got {item.strip()!r}.")
        object_specs.append((name.strip(), skeleton.strip(), seed))
    if not names and not object_specs:
        fail("List at least one subject in --persons or --object.")

    try:
        resolved = resolve_trial_persons(conn, trial_id, names) if names else []
        resolved += resolve_trial_objects(conn, trial_id, object_specs)
    except ValueError as exc:
        fail(str(exc))
    names = [r.name for r in resolved]

    if base_config_id is not None:
        try:
            config_id = resolve_id_prefix(conn, "tracker_configs", base_config_id)
        except ValueError as exc:
            fail(str(exc))
    else:
        config_id = resolve_default_tracker_config(
            conn, trial_id=trial_id, skeleton_ids=[r.skeleton_id for r in resolved]
        )

    from posetrak.db.trial_sync import trial_effective_config

    run_sync_config_id = trial_effective_config(conn, trial_id)
    if sync_config is not None:
        try:
            run_sync_config_id = resolve_id_prefix(conn, "sync_configs", sync_config)
        except ValueError as exc:
            fail(str(exc))
        trial_capture = conn.execute(
            "SELECT capture_id FROM trials WHERE id=?", (trial_id,)
        ).fetchone()
        selected_capture = conn.execute(
            "SELECT shot_id FROM sync_configs WHERE id=?", (run_sync_config_id,)
        ).fetchone()
        if trial_capture is None or selected_capture is None or trial_capture[0] != selected_capture[0]:
            fail("--sync-config must belong to the trial's capture.")

    if run_sync_config_id:
        click.echo(f"Sync configuration: {run_sync_config_id}", err=True)
    else:
        for subject in resolved:
            built = conn.execute(
                "SELECT sync_config_id FROM pose_observation_sequences WHERE id=?",
                (subject.sequence_id,),
            ).fetchone()[0]
            click.echo(f"{subject.name} sync configuration: {built}", err=True)
    # Subjects are stepped together, so they need one common time range. A run-pinned
    # configuration can move observations relative to the build-time range; in that case
    # leave defaults unset and let the C++ readers derive their ranges after re-timing.
    if run_sync_config_id is None:
        range_start = max(r.time_start_s for r in resolved) if start_time is None else start_time
        range_end = min(r.time_end_s for r in resolved) if end_time is None else end_time
        if range_end <= range_start:
            fail(f"The subjects' sequences do not overlap (start {range_start}, end {range_end}).")
    else:
        range_start = start_time
        range_end = end_time

    # Default output dir
    if output_dir:
        out_path = Path(output_dir)
    else:
        trial_row = conn.execute(
            "SELECT cap.label AS capture_label, cap.capture_number, t.name AS trial_name"
            " FROM trials t JOIN captures cap ON cap.id = t.capture_id"
            " WHERE t.id = ?",
            (trial_id,),
        ).fetchone()
        capture_label = trial_row["capture_label"] or f"capture{trial_row['capture_number']:03d}"
        trial_label = (trial_row["trial_name"] or trial_id[:8]).replace(" ", "_")
        out_path = Path(session_path).parent / "posetrak_results" / capture_label / trial_label / "tracking"

    out_path.mkdir(parents=True, exist_ok=True)
    conn.close()

    binary_path = Path(binary) if binary else default_binary_path()
    if not binary_path.exists():
        fail(
            f"Tracker binary not found: {binary_path}\n"
            "Build with: meson setup optbuild --buildtype=release && meson compile -C optbuild"
        )

    person_specs = [
        PersonRunSpec(r.sequence_id, r.skeleton_id, config_id, 0, r.seed_position) for r in resolved
    ]

    click.echo(f"Trial:      {trial_id}", err=True)
    for r in resolved:
        click.echo(f"  {r.name}: sequence={r.sequence_id} skeleton={r.skeleton_id}", err=True)
    click.echo(f"Config:     {config_id}", err=True)
    click.echo(f"Output dir: {out_path}", err=True)
    click.echo(f"Binary:     {binary_path}", err=True)
    click.echo("", err=True)

    result: MultiPersonResult = run_multi_person_tracker(
        Path(session_path),
        person_specs,
        out_path,
        binary_path=binary_path,
        start_time=range_start,
        end_time=range_end,
        smooth=not no_smooth,
        sync_config_id=run_sync_config_id,
        on_progress=lambda line: click.echo(line, err=True),
    )

    if result.exit_code != 0:
        sys.exit(result.exit_code)

    for name, run_id in zip(names, result.run_ids):
        click.echo(f"{name}: {run_id or '(no tracking_run_id emitted)'}")


# ---------------------------------------------------------------------------
# track list
# ---------------------------------------------------------------------------


@track_group.command("list")
@click.option("--sequence", default=None, help="Filter by observation_sequence_id (prefix accepted).")
@click.pass_context
def cmd_list(ctx: click.Context, sequence: str | None) -> None:
    """List tracking runs in the session."""
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'track list'.")

    try:
        conn = open_session(Path(session_path))
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))

    sequence_id: str | None = None
    if sequence is not None:
        try:
            sequence_id = resolve_id_prefix(conn, "pose_observation_sequences", sequence)
        except ValueError as exc:
            fail(str(exc))

    query = (
        "SELECT id, name, skeleton_id, ran_at, posetrak_version "
        "FROM tracking_runs"
    )
    params: list = []
    if sequence_id is not None:
        query += " WHERE observation_sequence_id = ?"
        params.append(sequence_id)
    query += " ORDER BY ran_at DESC"

    rows = [dict(r) for r in conn.execute(query, params).fetchall()]
    conn.close()

    if not rows:
        sys.exit(0)

    columns = ["id", "name", "skeleton_id", "ran_at", "posetrak_version"]
    print_table(rows, columns, json_mode=ctx.obj["json_mode"])


@track_group.command("rename")
@click.argument("run")
@click.argument("name")
@click.pass_context
def cmd_rename(ctx: click.Context, run: str, name: str) -> None:
    """Give tracking run RUN (id prefix accepted) the display name NAME; an empty NAME clears it."""
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'track rename'.")
    try:
        conn = open_session(Path(session_path))
        run_id = resolve_id_prefix(conn, "tracking_runs", run)
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))
    conn.execute("UPDATE tracking_runs SET name = ? WHERE id = ?", (name.strip() or None, run_id))
    conn.commit()
    conn.close()
    click.echo(f"{run_id}  {name.strip() or '(no name)'}")


# ---------------------------------------------------------------------------
# track show
# ---------------------------------------------------------------------------


@track_group.command("show")
@click.argument("run_id")
@click.pass_context
def cmd_show(ctx: click.Context, run_id: str) -> None:
    """Show details of a single tracking run."""
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'track show'.")

    try:
        conn = open_session(Path(session_path))
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))

    try:
        full_id = resolve_id_prefix(conn, "tracking_runs", run_id)
    except ValueError as exc:
        fail(str(exc))

    row = conn.execute(
        "SELECT id, observation_sequence_id, tracker_config_id, skeleton_id, "
        "       extrinsic_calibration_id, sync_config_id, ran_at, "
        "       posetrak_version, active_camera_ids, marker_names, notes "
        "FROM tracking_runs WHERE id = ?",
        (full_id,),
    ).fetchone()
    conn.close()

    if row is None:
        fail(f"Tracking run '{full_id}' not found.")

    print_record(dict(row), json_mode=ctx.obj["json_mode"])


# ---------------------------------------------------------------------------
# track export
# ---------------------------------------------------------------------------


@track_group.group("export")
def export_group() -> None:
    """Export tracking run data to an animation format."""


def _resolve_run(session_path: str, run_id: str) -> str:
    """Resolve a run_id prefix to a full ID."""
    conn = open_session(Path(session_path))
    try:
        return resolve_id_prefix(conn, "tracking_runs", run_id)
    except ValueError as exc:
        fail(str(exc))
    finally:
        conn.close()


_EXPORT_OPTIONS = [
    click.option("--smoothed", is_flag=True, default=False, help="Use RTS-smoothed output."),
    click.option("--fps", default=None, type=float, help="Override output frame rate."),
    click.option(
        "--units",
        default="m",
        show_default=True,
        type=click.Choice(["m", "cm"]),
        help="Output length units.",
    ),
    click.option(
        "--coord",
        default="yup",
        show_default=True,
        type=click.Choice(["yup", "zup"]),
        help="Output coordinate convention.",
    ),
    click.option("--person-id", default=0, show_default=True, type=int, help="Person index."),
]


def _add_export_options(cmd):
    for opt in reversed(_EXPORT_OPTIONS):
        cmd = opt(cmd)
    return cmd


@export_group.command("bvh")
@click.argument("run_id")
@click.argument("output")
@_add_export_options
@click.pass_context
def cmd_export_bvh(
    ctx: click.Context,
    run_id: str,
    output: str,
    smoothed: bool,
    fps: float | None,
    units: str,
    coord: str,
    person_id: int,
) -> None:
    """Export a tracking run to BVH format."""
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'track export'.")

    full_id = _resolve_run(session_path, run_id)

    export_bvh(
        output,
        session_db=session_path,
        run_id=full_id,
        person_id=person_id,
        fps=fps,
        units=units,
        coord=coord,
        smoothed=smoothed,
    )
    click.echo(f"Wrote {output}", err=True)


@export_group.command("gltf")
@click.argument("run_id")
@click.argument("output")
@_add_export_options
@click.pass_context
def cmd_export_gltf(
    ctx: click.Context,
    run_id: str,
    output: str,
    smoothed: bool,
    fps: float | None,
    units: str,
    coord: str,
    person_id: int,
) -> None:
    """Export a tracking run to glTF format."""
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'track export'.")

    full_id = _resolve_run(session_path, run_id)

    export_gltf(
        output,
        session_db=session_path,
        run_id=full_id,
        person_id=person_id,
        fps=fps,
        units=units,
        coord=coord,
        smoothed=smoothed,
    )
    click.echo(f"Wrote {output}", err=True)


@export_group.command("usd")
@click.argument("run_id")
@click.argument("output")
@_add_export_options
@click.pass_context
def cmd_export_usd(
    ctx: click.Context,
    run_id: str,
    output: str,
    smoothed: bool,
    fps: float | None,
    units: str,
    coord: str,
    person_id: int,
) -> None:
    """Export a tracking run to USD format."""
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'track export'.")

    full_id = _resolve_run(session_path, run_id)

    try:
        export_usd(
            output,
            session_db=session_path,
            run_id=full_id,
            person_id=person_id,
            fps=fps,
            units=units,
            coord=coord,
            smoothed=smoothed,
        )
    except ImportError:
        fail("usd-core package is required. Install with: uv sync --group usd")

    click.echo(f"Wrote {output}", err=True)
