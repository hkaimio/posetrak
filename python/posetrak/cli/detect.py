# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""detect.py — CLI commands for running and listing detection runs.

``detect run`` drives three kinds of run, chosen with ``--type``: person pose
detection (the default), coded-marker (ArUco) detection, and reflective-dot
detection. A marker run is stored as one ``detection_runs`` row with
``detector_type='aruco'`` whether or not it also carries dots.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import click
from click.core import ParameterSource

from posetrak.cli._output import fail, print_jsonl, print_record, print_table
from posetrak.db.db import open_session, resolve_id_prefix
from posetrak.db.manage_capture_object import list_capture_objects
from posetrak.detection.backends_rtmdet import YOLOXDetector
from posetrak.detection.pipeline import DetectionPipeline
from posetrak.detection.kp_candidates import CandidateOptions
from posetrak.detection.pose_model_choice import POSE_MODELS, create_estimator, resolve_pose_model


# ---------------------------------------------------------------------------
# Group
# ---------------------------------------------------------------------------


@click.group("detect")
def detect_group() -> None:
    """Run and manage person-detection pipeline runs."""


# ---------------------------------------------------------------------------
# detect run
# ---------------------------------------------------------------------------


# Options that only make sense for one kind of run. ``detect run`` rejects them for the others
# rather than ignoring them silently. --trial is shared by pose and marker runs, so it is not
# in either tuple.
_POSE_OPTIONS = ("detector", "pose_model", "conf", "segmentation", "from_run", "refine_hands", "accept_licences",
                 "decode", "candidates", "mask_gate_margin")
_MARKER_OPTIONS = ("object_ref", "frame_step", "min_marker_perimeter_rate", "parallel", "max_workers")
_CODED_OPTIONS = ("marker_ids", "dictionary")
_DOT_OPTIONS = (
    "dot_threshold", "dot_threshold_by_camera", "dot_background_mode", "dot_bg_subtract",
    "dot_blacklist_frac", "dot_blacklist_frac_by_camera", "dot_blacklist_radius_px",
    "dot_max_saturation", "dot_max_saturation_by_camera", "dot_bg_sample_count",
    "dot_mask_segmentation", "dot_mask_margin_px", "dot_min_area", "dot_min_area_by_camera",
)


def _camera_labels(session, run_id: str) -> dict[str, str]:
    """capture_videos.id -> camera label, for the capture of a detection run."""
    return {r["id"]: r["label"] for r in session.execute(
        "SELECT cv.id, ci.label FROM capture_videos cv JOIN camera_instances ci ON ci.id = cv.camera_instance_id "
        "JOIN detection_runs dr ON dr.shot_id = cv.shot_id WHERE dr.id = ?", (run_id,))}


# The dot detector's settings, shared by ``detect run`` and ``detect check``.
_DOT_SETTING_OPTIONS = (
    click.option("--dot-threshold", type=int, default=235, show_default=True,
                  help="Brightness threshold: raw pixel value, or the background residual with "
                       "--dot-bg-subtract (use a much lower value then)."),
    click.option("--dot-min-area", type=click.FloatRange(min=0.0), default=4.0, show_default=True,
                  help="Smallest blob, as contour area in pixels, that is accepted. A blob of one or two "
                       "pixels has no area and is never accepted."),
    click.option("--dot-min-area-by-camera", multiple=True, metavar="LABEL=AREA",
                  help="Per-camera --dot-min-area; a camera may render a small dot as only a few pixels."),
    click.option("--dot-threshold-by-camera", multiple=True, metavar="LABEL=THRESHOLD",
                  help="Per-camera --dot-threshold; cameras differ in the peak brightness of a real marker."),
    click.option("--dot-background-mode", type=click.Choice(["subtract", "blacklist"]), default="subtract",
                  show_default=True,
                  help="subtract: threshold the background-subtracted residual. blacklist: threshold raw "
                       "brightness and use the background only to veto spots that are bright with no "
                       "subject present (avoids fusing a marker into the subject's own limb)."),
    click.option("--dot-bg-subtract", is_flag=True, default=False,
                  help="Build a per-camera background model for 'subtract' mode ('blacklist' always builds one)."),
    click.option("--dot-blacklist-frac", type=float, default=0.7, show_default=True,
                  help="Glare veto looseness in 'blacklist' mode; higher vetoes fewer real markers."),
    click.option("--dot-blacklist-frac-by-camera", multiple=True, metavar="LABEL=FRAC",
                  help="Per-camera --dot-blacklist-frac."),
    click.option("--dot-blacklist-radius-px", type=int, default=6, show_default=True,
                  help="Radius of the glare veto in 'blacklist' mode."),
    click.option("--dot-max-saturation", type=float, default=255.0, show_default=True,
                  help="Reject a candidate whose mean HSV saturation exceeds this (skin is chromatic, "
                       "dots are near-neutral); 255 turns the filter off."),
    click.option("--dot-max-saturation-by-camera", multiple=True, metavar="LABEL=MAXSAT",
                  help="Per-camera --dot-max-saturation; some cameras render a marker colour-tinted."),
    click.option("--dot-bg-sample-count", type=int, default=40, show_default=True,
                  help="Frames sampled to build each camera's background model."),
    click.option("--dot-mask-segmentation", default=None,
                  help="Seg quality run ID (prefix accepted): build the dot background only from samples in which "
                       "no segmented subject covers the pixel, so that a subject standing still keeps their markers."),
    click.option("--dot-mask-margin", "dot_mask_margin_px", type=click.FloatRange(min=0.0), default=40.0,
                  show_default=True, help="With --dot-mask-segmentation: grow the masks by this many pixels."),
)

# option name -> MarkerDetectionPipeline argument, where they differ
_DOT_ARGUMENTS = {"dot_mask_segmentation": "dot_mask_seg_run"}


def _dot_settings(command):
    for option in reversed(_DOT_SETTING_OPTIONS):
        command = option(command)
    return command


def _dot_arguments(session, options: dict) -> dict:
    """``MarkerDetectionPipeline`` arguments for the values of the dot setting options."""
    out = {_DOT_ARGUMENTS.get(name, name): value for name, value in options.items()}
    for name, kind in (("dot_threshold_by_camera", int), ("dot_blacklist_frac_by_camera", float),
                       ("dot_max_saturation_by_camera", float), ("dot_min_area_by_camera", float)):
        if name in out:
            out[name] = _per_camera(session, out[name], "--" + name.replace("_", "-"), kind)
    if out.get("dot_mask_seg_run"):
        out["dot_mask_seg_run"] = resolve_id_prefix(session, "seg_quality_runs", out["dot_mask_seg_run"])
    return out


@detect_group.command("run")
@click.option("--capture", required=True, help="Capture ID (prefix accepted).")
@click.option("--sync", required=True, help="Sync config ID (prefix accepted).")
@click.option("--start", type=float, default=None,
              help="Start time in seconds (global). Defaults to --trial's own start.")
@click.option("--end", type=float, default=None,
              help="End time in seconds (global). Defaults to --trial's own end.")
@click.option(
    "--type", "run_type", type=click.Choice(["pose", "aruco", "dots"]), default="pose", show_default=True,
    help="pose: person detection and pose estimation. aruco: coded markers, optionally with "
         "reflective dots on the cameras named by --dots-camera. dots: reflective dots only.",
)
@click.option("--detector", default="yolox-x", show_default=True, help="Person detector model (--type pose).")
@click.option("--pose-model", type=click.Choice(POSE_MODELS), default=POSE_MODELS[0], show_default=True,
              help="Pose estimation model (--type pose). The SOMA-77 weights are downloaded on first use "
                   "after you accept their licences; without them the run uses rtmpose-l-133kp and says why.")
@click.option("--conf", default=0.3, show_default=True, type=float,
              help="Person detector confidence threshold (--type pose).")
@click.option("--object", "object_ref", default=None,
              help="Bind a marker run to this capture object (name or ID prefix). Without it the "
                   "run is not bound to any object (--type aruco then needs --marker-ids).")
@click.option("--trial", default=None,
              help="Trial ID (prefix accepted) to record on the run. Also supplies --start/--end's "
                   "default when they are omitted.")
@click.option("--segmentation", default=None,
              help="Seg quality run ID (prefix accepted) to source person bboxes from instead of "
                   "running the YOLO detector (--type pose only). Masks give tighter crops and the "
                   "run is finalised automatically (segmentation labels are already stable "
                   "per-person identities, unlike YOLO tracks). See "
                   "docs/roadmap/features/segmentation-reuse/segmentation-reuse-design.md.")
@click.option("--from-run", "from_run", default=None,
              help="Detection run ID (prefix accepted) whose person boxes and track ids are reused instead of "
                   "running the YOLO detector (--type pose only): a new pose model on boxes already found. "
                   "The source run's track assignments are copied and the run finalised.")
@click.option("--mask-gate-margin", "mask_gate_margin", type=click.FloatRange(min=0.0), default=40.0, show_default=True,
              help="With --segmentation and SOMA-77: the pose model's heatmaps are multiplied with the person's mask grown "
                   "by this many pixels, so a maximum on another person is not a candidate. 0 turns the gate off.")
@click.option("--refine-hands/--no-refine-hands", default=None,
              help="Re-detect each tracked wrist's hand in a tight crop on the frame already decoded and add "
                   "refined finger keypoints, for every pose model that names a wrist and an elbow. "
                   "Default: on for SOMA-77 runs and for COCO-133 runs with --segmentation, off otherwise.")
@click.option("--candidates", "candidates", is_flag=True, default=False,
              help="Also store up to six heatmap maxima per keypoint, linked into tracklets, so that a tracking run "
                   "can choose among them (SOMA-77 runs only; about four times the keypoint data of the run; see "
                   "docs/roadmap/features/keypoint-candidates/keypoint-candidates-design.md).")
@click.option("--accept-licences", "accept_licences", is_flag=True, default=False,
              help="Accept the NVIDIA Open Model License and the DINOv3 License for the SOMA-77 weights without "
                   "being asked (their texts are still named). Needed to download the weights without a terminal.")
@click.option("--decode", type=click.Choice(["thread", "process"]), default=None,
              help="Decode the camera videos on threads or in child processes (default: the pipeline's choice).")
@click.option("--marker-ids", default=None,
              help="Comma-separated ids of every coded marker the scene may show, for an aruco run "
                   "that is not bound to an object. Fixes the corner-slot layout of the run: an id "
                   "left out is dropped for the whole run.")
@click.option("--dictionary", default="DICT_4X4_50", show_default=True,
              help="ArUco dictionary for an unbound aruco run. A bound run takes it from the marker body.")
@click.option("--min-marker-perimeter-rate", type=float, default=None,
              help="Smallest marker perimeter, as a fraction of the image, that is still detected.")
@click.option("--frame-step", type=int, default=1, show_default=True, help="Process every Nth frame.")
@click.option("--dots-camera", "dots_camera", multiple=True,
              help="Camera label to run reflective-dot detection on; repeat for several. Required "
                   "for --type dots. Only cameras with a ring light or reflective markers in view "
                   "are worth naming.")
@_dot_settings
@click.option("--parallel", is_flag=True, default=False,
              help="Marker runs: process cameras concurrently, one process each. No cancellation "
                   "and per-camera rather than per-frame progress. Not used on a time map, where "
                   "dot-only runs always detect several cameras at a time.")
@click.option("--max-workers", type=int, default=None, help="With --parallel: worker process cap.")
@click.pass_context
def cmd_run(
    ctx: click.Context,
    capture: str,
    sync: str,
    start: float | None,
    end: float | None,
    run_type: str,
    detector: str,
    pose_model: str,
    conf: float,
    object_ref: str | None,
    trial: str | None,
    segmentation: str | None,
    from_run: str | None,
    refine_hands: bool | None,
    candidates: bool,
    mask_gate_margin: float,
    accept_licences: bool,
    decode: str | None,
    marker_ids: str | None,
    dictionary: str,
    min_marker_perimeter_rate: float | None,
    frame_step: int,
    dots_camera: tuple[str, ...],
    parallel: bool,
    max_workers: int | None,
    **dot_options,
) -> None:
    """Run detection for a capture time range.

    Results are written to the session DB.  The detection run ID is printed
    to stdout on completion.

    Person pose detection (default):

        posetrak -s session.db detect run --capture <id> --sync <id> \\
            --start 12 --end 105

    Coded markers of a capture object, plus reflective dots on two cameras:

        posetrak -s session.db detect run --type aruco --object sword \\
            --capture <id> --sync <id> --start 34 --end 100 \\
            --dots-camera gopro13_01 --dots-camera gopro13_02

    Reflective dots only, bound to no object (props and persons wearing dots):

        posetrak -s session.db detect run --type dots --capture <id> --sync <id> \\
            --start 34 --end 100 --dots-camera gopro13_01 --dot-background-mode blacklist

    Person pose sourced from an existing Cutie segmentation instead of YOLO, tied to a trial
    (--start/--end default to the trial's own range):

        posetrak -s session.db detect run --trial <id> --segmentation <seg_run_id> \\
            --capture <id> --sync <id>
    """
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'detect run'.")

    try:
        session = open_session(Path(session_path))
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))

    try:
        capture_id = resolve_id_prefix(session, "captures", capture)
        sync_id = resolve_id_prefix(session, "sync_configs", sync)
        trial_id = resolve_id_prefix(session, "trials", trial) if trial else None
    except ValueError as exc:
        fail(str(exc))

    if trial_id is not None:
        trial_row = session.execute(
            "SELECT time_start_s, time_end_s FROM trials WHERE id = ?", (trial_id,)
        ).fetchone()
        if start is None:
            start = trial_row["time_start_s"]
        if end is None:
            end = trial_row["time_end_s"]
    if start is None or end is None:
        fail("--start/--end are required unless --trial supplies them.")

    flags = {p.name: p.opts[0] for p in ctx.command.params}

    def reject(names: tuple[str, ...], reason: str) -> None:
        given = [
            flags[n] for n in names
            if ctx.get_parameter_source(n) in (ParameterSource.COMMANDLINE, ParameterSource.ENVIRONMENT)
        ]
        if given:
            fail(f"{', '.join(given)}: {reason}")

    if run_type == "pose":
        reject(_MARKER_OPTIONS + _CODED_OPTIONS + _DOT_OPTIONS + ("dots_camera",),
               "only for --type aruco or dots.")
        if segmentation is not None and from_run is not None:
            fail("--segmentation and --from-run are alternative box sources; give one.")
        if segmentation is not None:
            reject(("detector", "conf"), "not used when --segmentation sources bboxes instead of YOLO.")
        if from_run is not None:
            reject(("detector", "conf"), "not used when --from-run reuses the boxes of a run.")
        _run_pose_detection(
            session, capture_id, sync_id, start, end, detector, pose_model, conf,
            trial_id=trial_id, segmentation=segmentation, from_run=from_run, refine_hands=refine_hands,
            accept_licences=accept_licences, decode=decode, candidates=candidates,
            mask_gate_margin=mask_gate_margin,
        )
        return

    reject(_POSE_OPTIONS, "only for --type pose.")
    if run_type == "dots":
        reject(_CODED_OPTIONS, "only for --type aruco.")
    elif object_ref is not None:
        reject(_CODED_OPTIONS, "taken from the marker body when --object is given.")
    if not dots_camera:
        if run_type == "dots":
            fail("--type dots needs at least one --dots-camera.")
        reject(_DOT_OPTIONS, "only used with --dots-camera.")

    try:
        object_id = _resolve_capture_object(session, capture_id, object_ref) if object_ref else None
        ids = [m.strip() for m in marker_ids.split(",") if m.strip()] if marker_ids else []
        if run_type == "aruco" and object_id is None and not ids:
            raise ValueError("--type aruco needs --object, or --marker-ids for a run bound to no object.")
        dot_cameras = {_camera_id(session, label, "--dots-camera") for label in dots_camera}
        settings = dict(
            min_marker_perimeter_rate=min_marker_perimeter_rate,
            frame_step=frame_step,
            trial_id=trial_id,
            detect_dots_for_cameras=dot_cameras,
            detect_coded=run_type == "aruco",
            **_dot_arguments(session, dot_options),
        )
        from posetrak.detection.marker_pipeline import MarkerDetectionPipeline, load_pipeline_for_capture_object

        if object_id is not None:
            pipeline = load_pipeline_for_capture_object(
                session, object_id, sync_id, start, end, **settings,
            )
        else:
            pipeline = MarkerDetectionPipeline(
                session, shot_id=capture_id, sync_config_id=sync_id, time_start_s=start, time_end_s=end,
                marker_ids=ids, dictionary=dictionary, **settings,
            )
        missing = dot_cameras - {c.camera_instance_id for c in pipeline.cameras}
        if missing:
            raise ValueError(
                f"--dots-camera: no video in this capture and time range for {sorted(m[:8] for m in missing)}."
            )
    except ValueError as exc:
        fail(str(exc))

    click.echo(f"Capture:     {capture_id}", err=True)
    click.echo(f"Sync config: {sync_id}", err=True)
    click.echo(f"Time range:  {start:.2f} – {end:.2f} s", err=True)
    click.echo(f"Run type:    {run_type}" + (f"  (object {object_ref})" if object_ref else ""), err=True)
    click.echo(f"Cameras:     {[c.label or c.camera_instance_id[:8] for c in pipeline.cameras]}", err=True)
    click.echo("", err=True)

    def on_progress(done: int, total: int, cam_label: str) -> None:
        click.echo(f"\r  {cam_label}  {done}/{total} frames", nl=False, err=True)

    def on_camera_done(n_done: int, n_total: int) -> None:
        click.echo(f"\nCamera {n_done}/{n_total} done", err=True)

    def on_prepare(cam_label: str, text: str) -> None:
        click.echo(f"  {cam_label}  {text}", err=True)

    if parallel:
        result = pipeline.run_parallel(max_workers=max_workers, on_camera_done=on_camera_done,
                                       on_prepare=on_prepare)
    else:
        result = pipeline.run(on_progress=on_progress, on_camera_done=on_camera_done, on_prepare=on_prepare)
    click.echo("", err=True)

    click.echo(result.detection_run_id)
    if result.status != "complete":
        fail(f"Detection run {result.detection_run_id} ended with status '{result.status}'.")


# ---------------------------------------------------------------------------
# detect check
# ---------------------------------------------------------------------------


@detect_group.command("check")
@click.option("--capture", help="Capture ID (prefix accepted). Defaults to --compare-run's.")
@click.option("--sync", help="Sync config ID (prefix accepted). Defaults to --compare-run's.")
@click.option("--camera", "cameras", multiple=True, required=True, help="Camera label; repeat for several.")
@click.option("--time", "times", multiple=True, required=True, type=float,
              help="Time in seconds (global) of the frame to check; repeat for several.")
@click.option("--start", type=float, help="Start of the range the background is built from, as a run's.")
@click.option("--end", type=float, help="End of that range.")
@click.option("--trial", help="Trial whose range is the default of --start/--end.")
@click.option("--point", metavar="X,Y",
              help="Say why there is or is not a candidate within 10 px of this pixel, and which single "
                   "setting would let the dot pass. One camera and one time.")
@click.option("--compare-run",
              help="A dot detection run: its settings, range, capture and sync are the defaults here, and "
                   "its labelled dots (review decisions) that the settings keep and lose are counted.")
@click.option("--dot-veto-unchanged/--dot-veto-any-bright", default=None,
              help="'blacklist' mode vetoes only where the bright background is still bright in the frame "
                   "(default), or on any bright background pixel, as runs recorded without the setting did.")
@_dot_settings
@click.pass_context
def cmd_check(
    ctx: click.Context, capture: str | None, sync: str | None, cameras: tuple[str, ...],
    times: tuple[float, ...], start: float | None, end: float | None, trial: str | None, point: str | None,
    compare_run: str | None, dot_veto_unchanged: bool | None, **dot_options,
) -> None:
    """Try dot detection settings on single frames, without storing anything.

    Prints the candidates of each frame and every blob above the threshold that was rejected, with
    the test it failed. Settings are those of ``detect run``; with --compare-run the run's recorded
    settings apply unless given here. Backgrounds are built once and kept in a directory beside the
    session.
    """
    from dataclasses import fields, replace

    from posetrak.detection import dot_check
    from posetrak.detection.marker_pipeline import DotDetectionConfig, MarkerDetectionPipeline

    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'detect check'.")
    json_mode = bool(ctx.obj.get("json_mode"))
    if point is not None:
        try:
            point_xy = tuple(float(v) for v in point.split(","))
            assert len(point_xy) == 2
        except (ValueError, AssertionError):
            fail(f"--point: expected X,Y, got {point!r}")
        if len(cameras) != 1 or len(times) != 1:
            fail("--point needs exactly one --camera and one --time.")

    try:
        session = open_session(Path(session_path))
        labels = None
        if compare_run is not None:
            run_id = resolve_id_prefix(session, "detection_runs", compare_run)
            labels = dot_check.RunLabels(session, run_id)
            run = session.execute("SELECT * FROM detection_runs WHERE id = ?", (run_id,)).fetchone()
            capture, sync = capture or run["shot_id"], sync or run["sync_config_id"]
            start = run["time_start_s"] if start is None else start
            end = run["time_end_s"] if end is None else end
        if capture is None or sync is None:
            fail("--capture and --sync are required without --compare-run.")
        capture_id = resolve_id_prefix(session, "captures", capture)
        sync_id = resolve_id_prefix(session, "sync_configs", sync)
        if trial is not None:
            row = session.execute("SELECT time_start_s, time_end_s FROM trials WHERE id = ?",
                                  (resolve_id_prefix(session, "trials", trial),)).fetchone()
            start = row["time_start_s"] if start is None else start
            end = row["time_end_s"] if end is None else end
        if start is None or end is None:
            fail("--start/--end are required unless --trial or --compare-run supplies them.")

        camera_ids = [_camera_id(session, label, "--camera") for label in cameras]
        config_changes = {}
        if labels is None:
            pipeline_arguments = _dot_arguments(session, dot_options)
        else:
            # The run's record, with what was given here on top. A setting given for all cameras
            # replaces the run's per-camera values of it too.
            given = _dot_arguments(session, {
                name: value for name, value in dot_options.items()
                if ctx.get_parameter_source(name) in (ParameterSource.COMMANDLINE, ParameterSource.ENVIRONMENT)})
            names = {f.name for f in fields(DotDetectionConfig)}
            for argument, value in given.items():
                name = argument.removeprefix("dot_")
                config_changes[name] = value
                if f"{name}_by_camera" in names:
                    config_changes.setdefault(f"{name}_by_camera", {})
            wanted = replace(labels.config, **config_changes)
            # only what the pipeline checks; the rest of the record is applied below
            pipeline_arguments = {"dot_mask_seg_run": wanted.mask_seg_run,
                                  "dot_background_mode": wanted.background_mode,
                                  "dot_bg_subtract": wanted.bg_subtract}
        pipeline = MarkerDetectionPipeline(
            session, shot_id=capture_id, sync_config_id=sync_id, time_start_s=start, time_end_s=end,
            detect_coded=False, detect_dots_for_cameras=set(camera_ids), **pipeline_arguments,
        )
        config = pipeline._dot_config()
        if labels is not None:
            config = replace(labels.config, **config_changes)
            if "mask_seg_run" in config_changes:
                config = replace(config, mask_revision=pipeline._dot_mask_revision)
        if dot_veto_unchanged is not None:
            config = replace(config, blacklist_unchanged=dot_veto_unchanged)
        by_id = {c.camera_instance_id: c for c in pipeline.cameras}
        for camera_id, label in zip(camera_ids, cameras):
            if camera_id not in by_id:
                raise ValueError(f"--camera {label}: no video in this capture and time range.")
        mask_run = config.mask_seg_run or (run["seg_quality_run_id"] if labels is not None else None)

        for camera_id, label in zip(camera_ids, cameras):
            video = dot_check.CheckVideo(session, pipeline, by_id[camera_id], config,
                                         dot_check.cache_dir(session_path))
            background = video.background()
            args = config.detect_args(camera_id)
            totals = {"kept": 0, "lost": 0, "added": 0, "added_on_mask": 0}
            for time_s in times:
                frame = video.frame_at(time_s)
                img = video.read(frame)
                where = {"camera": label, "time": time_s, "frame": frame}
                if point is not None:
                    result = {**where, **dot_check.explain(img, background, args, point_xy)}
                    if labels is not None:
                        result["run"] = labels.at_point(video, frame, img.shape[:2], point_xy, mask_run)
                    _print_point(result, args, json_mode)
                    continue
                accepted, rejected = dot_check.detect(img, background, args)
                _print_frame(where, accepted, rejected, json_mode)
                if labels is not None:
                    result = labels.compare(video, frame, img, background, args, accepted, mask_run)
                    for key in totals:
                        totals[key] += len(result[key]) if key == "lost" else result[key] or 0
                    if json_mode:
                        print_jsonl([{"kind": "compare", **where, **result}])
                    else:
                        for dot in result["lost"]:
                            click.echo(f"  lost {dot['slot']} at ({dot['x']:.0f}, {dot['y']:.0f}): {dot['reason']}")
            if labels is not None and point is None:
                if mask_run is None:
                    totals["added_on_mask"] = None
                if json_mode:
                    print_jsonl([{"kind": "compare_total", "camera": label, "frames": len(times), **totals}])
                else:
                    on = "" if mask_run is None else f", {totals['added_on_mask']} of them on the mask"
                    click.echo(f"{label}: {len(times)} frames, labelled dots kept {totals['kept']}, "
                               f"lost {totals['lost']}; candidates the run does not have {totals['added']}{on}")
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))


def _print_frame(where: dict, accepted, rejected, json_mode: bool) -> None:
    rows = [{"x": round(b.cx, 1), "y": round(b.cy, 1), "area": round(b.area, 1),
             "compactness": round(b.compactness, 2), "length": round(b.major_axis_px, 1),
             "width": round(b.minor_axis_px, 1), "rejected": "", "value": ""} for b in accepted]
    rows += [{"x": round(b.cx, 1), "y": round(b.cy, 1), "area": round(b.area, 1),
              "compactness": round(b.compactness, 2), "length": round(b.major_axis_px, 1),
              "width": round(b.minor_axis_px, 1), "rejected": b.reason, "value": round(b.value, 2)}
             for b in rejected]
    if json_mode:
        print_jsonl([{"kind": "blob", **where, **row} for row in rows])
        return
    reasons = Counter(b.reason for b in rejected)
    click.echo(f"{where['camera']} {where['time']:.3f} s, frame {where['frame']}: {len(accepted)} candidates; "
               f"rejected {len(rejected)}" + "".join(f", {k} {v}" for k, v in sorted(reasons.items())))
    print_table(rows, list(rows[0]) if rows else [], json_mode=False)


def _print_point(result: dict, args: dict, json_mode: bool) -> None:
    if json_mode:
        print_jsonl([{"kind": "point", **result}])
        return
    from posetrak.detection.dot_check import SCREEN_MIN_FRAMES

    blob = result["blob"]
    text = {
        "detected": "detected",
        "below_threshold": f"no pixel above the threshold {args['threshold']}",
        "too_small": "blob under the minimum area {min_area}",
        "too_large": "blob over the maximum area",
        "shape": "blob is neither a round dot nor a blur streak",
        "saturation": "blob is too saturated for --dot-max-saturation {max_saturation}",
        "background": "vetoed: the background is bright there (--dot-blacklist-frac {blacklist_frac})",
        "nothing": "bright pixels, but no blob near the point",
    }[result["reason"]].format(**args)
    click.echo(f"{result['camera']} frame {result['frame']}: {text}")
    click.echo(f"  peak {result['peak']}, surroundings {result['around']}")
    if blob:
        click.echo("  blob: " + ", ".join(f"{k} {v:.2f}" for k, v in blob.items()))
    if result["reason"] != "detected":
        for change in result["passes"]:
            click.echo("  would be detected with " + " and ".join(
                "the veto only on unchanged background (--dot-veto-unchanged)" if k == "blacklist_unchanged"
                else f"--dot-{k.replace('_', '-')} {v:g}" for k, v in change.items()))
        if not result["passes"]:
            click.echo("  no setting tried lets it pass")
    if "run" in result:
        found = result["run"]
        if found is None:
            click.echo("  the run has no candidate here")
        else:
            screened = [f"under {SCREEN_MIN_FRAMES} frames" if found["too_short"] else "",
                        "off the mask" if found["on_mask"] is False else ""]
            click.echo(f"  the run has it: tracklet {found['tracklet']}, {found['tracklet_frames']} frames, "
                       f"decision {found['slot'] or 'none'}"
                       + "".join(f"; {s}: proposals leave it out" for s in screened if s))


def _licence_prompt(assume_yes: bool):
    """The callback that shows the licence texts of the SOMA-77 weights and asks for acceptance."""

    def accept(texts) -> bool:
        for licence, text in texts:
            click.echo(f"\n=== {licence.name}  ({licence.url}) ===", err=True)
            if assume_yes:
                click.echo("(text not repeated: --accept-licences)", err=True)
            else:
                click.echo_via_pager(text)
        if assume_yes:
            return True
        if not sys.stdin.isatty():
            click.echo("Not a terminal: pass --accept-licences to accept the licences above.", err=True)
            return False
        return click.confirm("Accept both licences and download the SOMA-77 weights (about 3.4 GB)?", err=True)

    return accept


def _run_pose_detection(
    session, capture_id: str, sync_id: str, start: float, end: float,
    detector: str, pose_model: str, conf: float,
    trial_id: str | None, segmentation: str | None, from_run: str | None, refine_hands: bool | None,
    accept_licences: bool, decode: str | None, candidates: bool = False, mask_gate_margin: float = 40.0,
) -> None:
    """Run person detection and pose estimation; print the run ID to stdout."""
    click.echo(f"Capture:     {capture_id}", err=True)
    click.echo(f"Sync config: {sync_id}", err=True)
    click.echo(f"Time range:  {start:.2f} – {end:.2f} s", err=True)

    model, reason = resolve_pose_model(
        pose_model, accept=_licence_prompt(accept_licences),
        progress=lambda message: click.echo(message, err=True),
    )
    click.echo(f"Pose model:  {model}", err=True)
    if reason:
        click.echo(f"             not {pose_model}: {reason}", err=True)

    persons_ordered = source_run_id = None
    try:
        if segmentation is not None:
            from posetrak.db.manage_person import person_detection_refusal, persons_ordered_for_seg_run
            from posetrak.detection.box_sources import MaskBoxSource

            seg_run_id = resolve_id_prefix(session, "seg_quality_runs", segmentation)
            if refusal := person_detection_refusal(session, seg_run_id):
                raise ValueError(f"Segmentation {seg_run_id} cannot be used to detect persons: {refusal}.")
            persons_ordered = persons_ordered_for_seg_run(session, seg_run_id)
            box_source = MaskBoxSource(session, seg_run_id, persons_ordered, gate_margin_px=mask_gate_margin)
            click.echo(f"Bbox source: segmentation {seg_run_id} revision {box_source.revision}", err=True)
        elif from_run is not None:
            from posetrak.detection.box_sources import RunBoxSource

            source_run_id = resolve_id_prefix(session, "detection_runs", from_run)
            box_source = RunBoxSource(session, source_run_id)
            click.echo(f"Bbox source: detection run {source_run_id}", err=True)
        else:
            from posetrak.detection.box_sources import YoloxBoxSource

            box_source = YoloxBoxSource(YOLOXDetector(model_name=detector, device=None, conf=conf))
            click.echo(f"Detector:    {detector}  (conf={conf})", err=True)
    except ValueError as exc:
        fail(str(exc))
    click.echo("", err=True)

    try:
        estimator = create_estimator(model, device=None, candidates=CandidateOptions() if candidates else None)
    except ValueError as exc:
        fail(str(exc))
    if refine_hands is None:
        # The default skeletons track no SOMA-77 finger keypoints, so SOMA-77 runs need the pass for any
        # finger pose (docs/roadmap/features/hand-detection-refinement/hand-refinement-without-segmentation-design.md).
        refine_hands = segmentation is not None or "soma" in model
    hand_pass = None
    if refine_hands:
        from posetrak.detection.hand_refinement import HandPass

        if HandPass.supports(model):
            hand_pass = HandPass(pose_model=model)
        else:
            click.echo(f"Hand refinement skipped: {model} names no wrist and elbow.", err=True)

    def on_progress(done: int, total: int, cam_id: str) -> None:
        click.echo(f"\r  {cam_id}  {done}/{total} frames", nl=False, err=True)

    try:
        pipeline = DetectionPipeline(
            session=session,
            shot_id=capture_id,
            sync_config_id=sync_id,
            time_start_s=start,
            time_end_s=end,
            box_source=box_source,
            estimator=estimator,
            hand_pass=hand_pass,
            decode_mode=decode,
            trial_id=trial_id,
        )
    except ValueError as exc:  # e.g. a segmentation numbered otherwise than the timing's frames
        fail(str(exc))
    if not pipeline.cameras:
        fail("No cameras with sync data for this time range.")

    result = pipeline.run(
        on_progress=on_progress, on_prepare=lambda cam, text: click.echo(f"  {cam}  {text}", err=True))
    click.echo("", err=True)  # newline after progress
    if summary := result.mask_coverage_summary():
        click.echo(summary, err=True)

    if result.status == "complete":
        from app.pose.finalise import (
            NO_PERSON_IN_MASKS, auto_assign_and_finalise, conf_scale_for_model, finalise_from_source_run,
        )

        scale = conf_scale_for_model(model)
        if persons_ordered is not None:
            # A segmentation label is already a stable identity, so no stitching decision is left to make.
            if not auto_assign_and_finalise(
                session=session, detection_run_id=result.detection_run_id, shot_id=capture_id,
                sync_config_id=sync_id, persons_ordered=persons_ordered, pose_model=model, confidence_scale=scale,
            ):
                click.echo(NO_PERSON_IN_MASKS, err=True)
        elif source_run_id is not None:
            finalised = finalise_from_source_run(session, result.detection_run_id, source_run_id, model,
                                                 confidence_scale=scale)
            if not finalised:
                click.echo("The source run has no track assignments; the run is not finalised.", err=True)
            else:
                for line in finalised.two_box_lines(_camera_labels(session, result.detection_run_id)):
                    click.echo(line, err=True)

    # Print the run ID to stdout (bare, machine-readable)
    click.echo(result.detection_run_id)
    if result.status != "complete":
        fail(f"Detection run {result.detection_run_id} ended with status '{result.status}'.")


@detect_group.command("import-2d")
@click.option("--capture", required=True, help="Capture ID (prefix accepted).")
@click.option("--sync", required=True, help="Sync config ID (prefix accepted).")
@click.option("--trial", default=None, help="Trial ID (prefix accepted) to record on the run.")
@click.option("--object", "object_ref", default=None,
              help="Bind the run to this capture object (name or ID prefix), so that "
                   "`sequence finalise-object` can make its sequence.")
@click.option(
    "--camera", "tracks", nargs=2, multiple=True, required=True, metavar="LABEL CSV",
    type=(str, click.Path(exists=True, dir_okay=False, path_type=Path)),
    help="A track file for the camera with this label. Repeat for several cameras, and for "
         "several tracks of one camera.",
)
@click.option("--source", default="external", show_default=True,
              help="The tool the tracks come from, recorded on the run (e.g. blender).")
@click.pass_context
def cmd_import_2d(
    ctx: click.Context,
    capture: str,
    sync: str,
    trial: str | None,
    object_ref: str | None,
    tracks: tuple[tuple[str, Path], ...],
    source: str,
) -> None:
    """Import 2D point tracks made in another tool as a detection run.

    Each CSV file is one track of one camera, with a header row and the columns
    video_frame, pixel_x and pixel_y (raw image pixels, origin top left): the
    output of python/tools/blender/blender_export_2d_tracks.py imports as it is.
    The points become anonymous dot candidates, so the run works wherever a dots
    run does. The run ID is printed to stdout.

    Example:

        posetrak -s session.db detect import-2d --capture <id> --sync <id> \
            --object ball --source blender \
            --camera gopro13_01 ball-gopro13_01.csv --camera gopro13_01 ball-gopro13_01-b.csv
    """
    from posetrak.detection.external_import import import_external_2d

    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'detect import-2d'.")
    try:
        session = open_session(Path(session_path))
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))
    try:
        capture_id = resolve_id_prefix(session, "captures", capture)
        sync_id = resolve_id_prefix(session, "sync_configs", sync)
        trial_id = resolve_id_prefix(session, "trials", trial) if trial else None
        object_id = _resolve_capture_object(session, capture_id, object_ref) if object_ref else None
        result = import_external_2d(
            session, capture_id, sync_id, list(tracks),
            trial_id=trial_id, capture_object_id=object_id, source=source,
        )
    except ValueError as exc:
        fail(str(exc))

    for label, n in sorted(result.rows_by_camera.items()):
        click.echo(f"  {label}: {n} frames", err=True)
    if result.skipped_no_timestamp:
        click.echo(f"Skipped {result.skipped_no_timestamp} points on frames without a sync timestamp.", err=True)
    click.echo(result.detection_run_id)


# ---------------------------------------------------------------------------
# detect assign
# ---------------------------------------------------------------------------


@detect_group.command("assign")
@click.argument("run_id")
@click.option("--persons", type=click.IntRange(min=1), default=None,
              help="Number of persons in the run. Default: the number of --subjects, else the number of persons "
                   "seen together for a fifth of the time.")
@click.option("--subjects", default=None, metavar="NAME[,NAME...]",
              help="Names of the capture's persons, given in order of first appearance to the persons no existing "
                   "assignment row names.")
@click.option("--fill-only", "fill_only", is_flag=True, default=False,
              help="The run already has assignment rows (from the stitcher): keep every one of them and assign only "
                   "the boxes they do not cover. The rows also name the persons: one row per person is enough.")
@click.option("--replace", "replace", is_flag=True, default=False,
              help="The run already has assignment rows: read them as seeds that name the persons, then replace "
                   "all of them.")
@click.option("--finalise", "do_finalise", is_flag=True, default=False,
              help="Also build the person sequences, as saving the assignments in the stitcher does.")
@click.option("--dry-run", is_flag=True, default=False, help="Print the report; write nothing.")
@click.option("--report", "report_path", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Where to write the report for the stitcher (default: next to the session database).")
@click.pass_context
def cmd_assign(ctx: click.Context, run_id: str, persons: int | None, subjects: str | None, fill_only: bool,
               replace: bool, do_finalise: bool, dry_run: bool, report_path: Path | None) -> None:
    """Assign the track fragments of a detection run to persons from the cameras' geometry.

    The boxes' trunk keypoints are matched across the calibrated cameras into 3D persons that are followed in
    time, and every box takes the person it projects to. The step writes the same assignment rows as the
    stitcher, and prints a report: the cameras' agreement (a bad calibration shows there), and the stretches to
    check, where persons are in contact or the person was carried over a gap by weak cues. The report is also
    written as JSON, next to the session database, for the stitcher. Where persons touch, segmentation is the
    better source of identity.

    A run that already has assignment rows is left alone unless --fill-only or --replace says what may happen
    to them.
    """
    from posetrak.detection.assign_run import (
        AssignError, assign_run, format_report, report_path as default_report_path, save_report, write_assignment,
    )

    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'detect assign'.")
    if fill_only and replace:
        fail("--fill-only and --replace exclude each other.")
    try:
        session = open_session(Path(session_path))
        full_id = resolve_id_prefix(session, "detection_runs", run_id)
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))
    names = [n.strip() for n in subjects.split(",") if n.strip()] if subjects else None
    if names and persons is not None and persons < len(names):
        fail(f"--persons {persons} is fewer than the {len(names)} --subjects.")
    existing = "fill" if fill_only else "replace" if replace else "refuse"
    try:
        result = assign_run(session, full_id, persons=persons, subjects=names, existing=existing)
    except AssignError as exc:
        fail(str(exc))
    labels = _camera_labels(session, full_id)
    click.echo(format_report(result, labels))
    if dry_run:
        return
    write_assignment(session, full_id, result, existing)
    out = report_path or default_report_path(session_path, full_id)
    save_report(result, out)
    click.echo(f"Wrote {len(result.rows)} assignment rows and the report {out}.", err=True)
    if do_finalise:
        from app.pose.finalise import TrackAssignment, conf_scale_for_model, finalise_to_db

        run = session.execute("SELECT shot_id, sync_config_id, pose_model FROM detection_runs WHERE id = ?",
                              (full_id,)).fetchone()
        rows = [*result.kept, *result.rows]
        try:
            finalised = finalise_to_db(
                session=session, detection_run_id=full_id, shot_id=run["shot_id"],
                sync_config_id=run["sync_config_id"],
                assignments=[TrackAssignment(r.svid, r.tid, r.person, r.first, r.last) for r in rows],
                pose_model=run["pose_model"], confidence_scale=conf_scale_for_model(run["pose_model"]))
        except RuntimeError as exc:
            fail(str(exc))
        for line in finalised.two_box_lines(labels):
            click.echo(line, err=True)
        click.echo("Built the person sequences.", err=True)


# ---------------------------------------------------------------------------
# detect stale
# ---------------------------------------------------------------------------


@detect_group.command("stale")
@click.argument("run_id")
@click.option("--tolerance", type=float, default=1.0, show_default=True,
              help="Largest box-edge movement, in pixels of the pose model's input, that does not make a frame stale.")
@click.option("--refresh", is_flag=True, default=False,
              help="Create a new detection run: unchanged frames copied from RUN_ID, stale frames run again "
                   "on the current masks. RUN_ID itself is left as it is.")
@click.pass_context
def cmd_stale(ctx: click.Context, run_id: str, tolerance: float, refresh: bool) -> None:
    """List the frames of a mask-sourced detection run whose boxes changed after the masks were edited.

    Compares the person boxes the run used with those of the newest saved mask revision. With --refresh
    the new run's id is printed to stdout.
    """
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'detect stale'.")
    from posetrak.detection.stale import refresh_run, stale_frames

    try:
        session = open_session(Path(session_path))
        full_id = resolve_id_prefix(session, "detection_runs", run_id)
        stale = stale_frames(session, full_id, tolerance=tolerance)
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))
    for s in stale:
        click.echo(f"{s.shot_video_id}\t{s.video_frame}\tlabels {','.join(map(str, s.labels))}", err=True)
    click.echo(f"{len(stale)} stale frames.", err=True)
    if not refresh:
        return
    if not stale:
        fail("Nothing to refresh.")
    try:
        new_id = refresh_run(
            session, full_id, stale,
            on_progress=lambda done, total, cam: click.echo(f"\r  {cam}  {done}/{total} frames", nl=False, err=True))
    except ValueError as exc:
        fail(str(exc))
    click.echo("", err=True)
    run = session.execute("SELECT shot_id, sync_config_id, pose_model FROM detection_runs WHERE id = ?", (new_id,)).fetchone()
    from posetrak.db.manage_person import persons_ordered_for_seg_run

    seg_id = session.execute("SELECT seg_quality_run_id FROM detection_runs WHERE id = ?", (new_id,)).fetchone()[0]
    if session.execute("SELECT 1 FROM detection_track_assignments WHERE detection_run_id = ? LIMIT 1", (full_id,)).fetchone():
        from app.pose.finalise import NO_PERSON_IN_MASKS, auto_assign_and_finalise, conf_scale_for_model

        if not auto_assign_and_finalise(
                session=session, detection_run_id=new_id, shot_id=run["shot_id"], sync_config_id=run["sync_config_id"],
                persons_ordered=persons_ordered_for_seg_run(session, seg_id), pose_model=run["pose_model"],
                confidence_scale=conf_scale_for_model(run["pose_model"])):
            click.echo(NO_PERSON_IN_MASKS, err=True)
    click.echo(new_id)


# ---------------------------------------------------------------------------
# detect list
# ---------------------------------------------------------------------------


@detect_group.command("list")
@click.option("--capture", default=None, help="Filter by capture ID (prefix accepted).")
@click.option("--json", "output_json", is_flag=True, default=False, help="Output as JSONL.")
@click.pass_context
def cmd_list(ctx: click.Context, capture: str | None, output_json: bool) -> None:
    """List detection runs in the session."""
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'detect list'.")

    try:
        session = open_session(Path(session_path))
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))

    capture_id: str | None = None
    if capture is not None:
        try:
            capture_id = resolve_id_prefix(session, "captures", capture)
        except ValueError as exc:
            fail(str(exc))

    rows = _list_detection_runs(session, capture_id=capture_id)

    if not rows:
        sys.exit(0)

    if output_json:
        print_jsonl(rows)
        return

    columns = ["id", "capture_id", "detector", "pose_model", "status", "created_at"]
    print_table(rows, columns, json_mode=output_json)


# ---------------------------------------------------------------------------
# detect show
# ---------------------------------------------------------------------------


@detect_group.command("show")
@click.argument("run_id")
@click.option("--json", "output_json", is_flag=True, default=False, help="Output as JSON.")
@click.pass_context
def cmd_show(ctx: click.Context, run_id: str, output_json: bool) -> None:
    """Show details of a single detection run."""
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'detect show'.")

    try:
        session = open_session(Path(session_path))
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))

    try:
        full_id = resolve_id_prefix(session, "detection_runs", run_id)
    except ValueError as exc:
        fail(str(exc))

    row = session.execute(
        "SELECT id, shot_id AS capture_id, sync_config_id, "
        "       time_start_s, time_end_s, "
        "       detector_model AS detector, detector_version, "
        "       pose_model, pose_version, "
        "       detector_conf, pose_conf_threshold, "
        "       pose_input_width, pose_input_height, "
        "       status, created_at, completed_at "
        "FROM detection_runs WHERE id = ?",
        (full_id,),
    ).fetchone()

    if row is None:
        fail(f"Detection run '{full_id}' not found.")

    record = dict(row)

    if output_json:
        print(json.dumps(record))
        return

    print_record(record)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _list_detection_runs(
    session,
    capture_id: str | None = None,
) -> list[dict]:
    """Query detection_runs, optionally filtered by capture.

    Returns rows with keys: id, capture_id, detector, pose_model,
    status, created_at.
    """
    query = (
        "SELECT id, shot_id AS capture_id, "
        "       detector_model AS detector, pose_model, "
        "       status, created_at "
        "FROM detection_runs"
    )
    params: list = []
    if capture_id is not None:
        query += " WHERE shot_id = ?"
        params.append(capture_id)
    query += " ORDER BY created_at DESC"

    rows = session.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def _resolve_capture_object(session, capture_id: str, ref: str) -> str:
    """Resolve a capture object of *capture_id* by exact name, else by ID prefix."""
    objects = list_capture_objects(session, capture_id)
    matches = [o for o in objects if o["name"] == ref] or [o for o in objects if o["id"].startswith(ref)]
    if len(matches) == 1:
        return matches[0]["id"]
    names = ", ".join(sorted(o["name"] for o in objects)) or "none"
    if not matches:
        raise ValueError(f"--object: no capture object {ref!r} in this capture (objects: {names}).")
    raise ValueError(f"--object: {ref!r} matches several capture objects (objects: {names}).")


def _camera_id(session, label: str, flag: str) -> str:
    """Resolve a camera_instances label to its ID."""
    rows = session.execute("SELECT id FROM camera_instances WHERE label = ?", (label,)).fetchall()
    if len(rows) != 1:
        raise ValueError(f"{flag}: {'no' if not rows else 'several'} camera_instances with label {label!r}.")
    return rows[0]["id"]


def _per_camera(session, entries: tuple[str, ...], flag: str, cast) -> dict[str, object]:
    """Parse ``LABEL=VALUE`` entries into ``{camera_instance_id: cast(VALUE)}``."""
    out: dict[str, object] = {}
    for entry in entries:
        label, sep, value = entry.partition("=")
        if not sep:
            raise ValueError(f"{flag}: expected LABEL=VALUE, got {entry!r}.")
        camera_id = _camera_id(session, label, flag)
        try:
            out[camera_id] = cast(value)
        except ValueError:
            raise ValueError(f"{flag}: bad value in {entry!r}.") from None
    return out
