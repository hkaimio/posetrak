# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Beacon commands: measure a static timing beacon from a still moment or a walkaround video."""

import json
from pathlib import Path

import click

from posetrak.analysis import wand_demonstrator as service
from posetrak.cli.sync import guarded, session_database


@click.group("beacon")
def beacon_group():
    """Static timing beacons: boards of LED banks that stay still for the whole take."""


def _bank_option(value):
    """BANK=MARKER -> (bank id, marker id)."""
    try:
        bank, tag = (int(part) for part in value.split("="))
    except ValueError:
        raise click.BadParameter(f"{value!r}: give BANK=MARKER, such as 1=58") from None
    return bank, tag


def _store_survey(database, target_id, target, report, output):
    """Write a survey's report and, unless it is refused, its target.

    Args:
        database: The session database.
        target_id: The target's identity, which names the files stored with the session.
        target: The target document; None for a refused survey.
        report: The survey report.
        output: The target file to write; None to store it with the session.

    Raises:
        click.ClickException: If the survey is refused, naming its report, or the target file exists.
        ValueError: If the session has a target of that identity.
    """
    from posetrak.analysis.beacon_survey import MAX_ACCEPTED_PITCH, MAX_RESIDUAL_PITCH
    from posetrak.analysis.wand_targets import store_target, targets_dir

    path = output or targets_dir(database) / f"{target_id}.json"
    if path.exists():
        raise click.ClickException(f"{path} exists")
    path.parent.mkdir(exist_ok=True)
    if target is not None and output is None:
        store_target(database, target)
    elif target is not None:
        output.write_text(json.dumps(target, indent=1) + "\n", encoding="utf-8")
    report_path = path.with_suffix(".survey-report.json")
    report_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if target is not None:
        click.echo(f"Target {target_id} written to {path}")
        return
    refused = [b for b in report["banks"] if b["refusal"]]
    hint = ""
    if all(MAX_RESIDUAL_PITCH < b["max_residual_pitch"] <= MAX_ACCEPTED_PITCH
           and b["refusal"].startswith("LED reprojection error") for b in refused):
        hint = (f". It is within {MAX_ACCEPTED_PITCH:g}, so the same command with --accept-led-error accepts it: a "
                "camera may then not read the beacon, but one that does is timed as well as ever")
    raise click.ClickException("Survey refused (bank " + ", ".join(str(b["bank"]) for b in refused)
                               + f"); no target written. Its report: {report_path}{hint}")


_accept_option = click.option(
    "--accept-led-error", is_flag=True,
    help="Accept LEDs up to 0.30 of the LED pitch off, where 0.25 is the normal limit. The target and every timing "
         "made with it say so.")


@beacon_group.command("calibrate")
@session_database
@click.option("--capture", "capture_id", required=True, help="Capture number, id or unique id prefix.")
@click.option("--video-start", "start", type=float, required=True,
              help="Start of the still moment, seconds from the start of each video.")
@click.option("--video-end", "end", type=float, required=True, help="Its end; 1-2 s is enough.")
@click.option("--bank", "banks", multiple=True, required=True,
              help="BANK=MARKER: the firmware's bank number and the ArUco marker it is bound to; once per bank.")
@click.option("--marker-size", "tag_size", type=float, required=True, help="Side of the beacon markers, metres.")
@click.option("--reverse", "reversed_banks", type=int, multiple=True,
              help="A bank whose LED 0 is on its marker's right (seen face on); once per bank.")
@click.option("--body", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="The marker body resting in view (default: the bundled T-wand body).")
@click.option("--id", "target_id", help="The target's identity (default: beacon-<markers>-<time>).")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path),
              help="Target file (default: stored with the session, where sync analyze finds it).")
@_accept_option
@click.pass_context
@guarded
def beacon_calibrate(ctx, database, capture_id, start, end, banks, tag_size, reversed_banks, body,
                  target_id, output, accept_led_error):
    """Survey a static beacon from a moment in which a known marker body rests in view.

    The cameras and the beacon markers are solved from the median ArUco corners of the
    moment, and each bank's LEDs triangulated from a max-minus-min image of it. Writes
    a static target file with a report; refuses when a bank is found by fewer than two
    cameras or its LEDs disagree by more than a quarter of the LED pitch. A refused survey
    leaves only its report.
    """
    import datetime

    import numpy as np
    import yaml

    from posetrak.analysis import beacon_survey as bs
    from posetrak.data.wand import BODY_PATH
    from posetrak.db.db import resolve_id_prefix
    from posetrak.db.wand_analysis import list_wand_videos

    if not 0 <= start < end:
        raise click.BadParameter("give 0 <= --video-start < --video-end")
    pairs = [_bank_option(b) for b in banks]
    banks = dict(pairs)
    if len(banks) != len(pairs) or len(set(banks.values())) != len(pairs):
        raise click.BadParameter("each bank once, each with its own marker")
    doc = yaml.safe_load((body or BODY_PATH).read_text(encoding="utf-8"))
    markers = {int(m["id"]): np.array(m["corners"], float) for m in doc["markers"]}
    dictionary = doc["markers"][0].get("dictionary", "DICT_4X4_1000")
    with service.connect(database, readonly=True) as conn:
        capture_id = resolve_id_prefix(conn, "captures", capture_id)
        labels = dict(conn.execute("SELECT id, label FROM camera_instances"))
        videos = list_wand_videos(conn, capture_id)
    views = []
    for video in videos:
        name = labels.get(video.camera_id, video.camera_id)
        if video.camera_model is None or not Path(video.path).is_file():
            click.echo(f"Skipping {name}: intrinsics or file missing", err=True)
            continue
        click.echo(f"Reading {name}: {Path(video.path).name}", err=True)
        offset = video.first_frame / video.fps if video.fps else 0.0
        corners, lit, frames = bs.read_still(video.path, start + offset, end + offset, dictionary)
        model = video.camera_model
        views.append(bs.StillView(name, np.array(model["K"], float), np.array(model["distortion"], float),
                                  corners, lit, frames))
    tags = sorted(banks.values())
    target_id = target_id or (f"beacon-{'-'.join(map(str, tags))}-"
                              f"{datetime.datetime.now():%Y%m%d-%H%M%S}")
    provenance = (f"Static beacon surveyed by posetrak beacon calibrate from capture {capture_id}, "
                  f"{start:g}-{end:g} s, resting marker body {doc.get('name', 'unknown')}; "
                  f"markers {tag_size:g} m; LEDs triangulated from max-minus-min centres")
    target, report = bs.survey(views, markers, banks, tag_size, dictionary=dictionary,
                               reversed_banks=set(reversed_banks), target_id=target_id,
                               provenance=provenance, accept_led_error=accept_led_error)
    click.echo(json.dumps(report) if ctx.obj.get("json_mode") else bs.render_report(report))
    if target is not None:
        target["provenance"] += "; bank cameras: " + "; ".join(
            f"{b['bank']}: {', '.join(b['cameras'])}" for b in report["banks"])
    _store_survey(database, target_id, target, report, output)


@beacon_group.command("calibrate-video")
@session_database
@click.option("--video", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True,
              help="One camera walked slowly around the beacon, all its LEDs lit.")
@click.option("--intrinsics", required=True, metavar="ID",
              help="Intrinsics calibration of that camera in the mode that filmed the video (an id from "
                   "`posetrak calib list`, a unique prefix is enough); the session's, else the registry's.")
@click.option("--bank", "banks", multiple=True, required=True,
              help="BANK=MARKER: the firmware's bank number and the ArUco marker it is bound to; once per bank.")
@click.option("--marker-size", "tag_size", type=float, required=True, help="Side of the beacon markers, metres.")
@click.option("--reverse", "reversed_banks", type=int, multiple=True,
              help="A bank whose LED 0 is on its marker's right (seen face on); once per bank.")
@click.option("--anchor-markers", default="", metavar="ID[:SIZE],...",
              help="Still ArUco markers near the beacon, not part of it, that link markers no frame sees "
                   "together (faces back to back); size in metres, default the marker size.")
@click.option("--dictionary", default="DICT_4X4_1000", show_default=True, help="ArUco dictionary of the markers.")
@click.option("--stride", type=int, default=5, show_default=True, help="Use every Nth frame.")
@click.option("--first-frame", type=int, default=0, help="First frame to use.")
@click.option("--last-frame", type=int, default=None, help="Frame to stop before (default: the end).")
@click.option("--max-blur-px", type=float, default=4.0, show_default=True,
              help="Skip frames whose marker edges are wider than this many pixels (about 3 when sharp in 4K).")
@click.option("--workers", type=int, default=None,
              help="Processes that read the video, each a part of it (default: one per core, at most 8).")
@click.option("--id", "target_id", help="The target's identity (default: beacon-<markers>-<time>).")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path),
              help="Target file (default: stored with the session, where sync analyze finds it).")
@_accept_option
@click.pass_context
@guarded
def beacon_calibrate_video(ctx, database, video, intrinsics, banks, tag_size, reversed_banks, anchor_markers,
                      dictionary, stride, first_frame, last_frame, max_blur_px, workers, target_id, output,
                      accept_led_error):
    """Survey a static beacon from one camera walked around it with all LEDs lit.

    The camera pose of every sharp frame and the beacon markers' poses are fitted together to the
    marker corners, in the frame of the marker of the lowest bank number; each LED is triangulated
    over the frames that found its bank. Stores the same static target with the session as
    'beacon calibrate', with a report; refuses when a bank is seen in too few frames or directions, or its LEDs
    disagree by more than a quarter of the LED pitch. A refused survey leaves only its report.
    """
    import datetime

    from posetrak.analysis import beacon_survey as bs
    from posetrak.calibration.video_marker_body import parse_marker_sizes
    from posetrak.cli.marker_body import _find_intrinsics

    if stride < 1:
        raise click.BadParameter("give --stride 1 or more")
    if workers is not None and workers < 1:
        raise click.BadParameter("give --workers 1 or more")
    pairs = [_bank_option(b) for b in banks]
    banks = dict(pairs)
    if len(banks) != len(pairs) or len(set(banks.values())) != len(pairs):
        raise click.BadParameter("each bank once, each with its own marker")
    try:
        anchors = {int(k): v for k, v in
                   parse_marker_sizes(anchor_markers, tag_size, "--anchor-markers").items()}
    except ValueError as error:
        raise click.BadParameter(str(error)) from None
    calibration = _find_intrinsics(ctx.obj, str(database), intrinsics)
    log = (lambda message: click.echo(message, err=True))
    walk = bs.read_walkaround(video, calibration.state, banks, set(banks.values()) | set(anchors),
                              dictionary, stride=stride, first_frame=first_frame, last_frame=last_frame,
                              max_blur_px=max_blur_px, workers=workers, log=log,
                              image_size=None if None in (calibration.image_width, calibration.image_height)
                              else (calibration.image_width, calibration.image_height))
    tags = sorted(banks.values())
    target_id = target_id or (f"beacon-{'-'.join(map(str, tags))}-"
                              f"{datetime.datetime.now():%Y%m%d-%H%M%S}")
    provenance = (f"Static beacon surveyed by posetrak beacon calibrate-video from {video.name}, "
                  f"intrinsics {calibration.calibration_id}; markers {tag_size:g} m; frame of marker "
                  f"{banks[min(banks)]}; LEDs triangulated over the camera track")
    target, report = bs.survey_walkaround(
        walk, calibration.state.K, banks, tag_size, dictionary=dictionary, anchors=anchors,
        reversed_banks=set(reversed_banks), target_id=target_id, provenance=provenance,
        accept_led_error=accept_led_error, log=log)
    click.echo(json.dumps(report) if ctx.obj.get("json_mode") else bs.render_walkaround_report(report))
    _store_survey(database, target_id, target, report, output)
