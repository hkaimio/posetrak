# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Beacon commands: measure a static timing beacon from a still moment or a walkaround video."""

import json
from pathlib import Path

import click

from posetrak.analysis import wand_demonstrator as service
from posetrak.cli.sync import guarded


@click.group("beacon")
def beacon_group():
    """Static timing beacons: boards of LED banks that stay still for the whole take."""


def _bank_option(value):
    """BANK=TAG -> (bank id, tag id)."""
    try:
        bank, tag = (int(part) for part in value.split("="))
    except ValueError:
        raise click.BadParameter(f"{value!r}: give BANK=TAG, such as 1=58") from None
    return bank, tag


@beacon_group.command("calibrate")
@click.option("--database", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--capture", "capture_id", required=True, help="Capture number, id or unique id prefix.")
@click.option("--video-start", "start", type=float, required=True,
              help="Start of the still moment, seconds from the start of each video.")
@click.option("--video-end", "end", type=float, required=True, help="Its end; 1-2 s is enough.")
@click.option("--bank", "banks", multiple=True, required=True,
              help="BANK=TAG: the firmware's bank number and the ArUco tag it is bound to; once per bank.")
@click.option("--marker-size", "tag_size", type=float, required=True, help="Side of the beacon tags, metres.")
@click.option("--reverse", "reversed_banks", type=int, multiple=True,
              help="A bank whose LED 0 is on its tag's right (seen face on); once per bank.")
@click.option("--body", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="The marker body resting in view (default: the bundled T-wand body).")
@click.option("--id", "target_id", help="The target's identity (default: beacon-<tags>-<time>).")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path),
              help="Target file (default: stored with the session, where sync analyze finds it).")
@click.pass_context
@guarded
def beacon_calibrate(ctx, database, capture_id, start, end, banks, tag_size, reversed_banks, body,
                  target_id, output):
    """Survey a static beacon from a moment in which a known marker body rests in view.

    The cameras and the beacon tags are solved from the median ArUco corners of the
    moment, and each bank's LEDs triangulated from a max-minus-min image of it. Writes
    a static target file with a report; refuses when a bank is found by fewer than two
    cameras or its LEDs disagree by more than a quarter of the LED pitch.
    """
    import datetime

    import numpy as np
    import yaml

    from posetrak.analysis import beacon_survey as bs
    from posetrak.analysis.wand_targets import store_target
    from posetrak.data.wand import BODY_PATH
    from posetrak.db.db import resolve_id_prefix
    from posetrak.db.wand_analysis import list_wand_videos

    if not 0 <= start < end:
        raise click.BadParameter("give 0 <= --video-start < --video-end")
    pairs = [_bank_option(b) for b in banks]
    banks = dict(pairs)
    if len(banks) != len(pairs) or len(set(banks.values())) != len(pairs):
        raise click.BadParameter("each bank once, each with its own tag")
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
                  f"tags {tag_size:g} m; LEDs triangulated from max-minus-min centres")
    target, report = bs.survey(views, markers, banks, tag_size, dictionary=dictionary,
                               reversed_banks=set(reversed_banks), target_id=target_id,
                               provenance=provenance)
    click.echo(json.dumps(report) if ctx.obj.get("json_mode") else bs.render_report(report))
    if target is None:
        raise click.ClickException("Survey refused; no target written")
    target["provenance"] += "; bank cameras: " + "; ".join(
        f"{b['bank']}: {', '.join(b['cameras'])}" for b in report["banks"])
    if output is None:
        output = store_target(database, target)
    else:
        if output.exists():
            raise click.ClickException(f"{output} exists")
        output.write_text(json.dumps(target, indent=1) + "\n", encoding="utf-8")
    output.with_suffix(".survey-report.json").write_text(json.dumps(report, indent=1) + "\n",
                                                         encoding="utf-8")
    click.echo(f"Target {target_id} written to {output}")


@beacon_group.command("calibrate-video")
@click.option("--database", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True,
              help="The session the target is stored with; its intrinsics are searched first.")
@click.option("--video", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True,
              help="One camera walked slowly around the beacon, all its LEDs lit.")
@click.option("--intrinsics", required=True, metavar="ID",
              help="Intrinsics calibration of that camera in the mode that filmed the video (an id from "
                   "`posetrak calib list`, a unique prefix is enough); the session's, else the registry's.")
@click.option("--bank", "banks", multiple=True, required=True,
              help="BANK=TAG: the firmware's bank number and the ArUco tag it is bound to; once per bank.")
@click.option("--marker-size", "tag_size", type=float, required=True, help="Side of the beacon tags, metres.")
@click.option("--reverse", "reversed_banks", type=int, multiple=True,
              help="A bank whose LED 0 is on its tag's right (seen face on); once per bank.")
@click.option("--anchor-markers", default="", metavar="ID[:SIZE],...",
              help="Still ArUco markers near the beacon, not part of it, that link tags no frame sees "
                   "together (faces back to back); size in metres, default the tag size.")
@click.option("--dictionary", default="DICT_4X4_1000", show_default=True, help="ArUco dictionary of the tags.")
@click.option("--stride", type=int, default=5, show_default=True, help="Use every Nth frame.")
@click.option("--first-frame", type=int, default=0, help="First frame to use.")
@click.option("--last-frame", type=int, default=None, help="Frame to stop before (default: the end).")
@click.option("--max-blur-px", type=float, default=4.0, show_default=True,
              help="Skip frames whose tag edges are wider than this many pixels (about 3 when sharp in 4K).")
@click.option("--workers", type=int, default=None,
              help="Processes that read the video, each a part of it (default: one per core, at most 8).")
@click.option("--id", "target_id", help="The target's identity (default: beacon-<tags>-<time>).")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path),
              help="Target file (default: stored with the session, where sync analyze finds it).")
@click.pass_context
@guarded
def beacon_calibrate_video(ctx, database, video, intrinsics, banks, tag_size, reversed_banks, anchor_markers,
                      dictionary, stride, first_frame, last_frame, max_blur_px, workers, target_id, output):
    """Survey a static beacon from one camera walked around it with all LEDs lit.

    The camera pose of every sharp frame and the beacon tags' poses are fitted together to the
    tag corners, in the frame of the tag of the lowest bank number; each LED is triangulated
    over the frames that found its bank. Writes the same static target as `beacon survey`,
    with a report; refuses when a bank is seen in too few frames or directions, or its LEDs
    disagree by more than a quarter of the LED pitch.
    """
    import datetime

    from posetrak.analysis import beacon_survey as bs
    from posetrak.analysis.wand_targets import store_target
    from posetrak.calibration.video_marker_body import parse_marker_sizes
    from posetrak.cli.marker_body import _find_intrinsics

    if stride < 1:
        raise click.BadParameter("give --stride 1 or more")
    if workers is not None and workers < 1:
        raise click.BadParameter("give --workers 1 or more")
    pairs = [_bank_option(b) for b in banks]
    banks = dict(pairs)
    if len(banks) != len(pairs) or len(set(banks.values())) != len(pairs):
        raise click.BadParameter("each bank once, each with its own tag")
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
                  f"intrinsics {calibration.calibration_id}; tags {tag_size:g} m; frame of tag "
                  f"{banks[min(banks)]}; LEDs triangulated over the camera track")
    target, report = bs.survey_walkaround(
        walk, calibration.state.K, banks, tag_size, dictionary=dictionary, anchors=anchors,
        reversed_banks=set(reversed_banks), target_id=target_id, provenance=provenance, log=log)
    click.echo(json.dumps(report) if ctx.obj.get("json_mode") else bs.render_walkaround_report(report))
    if target is None:
        raise click.ClickException("Survey refused; no target written")
    if output is None:
        output = store_target(database, target)
    else:
        if output.exists():
            raise click.ClickException(f"{output} exists")
        output.write_text(json.dumps(target, indent=1) + "\n", encoding="utf-8")
    output.with_suffix(".survey-report.json").write_text(json.dumps(report, indent=1) + "\n",
                                                         encoding="utf-8")
    click.echo(f"Target {target_id} written to {output}")
