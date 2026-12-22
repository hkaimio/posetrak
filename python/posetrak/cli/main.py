# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""posetrak CLI — main entry point.

Provides the top-level Click group with global options and wires in all
sub-command groups.

Global options
--------------
--registry PATH   Registry DB path (default: $POSETRAK_REGISTRY or ~/.posetrak/registry.db)
--session PATH    Session DB path (no default; commands that need it fail clearly if absent)
--json            Emit JSONL on list/show commands instead of human-readable tables
-v / --verbose    Increase log level
"""

from __future__ import annotations

import logging
from pathlib import Path

import click

from posetrak.db.db import DEFAULT_REGISTRY_PATH


# ---------------------------------------------------------------------------
# Global Click group
# ---------------------------------------------------------------------------


@click.group()
@click.option(
    "--registry",
    envvar="POSETRAK_REGISTRY",
    default=str(DEFAULT_REGISTRY_PATH),
    metavar="PATH",
    show_default=True,
    help="Path to the registry .db file.",
)
@click.option(
    "-s",
    "--session",
    "session",
    envvar="POSETRAK_SESSION_DB",
    default=None,
    metavar="PATH",
    help="Path to the session .db file.",
)
@click.option(
    "--json",
    "json_mode",
    is_flag=True,
    default=False,
    help="Emit JSONL output on list/show commands.",
)
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Increase log verbosity (repeat for more).",
)
@click.pass_context
def main(
    ctx: click.Context,
    registry: str,
    session: str | None,
    json_mode: bool,
    verbose: int,
) -> None:
    """posetrak — motion capture database management CLI."""
    ctx.ensure_object(dict)
    ctx.obj["registry"] = registry
    ctx.obj["session"] = session
    ctx.obj["json_mode"] = json_mode
    ctx.obj["verbose"] = verbose

    if verbose == 1:
        logging.basicConfig(level=logging.INFO)
    elif verbose >= 2:
        logging.basicConfig(level=logging.DEBUG)


# ---------------------------------------------------------------------------
# Register sub-command groups
# ---------------------------------------------------------------------------

from posetrak.cli.registry import (  # noqa: E402
    registry_group,
    camera_model_group,
    camera_mode_group,
    camera_group,
    calib_group,
)
from posetrak.cli.session import (  # noqa: E402
    session_group,
    capture_group,
    extrinsics_group,
    sync_group,
)
from posetrak.cli.skeleton import skeleton_group  # noqa: E402
from posetrak.cli.marker_body import marker_body_group  # noqa: E402
from posetrak.cli.config import config_group  # noqa: E402
from posetrak.cli.pose import pose_group  # noqa: E402
from posetrak.cli.detect import detect_group  # noqa: E402
from posetrak.cli.seg import seg_group  # noqa: E402
from posetrak.cli.track import track_group  # noqa: E402
from posetrak.cli.trial import trial_group, cmd_export, cmd_import  # noqa: E402
from posetrak.cli.video import video_group  # noqa: E402
import posetrak.cli.extrinsics_rig  # noqa: E402,F401 -- registers anchor-rig/reanchor on extrinsics_group
import posetrak.cli.extrinsics_refine  # noqa: E402,F401 -- registers refine on extrinsics_group
import posetrak.cli.capture_object  # noqa: E402,F401 -- registers the object group on capture_group
import posetrak.cli.capture_person  # noqa: E402,F401 -- registers the person group on capture_group
import posetrak.cli.capture_missing  # noqa: E402,F401 -- registers missing, find-videos, add-video and skip-camera
import posetrak.cli.capture_bookmarks  # noqa: E402,F401 -- registers bookmarks on capture_group
from posetrak.cli.sequence import sequence_group  # noqa: E402
from posetrak.cli.runs import runs_group  # noqa: E402
from posetrak.cli.subject import subject_group  # noqa: E402

main.add_command(registry_group, "registry")
main.add_command(camera_model_group, "camera-model")
main.add_command(camera_mode_group, "camera-mode")
main.add_command(camera_group, "camera")
main.add_command(calib_group, "calib")
main.add_command(skeleton_group, "skeleton")
main.add_command(marker_body_group, "marker-body")
main.add_command(config_group, "config")
main.add_command(session_group, "session")
main.add_command(capture_group, "capture")
main.add_command(extrinsics_group, "extrinsics")
main.add_command(sync_group, "sync")
main.add_command(pose_group, "pose")
main.add_command(detect_group, "detect")
main.add_command(seg_group, "seg")
main.add_command(track_group, "track")
main.add_command(trial_group, "trial")
main.add_command(cmd_export, "export")
main.add_command(cmd_import, "import")
main.add_command(video_group, "video")
main.add_command(sequence_group, "sequence")
main.add_command(runs_group, "runs")
main.add_command(subject_group, "subject")

from posetrak.cli.markers import markers_group  # noqa: E402
import posetrak.cli.sync  # noqa: E402,F401 -- registers the timing commands on sync_group
from posetrak.cli.beacon import beacon_group  # noqa: E402
from posetrak.cli.plan import plan_group  # noqa: E402

main.add_command(markers_group, "markers")
main.add_command(beacon_group, "beacon")
main.add_command(plan_group, "plan")
