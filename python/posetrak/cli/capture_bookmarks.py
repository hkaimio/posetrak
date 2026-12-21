# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""capture bookmarks: list a capture's bookmarks with their video and shared times.

Adds a ``bookmarks`` command to the existing ``capture`` group (defined in
``posetrak.cli.session``).
"""

from __future__ import annotations

import dataclasses
import json

import click

from posetrak.cli._output import print_table
from posetrak.cli.session import _open_session_required, _resolve, capture_group
from posetrak.db.bookmark_time import bookmark_times


def _seconds(value: float | None, uncertainty: float | None) -> str:
    """``12.345 +-0.120``, or "" for no value."""
    if value is None:
        return ""
    return f"{value:.3f}" + ("" if uncertainty is None else f" +-{uncertainty:.3f}")


@capture_group.command("bookmarks")
@click.argument("capture_id", metavar="NUMBER_OR_ID")
@click.option("--all", "include_deleted", is_flag=True, help="List undone bookmarks too.")
@click.pass_obj
def capture_bookmarks(obj: dict, capture_id: str, include_deleted: bool) -> None:
    """List a capture's bookmarks with their note and times.

    The capture is its number in the session, its id or a unique prefix of the id.

    Each camera's column is the bookmark's time in that camera's recording, in
    seconds from its first frame; "shared" is the time on the capture's selected
    time map. With a wand or beacon timing that is the time in the LED code the
    cameras saw, which started before the capture: it does not begin at 0. Times are derived from the camera start times the capture daemon
    recorded, so they are accurate to a few hundred milliseconds. A time marked
    with "*" is doubtful: see the flags.
    """
    conn = _open_session_required(obj)
    try:
        result = bookmark_times(conn, _resolve(conn, "captures", capture_id), include_deleted=include_deleted)
    finally:
        conn.close()

    if obj["json_mode"]:
        for item in result.bookmarks:
            record = dataclasses.asdict(item)
            record["sync_config_id"] = result.sync_config_id
            click.echo(json.dumps(record))
        return

    click.echo(f"Time map: {result.sync_config_id or '(none selected)'}")
    if result.time_map_note:
        click.echo(f"  {result.time_map_note}")
    if not result.bookmarks:
        click.echo("(no bookmarks)")
        return
    labels: list[str] = []
    for item in result.bookmarks:
        labels += [c.label for c in item.cameras if c.label not in labels]
    rows = []
    for item in result.bookmarks:
        b = item.bookmark
        row = {
            "id": b["id"],
            "pressed_utc": str(b["pressed_utc"] or "")[11:23],
            "note": (b["note"] or "") + (" (undone)" if b["deleted"] else ""),
            "shared": _seconds(item.shared_time_s, item.shared_uncertainty_s),
        }
        flags = []
        for cam in item.cameras:
            row[cam.label] = _seconds(cam.video_time_s, cam.uncertainty_s) + ("*" if cam.flags else "")
            flags += [f"{cam.label}: {', '.join(cam.flags)}"] if cam.flags else []
        row["flags"] = "; ".join(flags)
        rows.append(row)
    print_table(rows, columns=["id", "pressed_utc", "note", "shared", *labels, "flags"], json_mode=False)
