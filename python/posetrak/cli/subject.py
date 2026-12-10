# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""``posetrak subject``: subject calibration."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import click

from posetrak.cli._output import fail
from posetrak.db.db import open_session, resolve_id_prefix


@click.group("subject")
def subject_group() -> None:
    """Calibrate the subjects of a session."""


@subject_group.command("check-trial")
@click.argument("trial", metavar="TRIAL")
@click.option("--subject", default=None, metavar="PERSON", help="Name or id of the person; default: the only one.")
@click.option("--no-save", is_flag=True, help="Do not store the result.")
@click.pass_context
def cmd_check_trial(ctx: click.Context, trial: str, subject: str | None, no_save: bool) -> None:
    """Check that TRIAL contains what the calibration of a person needs.

    Parts that are missing are named; the check never refuses a trial.
    """
    from posetrak.subject.check import check_trial

    if ctx.obj.get("session") is None:
        fail("--session / POSETRAK_SESSION_DB is required.")
    try:
        conn = open_session(Path(ctx.obj["session"]))
        trial_id = resolve_id_prefix(conn, "trials", trial)
        capture_id = conn.execute("SELECT capture_id FROM trials WHERE id = ?", (trial_id,)).fetchone()[0]
        people = conn.execute("SELECT id, name FROM capture_persons WHERE capture_id = ? ORDER BY name",
                              (capture_id,)).fetchall()
        chosen = [p for p in people if subject is None or p["name"] == subject or p["id"].startswith(subject)]
        if len(chosen) != 1:
            fail(f"choose the person with --subject: {', '.join(p['name'] for p in people) or 'none in the capture'}")
        result = check_trial(conn, trial_id, chosen[0]["id"], store=not no_save)
    except (OSError, ValueError) as exc:
        fail(str(exc))

    if ctx.obj.get("json_mode"):
        click.echo(json.dumps({**asdict(result), "failed": result.failed}))
        return
    for p in result.parts:
        verdict = ("ok" if p.ok else "MISSING") if p.required else ("found" if p.ok else "not found")
        click.echo(f"{p.name:22s} {'required' if p.required else 'optional'}  {verdict:9s} {p.value}")
    click.echo("whole person detected, share of frames: "
               + ", ".join(f"{c} {v:.0%}" for c, v in result.cameras.items()))
    click.echo("seen by 3 cameras or more: " + ", ".join(f"{k} {v:.0%}" for k, v in result.keypoints.items()))
    for p in result.parts:
        if p.missing:
            click.echo(p.missing)
    click.echo(f"{result.frames} frames in {result.seconds:.1f} s" + ("" if no_save else f"; stored as {result.id}"))
