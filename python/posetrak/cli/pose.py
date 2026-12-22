# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Pose commands: list."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import click

from posetrak.db.db import open_session, resolve_id_prefix

from posetrak.cli._output import print_table


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _open_session_required(obj: dict) -> sqlite3.Connection:
    path = obj.get("session")
    if not path:
        raise click.UsageError(
            "A session DB path is required. Use --session PATH or set $POSETRAK_SESSION_DB."
        )
    try:
        return open_session(Path(path))
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"Error opening session DB: {exc}") from exc


def _resolve(conn, table: str, prefix: str | None) -> str | None:
    if prefix is None:
        return None
    try:
        return resolve_id_prefix(conn, table, prefix)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


# ---------------------------------------------------------------------------
# pose group
# ---------------------------------------------------------------------------


@click.group("pose")
def pose_group() -> None:
    """Manage pose observations."""


@pose_group.command("list")
@click.option("--capture", "shot", default=None, metavar="UUID",
              help="Only this capture (number, id or unique id prefix)")
@click.pass_obj
def pose_list(obj: dict, shot: str | None) -> None:
    """List pose observation sequences in a session database."""
    conn = _open_session_required(obj)
    try:
        q = (
            "SELECT id, shot_id, sync_config_id, time_start_s, time_end_s, pose_model"
            " FROM pose_observation_sequences"
        )
        params: list = []
        if shot:
            q += " WHERE shot_id = ?"
            params.append(_resolve(conn, "captures", shot))
        q += " ORDER BY time_start_s"
        rows = conn.execute(q, params).fetchall()
    except sqlite3.Error as exc:
        conn.close()
        raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()

    if not rows:
        if not obj["json_mode"]:
            click.echo("(no pose sequences)")
        return

    print_table(
        [
            {
                "id": r[0],
                "shot_id": r[1],
                "sync_config_id": r[2],
                "time_start_s": f"{r[3]:.2f}" if r[3] is not None else "",
                "time_end_s": f"{r[4]:.2f}" if r[4] is not None else "",
                "pose_model": r[5] or "",
            }
            for r in rows
        ],
        columns=["id", "shot_id", "sync_config_id", "time_start_s", "time_end_s", "pose_model"],
        json_mode=obj["json_mode"],
    )
