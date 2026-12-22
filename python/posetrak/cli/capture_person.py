# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""``capture person add``: the counterpart of the capture page's "Add person…".

Adds a ``person`` group to the ``capture`` group of ``posetrak.cli.session``.
"""

from __future__ import annotations

import sqlite3

import click

from posetrak.cli.session import _open_session_required, _resolve, capture_group
from posetrak.db.manage_person import create_person


@capture_group.group("person")
def person_group() -> None:
    """Manage the persons of a capture."""


@person_group.command("add")
@click.option("--capture", required=True, metavar="N", help="Capture number, id or unique id prefix.")
@click.option("--name", required=True, metavar="S", help="Name of the person, e.g. Ann.")
@click.option("--skeleton", default=None, metavar="ID",
              help="Default skeleton of the person (id, name or id prefix in the session). Default: none.")
@click.option("--notes", default=None, metavar="S")
@click.pass_obj
def person_add(obj: dict, capture: str, name: str, skeleton: str | None, notes: str | None) -> None:
    """Add a person to a capture."""
    name = name.strip()
    if not name:
        raise click.UsageError("--name must not be empty.")
    conn = _open_session_required(obj)
    try:
        capture_id = _resolve(conn, "captures", capture)
        skeleton_id = _resolve(conn, "skeletons", skeleton)
        try:
            person_id = create_person(conn, capture_id, name, default_skeleton_id=skeleton_id, notes=notes)
        except sqlite3.IntegrityError as exc:
            raise click.ClickException(f"This capture already has a person or object named '{name}'.") from exc
    finally:
        conn.close()
    click.echo(f"capture_person_id: {person_id}")
