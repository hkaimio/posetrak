# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Capture plan commands: import, list, show, choose."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import click

from posetrak.cli._output import print_record, print_table
from posetrak.db import capture_plans
from posetrak.db.db import open_registry, open_session, resolve_id_prefix


def _open_registry(obj: dict) -> sqlite3.Connection:
    try:
        return open_registry(Path(obj["registry"]))
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"Error opening registry: {exc}") from exc


def _open_session(obj: dict) -> sqlite3.Connection:
    if not obj.get("session"):
        raise click.UsageError("A session DB path is required. Use --session PATH or set $POSETRAK_SESSION_DB.")
    try:
        return open_session(Path(obj["session"]))
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"Error opening session DB: {exc}") from exc


def _known_plans(obj: dict, session: sqlite3.Connection | None) -> list[dict[str, Any]]:
    """The plans of the session, the registry (when it exists) and the shipped ones, each once."""
    found = {p["id"]: p for p in capture_plans.shipped_plans()}
    if Path(obj["registry"]).is_file():
        registry = _open_registry(obj)
        try:
            found.update((p["id"], p) for p in capture_plans.list_plans(registry))
        finally:
            registry.close()
    if session is not None:
        found.update((p["id"], p) for p in capture_plans.list_plans(session))
    return list(found.values())


def _resolve(plans: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """The plan whose id is *key*, else whose name is *key*, else whose id starts with *key*."""
    for test in (lambda p: p["id"] == key, lambda p: p["name"] == key, lambda p: p["id"].startswith(key)):
        hits = [p for p in plans if test(p)]
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise click.ClickException(
                f"{key!r} matches {len(hits)} plans: " + ", ".join(f"{p['id'][:12]} {p['name']}" for p in hits))
    raise click.ClickException(f"No plan {key!r}; see 'posetrak plan list'.")


@click.group("plan")
def plan_group() -> None:
    """Manage capture plans: the topic buttons a capture shows in the capture web client."""


@plan_group.command("import")
@click.argument("yaml_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--derived-from", default=None, metavar="ID_OR_PREFIX",
              help="The plan this one is an edited version of.")
@click.pass_obj
def plan_import(obj: dict, yaml_file: Path, derived_from: str | None) -> None:
    """Add the plan of YAML_FILE to the registry.

    A plan is immutable: importing the same content again gives the same id, and an edited file is a
    new plan. The file format is described in posetrak/db/capture_plans.py, for example:

    \b
        name: Aikido pairs
        kind: shot_list
        topics:
          - {id: katate-dori, label: Katate-dori release, hint: 4 per side}
          - {id: free-grips, label: Free grip changes, optional: true}
    """
    registry = _open_registry(obj)
    try:
        parent = None
        if derived_from is not None:
            try:
                parent = resolve_id_prefix(registry, "capture_plans", derived_from)
            except ValueError as exc:
                raise click.ClickException(str(exc)) from exc
        try:
            pid = capture_plans.import_plan_file(registry, yaml_file, derived_from=parent)
        except (ValueError, OSError) as exc:
            raise click.ClickException(f"{yaml_file}: {exc}") from exc
        registry.commit()
    finally:
        registry.close()
    click.echo(f"plan_id: {pid}")


@plan_group.command("list")
@click.pass_obj
def plan_list(obj: dict) -> None:
    """List the plans of the session DB when one is given, else of the registry with the shipped ones."""
    if obj.get("session"):
        conn = _open_session(obj)
    else:
        conn = _open_registry(obj)
        capture_plans.seed_shipped_plans(conn)
        conn.commit()
    try:
        plans = capture_plans.list_plans(conn)
    finally:
        conn.close()
    print_table(
        [{"id": p["id"][:12], "name": p["name"], "kind": p["kind"], "topics": str(len(p["topics"])),
          "derived_from": (p["derived_from"] or "")[:12]} for p in plans],
        columns=["id", "name", "kind", "topics", "derived_from"], json_mode=obj["json_mode"],
    )


@plan_group.command("show")
@click.argument("plan", metavar="ID_OR_NAME")
@click.pass_obj
def plan_show(obj: dict, plan: str) -> None:
    """Show a plan and its topics (from the session DB, the registry or the shipped plans)."""
    session = _open_session(obj) if obj.get("session") else None
    try:
        found = _resolve(_known_plans(obj, session), plan)
    finally:
        if session is not None:
            session.close()
    if obj["json_mode"]:
        print_record(found, json_mode=True)
        return
    print_record({k: found[k] or "" for k in ("id", "name", "kind", "derived_from", "created_at") if k in found})
    click.echo("")
    print_table(
        [{"id": t["id"], "label": t["label"], "hint": t.get("hint", ""), "optional": "yes" if t.get("optional") else "",
          "role": t.get("role", "")} for t in found["topics"]],
        columns=["id", "label", "hint", "optional", "role"], json_mode=False,
    )


@plan_group.command("choose")
@click.argument("capture", metavar="CAPTURE")
@click.argument("plan", metavar="PLAN|none")
@click.pass_obj
def plan_choose(obj: dict, capture: str, plan: str) -> None:
    """Give CAPTURE of the session DB the plan PLAN (id, name or id prefix), or 'none'.

    The plan is copied into the session. Bookmarks keep the plan they were pressed under: a topic
    counts as done in the capture only for presses made under its current plan.
    """
    session = _open_session(obj)
    try:
        try:
            capture_id = resolve_id_prefix(session, "captures", capture)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        chosen = None if plan.lower() == "none" else _resolve(_known_plans(obj, session), plan)
        capture_plans.set_capture_plan(session, capture_id, chosen)
        session.commit()
    finally:
        session.close()
    click.echo(f"capture {capture_id[:8]}: plan {chosen['name']} ({chosen['id'][:12]})" if chosen else
               f"capture {capture_id[:8]}: no plan")
