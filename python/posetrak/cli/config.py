# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Config commands: create, list, show, edit."""

from __future__ import annotations

import json
from pathlib import Path

import click

from posetrak.db.db import open_registry, open_session
from posetrak.db.manage_config import (
    create_config_from_toml,
    edit_config,
    list_configs,
    refresh_baseline_tracker_config,
)

from posetrak.cli._output import explain_option, print_table, print_record


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _open_registry(obj: dict):
    path = obj["registry"]
    try:
        return open_registry(Path(path))
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"Error opening registry: {exc}") from exc


def _open_session(path: str):
    try:
        return open_session(Path(path))
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"Error opening session DB: {exc}") from exc


def _open_conn(obj: dict):
    """Return conn using session DB if provided, else registry."""
    session_path = obj.get("session")
    if session_path:
        return _open_session(session_path)
    return _open_registry(obj)


# ---------------------------------------------------------------------------
# config group
# ---------------------------------------------------------------------------


@click.group("config")
def config_group() -> None:
    """Manage tracker configurations."""


@config_group.command("create")
@click.option("--global", "global_registry", is_flag=True, default=False,
              help="Also write to global registry")
@click.option("--name", required=True, metavar="S",
              help="Name for this configuration snapshot")
@click.option("--from-toml", required=True, metavar="TOML_PATH",
              help="Path to the posetrak TOML config file")
@click.option("--notes", default="", metavar="S")
@click.pass_obj
def config_create(
    obj: dict, global_registry: bool, name: str, from_toml: str, notes: str
) -> None:
    """Create a tracker config snapshot from a TOML file."""
    session_path = obj.get("session")

    if session_path is None and not global_registry:
        raise click.UsageError("Specify --session, --global, or both.")

    config_id = None

    if global_registry:
        registry = _open_registry(obj)
        try:
            config_id = create_config_from_toml(
                registry,
                name,
                Path(from_toml),
                notes=notes or None,
            )
        except Exception as exc:  # noqa: BLE001
            registry.close()
            raise click.ClickException(f"Error creating config: {exc}") from exc
        finally:
            registry.close()

    if session_path is not None:
        session = _open_session(session_path)
        try:
            config_id = create_config_from_toml(
                session,
                name,
                Path(from_toml),
                notes=notes or None,
            )
        except Exception as exc:  # noqa: BLE001
            session.close()
            raise click.ClickException(f"Error creating config in session: {exc}") from exc
        finally:
            session.close()

    click.echo(f"tracker_config_id: {config_id}")


@config_group.command("list")
@click.option("--name", default="", metavar="S", help="Filter by name")
@click.pass_obj
def config_list(obj: dict, name: str) -> None:
    """List tracker configs from session DB (if provided) or registry."""
    conn = _open_conn(obj)
    try:
        rows = list_configs(conn, name=name or None)
    finally:
        conn.close()

    if not rows:
        if not obj["json_mode"]:
            click.echo("No tracker configs registered.")
        return

    print_table(
        [dict(r) for r in rows],
        columns=["id", "name", "created_at", "parent_id"],
        json_mode=obj["json_mode"],
    )


def _keypoint_noise_summary(text: str | None) -> str:
    """One line on a config's keypoint noise table: its size and where it was fitted.

    Args:
        text: The ``tracker_configs.keypoint_noise_model`` JSON, or None.

    Returns:
        "off" without a table, else the class and keypoint counts and the reference run and trial.
    """
    if not text:
        return "off (default formula)"
    table = json.loads(text)
    origin = table.get("fitted_from") or {}
    trial = (origin.get("trial") or {}).get("name")
    where = f", fitted on run {str(origin['reference_run'])[:8]}" if origin.get("reference_run") else ""
    where += f" ({trial} {origin['time_range_s'][0]:g}-{origin['time_range_s'][1]:g} s)" \
        if trial and origin.get("time_range_s") else ""
    return f"{len(table.get('classes', {}))} classes, {len(table.get('keypoints', {}))} keypoints{where}"


@config_group.command("show")
@click.argument("config_id", metavar="ID_OR_PREFIX")
@click.pass_obj
def config_show(obj: dict, config_id: str) -> None:
    """Show details for a tracker config."""
    from posetrak.db.db import resolve_id_prefix
    conn = _open_conn(obj)
    try:
        resolved = resolve_id_prefix(conn, "tracker_configs", config_id)
        row = conn.execute(
            "SELECT id, name, created_at, parent_id, notes, hand_wrist_min_confidence, smoother_limits, explain, "
            "keypoint_noise_model FROM tracker_configs WHERE id = ?",
            (resolved,),
        ).fetchone()
    except ValueError as exc:
        conn.close()
        raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()

    if row is None:
        raise click.ClickException(f"Config not found: {config_id}")

    print_record(
        {
            "id": row[0],
            "name": row[1] or "",
            "created_at": row[2] or "",
            "parent_id": row[3] or "",
            "notes": row[4] or "",
            "hand_wrist_min_confidence": row[5] or "off",
            "smoother_limits": row[6] or "off",
            "explain": row[7] or "none",
            "keypoint_noise_model": _keypoint_noise_summary(row[8]),
        },
        json_mode=obj["json_mode"],
    )


_SUBJECT_SETTINGS = (
    ("dot_assignment_gate_mahalanobis", "Gate on assigning a dot to a marker"),
    *((f"{kind}_dot_{setting}", f"{label} of {whose} dots; unset takes the general one")
      for kind, whose in (("person", "a person's"), ("object", "an object's"))
      for setting, label in (("noise_std", "Measurement noise (px)"),
                             ("gate_mahalanobis", "Assignment gate"),
                             ("outlier_threshold", "Outlier threshold"))),
    ("object_corner_noise_std",
     "Measurement noise (px) of an object's marker corners; unset takes the general one"),
    ("object_corner_outlier_threshold",
     "Outlier threshold of an object's marker corners; unset takes the general one"),
)


def _subject_options(command):
    for column, text in reversed(_SUBJECT_SETTINGS):
        command = click.option(
            "--" + column.replace("_", "-"), column, default=None,
            type=click.FloatRange(min=0, min_open=True), help=text)(command)
    return command


_HAND_WRIST_HELP = (
    "Ignore a camera's hand-pass rows in a frame whose body wrist confidence is below this value, or that "
    "has no body wrist; manually edited keypoints stay. The confidence scale depends on the pose model "
    "(SOMA-77: about 3.0 to 3.5). 0 = use every hand row")


@config_group.command("edit")
@_subject_options
@click.option("--hand-wrist-min-confidence", type=click.FloatRange(min=0), default=None, help=_HAND_WRIST_HELP)
@click.option("--smoother-limits", type=click.Choice(["off", "clamp", "project"]), default=None,
              help="How the RTS smoother keeps joint angles inside their limits: off (ignore them), clamp "
                   "(clamp inside the backward sweep), project (clamp and share the correction with "
                   "correlated joints). Unset keeps the source config's value")
@click.option("--explain", "explain", default=None, metavar="TOPICS", callback=explain_option,
              help="Explanation topics the run records, a comma list (all = every topic): dots = what the dot "
                   "assignment did with each dot candidate. Unset keeps the source config's value")
@click.option("--global", "global_registry", is_flag=True, default=False)
@click.option("--id", "config_id", required=True, metavar="UUID",
              help="ID of the existing tracker_configs row to derive from")
@click.option("--alpha", type=float, default=None)
@click.option("--beta", type=float, default=None)
@click.option("--kappa", type=float, default=None)
@click.option("--process-noise-std", type=float, default=None)
@click.option("--process-noise-vel-std", type=float, default=None)
@click.option("--velocity-half-life-s", type=float, default=None)
@click.option("--measurement-noise-std", type=float, default=None)
@click.option("--outlier-threshold", type=float, default=None)
@click.option("--tracker-fps", type=float, default=None)
@click.option("--notes", default="", metavar="S")
@click.option("--name", default=None, metavar="S",
              help="Save the new config under this name; without it, it is an unnamed copy of the source")
@click.pass_obj
def config_edit(
    obj: dict,
    global_registry: bool,
    config_id: str,
    alpha: float | None,
    beta: float | None,
    kappa: float | None,
    process_noise_std: float | None,
    process_noise_vel_std: float | None,
    velocity_half_life_s: float | None,
    measurement_noise_std: float | None,
    outlier_threshold: float | None,
    tracker_fps: float | None,
    notes: str,
    name: str | None,
    hand_wrist_min_confidence: float | None,
    smoother_limits: str | None,
    explain: str | None,
    **subject_settings: float | None,
) -> None:
    """Derive a new tracker config by overriding selected fields."""
    session_path = obj.get("session")

    if session_path is None and not global_registry:
        raise click.UsageError("Specify --session, --global, or both.")

    new_id = None

    kwargs = dict(
        alpha=alpha,
        beta=beta,
        kappa=kappa,
        process_noise_std=process_noise_std,
        process_noise_vel_std=process_noise_vel_std,
        velocity_half_life_s=velocity_half_life_s,
        measurement_noise_std=measurement_noise_std,
        outlier_threshold=outlier_threshold,
        tracker_fps=tracker_fps,
        notes=notes or None,
        name=name,
        is_named=bool(name),
        hand_wrist_min_confidence=hand_wrist_min_confidence,
        smoother_limits=smoother_limits,
        explain=explain,
        **subject_settings,
    )

    def edit(conn) -> str:
        if name and conn.execute("SELECT 1 FROM tracker_configs WHERE name = ?", (name,)).fetchone():
            raise ValueError(f"A tracker config named {name!r} exists already.")
        return edit_config(conn, config_id, **kwargs)

    if global_registry:
        registry = _open_registry(obj)
        try:
            new_id = edit(registry)
        except ValueError as exc:
            registry.close()
            raise click.ClickException(str(exc)) from exc
        finally:
            registry.close()

    if session_path is not None:
        session = _open_session(session_path)
        try:
            new_id = edit(session)
        except ValueError as exc:
            session.close()
            raise click.ClickException(str(exc)) from exc
        finally:
            session.close()

    click.echo(f"new tracker_config_id: {new_id}")


# ---------------------------------------------------------------------------
# config refresh-baseline
# ---------------------------------------------------------------------------


def _refresh_defaults(conn) -> tuple[bool, int]:
    """Refresh the baseline tracker config and add any bundled default
    skeletons this connection is missing. Returns (config_updated,
    n_skeletons_added)."""
    from posetrak.db.manage_skeleton import seed_default_skeletons

    updated = refresh_baseline_tracker_config(conn)

    # seed_default_skeletons() is INSERT OR IGNORE keyed by content hash, so
    # it only ever adds a skeleton this connection doesn't already have --
    # an older bundled default (a different hash, from before the YAML was
    # last changed) is left in place rather than replaced: skeletons are
    # content-addressed, and a capture_persons row may already point at that
    # exact ID, so nothing here deletes or overwrites an existing skeleton.
    before = conn.total_changes
    seed_default_skeletons(conn)
    n_added = conn.total_changes - before

    return updated, n_added


@config_group.command("refresh-baseline")
@click.option("--global", "global_registry", is_flag=True, default=False,
              help="Refresh the registry's baseline row instead of (or as "
                   "well as) a session's.")
@click.pass_obj
def config_refresh_baseline(obj: dict, global_registry: bool) -> None:
    """Backfill the checked-in baseline tracker config and default skeletons.

    A session's registry rows (baseline tracker config, default skeletons)
    are copied in once, at creation time, and never re-synced -- so a
    session created before either was last changed keeps its old values
    forever: an all-NULL/stale "factory defaults" tracker config, and
    missing whichever bundled default skeletons (Default male/female) were
    added or updated since. This updates the baseline config row in place
    and adds any bundled default skeleton the session doesn't already have
    -- an older skeleton already present (a different content hash) is left
    alone rather than replaced, since a person may already be pointing at
    its exact ID.

    Examples:

        posetrak --session tutorial1.db config refresh-baseline
        posetrak config refresh-baseline --global
    """
    session_path = obj.get("session")
    if session_path is None and not global_registry:
        raise click.UsageError("Specify --session, --global, or both.")

    if session_path is not None:
        session = _open_session(session_path)
        try:
            updated, n_added = _refresh_defaults(session)
        finally:
            session.close()
        click.echo(
            f"session {session_path}: "
            + ("baseline config refreshed, " if updated else "no baseline config row found, ")
            + (f"{n_added} default skeleton(s) added." if n_added else "skeletons already up to date.")
        )

    if global_registry:
        registry = _open_registry(obj)
        try:
            updated, n_added = _refresh_defaults(registry)
        finally:
            registry.close()
        click.echo(
            "registry: "
            + ("baseline config refreshed, " if updated else "no baseline config row found, ")
            + (f"{n_added} default skeleton(s) added." if n_added else "skeletons already up to date.")
        )
