# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Giving a capture a camera calibration from a command: the confirmations are options."""

from __future__ import annotations

import sqlite3

import click

from posetrak.db.calibrations import UseRefused, plan_use, use_calibration

_FLAG = {"cameras_moved": "--cameras-not-moved", "replace": "--replace",
         "provisional": "--allow-provisional"}
_OPTIONS = (
    ("--cameras-not-moved", "Confirm that the cameras have not moved since the calibration was "
                            "made (needed when it was not calculated from the capture)."),
    ("--replace", "Replace the calibration the capture uses; its tracking runs keep that one."),
    ("--allow-provisional", "Confirm that a calibration based on an unverified lens calibration "
                            "may be used."),
)


def consent_options(command):
    """Add the options that answer the questions of giving a capture a calibration."""
    for name, text in reversed(_OPTIONS):
        command = click.option(name, is_flag=True, help=text)(command)
    return command


def give_capture(
    conn: sqlite3.Connection,
    capture_id: str,
    calibration_id: str,
    *,
    stored: bool = False,
    **consent: bool,
) -> None:
    """Make the capture use the calibration, or fail saying which option is missing.

    *stored* says that the command has just stored the calibration: a refusal then also
    says that it is kept and how to assign it. *consent* holds the values of
    :func:`consent_options`.
    """
    try:
        plan = use_calibration(conn, capture_id, calibration_id, **consent)
    except UseRefused as exc:
        flag = _FLAG.get(exc.code)
        lines = [str(exc)]
        if flag:
            lines.append(f"Pass {flag} to go on.")
        if stored:
            lines.append(f"The calibration {calibration_id} is stored in the session; capture "
                         f"{capture_id} is unchanged.")
            if flag:
                asked = plan_use(conn, capture_id, calibration_id)
                needed = [name for name, applies in zip(
                    ("--cameras-not-moved", "--replace", "--allow-provisional"),
                    (asked.ask_moved, asked.current is not None, asked.needs_consent)) if applies]
                lines.append(f"Assign it with: posetrak --session DB extrinsics use "
                             f"{calibration_id} --capture {capture_id} {' '.join(needed)}")
        raise click.ClickException("\n".join(lines)) from exc
    except (ValueError, sqlite3.Error) as exc:
        raise click.ClickException(str(exc)) from exc
    if plan.affected_runs:
        click.echo(f"Tracking runs that keep {plan.current.name}:")
        for run in plan.affected_runs:
            click.echo(f"  {run.describe()}")
