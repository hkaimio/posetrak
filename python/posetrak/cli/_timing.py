# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Fine timing of the range a command works on, for the commands that need it."""

import click

from posetrak.db.sync_repository import finest_timing

quick_timing_option = click.option(
    "--quick-timing", is_flag=True,
    help="Do not time the range finely first; use the timing measured so far. By default a capture timed with a "
         "beacon that stays still gets fine timing for the range, which reads its videos once.")


def fine_timing(conn, capture_id, start_s, end_s, config_id, quick):
    """The timing to work with on a range, timed finely unless *quick*.

    Args:
        conn: The session.
        capture_id: ``captures.id``.
        start_s: Start of the range in seconds; None leaves the timing as it is.
        end_s: Its end.
        config_id: The timing the command would use otherwise.
        quick: The value of ``--quick-timing``.

    Returns:
        ``sync_configs.id``: the version with all fine stretches measured so far; None without a timing.
    """
    if quick or None in (start_s, end_s, config_id):
        return config_id and finest_timing(conn, config_id)
    from posetrak.analysis.fine_timing import timing_for_work

    shown = set()

    def progress(event):
        if event["camera"] not in shown:
            shown.add(event["camera"])
            click.echo(f"Fine timing: reading {event['camera']}, {event['blocks'] * 2} s of video", err=True)

    return timing_for_work(conn, capture_id, start_s, end_s, config_id, progress=progress,
                           say=lambda text: click.echo(text, err=True))
