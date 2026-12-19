# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Readable names of runs and timings: "<kind> <n>", numbered per capture and kind, never reused."""
import json
import re

WAND_SYNC = "Wand sync"
PERSON_TRACKING = "Person tracking"
# `tracking_runs.posetrak_version` of a calibration pose: poses fitted without the tracker, with no observation
# results. Whatever picks the newest tracking run by itself passes over these.
CALIBRATION_POSE_VERSION = "calibration pose"


def detection_run_kind(detector_type, config_json):
    """Kind word of a detection run: Pose, Dots, Markers (coded markers) or Detection."""
    if detector_type == "pose":
        return "Pose"
    if detector_type == "aruco":
        try:
            return "Dots" if "dot_detection" in (json.loads(config_json or "{}") or {}) else "Markers"
        except ValueError:
            return "Markers"
    return "Detection"


def dot_run_label(name, run_id, start, end, proposals):
    """Text naming a dot detection run in a run box: its name as the tree shows it, its range and its proposals.

    Args:
        name: ``detection_runs.name``; None for an unnamed run, shown by its id.
        run_id: ``detection_runs.id``.
        start: Start of the run's range in seconds, or None.
        end: End of the run's range in seconds, or None.
        proposals: Number of dot assignment proposals on the run.

    Returns:
        For example "Dots 4 \u00b7 1862\u20131932 s \u00b7 12 proposals".
    """
    parts = [name or f"detection run {run_id[:8]}"]
    if start is not None and end is not None:
        parts.append(f"{start:.0f}\u2013{end:.0f} s")
    parts.append(f"{proposals} proposals" if proposals else "no proposals yet")
    return " \u00b7 ".join(parts)


def _next_name(names, kind):
    pattern = re.compile(rf"{re.escape(kind)} (\d+)$")
    return f"{kind} {max((int(m.group(1)) for n in names if n and (m := pattern.match(n))), default=0) + 1}"


def next_detection_run_name(session, shot_id, trial_id, kind):
    """The next free "<kind> <n>" among all runs of the capture, so a name is unique in the capture
    whether or not its run belongs to a trial."""
    rows = session.execute("SELECT name FROM detection_runs WHERE shot_id = ?", (shot_id,)).fetchall()
    return _next_name([r[0] for r in rows], kind)


def next_sync_config_name(session, capture_id, kind=WAND_SYNC):
    """The next free "<kind> <n>" among the sync configurations of the capture."""
    rows = session.execute("SELECT name FROM sync_configs WHERE shot_id = ?", (capture_id,)).fetchall()
    return _next_name([r[0] for r in rows], kind)


def tracking_run_names(session, run_ids=None):
    """{run id: name} for tracking runs: the stored name, else "Person tracking <n>" by order of
    ``ran_at`` among the runs of the same trial (of the same sequence outside a trial)."""
    rows = session.execute(
        "SELECT id, name, ROW_NUMBER() OVER (PARTITION BY COALESCE(trial_id, observation_sequence_id) "
        "ORDER BY ran_at, rowid) FROM tracking_runs").fetchall()
    wanted = None if run_ids is None else set(run_ids)
    return {r[0]: r[1] or f"{PERSON_TRACKING} {r[2]}" for r in rows if wanted is None or r[0] in wanted}


def rename(session, table, row_id, name):
    """Set (or with a blank name clear) the stored name of a detection run, sync config or tracking run."""
    if table not in ("detection_runs", "sync_configs", "tracking_runs"):
        raise ValueError(f"Table {table} has no names")
    if not session.execute(f"UPDATE {table} SET name = ? WHERE id = ?", ((name or "").strip() or None, row_id)).rowcount:
        raise ValueError(f"No {table} row {row_id}")
    session.commit()
