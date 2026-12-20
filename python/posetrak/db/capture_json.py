# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""``capture.json``: what a capture folder carries besides its videos.

The capture daemon writes ``capture.json`` next to ``manifest.json`` in a capture folder when
recording starts, and rewrites it whenever the capture's name, comments, camera events, videos
or bookmarks change. ``posetrak capture import`` reads it to rebuild the capture on another
computer with the same capture and video ids, merges its bookmarks by id and adds the capture's plan. The format is described in ``docs/capture-folder-format.md``.

The camera snapshot holds the rows of the registry tables that describe the capture's cameras
(instances, models, modes, readouts, lens calibrations). Credentials and network names are kept
in tables private to the registry and are never part of it.
"""

from __future__ import annotations

import base64
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from posetrak.db import capture_plans
from posetrak.db.capture_control import list_bookmarks

SCHEMA_ID = "posetrak.capture-folder.v1"
FILE_NAME = "capture.json"

#: Snapshot tables in the order their rows can be inserted, with each table's key column.
SNAPSHOT_TABLES: tuple[tuple[str, str], ...] = (
    ("camera_models", "id"),
    ("camera_modes", "id"),
    ("intrinsics_calibrations", "id"),
    ("camera_mode_readouts", "camera_mode_id"),
    ("camera_instances", "id"),
)
#: Columns left out of the snapshot: the undistortion maps are large and are rebuilt from the lens.
_LEFT_OUT = {"intrinsics_calibrations": ("undistort_mapx", "undistort_mapy")}
_EVENT_COLUMNS = (
    "camera_instance_id", "start_cmd_ts", "start_ack_ts", "start_confirm_ts", "stop_cmd_ts", "stop_ack_ts",
    "stop_confirm_ts", "confidence", "status", "notes", "camera_mode_id", "settings_json",
)


def _encode(value: Any) -> Any:
    return {"base64": base64.b64encode(value).decode("ascii")} if isinstance(value, bytes) else value


def _decode(value: Any) -> Any:
    if isinstance(value, dict) and set(value) == {"base64"}:
        return base64.b64decode(value["base64"])
    return value


def _row(sources: list[sqlite3.Connection], table: str, key: str, value: str) -> dict[str, Any] | None:
    """The row of *table* whose *key* is *value* in the first source that has it."""
    for conn in sources:
        cur = conn.execute(f"SELECT * FROM {table} WHERE {key} = ?", (value,))
        row = cur.fetchone()
        if row is not None:
            names = [d[0] for d in cur.description]
            return {n: _encode(v) for n, v in zip(names, row) if n not in _LEFT_OUT.get(table, ())}
    return None


def camera_snapshot(
    sources: list[sqlite3.Connection], instance_ids: set[str], mode_ids: set[str], lens_ids: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """The registry rows describing the given cameras, modes and lenses, with what they refer to.

    Args:
        sources: Databases to read the rows from, the first that has a row wins (the session, then
            the registry).
        instance_ids: ``camera_instances.id`` of the cameras.
        mode_ids: ``camera_modes.id`` of the modes they recorded in.
        lens_ids: ``intrinsics_calibrations.id`` of the lenses their videos use.

    Returns:
        Table name -> rows as column dicts; byte values as ``{"base64": ...}``. Rows that no source
        has are left out.
    """
    rows: dict[str, dict[str, dict[str, Any]]] = {t: {} for t, _ in SNAPSHOT_TABLES}

    def add(table: str, key: str, value: str | None) -> dict[str, Any] | None:
        if not value or value in rows[table]:
            return rows[table].get(value or "")
        row = _row(sources, table, key, value)
        if row is not None:
            rows[table][value] = row
        return row

    for i in sorted(instance_ids):
        row = add("camera_instances", "id", i)
        if row:
            add("camera_models", "id", row["camera_model_id"])
    for m in sorted(mode_ids):
        row = add("camera_modes", "id", m)
        if row:
            add("camera_models", "id", row["camera_model_id"])
            add("intrinsics_calibrations", "id", row.get("default_intrinsics_calibration_id"))
            add("camera_mode_readouts", "camera_mode_id", m)
    for lens in sorted(lens_ids):
        add("intrinsics_calibrations", "id", lens)
    return {t: list(r.values()) for t, r in rows.items()}


def build(
    session: sqlite3.Connection, capture_id: str, folder: Path, registry: sqlite3.Connection | None = None
) -> dict[str, Any]:
    """The ``capture.json`` content of a capture, from the session (and registry) it is in.

    Args:
        session: The session database holding the capture.
        capture_id: ``captures.id``.
        folder: The capture folder; videos outside it are not listed.
        registry: Where camera rows the session lacks are read from; None to read the session only.

    Returns:
        The document, ready for :func:`write`.

    Raises:
        ValueError: If the session has no capture *capture_id*.
    """
    cap = session.execute(
        "SELECT c.id, c.capture_number, c.label, c.notes, s.id, s.recorded_at, s.location, c.plan_id "
        "FROM captures c JOIN mocap_sessions s ON s.id = c.session_id WHERE c.id = ?", (capture_id,)
    ).fetchone()
    if cap is None:
        raise ValueError(f"no capture {capture_id} in the session")
    events = [
        dict(zip(_EVENT_COLUMNS, r)) for r in session.execute(
            f"SELECT {', '.join(_EVENT_COLUMNS)} FROM capture_events WHERE capture_id = ? ORDER BY camera_instance_id",
            (capture_id,),
        )
    ]
    videos: dict[str, list[dict[str, Any]]] = {}
    instances = {e["camera_instance_id"] for e in events}
    modes = {e["camera_mode_id"] for e in events if e["camera_mode_id"]}
    lenses: set[str] = set()
    root = Path(folder).resolve()
    for vid, instance, path, sha, mode, lens in session.execute(
        "SELECT id, camera_instance_id, file_path, sha256, camera_mode_id, intrinsics_calibration_id "
        "FROM capture_videos WHERE shot_id = ? ORDER BY file_path", (capture_id,)
    ):
        try:
            relative = Path(path).resolve().relative_to(root)
        except ValueError:
            continue  # a file outside the folder does not travel with it
        if len(relative.parts) < 2:
            continue
        videos.setdefault(relative.parts[0], []).append(
            {"id": vid, "camera_instance_id": instance, "file": "/".join(relative.parts[1:]), "sha256": sha}
        )
        instances.add(instance)
        modes.update([mode] if mode else [])
        lenses.update([lens] if lens else [])
    sources = [session] + ([registry] if registry is not None else [])
    doc: dict[str, Any] = {
        "schema": SCHEMA_ID,
        "capture": {"id": cap[0], "number": cap[1], "label": cap[2] or "", "notes": cap[3] or "", "plan_id": cap[7]},
        "session": {"id": cap[4], "recorded_at": cap[5], "location": cap[6] or ""},
        "videos": videos,
        "events": events,
        "cameras": camera_snapshot(sources, instances, modes, lenses),
        "bookmarks": [
            {k: v for k, v in b.items() if k != "capture_id"} for b in list_bookmarks(session, capture_id)
        ],
    }
    # Every plan a bookmark or the capture names, so that the topics can be read wherever the folder goes.
    plan_ids = {cap[7]} | {b["plan_id"] for b in doc["bookmarks"]}
    doc["plans"] = [p for i in sorted(x for x in plan_ids if x) if (p := capture_plans.get_plan(session, i))]
    return doc


def write(folder: Path, doc: dict[str, Any]) -> Path:
    """Write *doc* as the folder's ``capture.json`` through a temporary file, so a reader never sees half of it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / FILE_NAME
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read(folder: Path) -> dict[str, Any] | None:
    """The folder's ``capture.json``; None if it has none.

    Raises:
        ValueError: If the file cannot be read or is not of schema :data:`SCHEMA_ID`.
    """
    path = Path(folder) / FILE_NAME
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: unreadable ({exc})") from exc
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_ID:
        raise ValueError(f"{path}: not a {SCHEMA_ID} document")
    if not isinstance(doc.get("capture"), dict) or not doc["capture"].get("id"):
        raise ValueError(f"{path}: no capture id")
    return doc


def video_ids(doc: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """(camera label, file path relative to the camera's folder) -> the video's entry."""
    return {(label, v["file"]): v for label, entries in (doc.get("videos") or {}).items() for v in entries}


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def _has(conn: sqlite3.Connection | None, table: str, key: str, value: Any) -> bool:
    return conn is not None and conn.execute(f"SELECT 1 FROM {table} WHERE {key} = ?", (value,)).fetchone() is not None


def _insert(conn: sqlite3.Connection, table: str, row: dict[str, Any]) -> None:
    cols = [c for c in row if c in _columns(conn, table)]
    conn.execute(
        f"INSERT OR IGNORE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
        [_decode(row[c]) for c in cols],
    )


def add_snapshot_cameras(
    session: sqlite3.Connection, registry: sqlite3.Connection | None, doc: dict[str, Any], *, to_registry: bool = False
) -> list[str]:
    """Add the snapshot's camera rows that the session lacks to the session.

    Every such row is added, also one the registry has, so that a camera the registry lacks finds
    the model or mode it refers to in the session. A row is never changed. The caller commits.

    Args:
        session: The destination session.
        registry: The destination registry, or None.
        doc: A ``capture.json`` document.
        to_registry: Also add the rows the registry lacks to the registry (the caller commits it).

    Returns:
        One line per added row that the registry lacks, ``table key``, with ``(registry)`` for rows
        added to the registry.

    Raises:
        ValueError: If *to_registry* is asked without a registry.
    """
    if to_registry and registry is None:
        raise ValueError("there is no registry to add the cameras to")
    added = []
    snapshot = doc.get("cameras") or {}
    for conn in (session, registry if to_registry else None):
        if conn is not None:
            if not conn.in_transaction:
                conn.execute("BEGIN")
            conn.execute("PRAGMA defer_foreign_keys = ON")  # a mode and its lens refer to each other
    for table, key in SNAPSHOT_TABLES:
        for row in snapshot.get(table) or []:
            value = row.get(key)
            in_registry = _has(registry, table, key, value)
            if not _has(session, table, key, value):
                _insert(session, table, row)
                if not in_registry:
                    added.append(f"{table} {value}")
            if to_registry and not in_registry:
                _insert(registry, table, row)
                added.append(f"{table} {value} (registry)")
    return added


def add_events(session: sqlite3.Connection, capture_id: str, doc: dict[str, Any]) -> int:
    """Add the document's camera events the capture lacks; return how many. The caller commits."""
    cols = [c for c in _EVENT_COLUMNS if c in _columns(session, "capture_events")]
    count = 0
    for event in doc.get("events") or []:
        count += session.execute(
            f"INSERT OR IGNORE INTO capture_events (capture_id, {', '.join(cols)}) "
            f"VALUES (?, {', '.join('?' * len(cols))})",
            [capture_id] + [event.get(c) for c in cols],
        ).rowcount
    return count


def add_plans(session: sqlite3.Connection, capture_id: str, doc: dict[str, Any]) -> dict[str, Any] | None:
    """Add the document's plans to the session and give the capture its plan unless it has one; the caller commits.

    A plan chosen for the capture on this computer is kept.

    Args:
        session: The destination session.
        capture_id: ``captures.id`` of the imported capture.
        doc: A ``capture.json`` document.

    Returns:
        The capture's plan after the import; None if it has none.

    Raises:
        ValueError: If a plan's id does not match its content.
    """
    for plan in doc.get("plans") or []:
        capture_plans.copy_plan(plan, session)
    pid = (doc.get("capture") or {}).get("plan_id")
    if pid and capture_plans.get_plan(session, pid) is not None:
        session.execute("UPDATE captures SET plan_id = COALESCE(plan_id, ?) WHERE id = ?", (pid, capture_id))
    return capture_plans.capture_plan(session, capture_id)
