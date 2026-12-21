# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""capture_control.py — DB access for remote capture control.

Two tables back the capture controller (see
docs/roadmap/features/camera-control/camera-control-design.md §4):

``control_endpoints``
    How a physical camera is controlled (registry table, also present in
    session databases). Cameras without a row are operated manually.

``capture_events``
    Session table with one row per camera per capture: when the start and
    stop commands were sent, executed and confirmed, and how trustworthy the
    confirmation is.

``capture_bookmarks``
    Session table of points in a capture's time marked while recording,
    with an optional note and an optional topic of the capture's plan;
    undone ones stay as tombstones.

All timestamps are ISO-8601 UTC strings on the controller clock.
"""

from __future__ import annotations

import datetime
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Final

CONTROL_METHODS: Final[tuple[str, ...]] = (
    "gopro_cohn",
    "gopro_ble",
    "insta360_ble",
    "adb",
    "ble_hid",
    "manual",
)
CONFIDENCE_LEVELS: Final[tuple[str, ...]] = ("confirmed", "commanded", "manual")
EVENT_STATUSES: Final[tuple[str, ...]] = ("ok", "failed", "operator_override")

_EVENT_TS_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "start_cmd_ts",
        "start_ack_ts",
        "start_confirm_ts",
        "stop_cmd_ts",
        "stop_ack_ts",
        "stop_confirm_ts",
    }
)


def utc_now_iso() -> str:
    """Return the current time as an ISO-8601 UTC string with millisecond precision."""
    now = datetime.datetime.now(datetime.timezone.utc)
    return now.isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class ControlEndpoint:
    """How one camera instance is controlled."""

    camera_instance_id: str
    method: str
    gopro_serial: str | None = None
    ble_mac: str | None = None
    wake_payload: bytes | None = None
    adb_serial: str | None = None
    notes: str | None = None


@dataclass(frozen=True)
class ControlCredential:
    """How to reach one camera over COHN on one WLAN (registry only; see registry_private_schema.sql)."""

    camera_instance_id: str
    ssid: str
    ip_address: str
    username: str
    password: str
    certificate: str


@dataclass(frozen=True)
class CaptureEvent:
    """Control-event log for one camera in one capture."""

    capture_id: str
    camera_instance_id: str
    confidence: str
    status: str
    start_cmd_ts: str | None = None
    start_ack_ts: str | None = None
    start_confirm_ts: str | None = None
    stop_cmd_ts: str | None = None
    stop_ack_ts: str | None = None
    stop_confirm_ts: str | None = None
    notes: str | None = None
    #: registry camera_modes.id the camera was armed with; None if no registry mode was used
    camera_mode_id: str | None = None
    #: JSON object of the settings the camera ended up with (or was asked to have)
    settings_json: str | None = None


def set_control_endpoint(conn: sqlite3.Connection, endpoint: ControlEndpoint) -> None:
    """Insert or replace the control endpoint of a camera instance.

    Raises
    ------
    ValueError
        If ``endpoint.method`` is not one of :data:`CONTROL_METHODS`.
    """
    if endpoint.method not in CONTROL_METHODS:
        raise ValueError(f"unknown control method {endpoint.method!r}")
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO control_endpoints "
            "(camera_instance_id, method, gopro_serial, ble_mac, wake_payload, adb_serial, notes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                endpoint.camera_instance_id,
                endpoint.method,
                endpoint.gopro_serial,
                endpoint.ble_mac,
                endpoint.wake_payload,
                endpoint.adb_serial,
                endpoint.notes,
            ),
        )


def get_control_endpoint(conn: sqlite3.Connection, camera_instance_id: str) -> ControlEndpoint | None:
    """Return the control endpoint of a camera instance, or None if it has none."""
    row = conn.execute(
        "SELECT camera_instance_id, method, gopro_serial, ble_mac, wake_payload, adb_serial, notes "
        "FROM control_endpoints WHERE camera_instance_id = ?",
        (camera_instance_id,),
    ).fetchone()
    return None if row is None else ControlEndpoint(*tuple(row))


def list_control_endpoints(conn: sqlite3.Connection) -> list[ControlEndpoint]:
    """Return all control endpoints ordered by camera instance id."""
    rows = conn.execute(
        "SELECT camera_instance_id, method, gopro_serial, ble_mac, wake_payload, adb_serial, notes "
        "FROM control_endpoints ORDER BY camera_instance_id"
    ).fetchall()
    return [ControlEndpoint(*tuple(r)) for r in rows]


def set_control_credential(conn: sqlite3.Connection, credential: ControlCredential) -> None:
    """Insert or replace the credentials of a camera on one WLAN."""
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO control_credentials "
            "(camera_instance_id, ssid, ip_address, username, password, certificate) VALUES (?, ?, ?, ?, ?, ?)",
            (
                credential.camera_instance_id,
                credential.ssid,
                credential.ip_address,
                credential.username,
                credential.password,
                credential.certificate,
            ),
        )


def list_control_credentials(conn: sqlite3.Connection, camera_instance_id: str) -> list[ControlCredential]:
    """The credentials of a camera, one per WLAN, ordered by SSID."""
    rows = conn.execute(
        "SELECT camera_instance_id, ssid, ip_address, username, password, certificate "
        "FROM control_credentials WHERE camera_instance_id = ? ORDER BY ssid",
        (camera_instance_id,),
    ).fetchall()
    return [ControlCredential(*tuple(r)) for r in rows]


def delete_control_credential(conn: sqlite3.Connection, camera_instance_id: str, ssid: str) -> bool:
    """Remove the credentials of a camera on one WLAN; return whether there were any."""
    with conn:
        cur = conn.execute(
            "DELETE FROM control_credentials WHERE camera_instance_id = ? AND ssid = ?", (camera_instance_id, ssid)
        )
    return cur.rowcount > 0


def upsert_capture_event(conn: sqlite3.Connection, event: CaptureEvent) -> None:
    """Insert a capture event, or update the existing row for the same camera and capture.

    Timestamp fields and notes that are None in *event* leave an existing value untouched,
    so the start and stop phases of a capture can be written separately. Empty notes ("")
    clear the existing ones.

    Raises
    ------
    ValueError
        If ``confidence`` or ``status`` is not an allowed value.
    """
    if event.confidence not in CONFIDENCE_LEVELS:
        raise ValueError(f"unknown confidence {event.confidence!r}")
    if event.status not in EVENT_STATUSES:
        raise ValueError(f"unknown status {event.status!r}")
    with conn:
        conn.execute(
            "INSERT INTO capture_events "
            "(capture_id, camera_instance_id, start_cmd_ts, start_ack_ts, start_confirm_ts, "
            " stop_cmd_ts, stop_ack_ts, stop_confirm_ts, confidence, status, notes, "
            " camera_mode_id, settings_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (capture_id, camera_instance_id) DO UPDATE SET "
            " start_cmd_ts = COALESCE(excluded.start_cmd_ts, start_cmd_ts), "
            " start_ack_ts = COALESCE(excluded.start_ack_ts, start_ack_ts), "
            " start_confirm_ts = COALESCE(excluded.start_confirm_ts, start_confirm_ts), "
            " stop_cmd_ts = COALESCE(excluded.stop_cmd_ts, stop_cmd_ts), "
            " stop_ack_ts = COALESCE(excluded.stop_ack_ts, stop_ack_ts), "
            " stop_confirm_ts = COALESCE(excluded.stop_confirm_ts, stop_confirm_ts), "
            " confidence = excluded.confidence, "
            " status = excluded.status, "
            " notes = NULLIF(COALESCE(excluded.notes, notes), ''), "
            " camera_mode_id = COALESCE(excluded.camera_mode_id, camera_mode_id), "
            " settings_json = COALESCE(excluded.settings_json, settings_json)",
            (
                event.capture_id,
                event.camera_instance_id,
                event.start_cmd_ts,
                event.start_ack_ts,
                event.start_confirm_ts,
                event.stop_cmd_ts,
                event.stop_ack_ts,
                event.stop_confirm_ts,
                event.confidence,
                event.status,
                event.notes,
                event.camera_mode_id,
                event.settings_json,
            ),
        )


def set_event_timestamp(
    conn: sqlite3.Connection,
    capture_id: str,
    camera_instance_id: str,
    field: str,
    ts: str | None = None,
) -> None:
    """Set one timestamp field of an existing capture event (default: now).

    Raises
    ------
    ValueError
        If *field* is not a timestamp column of ``capture_events``.
    KeyError
        If no event exists for the capture and camera.
    """
    if field not in _EVENT_TS_FIELDS:
        raise ValueError(f"not a capture_events timestamp field: {field!r}")
    with conn:
        cur = conn.execute(
            f"UPDATE capture_events SET {field} = ? WHERE capture_id = ? AND camera_instance_id = ?",
            (ts or utc_now_iso(), capture_id, camera_instance_id),
        )
    if cur.rowcount == 0:
        raise KeyError((capture_id, camera_instance_id))


def get_capture_events(conn: sqlite3.Connection, capture_id: str) -> list[CaptureEvent]:
    """Return the control events of a capture, ordered by camera instance id."""
    rows = conn.execute(
        "SELECT capture_id, camera_instance_id, confidence, status, start_cmd_ts, start_ack_ts, "
        "start_confirm_ts, stop_cmd_ts, stop_ack_ts, stop_confirm_ts, notes, camera_mode_id, settings_json "
        "FROM capture_events WHERE capture_id = ? ORDER BY camera_instance_id",
        (capture_id,),
    ).fetchall()
    return [CaptureEvent(*tuple(r)) for r in rows]


#: Columns of a ``capture_bookmarks`` row as functions here return them and ``capture.json`` lists them.
BOOKMARK_COLUMNS: Final[tuple[str, ...]] = (
    "id", "capture_id", "source", "pressed_utc", "pressed_ago_ms", "note", "created_by", "created_at",
    "updated_at", "deleted", "plan_id", "topic_id",
)


def add_bookmark(
    conn: sqlite3.Connection,
    capture_id: str,
    pressed_utc: str,
    *,
    pressed_ago_ms: int = 0,
    note: str | None = None,
    created_by: str | None = None,
    now: str | None = None,
    bookmark_id: str | None = None,
    plan_id: str | None = None,
    topic_id: str | None = None,
) -> dict[str, object]:
    """Add a bookmark stamped on the capture daemon's clock.

    Args:
        conn: The session database.
        capture_id: ``captures.id``.
        pressed_utc: When it was pressed, ISO 8601 UTC on the daemon's clock.
        pressed_ago_ms: How long before the daemon received it the press happened.
        note: Free text, or None.
        created_by: Who made it (``web:<client label>``, ``cli``), or None.
        now: The time the row is made; None for the current time.
        bookmark_id: The id a client made for the press (a UUID), or None for a new one.
        plan_id: ``capture_plans.id`` of the capture's plan, for a press of one of its topics; else None.
        topic_id: The topic pressed, or None for a plain bookmark.

    Returns:
        The new row, keyed by :data:`BOOKMARK_COLUMNS`.
    """
    now = now or utc_now_iso()
    row = {
        "id": bookmark_id or str(uuid.uuid4()), "capture_id": capture_id, "source": "daemon",
        "pressed_utc": pressed_utc,
        "pressed_ago_ms": int(pressed_ago_ms), "note": note or None, "created_by": created_by,
        "created_at": now, "updated_at": now, "deleted": 0, "plan_id": plan_id, "topic_id": topic_id,
    }
    with conn:
        conn.execute(
            f"INSERT INTO capture_bookmarks ({', '.join(BOOKMARK_COLUMNS)}) "
            f"VALUES ({', '.join('?' * len(BOOKMARK_COLUMNS))})",
            [row[c] for c in BOOKMARK_COLUMNS],
        )
    return row


def get_bookmark(conn: sqlite3.Connection, bookmark_id: str) -> dict[str, object] | None:
    """The bookmark *bookmark_id*, keyed by :data:`BOOKMARK_COLUMNS`; None if there is none."""
    row = conn.execute(
        f"SELECT {', '.join(BOOKMARK_COLUMNS)} FROM capture_bookmarks WHERE id = ?", (bookmark_id,)
    ).fetchone()
    return None if row is None else dict(zip(BOOKMARK_COLUMNS, tuple(row)))


def update_bookmark(
    conn: sqlite3.Connection,
    bookmark_id: str,
    *,
    note: str | None = None,
    delete: bool = False,
    now: str | None = None,
) -> dict[str, object]:
    """Change the note of a bookmark, or undo it.

    Undoing keeps the row as a tombstone (``deleted = 1``); it cannot be reversed.

    Args:
        conn: The session database.
        bookmark_id: ``capture_bookmarks.id``.
        note: The new note; "" clears it; None leaves it.
        delete: Undo the bookmark.
        now: The time of the change; None for the current time.

    Returns:
        The changed row.

    Raises:
        KeyError: If there is no such bookmark.
    """
    with conn:
        changed = conn.execute(
            "UPDATE capture_bookmarks SET note = CASE WHEN ? IS NULL THEN note ELSE NULLIF(?, '') END, "
            "deleted = MAX(deleted, ?), updated_at = ? WHERE id = ?",
            (note, note, int(delete), now or utc_now_iso(), bookmark_id),
        ).rowcount
    if not changed:
        raise KeyError(bookmark_id)
    return get_bookmark(conn, bookmark_id)  # type: ignore[return-value]


def list_bookmarks(conn: sqlite3.Connection, capture_id: str) -> list[dict[str, object]]:
    """The bookmarks of a capture, tombstones included, in the order they were pressed."""
    rows = conn.execute(
        f"SELECT {', '.join(BOOKMARK_COLUMNS)} FROM capture_bookmarks WHERE capture_id = ? "
        "ORDER BY pressed_utc, created_at, id",
        (capture_id,),
    ).fetchall()
    return [dict(zip(BOOKMARK_COLUMNS, tuple(r))) for r in rows]


def merge_bookmarks(conn: sqlite3.Connection, capture_id: str, bookmarks: list[dict[str, object]]) -> tuple[int, int]:
    """Merge bookmarks from another copy of a capture into it, by id; the caller commits.

    A bookmark with a new id is added. Of one already here, a tombstone deletes the local copy, a
    deleted local copy stays deleted, and a note fills only an empty local note.

    Args:
        conn: The session database.
        capture_id: ``captures.id`` the bookmarks belong to here.
        bookmarks: Rows keyed by :data:`BOOKMARK_COLUMNS` (``capture_id`` is ignored).

    Returns:
        (bookmarks added, bookmarks changed).
    """
    added = changed = 0
    for b in bookmarks:
        here = get_bookmark(conn, str(b["id"]))
        if here is None:
            row = {c: b.get(c) for c in BOOKMARK_COLUMNS} | {"capture_id": capture_id}
            row["pressed_ago_ms"] = row["pressed_ago_ms"] or 0
            row["deleted"] = int(bool(row["deleted"]))
            conn.execute(
                f"INSERT INTO capture_bookmarks ({', '.join(BOOKMARK_COLUMNS)}) "
                f"VALUES ({', '.join('?' * len(BOOKMARK_COLUMNS))})",
                [row[c] for c in BOOKMARK_COLUMNS],
            )
            added += 1
            continue
        deleted = int(bool(here["deleted"]) or bool(b.get("deleted")))
        note = here["note"] or b.get("note") or None
        if (deleted, note) != (here["deleted"], here["note"]):
            conn.execute(
                "UPDATE capture_bookmarks SET deleted = ?, note = ?, updated_at = MAX(updated_at, ?) WHERE id = ?",
                (deleted, note, b.get("updated_at") or here["updated_at"], here["id"]),
            )
            changed += 1
    return added, changed
