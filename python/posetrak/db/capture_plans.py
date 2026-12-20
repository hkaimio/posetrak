# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Capture plans: named lists of topics a capture should contain (``capture_plans``).

A capture has one plan or none (``captures.plan_id``). In the capture web client each topic of the
capture's plan is a button; a press is a bookmark with the topic (``capture_bookmarks.plan_id`` and
``topic_id``). A topic is done in a capture once the capture has a bookmark with it that is not undone;
it can be pressed again any number of times.

A plan is written as YAML::

    name: Aikido pairs
    kind: shot_list            # shot_list | person_calibration | extrinsics_calibration | beacon
    topics:
      - {id: katate-dori, label: Katate-dori release, hint: 4 per side}
      - {id: kote-gaeshi, label: Kote-gaeshi}
      - {id: free-grips, label: Free grip changes, optional: true}

Topic fields: ``id`` (a slug unique within the plan; bookmarks refer to it), ``label`` (the button
text), ``hint`` (an optional short line under it), ``optional`` (true: shown dashed, never counted as
missing) and ``role`` (an optional machine meaning for later steps, such as
``extrinsics:floor_origin``). Other keys are refused, so that a misspelt field is not lost silently.

Rows are immutable: the id is the SHA-256 of the canonical JSON of name, kind and topics, so importing
the same plan again gives the same row, and an edited plan is a new row. The plans shipped with
Posetrak are in ``posetrak/data/capture_plans`` and are added to a database on first use.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Final

import yaml

from posetrak.db.capture_control import utc_now_iso

KINDS: Final[tuple[str, ...]] = ("shot_list", "person_calibration", "extrinsics_calibration", "beacon")
COLUMNS: Final[tuple[str, ...]] = ("id", "name", "kind", "content_json", "derived_from", "created_at")
_TOPIC_KEYS: Final[tuple[str, ...]] = ("id", "label", "hint", "optional", "role")
_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def normalize(doc: Any) -> dict[str, Any]:
    """Check a plan document and return its canonical form.

    Args:
        doc: The parsed YAML or JSON: a mapping with ``name``, ``kind`` and ``topics``.

    Returns:
        ``{"name", "kind", "topics"}``; a topic has ``id`` and ``label``, and ``hint``, ``optional``
        (only when true) and ``role`` only when set.

    Raises:
        ValueError: If the document is not a valid plan.
    """
    if not isinstance(doc, dict):
        raise ValueError("a plan is a mapping with name, kind and topics")
    unknown = set(doc) - {"name", "kind", "topics"}
    if unknown:
        raise ValueError(f"unknown plan fields: {', '.join(sorted(unknown))}")
    name = str(doc.get("name") or "").strip()
    if not name:
        raise ValueError("the plan has no name")
    kind = doc.get("kind")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    topics = doc.get("topics")
    if not isinstance(topics, list) or not topics:
        raise ValueError("the plan has no topics")
    out: list[dict[str, Any]] = []
    for i, t in enumerate(topics, 1):
        if not isinstance(t, dict):
            raise ValueError(f"topic {i} is not a mapping")
        unknown = set(t) - set(_TOPIC_KEYS)
        if unknown:
            raise ValueError(f"topic {i}: unknown fields {', '.join(sorted(unknown))}")
        tid, label = str(t.get("id") or ""), str(t.get("label") or "").strip()
        if not _SLUG.match(tid):
            raise ValueError(f"topic {i}: id {tid!r} must be a lower-case slug (letters, digits, - and _)")
        if any(o["id"] == tid for o in out):
            raise ValueError(f"topic id {tid!r} is used twice")
        if not label:
            raise ValueError(f"topic {tid!r} has no label")
        topic: dict[str, Any] = {"id": tid, "label": label}
        if str(t.get("hint") or "").strip():
            topic["hint"] = str(t["hint"]).strip()
        if t.get("optional"):
            topic["optional"] = True
        if str(t.get("role") or "").strip():
            topic["role"] = str(t["role"]).strip()
        out.append(topic)
    return {"name": name, "kind": kind, "topics": out}


def plan_id(plan: dict[str, Any]) -> str:
    """The id of a normalized plan: SHA-256 hex of the canonical JSON of its name, kind and topics."""
    canonical = json.dumps(
        {"name": plan["name"], "kind": plan["kind"], "topics": plan["topics"]},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_yaml(text: str) -> dict[str, Any]:
    """Parse and normalize a plan written as YAML.

    Raises:
        ValueError: If the text is not YAML or not a valid plan.
    """
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"not YAML: {exc}") from exc
    return normalize(doc)


def _row_to_plan(row: tuple[Any, ...]) -> dict[str, Any]:
    r = dict(zip(COLUMNS, row))
    return {
        "id": r["id"], "name": r["name"], "kind": r["kind"],
        "topics": json.loads(r["content_json"])["topics"],
        "derived_from": r["derived_from"], "created_at": r["created_at"],
    }


def add_plan(
    conn: sqlite3.Connection,
    plan: dict[str, Any],
    *,
    derived_from: str | None = None,
    created_at: str | None = None,
) -> str:
    """Add a plan to a registry or session database unless it is there already; the caller commits.

    Args:
        conn: The database.
        plan: A plan document; it is normalized first.
        derived_from: ``capture_plans.id`` of the plan it was edited from, or None.
        created_at: The row's creation time, for a copy of a row; None for now.

    Returns:
        The plan's id.

    Raises:
        ValueError: If the plan is not valid.
    """
    plan = normalize({k: plan[k] for k in ("name", "kind", "topics") if k in plan})
    pid = plan_id(plan)
    conn.execute(
        f"INSERT OR IGNORE INTO capture_plans ({', '.join(COLUMNS)}) VALUES (?, ?, ?, ?, ?, ?)",
        (pid, plan["name"], plan["kind"], json.dumps({"topics": plan["topics"]}, ensure_ascii=False),
         derived_from, created_at or utc_now_iso()),
    )
    return pid


def copy_plan(src: dict[str, Any], dst: sqlite3.Connection) -> str:
    """Add a plan as :func:`get_plan` returns it (or ``capture.json`` carries it) to *dst*, keeping its row.

    Raises:
        ValueError: If the plan is not valid or its id does not match its content.
    """
    pid = plan_id(normalize({k: src.get(k) for k in ("name", "kind", "topics")}))
    if src.get("id") != pid:
        raise ValueError(f"plan {src.get('id')!r} does not match its content (expected {pid})")
    return add_plan(dst, src, derived_from=src.get("derived_from"), created_at=src.get("created_at"))


def get_plan(conn: sqlite3.Connection, pid: str) -> dict[str, Any] | None:
    """The plan *pid* with its topics as a list; None if the database lacks it."""
    row = conn.execute(f"SELECT {', '.join(COLUMNS)} FROM capture_plans WHERE id = ?", (pid,)).fetchone()
    return None if row is None else _row_to_plan(tuple(row))


def list_plans(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Every plan of the database, by name and then age."""
    rows = conn.execute(f"SELECT {', '.join(COLUMNS)} FROM capture_plans ORDER BY name, created_at, id")
    return [_row_to_plan(tuple(r)) for r in rows]


def shipped_plans() -> list[dict[str, Any]]:
    """The plans shipped with Posetrak, normalized, each with its id."""
    pkg = importlib.resources.files("posetrak.data.capture_plans")
    plans = []
    for entry in sorted(pkg.iterdir(), key=lambda e: e.name):
        if entry.name.endswith(".yaml"):
            plan = parse_yaml(entry.read_text(encoding="utf-8"))
            plans.append({"id": plan_id(plan), **plan})
    return plans


def seed_shipped_plans(conn: sqlite3.Connection) -> list[str]:
    """Add the shipped plans a database lacks; the caller commits. Returns every shipped plan's id."""
    return [add_plan(conn, p) for p in shipped_plans()]


def import_plan_file(conn: sqlite3.Connection, path: Path, *, derived_from: str | None = None) -> str:
    """Add the plan of a YAML file to a database; the caller commits.

    Raises:
        ValueError: If the file is not a valid plan, or *derived_from* is not a plan of the database.
    """
    if derived_from is not None and get_plan(conn, derived_from) is None:
        raise ValueError(f"no plan {derived_from} to derive from")
    return add_plan(conn, parse_yaml(Path(path).read_text(encoding="utf-8")), derived_from=derived_from)


def set_capture_plan(conn: sqlite3.Connection, capture_id: str, plan: dict[str, Any] | None) -> None:
    """Give a capture a plan, copying the plan into the session; None leaves the capture without one.

    The caller commits.

    Raises:
        KeyError: If there is no capture *capture_id*.
        ValueError: If the plan is not valid.
    """
    pid = copy_plan(plan, conn) if plan is not None else None
    if not conn.execute("UPDATE captures SET plan_id = ? WHERE id = ?", (pid, capture_id)).rowcount:
        raise KeyError(capture_id)


def capture_plan(conn: sqlite3.Connection, capture_id: str) -> dict[str, Any] | None:
    """The plan of a capture; None if it has none."""
    row = conn.execute("SELECT plan_id FROM captures WHERE id = ?", (capture_id,)).fetchone()
    return get_plan(conn, row[0]) if row and row[0] else None


def topics_done(conn: sqlite3.Connection, capture_id: str) -> set[str]:
    """Ids of the capture's plan topics with at least one bookmark of the capture that is not undone.

    Only presses made under the capture's current plan count.
    """
    rows = conn.execute(
        "SELECT DISTINCT b.topic_id FROM capture_bookmarks b JOIN captures c ON c.id = b.capture_id "
        "WHERE b.capture_id = ? AND b.deleted = 0 AND b.topic_id IS NOT NULL AND b.plan_id = c.plan_id",
        (capture_id,),
    )
    return {r[0] for r in rows}
