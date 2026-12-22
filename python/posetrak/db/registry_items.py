# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Registry rows that move between computers: export and import, and duplicates and merging of camera rows.

Camera models, modes, cameras and lens calibrations have globally unique ids, so a row copied from one
computer to another stays the same row. Two computers that each *register* the same camera give it two ids,
though, and nothing recorded with one id matches the other. This module writes rows to a file and reads them
with their ids, points out rows that probably describe the same thing, and merges such rows.

A merge deletes the replaced row from the registry and keeps its id in ``superseded_ids``: whatever lists or
searches cameras then sees one row without having to know about merging, and a lookup by the old id is
answered through :func:`posetrak.db.db.current_id`. Sessions carry their own copies of the camera rows, so an
older session keeps its ids and is never rewritten.

Marker bodies (the geometry of props) move in the same file. Their id is the hash of their content, so two
computers that import one definition agree on its id and there is nothing to merge.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import math
import os
import re
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from posetrak.db.capture_json import (
    _LEFT_OUT, SCHEMA_ID as CAPTURE_SCHEMA_ID, SNAPSHOT_TABLES, _decode, _encode, camera_snapshot,
)
from posetrak.db.db import current_id, resolve_id_prefix

SCHEMA_ID = "posetrak.registry-items.v1"

MODELS, MODES, CAMERAS, LENSES = "camera_models", "camera_modes", "camera_instances", "intrinsics_calibrations"
READOUTS, ENDPOINTS, CREDENTIALS = "camera_mode_readouts", "control_endpoints", "control_credentials"
BODIES = "marker_body_definitions"
#: What a row of each mergeable table is called in messages; also the option of ``registry merge``.
KINDS = {MODELS: "model", MODES: "mode", CAMERAS: "camera", LENSES: "lens"}
#: (table, key) of everything a file can hold, in insertion order.
_ITEM_TABLES = (*SNAPSHOT_TABLES, (BODIES, "id"))
_KEYS = dict(_ITEM_TABLES)
#: table -> column -> the table whose id it holds
_REFERENCES = {
    MODES: {"camera_model_id": MODELS, "default_intrinsics_calibration_id": LENSES},
    CAMERAS: {"camera_model_id": MODELS},
    LENSES: {"camera_mode_id": MODES},
    READOUTS: {"camera_mode_id": MODES},
}
#: 119.88 and 120 fps are one nominal rate, 24 and 25 fps are not.
_FPS_TOLERANCE = 0.002

Snapshot = Mapping[str, list[dict[str, Any]]]


class RegistryItemsError(ValueError):
    """Rows cannot be exported, imported or merged as asked; nothing was written."""


# ---------------------------------------------------------------------------
# Reading rows
# ---------------------------------------------------------------------------


def _rows(conn: sqlite3.Connection, table: str, where: str = "1", params: tuple = ()) -> list[dict[str, Any]]:
    """Rows of *table* as column dicts, without the undistortion maps."""
    names = [r[1] for r in conn.execute(f"PRAGMA table_info({table})") if r[1] not in _LEFT_OUT.get(table, ())]
    cursor = conn.execute(f"SELECT {', '.join(names)} FROM {table} WHERE {where}", params)  # noqa: S608
    return [dict(zip(names, r)) for r in cursor]


def _get(conn: sqlite3.Connection, table: str, row_id: str | None) -> dict[str, Any] | None:
    found = _rows(conn, table, f"{_KEYS[table]} = ?", (row_id,)) if row_id else []
    return found[0] if found else None


def _model_name(model: Mapping[str, Any] | None) -> str:
    model = model or {}
    return f"{model.get('manufacturer') or ''} {model.get('model_name') or ''}".strip() or "unnamed model"


def describe(conn: sqlite3.Connection, table: str, row: Mapping[str, Any]) -> str:
    """A row in words with the start of its id, for messages.

    Args:
        conn: Where the row's camera model is read from.
        table: The row's table.
        row: The row as a column dict.

    Returns:
        Such as ``camera cam1 (Maker Model, serial 123, id 0a4b0901)``.
    """
    short = f"id {str(row['id'])[:8]}"
    if table == MODELS:
        return f"model {_model_name(row)} ({short})"
    if table == LENSES:
        rms = "rms unknown" if row.get("rms_error") is None else f"rms {row['rms_error']:.3f} px"
        matrix = "with the raw image's matrix" if row.get("matrix_original") else "one matrix only"
        return f"lens {row.get('calibration_tool') or '?'} {str(row['calibrated_at'])[:10]} ({rms}, {matrix}, {short})"
    model = _model_name(_get(conn, MODELS, row["camera_model_id"]))
    if table == CAMERAS:
        return f"camera {row['label']} ({model}, serial {row.get('serial_number') or 'not recorded'}, {short})"
    words = [f"{row['width_px']}x{row['height_px']} {row['nominal_fps']:g} fps"]
    words += [f"\"{row[c]}\"" for c in ("name", "notes") if row.get(c)] + [row.get("capture_settings") or ""]
    return f"mode {' '.join(w for w in words if w)} ({model}, {short})"


# ---------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------


def _norm(text: str | None) -> str:
    return re.sub(r"[\W_]+", "", (text or "").casefold())


def _same_model(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None) -> bool:
    """Whether two camera model rows name one model; an unknown manufacturer fits any."""
    if not a or not b or not _norm(a.get("model_name")) or _norm(a["model_name"]) != _norm(b.get("model_name")):
        return False
    makers = {_norm(a.get("manufacturer")), _norm(b.get("manufacturer"))} - {""}
    return len(makers) < 2


def _same_format(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Whether two mode rows have one known resolution and nominal rate and no differing capture settings."""
    if not (a["width_px"] and a["height_px"] and a["nominal_fps"]):
        return False
    if (a["width_px"], a["height_px"]) != (b["width_px"], b["height_px"]) or not math.isclose(
            a["nominal_fps"], b["nominal_fps"], rel_tol=_FPS_TOLERANCE):
        return False
    settings = [json.loads(m["capture_settings"]) for m in (a, b) if m.get("capture_settings")]
    return len(settings) < 2 or settings[0] == settings[1]


def duplicates(
    conn: sqlite3.Connection, table: str, row: Mapping[str, Any], models: Mapping[str, Mapping[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Rows of *table* under another id that probably describe the same thing as *row*.

    A camera matches by serial number, a model by manufacturer and name (case, spaces and punctuation
    aside), a mode by its model, resolution and nominal rate. Two modes of one model with different names,
    or modes with different capture settings, are meant to be different.

    Args:
        conn: A registry (or session) database.
        table: ``camera_models``, ``camera_modes`` or ``camera_instances``.
        row: The row, which need not be stored.
        models: Camera models by id that *conn* lacks, for the model of a mode that is not stored.

    Returns:
        The matching rows as column dicts.
    """
    others = [r for r in _rows(conn, table) if r["id"] != row.get("id")]
    if table == CAMERAS:
        serial = (row.get("serial_number") or "").strip()
        return [r for r in others if serial and (r["serial_number"] or "").strip() == serial]
    if table == MODELS:
        return [r for r in others if _same_model(r, row)]
    mine = row["camera_model_id"]
    model = _get(conn, MODELS, mine) or (models or {}).get(mine)

    def same(other: Mapping[str, Any]) -> bool:
        if other["camera_model_id"] == mine:
            names = {other.get("name"), row.get("name")}
            return _same_format(other, row) and (None in names or len(names) == 1)
        return _same_format(other, row) and _same_model(_get(conn, MODELS, other["camera_model_id"]), model)

    return [r for r in others if same(r)]


def _warning(conn: sqlite3.Connection, table: str, text: str, other: Mapping[str, Any]) -> str:
    return (f"{text} is probably the same as {describe(conn, table, other)}. If so, keep one id: "
            f"posetrak registry merge --{KINDS[table]} OTHER_ID=ID_TO_KEEP")


def duplicate_warnings(conn: sqlite3.Connection, table: str, row_id: str) -> list[str]:
    """One line per probable duplicate of a stored row; see :func:`duplicates`."""
    row = _get(conn, table, row_id)
    return [_warning(conn, table, describe(conn, table, row), o) for o in duplicates(conn, table, row)] if row else []


def snapshot_warnings(registry: sqlite3.Connection, snapshot: Snapshot) -> list[str]:
    """One line per row of a camera snapshot that the registry probably has under another id.

    Args:
        registry: The registry, before any row of the snapshot is added to it.
        snapshot: Table name -> rows, as in the ``cameras`` of capture.json.

    Returns:
        The warnings; none for a row the registry has or has merged into another.
    """
    models = {m["id"]: m for m in snapshot.get(MODELS) or []}
    lines = []
    for table in (MODELS, MODES, CAMERAS):
        for row in snapshot.get(table) or []:
            if _get(registry, table, current_id(registry, table, row["id"])):
                continue
            text = f"{KINDS[table]} {row.get('label') or row.get('name') or row.get('model_name') or ''}".strip()
            lines += [_warning(registry, table, f"{text} (new here, id {row['id'][:8]})", o)
                      for o in duplicates(registry, table, row, models)]
    return lines


# ---------------------------------------------------------------------------
# Export and import
# ---------------------------------------------------------------------------


def export_items(registry: sqlite3.Connection, picks: Iterable[tuple[str, str]] = ()) -> dict[str, Any]:
    """The document that carries camera rows and marker bodies to another registry with their ids.

    Args:
        registry: The registry to read.
        picks: (table, id) of what to export. A model brings its modes, their lenses and its cameras; a
            lens its mode and model; a mode or camera its model. Empty exports every camera row and marker body.

    Returns:
        The document, for :func:`write_items`. Undistortion maps and credentials are not in it.
    """
    picks = list(picks) or [(t, r["id"]) for t in (MODELS, BODIES) for r in _rows(registry, t)]
    bodies = {i for table, i in picks if table == BODIES}
    chosen: dict[str, set[str]] = {t: {i for table, i in picks if table == t} for t in KINDS}
    for model in chosen[MODELS]:
        chosen[MODES] |= {r["id"] for r in _rows(registry, MODES, "camera_model_id = ?", (model,))}
        chosen[CAMERAS] |= {r["id"] for r in _rows(registry, CAMERAS, "camera_model_id = ?", (model,))}
        for mode in chosen[MODES]:
            chosen[LENSES] |= {r["id"] for r in _rows(registry, LENSES, "camera_mode_id = ?", (mode,))}
    chosen[MODES] |= {_get(registry, LENSES, i)["camera_mode_id"] for i in chosen[LENSES]}
    cameras = camera_snapshot([registry], chosen[CAMERAS], chosen[MODES], chosen[LENSES])
    have = {m["id"] for m in cameras[MODELS]}
    cameras[MODELS] += [_get(registry, MODELS, i) for i in sorted(chosen[MODELS] - have)]
    return {"schema": SCHEMA_ID, "cameras": cameras,
            "marker_bodies": [_get(registry, BODIES, i) for i in sorted(bodies)]}


def write_items(path: Path, document: Mapping[str, Any]) -> None:
    """Write an export document through a temporary file, so that a reader never sees half of it."""
    path = Path(path)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(partial, path)


def _is_database(path: Path) -> bool:
    with contextlib.suppress(OSError), Path(path).open("rb") as stream:
        return stream.read(16) == b"SQLite format 3\0"
    return False


def _database_items(path: Path) -> Snapshot:
    """The camera rows of the database at *path*, opened read only, by table.

    A session's copy of a camera mode is stored without its default lens; the column is then left out,
    so that it does not count as another value than the registry's.
    """
    try:
        with contextlib.closing(sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)) as conn:
            have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            return {table: [{c: v for c, v in row.items()
                             if c != "default_intrinsics_calibration_id" or v is not None}
                            for row in _rows(conn, table)]
                    for table, _ in SNAPSHOT_TABLES if table in have}
    except sqlite3.Error as exc:
        raise RegistryItemsError(f"{path}: unreadable ({exc})") from exc


def read_items(path: Path) -> Snapshot:
    """The rows of an export file, or the camera rows of a ``capture.json`` or a session database, by table.

    Raises:
        RegistryItemsError: If the file is unreadable, of neither schema, a row lacks its key, or a marker
            body's id is not the hash of its content.
    """
    if _is_database(path):
        return _database_items(path)
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RegistryItemsError(f"{path}: unreadable ({exc})") from exc
    if not isinstance(document, dict) or document.get("schema") not in (SCHEMA_ID, CAPTURE_SCHEMA_ID):
        raise RegistryItemsError(f"{path}: neither a {SCHEMA_ID} nor a {CAPTURE_SCHEMA_ID} document")
    rows = document.get("cameras")
    if isinstance(rows, dict) and document["schema"] == SCHEMA_ID:
        rows = {**rows, BODIES: document.get("marker_bodies") or []}
    if not isinstance(rows, dict) or not all(
            isinstance(row, dict) and isinstance(row.get(key), str)
            for table, key in _ITEM_TABLES for row in rows.get(table) or []):
        raise RegistryItemsError(f"{path}: its rows are incomplete")
    for body in rows.get(BODIES) or []:
        if hashlib.sha256(str(body.get("yaml_content")).encode("utf-8")).hexdigest() != body["id"]:
            raise RegistryItemsError(
                f"{path}: marker body {body['id'][:8]} was changed; its id does not fit its content")
    return rows


def follow_references(registry: sqlite3.Connection, table: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """*row* of *table* with every id of a merged row replaced by the id that row was merged into."""
    references = _REFERENCES.get(table, {})
    return {c: current_id(registry, references[c], v) if c in references else v for c, v in row.items()}


def insert_rows(registry: sqlite3.Connection, snapshot: Snapshot) -> tuple[list[tuple[str, str]], list[str]]:
    """Add the snapshot's rows the registry lacks, with their ids. The caller commits.

    A row that was merged into another here is skipped, and a new row that refers to such a row refers to
    the one that replaced it. A row the registry has is never changed.

    Args:
        registry: The destination registry, with foreign keys deferred or a snapshot in insertion order.
        snapshot: Table name -> rows.

    Returns:
        (table, key) of each added row, and one line per row that the registry has with other values.

    Raises:
        RegistryItemsError: If a row does not fit, such as a second mode of a model with the same name.
    """
    added, differing = [], []
    for table, key in _ITEM_TABLES:
        columns = {r[1] for r in registry.execute(f"PRAGMA table_info({table})")}
        for source in snapshot.get(table) or []:
            row = follow_references(registry, table, {c: _decode(v) for c, v in source.items() if c in columns})
            if table in KINDS and current_id(registry, table, row[key]) != row[key]:
                continue
            present = _get(registry, table, row[key])
            if present is not None:
                other = sorted(c for c, v in row.items() if c in present and present[c] != v)
                if other:
                    differing.append(f"{table} {row[key]}: kept as it is here; the file has another {', '.join(other)}")
                continue
            try:
                registry.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                                 list(row.values()))
            except sqlite3.IntegrityError as exc:
                raise RegistryItemsError(f"{table} {row[key]} cannot be added to the registry: {exc}") from exc
            added.append((table, row[key]))
    return added, differing


# ---------------------------------------------------------------------------
# Merging
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Match:
    """Two rows taken for one: *old* is merged into *new*."""

    table: str
    old: str
    new: str
    text: str  # both rows in words
    reason: str  # why they match
    confirmed: bool  # named by the caller, not only proposed

    @property
    def option(self) -> str:
        """The command line option that confirms the match."""
        return f"--{KINDS[self.table]} {self.old[:8]}={self.new[:8]}"


@dataclass
class MergeResult:
    """What a merge did, or would do."""

    matches: list[Match] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)  # every row added, changed or deleted, in order
    questions: list[str] = field(default_factory=list)  # rows with no single match

    @property
    def undecided(self) -> bool:
        return bool(self.questions) or any(not m.confirmed for m in self.matches)


def _lens_model(row: Mapping[str, Any]) -> tuple:
    """What a lens row says about the raw image: distortion model, matrix, coefficients."""
    from posetrak.db.intrinsics import resolve_intrinsics

    lens = resolve_intrinsics(row)
    values = [float(v) for v in (*lens["K_orig"].ravel(), *lens["dist"].ravel())]
    while len(values) > 13 and values[-1] == 0:  # a longer list of coefficients that ends in zeros
        values.pop()
    return row["distortion_model"], values


def _same_lens(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    (kind_a, va), (kind_b, vb) = _lens_model(a), _lens_model(b)
    return kind_a == kind_b and len(va) == len(vb) and all(
        math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) for x, y in zip(va, vb))


def _completeness(row: Mapping[str, Any]) -> int:
    return sum(row.get(c) is not None for c in ("matrix_original", "rms_error", "image_width"))


class _Merge:
    """One merge on a registry connection inside the caller's transaction."""

    def __init__(self, conn: sqlite3.Connection, pairs: Iterable[tuple[str, str, str]], separate: Iterable[str]):
        self.conn, self.result = conn, MergeResult()
        self.given: dict[str, dict[str, str]] = {t: {} for t in KINDS}
        for table, old, new in pairs:
            old, new = self._resolve(table, old), self._resolve(table, new)
            if old == new:
                continue  # merged before
            if self.given[table].setdefault(old, new) != new:
                raise RegistryItemsError(f"{KINDS[table]} {old[:8]} is given two rows to merge into")
        for table, chosen in self.given.items():
            if set(chosen) & set(chosen.values()):
                raise RegistryItemsError(f"a {KINDS[table]} is both merged and kept")
        self.separate = {self._find(i) for i in separate}

    def _resolve(self, table: str, prefix: str) -> str:
        try:
            return resolve_id_prefix(self.conn, table, prefix)
        except ValueError as exc:
            raise RegistryItemsError(str(exc)) from exc

    def _find(self, prefix: str) -> str:
        for table in KINDS:
            with contextlib.suppress(ValueError):
                return resolve_id_prefix(self.conn, table, prefix)
        raise RegistryItemsError(f"no camera row has the id {prefix}")

    def _match(self, table: str, old: str, new: str, reason: str) -> None:
        rows = [_get(self.conn, table, i) for i in (old, new)]
        text = " -> ".join(describe(self.conn, table, r) for r in rows)
        self.result.matches.append(Match(table, old, new, text, reason, old in self.given[table]))

    def _pairs(self, table: str) -> dict[str, str]:
        return {m.old: m.new for m in self.result.matches if m.table == table}

    def _propose(self, table: str, old_rows: list[dict], new_rows: list[dict], fits) -> None:
        """Propose the only fitting new row of each old one; ask where a match is not one to one."""
        found = {}
        for old in old_rows:
            if old["id"] not in self.given[table] and old["id"] not in self.separate:
                found[old["id"]] = (old, [(n, why) for n in new_rows if (why := fits(old, n))])
        for old, options in found.values():
            shared = len(options) == 1 and (
                sum(options[0][0]["id"] in [n["id"] for n, _ in o] for _, o in found.values()) > 1
                or options[0][0]["id"] in self.given[table].values())
            if len(options) == 1 and not shared:
                self._match(table, old["id"], options[0][0]["id"], options[0][1])
            elif options:
                self.result.questions.append(
                    f"{describe(self.conn, table, old)} fits "
                    + " and ".join(describe(self.conn, table, n) for n, _ in options)
                    + (", which another one fits too" if shared else "")
                    + f": choose with --{KINDS[table]} {old['id'][:8]}=ID, or --separate {old['id'][:8]}")

    def run(self, kept_models: set[str]) -> MergeResult:
        """Match and merge; *kept_models* are the models whose ids win where the caller named none."""
        for old, new in self.given[MODELS].items():
            self._match(MODELS, old, new, "given")
        models = _rows(self.conn, MODELS)
        self._propose(MODELS, [m for m in models if m["id"] not in kept_models],
                      [m for m in models if m["id"] in kept_models],
                      lambda o, n: "same manufacturer and model name" if _same_model(o, n) else "")
        to_model = self._pairs(MODELS)
        for table in (MODES, CAMERAS):
            for old, new in self.given[table].items():
                a, b = _get(self.conn, table, old), _get(self.conn, table, new)
                if to_model.get(a["camera_model_id"], a["camera_model_id"]) != b["camera_model_id"]:
                    raise RegistryItemsError(
                        f"{describe(self.conn, table, a)} and {describe(self.conn, table, b)} are of different "
                        "camera models; if the models are the same, merge them with --model OLD=NEW too")
                if table == CAMERAS and a["serial_number"] and b["serial_number"] and \
                        a["serial_number"] != b["serial_number"]:
                    raise RegistryItemsError(f"{describe(self.conn, table, a)} and {describe(self.conn, table, b)} "
                                             "have different serial numbers: they are two cameras")
                self._match(table, old, new, "given")
        for old, new in to_model.items():
            mine, theirs = ([_rows(self.conn, t, "camera_model_id = ?", (m,)) for t in (MODES, CAMERAS)]
                            for m in (old, new))
            self._propose(MODES, mine[0], theirs[0],
                          lambda o, n: "same resolution and frame rate" if _same_format(o, n) else "")
            self._propose(CAMERAS, mine[1], theirs[1], self._camera_fits)
        for table in (MODES, CAMERAS, MODELS):
            for old, new in self._pairs(table).items():
                self._retire(table, old, new)
        self._lenses(set(self._pairs(MODES).values()))
        for table in (*KINDS, READOUTS, ENDPOINTS, CREDENTIALS):
            if self.conn.execute(f"PRAGMA foreign_key_check({table})").fetchone():
                raise RegistryItemsError(f"the merge would leave {table} rows that refer to a missing row")
        return self.result

    @staticmethod
    def _camera_fits(old: Mapping[str, Any], new: Mapping[str, Any]) -> str:
        if old["serial_number"] and new["serial_number"]:
            return "same serial number" if old["serial_number"] == new["serial_number"] else ""
        return "same label, serial number not recorded on both" if _norm(old["label"]) == _norm(new["label"]) else ""

    def _lenses(self, modes: set[str]) -> None:
        """Merge the lens rows named by the caller and propose the copies among the lenses of *modes*."""
        for old, new in self.given[LENSES].items():
            a, b = _get(self.conn, LENSES, old), _get(self.conn, LENSES, new)
            if a["camera_mode_id"] != b["camera_mode_id"] or not _same_lens(a, b):
                raise RegistryItemsError(f"{describe(self.conn, LENSES, a)} and {describe(self.conn, LENSES, b)} are "
                                         "different calibrations or of different modes; both are kept")
            self._match(LENSES, old, new, "given")
        for mode in sorted(modes):
            rows = [r for r in _rows(self.conn, LENSES, "camera_mode_id = ?", (mode,))
                    if r["id"] not in self.given[LENSES] and r["id"] not in self.separate]
            rows.sort(key=lambda r: (-_completeness(r), r["calibrated_at"]))
            for i, row in enumerate(rows):
                best = next((r for r in rows[:i] if _same_lens(r, row)), None)
                if best is not None:
                    self._match(LENSES, row["id"], best["id"], "same raw matrix and distortion; the kept one "
                                "holds more of the calibration" if _completeness(best) > _completeness(row)
                                else "same raw matrix and distortion")
        for old, new in self._pairs(LENSES).items():
            self._retire(LENSES, old, new)

    def _retire(self, table: str, old: str, new: str) -> None:
        """Move what refers to *old* to *new*, archive *old* and delete it."""
        conn, changes = self.conn, self.result.changes
        old_row, new_row = _get(conn, table, old), _get(conn, table, new)
        old_text = describe(conn, table, old_row)
        archive = {table: [old_row]}
        for child, references in _REFERENCES.items():
            if child == READOUTS:
                continue  # one per mode, so it may not fit beside the other mode's
            for column in (c for c, parent in references.items() if parent == table):
                for row in _rows(conn, child, f"{column} = ?", (old,)):
                    changes.append(f"change {describe(conn, child, row)}: {column} {old[:8]} -> {new[:8]}")
                    try:
                        conn.execute(f"UPDATE {child} SET {column} = ? WHERE id = ?", (new, row["id"]))
                    except sqlite3.IntegrityError as exc:
                        raise RegistryItemsError(
                            f"{describe(conn, child, row)} cannot move to {describe(conn, table, new_row)}, which has "
                            f"one of the same name: rename it with posetrak camera-mode set ({exc})") from exc
        for child, column in ((READOUTS, "camera_mode_id"),) if table == MODES else (
                (ENDPOINTS, "camera_instance_id"),) if table == CAMERAS else ():
            for row in _rows(conn, child, f"{column} = ?", (old,)):
                what = f"readout {row['readout_ms']:g} ms" if child == READOUTS else f"control by {row['method']}"
                if conn.execute(f"SELECT 1 FROM {child} WHERE {column} = ?", (new,)).fetchone():
                    changes.append(f"delete {what} of {old_text}: the kept {KINDS[table]} has its own")
                    archive[child] = [row]
                    conn.execute(f"DELETE FROM {child} WHERE {column} = ?", (old,))
                else:
                    changes.append(f"move {what} of {old_text} to {new[:8]}")
                    conn.execute(f"UPDATE {child} SET {column} = ? WHERE {column} = ?", (new, old))
        if table == CAMERAS:
            moved = conn.execute(f"UPDATE OR IGNORE {CREDENTIALS} SET camera_instance_id = ? "
                                 "WHERE camera_instance_id = ?", (new, old)).rowcount
            dropped = conn.execute(f"DELETE FROM {CREDENTIALS} WHERE camera_instance_id = ?", (old,)).rowcount
            if moved or dropped:
                changes.append(f"move WLAN credentials of {old_text} to {new[:8]}: {moved} moved, {dropped} deleted "
                               "(the kept camera has its own for the same WLAN)")
        conn.execute(f"DELETE FROM {table} WHERE id = ?", (old,))
        # A lens row is one calibration's own record: the notes or error of a copy say nothing about it.
        for column, value in old_row.items() if table != LENSES else ():
            # Read again: a reference of the kept row may have changed above.
            if value not in (None, "") and _get(conn, table, new)[column] in (None, ""):
                conn.execute(f"UPDATE {table} SET {column} = ? WHERE id = ?", (value, new))
                shown = f"{len(value)} bytes" if isinstance(value, bytes) else value
                changes.append(f"fill {describe(conn, table, new_row)}: empty {column} = {shown}")
        conn.execute("UPDATE superseded_ids SET new_id = ? WHERE table_name = ? AND new_id = ?", (new, table, old))
        conn.execute(
            "INSERT INTO superseded_ids (table_name, old_id, new_id, row_json, superseded_at) VALUES (?, ?, ?, ?, ?)",
            (table, old, new, json.dumps({t: [{c: _encode(v) for c, v in r.items()} for r in rows]
                                          for t, rows in archive.items()}, ensure_ascii=False),
             datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")))
        changes.append(f"delete {old_text}: its id now stands for {new[:8]}")


def merge(registry: sqlite3.Connection, snapshot: Snapshot | None = None,
          pairs: Iterable[tuple[str, str, str]] = (), separate: Iterable[str] = ()) -> MergeResult:
    """Bring camera rows that describe the same things to one id, in one transaction left open.

    The rows of *snapshot* are added first and their ids are kept. Each other model of the same name is
    matched to theirs, its modes by resolution and rate, its cameras by serial number or label, and copies of
    one lens calibration to the most complete one. What has no match moves to the kept model with its id.

    Args:
        registry: A registry of the current schema with no open transaction. The caller commits, or rolls
            back if :attr:`MergeResult.undecided`.
        snapshot: Camera rows of the computer whose ids are kept; None to merge rows the registry has.
        pairs: (table, old id, id to keep) as the user confirmed them; ids may be unique prefixes.
        separate: Ids of rows that must not be matched.

    Returns:
        The matches, every change made and the questions left.

    Raises:
        RegistryItemsError: If the rows cannot be merged as asked. The transaction is rolled back.
    """
    registry.execute("BEGIN IMMEDIATE")
    try:
        registry.execute("PRAGMA defer_foreign_keys = ON")  # a mode and its lens refer to each other
        added, differing = insert_rows(registry, snapshot or {})
        work = _Merge(registry, pairs, separate)
        for table, key in added:
            row = _get(registry, table, key)
            work.result.changes.append("add " + (describe(registry, table, row) if table in KINDS else
                                                 f"marker body {row['name']} (id {key[:8]})" if table == BODIES else
                                                 f"readout {row['readout_ms']:g} ms of mode {key[:8]}"))
        work.result.changes += differing
        kept = {current_id(registry, MODELS, m["id"]) for m in (snapshot or {}).get(MODELS) or []}
        return work.run((kept | set(work.given[MODELS].values())) - set(work.given[MODELS]))
    except BaseException:
        registry.rollback()
        raise


def scratch_copy(path: Path) -> sqlite3.Connection:
    """An in-memory registry of the current schema with the camera rows of the registry at *path*.

    A dry run works on it, so that it neither writes the registry nor upgrades one of an older schema.

    Args:
        path: The registry file, opened read only.

    Returns:
        The copy, without undistortion maps, skeletons and tracker configurations.
    """
    from posetrak.db.db import _REGISTRY_PRIVATE_SQL, _REGISTRY_SCHEMA_SQL

    copy = sqlite3.connect(":memory:")
    copy.row_factory = sqlite3.Row
    for schema in (_REGISTRY_SCHEMA_SQL, _REGISTRY_PRIVATE_SQL):
        copy.executescript(schema.read_text(encoding="utf-8"))
    with contextlib.closing(sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)) as source:
        have = {r[0] for r in source.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        for table in (*KINDS, READOUTS, ENDPOINTS, CREDENTIALS, BODIES, "superseded_ids"):
            for row in _rows(source, table) if table in have else ():
                copy.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                             list(row.values()))
    copy.commit()
    copy.execute("PRAGMA foreign_keys = ON")
    return copy


def follow_plan(registry: sqlite3.Connection, plan):
    """A transfer plan as the registry takes it: rows merged into others here left out, references followed.

    Args:
        registry: The registry the plan's registry tables are mirrored into.
        plan: A :class:`~posetrak.db.transfer_plan.TransferPlan` that holds its rows.

    Returns:
        The plan with the rows of the camera tables changed as described.
    """
    tables = []
    for batch in plan.tables:
        if batch.table in KINDS:
            at = batch.columns.index("id")
            batch = replace(batch, rows=tuple(
                tuple(follow_references(registry, batch.table, dict(zip(batch.columns, row))).values())
                for row in batch.rows if current_id(registry, batch.table, row[at]) == row[at]))
        tables.append(batch)
    return replace(plan, tables=tuple(tables))
