# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""``capture.json``: what a capture folder carries besides its videos.

The capture daemon writes ``capture.json`` next to ``manifest.json`` in a capture folder when
recording starts, and rewrites it whenever the capture's name, comments, camera events, videos
or bookmarks change. ``posetrak capture import`` reads it to rebuild the capture on another
computer with the same capture and video ids, merges its bookmarks by id, adds the capture's plan
and stores the timing results carried in the folder's ``timing/``. The format is described in
``docs/capture-folder-format.md``.

The camera snapshot holds the rows of the registry tables that describe the capture's cameras
(instances, models, modes, readouts, lens calibrations). Credentials and network names are kept
in tables private to the registry and are never part of it.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from posetrak.db import capture_plans
from posetrak.db.capture_control import list_bookmarks
from posetrak.db.db import current_id

SCHEMA_ID = "posetrak.capture-folder.v1"
FILE_NAME = "capture.json"
#: Folder of the capture folder holding one wand analysis bundle per candidate id.
TIMING_DIR = "timing"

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
            {"id": vid, "camera_instance_id": instance, "file": "/".join(relative.parts[1:]), "sha256": sha,
             "intrinsics_calibration_id": lens}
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
    doc["timing"] = timing_entries(session, capture_id, folder)
    return doc


def _stored_analyses(session: sqlite3.Connection, capture_id: str) -> list[tuple[str, dict, dict]]:
    """(sync_config_id, manifest, qualification) of the capture's stored wand analyses, oldest first."""
    return [
        (key, json.loads(manifest), json.loads(qualification))
        for key, manifest, qualification in session.execute(
            "SELECT sync_config_id, manifest_json, qualification_json FROM sync_wand_analyses "
            "WHERE json_extract(manifest_json, '$.capture_id') = ? ORDER BY rowid", (capture_id,)
        )
    ]


def _copy_bundle(source: Path, destination: Path, files: dict[str, Any] | None = None) -> bool:
    """Copy a bundle folder, if it is there and not copied before; it takes its name when it is checked.

    Args:
        source: The bundle.
        destination: Its place in the capture folder.
        files: The hashes the copy must have (``wand_analysis._files``); None for those of the source.

    Returns:
        Whether it was copied.

    Raises:
        ValueError: If the copy differs.
    """
    from posetrak.db.wand_analysis import _files

    if not source.name or not source.is_dir() or destination.exists():
        return False
    partial = destination.with_name(destination.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(source, partial)
    if _files(partial) != (files or _files(source)):
        shutil.rmtree(partial, ignore_errors=True)
        raise ValueError(f"{source}: the copy differs from the stored analysis' artifacts")
    os.replace(partial, destination)
    return True


def copy_timing(session: sqlite3.Connection, capture_id: str, folder: Path) -> list[Path]:
    """Copy the bundle of each stored wand analysis of a capture into ``<folder>/timing/<candidate id>/``.

    Only analyses whose manifest names the bundle they were admitted from (``offline_admission``)
    and whose bundle still exists are copied; a bundle already in the folder is left as it is. The
    copy is checked against the manifest's artifact hashes before it takes its name, so a reader
    never sees half a bundle. A camera timed by itself that is in none of them gets its own folder,
    ``timing/<camera_timings.id>/``. The analysis' scratch (session copy, attempts, receipts) stays
    where it is.

    Args:
        session: The session holding the capture.
        capture_id: ``captures.id``.
        folder: The capture folder.

    Returns:
        The bundle folders written.

    Raises:
        ValueError: If a copy differs from the hashes its manifest records.
    """
    from posetrak.db.camera_timings import folder_names

    written = []
    for _, manifest, _ in _stored_analyses(session, capture_id):
        source = Path((manifest.get("offline_admission") or {}).get("bundle") or "")
        destination = Path(folder) / TIMING_DIR / manifest["candidate_id"]
        if _copy_bundle(source, destination, manifest["artifacts"]):
            written.append(destination)
    for key, name in folder_names(session, capture_id).items():
        if key == name:
            source, = session.execute("SELECT bundle FROM camera_timings WHERE id = ?", (key,)).fetchone()
            destination = Path(folder) / TIMING_DIR / name
            if _copy_bundle(Path(source), destination):
                written.append(destination)
    return written


def timing_entries(session: sqlite3.Connection, capture_id: str, folder: Path) -> list[dict[str, Any]]:
    """The ``timing`` list of ``capture.json``: one entry per bundle in the folder's ``timing/``.

    Args:
        session: The session holding the capture.
        capture_id: ``captures.id``.
        folder: The capture folder.

    Returns:
        Per bundle with a stored analysis: ``bundle`` (path relative to the folder),
        ``candidate_id``, ``sync_config_id``, ``state`` (the qualification: ready, partial or
        needs-attention), ``selected`` (the capture's selected timing here), ``selected_by`` (who chose it:
        ``manual``, ``daemon`` or ``import``; None when not selected) and ``fingerprint``
        (what the result depends on, see ``docs/capture-folder-format.md``).
    """
    from posetrak.sync.from_analysis import fingerprint

    root = Path(folder) / TIMING_DIR
    analyses = _stored_analyses(session, capture_id)
    row = session.execute(
        "SELECT sync_config_id, selected_by FROM capture_sync_selections WHERE capture_id = ?", (capture_id,)
    ).fetchone()
    selected, selected_by = row or (None, None)
    entries = []
    for bundle in sorted(p for p in root.glob("*") if p.is_dir() and not p.name.endswith(".partial")):
        mine = [a for a in analyses if a[1]["candidate_id"] == bundle.name]
        if not mine:
            continue
        # A requalified result has several configs of one candidate: the selected one, else the newest.
        key, manifest, qualification = next((a for a in mine if a[0] == selected), mine[-1])
        try:
            result = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        entries.append({
            "bundle": f"{TIMING_DIR}/{bundle.name}/",
            "candidate_id": bundle.name,
            "sync_config_id": key,
            "state": qualification["status"],
            "selected": key == selected,
            "selected_by": selected_by if key == selected else None,
            "fingerprint": {
                "candidate_sha256": manifest["candidate_sha256"],
                "time_map_sha256": manifest["time_map_sha256"],
                "artifacts_sha256": fingerprint(manifest["artifacts"]),
                "request_sha256": result.get("request_sha256"),
                "detector_fingerprint": result.get("detector_fingerprint"),
                "decoder": result.get("decoder"),
                "sources": {
                    vid: {"camera_id": s["camera_id"], "sha256": s["sha256"], "mode_id": s["mode_id"],
                          "intrinsics_calibration_id": s["camera_model"].get("id")}
                    for vid, s in sorted(manifest["sources"].items())
                },
            },
        })
    return entries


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


def holds_other_capture(session: sqlite3.Connection, capture_id: str, folder: Path) -> bool:
    """Whether a folder is another capture's, so that nothing of this one may be put into it.

    Folders are named by capture number, which another session with the same destination also uses.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        folder: The folder named after the capture; it need not exist.

    Raises:
        OSError: If the folder cannot be read.
    """
    folder = Path(folder)
    try:
        if (doc := read(folder)) is not None:
            return doc["capture"]["id"] != capture_id
    except ValueError:
        pass  # as without one
    if not folder.is_dir() or not any(folder.iterdir()):
        return False
    # A take that is recorded puts its capture.json there first. Captures from before that was so are not in
    # capture_folder_writes, and their folder is trusted to be theirs.
    recorded = session.execute("SELECT 1 FROM capture_folder_writes WHERE capture_id = ?", (capture_id,)).fetchone()
    return recorded is not None and not any(Path(path).is_relative_to(folder) for path, in session.execute(
        "SELECT file_path FROM capture_videos WHERE shot_id = ?", (capture_id,)))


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
    the model or mode it refers to in the session. A row is never changed. A row that the registry
    has merged into another one is not added to the registry again. The caller commits.

    Args:
        session: The destination session.
        registry: The destination registry, or None.
        doc: A ``capture.json`` document.
        to_registry: Also add the rows the registry lacks to the registry (the caller commits it).

    Returns:
        One line per added row that the registry lacks, ``table key``, with ``(registry)`` for rows
        added to the registry.

    Raises:
        ValueError: If *to_registry* is asked without a registry, or a row does not fit in it.
    """
    if to_registry and registry is None:
        raise ValueError("there is no registry to add the cameras to")
    from posetrak.db.registry_items import insert_rows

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
            in_registry = _has(registry, table, key, current_id(registry, table, value))
            if not _has(session, table, key, value):
                _insert(session, table, row)
                if not in_registry:
                    added.append(f"{table} {value}")
    if to_registry:
        added += [f"{table} {value} (registry)" for table, value in insert_rows(registry, snapshot)[0]]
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


def _timing_mismatches(session: sqlite3.Connection, capture_id: str, sources: dict[str, Any],
                       doc: dict[str, Any]) -> list[str]:
    """Why the videos of this session are not the ones a carried analysis was made from, one line each."""
    lines = []
    files = {e["id"]: f"{label}/{e['file']}" for label, entries in doc["videos"].items() for e in entries}
    for vid, source in sorted(sources.items()):
        row = session.execute(
            "SELECT v.shot_id, v.camera_instance_id, v.sha256, v.camera_mode_id, v.file_path, "
            "COALESCE(i.label, v.camera_instance_id) FROM capture_videos v "
            "LEFT JOIN camera_instances i ON i.id = v.camera_instance_id WHERE v.id = ?", (vid,)
        ).fetchone()
        if row is None and session.execute("SELECT 1 FROM capture_videos WHERE shot_id = ? AND sha256 = ?",
                                           (capture_id, source.get("sha256"))).fetchone():
            lines.append(f"{files.get(vid, vid)} was added here under another id")
        elif row is None and vid in files:
            lines.append(f"{files[vid]} is missing; import the folder again when it is there")
        elif row is None or row[0] != capture_id:
            lines.append(f"video {vid} it was analysed from is not a video of this capture here")
        elif row[1] != source.get("camera_id"):
            lines.append(f"{row[5]}: {row[4]} is of another camera than the one analysed")
        elif row[2] != source.get("sha256"):
            lines.append(f"{row[5]}: {row[4]} has SHA-256 {row[2]}, the timing was analysed from "
                         f"{source.get('sha256')}")
        elif row[3] != source.get("mode_id"):
            lines.append(f"{row[5]}: {row[4]} is in camera mode {row[3]}, the timing was analysed in "
                         f"{source.get('mode_id')}")
    return lines


def _decoder_note(made_with: dict[str, Any] | None) -> str | None:
    """A line on the decoder a carried result was made with, when it is not this computer's."""
    from posetrak.analysis.reusable_wand import decoder_identity

    try:
        here = decoder_identity()
    except RuntimeError:
        here = None

    def name(identity: dict[str, Any]) -> str:
        return f"{identity.get('package')} {identity.get('version') or ''} ({identity.get('sources_sha256', '')[:12]})"

    if made_with is None:
        return "made by a decoder that did not record its identity; imported as it is"
    if here is not None and here.get("sources_sha256") == made_with.get("sources_sha256"):
        return None
    return (f"made by decoder {name(made_with)}, " + (f"this computer has {name(here)}" if here else
            "this computer has no decoder") + "; imported as it is")


def add_timing(session: sqlite3.Connection, capture_id: str, folder: Path, doc: dict[str, Any]) -> list[str]:
    """Store the timing results the folder's ``timing/`` carries; the caller commits.

    Each bundle goes through :func:`~posetrak.db.wand_analysis.store_wand_candidate`, which
    authenticates it and checks its sources against the capture's videos (hashes, cameras, modes).
    A result whose videos differ is not stored and its line says why. A lens that differs from the
    one the result was analysed with is no reason to refuse it: the line notes it. A result made
    by another decoder is stored as it is, with the decoder's identity in its manifest. When
    the capture has no selected timing here, a result that needs no decision is selected, the one selected
    on the capture computer before others; that one also replaces an older automatic selection
    (:func:`~posetrak.db.wand_analysis.select_ready_timing`). Cameras timed by themselves are stored too.
    Importing the same bundle again stores nothing new.

    Args:
        session: The destination session, with the capture's videos already written.
        capture_id: ``captures.id``.
        folder: The capture folder.
        doc: Its ``capture.json`` document.

    Returns:
        One line per ``timing`` entry, then its notes.
    """
    from posetrak.db.camera_timings import register
    from posetrak.db.wand_analysis import (
        _files, load_wand_analysis, select_ready_timing, selected_wand_config_id, store_wand_candidate,
    )
    from posetrak.sync.from_analysis import fingerprint
    from posetrak.sync.qualification_text import state_word

    lines = []
    root = (Path(folder) / TIMING_DIR).resolve()
    rerun = f"analyse the timing here: posetrak --session DB sync analyze --capture {capture_id}"
    for entry in sorted(doc.get("timing") or [], key=lambda e: not e.get("selected")):
        bundle = (Path(folder) / str(entry.get("bundle", ""))).resolve()
        name = f"timing {bundle.name[:12]}"
        if not bundle.is_relative_to(root) or not bundle.is_dir():
            lines.append(f"{name} not imported: {entry.get('bundle')} is not a bundle in {TIMING_DIR}/; {rerun}")
            continue
        try:
            listed = (entry.get("fingerprint") or {}).get("artifacts_sha256")
            if listed and fingerprint(_files(bundle)) != listed:
                lines.append(f"{name} not imported: its files differ from the ones {FILE_NAME} lists; {rerun}")
                continue
            sources = json.loads((bundle / "sources.json").read_text(encoding="utf-8"))
            problems = _timing_mismatches(session, capture_id, sources, doc)
            if problems:
                lines.append(f"{name} not imported: the videos differ from the ones it was analysed from; {rerun}")
                lines.extend("  " + p for p in problems)
                continue
            carried = {"bundle": entry.get("bundle"), "state": entry.get("state"),
                       "selected": bool(entry.get("selected")), "path": str(bundle)}
            config = store_wand_candidate(session, capture_id, bundle, carried=carried)
            stored = load_wand_analysis(session, config)
            status = stored["qualification"]["status"]
        except (OSError, ValueError) as exc:
            lines.append(f"{name} not imported: {exc}; {rerun}")
            continue
        chosen = selected_wand_config_id(session, capture_id)
        # A folder without selected_by dates from when only a person could select.
        by_person = entry.get("selected") and entry.get("selected_by") not in ("daemon", "import")
        try:
            if chosen == config:
                selected = "selected already"
            elif (chosen is None or entry.get("selected")) and select_ready_timing(
                    session, capture_id, config, bundle, selected_by="manual" if by_person else "import"):
                selected = ("selected as on the capture computer" if entry.get("selected")
                            else "selected: it is Ready and the capture had no selected timing")
            elif chosen is not None:
                selected = "not selected: the capture has another selected timing"
            else:
                selected = "not selected: only a Ready result is selected automatically"
        except (OSError, ValueError) as exc:
            selected = f"not selected: {exc}"
        # A map stored here before from the same analysis is reused and keeps its own record.
        record = stored["manifest"].get("carried")
        notes = list((record or {}).get("lens_notes") or [])
        decoder = _decoder_note(record.get("decoder")) if record else None
        lines.append(f"{name}: {state_word(status)} (analysed on the capture computer), {selected}")
        lines.extend("  lens: " + n for n in notes)
        lines.extend(["  decoder: " + decoder] if decoder else [])
    listed = {(Path(folder) / str(e.get("bundle", ""))).resolve() for e in doc.get("timing") or []}
    for bundle in sorted(set(root.glob("*")) - listed):
        if not bundle.name.endswith(".partial"):
            try:
                register(session, capture_id, bundle)
            except (OSError, ValueError) as exc:
                lines.append(f"timing {bundle.name[:12]} not imported: {exc}; {rerun}")
    return lines
