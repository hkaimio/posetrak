# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""placements.py — marker placement sets in the session database.

A set (``marker_placement_sets``) is one immutable version of where one subject's dot slots sit in
the bone frames of a base skeleton. Writing a set composes the skeleton the tracker reads
(:mod:`posetrak.markers.skeleton`) from the base and the set's usable rows: those not rejected and
either measured or accepted. Attachment set files (catalog.py) are the import and export format.
"""
from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass, fields, replace

import yaml

from posetrak.db.db import generate_id
from posetrak.db.manage_skeleton import import_skeleton_str
from posetrak.markers.catalog import MarkerSetError, check_module_fits_skeleton
from posetrak.markers.skeleton import compose_skeleton
from posetrak.markers.topology import skeleton_topology

Vector = tuple[float, float, float]


@dataclass(frozen=True)
class Row:
    """One slot of a set; the fields are the columns of ``marker_placements``."""

    marker_name: str
    parent_joint: str
    offset: Vector                      # centre of the dot in the bone frame, metres
    normal: Vector | None = None        # None: visible from any side
    marker_type: str | None = None
    source: str = "imported"
    fit_method: str | None = None
    locked: bool = False
    review: str | None = None
    n_samples: int | None = None
    n_windows: int | None = None
    n_cameras: int | None = None
    spread_m: float | None = None
    rms_px: float | None = None
    runner_up: str | None = None
    runner_up_margin: float | None = None
    confidence: str | None = None
    locked_disagreement_m: float | None = None

    @property
    def usable(self) -> bool:
        """Whether the composed skeleton has this slot."""
        return self.review != "rejected" and (self.source != "nominal" or self.review == "accepted")


_PLAIN = [f.name for f in fields(Row) if f.name not in ("offset", "normal")]
_COLUMNS = _PLAIN + ["offset_x", "offset_y", "offset_z", "normal_x", "normal_y", "normal_z"]


@dataclass(frozen=True)
class PlacementSet:
    """The header of a set; the fields are the columns of ``marker_placement_sets``."""

    id: str
    subject_id: str
    parent_id: str | None
    origin: str
    name: str
    note: str | None
    base_skeleton_id: str
    skeleton_id: str | None
    pose_run_id: str | None
    detection_run_id: str | None
    seg_quality_run_id: str | None
    seg_revision: int | None
    truth_id: str | None
    time_start_s: float | None
    time_end_s: float | None
    created_at: str


def _skeleton(conn: sqlite3.Connection, skeleton_id: str) -> tuple[str, str, str | None]:
    """(yaml, name, parent id) of a skeleton of the session."""
    row = conn.execute("SELECT yaml_content, name, parent_id FROM skeletons WHERE id=?", (skeleton_id,)).fetchone()
    if row is None:
        raise ValueError(f"the session has no skeleton {skeleton_id}")
    return tuple(row)


def _subject_kind(conn: sqlite3.Connection, subject_id: str) -> str:
    row = conn.execute("SELECT kind FROM capture_subjects WHERE id=? AND deleted=0", (subject_id,)).fetchone()
    if row is None:
        raise ValueError(f"the session has no person or object {subject_id}")
    return row[0]


def write_set(conn: sqlite3.Connection, subject_id: str, origin: str, base_skeleton_id: str, rows: list[Row], *,
              name: str, note: str | None = None, parent_id: str | None = None, pose_run_id: str | None = None,
              detection_run_id: str | None = None, truth_id: str | None = None,
              time_range: tuple[float, float] | None = None,
              fit_inputs: list[tuple[str, int, int, int, str]] = ()) -> str:
    """Store a new set with its composed skeleton and return its id.

    *fit_inputs* are (camera, tracklet id, first frame, last frame, slot) of the labelled dots of
    *detection_run_id* that the fit used. *time_range* is the footage a fit without such rows
    used, seconds on that run's timing.

    Raises
    ------
    ValueError
        Without rows, for an unknown subject or base skeleton, or for rows that do not fit the
        base skeleton.
    """
    if not rows:
        raise ValueError("a placement set needs at least one marker")
    kind = _subject_kind(conn, subject_id)
    base_yaml, base_name, _ = _skeleton(conn, base_skeleton_id)
    usable = [{"name": r.marker_name, "parent_joint": r.parent_joint, "offset": list(r.offset),
               "normal": None if r.normal is None else list(r.normal)} for r in rows if r.usable]
    skeleton_id = None
    if usable:
        composed = compose_skeleton(base_yaml, usable, replace_dots=kind == "object")
        skeleton_id = import_skeleton_str(conn, composed, name=f"{base_name} + dot slots ({name})",
                                          parent_id=base_skeleton_id, source="marker placement set")
    set_id = generate_id()
    with conn:
        conn.execute(
            "INSERT INTO marker_placement_sets (id, subject_id, parent_id, origin, name, note, base_skeleton_id,"
            " skeleton_id, pose_run_id, detection_run_id, truth_id, time_start_s, time_end_s)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (set_id, subject_id, parent_id, origin, name, note, base_skeleton_id, skeleton_id, pose_run_id,
             detection_run_id, truth_id, *(time_range or (None, None))))
        values = []
        for i, r in enumerate(rows):
            d = asdict(r)
            d["locked"] = int(r.locked)
            values.append((set_id, i, *(d[c] for c in _PLAIN), *r.offset, *(r.normal or (None, None, None))))
        conn.executemany(f"INSERT INTO marker_placements (set_id, row_idx, {', '.join(_COLUMNS)})"
                         f" VALUES ({', '.join('?' * (len(_COLUMNS) + 2))})", values)
        conn.executemany(
            "INSERT INTO marker_fit_inputs (set_id, detection_run_id, camera_instance_id, tracklet_id, first_frame,"
            " last_frame, marker_name) VALUES (?,?,?,?,?,?,?)",
            [(set_id, detection_run_id, *r) for r in fit_inputs])
    return set_id


def load_set(conn: sqlite3.Connection, set_id: str) -> tuple[PlacementSet, list[Row]]:
    """The header and the rows of a set, rows in their order."""
    names = [f.name for f in fields(PlacementSet)]
    head = conn.execute(f"SELECT {', '.join(names)} FROM marker_placement_sets WHERE id=?", (set_id,)).fetchone()
    if head is None:
        raise ValueError(f"the session has no placement set {set_id}")
    rows = []
    for found in conn.execute(f"SELECT {', '.join(_COLUMNS)} FROM marker_placements WHERE set_id=?"
                              " ORDER BY row_idx", (set_id,)):
        d = dict(zip(_COLUMNS, found))
        offset = tuple(d.pop(f"offset_{a}") for a in "xyz")
        normal = tuple(d.pop(f"normal_{a}") for a in "xyz")
        d["locked"] = bool(d["locked"])
        rows.append(Row(offset=offset, normal=None if normal[0] is None else normal, **d))
    return PlacementSet(*head), rows


def newest_set(conn: sqlite3.Connection, subject_id: str) -> str | None:
    """The set of the subject written last, or None."""
    row = conn.execute("SELECT id FROM marker_placement_sets WHERE subject_id=?"
                       " ORDER BY created_at DESC, rowid DESC LIMIT 1", (subject_id,)).fetchone()
    return None if row is None else row[0]


# --- skeletons ----------------------------------------------------------------------------

def has_dot_slots(conn: sqlite3.Connection, skeleton_id: str) -> bool:
    """Whether the skeleton has markers on a track of unlabeled dots."""
    doc = yaml.safe_load(_skeleton(conn, skeleton_id)[0])
    dots = {t["id"] for t in doc.get("input_tracks") or [] if t.get("type") == "unlabeled_points"}
    return any(m.get("track") in dots for m in doc.get("markers") or [])


def base_of(conn: sqlite3.Connection, skeleton_id: str, subject_id: str) -> str:
    """The base skeleton behind *skeleton_id*, for placements that start without a set: the base of
    the set that composed it; for a person else the nearest ancestor without dot slots; for an
    object, whose base has dots of its own, the skeleton itself."""
    row = conn.execute("SELECT base_skeleton_id FROM marker_placement_sets WHERE skeleton_id=? LIMIT 1",
                       (skeleton_id,)).fetchone()
    if row is not None:
        return row[0]
    if _subject_kind(conn, subject_id) == "object":
        return skeleton_id
    found: str | None = skeleton_id
    while found is not None:
        if not has_dot_slots(conn, found):
            return found
        found = _skeleton(conn, found)[2]
    raise ValueError(f"no skeleton without dot slots is behind {skeleton_id}: import the placements first")


def same_bones(conn: sqlite3.Connection, first: str, second: str) -> bool:
    """Whether two skeletons have the same joints, so that offsets in one mean the same in the other."""
    return first == second or (yaml.safe_load(_skeleton(conn, first)[0])["joints"]
                               == yaml.safe_load(_skeleton(conn, second)[0])["joints"])


# --- attachment set files -----------------------------------------------------------------

def rows_of_markers(markers: list[dict]) -> list[Row]:
    """The rows of the ``markers`` entries of an attachment set.

    Raises
    ------
    MarkerSetError
        For an entry without an offset.
    """
    rows = []
    for m in markers:
        if m.get("offset") is None:
            raise MarkerSetError(f"marker {m.get('name')!r} has no offset: this is not an attachment set")
        fit = m.get("fit") or {}
        nominal = "nominal" in (m.get("source"), m.get("confidence"))
        spread = m.get("spread_mm")
        rows.append(Row(
            marker_name=m["name"], parent_joint=m["parent_joint"],
            offset=tuple(float(v) for v in m["offset"]),
            normal=tuple(float(v) for v in m["normal"]) if m.get("normal") else None,
            marker_type=m.get("marker_type"), source="nominal" if nominal else "imported",
            locked=bool(m.get("locked")), review=m.get("review"),
            n_samples=m.get("n_samples", fit.get("samples")), n_windows=m.get("n_windows"),
            n_cameras=m.get("n_cameras", fit.get("cameras")),
            spread_m=None if spread is None else float(spread) / 1000.0, rms_px=m.get("rms_px"),
            runner_up=m.get("runner_up"), runner_up_margin=m.get("runner_up_margin"),
            confidence=m["confidence"] if m.get("confidence") in ("high", "medium", "low") else None,
        ))
    return rows


def import_attachment(conn: sqlite3.Connection, text: str, subject_id: str, base_skeleton_id: str, *,
                      name: str | None = None, parent_id: str | None = None, drop: tuple[str, ...] = (),
                      fitted_on: tuple[str, str, float, float] | None = None) -> str:
    """Store the attachment set *text* as a new set of the subject, without the slots in *drop*.

    *fitted_on* states what the file's offsets were fitted on: (dot detection run, pose run, start,
    end in seconds on the detection run's timing). Without it, scores of the set cannot say whether
    they are independent.

    Raises
    ------
    ValueError
        For a file that is no attachment set or was written for another skeleton, and for a slot
        in *drop* that it does not have.
    """
    doc = yaml.safe_load(text)
    check_module_fits_skeleton(doc, _skeleton(conn, base_skeleton_id)[0])
    rows = rows_of_markers(doc["markers"])
    unknown = sorted(set(drop) - {r.marker_name for r in rows})
    if unknown:
        raise ValueError(f"the file has no marker {', '.join(unknown)}")
    detection, pose, t0, t1 = fitted_on or (None, None, None, None)
    if fitted_on is not None and not t1 > t0:
        raise ValueError(f"the fitted range must end after it starts ({t0:g} - {t1:g} s)")
    return write_set(conn, subject_id, "import", base_skeleton_id, [r for r in rows if r.marker_name not in drop],
                     name=name or str(doc["module"]), parent_id=parent_id, detection_run_id=detection,
                     pose_run_id=pose, time_range=None if fitted_on is None else (t0, t1))


def export_attachment(conn: sqlite3.Connection, set_id: str) -> str:
    """The set as attachment set YAML."""
    head, rows = load_set(conn, set_id)
    markers = []
    for r in rows:
        entry = {"name": r.marker_name, "parent_joint": r.parent_joint, "offset": list(r.offset)}
        if r.normal is not None:
            entry["normal"] = list(r.normal)
        extra = {"marker_type": r.marker_type, "source": r.source, "locked": r.locked or None, "review": r.review,
                 "n_samples": r.n_samples, "n_windows": r.n_windows, "n_cameras": r.n_cameras,
                 "spread_mm": None if r.spread_m is None else 1000.0 * r.spread_m, "rms_px": r.rms_px,
                 "runner_up": r.runner_up, "runner_up_margin": r.runner_up_margin,
                 "confidence": "nominal" if r.source == "nominal" else r.confidence}
        markers.append({**entry, **{k: v for k, v in extra.items() if v is not None}})
    calibration = {"placement_set": head.id, "origin": head.origin, "pose_run": head.pose_run_id,
                   "detection_run": head.detection_run_id}
    return yaml.safe_dump({
        "module": head.name,
        "requires_topology_hash": skeleton_topology(_skeleton(conn, head.base_skeleton_id)[0]).hash,
        "requires_joints": sorted({r.parent_joint for r in rows}),
        "calibration": {k: v for k, v in calibration.items() if v is not None},
        "markers": markers,
    }, sort_keys=False)


# --- editing and use ----------------------------------------------------------------------

def edit_set(conn: sqlite3.Connection, set_id: str, *, accept: tuple[str, ...] = (), reject: tuple[str, ...] = (),
             lock: tuple[str, ...] = (), unlock: tuple[str, ...] = (),
             offsets: dict[str, Vector] | None = None, add: dict[str, int] | None = None,
             normals: dict[str, Vector | None] | None = None, types: dict[str, str | None] | None = None,
             name: str | None = None) -> str:
    """Write a new set (origin ``edit``) with the changes applied to the rows of *set_id*; returns its id.

    A hand-set offset or normal, or a slot added from an unplaced cluster of *set_id* (*add*: slot ->
    cluster number), is ``manual`` and locked, and a hand-set one is not judged any more; *lock* and
    *unlock* given in the same call apply after. Accepting does not lock. *types* (the physical marker, free
    text) changes nothing else.

    Raises
    ------
    ValueError
        For a slot the set does not have, a slot added that it already has, or an unknown cluster.
    """
    head, rows = load_set(conn, set_id)
    by_name = {r.marker_name: r for r in rows}
    offsets, add, normals, types = offsets or {}, add or {}, normals or {}, types or {}
    for slot in (*accept, *reject, *lock, *unlock, *offsets, *normals, *types):
        if slot not in by_name:
            raise ValueError(f"the set has no slot {slot}")
    for slot, cluster in add.items():
        if slot in by_name:
            raise ValueError(f"the set already has slot {slot}")
        found = conn.execute("SELECT parent_joint, offset_x, offset_y, offset_z FROM marker_unplaced_clusters"
                             " WHERE set_id=? AND cluster_idx=?", (set_id, cluster)).fetchone()
        if found is None:
            raise ValueError(f"the set has no unplaced cluster {cluster}")
        rows.append(Row(marker_name=slot, parent_joint=found[0], offset=tuple(found[1:]), source="manual",
                        locked=True))
    changed = {r.marker_name: r for r in rows}
    def judge(slots, change) -> None:
        for slot in slots:
            changed[slot] = replace(changed[slot], **change)

    judge(accept, {"review": "accepted"})
    judge(reject, {"review": "rejected"})
    by_hand = {"source": "manual", "locked": True, "review": None, "fit_method": None}
    for slot, offset in offsets.items():
        changed[slot] = replace(changed[slot], offset=tuple(float(v) for v in offset), **by_hand)
    for slot, normal in normals.items():
        changed[slot] = replace(changed[slot], normal=None if normal is None else tuple(float(v) for v in normal),
                                **by_hand)
    for slot, kind in types.items():
        changed[slot] = replace(changed[slot], marker_type=kind or None)
    judge(lock, {"locked": True})
    judge(unlock, {"locked": False})
    return write_set(conn, head.subject_id, "edit", head.base_skeleton_id, [changed[r.marker_name] for r in rows],
                     name=name or head.name, parent_id=set_id)


def use_set(conn: sqlite3.Connection, set_id: str) -> str | None:
    """Make the skeleton of the set the default one of its subject; returns the default it replaced.

    Raises
    ------
    ValueError
        For a set none of whose slots is usable, so that it composed no skeleton.
    """
    head, _ = load_set(conn, set_id)
    if head.skeleton_id is None:
        raise ValueError("the set has no usable slot, so no skeleton")
    table = "capture_persons" if _subject_kind(conn, head.subject_id) == "person" else "capture_objects"
    previous = conn.execute(f"SELECT default_skeleton_id FROM {table} WHERE id=?", (head.subject_id,)).fetchone()[0]
    with conn:
        conn.execute(f"UPDATE {table} SET default_skeleton_id=?, default_calibration_id=NULL WHERE id=?", (head.skeleton_id, head.subject_id))
    return previous


def default_skeleton(conn: sqlite3.Connection, subject_id: str) -> str | None:
    """The skeleton tracking uses for the subject."""
    table = "capture_persons" if _subject_kind(conn, subject_id) == "person" else "capture_objects"
    row = conn.execute(f"SELECT default_skeleton_id FROM {table} WHERE id=?", (subject_id,)).fetchone()
    return row[0] if row else None


def set_default_skeleton(conn: sqlite3.Connection, subject_id: str, skeleton_id: str | None) -> None:
    """Put back the skeleton tracking uses for the subject, as :func:`use_set` returned it."""
    table = "capture_persons" if _subject_kind(conn, subject_id) == "person" else "capture_objects"
    with conn:
        conn.execute(f"UPDATE {table} SET default_skeleton_id=?, default_calibration_id=NULL WHERE id=?", (skeleton_id, subject_id))
