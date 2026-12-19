# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Subject dimensions file (``posetrak.subject-dimensions/1``) of an accepted body calibration.

A neutral JSON description of a calibrated person for character tools: the rest-pose joint positions of
the calibrated skeleton and the calibration's dimensions measured between them. The fields are listed in
``docs/roadmap/features/subject-calibration/dimensions-file.md``.
"""

from __future__ import annotations

import importlib.metadata
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "posetrak.subject-dimensions/1"
CC_BONE_MAP = Path(__file__).resolve().parents[2] / "tools" / "reallusion_bone_map.json"
NOT_MEASURED = ["head", "hands", "feet", "spine_split", "girth"]


def _row(session: sqlite3.Connection, calibration_id: str) -> sqlite3.Row:
    session.row_factory = sqlite3.Row
    return session.execute(
        "SELECT c.*, p.name AS person_name FROM subject_calibrations c "
        "JOIN capture_persons p ON p.id = c.subject_id WHERE c.id = ?", (calibration_id,)).fetchone()


def _topology_name(session: sqlite3.Connection, registry: sqlite3.Connection, skeleton_id: str, text: str) -> str:
    """The declared topology name, else the name of the root skeleton *skeleton_id* was scaled from.

    A calibrated skeleton is renamed for its person, so its own name does not say what its structure is.
    """
    from posetrak.markers.topology import skeleton_topology
    from posetrak.subject.measure import find_skeleton

    topology = skeleton_topology(text)
    if topology.declared:
        return topology.name
    while True:
        parents = [r[0] for conn in (session, registry)
                   for r in conn.execute("SELECT parent_id FROM skeletons WHERE id = ?", (skeleton_id,)) if r[0]]
        if not parents:
            return skeleton_topology(text).name
        skeleton_id = parents[0]
        text = find_skeleton(session, registry, skeleton_id)[2]


def find_calibration(session: sqlite3.Connection, ref: str) -> str:
    """The calibration id of *ref*: an id (prefix) of a result, or a person's name.

    A name gives the person's newest accepted body result.
    """
    from posetrak.db.db import matching_ids

    ids = matching_ids(session, "subject_calibrations", ref)
    if len(ids) == 1:
        return ids[0]
    if ids:
        raise ValueError(f"ambiguous calibration id prefix {ref!r}: {', '.join(ids)}")
    row = session.execute(
        "SELECT c.id FROM subject_calibrations c JOIN capture_persons p ON p.id = c.subject_id "
        "WHERE p.name = ? AND c.kind = 'body' AND c.accepted_at IS NOT NULL "
        "ORDER BY c.accepted_at DESC, c.rowid DESC LIMIT 1", (ref,)).fetchone()
    if row is None:
        raise ValueError(f"{ref!r} is neither a calibration id nor a person with an accepted body calibration")
    return row[0]


def export_dimensions(session: sqlite3.Connection, registry: sqlite3.Connection, calibration_id: str) -> dict:
    """The dimensions file contents of the accepted body calibration *calibration_id*.

    A result that reuses a skeleton has no measurement of its own; the dimensions then come from the
    result it was copied from, which must be in the same session.
    """
    import numpy as np
    import yaml

    from posetrak.db.scale_skeleton import _fk_rest_pose
    from posetrak.markers.topology import skeleton_topology
    from posetrak.subject.body import DIMENSIONS
    from posetrak.subject.measure import find_skeleton

    row = _row(session, calibration_id)
    if row is None:
        raise ValueError(f"no subject calibration {calibration_id!r}")
    if row["kind"] != "body":
        raise ValueError(f"calibration {calibration_id} is a {row['kind']!r} result, not a body calibration")
    if row["accepted_at"] is None or row["skeleton_id"] is None:
        raise ValueError(f"calibration {calibration_id} is not accepted")
    measured = json.loads(row["metrics_json"]).get("dimensions")
    if measured is None:
        source = _row(session, row["source_calibration_id"])
        measured = json.loads(source["metrics_json"]).get("dimensions") if source is not None else None
    if measured is None:
        raise ValueError(f"calibration {calibration_id} reuses a skeleton measured in another session; "
                         "export it from that session")

    _, _, text = find_skeleton(session, registry, row["skeleton_id"])
    joints = yaml.safe_load(text)["joints"]
    positions = _fk_rest_pose(joints)
    cc = json.loads(CC_BONE_MAP.read_text(encoding="utf-8"))
    by_name = {d.name: d for d in DIMENSIONS}

    def end(names: tuple[str, ...]) -> np.ndarray:
        return np.mean([positions[n] for n in names], axis=0)

    dimensions = []
    for m in measured:
        d = by_name[m["dimension"]]
        name, _, side = d.name.partition(".")
        a, b = d.joint_ends
        uncertainty, left_right = m.get("uncertainty_mm"), m.get("left_right_mm")
        dimensions.append({
            "name": name,
            "side": side or None,
            "ends": [e[0] if len(e) == 1 else list(e) for e in (a, b)],
            "value": round(float(np.linalg.norm(end(a) - end(b))), 6),
            "uncertainty": None if uncertainty is None else round(uncertainty / 1000, 6),
            "left_right": None if left_right is None else round(left_right / 1000, 6),
            "unstable": bool(m.get("unstable")),
            "measured": True,
        })

    return {
        "schema": SCHEMA,
        "posetrak_version": importlib.metadata.version("posetrak"),
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "subject": {"label": row["person_name"], "calibration_id": row["id"], "source": "keypoints",
                    "trial_s": json.loads(row["method_json"]).get("trial_range_s")},
        "units": "m",
        "skeleton": {"topology": _topology_name(session, registry, row["skeleton_id"], text),
                     "topology_hash": skeleton_topology(text).hash, "rest_pose": "T",
                     "up": "+Y", "forward": "+Z"},
        "joints": [{"name": j["name"], "parent": j.get("parent"),
                    "position": [round(float(v), 6) for v in positions[j["name"]]],
                    "aliases": {"cc": cc[j["name"]]} if j["name"] in cc else {}}
                   for j in joints],
        "dimensions": dimensions,
        "not_measured": NOT_MEASURED,
    }


def write_dimensions(path: str | Path, data: dict) -> None:
    """Write :func:`export_dimensions`' result as JSON."""
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
