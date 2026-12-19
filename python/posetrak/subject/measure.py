# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Body calibration of one person on a calibration trial: measure or reuse, then accept.

The window and ``posetrak subject calibrate-body`` share this. :func:`measure_body` and
:func:`compare_skeleton` only read; :func:`accept_measurement` and :func:`accept_used` write the
skeleton, the ``subject_calibrations`` row and its keypoint models.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from posetrak.db.db import resolve_id_prefix
from posetrak.db.scale_skeleton import _dump_yaml
from posetrak.db.manage_skeleton import copy_skeleton, import_skeleton_str
from posetrak.markers.placements import base_of
from posetrak.skeleton.compose import with_soma_fingers
from posetrak.subject import body as bc
from posetrak.subject import hands as hd
from posetrak.subject.calibrations import accepted_calibration, add_result
from posetrak.subject.check import pose_sequence
from posetrak.subject.pose import CalibrationPose, fit_pose, store_pose_run

SKELETON_SOURCE = "subject calibration"  # skeletons.source of a measured skeleton


def find_skeleton(session: sqlite3.Connection, registry: sqlite3.Connection, ref: str) -> tuple[str, str, str]:
    """(id, name, yaml) of a skeleton given by id, name or id prefix, from the session or the registry."""
    for conn in (session, registry):
        try:
            sid = resolve_id_prefix(conn, "skeletons", ref)
        except ValueError:
            continue
        row = conn.execute("SELECT id, name, yaml_content FROM skeletons WHERE id = ?", (sid,)).fetchone()
        return row[0], row[1] or row[0][:12], row[2]
    raise ValueError(f"skeleton {ref!r} is in neither the session nor the registry")


def root_skeleton(session: sqlite3.Connection, registry: sqlite3.Connection, skeleton_id: str) -> dict:
    """The default skeleton a skeleton descends from (the root of ``parent_id``), {} if not found."""
    for conn in (session, registry):
        row = conn.execute("WITH RECURSIVE up(id, parent_id, yaml_content) AS ("
                           "SELECT id, parent_id, yaml_content FROM skeletons WHERE id = ? UNION ALL "
                           "SELECT s.id, s.parent_id, s.yaml_content FROM skeletons s JOIN up ON s.id = up.parent_id) "
                           "SELECT yaml_content FROM up WHERE parent_id IS NULL", (skeleton_id,)).fetchone()
        if row:
            return yaml.safe_load(row[0])
    return {}


def copy_skeleton_chain(src: sqlite3.Connection, dst: sqlite3.Connection, skeleton_id: str | None) -> None:
    """Copy a skeleton and its parents (``parent_id``) from *src* into *dst* where missing."""
    if skeleton_id is None or dst.execute("SELECT 1 FROM skeletons WHERE id = ?", (skeleton_id,)).fetchone():
        return
    copy_skeleton_chain(src, dst, src.execute("SELECT parent_id FROM skeletons WHERE id = ?",
                                              (skeleton_id,)).fetchone()[0])
    copy_skeleton(src, dst, skeleton_id)


@dataclass
class Subject:
    """A person on a calibration trial, with the pose sequence and cameras the measurement reads."""

    session_path: str
    trial_id: str
    trial_name: str
    person_id: str
    person_name: str
    default_skeleton_id: str | None
    sequence_id: str
    sequence_person: int
    detection_run_id: str | None
    t0: float
    t1: float
    cameras: bc.Cameras
    floor_z: bool  # world z is up
    extrinsic_calibration_id: str

    def keypoints(self, conn: sqlite3.Connection, fps: float = 120.0) -> bc.TrialKeypoints:
        return bc.load_keypoints(conn, self.sequence_id, self.sequence_person, self.cameras, self.t0, self.t1, fps)

    def method(self) -> dict:
        return {"trial_range_s": [self.t0, self.t1], "sequence_id": self.sequence_id, "cameras": self.cameras.labels}


def load_subject(conn: sqlite3.Connection, session_path: str, trial_id: str, person_id: str, *,
                 exclude: tuple[str, ...] = (), sequence_ref: str | None = None) -> Subject:
    """*person_id* is ``capture_persons.id``; *exclude* are camera labels to leave out."""
    conn.row_factory = sqlite3.Row
    tr = conn.execute(
        "SELECT t.*, c.extrinsic_calibration_id, c.session_id, e.floor FROM trials t "
        "JOIN captures c ON c.id = t.capture_id "
        "LEFT JOIN extrinsic_calibrations e ON e.id = c.extrinsic_calibration_id WHERE t.id = ?",
        (trial_id,)).fetchone()
    person = conn.execute("SELECT id, name, default_skeleton_id FROM capture_persons WHERE id = ?",
                          (person_id,)).fetchone()
    if sequence_ref:
        seq = conn.execute(
            "SELECT s.id, s.time_start_s, s.time_end_s, s.detection_run_id, sp.person_id "
            "FROM pose_observation_sequences s JOIN sequence_persons sp ON sp.sequence_id = s.id "
            "AND ? IN (sp.subject_id, sp.capture_person_id) WHERE s.id = ?",
            (person_id, resolve_id_prefix(conn, "pose_observation_sequences", sequence_ref))).fetchone()
        if seq is None:
            raise ValueError(f"the sequence does not show {person['name']}")
    else:
        seq = pose_sequence(conn, tr, person_id)
    cams = bc.load_cameras(session_path, tr["extrinsic_calibration_id"], tr["session_id"])
    unknown = set(exclude) - set(cams.labels)
    if unknown:
        raise ValueError(f"unknown camera {sorted(unknown)}; cameras: {', '.join(cams.labels)}")
    cams = cams.subset([i for i, label in enumerate(cams.labels) if label not in exclude])
    return Subject(str(session_path), trial_id, tr["name"] or "trial", person["id"], person["name"],
                   person["default_skeleton_id"], seq["id"], seq["person_id"], seq["detection_run_id"],
                   max(tr["time_start_s"], seq["time_start_s"]), min(tr["time_end_s"], seq["time_end_s"]),
                   cams, tr["floor"] == 1, tr["extrinsic_calibration_id"])


@dataclass
class Measurement:
    subject: Subject
    base_id: str
    base_name: str
    skeleton: dict  # the base skeleton
    calibration: bc.BodyCalibration
    times: np.ndarray  # (T,) the trial's time grid, s
    distances: dict[str, np.ndarray]  # per dimension, (T,) keypoint distance, m
    default_keypoint_mm: dict[str, float]  # per dimension, the base skeleton's keypoint distance, mm
    dimensions: list[dict]  # bc.dimension_rows
    keypoints: list[dict]  # bc.keypoint_rows
    seconds: float
    hands: dict  # hd.measure_hands


def measure_body(conn: sqlite3.Connection, registry: sqlite3.Connection, subject: Subject,
                 base: str | None = None, shoulder_centre: str = "functional") -> Measurement:
    """Median dimensions and keypoint model.

    *base*: default the person's skeleton without its dot slots (marker calibration needs a slot-free
    skeleton of these bones), else 'Default male'. *shoulder_centre*: :data:`posetrak.subject.body.SHOULDER_CENTRES`.
    """
    started = time.perf_counter()
    if base is None and subject.default_skeleton_id:
        base = base_of(conn, subject.default_skeleton_id, subject.person_id)
    base_id, base_name, base_yaml = find_skeleton(conn, registry, base or "Default male")
    skeleton = yaml.safe_load(base_yaml)
    kp = subject.keypoints(conn)
    root = root_skeleton(conn, registry, base_id)
    cal = bc.calibrate(skeleton, kp, subject.cameras, up=np.array([0.0, 0.0, 1.0]) if subject.floor_z else None,
                       nominal=root, shoulder_centre=shoulder_centre)
    ones = np.ones(len(cal.model.dims))
    X = bc.triangulate_keypoints(kp, subject.cameras, cal.model.names, cal.model.min_conf)
    return Measurement(
        subject, base_id, base_name, skeleton, cal, kp.times, bc.keypoint_distances(cal.model, X),
        {n: v * 1000 for n, v in cal.model.rest_keypoint_lengths(ones).items()},
        bc.dimension_rows(cal, cal.model.joint_lengths(ones), bc.skeleton_lengths(root)),
        bc.keypoint_rows(cal),
        time.perf_counter() - started,
        hd.measure_hands(conn, subject.sequence_id, subject.sequence_person, subject.cameras,
                         subject.t0, subject.t1))


def accept_measurement(session: sqlite3.Connection, registry: sqlite3.Connection, m: Measurement,
                       *, name: str | None = None, accept: bool = True, method: dict | None = None) -> tuple[str, str]:
    """Save the measured skeleton and its result; return (skeleton id, calibration id).

    A skeleton with SOMA-77 body markers is saved with the finger markers too (:func:`with_soma_fingers`).

    Args:
        session: The session database, open for writing.
        registry: The registry database, open for writing.
        m: The measurement to save.
        name: Name of the new skeleton; default "<person> body <trial>".
        accept: Whether to mark the result accepted.
        method: Extra entries for the result's ``method_json``.

    Returns:
        ``(skeleton id, calibration id)``.
    """
    subject = m.subject
    label = name or f"{subject.person_name} body {subject.trial_name}"
    out_yaml = bc.calibrated_skeleton(m.skeleton, m.calibration.model, m.calibration.scales, label)
    if m.hands:
        doc = yaml.safe_load(out_yaml)
        hd.scale_hands(doc, m.hands)
        out_yaml = _dump_yaml(doc)
    # Finger markers copy the hand21 markers' offsets, so they are added after the hands are scaled.
    out_yaml = with_soma_fingers(out_yaml)
    # The new skeleton's parent is the base, in both databases.
    copy_skeleton_chain(session, registry, m.base_id)
    copy_skeleton_chain(registry, session, m.base_id)
    skeleton_id = import_skeleton_str(
        registry, out_yaml, name=label, parent_id=m.base_id, person_label=subject.person_name,
        source=SKELETON_SOURCE,
        notes=f"median on trial {subject.trial_id} ({subject.t0:.1f}-{subject.t1:.1f} s), "
              f"sequence {subject.sequence_id}")
    registry.commit()
    copy_skeleton_chain(registry, session, skeleton_id)
    session.commit()
    up = [round(float(v), 3) for v in m.calibration.up]
    cid = add_result(session, subject.person_id, subject.trial_id, "body",
                     method={**subject.method(), "method": "median", "base_skeleton_id": m.base_id, "up": up,
                             "up_from": "floor" if subject.floor_z else "person",
                             "shoulder_centre": m.calibration.shoulder_centre, **(method or {})},
                     metrics={"dimensions": m.dimensions, **shoulder_metrics(m.calibration), "hands": m.hands},
                     skeleton_id=skeleton_id,
                     pose_detection_run_id=subject.detection_run_id, accepted_at=_now() if accept else None)
    bc.store_keypoint_models(session, cid, m.calibration.keypoints)
    return skeleton_id, cid


def shoulder_metrics(cal: bc.BodyCalibration) -> dict:
    """The functional shoulder fit beside the dimensions, empty without one."""
    return {"shoulder_fit": cal.shoulder.metrics()} if cal.shoulder is not None else {}


@dataclass
class Comparison:
    """A calibrated skeleton against this trial's keypoint medians, with its keypoint model."""

    subject: Subject
    skeleton_id: str
    skeleton_name: str
    source_calibration_id: str
    source_session: str | None  # path of the session it was calibrated in, when not this one
    models: list[bc.KeypointModel]
    rows: list[dict]


def compare_skeleton(conn: sqlite3.Connection, registry: sqlite3.Connection, subject: Subject, skeleton: str,
                     source_session: str | None = None) -> Comparison:
    """Raise ValueError if no body result in this session or *source_session* made *skeleton*."""
    skeleton_id, name, text = find_skeleton(conn, registry, skeleton)
    source_conn, source_path = conn, None
    source_id = bc.body_calibration_of_skeleton(conn, skeleton_id)
    if source_id is None and source_session:
        source_conn = sqlite3.connect(f"file:{Path(source_session).as_posix()}?mode=ro", uri=True)
        source_path = str(source_session)
        source_id = bc.body_calibration_of_skeleton(source_conn, skeleton_id)
    if source_id is None:
        raise LookupError(f"no body calibration made {name} in this session"
                          + (" or in the other session" if source_session else ""))
    models = bc.load_keypoint_models(source_conn, source_id)
    kp = subject.keypoints(conn)
    model = bc.BodyModel(yaml.safe_load(text), "soma77", set(kp.names),
                         root_skeleton(conn, registry, skeleton_id))
    X = bc.triangulate_keypoints(kp, subject.cameras, model.names, model.min_conf)
    stats = bc.median_dimensions(model, X, kp.times)
    rest = model.rest_keypoint_lengths(np.ones(len(model.dims)))
    rows = [{"dimension": d.name, "trial_mm": round(stats[d.name].keypoint_median * 1000, 1),
             "skeleton_mm": round(rest[d.name] * 1000, 1),
             "difference_mm": round((stats[d.name].keypoint_median - rest[d.name]) * 1000, 1),
             "chunk_spread_mm": round(stats[d.name].chunk_spread * 1000, 1)} for d in model.dims]
    return Comparison(subject, skeleton_id, name, source_id, source_path, models, rows)


def accept_used(session: sqlite3.Connection, registry: sqlite3.Connection, c: Comparison,
                *, accept: bool = True) -> str:
    """Store the use of an existing skeleton as the person's body result; return the calibration id.

    A skeleton with SOMA-77 body markers but no finger markers is not used as it is: the result's skeleton
    is a child of it with the finger markers added (:func:`with_soma_fingers`).

    Args:
        session: The session database, open for writing.
        registry: The registry database, open for writing.
        c: The comparison of the skeleton with the trial.
        accept: Whether to mark the result accepted.

    Returns:
        The calibration id (``subject_calibrations.id``).

    Raises:
        ValueError: The skeleton is in neither the session nor the registry.
    """
    subject = c.subject
    skeleton_id = c.skeleton_id
    text = find_skeleton(session, registry, skeleton_id)[2]
    fingered = with_soma_fingers(text)
    if fingered != text:
        copy_skeleton_chain(session, registry, c.skeleton_id)
        skeleton_id = import_skeleton_str(
            registry, fingered, name=f"{c.skeleton_name} + finger markers", parent_id=c.skeleton_id,
            person_label=subject.person_name, source=SKELETON_SOURCE,
            notes=f"skeleton {c.skeleton_id} with the soma77-fingers markers")
        registry.commit()
    copy_skeleton_chain(registry, session, skeleton_id)
    session.commit()
    cid = add_result(session, subject.person_id, subject.trial_id, "body",
                     method={**subject.method(), "used_skeleton": c.skeleton_id, "source_session": c.source_session},
                     metrics={"comparison": c.rows}, skeleton_id=skeleton_id,
                     source_calibration_id=c.source_calibration_id,
                     pose_detection_run_id=subject.detection_run_id, accepted_at=_now() if accept else None)
    bc.store_keypoint_models(session, cid, c.models)
    return cid


def make_pose(conn: sqlite3.Connection, registry: sqlite3.Connection, subject: Subject,
              skeleton: str | None = None, fps: float = 60.0) -> tuple[str, str, CalibrationPose]:
    """(skeleton id, skeleton name, pose) of the trial. *skeleton*: default that of the accepted body result."""
    if skeleton is None:
        accepted = accepted_calibration(conn, subject.person_id, "body")
        if accepted is None:
            raise ValueError(f"{subject.person_name} has no accepted body calibration")
        skeleton = accepted["skeleton_id"]
    skeleton_id, name, text = find_skeleton(conn, registry, skeleton)
    return skeleton_id, name, fit_pose(text, subject.keypoints(conn, fps), subject.cameras)


def store_pose(session: sqlite3.Connection, registry: sqlite3.Connection, subject: Subject, skeleton_id: str,
               pose: CalibrationPose, fps: float = 60.0) -> str:
    """Store the pose as a run of the session and return its id."""
    copy_skeleton_chain(registry, session, skeleton_id)
    session.commit()
    return store_pose_run(
        session, pose, sequence_id=subject.sequence_id, person_id=subject.sequence_person,
        subject_id=subject.person_id, skeleton_id=skeleton_id, trial_id=subject.trial_id,
        extrinsic_calibration_id=subject.extrinsic_calibration_id, camera_labels=subject.cameras.labels,
        name=f"Calibration pose {subject.person_name} {subject.trial_name}",
        notes=f"{int(pose.valid.sum())} of {len(pose.times)} frames posed at {fps:g} per second")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
