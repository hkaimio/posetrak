# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The data of a dot review over several subjects (:mod:`app.ui.dot_timeline`).

The slots of all subjects are in one list, grouped by subject and bone. In the review a slot is a
key (:func:`posetrak.markers.joint.slot_keys`): the marker name, preceded by the subject's name
only where two subjects have a marker of it. The session stores the marker name and the subject.
A stored decision or proposal that names no subject is of the one subject with that marker name.

Each subject's slots are predicted from its own pose run and refitted into its own placement sets;
the refit proposes every undecided tracklet among the slots of all of them, each with the distance
limits of its subject. Which subjects' rows are shown also decides which proposals are walked,
accepted in bulk and counted in the progress table; it changes nothing that is stored or fitted.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from app.ui.dot_timeline import SECTION_OF, ReviewData, rest_positions, rigid_positions
from posetrak.calibration.session_cameras import load_camera_states
from posetrak.db.db import resolve_id_prefix
from posetrak.markers import fit
from posetrak.markers.bones import BodyPose
from posetrak.markers.joint import JointPose, joint_key, slot_keys
from posetrak.markers.placements import load_set, newest_set, same_bones, write_set
from posetrak.markers.proposals import limits_for
from posetrak.markers.review import Edit, Proposal, save_proposals
from posetrak.subject.markers import module_slots


def resolve_subjects(conn, trial_id: str, arguments: list[str]) -> list[tuple[str, str | None]]:
    """(subject id, attachment file or None) of ``SUBJECT=FILE`` arguments; SUBJECT is a subject of
    the trial's capture by id, name or id prefix."""
    capture = conn.execute("SELECT capture_id FROM trials WHERE id=?", (trial_id,)).fetchone()[0]
    out = []
    for argument in arguments:
        who, _, path = argument.partition("=")
        row = conn.execute("SELECT id FROM capture_subjects WHERE capture_id=? AND name=? AND deleted=0",
                           (capture, who)).fetchone()
        out.append((row[0] if row else resolve_id_prefix(conn, "capture_subjects", who), path or None))
    return out


class JointReviewData(ReviewData):
    """:class:`ReviewData` over the slots of several subjects."""

    def __init__(self, conn, trial_id: str, detection_run_id: str,
                 subjects: list[tuple[str, str | None]]) -> None:
        """*subjects* are (subject id, attachment file listing its slots, or None for those of its
        placement set alone).

        Raises
        ------
        ValueError
            For a subject named twice, unknown, or without a placement set.
        """
        if len({s for s, _ in subjects}) != len(subjects):
            raise ValueError("a subject is named twice")
        self._files = dict(subjects)
        super().__init__(conn, trial_id, detection_run_id, subjects)

    # --- the slots -------------------------------------------------------------------------

    def _load_slots(self) -> None:
        self.subject_names, self.sets, self.subject_rows, self.markers = {}, {}, {}, {}
        for subject, path in self._files.items():
            row = self.conn.execute("SELECT name FROM capture_subjects WHERE id=?", (subject,)).fetchone()
            if row is None:
                raise ValueError(f"the session has no person or object {subject}")
            name = self.subject_names[subject] = row[0]
            self.sets[subject] = newest_set(self.conn, subject)
            if self.sets[subject] is None:
                raise ValueError(f"{name} has no placement set: import one first (posetrak markers import)")
            listed = {}
            if path is not None:
                listed = {m["name"]: m for m in yaml.safe_load(Path(path).read_text(encoding="utf-8"))["markers"]}
            head, found = load_set(self.conn, self.sets[subject])
            for slot, bone in module_slots(self.conn, head.base_skeleton_id).items():
                listed.setdefault(slot, {"name": slot, "parent_joint": bone})
            rows = {r.marker_name: r for r in found}
            self.subject_rows[subject] = rows
            for r in rows.values():
                listed[r.marker_name] = {"name": r.marker_name, "parent_joint": r.parent_joint,
                                         "offset": list(r.offset)}
            self.markers[subject] = listed
        self.key_of = slot_keys({s: list(m) for s, m in self.markers.items()}, self.subject_names)
        self.slot_of = {key: slot for slot, key in self.key_of.items()}
        self.shown = set(self.subject_names)
        self.groups, self._group_subject, self.positions = {}, {}, {}
        self._positions: dict[str, dict] = {}
        for subject, markers in self.markers.items():
            for m in markers.values():
                group = f"{self.subject_names[subject]} · {m['parent_joint']}"
                self._group_subject[group] = subject
                self.groups.setdefault(group, []).append(self.key_of[subject, m["name"]])
            found = (rest_positions(self.conn, self.detection_run_id, set(markers), self.pose_run_of(subject))
                     or rigid_positions([m for m in markers.values() if "offset" in m]))
            self._positions[subject] = {self.key_of[subject, m]: p for m, p in found.items()}
            self.positions.update(self._positions[subject])
        self.group_of = {s: g for g, slots in self.groups.items() for s in slots}
        self.unplaced = frozenset(key for (subject, marker), key in self.key_of.items()
                                  if marker not in self.subject_rows[subject])

    def subject_of(self, slot: str) -> str | None:
        return self.slot_of.get(slot, (None, slot))[0]

    def show_subject(self, subject: str, on: bool) -> None:
        self.shown.add(subject) if on else self.shown.discard(subject)

    def visible(self, slot: str | None) -> bool:
        subject = self.subject_of(slot) if slot else None
        return subject is None or subject in self.shown

    def group_visible(self, group: str) -> bool:
        return self._group_subject[group] in self.shown

    def likely_slots_of(self, t, current: str | None) -> list[str]:
        """As for one subject, among the slots of the subject of the present or proposed slot:
        places on two subjects cannot be compared."""
        anchor = current if current in self.slot_of else self.anchor_slot(t)
        self.positions = self._positions.get(self.subject_of(anchor) if anchor else None, {})
        return super().likely_slots_of(t, current)

    # --- stored names ----------------------------------------------------------------------

    def _key(self, subject: str | None, slot: str | None) -> str | None:
        """The key of a stored marker name of *subject*, or of the one subject that has it."""
        if not slot or slot in SECTION_OF or (slot in self.slot_of and subject in (None, self.slot_of[slot][0])):
            return slot
        if subject is not None:
            return self.key_of.get((subject, slot), slot)
        found = [key for (_, marker), key in self.key_of.items() if marker == slot]
        return found[0] if len(found) == 1 else slot

    def _shown_proposals(self, ranges, clock) -> list[Proposal]:
        return [replace(p, slot=self._key(p.subject_id, p.slot),
                        switch_slot=self._key(None, p.switch_slot),
                        unsettled_previous_slot=p.unsettled_previous_slot and self._key(None, p.unsettled_previous_slot))
                for p in super()._shown_proposals(ranges, clock)]

    def _edit_in(self, e: Edit) -> Edit:
        return replace(e, slot=self._key(e.subject_id, e.slot))

    def _edit_out(self, e: Edit) -> Edit:
        return replace(e, slot=self.slot_of.get(e.slot, (None, e.slot))[1])

    # --- the refit -------------------------------------------------------------------------

    def pose_run_of(self, subject: str) -> str | None:
        """The pose run of the newest pass over the subject, else of its newest proposal."""
        for table in ("dot_proposal_passes", "dot_assignment_proposals"):
            row = self.conn.execute(
                f"SELECT pose_run_id FROM {table} WHERE detection_run_id=? AND subject_id=?"
                " AND pose_run_id IS NOT NULL ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (self.detection_run_id, subject)).fetchone()
            if row:
                return row[0]
        return None

    def refitter(self) -> fit.Refitter:
        slots, saved, priors, locked, limits, caps, poses, joints = {}, {}, {}, set(), {}, {}, {}, {}
        stored_costs = fit.max_cost_of(self.stored.values())
        for subject, markers in self.markers.items():
            name, run = self.subject_names[subject], self.pose_run_of(subject)
            if run is None:
                raise ValueError(f"no proposal pass over {name} says which pose run predicts its slots: run "
                                 "posetrak markers propose over all subjects")
            skeleton = self.conn.execute(
                "SELECT COALESCE((SELECT skeleton_id FROM tracking_run_persons WHERE run_id=r.id AND subject_id=?),"
                " r.skeleton_id) FROM tracking_runs r WHERE r.id=?", (subject, run)).fetchone()[0]
            if not same_bones(self.conn, load_set(self.conn, self.sets[subject])[0].base_skeleton_id, skeleton):
                raise ValueError(f"the placements of {name} are expressed in other bones than those of its pose run")
            pose = poses[subject] = BodyPose(self.conn, run)
            placed, mine, fixed = fit.read_rows(self.subject_rows[subject].values())
            named = {**{m: v["parent_joint"] for m, v in markers.items()}, **placed}
            known = fit.catalog_priors(pose, named)
            joints[subject] = set(named.values()) | {p.joint for p in known.values()}

            def tagged(p, subject=subject):
                return replace(p, name=self.key_of[subject, p.name], joint=joint_key(subject, p.joint))

            row = self.conn.execute(
                "SELECT max_cost_px FROM dot_proposal_passes WHERE detection_run_id=? AND subject_id=?"
                " ORDER BY created_at DESC, rowid DESC LIMIT 1", (self.detection_run_id, subject)).fetchone()
            for marker, joint in named.items():
                key = self.key_of[subject, marker]
                slots[key] = joint_key(subject, joint)
                limits[key] = limits_for(list(mine.values()))
                caps[key] = row[0] if row else stored_costs
            saved.update({p.name: p for p in map(tagged, mine.values())})
            priors.update({p.name: p for p in map(tagged, known.values())})
            locked |= {self.key_of[subject, m] for m in fixed}
        if not saved:
            raise ValueError("no slot has an offset")
        shot = self.conn.execute("SELECT capture_id FROM trials WHERE id=?", (self.trial_id,)).fetchone()[0]
        tracklets = {(c, i): (self.stored[c, i], t.frames) for c, mine in self.tracklets.items() for i, t in mine.items()}
        return fit.Refitter(self.clock, load_camera_states(self.conn, shot), JointPose(poses, joints), tracklets,
                            slots, saved, priors, limits=[limits[k] for k in slots],
                            max_cost=np.array([caps[k] for k in slots]), locked=frozenset(locked))

    def save_refit(self, held: tuple[str, int] | None = None) -> tuple[str, str]:
        """Write a new placement set for each subject the refit fitted a slot of, and the proposals
        as one new proposal set; returns the new placement sets, comma separated, and the proposal
        set."""
        result, now = self.refit, f"{datetime.now():%Y-%m-%d %H:%M:%S}"
        sets, written = dict(self.sets), []
        for subject, markers in self.markers.items():
            inputs = [(*i[:4], self.slot_of[i[4]][1]) for i in result.inputs if self.subject_of(i[4]) == subject]
            if not inputs:
                continue
            placed = {}
            for marker in markers:
                p = result.placements.get(self.key_of[subject, marker])
                if p is not None:
                    placed[marker] = replace(p, placement=replace(
                        p.placement, name=marker, joint=p.placement.joint.split(":", 1)[1]))
            sets[subject] = write_set(
                self.conn, subject, "review", load_set(self.conn, self.sets[subject])[0].base_skeleton_id,
                fit.rows_after(SimpleNamespace(placements=placed), self.subject_rows[subject], list(markers)),
                name=f"review {self.subject_names[subject]} {now}", parent_id=self.sets[subject],
                pose_run_id=self.pose_run_of(subject), detection_run_id=self.detection_run_id, fit_inputs=inputs)
            written.append(sets[subject])
        subject_of_set = {s: subject for subject, s in self.sets.items()}
        rows = []
        for cam, mine in self.tracklets.items():
            for tid, t in mine.items():
                p, change = result.proposals.get((cam, tid)), self.changed.get((cam, tid))
                if p is None:
                    p = t.proposal
                else:
                    # a row without a slot stays with whoever was nearest in the stored one
                    subject = (self.subject_of(p.slot) if p.slot else
                               subject_of_set.get(self.stored[cam, tid].placement_set_id))
                    p = replace(p, placement_set_id=sets.get(subject), subject_id=subject,
                                pose_run_id=self.pose_run_of(subject) if subject else None)
                previous = None
                if change is not None and self.settled_as((cam, tid)) is None:
                    previous = change.previous or ""
                elif (cam, tid) == held and not all(self.decided(t, part) for part in self.parts_of(t)):
                    previous = t.proposal.slot or ""
                if previous == (p.slot or ""):
                    previous = None
                if p.slot in self.slot_of:
                    subject, marker = self.slot_of[p.slot]
                    p = replace(p, slot=marker, subject_id=subject)
                rows.append(replace(p, unsettled_previous_slot=previous))
        return ", ".join(written), save_proposals(self.conn, self.detection_run_id, None, rows)
