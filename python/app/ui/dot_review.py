# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Dot-assignment review: check and correct which marker slot each dot tracklet is.

    python -m app.ui.dot_review SESSION_DB TRIAL DETECTION_RUN ATTACHMENT.yaml [--placements PLACED.yaml]
    python -m app.ui.dot_review SESSION_DB TRIAL DETECTION_RUN SUBJECT=ATTACHMENT.yaml SUBJECT=ATTACHMENT.yaml ...

The second form reviews several subjects over the same dots: the sheet shows the slot rows of each,
a selector chooses whose rows are shown and walked, and an assignment names subject and slot (see
:mod:`app.ui.dot_review_subjects`).

A dope sheet shows, for one camera at a time, a row per marker slot (grouped by body
part, groups collapsible) and a bar per tracklet on its slot's row; where tracklets of a slot
overlap in time, the slot takes further rows, so that each can be seen and clicked, and a magenta
hatch marks the overlap. A bar is coloured by
how far its automatic proposal can be trusted and gets a white border once a person has
confirmed or changed it. The frame view shows the tracklets of the camera around the
selected one, with their slots; clicking a ring selects that tracklet. Right-click a bar
or ring to assign it to a slot, split it, forbid its slot, mark it as not a marker, or clear
the edits made to it. Edits are stored per trial (posetrak.markers.review). "Assign to" begins
with the numbered likely slots (:func:`likely_slots`), followed by every slot under its bone.

Dragging in the ruler makes a time range to learn from or to score against; right-click a range
in the ruler to delete it. The menu of a learn range also marks the rest of the camera in it as
not a marker: every tracklet lying wholly inside with no part decided, except those proposed for the
subject or subjects chosen (the entry says how many); in bulk and as one action. The table under the dope sheet gives the progress per range and camera,
and clicking a cell goes to its first undecided tracklet. Inside a score range the proposals are
those of the set pinned on it and "accept all high" does nothing (posetrak.markers.ranges).

After a decision the slots' places are refitted in the background from the decisions so far and
the proposals of undecided tracklets are recomputed (posetrak.markers.fit), starting from the
newest placement set of the reviewed subject in the session (posetrak.markers.placements). Without
one, or with --placements PLACED.yaml, it starts from that file, by default the offsets of
ATTACHMENT.yaml; without any offset there is nothing to refit. Labels are never copied from one camera to another. The selected tracklet
keeps its proposal until another one is selected.

A bar whose proposed slot changed has a dot in its corner until it is settled (hover: what it
was); "Changed" lists them with the proposal first seen and the present one. An entry stays,
however often it is looked at, until the tracklet is decided: "Right" (A) decides the new
proposal, "Revert" (R) the previous one; where a change to no slot is right the previous slot is
refused, and reverting a change from no slot refuses the new one. Any other decision settles it
too. Settled entries stay listed, marked, until "Clear settled" or the window closes; undo
reopens them. A later refit that changes an unsettled entry again keeps its previous proposal,
and one that changes back to it removes the entry.

"Flags" lists decisions that disagree with the geometry, with the evidence; nothing changes
them. "Clear flag" (F) says that the decision stands: the assignment is not touched, the
clearing is stored in the session, and the flag comes back only if it says something materially
new (posetrak.markers.fit.still_dismissed). Cleared ones are listed last, with "Restore".

Inside a score range nothing
updates and its decisions feed no refit. "Save placements" writes the refitted placements as a new
placement set, with the skeleton composed from it, and a new proposal set. The proposals keep what
was still to be settled, so that "Changed" lists it again when the review is opened on them.

A tracklet that changes from one dot to another is split at the playhead; its parts are
separate bars, and keys act on the part under the playhead.

An undecided proposal that is not high carries the letter of its reason on the bar (see
:data:`CHECK_REASONS`), and the line under the view spells it out. Where the proposal pass
found a stretch sitting on another slot, ticks on the bar mark its ends, and W cuts there
and gives the stretch to that slot.

Tracklets without a slot are sorted into groups on rows of their own
(posetrak.markers.unassigned). Possibly missed markers are walked by N and C like proposals, on the
row of the slot they may be, and key 1 assigns that slot. The tracklets of a cluster, a marker that
moves with a bone and that no slot accounts for, can be assigned together from the menu of one of
them: that one counts as decided by itself and so places the slot, the others as decided in bulk.
Right-clicking the heading "Far from everything" marks all of the camera's, or of one learn range,
as not a marker, in bulk and as one action; tracklets in score ranges are left. "On another
subject" holds those whose nearest slot belongs to a subject that is not shown.

Keys:
    N       next undecided tracklet (or part) with a proposal on the slot row being walked
    M       first undecided one of the next slot row
    C       like N, among those whose proposal is not high confidence
    A       accept the proposal; on a changed one: the change is right
    R       revert a changed proposal to the previous one
    F       clear the flags of the part under the playhead
    1-8     assign the likely slot of that number
    Space   list of all slots with a filter box; assign
    S       split at the playhead
    W       split off the stretch that may be another dot and assign it there
    U       next undecided tracklet (or part) without a slot in the focused camera
    Delete  not a marker; with several selected, all of the undecided ones
    O       marker of another subject
    P       play the selected tracklet or part in a loop; again to stop
    Ctrl+Z  undo
    Z       whole frame / zoom to the selection
    Left, Right  step a frame

U walks every undecided part without a slot, of all groups, of the focused camera in order of
start time (then tracklet number) from the selected one, or from the playhead where none is
selected, and starts over after the last. It leaves the walk of N, M and C where it was. With
Delete it marks false detections one after another without the mouse.

Several parts are selected at once by dragging a box over the bars (every part whose bar the box
touches), and Ctrl+click adds or removes one. Delete then marks the undecided ones as not a marker,
in bulk and as one action; decided ones and those with time in a score range are left, and the
line under the view says how many. The other keys act on a single selection only.

Deciding leaves the selection and the playhead where they are, so that the decision can be
checked on the frames around it; N, M and C move on.

N and C walk one slot row of the focused camera in time order, then the next row down the sheet,
then the next camera. The row walked is the one the tracklet was on when it was selected: giving it
another slot does not move the walk there. With "all cameras by time", N and C go through all
cameras and slots by time instead; M goes to the next slot row either way, and N goes on by time
from there.
"""
from __future__ import annotations

import bisect
import sqlite3
import sys
import traceback
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from PySide6.QtCore import QElapsedTimer, QEvent, QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QToolTip, QVBoxLayout, QWidget,
)

from app.pose.frame_service import FrameService
from posetrak.calibration.session_cameras import load_camera_states
from posetrak.db.db import resolve_id_prefix
from posetrak.markers import fit
from posetrak.markers.bones import BodyPose
from posetrak.markers.catalog import catalog_dir, load_marker_module
from posetrak.markers.placements import base_of, load_set, newest_set, rows_of_markers, same_bones, write_set
from posetrak.markers.ranges import Range, RunClock, add_range, load_ranges, progress, remove_range, shown_proposals
from posetrak.markers.reference import from_reference, rest_bones
from posetrak.markers.review import (
    NOT_A_MARKER, OTHER_SUBJECT, Edit, FlagDismissal, Proposal, add_edit, add_flag_dismissal, decisions,
    effective_slot, is_decided, load_edits, load_flag_dismissals, overlaps, parts, remove_edit,
    remove_flag_dismissal, save_proposals, tracklet_segments,
)
from posetrak.markers.tracklets import collect_tracklets
from posetrak.markers.unassigned import Group, Groups, open_frames

ROW_H = 18
LABEL_W = 170
RULER_H = 22
UNASSIGNED = "Unassigned"           # tracklets nobody has decided about, while they are not grouped
MISSED = "Possibly a missed marker"
CLUSTERS = "Unplaced clusters"
NEAR = "Near a slot"
ELSEWHERE = "On another subject"
FAR = "Far from everything"
UNSEEN = "Without a pose"
CLUTTER = "Not a marker"
OTHER = "Other subject"
SECTION_OF = {None: UNASSIGNED, NOT_A_MARKER: CLUTTER, OTHER_SUBJECT: OTHER}
GROUP_SECTION = {"missed": MISSED, "cluster": CLUSTERS, "near": NEAR, "far": FAR, "unseen": UNSEEN}
SECTIONS = (UNASSIGNED, MISSED, CLUSTERS, NEAR, ELSEWHERE, FAR, UNSEEN, CLUTTER, OTHER)
DUPLICATE_COLOUR = "#ff2fd0"
HISTORY_SLOTS = 4                   # likely slots taken from earlier corrections at most
PROPOSAL_COLOURS = {"high": "#46a05a", "medium": "#c8aa32", "review": "#d25a3c", "none": "#787878"}
EDIT_COLOUR = "#2f6fe0"
RANGE_COLOURS = {"learn": "#3c8cd2", "score": "#e07a1f"}
#: proposal check reason -> (letter on the bar, text under the view); see posetrak.markers.autolabel
CHECK_REASONS = {
    "may_switch": ("S", "may change dots"),
    "gap_switch": ("G", "may have changed dots across a short gap"),
    "conflict": ("C", "another camera's tracklet of the slot does not meet it"),
    "slot_taken": ("T", "a nearer slot was held by another tracklet"),
    "far": ("F", "far from the slot ({cost:.0f} px)"),
    "small_margin": ("M", "another slot is nearly as near (margin {margin:.0f} px)"),
}


@dataclass
class Tracklet:
    camera_id: str
    tracklet_id: int
    first_frame: int
    last_frame: int
    frames: dict            # frame -> (x, y) distorted pixels
    proposal: Proposal | None


def mirror_group(name: str) -> str:
    """The same body part on the other side: forearm.L -> forearm.R."""
    for a, b in ((".L", ".R"), (".R", ".L"), ("_L", "_R"), ("_R", "_L")):
        if name.endswith(a):
            return name[: -len(a)] + b
    return name


def likely_slots(proposed: str | None, current: str | None, corrections, positions: dict, n: int = 8) -> list[str]:
    """Up to *n* slots a tracklet proposed as *proposed* and now on *current* is likely to belong to.

    First those chosen before in place of *proposed*, most often first and at most
    :data:`HISTORY_SLOTS`, so that nearby slots are not pushed out; *corrections* are
    (proposed slot, chosen slot) pairs, and a pair of the other body side counts mirrored.
    Then the slots nearest to *current* (without one, to *proposed*) in *positions* (slot ->
    point on a body in its rest pose), those of the opposite side last.
    """
    chosen: Counter = Counter()
    for was, now in corrections:
        if was == proposed:
            chosen[now] += 1
        elif was is not None and was == mirror_group(proposed or ""):
            chosen[mirror_group(now)] += 1
    anchor = current if current in positions else proposed
    near: list[str] = []
    if anchor in positions:
        def rank(s):
            opposite = mirror_group(s) != s and mirror_group(anchor) != anchor and s[-1] != anchor[-1]
            return opposite, float(np.linalg.norm(np.subtract(positions[s], positions[anchor])))
        near = sorted(positions, key=rank)
    first = sorted(chosen, key=lambda s: (-chosen[s], near.index(s) if s in near else len(near)))
    first = [s for s in first if s != current][:HISTORY_SLOTS]
    return [s for s in dict.fromkeys(first + near) if s != current][:n]


def rest_positions(conn, detection_run_id: str, slots, pose_run: str | None = None) -> dict[str, np.ndarray]:
    """Where the catalog's markers among *slots* sit on the rest pose of the skeleton of *pose_run*,
    by default the one the newest proposals were made from; empty without such a skeleton or catalog
    markers."""
    row = (pose_run,) if pose_run else conn.execute(
        "SELECT pose_run_id FROM dot_assignment_proposals WHERE detection_run_id=?"
        " ORDER BY created_at DESC LIMIT 1", (detection_run_id,)).fetchone()
    placed = [m for path in sorted(catalog_dir().glob("*.marker-module.yaml"))
              for m in load_marker_module(path.read_text(encoding="utf-8")).slots
              if m.name in slots and None not in (m.along, m.lateral, m.anterior)]
    if row is None or row[0] is None or not placed:
        return {}
    pose = BodyPose(conn, row[0])
    if not pose._blobs:
        return {}
    bones, _ = rest_bones(pose.layout, pose.layout.decode_state_blob(pose._blobs[0]))
    front, up = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    return {m.name: from_reference(*bones[m.parent_joint], front, up,
                                   {"along": m.along, "lateral": m.lateral, "anterior": m.anterior})[0]
            for m in placed if m.parent_joint in bones}


def rigid_positions(markers) -> dict[str, np.ndarray]:
    """The offsets of *markers* (attachment entries) when all ride on one joint, as on a rigid
    object, where they are places in one frame; empty otherwise."""
    if len({m["parent_joint"] for m in markers}) != 1:
        return {}
    return {m["name"]: np.asarray(m["offset"], float) for m in markers if m.get("offset") is not None}


@dataclass
class Change:
    """A proposal the refit changed."""

    previous: str | None            # the slot proposed before the first change
    new: str | None                 # the slot proposed now; once settled, the one that was settled
    cleared: bool = False           # settled and removed from the list


class ReviewData:
    """Proposals, edits and tracklet positions of one trial, and the edits' persistence."""

    ranges: list[Range] = []
    group_of: dict[str, str] = {}              # the slots, in the order of their rows
    refit: fit.Result | None = None            # the last refit applied; None while proposals are the stored ones
    unassigned: Groups | None = None           # groups of the tracklets without a slot, once computed
    changed: dict = {}                         # (camera, tracklet id) -> Change
    stored: dict = {}                          # (camera, tracklet id) -> the stored proposal shown without a refit
    dismissals: list = []                      # the stored FlagDismissals of the review
    attachment: str | None = None
    placements: str | None = None
    subject_id: str | None = None              # capture_subjects.id of whose markers are reviewed
    placement_set: str | None = None           # the set the review started from; None: from files
    rows: dict = {}                            # slot -> placements.Row the review started from
    subject_names: dict = {}                   # capture_subjects.id -> name, where several are reviewed

    def __init__(self, conn, trial_id: str, detection_run_id: str, attachment: str,
                 placements: str | None = None) -> None:
        self.conn, self.trial_id, self.detection_run_id = conn, trial_id, detection_run_id
        shot_id = conn.execute("SELECT capture_id FROM trials WHERE id=?", (trial_id,)).fetchone()[0]
        self.clock = RunClock(conn, detection_run_id)
        self.svid_by_cam, self.labels = self.clock.svid_by_cam, self.clock.labels
        self.videos = {r["camera_instance_id"]: r["file_path"]
                       for r in conn.execute("SELECT camera_instance_id, file_path FROM capture_videos WHERE shot_id=?", (shot_id,))}
        self.attachment, self.placements = attachment, placements
        self._load_slots()
        self.dismissals = load_flag_dismissals(conn, trial_id, detection_run_id)
        self.ranges = load_ranges(conn, trial_id, detection_run_id)
        proposals = {(p.camera_id, p.tracklet_id): p for p in self._shown_proposals(self.ranges, self.clock)}
        self.ranges = load_ranges(conn, trial_id, detection_run_id)                    # with new pins
        self.stored = dict(proposals)
        self.tracklets: dict[str, dict[int, Tracklet]] = {}
        for cam in sorted({c for c, _ in proposals}):
            mine = {tid: p for (c, tid), p in proposals.items() if c == cam}
            lo, hi = min(p.first_frame for p in mine.values()), max(p.last_frame for p in mine.values())
            found = collect_tracklets(conn, detection_run_id, self.svid_by_cam[cam], lo, hi)
            self.tracklets[cam] = {tid: Tracklet(cam, tid, p.first_frame, p.last_frame, found.get(tid, {}), p)
                                   for tid, p in mine.items()}
        self._load_edits()
        self.changed = self._saved_changes()
        # one entry per action: steps ("add"|"remove", Edit) or ("dismiss"|"restore", FlagDismissal)
        self.undo: list[list[tuple[str, Edit | FlagDismissal]]] = []

    # --- the slots; overridden where several subjects are reviewed ---------------------------

    def _load_slots(self) -> None:
        """Whose markers are reviewed and the slot list: :attr:`groups`, :attr:`group_of`,
        :attr:`positions`."""
        self.subject_id = self._subject()
        if self.placements is None and self.subject_id is not None:
            self.placement_set = newest_set(self.conn, self.subject_id)
        markers = self._markers()
        self.groups: dict[str, list[str]] = {}
        for m in markers:
            self.groups.setdefault(m["parent_joint"], []).append(m["name"])
        self.group_of = {s: g for g, slots in self.groups.items() for s in slots}
        self.positions = rest_positions(self.conn, self.detection_run_id, self.group_of) or rigid_positions(markers)

    def _shown_proposals(self, ranges: list[Range], clock) -> list[Proposal]:
        return shown_proposals(self.conn, self.detection_run_id, ranges, clock, pin=True)

    def _edit_in(self, e: Edit) -> Edit:
        """A stored edit as the review holds it."""
        return e

    def _edit_out(self, e: Edit) -> Edit:
        """An edit of the review as it is stored."""
        return e

    def subject_of(self, slot: str) -> str | None:
        return self.subject_id

    def visible(self, slot: str | None) -> bool:
        """Whether *slot* is one that is shown and walked."""
        return True

    def group_visible(self, group: str) -> bool:
        return True

    def _markers(self) -> list[dict]:
        """The entries of the slot list, overridden and extended by the placements the review starts
        from; sets :attr:`rows` to those placements."""
        def read(path):
            with open(path, encoding="utf-8") as f:
                return yaml.safe_load(f)["markers"]

        listed = {m["name"]: m for m in read(self.attachment)}
        if self.placement_set is not None:
            rows = load_set(self.conn, self.placement_set)[1]
        else:
            found = {**listed, **({m["name"]: m for m in read(self.placements)} if self.placements else {})}
            listed = {**found, **listed}       # a slot only the placements name can be assigned too
            rows = rows_of_markers([m for m in found.values() if m.get("offset") is not None])
        self.rows = {r.marker_name: r for r in rows}
        for r in rows:
            listed[r.marker_name] = {"name": r.marker_name, "parent_joint": r.parent_joint, "offset": list(r.offset)}
        return list(listed.values())

    def _subject(self) -> str | None:
        """The one subject of the pose run behind the proposals, else of the proposals; None if
        neither names exactly one."""
        for query, key in (("SELECT DISTINCT subject_id FROM tracking_run_persons WHERE run_id=?", self.pose_run()),
                           ("SELECT DISTINCT subject_id FROM dot_assignment_proposals WHERE detection_run_id=?",
                            self.detection_run_id)):
            found = [r[0] for r in self.conn.execute(query, (key,)) if r[0] is not None]
            if len(found) == 1:
                return found[0]
        return None

    def _saved_changes(self) -> dict:
        """The changes that were unsettled when the stored proposals were saved, and still are."""
        out = {}
        for key, p in self.stored.items():
            t = self.tracklets[key[0]][key[1]]
            if (p.unsettled_previous_slot is not None and not self.in_score_range(t, (t.first_frame, t.last_frame))
                    and not all(self.decided(t, part) for part in self.parts_of(t))):
                out[key] = Change(p.unsettled_previous_slot or None, p.slot)
        return out

    def _load_edits(self) -> None:
        self.edits: dict[tuple[str, int], list[Edit]] = {}
        for e in map(self._edit_in, load_edits(self.conn, self.trial_id, self.detection_run_id)):
            self.edits.setdefault((e.camera_id, e.tracklet_id), []).append(e)

    def time_of(self, cam: str, frame: int) -> float:
        return self.clock.time_of(cam, frame)

    def frame_at(self, cam: str, t: float) -> int:
        return self.clock.frame_at(cam, t)

    def reload_ranges(self) -> None:
        """Read the ranges again and give each tracklet the proposal now shown for it."""
        ranges = load_ranges(self.conn, self.trial_id, self.detection_run_id)
        found = self._shown_proposals(ranges, self)
        self.ranges = load_ranges(self.conn, self.trial_id, self.detection_run_id)     # with new pins
        for p in found:
            key = p.camera_id, p.tracklet_id
            t = self.tracklets.get(p.camera_id, {}).get(p.tracklet_id)
            if t is None:              # not one first listed by a pass run since the window opened
                continue
            if self.stored:
                self.stored[key] = p
            if self.refit is None or self.in_score_range(t, (t.first_frame, t.last_frame)):
                t.proposal = p         # a refitted proposal stays until the next pass, except where nothing updates
                if self.refit is not None:
                    self.changed.pop(key, None)           # nothing updates there any more
                    self.refit.proposals.pop(key, None)

    # --- the refit -------------------------------------------------------------------------

    def refitter(self) -> fit.Refitter:
        """The refit of this review, from the placements it started from.

        Raises
        ------
        ValueError
            Without any placed slot, without a pose run behind the proposals, or if that run's
            skeleton has other bones than the placements are expressed in.
        """
        slots, saved, locked = self._placements()
        if not saved:
            raise ValueError("no slot has an offset: import placements (posetrak markers import) or start with "
                             "--placements PLACED.yaml to refit while reviewing")
        pose_run = self.pose_run()
        if pose_run is None:
            raise ValueError("the proposals do not say which pose run they came from")
        if self.placement_set is not None:
            base = load_set(self.conn, self.placement_set)[0].base_skeleton_id
            if not same_bones(self.conn, base, self._pose_skeleton(pose_run)):
                raise ValueError(f"placement set {self.placement_set[:8]} is expressed in other bones than "
                                 "those of the pose run behind the proposals")
        pose = BodyPose(self.conn, pose_run)
        shot = self.conn.execute("SELECT capture_id FROM trials WHERE id=?", (self.trial_id,)).fetchone()[0]
        tracklets = {(c, i): (self.stored[c, i], t.frames) for c, mine in self.tracklets.items() for i, t in mine.items()}
        return fit.Refitter(self.clock, load_camera_states(self.conn, shot), pose, tracklets, slots, saved,
                            fit.catalog_priors(pose, slots), locked=locked, max_cost=fit.max_cost_of(self.stored.values()))

    def _placements(self):
        """(slot -> bone, placed slots, locked slots) the review starts from."""
        slots = {m["name"]: m["parent_joint"] for m in self._markers()}
        placed, saved, locked = fit.read_rows(self.rows.values())
        return {**slots, **placed}, saved, locked

    def _pose_skeleton(self, pose_run: str) -> str:
        """The skeleton of the reviewed subject in the pose run."""
        row = self.conn.execute(
            "SELECT COALESCE((SELECT skeleton_id FROM tracking_run_persons WHERE run_id=r.id AND subject_id=?),"
            " r.skeleton_id) FROM tracking_runs r WHERE r.id=?", (self.subject_id, pose_run)).fetchone()
        return row[0]

    def pose_run(self) -> str | None:
        row = self.conn.execute("SELECT pose_run_id FROM dot_assignment_proposals WHERE detection_run_id=?"
                                " AND pose_run_id IS NOT NULL ORDER BY created_at DESC LIMIT 1",
                                (self.detection_run_id,)).fetchone()
        return None if row is None else row[0]

    # --- changed proposals -----------------------------------------------------------------

    def _propose(self, key: tuple[str, int], proposal: Proposal) -> None:
        t = self.tracklets[key[0]][key[1]]
        was, t.proposal = t.proposal.slot, proposal
        if self.settled_as(key) is not None:
            return
        change = self.changed.get(key)
        if change is None:
            if proposal.slot != was and not all(self.decided(t, p) for p in self.parts_of(t)):
                self.changed[key] = Change(was, proposal.slot)
        elif proposal.slot == change.previous:
            del self.changed[key]
        else:
            change.new = proposal.slot

    def settled_as(self, key: tuple[str, int]) -> str | None:
        """What the decisions say about a changed proposal: ``right``, ``reverted``, ``decided`` (as
        something else), or None while some part is undecided or there is no change."""
        change = self.changed.get(key)
        if change is None:
            return None
        t = self.tracklets[key[0]][key[1]]
        found = set()
        for part in self.parts_of(t):
            if not self.decided(t, part):
                return None
            slot, origin = self.slot_at(t, part[0])
            if origin == "edit":
                found.add("right" if slot == change.new else "reverted" if slot == change.previous else "decided")
            else:                                  # only refused: which of the two proposals was
                refused = {e.slot for e in self.decisions(t, part) if e.kind == "forbid"}
                found.add("reverted" if change.previous is None and change.new in refused else
                          "right" if change.new is None and change.previous in refused else "decided")
        return found.pop() if len(found) == 1 else "decided"

    def changes(self) -> list[tuple[tuple[str, int], Change, str | None]]:
        """(key, change, :meth:`settled_as`) of the changes to list, by camera and time."""
        out = []
        for key, change in self.changed.items():
            settled = self.settled_as(key)
            if settled is None:
                change.cleared = False                       # undo has reopened it
            elif change.cleared:
                continue
            out.append((key, change, settled))
        return sorted(out, key=lambda r: (r[0][0], self.tracklets[r[0][0]][r[0][1]].first_frame, r[0][1]))

    def clear_settled(self) -> None:
        for _, change, settled in self.changes():
            change.cleared = settled is not None

    def open_change(self, t: Tracklet, part: tuple[int, int]) -> Change | None:
        """The changed proposal that is still to be settled on *part*."""
        return None if self.decided(t, part) else self.changed.get((t.camera_id, t.tracklet_id))

    def accept(self, t: Tracklet, part: tuple[int, int]) -> bool:
        """Decide the proposal of an undecided part; where the refit changed it to no slot, refuse
        the previous one. False if there is nothing to decide."""
        if self.decided(t, part):
            return False
        change = self.open_change(t, part)
        if t.proposal.slot is not None:
            self.decide(t, part, "assign", t.proposal.slot)
        elif change is not None and change.previous is not None:
            self.decide(t, part, "forbid", change.previous)
        else:
            return False
        return True

    def revert(self, t: Tracklet, part: tuple[int, int]) -> bool:
        """Decide the proposal from before the refit changed it; where there was none, refuse the
        new slot. False without a change to settle."""
        change = self.open_change(t, part)
        if change is None:
            return False
        if change.previous is not None:
            self.decide(t, part, "assign", change.previous)
        elif t.proposal.slot is not None:
            self.decide(t, part, "forbid", t.proposal.slot)
        else:
            return False
        return True

    def apply_refit(self, result: fit.Result, held: tuple[str, int] | None = None) -> None:
        """Show the proposals of *result*, except on the tracklet *held* (see :meth:`release`)."""
        self.refit = result
        self.unassigned = result.groups
        for key, p in result.proposals.items():
            if key != held:
                self._propose(key, p)

    def release(self, key: tuple[str, int]) -> None:
        """Show on *key* what the last refit proposes, which was held back while it was selected."""
        if self.refit is not None and key in self.refit.proposals:
            self._propose(key, self.refit.proposals[key])

    def drop_refit(self, held: tuple[str, int] | None = None) -> None:
        """Back to the stored proposals, except on the tracklet *held*. Settled changes stay listed, as
        do those the stored proposals were saved with."""
        self.changed = {**self._saved_changes(),
                        **{k: c for k, c in self.changed.items() if self.settled_as(k) is not None}}
        for key, p in self.stored.items():
            if key != held:
                self.tracklets[key[0]][key[1]].proposal = p
        self.refit = None

    # --- flags -----------------------------------------------------------------------------

    def flags(self) -> list[fit.Flag]:
        """The flags of the last refit that have not been dismissed."""
        return [] if self.refit is None else [f for f in self.refit.flags if not fit.still_dismissed(f, self.dismissals)]

    def cleared_flags(self) -> list[fit.Flag]:
        return [] if self.refit is None else [f for f in self.refit.flags if fit.still_dismissed(f, self.dismissals)]

    def flags_of(self, t: Tracklet, part: tuple[int, int]) -> list[fit.Flag]:
        return [f for f in self.flags() if (f.camera_id, f.tracklet_id) == (t.camera_id, t.tracklet_id)
                and f.first_frame <= part[1] and part[0] <= f.last_frame]

    def dismiss(self, flags: list[fit.Flag]) -> bool:
        """Store that *flags* are no cause for concern, as one action; the decisions stay."""
        start = len(self.undo)
        for f in flags:
            d = FlagDismissal(f.camera_id, f.tracklet_id, f.first_frame, f.slot, f.about,
                              datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
            d = replace(d, id=add_flag_dismissal(self.conn, self.trial_id, self.detection_run_id, d))
            self.dismissals = [*self.dismissals, d]
            self.undo.append([("dismiss", d)])
        self._as_one_action(start)
        return bool(flags)

    def restore(self, flag: fit.Flag) -> None:
        """Take back what dismissed the flags of the decision of *flag*."""
        gone = [d for d in self.dismissals if d.flag_id == flag.id]
        for d in gone:
            remove_flag_dismissal(self.conn, d.id)
        self.dismissals = [d for d in self.dismissals if d not in gone]
        if gone:
            self.undo.append([("restore", d) for d in gone])

    def save_refit(self, held: tuple[str, int] | None = None) -> tuple[str, str]:
        """Write the refitted placements as a new placement set and the proposals as a new proposal
        set of the detection run; returns both ids. *held* is the tracklet whose refitted proposal
        is not on screen yet (see :meth:`apply_refit`).

        Raises
        ------
        ValueError
            If the session does not say whose markers these are or on which bones.
        """
        pose_run, result = self.pose_run(), self.refit
        if self.subject_id is None:
            raise ValueError("neither the pose run nor the proposals say which person or object this is")
        if self.placement_set is not None:
            base = load_set(self.conn, self.placement_set)[0].base_skeleton_id
        else:
            base = base_of(self.conn, self._pose_skeleton(pose_run), self.subject_id)
        set_id = write_set(
            self.conn, self.subject_id, "review", base,
            fit.rows_after(result, self.rows, self._placements()[0]),
            name=f"review {datetime.now():%Y-%m-%d %H:%M:%S}", parent_id=self.placement_set, pose_run_id=pose_run,
            detection_run_id=self.detection_run_id, fit_inputs=result.inputs)
        rows = []
        for cam, mine in self.tracklets.items():
            for tid, t in mine.items():
                p, change = result.proposals.get((cam, tid)), self.changed.get((cam, tid))
                p = t.proposal if p is None else replace(p, placement_set_id=set_id)
                previous = None
                if change is not None and self.settled_as((cam, tid)) is None:
                    previous = change.previous or ""
                elif (cam, tid) == held and not all(self.decided(t, part) for part in self.parts_of(t)):
                    previous = t.proposal.slot or ""
                if previous == (p.slot or ""):
                    previous = None
                rows.append(replace(p, unsettled_previous_slot=previous))
        return set_id, save_proposals(self.conn, self.detection_run_id, pose_run, rows)

    def edits_by_key(self) -> dict:
        """A snapshot of the edits by (camera, tracklet id)."""
        return {k: list(v) for k, v in self.edits.items()}

    def add_range(self, name: str, t0: float, t1: float, role: str) -> None:
        add_range(self.conn, self.trial_id, self.detection_run_id, name, t0, t1, role)
        self.reload_ranges()

    def remove_range(self, range_id: str) -> None:
        remove_range(self.conn, range_id)
        self.reload_ranges()

    def in_score_range(self, t: Tracklet, part: tuple[int, int]) -> bool:
        span = self.time_of(t.camera_id, part[0]), self.time_of(t.camera_id, part[1] + 1)
        return any(r.role == "score" and r.meets(*span) for r in self.ranges)

    def progress(self):
        """:func:`posetrak.markers.ranges.progress` of the ranges, over what is on screen."""
        proposals = [t.proposal for mine in self.tracklets.values() for t in mine.values()
                     if t.proposal.slot is None or self.visible(t.proposal.slot)]
        return progress(self, self.ranges, proposals, self.edits, list(self.tracklets))

    def edits_of(self, t: Tracklet) -> list[Edit]:
        return self.edits.get((t.camera_id, t.tracklet_id), [])

    def likely_slots_of(self, t: Tracklet, current: str | None) -> list[str]:
        corrections = [(self.tracklets[c][i].proposal.slot, e.slot)
                       for (c, i), edits in self.edits.items() if i in self.tracklets.get(c, {})
                       for e in edits if e.kind == "assign" and e.slot != self.tracklets[c][i].proposal.slot]
        anchor = self.anchor_slot(t)
        found = likely_slots(anchor, current, corrections, self.positions)
        if current is None and t.proposal.slot is None and anchor is not None:
            found = list(dict.fromkeys([anchor, *found]))[:8]           # the slot it may be comes first
        return [s for s in found if s in self.group_of]

    # --- tracklets without a slot ----------------------------------------------------------

    def group_for(self, t: Tracklet) -> Group | None:
        return None if self.unassigned is None else self.unassigned.of.get((t.camera_id, t.tracklet_id))

    def section_for(self, t: Tracklet) -> str:
        """The section of the frames of *t* that have no slot."""
        g = self.group_for(t)
        if g is None:
            return UNASSIGNED
        if g.kind in ("missed", "cluster", "near") and not self.visible(g.slot):
            return ELSEWHERE
        return GROUP_SECTION[g.kind]

    def anchor_slot(self, t: Tracklet) -> str | None:
        """The proposed slot; without one, the slot its group names, unless it is far from it."""
        g = self.group_for(t)
        if t.proposal.slot is not None or g is None or g.kind in ("far", "unseen"):
            return t.proposal.slot
        return g.slot

    def walk_slot(self, t: Tracklet) -> str | None:
        """The slot row N and C find the tracklet on: its proposal, or the slot it may have missed."""
        if t.proposal.slot is not None:
            return t.proposal.slot
        return self.group_for(t).slot if self.section_for(t) == MISSED else None

    def far_parts(self, cam: str, span: Range | None = None) -> tuple[list, int]:
        """The undecided parts of the camera's tracklets that are far from everything, of those with
        time in *span* if given; and how many more are left out for having time in a score range."""
        found, left = [], 0
        for t in self.tracklets[cam].values():
            if self.section_for(t) != FAR:
                continue
            frames = open_frames(t.proposal, t.frames, self.edits_of(t))
            for part in self.parts_of(t):
                if self.decided(t, part) or not any(part[0] <= f <= part[1] for f in frames):
                    continue
                if span is not None and not span.meets(self.time_of(cam, part[0]), self.time_of(cam, part[1] + 1)):
                    continue
                if self.in_score_range(t, part):
                    left += 1
                else:
                    found.append((t, part))
        return found, left

    def mark_far(self, cam: str, span: Range | None = None) -> tuple[int, int]:
        """Decide :meth:`far_parts` as not a marker, in bulk and as one action; returns how many were
        marked and how many left in score ranges."""
        found, left = self.far_parts(cam, span)
        start = len(self.undo)
        for t, part in found:
            self.decide(t, part, "reject", None, "bulk")
        self._as_one_action(start)
        return len(found), left

    def reject_parts(self, found: list) -> tuple[int, int, int]:
        """Decide the undecided of the (tracklet, part) pairs *found* as not a marker, in bulk and
        as one action; returns how many were marked, and how many were left because they are
        decided already or have time in a score range."""
        marked = done = scored = 0
        start = len(self.undo)
        for t, part in found:
            if part not in self.parts_of(t):               # split or joined since it was picked
                continue
            if self.decided(t, part):
                done += 1
            elif self.in_score_range(t, part):
                scored += 1
            else:
                self.decide(t, part, "reject", None, "bulk")
                marked += 1
        self._as_one_action(start)
        return marked, done, scored

    def spared_by(self) -> dict:
        """subject id -> name of the subjects whose proposals :meth:`rest_parts` can spare."""
        return self.subject_names or {self.subject_id: "a slot"}

    def rest_parts(self, cam: str, span: Range, spared: set) -> list:
        """The (tracklet, part) pairs of the camera's tracklets that lie wholly inside *span*, have
        no part decided and are not proposed, on screen or by the last refit, on a slot of one of
        the *spared* subjects."""
        found = []
        for t in self.tracklets[cam].values():
            if not (span.time_start_s <= self.time_of(cam, t.first_frame)
                    and self.time_of(cam, t.last_frame + 1) <= span.time_end_s):
                continue
            pending = None if self.refit is None else self.refit.proposals.get((cam, t.tracklet_id))
            slots = {t.proposal.slot, None if pending is None else pending.slot} - {None}
            parts_ = self.parts_of(t)
            if not any(self.subject_of(s) in spared for s in slots) and not any(self.decided(t, p) for p in parts_):
                found += [(t, p) for p in parts_]
        return found

    def assign_cluster(self, cluster: int, slot: str, looked_at: Tracklet) -> int:
        """Assign the undecided parts of a cluster's tracklets to *slot* as one action, those of
        *looked_at* as decided by itself and the others in bulk; parts in score ranges are left.
        Returns how many parts."""
        start, done = len(self.undo), 0
        for cam, tid in self.unassigned.clusters[cluster].members:
            t = self.tracklets[cam][tid]
            frames = open_frames(t.proposal, t.frames, self.edits_of(t))
            for part in self.parts_of(t):
                if (any(part[0] <= f <= part[1] for f in frames) and not self.decided(t, part)
                        and not self.in_score_range(t, part)):
                    self.decide(t, part, "assign", slot, "one" if t is looked_at else "bulk")
                    done += 1
        self._as_one_action(start)
        return done

    def parts_of(self, t: Tracklet) -> list[tuple[int, int]]:
        return parts(t.first_frame, t.last_frame, self.edits_of(t))

    def part_at(self, t: Tracklet, frame: int) -> tuple[int, int]:
        """The part holding *frame*; before or after the tracklet, its first or last part."""
        found = self.parts_of(t)
        return next((p for p in found if frame <= p[1]), found[-1])

    def segments_of(self, t: Tracklet):
        return tracklet_segments(t.first_frame, t.last_frame, t.proposal, self.edits_of(t))

    def slot_at(self, t: Tracklet, frame: int) -> tuple[str | None, str]:
        return effective_slot(t.proposal, self.edits_of(t), frame)

    def duplicates(self, cam: str) -> list[tuple[str, float, float]]:
        """Where two tracklets of the camera have the same slot at the same time: (slot, from, to) in seconds."""
        return overlaps([(slot, self.time_of(cam, f0), self.time_of(cam, f1 + 1))
                         for t in self.tracklets[cam].values() for f0, f1, slot, _ in self.segments_of(t)
                         if slot is not None and slot not in SECTION_OF])

    def decisions(self, t: Tracklet, part: tuple[int, int]) -> list[Edit]:
        return decisions(part, self.edits_of(t))

    def decided(self, t: Tracklet, part: tuple[int, int]) -> bool:
        return is_decided(part, self.edits_of(t))

    def needs_review(self, t: Tracklet, part: tuple[int, int], check_only: bool = False) -> bool:
        """An undecided part with a proposal, or possibly a missed marker; with *check_only*, not one
        whose proposal is high."""
        slot = self.walk_slot(t)
        return (slot is not None and self.visible(slot) and not self.decided(t, part)
                and not (check_only and t.proposal.confidence == "high"))

    def next_part(self, cam: str, at: tuple[Tracklet, tuple[int, int]] | None, check_only: bool = False,
                  by_time: bool = False, row: str | None = None, next_row: bool = False,
                  ) -> tuple[Tracklet, tuple[int, int]] | None:
        """The part to review after *at* (None: from the start of camera *cam*). Parts are taken
        slot row by slot row of a camera, a row being the proposed slot, in order of start time
        within a row, then camera by camera; with *by_time* through all cameras and rows together by
        start time. *row* is the slot row being walked, by default that of *at*'s proposal. With
        *next_row*, the first part of a later row, whatever *by_time*. Starts over after the last."""
        order = {c: i for i, c in enumerate(self.tracklets)}
        rows = {s: i for i, s in enumerate(self.group_of)}
        by_time = by_time and not next_row

        def row_key(slot: str | None):
            return rows.get(slot, len(rows)), slot or ""

        def key(t: Tracklet, first: int, slot: str | None):
            start = self.time_of(t.camera_id, first)
            if by_time:
                return start, order[t.camera_id], t.tracklet_id
            return order[t.camera_id], row_key(slot), start, t.tracklet_id

        if at is None:
            here = (float("-inf"),) if by_time else (order[cam],)
        else:
            here = key(at[0], at[1][0], row or self.walk_slot(at[0]))
            if next_row:
                here = (*here[:2], float("inf"))
        found = sorted(((key(t, p[0], self.walk_slot(t)), t, p) for mine in self.tracklets.values() for t in mine.values()
                        for p in self.parts_of(t) if self.needs_review(t, p, check_only)), key=lambda r: r[0])
        nxt = next((r for r in found if r[0] > here), found[0] if found else None)
        return None if nxt is None else (nxt[1], nxt[2])

    def next_unassigned(self, cam: str, at: tuple[int, int]) -> tuple[Tracklet, tuple[int, int]] | None:
        """The first undecided part without a proposed slot of camera *cam* after *at*, a (first
        frame, tracklet id), in that order; starts over after the last."""
        found = sorted(((p[0], t.tracklet_id), t, p) for t in self.tracklets[cam].values()
                       if t.proposal.slot is None for p in self.parts_of(t) if not self.decided(t, p))
        nxt = next((r for r in found if r[0] > at), found[0] if found else None)
        return None if nxt is None else (nxt[1], nxt[2])

    def suspect_stretch(self, t: Tracklet) -> tuple[int, int, str] | None:
        """(first, last, slot) of the stretch the proposal pass found sitting on another slot, as long
        as no assign, reject or other edit covers any of it."""
        p = t.proposal
        if p.switch_slot not in self.group_of:
            return None
        stretch = (p.switch_first_frame, p.switch_last_frame)
        if any(e.kind != "forbid" for e in self.decisions(t, stretch)):
            return None
        return (*stretch, p.switch_slot)

    def check_reason(self, t: Tracklet, first: int, last: int) -> str | None:
        """Why the proposal is to be checked on the frames *first* to *last*: ``may_switch`` only
        where they overlap the suspect stretch."""
        p = t.proposal
        if p.check_reason in ("may_switch", "gap_switch") and not (p.switch_first_frame <= last and first <= p.switch_last_frame):
            return None
        return p.check_reason

    def add(self, t: Tracklet, kind: str, slot: str | None, first: int | None = None, last: int | None = None,
            method: str | None = "one") -> None:
        edit = Edit(t.camera_id, t.tracklet_id, kind, slot, first, last,
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), method=method,
                    subject_id=None if slot is None or kind == "split" else self.subject_of(slot))
        edit_id = add_edit(self.conn, self.trial_id, self.detection_run_id, self._edit_out(edit))
        stored = Edit(**{**edit.__dict__, "id": edit_id})
        self.edits.setdefault((t.camera_id, t.tracklet_id), []).append(stored)
        self.undo.append([("add", stored)])

    def decide(self, t: Tracklet, part: tuple[int, int], kind: str, slot: str | None, method: str = "one") -> None:
        """An edit on *part*: on the whole tracklet if it has not been split."""
        first, last = part if len(self.parts_of(t)) > 1 else (None, None)
        self.add(t, kind, slot, first, last, method)

    def accept_all_high(self, cam: str) -> int:
        """Assign every untouched part of the camera that has a high-confidence proposal to it, as
        one action. Parts with time in a score range are left alone; returns how many."""
        left = 0
        start = len(self.undo)
        for t in self.tracklets[cam].values():
            for part in self.parts_of(t):
                if (t.proposal.confidence == "high" and t.proposal.slot and self.visible(t.proposal.slot)
                        and not self.decisions(t, part)):
                    if self.in_score_range(t, part):
                        left += 1
                    else:
                        self.decide(t, part, "assign", t.proposal.slot, "bulk")
        self._as_one_action(start)
        return left

    def assign_suspect_stretch(self, t: Tracklet) -> tuple[int, int] | None:
        """Cut the tracklet at the ends of its suspect stretch and assign the stretch to the nearer
        slot, as one action; returns the stretch, or None without one."""
        found = self.suspect_stretch(t)
        if found is None:
            return None
        first, last, slot = found
        start = len(self.undo)
        self.split(t, first)                    # nothing to cut where the tracklet or a part ends
        self.split(t, last + 1)
        for part in self.parts_of(t):
            if first <= part[0] and part[1] <= last:
                self.decide(t, part, "assign", slot)
        self._as_one_action(start)
        return first, last

    def _as_one_action(self, start: int) -> None:
        """Merge the actions since the undo stack was *start* long into one."""
        if len(self.undo) > start:
            self.undo[start:] = [[step for action in self.undo[start:] for step in action]]

    def split(self, t: Tracklet, frame: int) -> bool:
        """Begin a further part of the tracklet at *frame*; False where none can begin."""
        if not t.first_frame < frame <= t.last_frame or any(p[0] == frame for p in self.parts_of(t)):
            return False
        self.add(t, "split", None, frame, method=None)
        return True

    def clear(self, t: Tracklet, part: tuple[int, int] | None = None) -> None:
        """Delete the tracklet's decisions, or those lying within *part*; splits stay."""
        self._remove([e for e in self.edits_of(t) if e.kind != "split" and
                      (part is None or (e.first_frame is not None and part[0] <= e.first_frame
                                        and (e.last_frame or e.first_frame) <= part[1]))])

    def join(self, t: Tracklet) -> None:
        """Delete the tracklet's splits; decisions made on its parts keep their frames."""
        self._remove([e for e in self.edits_of(t) if e.kind == "split"])

    def _remove(self, edits: list[Edit]) -> None:
        if not edits:
            return
        # Removed latest first, so that undo puts them back oldest first and their order is kept.
        for e in reversed(edits):
            remove_edit(self.conn, e.id)
        self.undo.append([("remove", e) for e in reversed(edits)])
        self._load_edits()

    def undo_last(self) -> bool:
        """Take back the last action; False if there is none."""
        if not self.undo:
            return False
        for action, row in reversed(self.undo.pop()):
            if action == "add":
                remove_edit(self.conn, row.id)
            elif action == "remove":
                add_edit(self.conn, self.trial_id, self.detection_run_id, self._edit_out(row))
            elif action == "dismiss":
                remove_flag_dismissal(self.conn, row.id)
                self.dismissals = [d for d in self.dismissals if d.id != row.id]
            else:
                add_flag_dismissal(self.conn, self.trial_id, self.detection_run_id, row)
                self.dismissals = [*self.dismissals, row]
        self._load_edits()
        return True


class DopeSheet(QWidget):
    """Slots on rows, time to the right; one camera's tracklets as bars."""

    selected = Signal(object)          # Tracklet or None
    time_picked = Signal(float)
    context_requested = Signal(object, object)   # Tracklet, global QPoint
    range_dragged = Signal(float, float, object)   # from, to, global QPoint
    range_menu_requested = Signal(object, object)  # Range, global QPoint
    section_menu_requested = Signal(str, object)   # section title, global QPoint

    def __init__(self, data: ReviewData) -> None:
        super().__init__()
        self._drag: tuple[float, float] | None = None     # times of a range being dragged out in the ruler
        self._box: tuple[QPointF, QPointF] | None = None  # corners of a selection box being dragged out
        # (tracklet id, part) -> tracklet: several parts selected at once; there is no selection then
        self.marked: dict[tuple[int, tuple[int, int]], Tracklet] = {}
        self.data, self.camera = data, None
        self.collapsed: set[str] = {NEAR, FAR, UNSEEN, CLUTTER, OTHER}
        self.show_none = True
        # (tracklet id, first frame of segment) -> (section or slot, lane)
        self._lane_of: dict[tuple[int, int], tuple[str, int]] = {}
        self._section_count: dict[str, int] = {}
        self._lane_label: dict[tuple[str, int], str] = {}  # (section, lane) -> text in the label column
        self._dups: list[tuple[str, float, float]] = []    # slot, from, to: two tracklets of the camera on one slot
        self._dup_groups: set[str] = set()
        self.playhead = 0.0
        self.t_left, self.px_per_s, self.y_off = 0.0, 40.0, 0
        self.selection: Tracklet | None = None
        self._hits: list[tuple[QRectF, Tracklet]] = []
        self._rows: list[tuple[str, str]] = []
        self.setMinimumSize(500, 300)
        self.setFocusPolicy(Qt.StrongFocus)
        self.set_camera(next(iter(data.tracklets)))

    def set_camera(self, cam: str) -> None:
        self.camera = cam
        self.marked, self._box = {}, None
        starts = [self.data.time_of(cam, t.first_frame) for t in self.data.tracklets[cam].values()]
        self.t_left = min(starts) - 0.5 if starts else 0.0
        self._build_rows()
        self.update()

    def _build_rows(self) -> None:
        self._rows = []
        lanes = self._pack_segments()
        self._dups = self.data.duplicates(self.camera)
        self._dup_groups = {self.data.group_of.get(slot) for slot, _, _ in self._dups}
        for group, slots in self.data.groups.items():
            if not self.data.group_visible(group):
                continue
            self._rows.append(("group", group))
            if group not in self.collapsed:
                for slot in slots:                 # further rows where tracklets of the slot overlap
                    self._rows.append(("slot", slot))
                    self._rows += [("more", f"{slot}|{i}") for i in range(1, lanes.get(slot, 1))]
        if self.show_none:
            for title in SECTIONS:
                if title not in (UNASSIGNED, CLUTTER, OTHER) and not self._section_count[title]:
                    continue
                if title == UNASSIGNED and self.data.unassigned is not None and not self._section_count[title]:
                    continue
                self._rows.append(("group", title))
                if title not in self.collapsed:
                    self._rows += [("lane", f"{title}|{i}") for i in range(lanes[title])]

    def _pack_segments(self) -> dict[str, int]:
        """Stack the segments of each slot, and those without a slot per section, into as few lanes
        as hold them without overlap, so that every one is in view and can be clicked. Those far
        from everything are stacked longest first, and each unplaced cluster has lanes of its own.
        Returns the lanes per slot or section."""
        found: dict[str, list] = {title: [] for title in SECTIONS}
        for t in self.data.tracklets[self.camera].values():
            for f0, f1, slot, _ in self.data.segments_of(t):
                name = self.data.section_for(t) if slot is None else SECTION_OF.get(slot, slot)
                cluster = self.data.group_for(t).cluster if name == CLUSTERS else 0
                found.setdefault(name, []).append(
                    (cluster, self.data.time_of(self.camera, f0), self.data.time_of(self.camera, f1 + 1),
                     t.tracklet_id, f0))
        self._lane_of, self._lane_label, lanes = {}, {}, {}
        for name, segs in found.items():
            taken: list[list[tuple[float, float]]] = []
            of, first = None, 0
            order = (lambda s: (s[1] - s[2], s)) if name == FAR else None
            for cluster, start, end, tid, f0 in sorted(segs, key=order):
                if cluster != of:
                    of, first = cluster, len(taken)
                    if name == CLUSTERS:
                        c = self.data.unassigned.clusters[cluster]
                        self._lane_label[name, first] = f"{cluster + 1}: {c.joint}"
                lane = next((i for i in range(first, len(taken))
                             if all(end <= a or b <= start for a, b in taken[i])), None)
                if lane is None:
                    taken.append([])
                    lane = len(taken) - 1
                taken[lane].append((start, end))
                self._lane_of[(tid, f0)] = (name, lane)
            lanes[name] = len(taken)
        self._section_count = {title: len(found[title]) for title in SECTIONS}
        return lanes

    def refresh(self) -> None:
        """Rebuild the rows after edits changed which tracklets lack a slot."""
        self._build_rows()
        self.update()

    def _row_of(self, slot: str | None, t: Tracklet | None = None, f0: int = 0) -> int | None:
        """The row of the segment of *t* beginning at *f0*; without *t*, the first row of *slot*."""
        name, lane = self._lane_of.get((t.tracklet_id, f0), (None, 0)) if t is not None else (None, 0)
        if slot is None or slot in SECTION_OF:
            key = ("lane", f"{name or SECTION_OF[slot]}|{lane}")
        else:
            key = ("more", f"{slot}|{lane}") if lane else ("slot", slot)
        for i, row in enumerate(self._rows):
            if row == key:
                return i
        return None

    def x_of(self, t: float) -> float:
        return LABEL_W + (t - self.t_left) * self.px_per_s

    def t_of(self, x: float) -> float:
        return self.t_left + (x - LABEL_W) / self.px_per_s

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1e1f22"))
        font = QFont(self.font()); font.setPointSize(8); p.setFont(font)
        self._hits = []
        top = RULER_H
        for i, (kind, name) in enumerate(self._rows):
            y = top + i * ROW_H - self.y_off
            if y + ROW_H < top or y > self.height():
                continue
            if kind in ("lane", "more"):
                p.setPen(QColor("#2f3136")); p.drawLine(LABEL_W, y + ROW_H, self.width(), y + ROW_H)
                title, _, lane = name.rpartition("|")
                if kind == "lane" and (title, int(lane)) in self._lane_label:
                    p.setPen(QColor("#a0a0a0"))
                    p.drawText(18, y, LABEL_W - 18, ROW_H, Qt.AlignVCenter, self._lane_label[title, int(lane)])
            elif kind == "group":
                p.fillRect(0, y, self.width(), ROW_H, QColor("#2b2d31"))
                p.setPen(QColor("#d0d0d0"))
                label = ("▸ " if name in self.collapsed else "▾ ") + name
                if name in SECTIONS:
                    label += f" ({self._section_count.get(name, 0)})"
                if name in self._dup_groups:
                    p.setPen(QColor(DUPLICATE_COLOUR))
                    label += "  ⚠ duplicate"
                p.drawText(6, y, LABEL_W + 60, ROW_H, Qt.AlignVCenter, label)
            else:
                p.setPen(QColor("#2f3136")); p.drawLine(LABEL_W, y + ROW_H, self.width(), y + ROW_H)
                p.setPen(QColor("#a0a0a0")); p.drawText(18, y, LABEL_W - 18, ROW_H, Qt.AlignVCenter, name)
        for t in self.data.tracklets[self.camera].values():
            chosen = self.chosen_part() if t is self.selection else None
            for f0, f1, slot, origin in self.data.segments_of(t):
                part = self.data.part_at(t, f0)
                row = self._row_of(slot, t, f0)
                if row is None:
                    continue
                y = top + row * ROW_H - self.y_off
                x0, x1 = self.x_of(self.data.time_of(self.camera, f0)), self.x_of(self.data.time_of(self.camera, f1 + 1))
                if x1 < LABEL_W or x0 > self.width() or y + ROW_H < top or y > self.height():
                    continue
                if f0 == part[0] != t.first_frame:                    # a split shows as a gap
                    x0 += 2
                rect = QRectF(max(x0, LABEL_W), y + 2, max(x1 - max(x0, LABEL_W), 3.0), ROW_H - 4)
                colour = EDIT_COLOUR if origin == "edit" else PROPOSAL_COLOURS[t.proposal.confidence]
                p.setBrush(QBrush(QColor(colour)))
                if part == chosen or (t.tracklet_id, part) in self.marked:
                    p.setPen(QPen(QColor("#ffe040"), 2))
                elif self.data.decisions(t, part):
                    p.setPen(QPen(QColor("#ffffff"), 2))
                else:
                    p.setPen(QPen(QColor("#101010"), 1))
                p.drawRect(rect)
                if rect.width() > 36:
                    p.setPen(QColor("#ffffff")); p.drawText(rect, Qt.AlignCenter, str(t.tracklet_id))
                if origin != "edit" and self.data.open_change(t, part) is not None:
                    p.setPen(QPen(QColor("#101010"), 1)); p.setBrush(QBrush(QColor("#ffffff")))
                    p.drawEllipse(QPointF(rect.right() - 1, rect.top() + 1), 3.5, 3.5)
                reason = None if origin == "edit" else self.data.check_reason(t, f0, f1)
                if reason and rect.width() >= 10:
                    p.setPen(QColor("#ffffff"))
                    p.drawText(rect.adjusted(2, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, CHECK_REASONS[reason][0])
                stretch = self.data.suspect_stretch(t)
                if stretch and stretch[0] <= f1 and f0 <= stretch[1]:
                    xa = max(self.x_of(self.data.time_of(self.camera, max(stretch[0], f0))), rect.left())
                    xb = min(self.x_of(self.data.time_of(self.camera, min(stretch[1], f1) + 1)), rect.right())
                    if xb > xa:
                        p.setPen(QPen(QColor("#ffffff"), 2))
                        p.drawLine(QPointF(xa, rect.bottom() - 1), QPointF(xb, rect.bottom() - 1))
                        for x, cut in ((xa, stretch[0] > t.first_frame), (xb, stretch[1] < t.last_frame)):
                            if cut and rect.left() < x < rect.right():
                                p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                self._hits.append((rect, t, part))
        for slot, ta, tb in self._dups:           # two tracklets claim one slot at once
            row = self._row_of(slot)
            if row is None:
                continue
            y = top + row * ROW_H - self.y_off
            x0, x1 = max(self.x_of(ta), LABEL_W), self.x_of(tb)
            if x1 < LABEL_W or x0 > self.width() or y + ROW_H < top or y > self.height():
                continue
            rows = 1 + sum(kind == "more" and name.rsplit("|", 1)[0] == slot for kind, name in self._rows)
            p.setPen(QPen(QColor(DUPLICATE_COLOUR), 2))
            p.setBrush(QBrush(QColor(DUPLICATE_COLOUR), Qt.BDiagPattern))
            p.drawRect(QRectF(x0, y + 1, max(x1 - x0, 3.0), rows * ROW_H - 2))
        p.fillRect(0, 0, self.width(), RULER_H, QColor("#2b2d31"))
        spans = [(r.time_start_s, r.time_end_s, f"{r.name} {r.role}", RANGE_COLOURS[r.role]) for r in self.data.ranges]
        if self._drag:
            spans.append((min(self._drag), max(self._drag), "", "#c0c0c0"))
        for t0, t1, label, colour in spans:
            x0, x1 = max(self.x_of(t0), LABEL_W), min(self.x_of(t1), self.width())
            if x1 <= x0:
                continue
            shade = QColor(colour)
            shade.setAlpha(28)
            p.fillRect(QRectF(x0, RULER_H, x1 - x0, self.height() - RULER_H), shade)
            shade.setAlpha(130)
            p.fillRect(QRectF(x0, 0, x1 - x0, RULER_H), shade)
            p.setPen(QColor("#ffffff"))
            p.drawText(QRectF(x0, 0, x1 - x0 - 4, RULER_H), Qt.AlignRight | Qt.AlignVCenter, label)
            p.setPen(QPen(QColor(colour), 1))
            for x in (x0, x1):
                p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.setPen(QColor("#c0c0c0"))
        step = 1 if self.px_per_s >= 30 else 5 if self.px_per_s >= 6 else 20
        for sec in range(int(self.t_left // step) * step, int(self.t_of(self.width())) + 1, step):
            x = self.x_of(sec)
            if x >= LABEL_W:
                p.drawLine(int(x), RULER_H - 6, int(x), RULER_H)
                p.drawText(int(x) + 3, 14, f"{sec}")
        x = self.x_of(self.playhead)
        if x >= LABEL_W:
            p.setPen(QPen(QColor("#ff5050"), 1)); p.drawLine(int(x), 0, int(x), self.height())
        if self._box is not None:
            p.setPen(QPen(QColor("#ffe040"), 1, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(*self._box).normalized())

    def event(self, e) -> bool:
        if e.type() == QEvent.ToolTip:
            t = self._tracklet_at(e.pos())
            key = None if t is None else (t.camera_id, t.tracklet_id)
            if key in self.data.changed and self.data.settled_as(key) is None:
                QToolTip.showText(e.globalPos(), f"#{t.tracklet_id}: the refit changed the proposal, "
                                                 f"it was {self.data.changed[key].previous or 'nothing'}", self)
            else:
                QToolTip.hideText()
            return True
        return super().event(e)

    def chosen_part(self) -> tuple[int, int] | None:
        """The selected tracklet's part under the playhead."""
        if self.selection is None:
            return None
        return self.data.part_at(self.selection, self.data.frame_at(self.camera, self.playhead))

    def _hit_at(self, pos) -> tuple[Tracklet, tuple[int, int]] | None:
        for rect, t, part in reversed(self._hits):
            if rect.contains(QPointF(pos)):
                return t, part
        return None

    def _tracklet_at(self, pos) -> Tracklet | None:
        hit = self._hit_at(pos)
        return None if hit is None else hit[0]

    def mousePressEvent(self, e) -> None:
        pos = e.position().toPoint()
        if pos.y() < RULER_H and pos.x() >= LABEL_W:
            at = max(self.t_of(pos.x()), 0.0)
            if e.button() == Qt.LeftButton:
                self._drag = (at, at)
                self.time_picked.emit(at)
            elif e.button() == Qt.RightButton:
                found = next((r for r in self.data.ranges if r.time_start_s <= at < r.time_end_s), None)
                if found is not None:
                    self.range_menu_requested.emit(found, e.globalPosition().toPoint())
            return
        t = self._tracklet_at(pos)
        row = (pos.y() - RULER_H + self.y_off) // ROW_H
        heading = self._rows[row][1] if 0 <= row < len(self._rows) and self._rows[row][0] == "group" else None
        if e.button() == Qt.RightButton:
            if t is None and heading is not None:
                self.section_menu_requested.emit(heading, e.globalPosition().toPoint())
            if t is not None:
                self.time_picked.emit(max(self.t_of(pos.x()), 0.0))   # the menu acts on the part clicked
                self.select(t)
                self.context_requested.emit(t, e.globalPosition().toPoint())
            return
        if pos.x() < LABEL_W:
            if heading is not None:
                self.collapsed ^= {heading}
                self._build_rows(); self.update()
            return
        if e.modifiers() & Qt.ControlModifier:
            if (hit := self._hit_at(pos)) is not None:
                self._toggle(*hit)
            return
        self._box = (e.position(), e.position())
        self.time_picked.emit(max(self.t_of(pos.x()), 0.0))
        if t is not None:                              # after the time: the part clicked is selected
            self.select(t)
        elif self.marked:
            self.select(None)

    def _toggle(self, t: Tracklet, part: tuple[int, int]) -> None:
        """Add the part to the several selected, or take it out; a single selection joins them."""
        marked = dict(self.marked)
        if self.selection is not None:
            chosen = self.chosen_part()
            marked[self.selection.tracklet_id, chosen] = self.selection
        if marked.pop((t.tracklet_id, part), None) is None:
            marked[t.tracklet_id, part] = t
        self.mark(marked)

    def mark(self, marked: dict) -> None:
        """Select several parts at once, as :attr:`marked` holds them."""
        self.selection, self.marked = None, marked
        self.selected.emit(None)
        self.update()

    def mouseMoveEvent(self, e) -> None:
        if self._box is not None:
            self._box = (self._box[0], QPointF(max(e.position().x(), LABEL_W), max(e.position().y(), RULER_H)))
            self.update()
        if self._drag:
            self._drag = (self._drag[0], max(self.t_of(max(e.position().x(), LABEL_W)), 0.0))
            self.update()

    def mouseReleaseEvent(self, e) -> None:
        box, self._box = self._box, None
        if box is not None and (box[1] - box[0]).manhattanLength() >= 6:     # anything shorter is a click
            area = QRectF(*box).normalized().adjusted(0, 0, 1, 1)      # a straight drag has an area too
            self.mark({(t.tracklet_id, part): t for rect, t, part in self._hits if rect.intersects(area)})
        drag, self._drag = self._drag, None
        if drag and abs(drag[1] - drag[0]) * self.px_per_s >= 6:      # anything shorter is a click
            self.range_dragged.emit(round(min(drag), 2), round(max(drag), 2), e.globalPosition().toPoint())
        self.update()

    def select(self, t: Tracklet | None) -> None:
        self.marked = {}
        self.selection = t
        self.selected.emit(t)
        self.update()

    def wheelEvent(self, e) -> None:
        dy = e.angleDelta().y()
        if e.modifiers() & Qt.ControlModifier:
            anchor = self.t_of(e.position().x())
            self.px_per_s = min(max(self.px_per_s * (1.2 if dy > 0 else 1 / 1.2), 2.0), 400.0)
            self.t_left = anchor - (e.position().x() - LABEL_W) / self.px_per_s
        elif e.modifiers() & Qt.ShiftModifier:
            self.t_left -= dy / self.px_per_s
        else:
            limit = max(0, len(self._rows) * ROW_H - (self.height() - RULER_H))
            self.y_off = min(max(self.y_off - dy // 2, 0), limit)
        self.update()

    def reveal(self, t: Tracklet) -> None:
        """Scroll so the tracklet's first segment is in view."""
        slot = self.data.slot_at(t, t.first_frame)[0]
        group = self.data.group_of.get(slot) or self._lane_of.get((t.tracklet_id, t.first_frame), (UNASSIGNED,))[0]
        if group in self.collapsed:
            self.collapsed.discard(group); self._build_rows()
        row = self._row_of(slot, t, t.first_frame)
        if row is not None:
            self.y_off = max(0, row * ROW_H - (self.height() - RULER_H) // 2)
        start = self.data.time_of(t.camera_id, t.first_frame)
        if not (self.t_of(LABEL_W) <= start <= self.t_of(self.width() - 100)):
            self.t_left = start - 2.0


class FramePane(QWidget):
    """The camera's frame around the selected tracklet, with the slot of every tracklet near it."""

    tracklet_picked = Signal(object)
    context_requested = Signal(object, object)
    CROP = 360                   # source pixels shown on the longer side of the pane

    def __init__(self, data: ReviewData, service: FrameService) -> None:
        super().__init__()
        self.data, self.service = data, service
        self.camera, self.t, self.selection = None, 0.0, None
        self.zoomed = True               # around the selected tracklet, or the whole frame
        self._rings: list[tuple[QPointF, Tracklet]] = []
        self.setMinimumSize(420, 420)

    def show_at(self, camera: str, t: float, selection: Tracklet | None) -> None:
        self.camera, self.t, self.selection = camera, t, selection
        self.service.request(self.data.svid_by_cam[camera], self.data.frame_at(camera, t))
        self.update()

    def _nearest_position(self, tr: Tracklet, frame: int, extend: bool = False):
        """Where the tracklet's dot is at *frame*: the detection itself, or across a dropout of up to
        three frames the nearest one. Outside the frames the tracklet was detected in there is none,
        unless *extend* (to keep the view on the selection when the playhead is past its ends)."""
        frames = tr.frames
        if frame in frames:
            return frames[frame]
        order = sorted(frames)
        if not order or not (extend or order[0] <= frame <= order[-1]):
            return None
        k = bisect.bisect_left(order, frame)
        near = [order[i] for i in (k - 1, k) if 0 <= i < len(order) and (extend or abs(order[i] - frame) <= 3)]
        return frames[min(near, key=lambda f: abs(f - frame))] if near else None

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101010"))
        self._rings = []
        if self.camera is None:
            return
        svid = self.data.svid_by_cam[self.camera]
        frame = self.data.frame_at(self.camera, self.t)
        got = self.service.get(svid, frame)
        focus = self._nearest_position(self.selection, frame, extend=True) if self.selection and self.zoomed else None
        if focus is not None and got is not None:
            r = self.CROP
            self.service.request_region(svid, frame, (focus[0] - r / 2, focus[1] - r / 2, focus[0] + r / 2, focus[1] + r / 2), 1.0)
            got = self.service.get_region(svid, frame) or got
        if got is None:
            p.setPen(QColor("#a0a0a0")); p.drawText(self.rect(), Qt.AlignCenter, "decoding…")
            return
        jpeg, w, h, sx, sy, sw, sh = got
        image = QImage.fromData(jpeg)
        scale_img = w / sw                                  # image pixels per source pixel
        cx, cy = focus if focus else (sx + sw / 2, sy + sh / 2)
        side = min(self.width(), self.height())
        view = self.CROP if focus else max(sw, sh)
        zoom = side / view                                   # widget pixels per source pixel
        src = QRectF((cx - sx) * scale_img - view * scale_img / 2, (cy - sy) * scale_img - view * scale_img / 2,
                     view * scale_img, view * scale_img)
        p.drawImage(QRectF(0, 0, side, side), image, src)
        for tr in self.data.tracklets[self.camera].values():
            xy = self._nearest_position(tr, frame)
            if xy is None:
                continue
            pt = QPointF((xy[0] - cx) * zoom + side / 2, (xy[1] - cy) * zoom + side / 2)
            if not (0 <= pt.x() <= side and 0 <= pt.y() <= side):
                continue
            slot, origin = self.data.slot_at(tr, frame)
            colour = QColor(EDIT_COLOUR if origin == "edit" else PROPOSAL_COLOURS[tr.proposal.confidence])
            chosen = tr is self.selection
            p.setPen(QPen(QColor("#ffe040") if chosen else colour, 3 if chosen else 2)); p.setBrush(Qt.NoBrush)
            p.drawEllipse(pt, 11, 11)
            p.setPen(QColor("#ffffff"))
            p.drawText(int(pt.x()) + 14, int(pt.y()) - 6, SECTION_OF[slot] if slot in SECTION_OF else slot)
            self._rings.append((pt, tr))

    def _ring_at(self, pos) -> Tracklet | None:
        best = min(((abs(pt.x() - pos.x()) + abs(pt.y() - pos.y()), tr) for pt, tr in self._rings), default=None,
                   key=lambda r: r[0])
        return best[1] if best and best[0] < 26 else None

    def mousePressEvent(self, e) -> None:
        tr = self._ring_at(e.position())
        if tr is None:
            return
        self.tracklet_picked.emit(tr)
        if e.button() == Qt.RightButton:
            self.context_requested.emit(tr, e.globalPosition().toPoint())


class SlotPicker(QDialog):
    """Every slot, the numbered likely ones first, with a box that filters them by name. A digit
    typed into the empty box picks the likely slot of that number."""

    def __init__(self, parent, likely: list[str], groups: dict[str, list[str]]) -> None:
        super().__init__(parent)
        self.setWindowTitle("Assign to")
        self.likely, self.groups, self.slot = likely, groups, None
        self.box, self.list = QLineEdit(), QListWidget()
        self.box.setPlaceholderText("filter by name")
        lay = QVBoxLayout(self)
        lay.addWidget(self.box)
        lay.addWidget(self.list)
        self.resize(320, 560)
        self.box.textChanged.connect(self._fill)
        self.box.installEventFilter(self)
        self.list.itemActivated.connect(self._take)
        self.list.itemClicked.connect(self._take)
        self._fill("")
        self.box.setFocus()

    def _entry(self, text: str, slot: str | None) -> None:
        item = QListWidgetItem(text)
        item.setData(Qt.UserRole, slot)
        if slot is None:                      # a group heading
            item.setFlags(Qt.NoItemFlags)
        self.list.addItem(item)

    def _fill(self, text: str) -> None:
        if len(text) == 1 and text in "123456789" and int(text) <= len(self.likely):
            self._pick(self.likely[int(text) - 1])
            return
        self.list.clear()
        if not text:
            for i, s in enumerate(self.likely, 1):
                self._entry(f"{i}  {s}", s)
        for group, slots in self.groups.items():
            found = [s for s in slots if text.lower() in s.lower()]
            if found:
                self._entry(group, None)
                for s in found:
                    self._entry(f"    {s}", s)
        self.list.setCurrentRow(next((i for i in range(self.list.count())
                                      if self.list.item(i).data(Qt.UserRole)), -1))

    def eventFilter(self, obj, e) -> bool:
        if e.type() == QEvent.KeyPress:
            if e.key() in (Qt.Key_Up, Qt.Key_Down, Qt.Key_PageUp, Qt.Key_PageDown):
                QApplication.sendEvent(self.list, e)
                return True
            if e.key() in (Qt.Key_Return, Qt.Key_Enter):
                if self.list.currentItem() is not None:
                    self._take(self.list.currentItem())
                return True
        return super().eventFilter(obj, e)

    def _take(self, item: QListWidgetItem) -> None:
        if item.data(Qt.UserRole):
            self._pick(item.data(Qt.UserRole))

    def _pick(self, slot: str) -> None:
        self.slot = slot
        self.accept()


class RefitThread(QThread):
    """One pass of the refit over a snapshot of the review; with *only_groups*, one that only
    groups the tracklets without a slot."""

    done = Signal(object)              # fit.Result, Groups, or the exception that stopped the pass

    def __init__(self, refitter: fit.Refitter, edits: dict, ranges: list, shown: dict, only_groups: bool = False,
                 parent=None) -> None:
        super().__init__(parent)
        self.args = refitter, edits, ranges, shown, only_groups

    def run(self) -> None:
        refitter, edits, ranges, shown, only_groups = self.args
        try:
            pass_ = refitter.groups if only_groups else refitter.run
            self.done.emit(pass_(edits, ranges, shown=shown))
        except Exception as error:      # shown in the window; the review itself goes on
            traceback.print_exc()
            self.done.emit(error)


class ReviewWindow(QMainWindow):
    def __init__(self, data: ReviewData) -> None:
        super().__init__()
        self.data = data
        self.setWindowTitle("Dot assignment review")
        cameras = [{"shot_video_id": data.svid_by_cam[c], "file_path": data.videos[c]} for c in data.tracklets]
        self.service = FrameService(cameras)
        self.service.frame_ready.connect(lambda *_: self.frame.update())
        for cam in data.tracklets:               # a decoder needs a first request before it can run
            self.service.request(data.svid_by_cam[cam], 0)
        self.sheet, self.frame = DopeSheet(data), None
        self.frame = FramePane(data, self.service)
        split = QSplitter(); split.addWidget(self.sheet); split.addWidget(self.frame)
        split.setStretchFactor(0, 3); split.setStretchFactor(1, 2)
        bar = QHBoxLayout()
        self.camera_box = QComboBox()
        for cam in data.tracklets:
            self.camera_box.addItem(data.labels.get(cam, cam), cam)
        none_box = QCheckBox("show unassigned")
        none_box.setChecked(True)
        self.by_time_box = QCheckBox("all cameras by time")
        next_btn = QPushButton("Next undecided (N)")
        row_btn = QPushButton("Next slot (M)")
        check_btn = QPushButton("Next to check (C)")
        unassigned_btn = QPushButton("Next without slot (U)")
        accept_btn = QPushButton("Accept (A)")
        reject_btn = QPushButton("Not a marker (Del)")
        accept_all = QPushButton("Accept all high confidence")
        bar.addWidget(QLabel("Camera:"))
        for w in (self.camera_box, none_box, self.by_time_box, next_btn, row_btn, check_btn, unassigned_btn,
                  accept_btn, reject_btn, accept_all):
            w.setFocusPolicy(Qt.NoFocus)           # the keys belong to the review
            bar.addWidget(w)
        bar.addStretch()
        refit_bar = QHBoxLayout()
        self.refit_box = QCheckBox("refit while reviewing")
        self.changed_btn, self.flags_btn = QPushButton(), QPushButton()
        self.clear_btn, self.save_btn = QPushButton("Clear settled"), QPushButton("Save placements")
        self.refit_label = QLabel()
        for w in (self.refit_box, self.changed_btn, self.flags_btn, self.clear_btn, self.save_btn):
            w.setFocusPolicy(Qt.NoFocus)
            refit_bar.addWidget(w)
        refit_bar.addWidget(self.refit_label, 1)
        self.found = QListWidget()                     # changed proposals or flags
        self.found.setFocusPolicy(Qt.NoFocus)
        self.found.setMaximumHeight(200)
        self.found.hide()
        self.listing: str | None = None                # "changed" | "flags"
        self.refit_thread: RefitThread | None = None
        self.refit_again = False                       # a decision was made while a pass was running
        self.unsaved = False                           # decisions made since the refit was last saved
        self.held: tuple[str, int] | None = None       # the selected tracklet, whose proposal stays
        self._flag: tuple | None = None                # id of the flag last picked in the list
        self.refitter, why_not = None, ""
        if data.attachment is not None:
            try:
                self.refitter = data.refitter()
            except (ValueError, OSError, KeyError) as error:
                why_not = str(error)
        self.refit_box.setChecked(self.refitter is not None)
        self.refit_box.setEnabled(self.refitter is not None)
        self.refit_label.setText(why_not)
        if len(data.subject_names) > 1:
            bar.insertWidget(bar.count() - 1, QLabel("Subjects:"))
            for subject, name in data.subject_names.items():
                box = QCheckBox(name)
                box.setChecked(True)
                box.setFocusPolicy(Qt.NoFocus)
                box.toggled.connect(lambda on, subject=subject: self._show_subject(subject, on))
                bar.insertWidget(bar.count() - 1, box)
        self.hint, self.status = QLabel(), QLabel()
        self.notice = ""                              # what the last action on several parts did
        self.hint.setWordWrap(True)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)         # the keys belong to the review
        self._cells: dict = {}                        # (row, column) -> progress cell
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.addLayout(bar)
        lay.addLayout(refit_bar)
        lay.addWidget(split, 1)
        lay.addWidget(self.found)
        lay.addWidget(self.table)
        lay.addWidget(self.hint)
        lay.addWidget(self.status)
        self.setCentralWidget(root)
        self.resize(1500, 900)
        self.walk: tuple | None = None              # (tracklet, part, slot row) N, M and C go on from
        self.play_timer, self.play_clock, self.play_span = QTimer(self), QElapsedTimer(), (0.0, 0.0)
        self.play_timer.setInterval(40)
        self.play_timer.timeout.connect(self._play_tick)
        self.camera_box.currentIndexChanged.connect(self._camera_changed)
        none_box.toggled.connect(self._toggle_none)
        next_btn.clicked.connect(lambda: self.go_next())
        row_btn.clicked.connect(lambda: self.go_next(next_row=True))
        check_btn.clicked.connect(lambda: self.go_next(check_only=True))
        unassigned_btn.clicked.connect(self.go_unassigned)
        reject_btn.clicked.connect(self.reject_selected)
        accept_btn.clicked.connect(self.accept_selected)
        accept_all.clicked.connect(self.accept_all_high)
        self.sheet.selected.connect(self._selected)
        self.sheet.time_picked.connect(self._time)
        self.sheet.context_requested.connect(self.context_menu)
        self.sheet.range_dragged.connect(self.range_dragged)
        self.sheet.range_menu_requested.connect(self.range_menu)
        self.sheet.section_menu_requested.connect(self.section_menu)
        self.table.cellClicked.connect(self.go_to_cell)
        self.refit_box.toggled.connect(self.refit_toggled)
        self.changed_btn.clicked.connect(lambda: self.show_list("changed"))
        self.flags_btn.clicked.connect(lambda: self.show_list("flags"))
        self.clear_btn.clicked.connect(self.clear_settled)
        self.save_btn.clicked.connect(self.save_placements)
        self.found.itemClicked.connect(self.go_to_entry)
        self.frame.tracklet_picked.connect(self._pick_from_frame)
        self.frame.context_requested.connect(self.context_menu)
        keys = [("N", self.go_next), ("M", lambda: self.go_next(next_row=True)),
                ("C", lambda: self.go_next(check_only=True)), ("U", self.go_unassigned), ("A", self.accept_selected),
                ("Space", self.pick_slot), ("S", self.split_selected), ("P", self.toggle_play),
                ("W", self.assign_suspect_stretch), ("R", self.revert_selected), ("F", self.dismiss_selected),
                ("Delete", self.reject_selected), ("O", self.other_selected), ("Ctrl+Z", self.undo),
                ("Z", self.toggle_zoom), ("Left", lambda: self.step(-1)), ("Right", lambda: self.step(1))]
        keys += [(str(n), lambda n=n: self.assign_likely(n)) for n in range(1, 9)]
        for key, fn in keys:
            QShortcut(QKeySequence(key), self, activated=fn)
        self.sheet.playhead = self.sheet.t_left + 0.5
        self._refresh_status()
        self._refresh_progress()
        self._refresh_refit()
        self.request_refit(only_groups=not data.edits)

    @property
    def camera(self) -> str:
        return self.camera_box.currentData()

    def closeEvent(self, e) -> None:
        if self.unsaved and self.data.refit is not None:
            answer = QMessageBox.question(
                self, "Dot review", "Save the refitted placements and proposals?\nYour decisions are saved already.",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
            if answer == QMessageBox.Cancel or (answer == QMessageBox.Save and not self.save_placements()):
                e.ignore()
                return
            self.unsaved = False
        self.refit_again = False
        if self.refit_thread is not None:
            self.refit_thread.done.disconnect()
            self.refit_thread.wait()
            self.refit_thread = None
        self.service.shutdown()
        super().closeEvent(e)

    def _camera_changed(self) -> None:
        self.walk = None
        self.play_timer.stop()
        self.sheet.selection = None
        self._hold(None)
        self.sheet.set_camera(self.camera)
        self.frame.show_at(self.camera, self.sheet.playhead, None)
        self._refresh_status()
        self._refresh_hint()

    def _show_subject(self, subject: str, on: bool) -> None:
        self.data.show_subject(subject, on)
        self.walk = None
        self.sheet.refresh()
        self._refresh_status()
        self._refresh_progress()
        self._refresh_hint()

    def _toggle_none(self, on: bool) -> None:
        self.sheet.show_none = on
        self.sheet.refresh()

    def _hold(self, t: Tracklet | None) -> None:
        """Keep the proposal of the selected tracklet as it is, and let the one left take the refit's."""
        key = None if t is None else (t.camera_id, t.tracklet_id)
        if key == self.held:
            return
        left, self.held = self.held, key
        if left is not None:
            self.data.release(left)
        self.sheet.refresh()
        self._refresh_refit()

    def _selected(self, t: Tracklet | None) -> None:
        self.play_timer.stop()
        self.notice = ""
        self._hold(t)
        if t is not None:
            part = self.sheet.chosen_part()
            slot = self._slot_in(t, part) or self.data.walk_slot(t)
            # selecting the walked part again, say after giving it another slot, keeps the walk
            if slot is not None and slot not in SECTION_OF and (self.walk is None or self.walk[:2] != (t, part)):
                self.walk = (t, part, slot)
        self.frame.show_at(self.camera, self.sheet.playhead, t)
        self._refresh_hint()

    def _pick_from_frame(self, t: Tracklet) -> None:
        self.sheet.select(t)
        self.sheet.reveal(t)

    def _time(self, t: float) -> None:
        self.play_timer.stop()
        self._show(t)
        self._refresh_hint()

    def _show(self, t: float) -> None:
        self.sheet.playhead = t
        self.frame.show_at(self.camera, t, self.sheet.selection)
        self.sheet.update()

    def step(self, n: int) -> None:
        frame = self.data.frame_at(self.camera, self.sheet.playhead) + n
        self._time(self.data.time_of(self.camera, frame))

    def _target(self) -> tuple[Tracklet, tuple[int, int]] | None:
        """What the keys act on: the selected tracklet's part under the playhead."""
        t = self.sheet.selection
        return None if t is None else (t, self.sheet.chosen_part())

    def _slot_in(self, t: Tracklet, part: tuple[int, int]) -> str | None:
        frame = self.data.frame_at(self.camera, self.sheet.playhead)
        return self.data.slot_at(t, min(max(frame, part[0]), part[1]))[0]

    def likely(self) -> list[str]:
        target = self._target()
        return [] if target is None else self.data.likely_slots_of(target[0], self._slot_in(*target))

    def _changed(self) -> None:
        self.unsaved = True
        self.request_refit()
        self.sheet.refresh()
        self.frame.update()
        self._refresh_status()
        self._refresh_progress()
        self._refresh_hint()
        self._refresh_refit()

    def _refresh_hint(self) -> None:
        target = self._target()
        if target is None:
            marked = self.sheet.marked
            if marked:
                done = sum(self.data.decided(t, part) for (_, part), t in marked.items())
                self.hint.setText(f"{len(marked)} selected, {done} of them decided already     Delete: mark the "
                                  "undecided as not a marker     Ctrl+click: add or remove one     click: select one")
            else:
                self.hint.setText(self.notice or "Drag a box over bars, or Ctrl+click them, to select several.")
            return
        t, part = target
        found = self.data.parts_of(t)
        name = f"#{t.tracklet_id}" + (f" part {found.index(part) + 1} of {len(found)}" if len(found) > 1 else "")
        slots = "   ".join(f"{i}: {s}" for i, s in enumerate(self.likely(), 1))
        text = f"{name}, proposed {t.proposal.slot or 'nothing'} ({t.proposal.confidence})     {slots}"
        reason = self.data.check_reason(t, *part)
        if reason and not self.data.decided(t, part):
            why = CHECK_REASONS[reason][1].format(cost=t.proposal.cost_px, margin=t.proposal.margin_px)
            text += f"\ncheck: {why}"
        if self._slot_in(t, part) is None and not self.data.decided(t, part):
            text += self._group_text(t) + "\nDelete: not a marker     U: next without a slot"
        stretch = self.data.suspect_stretch(t)
        if stretch:
            first, last, slot = stretch
            t0, t1 = self.data.time_of(t.camera_id, first), self.data.time_of(t.camera_id, last + 1)
            span = f"{t0:.2f}-{t1:.2f} s (frames {first}-{last})"
            text += (f"\nthe proposal pass found the dot clearly nearer {slot} than the proposed {t.proposal.slot}"
                     f" during {span}"
                     f"\nW: cut the tracklet at the ends of that stretch and assign those frames to {slot};"
                     " the other frames stay as they are")
        key = t.camera_id, t.tracklet_id
        change = self.data.changed.get(key)
        if change is not None:
            settled = self.data.settled_as(key)
            if settled is None:
                text += (f"\nthe refit changed this proposal from {change.previous or 'nothing'} to "
                         f"{t.proposal.slot or 'nothing'}     A: the change is right     R: revert")
            else:
                text += f"\nrefit change {change.previous or 'nothing'} → {change.new or 'nothing'}: {settled}"
        pending = None if self.data.refit is None else self.data.refit.proposals.get((t.camera_id, t.tracklet_id))
        if pending is not None and pending.slot != t.proposal.slot and not self.data.decided(t, part):
            text += f"\nthe refit now proposes {pending.slot or 'nothing'}; shown when you select another"
        found = self.data.flags_of(t, part)
        for flag in found:
            text += "".join(f"\nflag: {evidence}" for _, evidence in flag.reasons)
        if found:
            text += "\nF: clear the flag; the assignment stays"
        if self.walk and self.walk[2]:
            text += f"\nN goes on along {self.walk[2]}"
        self.hint.setText(text)

    def _group_text(self, t: Tracklet) -> str:
        g = self.data.group_for(t)
        if g is None:
            return ""
        section = self.data.section_for(t)
        away = "" if g.cost_px is None else f", {g.cost_px:.0f} px away"
        text = f"\n{section.lower()}"
        if section == MISSED:
            text += f": {g.slot}, free at this time{away}     1: assign it"
        elif section == FAR:
            text += "" if g.slot is None else f": the nearest slot is {g.slot}{away}"
        elif section != UNSEEN:
            text += f": the nearest slot is {g.slot}{away}"
        if g.cluster is not None:
            c = self.data.unassigned.clusters[g.cluster]
            text += (f"\ncluster {g.cluster + 1}: {len(c.members)} tracklets that move with {c.joint}, "
                     f"{100 * c.distance_m:.0f} cm from {c.slot}     right-click to assign them together")
        return text

    def section_menu(self, title: str, pos) -> None:
        if title != FAR:
            return
        menu = QMenu(self)
        scopes = [("of this camera", None)] + [(f"of this camera in range {r.name}", r)
                                               for r in self.data.ranges if r.role == "learn"]
        for text, span in scopes:
            n = len(self.data.far_parts(self.camera, span)[0])
            action = menu.addAction(f"Mark all {n} {text} as not a subject's marker",
                                    lambda span=span: self.mark_far(span))
            action.setEnabled(n > 0)
        menu.exec(pos)

    def mark_far(self, span: Range | None = None) -> None:
        marked, left = self.data.mark_far(self.camera, span)
        self._changed()
        self.hint.setText(f"Marked {marked} as not a marker (Ctrl+Z undoes all of them)."
                          + (f" {left} in score ranges were left." if left else ""))

    def assign_cluster(self, cluster: int, slot: str, looked_at: Tracklet) -> None:
        self.data.assign_cluster(cluster, slot, looked_at)
        self._changed()

    # --- the refit -------------------------------------------------------------------------

    def request_refit(self, only_groups: bool = False) -> None:
        """Start a pass, or have one follow the pass that is running: decisions made meanwhile
        share it. With the refit switched off, or *only_groups*, the pass only groups the tracklets
        without a slot."""
        if self.refitter is None:
            return
        if self.refit_thread is not None:
            self.refit_again = True
            return
        self.refit_again = False
        self.refit_thread = RefitThread(self.refitter, self.data.edits_by_key(), list(self.data.ranges),
                                        dict(self.data.stored), only_groups or not self.refit_box.isChecked(), self)
        self.refit_thread.done.connect(self._refit_done)
        self.refit_thread.start()
        self._refresh_refit()

    def _refit_done(self, result) -> None:
        thread, self.refit_thread = self.refit_thread, None
        thread.wait()
        thread.deleteLater()
        if isinstance(result, Exception):
            self.refit_label.setText(f"refit failed: {result}")
            return
        if isinstance(result, Groups):
            self.data.unassigned = result
        elif not self.refit_box.isChecked():
            self.request_refit()                         # switched off while it ran: group what is shown
            return
        else:
            self.data.apply_refit(result, self.held)
        if self.refit_again:
            self.request_refit()
        self.sheet.refresh()
        self.frame.update()
        self._refresh_status()
        self._refresh_progress()
        self._refresh_hint()
        self._refresh_refit()

    def refit_toggled(self, on: bool) -> None:
        if on:
            self.request_refit()
        else:
            self.data.drop_refit(self.held)
            self.request_refit()
            self.sheet.refresh()
            self.frame.update()
            self._refresh_status()
            self._refresh_progress()
            self._refresh_hint()
        self._refresh_refit()

    def _refresh_refit(self) -> None:
        changes, flags = self.data.changes(), self.data.flags()
        waiting = sum(settled is None for _, _, settled in changes)
        self.changed_btn.setText(f"Changed ({waiting})")
        self.flags_btn.setText(f"Flags ({len(flags)})")
        self.save_btn.setEnabled(self.data.refit is not None)
        self.clear_btn.setVisible(self.listing == "changed")
        self.clear_btn.setEnabled(waiting < len(changes))
        if self.refitter is not None:
            if self.refit_thread is not None:
                self.refit_label.setText("refitting…" if self.data.refit else
                                         "first pass over the dots, this one takes a while…")
            elif self.data.refit is not None:
                self.refit_label.setText(f"refitted in {self.data.refit.seconds:.1f} s; "
                                         f"{waiting} changed proposals not settled")
            else:
                self.refit_label.setText("" if self.refit_box.isChecked() else "off: the stored proposals")
        if self.listing is None:
            return
        at = self.found.verticalScrollBar().value()
        self.found.clear()
        if self.listing == "changed":
            for key, change, settled in changes:
                t = self.data.tracklets[key[0]][key[1]]
                if settled is None:
                    text = f"{change.previous or 'nothing'} → {t.proposal.slot or 'nothing'} ({t.proposal.confidence})"
                    buttons = [("Right (A)", lambda k=key: self._on_change(k, self.accept_selected)),
                               ("Revert (R)", lambda k=key: self._on_change(k, self.revert_selected))]
                else:
                    mark = {"right": "✓ right", "reverted": "↩ reverted", "decided": "✓ decided otherwise"}[settled]
                    text, buttons = f"{change.previous or 'nothing'} → {change.new or 'nothing'}   {mark}", []
                self._list_entry(t, t.first_frame, t.last_frame, text, None, buttons, settled is not None)
        else:
            for f, cleared in [(f, False) for f in flags] + [(f, True) for f in self.data.cleared_flags()]:
                t = self.data.tracklets[f.camera_id][f.tracklet_id]
                text = f"{f.slot}: " + "; ".join(evidence for _, evidence in f.reasons)
                button = (("Restore", lambda f=f: self.restore_flag(f)) if cleared
                          else ("Clear flag (F)", lambda f=f: self.dismiss_flags([f])))
                self._list_entry(t, f.first_frame, f.last_frame, ("cleared   " if cleared else "") + text, f.id,
                                 [button], cleared)
        self.found.verticalScrollBar().setValue(at)

    def _list_entry(self, t: Tracklet, first: int, last: int, text: str, flag_id, buttons: list, done: bool) -> None:
        """A row of the list: its buttons first, so that long evidence does not push them out of view."""
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(4, 1, 4, 1)
        for name, fn in buttons:
            button = QPushButton(name)
            button.setFocusPolicy(Qt.NoFocus)
            button.clicked.connect(lambda _=False, fn=fn: fn())
            lay.addWidget(button)
        label = QLabel(f"{self.data.labels.get(t.camera_id, t.camera_id)} #{t.tracklet_id} "
                       f"{self.data.time_of(t.camera_id, first):.2f} s   {text}")
        label.setEnabled(not done)                   # greyed
        lay.addWidget(label)
        lay.addStretch()
        item = QListWidgetItem()
        item.setToolTip(text.replace("; ", "\n"))
        item.setData(Qt.UserRole, (t.camera_id, t.tracklet_id, first, last, flag_id))
        item.setSizeHint(row.sizeHint())
        self.found.addItem(item)
        self.found.setItemWidget(item, row)
        if t is self.sheet.selection and flag_id in (None, self._flag):
            self.found.setCurrentItem(item)

    def show_list(self, which: str) -> None:
        """Show the changed proposals or the flags; again to hide."""
        self.listing = None if self.listing == which else which
        self.found.setVisible(self.listing is not None)
        self._refresh_refit()

    def go_to_entry(self, item: QListWidgetItem) -> None:
        camera, tracklet_id, first, last, self._flag = item.data(Qt.UserRole)
        self._go_to_stretch(self.data.tracklets[camera][tracklet_id], first, last)

    def _go_to_stretch(self, t: Tracklet, first: int, last: int) -> None:
        """Select the part in the middle of the stretch; from the changed list, an undecided part."""
        part = self.data.part_at(t, (first + last) // 2)
        if self.listing == "changed" and self.data.decided(t, part):
            part = next((p for p in self.data.parts_of(t) if not self.data.decided(t, p)), part)
        self.go_to(t, part)
        self._refresh_refit()

    def _on_change(self, key: tuple[str, int], action) -> None:
        """A button of a changed entry: select its tracklet, then do what its key does."""
        t = self.data.tracklets[key[0]][key[1]]
        self._go_to_stretch(t, t.first_frame, t.last_frame)
        action()

    def clear_settled(self) -> None:
        self.data.clear_settled()
        self._refresh_refit()
        self._refresh_hint()

    def _flags_changed(self) -> None:
        """After a flag was cleared or restored: the decisions are as they were, nothing to refit."""
        self.sheet.refresh()
        self._refresh_progress()
        self._refresh_hint()
        self._refresh_refit()

    def dismiss_flags(self, flags: list) -> None:
        if self.data.dismiss(flags):
            self._flags_changed()

    def dismiss_selected(self) -> None:
        target = self._target()
        if target is not None:
            self.dismiss_flags(self.data.flags_of(*target))

    def restore_flag(self, flag) -> None:
        self.data.restore(flag)
        self._flags_changed()

    def save_placements(self) -> bool:
        """Store the refitted placements and proposals; False if not done."""
        if self.data.refit is None:
            return False
        running = " A refit was still running: the last decisions are not in them." if self.refit_thread else ""
        try:
            set_id, proposal_set = self.data.save_refit(self.held)
        except (ValueError, OSError, sqlite3.Error) as error:
            QMessageBox.warning(self, "Save placements", str(error))
            return False
        self.unsaved = bool(running)
        sets = ", ".join(s[:8] for s in set_id.split(", "))
        self.hint.setText(f"Saved placement set {sets} and proposal set {proposal_set[:8]}; the next review "
                          f"starts from them.{running}")
        return True

    def _refresh_status(self) -> None:
        mine = list(self.data.tracklets[self.camera].values())
        found = [(t, p) for t in mine for p in self.data.parts_of(t)]
        done = sum(1 for t, p in found if self.data.decided(t, p))
        todo = sum(1 for t, p in found if self.data.needs_review(t, p))
        missed = sum(1 for t, p in found if t.proposal.slot is None and self.data.needs_review(t, p))
        check = sum(1 for t, p in found if self.data.needs_review(t, p, check_only=True))
        self.status.setText(f"{self.camera_box.currentText()}: {len(mine)} tracklets in {len(found)} parts, "
                            f"{done} decided, {todo - missed} undecided with a proposal and {missed} possibly "
                            f"missed ({check} to check), "
                            f"{len(self.sheet._dups)} slot overlaps")

    def _refresh_progress(self) -> None:
        ranges, cameras = self.data.ranges, list(self.data.tracklets)
        self.table.setVisible(bool(ranges))
        self.table.setRowCount(len(ranges))
        self.table.setColumnCount(len(cameras))
        self.table.setHorizontalHeaderLabels([self.data.labels.get(c, c) for c in cameras])
        self.table.setVerticalHeaderLabels(
            [f"{r.name} {r.role} {r.time_start_s:g}-{r.time_end_s:g} s" for r in ranges])
        self._cells = {}
        for i, cell in enumerate(self.data.progress()):
            if self.data.refit is not None:       # the refit's checks, not just two dots on one slot
                cell.flagged = sum(f.camera_id == cell.camera_id and cell.range.meets(
                    self.data.time_of(f.camera_id, f.first_frame), self.data.time_of(f.camera_id, f.last_frame + 1))
                    for f in self.data.flags())
            row, col = divmod(i, len(cameras))
            self._cells[row, col] = cell
            share = f" · {int(100 * cell.decided_s / cell.proposed_s)}% time" if cell.proposed_s else ""
            item = QTableWidgetItem(f"{cell.decided}/{cell.proposed}{share}\n"
                                    f"check {cell.to_check} · bulk {cell.bulk} · flags {cell.flagged}")
            item.setToolTip(f"Decided, of the tracklets or parts with a proposal: {cell.decided} of {cell.proposed}\n"
                            f"Decided without a proposal: {cell.other_decided}\n"
                            "check: undecided and not high; flags: decisions that disagree with the geometry "
                            "(without a refit, only a slot that another dot holds at the same time)\n"
                            "Click: the first undecided one")
            self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        self.table.resizeRowsToContents()
        rows = sum(self.table.rowHeight(i) for i in range(min(len(ranges), 4)))     # more ranges scroll
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height() + rows
                                  + self.table.horizontalScrollBar().sizeHint().height() + 4)

    def go_to_cell(self, row: int, col: int) -> None:
        cell = self._cells[row, col]
        if cell.first_undecided is None:
            self.hint.setText(f"Nothing undecided with a proposal in range {cell.range.name} of this camera.")
            return
        tid, first, last = cell.first_undecided
        t = self.data.tracklets[cell.camera_id][tid]
        # the middle of the part's time inside the range
        a = max(first, self.data.frame_at(cell.camera_id, cell.range.time_start_s))
        b = min(last, self.data.frame_at(cell.camera_id, cell.range.time_end_s))
        self.go_to(t, (first, last), at_frame=(a + max(a, b)) // 2)

    def range_dragged(self, t0: float, t1: float, pos) -> None:
        menu = QMenu(self)
        roles = {menu.addAction(f"New {role} range, {t0:g}-{t1:g} s"): role for role in RANGE_COLOURS}
        role = roles.get(menu.exec(pos))
        if role is None:
            return
        used = {r.name for r in self.data.ranges}
        suggested = next((n for n in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if n not in used), "")
        name, ok = QInputDialog.getText(self, f"New {role} range", "Name:", text=suggested)
        if not ok:
            return
        try:
            self.data.add_range(name, t0, t1, role)
        except ValueError as error:
            QMessageBox.warning(self, "New range", str(error))
            return
        self._changed()

    def rest_menu(self, menu: QMenu, r: Range) -> QMenu:
        """Offer to mark what is left of the camera in the learn range *r*, sparing the proposals of
        one or more subjects; each entry says how many tracklets it marks."""
        names = self.data.spared_by()
        sub = menu.addMenu(f"Mark the rest of {self.camera_box.currentText()} in range {r.name} as not a marker")
        for n in range(1, len(names) + 1):
            for spared in combinations(names, n):
                count = len({t.tracklet_id for t, _ in self.data.rest_parts(self.camera, r, set(spared))})
                action = sub.addAction(
                    f"{count} tracklets: all undecided ones wholly inside, except those proposed for "
                    + " or ".join(names[s] for s in spared),
                    lambda spared=set(spared): self.mark_rest(r, spared))
                action.setEnabled(count > 0)
        return sub

    def mark_rest(self, r: Range, spared: set) -> None:
        found = self.data.rest_parts(self.camera, r, spared)
        self.sheet.mark({(t.tracklet_id, part): t for t, part in found})
        self.reject_marked()

    def range_menu(self, r: Range, pos) -> None:
        menu = QMenu(self)
        if r.role == "learn":
            self.rest_menu(menu, r)
        delete = menu.addAction(f"Delete range {r.name} ({r.role}); decisions stay")
        if menu.exec(pos) is delete:
            self.data.remove_range(r.id)
            self._changed()

    def toggle_zoom(self) -> None:
        self.frame.zoomed = not self.frame.zoomed
        self.frame.update()

    def go_to(self, t: Tracklet, part: tuple[int, int], at_frame: int | None = None) -> None:
        """Select the tracklet with the playhead on *at_frame*, by default the middle of *part*."""
        if t.camera_id != self.camera:
            self.camera_box.setCurrentIndex(self.camera_box.findData(t.camera_id))
        frame = (part[0] + part[1]) // 2 if at_frame is None else at_frame
        self.sheet.playhead = self.data.time_of(t.camera_id, frame)
        self.sheet.select(t)
        self.walk = (t, part, self.data.walk_slot(t))
        self.sheet.reveal(t)
        self._refresh_hint()

    def go_next(self, check_only: bool = False, next_row: bool = False) -> None:
        walk = self.walk
        nxt = self.data.next_part(self.camera, None if walk is None else walk[:2], check_only,
                                  self.by_time_box.isChecked(), None if walk is None else walk[2], next_row)
        if nxt is not None:
            self.go_to(*nxt)

    def go_unassigned(self) -> None:
        target = self._target()
        at = ((self.data.frame_at(self.camera, self.sheet.playhead), -1) if target is None
              else (target[1][0], target[0].tracklet_id))
        nxt = self.data.next_unassigned(self.camera, at)
        if nxt is None:
            self.hint.setText("No undecided tracklet without a slot is left in this camera.")
            return
        walk = self.walk
        self.go_to(*nxt)
        self.walk = walk
        self._refresh_hint()

    def _assign(self, target, slot: str) -> None:
        self.data.decide(*target, "assign", slot)
        self._changed()

    def accept_selected(self) -> None:
        target = self._target()
        if target is not None and self.data.accept(*target):
            self._changed()

    def revert_selected(self) -> None:
        target = self._target()
        if target is not None and self.data.revert(*target):
            self._changed()

    def assign_likely(self, n: int) -> None:
        target, likely = self._target(), self.likely()
        if target is not None and n <= len(likely):
            self._assign(target, likely[n - 1])

    def pick_slot(self) -> None:
        target = self._target()
        if target is None:
            return
        self.play_timer.stop()
        picker = SlotPicker(self, self.likely(), self.data.groups)
        if picker.exec() and picker.slot:
            self._assign(target, picker.slot)

    def split_selected(self) -> None:
        t = self.sheet.selection
        if t is None:
            return
        self.play_timer.stop()
        if self.data.split(t, self.data.frame_at(self.camera, self.sheet.playhead)):
            self._changed()
        else:
            self.hint.setText("To split, put the playhead inside the selected tracklet, after its first frame.")

    def assign_suspect_stretch(self) -> None:
        t = self.sheet.selection
        if t is None:
            return
        self.play_timer.stop()
        if self.data.assign_suspect_stretch(t):
            self._changed()

    def toggle_play(self) -> None:
        if self.play_timer.isActive():
            self.play_timer.stop()
        elif self.sheet.selection is not None:
            part = self.sheet.chosen_part()
            self.play_span = (self.data.time_of(self.camera, part[0]), self.data.time_of(self.camera, part[1] + 1))
            self.play_clock.start()
            self.play_timer.start()

    def _play_tick(self) -> None:
        start, end = self.play_span
        self._show(start + (self.play_clock.elapsed() / 1000.0) % max(end - start, 1e-3))

    def reject_selected(self) -> None:
        if self.sheet.marked:
            self.reject_marked()
        else:
            self._decide_selected("reject")

    def reject_marked(self) -> None:
        marked, done, scored = self.data.reject_parts([(t, part) for (_, part), t in self.sheet.marked.items()])
        self.sheet.marked = {}
        self.notice = (f"Marked {marked} as not a marker" + (" (Ctrl+Z undoes all of them)." if marked else ".")
                       + (f" {done} decided already were left as they are." if done else "")
                       + (f" {scored} in score ranges were left." if scored else ""))
        if marked:
            self._changed()
        else:
            self.sheet.update()
            self._refresh_hint()

    def other_selected(self) -> None:
        self._decide_selected("other")

    def _decide_selected(self, kind: str) -> None:
        target = self._target()
        if target is not None:
            self.data.decide(*target, kind, None)
            self._changed()

    def accept_all_high(self) -> None:
        left = self.data.accept_all_high(self.camera)
        self._changed()
        if left:
            self.hint.setText(f"{left} in score ranges were left to be decided one by one.")

    def undo(self) -> None:
        self.play_timer.stop()
        self.notice = ""
        flags_only = bool(self.data.undo) and all(a in ("dismiss", "restore") for a, _ in self.data.undo[-1])
        if self.data.undo_last():
            self._flags_changed() if flags_only else self._changed()

    def context_menu(self, t: Tracklet, pos) -> None:
        if t is not self.sheet.selection:
            self.sheet.select(t)
        part = self.sheet.chosen_part()
        current = self._slot_in(t, part)
        split_apart = len(self.data.parts_of(t)) > 1
        menu = QMenu(self)

        def act(to: QMenu, text: str, fn) -> None:
            to.addAction(text, lambda: (fn(), self._changed()))

        def add_slot(to: QMenu, text: str, s: str) -> None:
            act(to, text, lambda: self.data.decide(t, part, "assign", s))

        if t.proposal.slot and not self.data.decided(t, part):
            add_slot(menu, f"Accept {t.proposal.slot}", t.proposal.slot)
        assign = menu.addMenu("Assign to")
        for i, s in enumerate(self.likely(), 1):
            add_slot(assign, f"&{i}  {s}", s)
        assign.addAction("Find a slot… (Space)", self.pick_slot)
        assign.addSeparator()
        for g, slots in self.data.groups.items():
            sub = assign.addMenu(g)
            for s in slots:
                add_slot(sub, s, s)
        menu.addAction("Split here (S)", self.split_selected)
        stretch = self.data.suspect_stretch(t)
        if stretch:
            menu.addAction(f"Split here and give that part to {stretch[2]} (W)", self.assign_suspect_stretch)
        g = self.data.group_for(t)
        if current is None and g is not None and g.cluster is not None:
            n, members = g.cluster, len(self.data.unassigned.clusters[g.cluster].members)
            together = menu.addMenu(f"Assign its cluster ({members} tracklets) to")
            for s in self.likely():
                together.addAction(s, lambda s=s: self.assign_cluster(n, s, t))
            together.addSeparator()
            for bone, slots in self.data.groups.items():
                sub = together.addMenu(bone)
                for s in slots:
                    sub.addAction(s, lambda s=s: self.assign_cluster(n, s, t))
        if split_apart:
            act(menu, "Join parts", lambda: self.data.join(t))
        if current and current not in SECTION_OF:
            act(menu, f"Not {current} (forbid)", lambda: self.data.decide(t, part, "forbid", current))
        act(menu, "Not a marker (clutter) (Delete)", lambda: self.data.decide(t, part, "reject", None))
        act(menu, "Marker of another subject", lambda: self.data.decide(t, part, "other", None))
        if split_apart:
            act(menu, "Clear my edits on this part", lambda: self.data.clear(t, part))
        if any(e.kind != "split" for e in self.data.edits_of(t)):
            act(menu, "Clear my edits on all parts" if split_apart else "Clear my edits", lambda: self.data.clear(t))
        menu.exec(pos)


def main() -> int:
    from posetrak.db.db import open_session

    args = [a for a in sys.argv[1:]]
    placements = None
    if "--placements" in args[:-1]:
        i = args.index("--placements")
        placements = args[i + 1]
        del args[i:i + 2]
    several = len(args) > 4 or (len(args) == 4 and "=" in args[3] and not Path(args[3]).is_file())
    if len(args) < 4 or (several and (placements is not None or not all("=" in a for a in args[3:]))):
        print(__doc__)
        return 2
    session_db, trial, detection_run, attachment = args[:4]
    conn = open_session(Path(session_db))
    conn.row_factory = sqlite3.Row
    trial = resolve_id_prefix(conn, "trials", trial)
    detection_run = resolve_id_prefix(conn, "detection_runs", detection_run)
    app = QApplication(sys.argv)
    if several:
        from app.ui.dot_review_subjects import JointReviewData, resolve_subjects

        data = JointReviewData(conn, trial, detection_run, resolve_subjects(conn, trial, args[3:]))
    else:
        found = conn.execute("SELECT DISTINCT s.name FROM dot_assignment_proposals p JOIN capture_subjects s"
                             " ON s.id=p.subject_id WHERE p.detection_run_id=?", (detection_run,)).fetchall()
        if len(found) > 1:
            print(f"the proposals are of several subjects: give {' '.join(f'{r[0]}=ATTACHMENT.yaml' for r in found)}")
            return 2
        data = ReviewData(conn, trial, detection_run, attachment, placements)
    window = ReviewWindow(data)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
