# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""What the dot view says about a tracklet, for the one source chosen under "Showing".

The camera views, the dope sheet, the box under the view and the hover texts all ask :class:`TrackletView`
and draw nothing else about a slot, so they cannot disagree. A source is the review (proposals and
decisions), the calibration (the slots the newest marker calibration of the trial proposes, on the calibration
pose, with the decisions), a tracking run or a frozen truth set; a source that has nothing to say about a tracklet says so
and no other source fills in. Every fact carries its origin as one letter:

    D   detection only, no slot
    P   proposal
    C   calibration fit
    H   human decision
    R   tracking run
    T   frozen truth

Where the source states something and the human decision says otherwise, the decision is reported beside it
(:attr:`Seg.human`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from app.ui.dot_timeline import CHECK_REASONS, SECTION_OF
from posetrak.markers import dot_outcomes, truth
from posetrak.markers.review import Edit, tracklet_segments

REVIEW, CALIBRATION, RUN, TRUTH = "review", "calibration", "run", "truth"
REVIEW_NAME = "Proposals and decisions"
CALIBRATION_NAME = "Calibration"
NOT_RECORDED = "not recorded by this run"
NOT_IN_TRUTH = "not in this truth set"
# A run's slot for a tracklet counts from this share of the tracklet's recorded steps: a slot given on a few
# steps is a passing match, not what the run takes the dot to be.
MIN_ASSIGNED_SHARE = 0.10
SUPPORT_TEXT = {"corroborated": "another camera agrees", "conflict": "another camera disagrees",
                "alone": "no other camera to compare"}


def slot_name(slot: str | None) -> str:
    """The text for a slot key, for no slot and for the two decisions that name none."""
    return "no slot" if slot is None else SECTION_OF.get(slot, slot)


@dataclass(frozen=True)
class Seg:
    """Frames of a tracklet with one fact of the chosen source."""

    first: int
    last: int
    slot: str | None
    mark: str                         # D, P, C, H, R or T
    human: str | None = None          # the human decision's slot, where it differs from ``slot``

    @property
    def label(self) -> str:
        return f"{self.mark} {slot_name(self.slot)}"

    @property
    def human_label(self) -> str | None:
        return None if self.human is None else f"H {slot_name(self.human)}"


class TrackletView:
    def __init__(self, data) -> None:
        self.data = data
        self.kind, self.name = REVIEW, REVIEW_NAME
        self.outcomes: dot_outcomes.RunOutcomes | None = None
        self.unavailable: str | None = None                      # why the source can say nothing at all
        self._run: dict = {}                                     # (camera, tracklet) -> [(frame, slot)]
        self._truth: dict = {}                                   # (camera, tracklet) -> [(first, last, slot)]
        self._calibration: dict = {}                             # (camera, tracklet) -> Proposal

    # --- the source -----------------------------------------------------------------------------

    @property
    def is_review(self) -> bool:
        return self.kind == REVIEW

    def show_review(self) -> None:
        self.kind, self.name, self.unavailable, self.outcomes = REVIEW, REVIEW_NAME, None, None
        self._run, self._truth, self._calibration = {}, {}, {}

    def show_run(self, name: str, found) -> None:
        """*found* is the run's :class:`~posetrak.markers.dot_outcomes.RunOutcomes`, None while it is read, or
        the exception that reading it raised."""
        self.show_review()
        self.kind, self.name = RUN, name
        if found is None:
            self.unavailable = "reading…"
        elif isinstance(found, Exception):
            self.unavailable = f"cannot be read: {found}"
        elif not found.recorded:
            self.unavailable = NOT_RECORDED
        else:
            self.outcomes = found
            camera_of = {self.data.labels.get(c, c): c for c in self.data.tracklets}
            keys: dict = {}                                      # a run names few markers many thousand times
            for (label, tracklet), rows in found.assigned().items():
                if (cam := camera_of.get(label)) is None:
                    continue
                steps = len({r[4] for r in found.rows[label, tracklet]})          # one step may serve two subjects
                if len(rows) < MIN_ASSIGNED_SHARE * steps:
                    continue
                out = self._run[cam, tracklet] = []
                for frame, marker, subject in rows:
                    if (subject, marker) not in keys:
                        keys[subject, marker] = self._key(cam, tracklet, marker, subject)
                    out.append((frame, keys[subject, marker]))

    def show_calibration(self, name: str, proposals) -> None:
        """*proposals* are those of the calibration's proposal pass."""
        self.show_review()
        self.kind, self.name = CALIBRATION, name
        for p in proposals:
            if p.slot is not None:
                p = replace(p, slot=self._key(p.camera_id, p.tracklet_id, p.slot, p.subject_id))
            self._calibration[p.camera_id, p.tracklet_id] = p
        if not self._calibration:
            self.unavailable = "the calibration proposed nothing"

    def proposal(self, t):
        """The proposal the source shows for *t*: the calibration's where it is shown, else the review's."""
        if self.kind == CALIBRATION:
            return self._calibration.get((t.camera_id, t.tracklet_id))
        return t.proposal

    def confidence(self, t) -> str:
        """The confidence of :meth:`proposal`, for colouring what a program proposes."""
        p = self.proposal(t)
        return "none" if p is None else p.confidence

    def show_truth(self, name: str, truth_id: str) -> None:
        self.show_review()
        self.kind, self.name = TRUTH, name
        for s in truth.load_truth(self.data.conn, truth_id)[1]:
            slot = (self._key(s.camera_id, s.tracklet_id, s.slot, s.subject_id) if s.label_kind == "slot"
                    else s.label)
            self._truth.setdefault((s.camera_id, s.tracklet_id), []).append((s.first_frame, s.last_frame, slot))

    def _key(self, cam: str, tracklet: int, marker: str, subject: str | None) -> str:
        return self.data._edit_in(Edit(cam, tracklet, "assign", marker, subject_id=subject)).slot

    # --- the facts ------------------------------------------------------------------------------

    def _decisions(self, t) -> list[tuple[int, int, str]]:
        return [(a, b, slot) for a, b, slot, origin in self.data.segments_of(t) if origin == "edit"]

    def segments(self, t) -> list[Seg]:
        """The tracklet cut wherever the source's fact, or its disagreement with the decision, changes."""
        if self.is_review:
            return [Seg(a, b, slot, "H" if origin == "edit" else "P" if slot is not None else "D")
                    for a, b, slot, origin in self.data.segments_of(t)]
        if self.unavailable:
            return [Seg(t.first_frame, t.last_frame, None, "D")]
        if self.kind == CALIBRATION:
            p = self.proposal(t)
            return [Seg(a, b, slot, "H" if origin == "edit" else "C" if slot is not None else "D")
                    for a, b, slot, origin in tracklet_segments(t.first_frame, t.last_frame, p, self.data.edits_of(t))]
        said = self._run_said(t) if self.kind == RUN else self._truth_said(t)
        decided = self._decisions(t)
        out = []
        for a, b, slot, mark in said:
            # a source that states nothing cannot disagree, except a run: it dropped a decided dot
            comparable = mark != "D" or self.kind == RUN
            cuts = {a, b + 1}
            for x, y, _ in decided:
                cuts.update(c for c in (x, y + 1) if comparable and a < c <= b)
            bounds = sorted(cuts)
            for c, d in zip(bounds, bounds[1:]):
                human = next((h for x, y, h in decided if x <= c <= y), None) if comparable else None
                out.append(Seg(c, d - 1, slot, mark, human if human != slot else None))
        return out

    def _run_said(self, t) -> list[tuple[int, int, str | None, str]]:
        """Per part of the tracklet, the stretches with one assigned slot; steps without an assignment belong
        to the stretch before them, and those before the first assignment to the first."""
        rows = self._run.get((t.camera_id, t.tracklet_id), [])
        out = []
        for first, last in self.data.parts_of(t):
            changes: list = []
            for frame, slot in rows:
                if first <= frame <= last and (not changes or changes[-1][1] != slot):
                    changes.append((frame, slot))
            if not changes:
                out.append((first, last, None, "D"))
                continue
            starts = [first] + [frame for frame, _ in changes[1:]]
            out += [(a, b - 1, slot, "R") for a, b, (_, slot) in zip(starts, starts[1:] + [last + 1], changes)]
        return out

    def _truth_said(self, t) -> list[tuple[int, int, str | None, str]]:
        out, at = [], t.first_frame
        for a, b, slot in sorted(self._truth.get((t.camera_id, t.tracklet_id), ())):
            a, b = max(a, at), min(b, t.last_frame)
            if a > b:
                continue
            if a > at:
                out.append((at, a - 1, None, "D"))
            out.append((a, b, slot, "T"))
            at = b + 1
        if at <= t.last_frame:
            out.append((at, t.last_frame, None, "D"))
        return out

    def at(self, t, frame: int) -> Seg:
        """The segment holding *frame*; before or after the tracklet, its first or last."""
        found = self.segments(t)
        return next((s for s in found if frame <= s.last), found[-1])

    def overlaps(self, cam: str) -> list[tuple[str, float, float]]:
        """Where two tracklets of the camera hold one slot at once: (slot, from, to) in seconds. Not for a run:
        it gives a slot to one dot per step, and its stretches span the steps between."""
        from posetrak.markers.review import overlaps

        if self.kind == RUN:
            return []
        return overlaps([(s.slot, self.data.time_of(cam, s.first), self.data.time_of(cam, s.last + 1))
                         for t in self.data.tracklets[cam].values() for s in self.segments(t)
                         if s.slot is not None and s.slot not in SECTION_OF])

    def headline(self, t, frame: int) -> str:
        """The fact at *frame*, with the decision where it differs."""
        s = self.at(t, frame)
        text = f"{s.mark}: {slot_name(s.slot)}"
        return text if s.human is None else f"{text} · H: {slot_name(s.human)}"

    def facts(self, t, frame: int) -> list[str]:
        """The lines of the box and the hover text: the chosen source first, then what else is known, each
        with its mark."""
        s = self.at(t, frame)
        lines = [self.headline(t, frame)]
        if self.kind == RUN:
            if self.unavailable:
                lines.append(f"R: {self.unavailable}")
            else:
                said = self.outcomes.line(self.data.labels.get(t.camera_id, t.camera_id), t.tracklet_id)
                lines.append(f"R: {said}")
        elif self.kind == CALIBRATION:
            c = self.proposal(t)
            lines.append(f"C: {self.unavailable}" if self.unavailable else
                         "C: not proposed by the calibration" if c is None else
                         f"C: {slot_name(c.slot)} ({c.confidence}), {c.cost_px:.0f} px away" if c.slot is not None
                         else f"C: no slot, nearest {c.cost_px:.0f} px away")
        elif self.kind == TRUTH and s.mark != "T":                # where it says something, the headline has it
            lines.append(f"T: {self.unavailable or NOT_IN_TRUTH}")
        decided, origin = self.data.slot_at(t, min(max(frame, t.first_frame), t.last_frame))
        if origin == "edit":
            lines.append(f"H: decided {slot_name(decided)}")
        p = t.proposal
        if p.slot is None:
            g = self.data.group_for(t)
            near = "" if g is None or g.slot is None else f"; nearest slot {g.slot}" + (
                "" if g.cost_px is None else f", {g.cost_px:.0f} px away")
            lines.append(f"P: no proposal{near}")
        else:
            lines.append(f"P: {p.slot} ({p.confidence}), {p.cost_px:.0f} px away, margin {p.margin_px:.0f} px, "
                         f"{SUPPORT_TEXT.get(p.support, p.support)}")
            part = self.data.part_at(t, frame)
            reason = self.data.check_reason(t, *part)
            if reason and not self.data.decided(t, part):
                lines.append("check: " + CHECK_REASONS[reason][1].format(cost=p.cost_px, margin=p.margin_px))
        seconds = self.data.time_of(t.camera_id, t.last_frame + 1) - self.data.time_of(t.camera_id, t.first_frame)
        lines.append(f"D: tracklet #{t.tracklet_id}, {seconds:.1f} s, {t.last_frame - t.first_frame + 1} frames")
        return lines
