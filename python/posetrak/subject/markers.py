# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Marker calibration of a person on a calibration trial: steps 3-5 of the Subject calibration window.

Design: ``docs/roadmap/features/subject-calibration/design.md`` (sections 2, 3.3, 3.4). The markers are
fitted on the calibrated body, posed by the calibration pose of the trial (:mod:`posetrak.subject.pose`):

1. :func:`posetrak.markers.calibrate.calibrate_set` over the whole trial finds where the dots sit (the
   window fit, grouping and assignment as for a tracking run), and its slots are proposed over the trial;
2. the slots are refitted, each by itself with outliers dropped (:class:`posetrak.markers.fit.Refitter`),
   from the trial's **labels**: every human decision on the trial, and for an undecided tracklet its
   proposal where that is sure (``high``). All of the calibration trial is learning data; the decisions
   win where they exist, so each decision in the dot view changes the next refit;
3. the result is scored by cross-validation over time blocks (:func:`fold_scores`): the trial is cut into
   2 s blocks dealt round-robin to 5 folds, so each fold has every part of the trial; each fold is fitted
   without its blocks (they are given to the refit as score ranges, whose frames feed nothing) and its
   labelled tracklets inside them are scored against the slots that fit predicts. The score of a tracklet
   is the median distance in pixels from its slot's predicted place and whether its slot is the nearest
   one; a fold's score is the median and the share over its tracklets;
4. the slots that are not sure are listed with the reason (:func:`unsure_slots`);
5. each refitted slot is checked against its bone, its mirror slot and the other slots
   (:func:`posetrak.markers.calibrate.check_placements`, also run on the window fit). A flagged slot, and a
   slot of the catalog that was never found, is written at its catalog place and not measured, so the
   composed skeleton leaves it out until someone accepts or places it: a slot that took a neighbour's
   marker would otherwise pull that marker's dots, and the neighbour's, onto the wrong place. A slot a human
   decision names keeps its fitted place whatever the reasons, which stay listed.

What the proposals start from is the window fit, which saw the whole trial but no label, so the folds are
independent of the decisions (as :mod:`posetrak.markers.scores` defines independence), not of the footage.

:func:`fit_markers` stores each pass as a ``subject_calibrations`` row of kind ``markers``; the window shows
the newest one, and :func:`accept` and :func:`posetrak.subject.calibrations.use_in_session` make its
skeleton (the body with the dot slots) the person's.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from posetrak.calibration.session_cameras import load_camera_states, reused_timings
from posetrak.db.run_names import CALIBRATION_POSE_VERSION
from posetrak.markers import coverage, fit, placements
from posetrak.markers.autolabel import score_tracklets
from posetrak.markers.bones import BodyPose
from posetrak.markers.calibrate import GUARD_REASONS, check_placements, keep_at_prior, prior_row, rest_context
from posetrak.markers.ranges import Range, RunClock
from posetrak.markers.review import Edit, Proposal, load_edits, load_proposals, save_proposals
from posetrak.markers.tracklets import collect_tracklets
from posetrak.subject.calibrations import add_result, latest_results

FOLDS = 5
BLOCK_S = None                # fold block length (s); None: each fold is one contiguous fifth of the trial
SURE = "high"                 # proposals of this confidence are labels where nobody has decided
MIN_SCORED_FRAMES = 5         # frames of a labelled tracklet inside a fold's blocks for it to be scored
MIN_FOLD_TRACKLETS = 3        # scored tracklets of a slot in a fold for the fold to give the slot a score
OUT_OF_LINE = 2.0             # a slot whose held-out error exceeds this many times the overall one is unsure
OUT_OF_LINE_PX = 10.0         # ... and by more than this
FLAGGED_SHARE = 0.10          # a slot with this share of its labelled tracklets flagged is unsure
TWO_SLOTS_MARGIN = 0.3        # the window fit's margin to the runner-up below which two slots fit

REASONS = {
    "two_slots": "two slots fit",
    "one_camera": "one camera only",
    "neighbours": "disagrees with its neighbours",
    "out_of_line": "held-out error out of line",
    "no_dots": "no dots found",
    "few_decisions": "too few decisions to place it",
    **GUARD_REASONS,
}


# --- inputs ---------------------------------------------------------------------------------------

@dataclass
class Inputs:
    """What the markers of a person on a calibration trial are fitted from."""

    trial_id: str
    person_id: str
    person_name: str
    capture_id: str
    t0: float
    t1: float
    body_id: str                  # the accepted body result (subject_calibrations.id)
    skeleton_id: str              # its skeleton: the bones the markers are placed on
    pose_run: str | None          # calibration pose of that skeleton on the trial
    dot_run: str | None           # dot detection run covering the trial
    seg_run: str | None = None    # mask run covering the trial, if any

    def missing(self) -> str | None:
        """What must be made before the markers can be fitted, or None."""
        if self.pose_run is None:
            return "the trial has no calibration pose of the accepted body: make one (Body step, camera views)"
        if self.dot_run is None:
            return "no dot detection covers the trial: detect dots first"
        return None


def body_result(conn: sqlite3.Connection, trial_id: str, person_id: str) -> sqlite3.Row | None:
    """The newest body result of the person on the trial, if it is accepted."""
    row = latest_results(conn, trial_id, person_id).get("body")
    return row if row is not None and row["accepted_at"] else None


def calibration_pose(conn: sqlite3.Connection, trial_id: str, person_id: str, skeleton_id: str) -> str | None:
    """The newest calibration pose of the person on the trial with *skeleton_id*."""
    row = conn.execute(
        "SELECT r.id FROM tracking_runs r JOIN tracking_run_persons p ON p.run_id = r.id "
        "WHERE r.trial_id = ? AND p.subject_id = ? AND r.skeleton_id = ? AND r.posetrak_version LIKE ? "
        "ORDER BY r.ran_at DESC, r.rowid DESC LIMIT 1",
        (trial_id, person_id, skeleton_id, CALIBRATION_POSE_VERSION + "%")).fetchone()
    return None if row is None else row[0]


def covering(candidates: list[coverage.Candidate], t0: float, t1: float) -> str | None:
    """The run among *candidates* covering most of [t0, t1], newest on a tie, if it covers all of it."""
    best = coverage.choose(candidates, t0, t1)[:1]
    return best[0].id if best and coverage.covers(best[0].spans, t0, t1) else None


def load_inputs(conn: sqlite3.Connection, trial_id: str, person_id: str) -> Inputs:
    """Raise ValueError without an accepted body result; a missing run is None (see :meth:`Inputs.missing`)."""
    conn.row_factory = sqlite3.Row
    trial = conn.execute("SELECT capture_id, time_start_s, time_end_s FROM trials WHERE id = ?", (trial_id,)).fetchone()
    person = conn.execute("SELECT name FROM capture_persons WHERE id = ?", (person_id,)).fetchone()
    body = body_result(conn, trial_id, person_id)
    if body is None:
        raise ValueError(f"{person['name']} has no accepted body result on this trial: accept one in step 2 first")
    capture, t0, t1 = trial["capture_id"], trial["time_start_s"], trial["time_end_s"]
    return Inputs(trial_id, person_id, person["name"], capture, t0, t1, body["id"], body["skeleton_id"],
                  calibration_pose(conn, trial_id, person_id, body["skeleton_id"]),
                  covering(coverage.dot_candidates(conn, capture), t0, t1),
                  covering(coverage.mask_candidates(conn, capture, person_id), t0, t1))


# --- the review data of the trial -------------------------------------------------------------------

@dataclass
class Trial:
    """The dot tracklets of one proposal pass on the trial, ready for a refit."""

    inputs: Inputs
    set_id: str
    proposal_set: str
    proposals: dict[tuple[str, int], Proposal]
    refitter: fit.Refitter
    rows: dict[str, placements.Row]


# The trial loaded last, with what its refitter has worked out, so that a refit after a decision only
# fits the slots whose labelled dots changed. Whoever uses it takes it out (:func:`load_trial`) and puts
# it back (:func:`keep_trial`): a refitter is for one thread at a time.
_kept: dict[tuple, Trial] = {}


def _trial_key(conn: sqlite3.Connection, inputs: Inputs, set_id: str, proposal_set: str, proposals: dict,
               states: dict, rows: list) -> tuple:
    """All that a loaded trial is built from and that can differ from one load to the next. The dots of a
    detection run, the states of a tracking run and a time map are written once, under ids of their own."""
    timing = conn.execute("SELECT sync_config_id FROM detection_runs WHERE id = ?", (inputs.dot_run,)).fetchone()[0]
    cameras = tuple((cam, s.fisheye, *(np.asarray(v).tobytes() for v in (s.K, s.K_orig, s.dist, s.R, s.t)))
                    for cam, s in sorted(states.items()))
    return (str(session_path(conn)), inputs.skeleton_id, inputs.dot_run, inputs.pose_run, timing, set_id, proposal_set,
            repr(proposals), repr(rows), cameras)


def keep_trial(conn: sqlite3.Connection, trial: Trial) -> None:
    """Keep *trial* for the next :func:`load_trial` of the same things; the caller stops using it."""
    key = _trial_key(conn, trial.inputs, trial.set_id, trial.proposal_set, trial.proposals, trial.refitter.states,
                     list(trial.rows.values()))
    _kept.clear()
    _kept[key] = trial


def load_trial(conn: sqlite3.Connection, inputs: Inputs, set_id: str, proposal_set: str) -> Trial:
    """The tracklets listed by *proposal_set* and a refitter starting from the rows of *set_id*."""
    proposals = {(p.camera_id, p.tracklet_id): p for p in load_proposals(conn, inputs.dot_run, proposal_set)
                 if p.subject_id in (None, inputs.person_id)}
    states = load_camera_states(conn, inputs.capture_id)
    _, rows = placements.load_set(conn, set_id)
    kept = _kept.pop(_trial_key(conn, inputs, set_id, proposal_set, proposals, states,
                                list({r.marker_name: r for r in rows}.values())), None)
    if kept is not None:
        return replace(kept, inputs=inputs)
    clock = RunClock(conn, inputs.dot_run)
    tracklets = {}
    for cam in sorted({c for c, _ in proposals}):
        mine = {tid: p for (c, tid), p in proposals.items() if c == cam}
        found = collect_tracklets(conn, inputs.dot_run, clock.svid_by_cam[cam],
                                  min(p.first_frame for p in mine.values()), max(p.last_frame for p in mine.values()))
        tracklets.update({(cam, tid): (p, found.get(tid, {})) for tid, p in mine.items()})
    slots, saved, locked = fit.read_rows(rows)
    # a slot the window fit found no dots for has no row; a decision places it from the catalog prior
    slots = {**module_slots(conn, inputs.skeleton_id), **slots}
    pose = BodyPose(conn, inputs.pose_run)
    refitter = fit.Refitter(clock, states, pose, tracklets, slots, saved,
                            fit.catalog_priors(pose, slots), locked=locked,
                            max_cost=fit.max_cost_of(proposals.values()))
    return Trial(inputs, set_id, proposal_set, proposals, refitter, {r.marker_name: r for r in rows})


def labels(trial: Trial, edits: list[Edit]) -> tuple[dict[tuple[str, int], list[Edit]], dict[str, int]]:
    """The labels of the trial by (camera, tracklet) and their counts by origin (``human``, ``sure``).

    A tracklet with any human edit keeps those edits as they are; an undecided one with a sure proposal
    gets that proposal as a decision.
    """
    out: dict[tuple[str, int], list[Edit]] = defaultdict(list)
    for e in edits:
        out[e.camera_id, e.tracklet_id].append(e)
    human = len(out)
    sure = 0
    for key, p in trial.proposals.items():
        if key not in out and p.slot is not None and p.confidence == SURE and p.slot in trial.refitter.slots:
            out[key] = [Edit(*key, "assign", p.slot, p.first_frame, p.last_frame, method="one")]
            sure += 1
    return dict(out), {"human": human, "sure": sure}


# --- scores ---------------------------------------------------------------------------------------

def fold_ranges(t0: float, t1: float, folds: int = FOLDS, block_s: float | None = BLOCK_S) -> list[list[Range]]:
    """The time blocks of each fold as score ranges: blocks of *block_s* dealt round-robin to the folds.

    Short interleaved blocks are optimistic: the poses just before and after a block are in the learning
    data. On a 53 s trial with frozen truth over 10 s, 5 folds of 1, 2, 5 and 10 s blocks scored 12.4, 12.7,
    13.6 and 14.7 px, and the truth stretch held out whole scored 16.2 px. The default is therefore one
    contiguous block per fold, which is what a take the calibration has not seen looks like.
    """
    out: list[list[Range]] = [[] for _ in range(folds)]
    if block_s is None:
        block_s = (t1 - t0) / folds
    edges = t0 + block_s * np.arange(int(np.ceil((t1 - t0) / block_s - 1e-9)))
    for i, a in enumerate(edges):
        out[i % folds].append(Range("", f"fold {i % folds + 1}", float(a), float(min(a + block_s, t1)), "score"))
    return out


@dataclass
class Scored:
    """One labelled tracklet stretch scored against a fit."""

    key: tuple[str, int]
    slot: str
    px: float                     # median distance from the slot's predicted place, pixels
    nearest: bool                 # its slot is the nearest one


def score_units(refitter: fit.Refitter, placed: dict[str, fit.Placed], units: list[tuple[tuple[str, int], int, int, str]],
                inside: list[Range] | None = None) -> list[Scored]:
    """Score labelled stretches (key, first, last, slot) against *placed*; only their frames in *inside*."""
    table = refitter._predictor()
    table.place({n: p.placement for n, p in placed.items()})
    index = {n: i for i, n in enumerate(refitter.names)}
    svids = refitter.clock.svid_by_cam
    out = []
    for key, first, last, slot in units:
        if slot not in index:
            continue
        chosen = [f for f in refitter.tracklets[key][1] if first <= f <= last]
        if inside is not None:
            chosen = [f for f, held in zip(chosen, refitter._in(inside, key, chosen)) if held]
        frames = {f: refitter.tracklets[key][1][f] for f in chosen}
        if len(frames) < MIN_SCORED_FRAMES:
            continue
        s = score_tracklets({key[1]: frames}, key[0], svids[key[0]], table, refitter.sync)[0]
        px = float(s.cost[index[slot]])
        if np.isfinite(px):
            out.append(Scored(key, slot, px, int(np.argmin(s.cost)) == index[slot]))
    return out


def labelled_units(refitter: fit.Refitter, labelled: dict) -> list[tuple[tuple[str, int], int, int, str]]:
    """(key, first, last, slot) of every labelled stretch on a slot of the refit."""
    units = refitter._decided(labelled, [])[0]
    return [(key, u.first, u.last, u.slot) for key, found in units.items() for u in found]


def _summary(scored: list[Scored]) -> dict:
    px = [s.px for s in scored]
    return {"tracklets": len(scored), "px": float(np.median(px)) if px else None,
            "nearest": float(np.mean([s.nearest for s in scored])) if scored else None}


def _spread(values: list[float | None]) -> dict:
    v = np.array([x for x in values if x is not None], float)
    if not len(v):
        return {"median": None, "p10": None, "p90": None, "n": 0}
    return {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "n": int(len(v))}


def fold_scores(trial: Trial, labelled: dict, *, folds: int = FOLDS, block_s: float | None = BLOCK_S,
                cancelled=None) -> dict:
    """Cross-validated scores: overall and per slot, the median and p10-p90 over folds of the fold scores.

    Returns ``{"folds": [per fold summary], "overall": {"px": spread, "nearest": spread}, "slots": {slot:
    {"px": spread, "nearest": spread, "tracklets": n}}}``.
    """
    r, inputs = trial.refitter, trial.inputs
    units = labelled_units(r, labelled)
    per_fold, per_slot = [], defaultdict(lambda: {"px": [], "nearest": [], "tracklets": 0})
    for k, blocks in enumerate(fold_ranges(inputs.t0, inputs.t1, folds, block_s)):
        if cancelled is not None and cancelled():
            raise fit_cancelled()
        placed = r.fit(labelled, blocks)[0]
        scored = score_units(r, placed, units, blocks)
        per_fold.append({"fold": k + 1, **_summary(scored)})
        by_slot = defaultdict(list)
        for s in scored:
            by_slot[s.slot].append(s)
        for slot, mine in by_slot.items():
            per_slot[slot]["tracklets"] += len(mine)
            if len(mine) >= MIN_FOLD_TRACKLETS:
                summary = _summary(mine)
                per_slot[slot]["px"].append(summary["px"])
                per_slot[slot]["nearest"].append(summary["nearest"])
    return {"folds": per_fold,
            "overall": {"px": _spread([f["px"] for f in per_fold]), "nearest": _spread([f["nearest"] for f in per_fold])},
            "slots": {slot: {"px": _spread(v["px"]), "nearest": _spread(v["nearest"]), "tracklets": v["tracklets"]}
                      for slot, v in per_slot.items()}}


def held_out_score(trial: Trial, labelled: dict, span: tuple[float, float],
                   truth_units: list[tuple[tuple[str, int], int, int, str]]) -> dict:
    """Fit without the labels in *span*, then score *truth_units* (key, first, last, slot) inside it."""
    blocks = [Range("", "held out", span[0], span[1], "score")]
    placed = trial.refitter.fit(labelled, blocks)[0]
    return _summary(score_units(trial.refitter, placed, truth_units, blocks))


def fit_cancelled() -> Exception:
    from posetrak.markers.calibrate import Cancelled

    return Cancelled()


# --- the unsure slots -----------------------------------------------------------------------------

def unsure_slots(trial: Trial, result: fit.Result, scores: dict, labelled: dict) -> dict[str, list[str]]:
    """Slot -> the reasons it is not sure (keys of :data:`REASONS`); slots without a reason are left out."""
    out: dict[str, list[str]] = defaultdict(list)
    window = trial.rows
    for name, row in window.items():
        if row.review == "rejected":
            continue
        if row.runner_up is not None and row.runner_up_margin is not None and row.runner_up_margin < TWO_SLOTS_MARGIN:
            out[name].append("two_slots")
    labelled_by_slot = defaultdict(set)
    for key, _, _, slot in labelled_units(trial.refitter, labelled):
        labelled_by_slot[slot].add(key)
    for name in trial.refitter.names:
        placed = result.placements.get(name)
        if placed is None:
            out[name].append("few_decisions" if name in labelled_by_slot else "no_dots")
        elif placed.method in ("median", "rays") and placed.cameras < 2:
            out[name].append("one_camera")
        elif placed.method == "saved" and placed.tracklets == 0 and (
                name not in window or window[name].source == "nominal"):
            out[name].append("no_dots")
    flagged = defaultdict(set)
    for f in result.flags:
        flagged[f.slot].add((f.camera_id, f.tracklet_id))
    for slot, keys in flagged.items():
        if len(keys) >= max(1, FLAGGED_SHARE * len(labelled_by_slot.get(slot, ()))):
            out[slot].append("neighbours")
    overall = scores["overall"]["px"]["median"]
    if overall is not None:
        for slot, s in scores["slots"].items():
            px = s["px"]["median"]
            if px is not None and px > OUT_OF_LINE * overall and px - overall > OUT_OF_LINE_PX:
                out[slot].append("out_of_line")
    return {k: list(dict.fromkeys(v)) for k, v in out.items()}


# --- functional joint centres ---------------------------------------------------------------------

def joint_centres(conn: sqlite3.Connection, trial: Trial, labelled: dict) -> dict:
    """The functional shoulder and hip centres (:mod:`posetrak.subject.joint_centres`) beside the body result's
    widths: joint -> ``{"width_mm", "fold_widths_mm", "sides", "reliable", "why", "body_mm"}``."""
    from dataclasses import asdict

    from posetrak.subject.joint_centres import fit_joint

    feeding = trial.refitter._decided(labelled, [])[2]
    body = conn.execute("SELECT metrics_json FROM subject_calibrations WHERE id = ?", (trial.inputs.body_id,)).fetchone()
    dims = {d["dimension"]: d.get("length_mm") for d in json.loads(body[0]).get("dimensions") or []}
    folds = fold_ranges(trial.inputs.t0, trial.inputs.t1)
    out = {}
    for joint, dimension in (("shoulder", "shoulder_width"), ("hip", "hip_width")):
        found = asdict(fit_joint(trial.refitter, feeding, joint, folds))
        out[joint] = {**found, "body_mm": dims.get(dimension)}
    return out


# --- the whole pass -------------------------------------------------------------------------------

@dataclass
class MarkerFit:
    calibration_id: str
    set_id: str                   # the refitted placement set
    skeleton_id: str | None       # its composed skeleton
    metrics: dict
    seconds: float
    timings: dict = field(default_factory=dict)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def marker_modules(conn: sqlite3.Connection, skeleton_id: str) -> list:
    """The catalog marker modules fitted on the skeleton."""
    from posetrak.markers.catalog import catalog_dir, load_marker_module

    return [load_marker_module((catalog_dir() / f"{m}.marker-module.yaml").read_text(encoding="utf-8"))
            for m in coverage.fitting_modules(conn, skeleton_id)]


def module_slots(conn: sqlite3.Connection, skeleton_id: str) -> dict[str, str]:
    """Slot -> bone of every slot of the marker modules fitted on the skeleton."""
    return {s.name: s.parent_joint for m in marker_modules(conn, skeleton_id) for s in m.slots}


def window_fit(conn: sqlite3.Connection, inputs: Inputs, *, progress=None, cancelled=None) -> tuple[str, str]:
    """Run the window fit over the trial and propose its slots: (placement set, proposal set)."""
    from posetrak.markers.calibrate import calibrate_set, default_workers
    from posetrak.markers.proposals import propose_from_set

    modules = marker_modules(conn, inputs.skeleton_id)
    set_id, _ = calibrate_set(conn, inputs.person_id, inputs.dot_run, inputs.pose_run, inputs.t0, inputs.t1,
                              modules, seg_run=inputs.seg_run, name=f"{inputs.person_name} markers, window fit",
                              progress=progress, cancelled=cancelled)
    proposal_set, _ = propose_from_set(conn, set_id, inputs.dot_run, inputs.pose_run, inputs.t0, inputs.t1,
                                       seg_run=inputs.seg_run, workers=default_workers())
    return set_id, proposal_set


def previous_window_fit(conn: sqlite3.Connection, inputs: Inputs) -> tuple[str, str] | None:
    """(placement set, proposal set) of the window fit behind the newest markers result made on the same
    calibration pose and dot run, so that a refit after a decision does not run it again."""
    row = latest_results(conn, inputs.trial_id, inputs.person_id).get("markers")
    if row is None:
        return None
    method = json.loads(row["method_json"])
    if method.get("pose_run_id") != inputs.pose_run or row["dot_detection_run_id"] != inputs.dot_run:
        return None
    return method["window_set_id"], method["window_proposal_set"]


def guarded_rows(conn: sqlite3.Connection, trial: Trial, result: fit.Result,
                 decided: frozenset = frozenset()) -> tuple[list[placements.Row], dict]:
    """The rows of the refitted set: the refit's rows (:func:`posetrak.markers.fit.rows_after`) with the
    catalog's marker types, each slot :func:`check_placements` flags (other than for review only,
    :data:`posetrak.markers.calibrate.REVIEW_ONLY`) kept at its catalog place, and every
    catalog slot without a row added at its catalog place.

    A slot the window fit did not place (its row is at the catalog place) learns from the sure proposals
    made at that place. Where those give it no moment seen by two cameras (a ``rays`` fit) and no human
    decision names it, it is flagged ``seen_little``: a few stray dots near the catalog place of a marker
    that is not worn fit that way, and so does a worn one the window fit lost, which one decision in the
    dot view brings back. A slot a human decision names keeps its fitted place for any reason; its reasons
    are still returned.

    Args:
        conn: The session.
        trial: The loaded trial.
        result: The refit of the trial.
        decided: The slots a human decision assigns dots to.

    Returns:
        The rows, and slot -> reasons (keys of :data:`REASONS`) for the slots flagged: put at their catalog
        place unless decided or flagged only for review.
    """
    catalog = {s.name: s for m in marker_modules(conn, trial.inputs.skeleton_id) for s in m.slots}
    rows = [r if r.marker_type is not None or r.marker_name not in catalog
            else replace(r, marker_type=catalog[r.marker_name].marker_type)
            for r in fit.rows_after(result, trial.rows, trial.refitter.names)]
    ctx = rest_context(trial.refitter.pose)
    flagged = check_placements(ctx, rows, catalog)
    for name, placed in result.placements.items():
        window = trial.rows.get(name)
        if placed.method == "rays" and (window is None or window.source == "nominal") and name not in decided:
            flagged.setdefault(name, []).append("seen_little")
    rows = keep_at_prior(ctx, rows, {n: v for n, v in flagged.items() if n not in decided}, catalog)
    listed = {r.marker_name for r in rows}
    unseen = [s for name, s in catalog.items()
              if name not in listed and s.along is not None and s.parent_joint in ctx.rest_bones]
    return rows + [prior_row(ctx, s) for s in unseen], flagged


@reused_timings()
def fit_markers(conn: sqlite3.Connection, registry: sqlite3.Connection, inputs: Inputs, *, again: bool = False,
                progress=None, cancelled=None) -> MarkerFit:
    """Fit, refit, score and store one markers result (not accepted).

    The window fit runs only when there is no earlier result on the same pose and dot run, or with *again*;
    otherwise the refit and scores are redone from it with the decisions as they are now. *progress* is
    called with a sentence on each stage.
    """
    from posetrak.subject.measure import copy_skeleton_chain

    def say(text: str) -> None:
        if progress is not None:
            progress(text)

    if (why := inputs.missing()) is not None:
        raise ValueError(why)
    started, timings = time.perf_counter(), {}
    previous = None if again else previous_window_fit(conn, inputs)
    if previous is None:
        say("Finding the markers on the calibration pose")
        window_set, window_proposals = window_fit(conn, inputs, cancelled=cancelled)
        timings["window_fit_s"] = round(time.perf_counter() - started, 1)
    else:
        window_set, window_proposals = previous
    say("Refitting the slots")
    mark = time.perf_counter()
    trial = load_trial(conn, inputs, window_set, window_proposals)
    edits = load_edits(conn, inputs.trial_id, inputs.dot_run)
    labelled, counts = labels(trial, edits)
    result = trial.refitter.run(labelled)
    rows, flagged = guarded_rows(conn, trial, result, frozenset(e.slot for e in edits if e.kind == "assign"))
    set_id = placements.write_set(
        conn, inputs.person_id, "refit", placements.load_set(conn, window_set)[0].base_skeleton_id, rows,
        name=f"{inputs.person_name} markers", note="refit on the calibration pose from the trial's decisions and "
        "sure proposals", parent_id=window_set, pose_run_id=inputs.pose_run, detection_run_id=inputs.dot_run,
        time_range=(inputs.t0, inputs.t1), fit_inputs=result.inputs)
    shown = [replace(result.proposals.get(key, p), placement_set_id=set_id) for key, p in trial.proposals.items()]
    proposal_set = save_proposals(conn, inputs.dot_run, inputs.pose_run, shown, subject_id=inputs.person_id)
    timings["refit_s"] = round(time.perf_counter() - mark, 1)
    say("Scoring by cross-validation")
    mark = time.perf_counter()
    scores = fold_scores(trial, labelled, cancelled=cancelled)
    timings["folds_s"] = round(time.perf_counter() - mark, 1)
    unsure = unsure_slots(trial, result, scores, labelled)
    for name, reasons in flagged.items():
        unsure[name] = list(dict.fromkeys([*unsure.get(name, []), *reasons]))
    mark = time.perf_counter()
    centres = joint_centres(conn, trial, labelled)
    timings["joint_centres_s"] = round(time.perf_counter() - mark, 1)
    keep_trial(conn, trial)
    head = placements.load_set(conn, set_id)[0]
    if head.skeleton_id is not None:
        copy_skeleton_chain(conn, registry, head.skeleton_id)
        registry.commit()
    slots = []
    for row in rows:
        placed = result.placements.get(row.marker_name)
        s = scores["slots"].get(row.marker_name, {})
        slots.append({"slot": row.marker_name, "bone": row.parent_joint,
                      "method": "prior" if row.source == "nominal" else None if placed is None else placed.method,
                      "cameras": None if placed is None else placed.cameras,
                      "tracklets": None if placed is None else placed.tracklets,
                      "px": s.get("px"), "nearest": s.get("nearest"), "scored": s.get("tracklets", 0),
                      "unsure": unsure.get(row.marker_name, [])})
    bones = module_slots(conn, inputs.skeleton_id)
    for name in bones.keys() - {s["slot"] for s in slots} - unsure.keys():
        unsure[name] = ["no_dots"]
    listed = {s["slot"] for s in slots}
    slots += [{"slot": name, "bone": bones.get(name), "method": None, "cameras": None,
               "tracklets": None, "px": None, "nearest": None, "scored": 0, "unsure": reasons}
              for name, reasons in sorted(unsure.items()) if name not in listed]
    metrics = {"overall": scores["overall"], "folds": scores["folds"], "slots": slots,
               "unsure": {k: v for k, v in unsure.items()}, "labels": counts, "flags": len(result.flags),
               "timings": timings, "joint_centres": centres}
    method = {"pose_run_id": inputs.pose_run, "window_set_id": window_set, "window_proposal_set": window_proposals,
              "proposal_set": proposal_set, "seg_run_id": inputs.seg_run, "trial_range_s": [inputs.t0, inputs.t1],
              "folds": FOLDS, "block_s": BLOCK_S, "sure": SURE, "fit": "staged: window fit, then each slot by "
              "itself from the labels (median of triangulated dots, else rays), outliers dropped"}
    cid = add_result(conn, inputs.person_id, inputs.trial_id, "markers", method=method, metrics=metrics,
                     parent_id=inputs.body_id, dot_detection_run_id=inputs.dot_run, placement_set_id=set_id,
                     skeleton_id=head.skeleton_id)
    return MarkerFit(cid, set_id, head.skeleton_id, metrics, time.perf_counter() - started, timings)


def accept(conn: sqlite3.Connection, calibration_id: str) -> None:
    """Mark a markers result accepted."""
    with conn:
        conn.execute("UPDATE subject_calibrations SET accepted_at = ? WHERE id = ? AND kind = 'markers'",
                     (_now(), calibration_id))


def decisions_stamp(conn: sqlite3.Connection, trial_id: str, dot_run: str | None) -> tuple:
    """Changes whenever a decision on the trial's dots is added or removed."""
    if dot_run is None:
        return ()
    return tuple(conn.execute("SELECT COUNT(*), MAX(rowid), MAX(created_at) FROM dot_assignment_edits "
                              "WHERE trial_id = ? AND detection_run_id = ?", (trial_id, dot_run)).fetchone())


def session_path(conn: sqlite3.Connection) -> Path:
    return Path(conn.execute("PRAGMA database_list").fetchone()[2])


def calibration_proposal_sets(conn: sqlite3.Connection, trial_id: str, dot_run: str) -> list[str]:
    """The proposal sets of the markers results on the trial with the dot run, newest first."""
    rows = conn.execute("SELECT method_json FROM subject_calibrations WHERE trial_id = ? AND kind = 'markers' "
                        "AND dot_detection_run_id = ? ORDER BY created_at DESC, rowid DESC", (trial_id, dot_run))
    return [s for (m,) in rows if (s := json.loads(m).get("proposal_set"))]
