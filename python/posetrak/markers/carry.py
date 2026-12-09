# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""carry.py — copy the decisions of a dot review to a new detection run of the same videos.

A new detection run has new tracklet ids, so decisions follow the dots: a candidate of the old run
and one of the new run are the same dot if they are in the same camera and video frame and within
:data:`MAX_PX` of each other, each candidate matched at most once.

What is carried is each *decision*: a stretch of one tracklet part that one assign, reject or other
edit decides (an edit overridden on all its frames decides nothing), or that one forbid edit covers.
Every decision gets exactly one result:

``lost``     fewer than half of its frames have a match in a tracklet of the new run; nothing is stored
``joined``   a new tracklet receives it and another label; each gets its frames, with a split between
``divided``  its frames lie on several new tracklets; each gets its part
``carried``  its frames lie on one new tracklet

An edit is stored for the first to the last matched frame, with ``method='carried'``. A split is added
around every stretch of a new tracklet that no carried decision covers and that is at least
:data:`MIN_NEW_FRAMES` long, so that it is reviewed as a part of its own; a shorter one stays with
the neighbouring part. Splits of the old review are carried where both their sides are on one new
tracklet.
"""
from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from app.pose.db_cache import decode_dot_candidates
from posetrak.db.sync_repository import resolve_config_id
from posetrak.markers.ranges import RunClock, add_range, load_ranges
from posetrak.markers.review import Edit, add_edit, load_edits, parts

MAX_PX = 3.0          # furthest apart, distorted pixels, two runs' candidates of one dot are
MIN_NEW_FRAMES = 5    # shorter undecided stretches of a new tracklet do not become parts of their own
RESULTS = ("carried", "joined", "divided", "lost")
LABELS = ("assign", "reject", "other")

Candidates = dict[int, list[tuple[float, float, int]]]     # {video_frame: [(x, y, tracklet id or -1)]}


@dataclass
class Decision:
    """One decision of the old run and what became of it."""

    edit: Edit                                    # the edit of the old run that decides these frames
    first_frame: int
    last_frame: int
    frames: int                                   # frames of the old tracklet in the stretch
    matched: dict[int, list[int]] = field(default_factory=dict)    # {new tracklet id: matched frames}
    untracked: int = 0                            # frames matching a new candidate that is on no tracklet
    result: str = ""

    @property
    def label(self) -> tuple[str, str | None]:
        return self.edit.kind, self.edit.slot

    @property
    def matched_frames(self) -> int:
        return sum(len(f) for f in self.matched.values())


@dataclass(frozen=True)
class Joined:
    """A new tracklet that received more than one label."""

    camera_id: str
    tracklet_id: int
    runs: tuple[tuple[int, int, str, str | None, int], ...]    # (first, last, kind, slot, old tracklet id)


@dataclass
class Plan:
    decisions: list[Decision]
    edits: list[Edit]                             # to be stored for the new run, splits included
    joined: list[Joined]
    splits: dict[str, int]                        # old splits: carried | apart | lost
    without_effect: int                           # old edits that decide no frame of their tracklet


def load_candidates(conn: sqlite3.Connection, detection_run_id: str, shot_video_id: str) -> Candidates:
    return {frame: [(float(c[0]), float(c[1]), int(c[8])) for c in decode_dot_candidates(bytes(blob))]
            for frame, blob in conn.execute(
                "SELECT video_frame, keypoints FROM detection_keypoints WHERE detection_run_id=?"
                " AND shot_video_id=? AND region_type='dots'", (detection_run_id, shot_video_id))}


def match_frame(old: list[tuple[int, float, float]], new: list[tuple[float, float, int]],
                max_px: float) -> dict[int, int]:
    """{old tracklet id: index into *new*} for (tracklet id, x, y) of one frame, nearest pairs first."""
    pairs = sorted((d, tid, i) for tid, x, y in old for i, (nx, ny, _) in enumerate(new)
                   if (d := ((x - nx) ** 2 + (y - ny) ** 2) ** 0.5) <= max_px)
    out: dict[int, int] = {}
    used: set[int] = set()
    for _, tid, i in pairs:
        if tid not in out and i not in used:
            out[tid] = i
            used.add(i)
    return out


def _decisions(frames: list[int], edits: list[Edit]) -> list[tuple[Edit, list[int]]]:
    """(edit, its frames) for each stretch of *frames* within a part that the edit decides or forbids on."""
    out = []
    for first, last in parts(frames[0], frames[-1], edits):
        inside = [f for f in frames if first <= f <= last]
        run: tuple[Edit, list[int]] | None = None
        for f in inside:
            winner = next((e for e in reversed(edits) if e.kind in LABELS and e.covers(f)), None)
            if winner is None:
                run = None
            elif run is not None and run[0] is winner:
                run[1].append(f)
            else:
                run = (winner, [f])
                out.append(run)
        for e in edits:
            if e.kind == "forbid" and (covered := [f for f in inside if e.covers(f)]):
                out.append((e, covered))
    return out


def plan_camera(camera_id: str, old: Candidates, new: Candidates, edits: dict[int, list[Edit]],
                max_px: float = MAX_PX, min_new_frames: int = MIN_NEW_FRAMES) -> Plan:
    """The plan for one camera. *edits* are the old run's edits of that camera by tracklet id, oldest first."""
    old_frames: dict[int, list[int]] = defaultdict(list)
    new_frames: dict[int, list[int]] = defaultdict(list)
    for frame in sorted(old):
        for _, _, tid in old[frame]:
            if tid in edits:
                old_frames[tid].append(frame)
    for frame in sorted(new):
        for _, _, tid in new[frame]:
            if tid >= 0:
                new_frames[tid].append(frame)
    on: dict[tuple[int, int], int] = {}            # (old tracklet, frame) -> new tracklet, -1: on none
    for frame in sorted(old):
        mine = [(tid, x, y) for x, y, tid in old[frame] if tid in edits]
        if mine:
            there = new.get(frame, [])
            for tid, i in match_frame(mine, there, max_px).items():
                on[tid, frame] = there[i][2]

    decisions: list[Decision] = []
    used: set[str] = set()
    for tid, own in edits.items():
        for edit, frames in (_decisions(old_frames[tid], own) if old_frames[tid] else []):
            d = Decision(edit, frames[0], frames[-1], len(frames))
            for f in frames:
                target = on.get((tid, f))
                if target == -1:
                    d.untracked += 1
                elif target is not None:
                    d.matched.setdefault(target, []).append(f)
            decisions.append(d)
            used.add(edit.id)
    without_effect = 0
    for tid, own in edits.items():
        for e in own:
            if e.kind != "split" and e.id not in used:
                if old_frames[tid]:
                    without_effect += 1
                else:                                  # the tracklet has no candidates at all
                    decisions.append(Decision(e, e.first_frame or 0, e.last_frame or 0, 0))
    for d in decisions:
        if not d.frames or 2 * d.matched_frames < d.frames:
            d.result = "lost"

    # the labels each new tracklet receives, as runs of consecutive frames of one decision
    received: dict[int, dict[int, Decision]] = defaultdict(dict)
    for d in decisions:
        if d.result != "lost" and d.edit.kind in LABELS:
            for target, frames in d.matched.items():
                received[target].update(dict.fromkeys(frames, d))
    mixed = {t for t, at in received.items() if len({d.label for d in at.values()}) > 1}
    for d in decisions:
        if d.result != "lost":
            d.result = ("joined" if d.edit.kind in LABELS and mixed.intersection(d.matched)
                        else "divided" if len(d.matched) > 1 else "carried")

    out: list[Edit] = []
    covered: dict[int, list[tuple[int, int]]] = defaultdict(list)
    cuts: dict[int, set[int]] = defaultdict(set)
    joined: list[Joined] = []

    def store(source: Edit, target: int, first: int, last: int) -> None:
        out.append(Edit(camera_id, target, source.kind, source.slot, first, last, method="carried",
                        subject_id=source.subject_id, carried_from_id=source.id))
        covered[target].append((first, last))

    for target, at in sorted(received.items()):
        runs: list[list] = []                      # [decision, first, last]
        for frame in sorted(at):
            if runs and runs[-1][0] is at[frame]:
                runs[-1][2] = frame
            else:
                runs.append([at[frame], frame, frame])
        for i, (d, first, last) in enumerate(runs):
            store(d.edit, target, first, last)
            if i and runs[i - 1][0].label != d.label:
                cuts[target].add(first)
        if target in mixed:
            joined.append(Joined(camera_id, target, tuple(
                (first, last, d.edit.kind, d.edit.slot, d.edit.tracklet_id) for d, first, last in runs)))
    for d in decisions:
        if d.result != "lost" and d.edit.kind == "forbid":
            for target, frames in sorted(d.matched.items()):
                store(d.edit, target, frames[0], frames[-1])

    splits = {"carried": 0, "apart": 0, "lost": 0}
    for tid, own in edits.items():
        for e in own:
            if e.kind != "split":
                continue
            before = next((on[tid, f] for f in reversed(old_frames[tid])
                           if f < e.first_frame and on.get((tid, f), -1) >= 0), None)
            at, after = next(((f, on[tid, f]) for f in old_frames[tid]
                              if f >= e.first_frame and on.get((tid, f), -1) >= 0), (None, None))
            if before is None or after is None:
                splits["lost"] += 1
            elif before != after:
                splits["apart"] += 1
            else:
                splits["carried"] += 1
                cuts[after].add(at)

    for target, spans in covered.items():
        first, last = new_frames[target][0], new_frames[target][-1]
        free = first
        for a, b in sorted(spans) + [(last + 1, last + 1)]:
            if a - free >= min_new_frames:          # an undecided stretch [free, a - 1]
                cuts[target].update(c for c in (free, a) if first < c <= last)
            free = max(free, b + 1)
    for target, frames in sorted(cuts.items()):
        out += [Edit(camera_id, target, "split", None, f) for f in sorted(frames) if f > new_frames[target][0]]
    return Plan(decisions, out, joined, splits, without_effect)


def run_files(conn: sqlite3.Connection, run_id: str) -> dict[str, tuple]:
    """What each camera of a run reads, as a key that is equal exactly when frame numbers of the two runs mean the
    same frames: on a time map the verified source hash and decode of the camera's file (its frame numbers are
    positions in that file's frame list, whatever the timing), on manual sync points the video itself."""
    from posetrak.calibration.session_cameras import load_run_timing
    from posetrak.sync.policy_frames import PolicyFrames

    timing, svid_by_cam = load_run_timing(conn, run_id)
    if not isinstance(timing, PolicyFrames):
        return {cam: ("index", svid) for cam, svid in svid_by_cam.items()}
    return {v.camera_id: ("native", v.ledger.source_sha256, v.ledger.decoder, v.ledger.transform_id,
                          len(v.ledger.frames)) for v in timing.policy.configuration.videos}


def same_files(conn: sqlite3.Connection, a: str, b: str) -> bool:
    """Whether two runs of one capture number the frames of their cameras alike: every camera they share reads the
    same file the same way. The timing a run was made on does not matter, only how frames are numbered."""
    rows = [conn.execute("SELECT shot_id, sync_config_id FROM detection_runs WHERE id=?", (r,)).fetchone()
            for r in (a, b)]
    if rows[0][0] != rows[1][0]:
        return False
    if resolve_config_id(conn, rows[0][1]) == resolve_config_id(conn, rows[1][1]):
        return True
    old, new = run_files(conn, a), run_files(conn, b)
    return bool(set(old) & set(new)) and all(old[c] == new[c] for c in set(old) & set(new))


def plan_carry(conn: sqlite3.Connection, trial_id: str, from_run: str, to_run: str,
               max_px: float = MAX_PX) -> tuple[Plan, RunClock]:
    """What carrying the trial's decisions from *from_run* to *to_run* would store, and the clock of
    the old run. *conn* must return rows by name.

    Raises
    ------
    ValueError
        If the runs are not two dot runs of one capture reading the same video files, or the trial already has
        decisions on *to_run*.
    """
    if from_run == to_run:
        raise ValueError("--from-run and --to-run are the same run")
    status = conn.execute("SELECT status FROM detection_runs WHERE id=?", (to_run,)).fetchone()[0]
    if not same_files(conn, from_run, to_run):
        raise ValueError("the two runs are not of the same capture and the same video files")
    if status != "complete":
        raise ValueError(f"the new run's status is '{status}', not 'complete'")
    if load_edits(conn, trial_id, to_run):
        raise ValueError("the trial already has decisions on the new run; they are not added to")
    old_clock, new_clock = RunClock(conn, from_run), RunClock(conn, to_run)
    edits: dict[str, dict[int, list[Edit]]] = {}
    for e in load_edits(conn, trial_id, from_run):
        edits.setdefault(e.camera_id, {}).setdefault(e.tracklet_id, []).append(e)
    total = Plan([], [], [], {"carried": 0, "apart": 0, "lost": 0}, 0)
    for cam, own in sorted(edits.items(), key=lambda c: old_clock.labels.get(c[0], c[0])):
        svid = old_clock.svid_by_cam[cam]
        new = (load_candidates(conn, to_run, new_clock.svid_by_cam[cam]) if cam in new_clock.svid_by_cam else {})
        plan = plan_camera(cam, load_candidates(conn, from_run, svid), new, own, max_px)
        total.decisions += plan.decisions
        total.edits += plan.edits
        total.joined += plan.joined
        total.without_effect += plan.without_effect
        for k, n in plan.splits.items():
            total.splits[k] += n
    return total, old_clock


def store_carry(conn: sqlite3.Connection, trial_id: str, from_run: str, to_run: str, plan: Plan) -> list[str]:
    """Store the plan's edits on *to_run* and copy the ranges of the trial, unpinned; ranges are left
    alone if *to_run* has some already. Returns the names of the ranges copied. On another timing a range
    keeps its frames: its seconds are converted through the first camera both runs have."""
    for e in plan.edits:
        add_edit(conn, trial_id, to_run, e)
    if load_ranges(conn, trial_id, to_run):
        return []
    ranges = load_ranges(conn, trial_id, from_run)
    convert = _range_converter(conn, from_run, to_run) if ranges else (lambda t: t)
    for r in ranges:
        add_range(conn, trial_id, to_run, r.name, convert(r.time_start_s), convert(r.time_end_s), r.role)
    return [r.name for r in ranges]


def _range_converter(conn: sqlite3.Connection, from_run: str, to_run: str):
    """Seconds of the old run's timing to seconds of the new run's, by the frame of one shared camera."""
    sync = [conn.execute("SELECT sync_config_id FROM detection_runs WHERE id=?", (r,)).fetchone()[0]
            for r in (from_run, to_run)]
    if resolve_config_id(conn, sync[0]) == resolve_config_id(conn, sync[1]):
        return lambda t: t
    old, new = RunClock(conn, from_run), RunClock(conn, to_run)
    cam = min(set(old.svid_by_cam) & set(new.svid_by_cam))
    return lambda t: new.time_of(cam, old.frame_at(cam, t))


def summarise(plan: Plan, clock: RunClock) -> tuple[list[dict], list[dict], list[dict]]:
    """What a plan does, for a person to read: the decisions per camera and result with a row for all
    cameras, the decisions that are lost, and the new tracklets that received several labels."""
    label = lambda cam: clock.labels.get(cam, cam)
    counts = Counter((label(d.edit.camera_id), d.result) for d in plan.decisions)
    rows = [{"camera": c, **{r: counts[c, r] for r in RESULTS}} for c in sorted({c for c, _ in counts})]
    rows.append({"camera": "all", **{r: sum(row[r] for row in rows) for r in RESULTS}})
    lost = [{"camera": label(d.edit.camera_id), "tracklet": d.edit.tracklet_id,
             "start": round(clock.time_of(d.edit.camera_id, d.first_frame), 2),
             "end": round(clock.time_of(d.edit.camera_id, d.last_frame + 1), 2),
             "decision": d.edit.slot if d.edit.kind == "assign" else " ".join(filter(None, (d.edit.kind, d.edit.slot))),
             "frames": d.frames, "matched": d.matched_frames, "untracked": d.untracked}
            for d in plan.decisions if d.result == "lost"]
    joined = [{"camera": label(j.camera_id), "new tracklet": j.tracklet_id,
               "start": round(clock.time_of(j.camera_id, j.runs[0][0]), 2),
               "labels": ", ".join(f"{slot or kind} {a}-{b} (#{old})" for a, b, kind, slot, old in j.runs)}
              for j in plan.joined]
    return rows, lost, joined


# ---------------------------------------------------------------------------------------------------------
# The preview a person sees before keeping a review
# ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckRow:
    """A carried decision to look at again: where it is on the new run."""

    kind: str                  # "merged": a new tracklet received it and another label; "split": it lies on several
    camera_id: str
    camera: str                # the camera's label
    tracklet_id: int           # the new tracklet that holds its first matched frame
    frame: int                 # that frame, in the camera's video
    time_s: float


@dataclass(frozen=True)
class CarryPreview:
    """What carrying would do, by decision. The five counts add up to the decisions of the earlier run:
    ``kept + merged + split`` are the plan's carried, joined and divided, ``outside + no_dot`` its lost."""

    kept: int                  # on one new tracklet, nothing to look at
    merged: int
    split: int
    outside: int               # not carried: at least half of the decision is outside the new run's time range
    no_dot: int                # not carried: inside the range, but the new run has no dot where it was
    checks: tuple[CheckRow, ...]

    @property
    def total(self) -> int:
        return self.kept + self.merged + self.split + self.outside + self.no_dot


def _inside_share(first: float, last: float, start: float, end: float) -> float:
    """The share of the span [first, last] that lies in [start, end]; a span of no length is in or out."""
    if last <= first:
        return float(start <= first <= end)
    return max(0.0, min(last, end) - max(first, start)) / (last - first)


def preview(plan: Plan, clock: RunClock, new_range: tuple[float, float], new_clock: RunClock | None = None) -> CarryPreview:
    """The counts of a plan, with the lost decisions told apart by where they are in the new run's range. The
    range is turned into frames of each camera on the new run's clock (*new_clock*, default *clock*) and compared
    with the decision's frames, so the two runs may be on different timings."""
    new_clock = new_clock or clock
    counts: Counter[str] = Counter()
    checks: list[CheckRow] = []
    bounds: dict[str, tuple[int, int]] = {}
    for d in plan.decisions:
        cam = d.edit.camera_id
        if d.result == "lost":
            if cam not in bounds:
                bounds[cam] = tuple(new_clock.frame_at(cam, t) for t in new_range)
            inside = _inside_share(d.first_frame, d.last_frame + 1, *bounds[cam])
            counts["outside" if inside < 0.5 else "no_dot"] += 1
            continue
        if d.result == "carried":
            counts["kept"] += 1
            continue
        kind = "merged" if d.result == "joined" else "split"
        counts[kind] += 1
        frame, target = min((min(frames), target) for target, frames in d.matched.items())
        checks.append(CheckRow(kind, cam, clock.labels.get(cam, cam), target, frame, new_clock.time_of(cam, frame)))
    return CarryPreview(counts["kept"], counts["merged"], counts["split"], counts["outside"], counts["no_dot"],
                        tuple(sorted(checks, key=lambda c: (c.time_s, c.camera))))


def carry_review(conn: sqlite3.Connection, trial_id: str, from_run: str, to_run: str,
                 store: bool = False) -> CarryPreview:
    """The preview of carrying the trial's decisions from *from_run* to *to_run*; with *store*, also store them
    exactly as ``markers carry`` does. *conn* must return rows by name; errors are those of :func:`plan_carry`."""
    plan, clock = plan_carry(conn, trial_id, from_run, to_run)
    new_range = tuple(conn.execute("SELECT time_start_s, time_end_s FROM detection_runs WHERE id=?",
                                   (to_run,)).fetchone())
    if store:
        store_carry(conn, trial_id, from_run, to_run, plan)
    return preview(plan, clock, new_range, RunClock(conn, to_run))


@dataclass(frozen=True)
class EarlierRun:
    run_id: str
    name: str
    decisions: int             # decisions of the trial on it that touch the new run's time range


def earlier_runs(conn: sqlite3.Connection, trial_id: str, new_run: str) -> list[EarlierRun]:
    """The dot runs the trial's decisions could be carried to *new_run* from (runs reading the same video files,
    whatever their timing), the one with most decisions inside the new run's range first. The range is taken in
    frames on the new run's clock. A decision of a whole tracklet counts as inside. *conn* must return rows by name."""
    shot, start, end = conn.execute(
        "SELECT shot_id, time_start_s, time_end_s FROM detection_runs WHERE id=?", (new_run,)).fetchone()
    clock = RunClock(conn, new_run)
    bounds = {cam: (clock.frame_at(cam, start), clock.frame_at(cam, end)) for cam in clock.svid_by_cam}
    out = []
    for run in conn.execute(
            "SELECT id, name FROM detection_runs WHERE shot_id=? AND id!=? AND id IN "
            "(SELECT detection_run_id FROM dot_assignment_edits WHERE trial_id=?)", (shot, new_run, trial_id)):
        if not same_files(conn, run["id"], new_run):
            continue
        n = sum(1 for e in load_edits(conn, trial_id, run["id"]) if e.kind != "split" and e.camera_id in bounds
                and (e.first_frame is None or bounds[e.camera_id][0] <= (e.last_frame if e.last_frame is not None
                                                                           else e.first_frame)
                     and e.first_frame <= bounds[e.camera_id][1]))
        if n:
            out.append(EarlierRun(run["id"], run["name"] or run["id"][:8], n))
    return sorted(out, key=lambda r: (-r.decisions, r.name))


def uncarried_review(conn: sqlite3.Connection, trial_id: str, new_run: str) -> str:
    """One line naming the trial's reviewed runs whose decisions cannot be carried to *new_run* because they read
    other video files (frame numbers mean other frames), or ``""``. *conn* must return rows by name."""
    shot = conn.execute("SELECT shot_id FROM detection_runs WHERE id=?", (new_run,)).fetchone()[0]
    names = [r["name"] or r["id"][:8] for r in conn.execute(
        "SELECT id, name FROM detection_runs WHERE shot_id=? AND id!=? AND id IN "
        "(SELECT detection_run_id FROM dot_assignment_edits WHERE trial_id=?) ORDER BY created_at",
        (shot, new_run, trial_id)) if not same_files(conn, r["id"], new_run)]
    if not names:
        return ""
    return (f"Reviewed decisions exist on {', '.join(names)}, but that run reads other video files than this one, "
            "so they cannot be carried.")
