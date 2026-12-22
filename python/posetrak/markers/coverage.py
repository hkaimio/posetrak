# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""What a calibration or a mask run can use: the runs of a subject, how much of a range each covers, and the choice.

A run covers a time where it has data: a dot run where at least two cameras have dot rows, a pose run where it
has a smoothed state that is not lost, a mask run over its stored range. A range is *usable* when every calibration
window (:func:`posetrak.markers.calibrate.windows`) lies inside the covered time. The run offered for a line is
the one covering most of the range, the newest on a tie.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from posetrak.db.run_names import CALIBRATION_POSE_VERSION

TOLERANCE_S = 0.1       # a window may overhang the covered time by this much (frame spacing, rounding)
DOT_GAP_S = 0.5         # dot rows further apart than this leave a gap in the coverage
POSE_GAP_S = 0.2        # states further apart than this leave a gap

Spans = list[tuple[float, float]]


@dataclass
class Candidate:
    """A run a line of the tool can use."""

    id: str
    name: str
    created: str                      # ISO time the run was made, for the date and the tie-break
    spans: Spans                      # where it has data
    sync_id: str | None = None        # resolved timing of the run; None where it has none of its own
    extra: dict = field(default_factory=dict)


def merge(spans: Spans, gap: float = 0.0) -> Spans:
    """Sorted spans with those closer than *gap* joined."""
    out: Spans = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def share(spans: Spans, t0: float, t1: float) -> float:
    """The part of [t0, t1] the spans cover, 0-1."""
    if t1 <= t0:
        return 0.0
    return sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in merge(spans)) / (t1 - t0)


def covers(spans: Spans, t0: float, t1: float, window_s: float = 6.0, stride_s: float = 3.0) -> bool:
    """Whether every calibration window of [t0, t1] lies in the covered time."""
    from posetrak.markers.calibrate import windows

    merged = merge(spans, TOLERANCE_S)
    return all(any(a - TOLERANCE_S <= w0 and w1 <= b + TOLERANCE_S for a, b in merged)
               for w0, w1 in windows(t0, t1, window_s, stride_s))


def covered_part(spans: Spans, t0: float, t1: float, minimum_s: float = 6.0) -> tuple[float, float] | None:
    """The longest covered stretch inside [t0, t1], None when none is as long as one window."""
    best = None
    for a, b in merge(spans, TOLERANCE_S):
        a, b = max(a, t0), min(b, t1)
        if b - a >= minimum_s - 1e-9 and (best is None or b - a > best[1] - best[0]):
            best = (a, b)
    return best


def choose(candidates: list[Candidate], t0: float, t1: float) -> list[Candidate]:
    """The candidates, the one to use first: most of the range covered, then the newest. A calibration pose
    comes first only where no other candidate covers any of the range."""
    def rank(c: Candidate):
        covered = share(c.spans, t0, t1)
        return covered > 0 and not c.extra.get("calibration_pose"), covered, c.created

    return sorted(candidates, key=rank, reverse=True)


# --- what each kind of run covers -------------------------------------------------------------

def dot_spans(conn: sqlite3.Connection, run_id: str, minimum_cameras: int = 2) -> Spans:
    """Where at least *minimum_cameras* cameras (all of them, if the run has fewer) have dot rows.

    The time of a frame is worked out from the run's own range, not from its time map (parsing a time map takes
    seconds): a camera's first row is at the run's start and later rows follow at the camera's frame rate. That is
    within a frame of the map for a camera that keeps its rate, much less than :data:`TOLERANCE_S`.
    """
    run = conn.execute("SELECT time_start_s FROM detection_runs WHERE id=?", (run_id,)).fetchone()
    if run is None or run[0] is None:
        return []
    per_camera: list[Spans] = []
    for (video,) in conn.execute("SELECT DISTINCT shot_video_id FROM detection_keypoints WHERE detection_run_id=?"
                                 " AND region_type='dots'", (run_id,)).fetchall():
        fps = conn.execute("SELECT actual_fps FROM capture_videos WHERE id=?", (video,)).fetchone()
        fps = fps[0] if fps and fps[0] else 30.0
        limit = max(1, round(fps * DOT_GAP_S))
        # the first and last row of every stretch of rows no further apart than the limit
        edges = conn.execute(
            "SELECT video_frame, gap_before, gap_after FROM ("
            " SELECT video_frame, video_frame - LAG(video_frame) OVER w AS gap_before,"
            " LEAD(video_frame) OVER w - video_frame AS gap_after FROM detection_keypoints"
            " WHERE detection_run_id=? AND shot_video_id=? AND region_type='dots' WINDOW w AS (ORDER BY video_frame))"
            " WHERE gap_before IS NULL OR gap_before > ? OR gap_after IS NULL OR gap_after > ? ORDER BY video_frame",
            (run_id, video, limit, limit)).fetchall()
        if not edges:
            continue
        first = edges[0][0]
        spans: Spans = []
        begin = None
        for frame, before, after in edges:
            if before is None or before > limit:
                begin = frame
            if after is None or after > limit:
                spans.append((run[0] + (begin - first) / fps, run[0] + (frame - first) / fps))
        per_camera.append(spans)
    need = min(minimum_cameras, len(per_camera))
    events = sorted([(a, 1) for s in per_camera for a, _ in s] + [(b, -1) for s in per_camera for _, b in s],
                    key=lambda e: (e[0], -e[1]))
    out: Spans = []
    count, start = 0, 0.0
    for t, step in events:
        before = count
        count += step
        if before < need <= count:
            start = t
        elif before >= need > count:
            out.append((start, t))
    return merge(out)


def pose_spans(conn: sqlite3.Connection, run_id: str) -> Spans:
    """Where the tracking run has a smoothed state that is not lost."""
    times = [r[0] for r in conn.execute(
        "SELECT timestamp_s FROM tracking_results WHERE run_id=? AND is_smoothed=1 AND tracking_lost=0"
        " ORDER BY timestamp_s", (run_id,))]
    return merge([(t, t) for t in times], POSE_GAP_S)


# --- the runs a subject can use ---------------------------------------------------------------

def _resolved(conn: sqlite3.Connection, config_id: str | None) -> str | None:
    from posetrak.db.sync_repository import resolve_config_id
    return resolve_config_id(conn, config_id) if config_id else None


def dot_candidates(conn: sqlite3.Connection, capture_id: str, sync_id: str | None = None) -> list[Candidate]:
    """The complete dot runs of the capture; with *sync_id*, those on that timing."""
    from posetrak.db.run_names import detection_run_kind
    from posetrak.db.sync_repository import same_timing

    out = []
    for r in conn.execute("SELECT id, name, created_at, detector_type, config_json, sync_config_id FROM detection_runs"
                          " WHERE shot_id=? AND status='complete' AND detector_type='aruco' ORDER BY created_at DESC",
                          (capture_id,)):
        if detection_run_kind(r["detector_type"], r["config_json"]) != "Dots":
            continue
        run_sync = _resolved(conn, r["sync_config_id"])
        if sync_id is not None and not same_timing(conn, run_sync, sync_id):
            continue
        out.append(Candidate(r["id"], r["name"] or f"Dots {r['created_at'][:10]}", r["created_at"] or "",
                             dot_spans(conn, r["id"]), run_sync))
    return out


def pose_candidates(conn: sqlite3.Connection, capture_id: str, subject_id: str,
                    sync_id: str | None = None) -> list[Candidate]:
    """The complete tracking runs of the capture that track *subject_id*; with *sync_id*, those on that timing.
    The newest first, calibration poses after the others."""
    from posetrak.db.manage_subject import subject_id_for_sequence
    from posetrak.db.run_names import tracking_run_names
    from posetrak.db.sync_repository import same_timing

    names = tracking_run_names(conn)
    out = []
    for r in conn.execute(
            "SELECT tr.id, tr.ran_at, tr.sync_config_id, tr.observation_sequence_id, tr.skeleton_id,"
            " tr.posetrak_version FROM tracking_runs tr"
            " JOIN pose_observation_sequences s ON s.id=tr.observation_sequence_id"
            " JOIN detection_runs dr ON dr.id=s.detection_run_id"
            " WHERE dr.shot_id=? AND tr.status='complete' ORDER BY tr.posetrak_version IS ?, tr.ran_at DESC",
            (capture_id, CALIBRATION_POSE_VERSION)):
        owners = {x[0] for x in conn.execute("SELECT subject_id FROM tracking_run_persons WHERE run_id=?", (r["id"],))}
        owners.add(subject_id_for_sequence(conn, r["observation_sequence_id"]))
        if subject_id not in owners:
            continue
        run_sync = _resolved(conn, r["sync_config_id"])
        if sync_id is not None and run_sync is not None and not same_timing(conn, run_sync, sync_id):
            continue
        out.append(Candidate(r["id"], names.get(r["id"], "Person tracking"), r["ran_at"] or "",
                             pose_spans(conn, r["id"]), run_sync,
                             {"skeleton_id": r["skeleton_id"],
                              "calibration_pose": r["posetrak_version"] == CALIBRATION_POSE_VERSION}))
    return out


def mask_candidates(conn: sqlite3.Connection, capture_id: str, subject_id: str) -> list[Candidate]:
    """The mask runs of the capture in which the subject has a label."""
    from posetrak.db.manage_subject import label_for_subject_in_run

    out = []
    for r in conn.execute("SELECT id, name, quality_source, created_at, time_start_s, time_end_s FROM seg_quality_runs"
                          " WHERE shot_id=? ORDER BY created_at DESC", (capture_id,)):
        if label_for_subject_in_run(conn, r["id"], subject_id) is None:
            continue
        name = r["name"] or ("Mask from pose" if r["quality_source"] == "pose-seeded" else r["quality_source"] or "Mask")
        out.append(Candidate(r["id"], name, r["created_at"] or "", [(r["time_start_s"], r["time_end_s"])]))
    return out


def fitting_modules(conn: sqlite3.Connection, skeleton_id: str | None) -> list[str]:
    """Catalog modules that fit the skeleton: the parts the subject's model has."""
    from posetrak.markers.catalog import MarkerSetError, catalog_dir, catalog_module, check_module_fits_skeleton

    if skeleton_id is None:
        return []
    row = conn.execute("SELECT yaml_content FROM skeletons WHERE id=?", (skeleton_id,)).fetchone()
    if row is None:
        return []
    out = []
    for path in sorted(catalog_dir().glob("*.marker-module.yaml")):
        name = path.name.removesuffix(".marker-module.yaml")
        try:
            check_module_fits_skeleton(catalog_module(name), row[0])
        except MarkerSetError:
            continue
        out.append(name)
    return out


def set_names(conn: sqlite3.Connection, subject_id: str) -> list[tuple[str, str]]:
    """(id, name) of the subject's placement sets, newest first; an empty name reads "<subject> placements <n>"
    and two sets of one name are told apart by their date."""
    subject = conn.execute("SELECT name FROM capture_subjects WHERE id=?", (subject_id,)).fetchone()
    rows = conn.execute("SELECT id, name, created_at FROM marker_placement_sets WHERE subject_id=?"
                        " ORDER BY created_at, rowid", (subject_id,)).fetchall()
    named = [(r["id"], r["name"] or f"{subject[0] if subject else 'Subject'} placements {i}", r["created_at"] or "")
             for i, r in enumerate(rows, 1)]
    counts = {n: sum(1 for _, m, _ in named if m == n) for _, n, _ in named}
    return [(i, n if counts[n] == 1 else f"{n} · {d[:10]}") for i, n, d in reversed(named)]
