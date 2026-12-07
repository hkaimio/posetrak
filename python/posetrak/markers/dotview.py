# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""dotview.py — what the dot view of the main application shows besides the tracklets themselves.

* :func:`empty_spans`: where a slot should be seen by a camera and no tracklet is on it ("empty
  outline" on the slot's row; its predicted pixel position is where to look for a missed dot).
* :func:`mask_flags` and :func:`mask_source`: whether a tracklet lies on the subject's mask, for the
  mask filter.
* :func:`meeting`: the tracklets of other cameras whose rays meet a selected one, as a help to look.

Everything is computed from stored data and the placements the review started from; nothing is written.
"""
from __future__ import annotations

import bisect
import sqlite3
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from app.setup.extrinsics_solver import _proj_matrix, _undistort_pts
from posetrak.markers.bones import reprojection_error, triangulate_undistorted

MIN_EMPTY_FRAMES = 5       # a shorter stretch without a tracklet is not worth an outline
MAX_TABLE_ROWS = 2500      # the frames of a camera the slots' places are computed for, at most
CARRY_FRAMES = 120.0       # how far from a seen dot of the slot its offset from the predicted place still counts (e-folding)
MEET_PX = 3.0              # undistorted pixels: dots meet if their triangulation reprojects this close
MASK_SHARE = 0.7           # a tracklet is "on the mask" when this share of its sampled frames is
MASK_STEP = 6              # every n-th frame of a tracklet is looked at


@dataclass(frozen=True)
class EmptySpan:
    """A stretch in which *slot* should be visible in a camera and no tracklet holds it."""

    slot: str
    first_frame: int
    last_frame: int
    pixels: dict          # frame -> (x, y) distorted pixels of the predicted place, at the sampled frames


def _predicted_at(at: np.ndarray, px: np.ndarray, visible: np.ndarray, frame: int) -> np.ndarray | None:
    """The predicted pixel of one slot at *frame*, linearly between the two sampled frames around it;
    None where either is not visible or *frame* is outside the sampled ones."""
    k = int(np.searchsorted(at, frame))
    if k < len(at) and at[k] == frame:
        return px[k] if visible[k] else None
    if k == 0 or k == len(at) or not (visible[k - 1] and visible[k]):
        return None
    w = (frame - at[k - 1]) / (at[k] - at[k - 1])
    return px[k - 1] * (1 - w) + px[k] * w


def _carried_offset(frame: int, seen: tuple[list[int], list], at, px, visible) -> np.ndarray:
    """How far the slot's own dots lie from the predicted place, carried to *frame*: the offsets at the
    last dot before and the first after it, each weighted ``exp(-distance / CARRY_FRAMES)`` and
    combined so that the weights never add to more than one. Zero far from any dot."""
    frames, xy = seen
    k = bisect.bisect_left(frames, frame)
    total, weight = np.zeros(2), 0.0
    for j in (k - 1, k):
        if 0 <= j < len(frames):
            predicted = _predicted_at(at, px, visible, frames[j])
            if predicted is not None:
                w = float(np.exp(-abs(frames[j] - frame) / CARRY_FRAMES))
                total, weight = total + w * (np.asarray(xy[j]) - predicted), weight + w
    return total / max(1.0, weight)


def empty_spans(table, cam: str, slots: list[str], frames: list[int], occupied: dict[str, set[int]],
                size: tuple[float, float], min_frames: int = MIN_EMPTY_FRAMES,
                seen: dict[str, tuple[list[int], list]] | None = None) -> list[EmptySpan]:
    """Stretches where a slot's predicted place is on the image, visible from the camera, and not on
    any tracklet.

    Parameters
    ----------
    table:
        :class:`posetrak.markers.fit._Table` placed with the slots' placements, built over *frames* of
        *cam*; its row of a frame is ``table.rows(cam, frames)``.
    frames:
        The video frames of *cam* the table was built for, ascending; a stride above 1 is allowed.
    occupied:
        slot -> frames of *cam* on which some tracklet is on the slot (proposed or decided).
    size:
        Image width and height in distorted pixels.
    seen:
        slot -> (ascending frames, distorted pixels) of the dots of the slot's own tracklets in *cam*. The
        pose and the slot's offset on its bone are only so exact: the dots seen just before and after a
        stretch show how far the real dot is from the predicted place, and that offset is carried into
        the stretch with a weight that falls with the distance in frames, so that a short gap gets the last
        dot's place moved with the pose and a long one the predicted place alone. Without *seen* the
        predicted place is used as it is.
    """
    rows = table.rows(cam, frames)
    ok = rows >= 0
    if not ok.any():
        return []
    px, visible = table._px[cam][rows[ok]], table._visible[cam][rows[ok]]
    at = np.array(frames)[ok]
    inside = (px[..., 0] >= 0) & (px[..., 0] < size[0]) & (px[..., 1] >= 0) & (px[..., 1] < size[1])
    step = max(1, int(np.median(np.diff(at)))) if len(at) > 1 else 1
    out: list[EmptySpan] = []
    for i, slot in enumerate(table.names):
        if slot not in slots:
            continue
        held = occupied.get(slot, ())
        empty = visible[:, i] & inside[:, i] & np.array([f not in held and all(
            g not in held for g in range(f, f + step)) for f in at], bool)
        start = None
        for k in range(len(at) + 1):
            on = k < len(at) and empty[k] and (start is None or at[k] - at[k - 1] <= step)
            if on and start is None:
                start = k
            elif not on and start is not None:
                end = k - 1
                if at[end] - at[start] + step >= min_frames:
                    place = {int(at[j]): px[j, i] for j in range(start, end + 1)}
                    if seen is not None and slot in seen:
                        place = {f: xy + _carried_offset(f, seen[slot], at, px[:, i], visible[:, i])
                                 for f, xy in place.items()}
                    out.append(EmptySpan(slot, int(at[start]), int(at[end] + step - 1),
                                         {f: (float(xy[0]), float(xy[1])) for f, xy in place.items()}))
                start = k if k < len(at) and empty[k] else None
    return out


def sampled_frames(first: int, last: int) -> list[int]:
    """The frames a table is built over: all of them, or every n-th where that would be too many."""
    n = last - first + 1
    stride = max(1, -(-n // MAX_TABLE_ROWS))
    return list(range(first, last + 1, stride))


def mask_source(conn: sqlite3.Connection, detection_run_id: str) -> tuple[str, int | None, dict[str, int]] | None:
    """(segmentation run, mask revision, {subject id: label}) of the newest proposal pass of the detection
    run that was made with a mask; None if no set used one."""
    row = conn.execute(
        "SELECT seg_quality_run_id, seg_revision, proposal_set FROM dot_proposal_passes WHERE detection_run_id=?"
        " AND seg_quality_run_id IS NOT NULL ORDER BY created_at DESC LIMIT 1", (detection_run_id,)).fetchone()
    if row is None:
        return None
    labels = {r[0]: r[1] for r in conn.execute(
        "SELECT subject_id, mask_label FROM dot_proposal_passes WHERE detection_run_id=? AND proposal_set=?"
        " AND seg_quality_run_id=? AND mask_label IS NOT NULL", (detection_run_id, row[2], row[0]))}
    return row[0], row[1], labels


def mask_flags(masks, svid: str, frames: dict[int, tuple[float, float]]) -> bool | None:
    """Whether the dots of a tracklet lie on the mask in at least :data:`MASK_SHARE` of the sampled
    frames that have a mask; None where no sampled frame has one."""
    hit = total = 0
    for frame, (x, y) in frames.items():
        if frame % MASK_STEP:
            continue
        inside = masks.contains(svid, frame, x, y)
        if inside is not None:
            hit, total = hit + int(inside), total + 1
    return on_mask((hit, total) if total else None)


def mask_hits_all(masks, wanted: dict, progress=None, cancelled=None) -> dict | None:
    """For many tracklets at once, reading each mask a single time: {key: (frames on the mask, frames that
    have a mask)} over the sampled frames; a tracklet with no mask in any sampled frame is absent.

    *wanted* maps a key to (video id, {frame: (x, y)}). The lookups are made in (video, frame) order, so
    a frame's mask is decoded once however many tracklets sample it, however small the mask cache is.
    *progress(done, total)* is called every few frames of masks; *cancelled()* true stops early and
    returns None.
    """
    at: dict[tuple[str, int], list] = {}
    for key, (svid, frames) in wanted.items():
        for frame, xy in frames.items():
            if frame % MASK_STEP == 0:
                at.setdefault((svid, frame), []).append((key, xy))
    hits: dict = {}
    total = len(at)
    for i, ((svid, frame), points) in enumerate(sorted(at.items())):
        if cancelled is not None and cancelled():
            return None
        if progress is not None and i % 25 == 0:
            progress(i, total)
        for key, (x, y) in points:
            inside = masks.contains(svid, frame, x, y)
            if inside is not None:
                h = hits.setdefault(key, [0, 0])
                h[0] += int(inside)
                h[1] += 1
    if progress is not None:
        progress(total, total)
    return {key: (h[0], h[1]) for key, h in hits.items()}


def on_mask(hits: tuple[int, int] | None, share: float = MASK_SHARE) -> bool | None:
    """The one rule for a whole tracklet: on the mask when at least *share* of its frames that have a mask
    lie on it (the tracker's ``dot_seg_mask_tracklet_share``); None without such a frame."""
    return None if hits is None else hits[0] >= share * hits[1]


def mask_flags_all(masks, wanted: dict, progress=None, cancelled=None, share: float = MASK_SHARE) -> dict | None:
    """:func:`mask_flags` of many tracklets at once (see :func:`mask_hits_all`); None if cancelled."""
    hits = mask_hits_all(masks, wanted, progress, cancelled)
    return None if hits is None else {key: on_mask(hits.get(key), share) for key in wanted}


def _in_front(X: np.ndarray, P: np.ndarray) -> bool:
    """Whether the world point *X* is in front of the camera of projection matrix *P*."""
    return bool((P @ np.append(X, 1.0))[2] > 0)


def _meets(points: list, projections: list, max_px: float) -> bool:
    """Whether the undistorted pixels are views of one world point seen by all of the cameras: it is in
    front of each and reprojects within *max_px* of each pixel."""
    X = triangulate_undistorted(points, projections)
    return X is not None and all(
        _in_front(X, P) and reprojection_error(X, a, P) <= max_px for a, P in zip(points, projections))


def meeting(selected: tuple[str, tuple[float, float]], others: dict[str, list[tuple[int, tuple[float, float]]]],
            states: dict, max_px: float = MEET_PX) -> dict[tuple[str, int], int]:
    """The tracklets of other cameras whose dot, at the moment of *selected*, may be the selected one's, and
    by how many cameras that is supported.

    A dot of one other camera meets the selected one when the two are views of one point in front of both
    cameras (reprojecting within *max_px*). Two cameras only constrain a dot to a line, so a dot of the
    right depth range lies on it by chance often; the value is therefore the number of cameras, the
    selected one included, whose dots together are views of one point: 2 is a weak hint, 3 means
    that at least one more camera has a dot on the same point.

    *selected* is (camera, distorted pixel); *others* maps a camera to (tracklet id, distorted pixel)
    of its dots at that moment. Returns {(camera, tracklet id): 2 or 3}.
    """
    cam, xy = selected
    a = _undistort_pts(np.array([xy], float), states[cam])[0]
    Pa = _proj_matrix(states[cam])
    pairs: dict[str, list] = {}               # camera -> [(tracklet id, undistorted pixel, projection)]
    for other, dots in others.items():
        if other == cam or other not in states:
            continue
        Pb = _proj_matrix(states[other])
        for tid, dot in dots:
            b = _undistort_pts(np.array([dot], float), states[other])[0]
            if _meets([a, b], [Pa, Pb], max_px):
                pairs.setdefault(other, []).append((tid, b, Pb))
    found = {(other, tid): 2 for other, mine in pairs.items() for tid, _, _ in mine}
    for ca, cb in combinations(pairs, 2):
        for ta, ba, Pba in pairs[ca]:
            for tb, bb, Pbb in pairs[cb]:
                if _meets([a, ba, bb], [Pa, Pba, Pbb], max_px):
                    for key in ((ca, ta), (cb, tb)):
                        found[key] = max(found[key], 3)
    return found
