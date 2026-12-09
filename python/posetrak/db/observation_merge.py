# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""observation_merge.py — Merge multi-source pose_observations rows into one array.

Phase 2 of hand-detection refinement lets pose_observations hold multiple rows
per (sequence, camera, frame, person) — one per detection source ('body',
'hand_l', 'hand_r') — instead of Phase 1's interim hack of patching refined
hand keypoints into the whole-body blob in place. Every read path (the
keypoint editor, the C++ tracker's session loader) must merge these rows back
into one dense per-marker array before doing anything else with them. This
module is the single place that implements that merge so read-path call
sites can't drift out of sync with each other.

Idea 3 (automated post-edit redetection) adds a second, generic layer on top:
any source of the form '<base>.refined' takes precedence over its plain
'<base>' counterpart, per marker slot, for the same (camera, frame). Hand
redetection ('hand_l' -> 'hand_l.refined', 'hand_r' -> 'hand_r.refined') is
just the first feature to use this — the rule itself has no hand-specific
knowledge, so a later auto-detection-after-edit feature can reuse it without
its own merge special-case.

See docs/roadmap/features/hand-detection-refinement/hand-detection-refinement-design.md.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

BODY_SOURCE = "body"
_REFINED_SUFFIX = ".refined"

# Keep in sync with posetrak.detection.pose_models (COCO133_HAND_BASE, HAND21_NAMES) and the C++ session
# loader. Duplicated rather than imported so this low-level db module doesn't depend on the detection
# pipeline package.
#
# Maps a *base* source name (any '.refined' suffix already stripped) to its
# (start_index, count) placement in the merged array of a COCO-133-wide body row, whose hand slots the
# hand rows overwrite. 'body' isn't listed here — it's the base layer that establishes the merged
# array's width, handled separately below; only overlay sources place into a sub-range of it.
_SOURCE_PLACEMENT = {
    "hand_l": (91, 21),
    "hand_r": (112, 21),
}
_COCO133_WIDTH = 133
_SOMA77_WIDTH = 77
# A SOMA-77 body row and the two hand rows appended to it.
_SOMA77_FULL_WIDTH = _SOMA77_WIDTH + 2 * 21


def full_width(body_width: int, primary_source: str = BODY_SOURCE) -> int:
    """Width of the merged array that keypoint edits are written in, for a primary row *body_width* wide.

    A SOMA-77 person has the two appended hands whether or not a frame has them, so that every frame
    and every edit of a sequence share one layout; other rows are already complete.
    """
    if primary_source == BODY_SOURCE and body_width == _SOMA77_WIDTH:
        return _SOMA77_FULL_WIDTH
    return body_width


def widen(kp: np.ndarray, width: int) -> np.ndarray:
    """*kp* zero-padded to *width* keypoints (itself if it is already that wide)."""
    if kp.shape[0] >= width:
        return kp
    return np.concatenate([kp, np.zeros((width - kp.shape[0], 3), dtype=kp.dtype)])


def edit_fits(edit_width: int, width: int) -> bool:
    """Whether an edit row *edit_width* wide belongs to a merged array *width* wide.

    An edit is as wide as the merged array. A SOMA-77 sequence also holds edits that cover only the
    body, or the body and one hand: they are prefixes of the same layout.
    """
    soma = (_SOMA77_WIDTH, _SOMA77_WIDTH + 21, _SOMA77_FULL_WIDTH)
    return edit_width == width or (edit_width in soma and width in soma)


def appended_hand_slots(session, sequence_id: str) -> dict[str, int]:
    """{landmark: merged slot} of a sequence whose body row is SOMA-77; {} for any other sequence.

    Read from the sequence's keypoint manifest; the hand rows follow the body, left then right.
    """
    rows = session.execute(
        "SELECT obs_source, keypoint_idx, name FROM pose_sequence_keypoints WHERE sequence_id = ?",
        (sequence_id,),
    ).fetchall()
    base = {BODY_SOURCE: 0, "hand_l": _SOMA77_WIDTH, "hand_r": _SOMA77_WIDTH + 21}
    if sum(1 for r in rows if r[0] == BODY_SOURCE) != _SOMA77_WIDTH:
        return {}
    return {r[2]: base[r[0]] + r[1] for r in rows if r[0] in base}


def apply_edit(kp: np.ndarray, edit_kp: np.ndarray, mask: bytes) -> np.ndarray:
    """*kp* with one pose_observation_edits row applied (modified in place unless it has to grow).

    An edit whose width does not fit the array (`edit_fits`) belongs to a different layout and is
    ignored.
    """
    n = edit_kp.shape[0]
    if not edit_fits(n, kp.shape[0]):
        return kp
    kp = widen(kp, n)
    for i in range(n):
        byte_idx, bit_idx = divmod(i, 8)
        if byte_idx < len(mask) and (mask[byte_idx] >> bit_idx) & 1:
            kp[i, 0] = edit_kp[i, 0]
            kp[i, 1] = edit_kp[i, 1]
            kp[i, 2] = 0.0 if edit_kp[i, 2] != 0.0 else 1.0  # rejected, or placed by hand
    return kp


def _placement(base: str, body_width: int, primary_source: str) -> tuple[int, int] | None:
    """(start, count) of overlay source *base* in the merged array of a *body_width*-wide primary row.

    A COCO-133-wide row holds the hand slots, which the overlay overwrites. A narrower person body row
    (SOMA-77) has none: the left hand is appended after it, and the right hand after the left. Other
    narrow primary rows (object markers) take no overlay.
    """
    start, count = _SOURCE_PLACEMENT[base]
    if body_width >= _COCO133_WIDTH:
        return start, count
    if primary_source != BODY_SOURCE:
        return None
    return body_width + (count if base == "hand_r" else 0), count


def _split_source(source: str) -> tuple[str, bool]:
    """Split *source* into (base_name, is_refined)."""
    if source.endswith(_REFINED_SUFFIX):
        return source[: -len(_REFINED_SUFFIX)], True
    return source, False


def merge_observation_sources(
    rows: list[tuple[str, np.ndarray]],
    default_width: int | None = None,
    primary_source: str = BODY_SOURCE,
) -> np.ndarray | None:
    """Merge (source, kp[n,3]) rows sharing one (camera, frame) into one array.

    *primary_source* (default `BODY_SOURCE`, i.e. 'body' — every existing
    person-panel call site) is the base layer — its own row establishes
    the merged array's width. Every other recognised source
    (`_SOURCE_PLACEMENT`) overlays its own index range on top, the same
    precedence as patching hand keypoints directly into the whole-body blob.
    A sequence with no 'body' source at all (marker-based-mocap object
    sequences, source='markers') passes its own *primary_source* instead, so
    its single real row is treated as the base layer. Otherwise it would be
    silently discarded in favour of a synthesized zero body as soon as
    *default_width* happens to be known from something unrelated (e.g. an
    edit's own shape).

    A source '<base>.refined' overrides its plain '<base>' counterpart for
    the same slots — applied as two explicit passes (plain sources, then
    '.refined' sources) rather than relying on *rows*' order, since nothing
    upstream guarantees '.refined' rows arrive after their base row (the DB
    query has no ORDER BY on source). Rows for an unrecognised base source
    (i.e. anything that is neither *primary_source* nor a key of
    `_SOURCE_PLACEMENT`) are ignored.

    *default_width* covers a frame that has an overlay row (e.g.
    'hand_l.refined') but no *primary_source* row of its own -- this
    happens when auto-redetection (Idea 3) fires from a wrist/elbow placed
    on an otherwise-undetected "ghost" frame (no original
    pose_observations row, only a pose_observation_edits row). Without a
    primary-source row to overlay onto, there is nothing to establish the
    merged array's width, so the caller passes the camera's known
    keypoint count and this synthesizes a zero-confidence body of that
    width to overlay onto -- consistent with how a ghost frame is treated
    everywhere else (zero confidence except for what's explicitly known).

    Returns None if no *primary_source* row is present and no
    *default_width* was given (nothing to merge onto).
    """
    body: np.ndarray | None = None
    overlay_rows: list[tuple[str, bool, np.ndarray]] = []  # (base, is_refined, kp)
    for source, kp in rows:
        base, is_refined = _split_source(source)
        if base == primary_source and not is_refined:
            body = kp
        elif base in _SOURCE_PLACEMENT:
            overlay_rows.append((base, is_refined, kp))

    if body is None:
        if default_width is None:
            return None
        body = np.zeros((default_width, 3), dtype=np.float32)

    merged = body.copy()
    for pass_is_refined in (False, True):
        for base, is_refined, kp in overlay_rows:
            if is_refined != pass_is_refined:
                continue
            placement = _placement(base, body.shape[0], primary_source)
            if placement is None:
                continue
            start, count = placement
            n = min(count, kp.shape[0])
            if start + n > merged.shape[0]:
                merged = np.concatenate([merged, np.zeros((start + n - merged.shape[0], 3), dtype=merged.dtype)])
            merged[start:start + n] = kp[:n]

    return merged


def pad_to_common_width(merged: dict[int, np.ndarray]) -> None:
    """Zero-pad, in place, the merged arrays of a camera's frames to the widest one.

    A narrow (SOMA-77) body row grows by the hand rows that exist for its frame, so frames without a hand
    detection are narrower than the others; the padded slots have zero confidence.
    """
    width = max((kp.shape[0] for kp in merged.values()), default=0)
    for frame, kp in merged.items():
        if kp.shape[0] < width:
            merged[frame] = np.concatenate([kp, np.zeros((width - kp.shape[0], 3), dtype=kp.dtype)])


def infer_body_width(
    rows_by_frame: Iterable[list[tuple[str, np.ndarray]]],
    primary_source: str = BODY_SOURCE,
) -> int | None:
    """Return the width of any *primary_source*-sourced row found across
    *rows_by_frame* (default 'body', matching `merge_observation_sources`'s
    own default).

    Meant as the `default_width` for `merge_observation_sources` on a camera
    with multiple frames: as long as one frame in the camera has a normal
    primary-source detection, every other frame's overlay-only rows (a
    ghost frame's auto-redetected hand, say) can synthesize a same-width
    zero body instead of falling back to a mismatched, overlay-width array.
    """
    for rows in rows_by_frame:
        for source, kp in rows:
            base, is_refined = _split_source(source)
            if base == primary_source and not is_refined:
                return kp.shape[0]
    return None


def refined_indices(rows: list[tuple[str, np.ndarray]]) -> frozenset[int]:
    """Return which merged marker indices are currently backed by a
    '<base>.refined' source among *rows*.

    Used only by timeline_status.read_timeline_status to flag a slot as
    "value came from automated redetection, not yet human-verified"
    (`STATUS_ORANGE`) — `merge_observation_sources` itself doesn't need this
    (its other caller, `read_observations_with_edits`, only wants merged
    coordinates), so it's kept as a separate, small function rather than
    changing that one's return shape.
    """
    refined: set[int] = set()
    body_width = next((kp.shape[0] for source, kp in rows if source == BODY_SOURCE), _COCO133_WIDTH)
    for source, kp in rows:
        base, is_refined = _split_source(source)
        if not is_refined or base not in _SOURCE_PLACEMENT:
            continue
        placement = _placement(base, body_width, BODY_SOURCE)
        start, count = placement
        n = min(count, kp.shape[0])
        refined.update(range(start, start + n))
    return frozenset(refined)
