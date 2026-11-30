# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""finalise.py — Convert detection keypoints into pose_observation_sequences."""
from __future__ import annotations

import sqlite3
import struct
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import json

import cv2
import numpy as np

from posetrak.db.db import generate_id
from posetrak.db.manage_person import find_or_create_person
from posetrak.detection.pose_models import body_manifest, hand_manifest
from app.setup.db_context import SyncPoint, SyncTable


@dataclass
class TrackAssignment:
    shot_video_id: str
    track_id: int
    person_name: str
    first_frame: int   # inclusive
    last_frame: int    # inclusive


def _scale_kp_confidence(kp_blob: bytes, scale: float) -> bytes:
    """Multiply the confidence channel of a float32[N,3] keypoint blob by *scale*."""
    arr = np.frombuffer(kp_blob, dtype="<f4").copy().reshape(-1, 3)
    arr[:, 2] *= scale
    return arr.tobytes()


def _scale_candidate_peaks(blob: bytes, scale: float) -> bytes:
    """Multiply the peak column of a ``kp_candidates`` blob by *scale* (the confidence scale of the body row)."""
    from posetrak.detection.kp_candidates import decode_kp_candidates_blob

    n, n_fields = np.frombuffer(blob, "<i4", 2)
    table = decode_kp_candidates_blob(blob).copy()
    table[:, 3] *= scale
    return np.array([n, n_fields], "<i4").tobytes() + table.astype("<f4").tobytes()


#: SOMA-77 outputs heatmap peaks (0-1), like ViTPose, and takes ViTPose's scale into the tracker's noise range.
SOMA77_CONF_SCALE = 5.0


def conf_scale_for_model(pose_model: str) -> float:
    """Return the confidence normalisation factor for *pose_model*.

    RTMPose outputs SimCC logit scores (3–8 for well-detected joints).
    VITpose outputs heatmap peak values (0–1).  The C++ UKF uses
    ``measurement_noise_std = base_noise / confidence``, so a scale factor
    is needed to bring ViTPose values into the same effective noise range.
    """
    if pose_model.startswith("soma77"):
        return SOMA77_CONF_SCALE
    try:
        from app.pose.backends_rtmpose import _KNOWN_MODELS
        entry = _KNOWN_MODELS.get(pose_model)
        if entry is not None:
            return float(entry[3])
    except Exception:
        pass
    return 1.0


#: Confidence, on the scale of :func:`conf_scale_for_model`, above which a keypoint counts when boxes are compared.
BOX_KP_CONF_MIN = 1.5
#: Video frames after which a followed box no longer says which of two boxes continues it.
BOX_NEAR_FRAMES = 30


class FinaliseResult(list[str]):
    """The new sequence ids, one per person, and what was decided between boxes.

    ``two_box_frames`` maps (person name, shot_video_id) to (frames in which the person had
    two or more boxes, how many of those were decided by confidence alone).
    """

    def __init__(self, sequence_ids: list[str], two_box_frames: dict[tuple[str, str], tuple[int, int]]) -> None:
        super().__init__(sequence_ids)
        self.two_box_frames = two_box_frames

    def two_box_lines(self, camera_labels: dict[str, str]) -> list[str]:
        """One line of text per person and camera that had frames with several boxes."""
        return [
            f"{person}, {camera_labels.get(svid, svid)}: several boxes in {frames} frames, one kept in each "
            f"({by_confidence} by confidence alone, with no one-box frame to follow)."
            for (person, svid), (frames, by_confidence) in sorted(self.two_box_frames.items())
        ]


def _box_distance(box: np.ndarray, ref: np.ndarray, conf_min: float) -> float:
    """Median distance of the keypoints of *box* from *ref*, relative to the size of *ref*.

    Taken over the keypoints confident in *ref*; one that *box* does not find counts as a whole
    size away, so that a partial box does not match by the few points it has. ``inf`` when
    *ref* has too few keypoints to compare with.
    """
    mask = ref[:, 2] > conf_min
    size = float(np.linalg.norm(np.ptp(ref[mask, :2], axis=0))) if mask.sum() >= 4 else 0.0
    if size <= 0:
        return np.inf
    distance = np.linalg.norm(box[mask, :2] - ref[mask, :2], axis=1) / size
    return float(np.median(np.where(box[mask, 2] > conf_min, distance, 1.0)))


def _follow_boxes(
    boxes: dict[int, list[np.ndarray]], frames: list[int], conf_min: float,
) -> dict[int, tuple[int, int]]:
    """Walk *frames* in the given order, keeping in each the box closest to the one kept before.

    Returns frame -> (index of the kept box, frames since the last one-box frame) for the frames
    with several boxes that the walk reaches from a one-box frame.
    """
    kept: dict[int, tuple[int, int]] = {}
    ref, ref_frame, single_frame = None, 0, 0
    for frame in frames:
        candidates = boxes[frame]
        if len(candidates) == 1:
            ref, ref_frame, single_frame = candidates[0], frame, frame
            continue
        if ref is None or abs(frame - ref_frame) > BOX_NEAR_FRAMES:
            ref = None
            continue
        distances = [_box_distance(box, ref, conf_min) for box in candidates]
        if not np.isfinite(min(distances)):
            ref = None
            continue
        best = min(range(len(candidates)), key=lambda i: (distances[i], -candidates[i][:, 2].mean()))
        kept[frame] = (best, abs(frame - single_frame))
        ref, ref_frame = candidates[best], frame
    return kept


def choose_boxes(boxes: dict[int, list[np.ndarray]], conf_min: float) -> dict[int, tuple[int, bool]]:
    """Choose one box in each frame in which a person has several in one camera.

    *boxes* maps a video frame to the (N, 3) body keypoints of each box of one person in one
    camera. A second box can be a partial second detection of the person or a box of somebody
    else, and the latter can be the more confident one. The box that continues the
    neighbouring one-box frames is therefore kept: the boxes are followed from the one-box
    frames before and after, and the walk whose one-box frame is nearer in time decides.
    A frame that neither walk reaches keeps the box with the highest mean confidence, which
    does not tell persons apart.

    Returns frame -> (index of the kept box, True if confidence alone decided) for the frames
    with several boxes.
    """
    order = sorted(boxes)
    walks = [_follow_boxes(boxes, order, conf_min), _follow_boxes(boxes, order[::-1], conf_min)]
    chosen: dict[int, tuple[int, bool]] = {}
    for frame, candidates in boxes.items():
        if len(candidates) < 2:
            continue
        reached = [walk[frame] for walk in walks if frame in walk]
        if reached:
            chosen[frame] = (min(reached, key=lambda r: r[1])[0], False)
        else:
            chosen[frame] = (max(range(len(candidates)), key=lambda i: candidates[i][:, 2].mean()), True)
    return chosen


def _write_manifest(
    session: sqlite3.Connection, sequence_id: str, pose_model: str, obs_sources: set[str],
) -> None:
    """Name the keypoint slots of each observation source of a new person sequence.

    The body blob gets the names of *pose_model* (nothing for a model the registry does not know, whose
    layout stays the implied one) and each refined-hand source the hand21 names of its side.
    """
    rows = [(sequence_id, "body", idx, name, source) for idx, name, source in body_manifest(pose_model)]
    if "kp_candidates" in obs_sources:      # the candidates index the same keypoints as the body row
        rows += [(sequence_id, "kp_candidates", idx, name, source) for idx, name, source in body_manifest(pose_model)]
    for obs_source in sorted(obs_sources & {"hand_l", "hand_r"}):
        rows += [(sequence_id, obs_source, idx, name, source) for idx, name, source in hand_manifest(obs_source)]
    session.executemany(
        "INSERT INTO pose_sequence_keypoints (sequence_id, obs_source, keypoint_idx, name, source) "
        "VALUES (?, ?, ?, ?, ?)",
        rows,
    )


def finalise_to_db(
    session: sqlite3.Connection,
    detection_run_id: str,
    shot_id: str,
    sync_config_id: str,
    assignments: list[TrackAssignment],
    pose_model: str,
    notes: str = "",
    confidence_scale: float = 1.0,
) -> FinaliseResult:
    """Write pose_observation_sequences + pose_observations from detection_keypoints.

    Creates one sequence per person.  Replaces any existing sequences for this
    detection run (including their tracking runs and results).  On a policy time
    map a run that already has sequences is refused: their producer bindings are
    immutable.

    A person with several boxes in one camera frame gets the rows (body, hands, candidates)
    of one of them, chosen by :func:`choose_boxes`.

    Returns the list of new sequence IDs (one per person) with the counts of such frames.
    """
    from posetrak.db.detection_producers import DetectionProducerRepository
    from posetrak.sync.policy_frames import PolicyFrames, load_frame_timing, require_detection_sources

    sync_table = load_frame_timing(session, sync_config_id, consumer="Detection finalisation")
    producer_repository = DetectionProducerRepository(session)
    producers = ()
    if isinstance(sync_table, PolicyFrames):
        if sync_table.policy.capture_id != shot_id:
            raise ValueError("Detection capture differs from the selected policy capture")
        producers = require_detection_sources(session, detection_run_id, sync_table)
        if not {a.shot_video_id for a in assignments} <= {p.video_id for p in producers}:
            raise ValueError("Assignment has no verified native producer")

    # Get camera_instance_id per shot_video_id
    sv_rows = session.execute(
        "SELECT id, camera_instance_id FROM capture_videos WHERE shot_id = ?",
        (shot_id,),
    ).fetchall()
    camera_by_svid = {r["id"]: r["camera_instance_id"] for r in sv_rows}

    # Get time_start/end_s from detection_runs row
    run_row = session.execute(
        "SELECT time_start_s, time_end_s FROM detection_runs WHERE id = ?",
        (detection_run_id,),
    ).fetchone()
    time_start_s = float(run_row["time_start_s"])
    time_end_s = float(run_row["time_end_s"])

    # Delete existing sequences for this detection run (cascade manually).
    # This supports re-finalising while track assignments are still being
    # tuned (stitch -> finalise -> notice a mistake -> restitch -> finalise
    # again) -- but only up to the point where real work has been built on
    # top of a sequence. Once a sequence has tracking results and/or manual
    # keypoint edits, detection runs are meant to be immutable: refuse
    # instead of silently destroying that work (and instead of the FK
    # violation on pose_observation_edits.sequence_id this cascade used to
    # hit uncontrolled, since edits were never deleted here).
    existing_ids = [
        r[0] for r in session.execute(
            "SELECT id FROM pose_observation_sequences WHERE detection_run_id = ?",
            (detection_run_id,),
        )
    ]
    for sid in existing_ids:
        has_tracking = session.execute(
            "SELECT 1 FROM tracking_runs WHERE observation_sequence_id = ? LIMIT 1", (sid,)
        ).fetchone()
        has_edits = session.execute(
            "SELECT 1 FROM pose_observation_edits WHERE sequence_id = ? LIMIT 1", (sid,)
        ).fetchone()
        if has_tracking or has_edits:
            raise RuntimeError(
                f"Cannot re-finalise detection run {detection_run_id}: sequence {sid} "
                "already has tracking results and/or manual keypoint edits. Detection "
                "runs are immutable once tracked or edited -- create a new detection "
                "run instead of re-finalising this one."
            )
    if producers and existing_ids:
        raise RuntimeError(
            f"Cannot re-finalise detection run {detection_run_id}: sequence {existing_ids[0]} "
            "is bound to the run's native frames on a policy time map, and that binding is "
            "immutable. Create a new detection run to finalise different assignments."
        )
    for sid in existing_ids:
        session.execute(
            "DELETE FROM tracking_results WHERE run_id IN "
            "(SELECT id FROM tracking_runs WHERE observation_sequence_id = ?)", (sid,)
        )
        session.execute(
            "DELETE FROM tracking_obs_results WHERE run_id IN "
            "(SELECT id FROM tracking_runs WHERE observation_sequence_id = ?)", (sid,)
        )
        session.execute(
            "DELETE FROM tracking_runs WHERE observation_sequence_id = ?", (sid,)
        )
        session.execute("DELETE FROM sequence_persons WHERE sequence_id = ?", (sid,))
        session.execute("DELETE FROM pose_sequence_keypoints WHERE sequence_id = ?", (sid,))
        session.execute("DELETE FROM pose_observations WHERE sequence_id = ?", (sid,))
    session.execute(
        "DELETE FROM pose_observation_sequences WHERE detection_run_id = ?",
        (detection_run_id,),
    )

    # Group assignments by person name
    by_person: dict[str, list[TrackAssignment]] = defaultdict(list)
    for asgn in assignments:
        by_person[asgn.person_name].append(asgn)

    seq_ids: list[str] = []
    two_box_frames: dict[tuple[str, str], tuple[int, int]] = {}
    box_conf_min = BOX_KP_CONF_MIN / conf_scale_for_model(pose_model)
    # Resolves each assigned name to this capture's capture_persons row
    # (config-improvements design doc, "Person model"), creating one if this
    # is the first time that name's been used in this capture -- reused
    # below for both sequence_persons and detection_track_assignments so a
    # person's identity carries across detection runs within the capture.
    capture_person_ids: dict[str, str] = {}

    for person_name, person_assignments in by_person.items():
        seq_id = generate_id()
        seq_ids.append(seq_id)
        capture_person_id = find_or_create_person(session, shot_id, person_name)
        capture_person_ids[person_name] = capture_person_id

        session.execute(
            "INSERT INTO pose_observation_sequences "
            "(id, shot_id, sync_config_id, time_start_s, time_end_s, pose_model, notes, "
            " pixels_are_undistorted, detection_run_id) "
            "VALUES (?,?,?,?,?,?,?,0,?)",
            (seq_id, shot_id, sync_config_id, time_start_s, time_end_s,
             pose_model, notes, detection_run_id),
        )

        if producers:
            producer_repository.bind_sequence(seq_id, producers, policy=sync_table.policy)

        # One person per sequence — person_id is always 0 within the sequence
        session.execute(
            "INSERT OR IGNORE INTO sequence_persons "
            "(sequence_id, person_id, person_name, capture_person_id, subject_id) "
            "VALUES (?, 0, ?, ?, ?)",
            # A person's registry (subject) id is its capture_persons id.
            (seq_id, person_name, capture_person_id, capture_person_id),
        )

        # camera_instance_id -> video_frame -> box (shot_video_id, track_id) -> source -> row.
        # Adjacent segments of one track that share a boundary frame give one box.
        boxes: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
        body_keypoints: dict[tuple[str, int, int], np.ndarray] = {}
        for asgn in person_assignments:
            camera_instance_id = camera_by_svid.get(asgn.shot_video_id)
            if camera_instance_id is None:
                continue

            kp_rows = session.execute(
                "SELECT video_frame, region_type, keypoints, noise_scale "
                "FROM detection_keypoints "
                "WHERE detection_run_id=? AND shot_video_id=? AND track_id=? "
                "AND video_frame BETWEEN ? AND ? "
                "AND region_type IN ('full_body','hand_l','hand_r','kp_candidates') "
                "ORDER BY video_frame",
                (detection_run_id, asgn.shot_video_id, asgn.track_id,
                 asgn.first_frame, asgn.last_frame),
            ).fetchall()

            for kp_row in kp_rows:
                frame_idx = int(kp_row["video_frame"])
                timestamp_s = sync_table.frame_to_global_time(frame_idx, asgn.shot_video_id)
                if timestamp_s is None:
                    continue
                # detection_keypoints.region_type='full_body' becomes
                # pose_observations.source='body'; hand_l/hand_r and kp_candidates pass through
                # unchanged (same spelling, both enums already agree).
                source = "body" if kp_row["region_type"] == "full_body" else kp_row["region_type"]
                kp_blob = bytes(kp_row["keypoints"])
                if source == "body":
                    body_keypoints[(asgn.shot_video_id, asgn.track_id, frame_idx)] = (
                        np.frombuffer(kp_blob, dtype="<f4").reshape(-1, 3))
                # confidence_scale corrects the whole-body pose model's raw
                # score range (see conf_scale_for_model) — hand rows already
                # carry a hand-model-appropriate scale from hand_refinement.py.
                if source == "body" and confidence_scale != 1.0:
                    kp_blob = _scale_kp_confidence(kp_blob, confidence_scale)
                elif source == "kp_candidates" and confidence_scale != 1.0:
                    # The peak of a candidate is its confidence: same scale as the body row's, so a
                    # candidate has the measurement noise the fixed observation of that keypoint has.
                    kp_blob = _scale_candidate_peaks(kp_blob, confidence_scale)
                boxes[camera_instance_id][frame_idx][(asgn.shot_video_id, asgn.track_id)][source] = (
                    seq_id, camera_instance_id, frame_idx,
                    timestamp_s, 0,  # person_id=0, single person per sequence
                    source, detection_run_id,
                    kp_blob, kp_row["noise_scale"],
                )

        obs_by_key: dict[tuple, tuple] = {}
        for camera_instance_id, frames in boxes.items():
            # A box without a body row cannot be compared; it is used only when the frame has no other.
            candidates = {
                frame: [b for b in by_box if "body" in by_box[b]] or list(by_box)[-1:]
                for frame, by_box in frames.items()
            }
            chosen = choose_boxes({
                frame: [body_keypoints.get((*b, frame)) for b in found]
                for frame, found in candidates.items()
            }, box_conf_min)
            for frame, found in candidates.items():
                index, by_confidence = chosen.get(frame, (0, False))
                if frame in chosen:
                    key = (person_name, found[index][0])
                    n, n_confidence = two_box_frames.get(key, (0, 0))
                    two_box_frames[key] = (n + 1, n_confidence + by_confidence)
                for source, row in frames[frame][found[index]].items():
                    obs_by_key[(camera_instance_id, frame, source)] = row

        if obs_by_key:
            session.executemany(
                "INSERT INTO pose_observations "
                "(sequence_id, camera_instance_id, video_frame, timestamp_s, "
                " person_id, source, detection_run_id, kp_blob, noise_scale) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                obs_by_key.values(),
            )
            _write_manifest(session, seq_id, pose_model, {key[2] for key in obs_by_key})

    # Persist the track→person mapping for future restore
    session.execute(
        "DELETE FROM detection_track_assignments WHERE detection_run_id = ?",
        (detection_run_id,),
    )
    session.executemany(
        "INSERT INTO detection_track_assignments "
        "(detection_run_id, shot_video_id, track_id, person_name, capture_person_id, "
        " subject_id, first_frame, last_frame) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (detection_run_id, a.shot_video_id, a.track_id,
             a.person_name, capture_person_ids[a.person_name],
             capture_person_ids[a.person_name], a.first_frame, a.last_frame)
            for a in assignments
        ],
    )

    session.commit()
    return FinaliseResult(seq_ids, two_box_frames)


#: What a segmentation-sourced run says when its masks gave no box of any person.
NO_PERSON_IN_MASKS = "No person was found in the masks; no person sequence was written."


def auto_assign_and_finalise(
    session: sqlite3.Connection,
    detection_run_id: str,
    shot_id: str,
    sync_config_id: str,
    persons_ordered: list[str],
    pose_model: str,
    notes: str = "",
    confidence_scale: float = 1.0,
) -> FinaliseResult:
    """Finalise a segmentation-sourced detection run with no manual
    stitcher pass, deriving track->person assignments directly from
    person_tracks instead of building them interactively.

    Works because a segmentation mask's per-person label is already a
    stable identity -- mask label i+1 maps to persons_ordered[i], the same
    convention MaskBoxSource uses when writing
    detections, so track_id (== mask label) -> person name is a pure
    lookup, not something that needs stitching across ambiguous YOLO
    tracks. See docs/roadmap/features/segmentation-reuse/
    segmentation-reuse-design.md, "Auto-assignment" (gap 3).

    A track_id outside persons_ordered's range (stray/corrupt data) is
    skipped rather than raising -- finalise_to_db still runs for whatever
    valid assignments remain.
    """
    track_rows = session.execute(
        "SELECT shot_video_id, track_id, first_frame, last_frame "
        "FROM person_tracks WHERE detection_run_id = ?",
        (detection_run_id,),
    ).fetchall()
    assignments = [
        TrackAssignment(
            shot_video_id=row["shot_video_id"],
            track_id=row["track_id"],
            person_name=persons_ordered[row["track_id"] - 1],
            first_frame=row["first_frame"],
            last_frame=row["last_frame"],
        )
        for row in track_rows
        if 1 <= row["track_id"] <= len(persons_ordered) and persons_ordered[row["track_id"] - 1]
    ]
    return finalise_to_db(
        session=session,
        detection_run_id=detection_run_id,
        shot_id=shot_id,
        sync_config_id=sync_config_id,
        assignments=assignments,
        pose_model=pose_model,
        notes=notes,
        confidence_scale=confidence_scale,
    )


def finalise_from_source_run(
    session: sqlite3.Connection,
    detection_run_id: str,
    source_run_id: str,
    pose_model: str,
    notes: str = "",
    confidence_scale: float = 1.0,
) -> FinaliseResult:
    """Finalise a run whose boxes came from *source_run_id* with that run's track-to-person assignments.

    The tracks of the new run are the source run's tracks, so its assignments apply unchanged. Returns the new
    sequence ids; [] (nothing finalised) when the source run has no assignments yet.
    """
    assignments = [
        TrackAssignment(r["shot_video_id"], r["track_id"], r["person_name"], r["first_frame"], r["last_frame"])
        for r in session.execute(
            "SELECT shot_video_id, track_id, person_name, first_frame, last_frame FROM detection_track_assignments"
            " WHERE detection_run_id = ?", (source_run_id,))
    ]
    if not assignments:
        return FinaliseResult([], {})
    run = session.execute("SELECT shot_id, sync_config_id FROM detection_runs WHERE id = ?", (detection_run_id,)).fetchone()
    return finalise_to_db(
        session=session, detection_run_id=detection_run_id, shot_id=run["shot_id"], sync_config_id=run["sync_config_id"],
        assignments=assignments, pose_model=pose_model, notes=notes, confidence_scale=confidence_scale,
    )


def _make_dot_mask_filter(
    session: sqlite3.Connection, seg_run_id: str, dilate_px: float,
) -> Callable[[str, int, bytes], bytes]:
    """Build a `_copy_region` blob filter that drops dot candidates falling
    outside a dilated version of *seg_run_id*'s person silhouette mask for
    that (camera, frame) -- see `finalise_object_to_db`'s own docstring for
    the rationale and caveats.

    Coordinates are mapped into the mask's own (possibly downscaled, see
    `posetrak.detection.box_sources.load_mask`) resolution rather than resizing the
    mask up to native resolution per frame -- cheaper, and exact up to the
    same nearest-neighbor rounding `cv2.resize(..., INTER_NEAREST)` would
    give, since a dilated label mask is binary either way.
    """
    from posetrak.db.seg_revisions import FrameIdentity, newest_closed_revision, require_frame_identity
    from posetrak.detection.box_sources import load_mask as _load_mask

    # The observations filtered here are numbered by video index (policy timing refuses masks).
    require_frame_identity(session, seg_run_id, FrameIdentity.VIDEO_INDEX)

    # One revision for the whole finalise, so a save made meanwhile cannot mix two states of the masks.
    revision = newest_closed_revision(session, seg_run_id)
    native_size_cache: dict[str, tuple[int, int] | None] = {}

    def native_size(svid: str) -> tuple[int, int] | None:
        if svid not in native_size_cache:
            row = session.execute(
                "SELECT file_path FROM capture_videos WHERE id = ?", (svid,)
            ).fetchone()
            size = None
            if row is not None:
                cap = cv2.VideoCapture(row["file_path"])
                try:
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                finally:
                    cap.release()
                if w > 0 and h > 0:
                    size = (w, h)
            native_size_cache[svid] = size
        return native_size_cache[svid]

    def dilated_mask(svid: str, frame_idx: int) -> np.ndarray | None:
        """Boolean mask, in its own (mask-resolution) shape, or None if no
        mask or native size is available for this (camera, frame).

        Not cached: _copy_region calls this at most once per (svid,
        frame_idx) already (one detection_keypoints row per key), so a
        cache would only ever store, never reuse -- pure memory growth,
        one full mask array retained per frame for the whole finalise call.
        A long multi-camera run (the sword's ~56s trial, ~27,500 dot rows)
        is exactly the case where that turned into real gigabytes and got
        the whole process killed for memory pressure.
        """
        mask = _load_mask(session, seg_run_id, svid, frame_idx, revision)
        size = native_size(svid)
        if mask is None or size is None:
            return None
        fw, _fh = size
        mh, mw = mask.shape
        radius = max(1, round(dilate_px * mw / fw))
        kernel = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
        return cv2.dilate((mask > 0).astype(np.uint8), kernel) > 0

    def blob_filter(svid: str, frame_idx: int, blob: bytes) -> bytes:
        from app.pose.db_cache import decode_dot_candidates

        arr = decode_dot_candidates(blob)
        if len(arr) == 0:
            return blob
        mask = dilated_mask(svid, frame_idx)
        size = native_size(svid)
        if mask is None or size is None:
            return blob  # no mask for this instant -- a "don't know", keep everything
        fw, fh = size
        mh, mw = mask.shape
        mx = np.clip((arr[:, 0] * (mw / fw)).astype(np.int64), 0, mw - 1)
        my = np.clip((arr[:, 1] * (mh / fh)).astype(np.int64), 0, mh - 1)
        kept = arr[mask[my, mx]]
        return struct.pack("<i", len(kept)) + kept.tobytes()

    return blob_filter


def finalise_object_to_db(
    session: sqlite3.Connection,
    detection_run_id: str,
    notes: str = "",
    dot_mask_seg_run_id: str | None = None,
    dot_mask_dilate_px: float = 150.0,
    timing_report=None,
) -> str:
    """Finalise a marker detection run into one `pose_observation_sequence`
    for its tracked object (marker-based-mocap design doc §4.3, §7.1).

    Unlike `finalise_to_db`, there is no stitching/track-assignment step:
    a marker detection run already has exactly one implicit subject
    (`track_id=0` throughout, "one prop = one track" — design §4.1), so
    this reads every camera's `detection_keypoints` directly and writes
    one sequence, automatically — the finalisation call itself *is* the
    only decision (an object has no pre-finalisation review step to make
    first, unlike a person's track-to-person stitching).

    Also writes the `pose_sequence_keypoints` manifest (design §4.3): each
    landmark's name and source, resolved from the run's own `config_json`
    (`marker_ids`, and the marker body definition's own marker names when
    known) — so the sequence is self-describing without needing to
    re-resolve the marker body definition later.

    Parameters
    ----------
    dot_mask_seg_run_id:
        When given, a `seg_quality_runs` id whose person silhouette masks
        are used to drop dot candidates that fall well outside a dilated
        version of it before they are copied into `pose_observations`
        (see `_make_dot_mask_filter`) — a heuristic aid for a prop held in
        hand, not a hard geometric constraint. `resolve_dot_assignment()`'s
        own Mahalanobis gating downstream is still what decides real
        correctness; this only reduces the background-noise candidate
        count it has to gate against. A frame with no stored mask for that
        instant keeps its candidates unfiltered.
    dot_mask_dilate_px:
        Dilation radius, in the *native* frame's own pixels, applied to
        the person silhouette before testing candidates against it — a
        handheld prop (e.g. a sword) extends well beyond the hand itself.

    Raises
    ------
    ValueError
        If *detection_run_id* is not a marker (`detector_type='aruco'`)
        run, or has no `capture_object_id` (only an object-bound run can
        be finalised this way — a standalone/scripted phase-1a run with
        no known object has nothing to attach the resulting sequence's
        identity to).
    RuntimeError
        If a sequence for this run already has tracking results and/or
        manual keypoint edits (same immutability guard as `finalise_to_db`).
    """
    from app.pose.db_cache import (
        DOT_REGION_TYPE,
        DOT_TRACK_ID,
        MARKER_REGION_TYPE,
        MARKER_TRACK_ID,
    )
    from app.setup.fiducial_markers import load_marker_body_yaml

    run = session.execute(
        "SELECT shot_id, sync_config_id, time_start_s, time_end_s, detector_type, "
        "       detector_model, config_json, capture_object_id "
        "FROM detection_runs WHERE id = ?",
        (detection_run_id,),
    ).fetchone()
    if run is None:
        raise ValueError(f"detection_runs row not found: {detection_run_id!r}")
    if run["detector_type"] not in ("aruco", "external_2d"):
        raise ValueError(
            f"detection run {detection_run_id!r} is a {run['detector_type']!r} run, "
            "not a marker or imported 2D run -- use finalise_to_db for pose detection runs"
        )
    if run["capture_object_id"] is None:
        raise ValueError(
            f"detection run {detection_run_id!r} has no capture_object_id -- only "
            "an object-bound run can be finalised into an object "
            "sequence; a standalone/scripted run has no object to attach one to"
        )

    shot_id = run["shot_id"]
    sync_config_id = run["sync_config_id"]
    from posetrak.db.sync_repository import SyncConfigRepository
    from posetrak.db.sync_repository import PolicyConfig
    repository = SyncConfigRepository(session)
    stored_timing = (repository.load_recording(sync_config_id)
                     if repository._header(sync_config_id)[1] == "policy-recording-map-v1"
                     else repository.load(sync_config_id))
    if isinstance(stored_timing, PolicyConfig):
        if dot_mask_seg_run_id is not None:
            raise ValueError("Policy marker finalisation cannot reuse unqualified ordinal-only masks")
        from posetrak.db.finalise_policy_markers import finalise_policy_markers
        result = finalise_policy_markers(session, detection_run_id, stored_timing, notes=notes)
        if timing_report is not None:
            timing_report(result)
        return result.sequence_id
    legacy_timing = SyncConfigRepository(session).load_legacy(
        sync_config_id,
        consumer='Object detection finalisation',
    )
    time_start_s = float(run["time_start_s"])
    time_end_s = float(run["time_end_s"])
    config = json.loads(run["config_json"] or "{}")
    marker_ids: list[str] = config.get("marker_ids") or []
    marker_body_definition_id = config.get("marker_body_definition_id")

    # Landmark names: prefer the marker body definition's own names
    # (survives even if a future run re-decodes the same physical markers
    # under different dictionary ids); fall back to the bare marker id
    # for a standalone run with no known body.
    marker_names: dict[str, str] = {}
    if marker_body_definition_id is not None:
        body_row = session.execute(
            "SELECT yaml_content FROM marker_body_definitions WHERE id = ?",
            (marker_body_definition_id,),
        ).fetchone()
        if body_row is not None and body_row["yaml_content"] is not None:
            marker_names = load_marker_body_yaml(body_row["yaml_content"]).marker_names

    landmark_names: list[str] = []
    for marker_id in marker_ids:
        name = marker_names.get(marker_id, marker_id)
        landmark_names.extend(f"{name}:c{i}" for i in range(4))

    # Same immutability guard as finalise_to_db -- refuse to blow away
    # real work rather than the FK violation an uncontrolled cascade used
    # to hit (see that function's own comment).
    existing_ids = [
        r[0] for r in session.execute(
            "SELECT id FROM pose_observation_sequences WHERE detection_run_id = ?",
            (detection_run_id,),
        )
    ]
    for sid in existing_ids:
        has_tracking = session.execute(
            "SELECT 1 FROM tracking_runs WHERE observation_sequence_id = ? LIMIT 1", (sid,)
        ).fetchone()
        has_edits = session.execute(
            "SELECT 1 FROM pose_observation_edits WHERE sequence_id = ? LIMIT 1", (sid,)
        ).fetchone()
        if has_tracking or has_edits:
            raise RuntimeError(
                f"Cannot re-finalise detection run {detection_run_id}: sequence {sid} "
                "already has tracking results and/or manual keypoint edits. Detection "
                "runs are immutable once tracked or edited -- create a new detection "
                "run instead of re-finalising this one."
            )
    for sid in existing_ids:
        session.execute(
            "DELETE FROM tracking_results WHERE run_id IN "
            "(SELECT id FROM tracking_runs WHERE observation_sequence_id = ?)", (sid,)
        )
        session.execute(
            "DELETE FROM tracking_obs_results WHERE run_id IN "
            "(SELECT id FROM tracking_runs WHERE observation_sequence_id = ?)", (sid,)
        )
        session.execute(
            "DELETE FROM tracking_runs WHERE observation_sequence_id = ?", (sid,)
        )
        session.execute("DELETE FROM pose_sequence_keypoints WHERE sequence_id = ?", (sid,))
        session.execute("DELETE FROM pose_observations WHERE sequence_id = ?", (sid,))
    session.execute(
        "DELETE FROM pose_observation_sequences WHERE detection_run_id = ?",
        (detection_run_id,),
    )

    seq_id = generate_id()
    session.execute(
        "INSERT INTO pose_observation_sequences "
        "(id, shot_id, sync_config_id, time_start_s, time_end_s, pose_model, notes, "
        " pixels_are_undistorted, detection_run_id) "
        "VALUES (?,?,?,?,?,?,?,0,?)",
        (seq_id, shot_id, sync_config_id, time_start_s, time_end_s,
         run["detector_model"], notes, detection_run_id),
    )
    if landmark_names:
        session.executemany(
            "INSERT INTO pose_sequence_keypoints (sequence_id, keypoint_idx, name, source) "
            "VALUES (?, ?, ?, ?)",
            [(seq_id, i, name, "aruco") for i, name in enumerate(landmark_names)],
        )

    # Build SyncTable + camera_instance_id lookup, same as finalise_to_db.
    rows = legacy_timing.records(
        (
            ('shot_video_id', 'shot_video_id'),
            ('video_frame', 'video_frame'),
            ('timestamp_s', 'timestamp_s'),
            ('actual_fps', 'actual_fps'),
        ),
    )
    points = [
        SyncPoint(
            camera_instance_id="", shot_video_id=r["shot_video_id"],
            video_frame=r["video_frame"], timestamp_s=r["timestamp_s"],
        )
        for r in rows
    ]
    fps_by_video = {r["shot_video_id"]: float(r["actual_fps"]) for r in rows}
    sync_table = SyncTable(points, fps_by_video)

    sv_rows = session.execute(
        "SELECT id, camera_instance_id FROM capture_videos WHERE shot_id = ?", (shot_id,)
    ).fetchall()
    camera_by_svid = {r["id"]: r["camera_instance_id"] for r in sv_rows}

    def _copy_region(
        track_id: int, region_type: str, source: str,
        blob_filter: Callable[[str, int, bytes], bytes] | None = None,
    ) -> None:
        """Copy every detection_keypoints row for one (track_id, region_type)
        into pose_observations under the given source -- same call shape
        for 'markers' and 'dots' (dot-assignment-architecture-design.md §3:
        the finalisation copy loop needs no dots-specific code path, just
        another region_type/source value). *blob_filter*, when given, gets
        a chance to replace each row's raw blob before it is copied (used
        by the dots region's optional mask-based candidate filter)."""
        kp_rows = session.execute(
            "SELECT shot_video_id, video_frame, keypoints, noise_scale FROM detection_keypoints "
            "WHERE detection_run_id = ? AND track_id = ? AND region_type = ? "
            "ORDER BY shot_video_id, video_frame",
            (detection_run_id, track_id, region_type),
        ).fetchall()

        obs_rows = []
        for kp_row in kp_rows:
            camera_instance_id = camera_by_svid.get(kp_row["shot_video_id"])
            if camera_instance_id is None:
                continue
            frame_idx = int(kp_row["video_frame"])
            timestamp_s = sync_table.frame_to_global_time(frame_idx, kp_row["shot_video_id"])
            if timestamp_s is None:
                continue
            blob = bytes(kp_row["keypoints"])
            if blob_filter is not None:
                blob = blob_filter(kp_row["shot_video_id"], frame_idx, blob)
            obs_rows.append((
                seq_id, camera_instance_id, frame_idx, timestamp_s,
                0,  # person_id column, repurposed as "the object" -- always 0, one
                    # subject per sequence (or, for dots, the scene-wide placeholder
                    # SessionReader::load_unlabeled_candidates() ignores anyway)
                source, detection_run_id, blob, kp_row["noise_scale"],
            ))
        if obs_rows:
            session.executemany(
                "INSERT INTO pose_observations "
                "(sequence_id, camera_instance_id, video_frame, timestamp_s, "
                " person_id, source, detection_run_id, kp_blob, noise_scale) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                obs_rows,
            )

    _copy_region(MARKER_TRACK_ID, MARKER_REGION_TYPE, "markers")
    # Anonymous reflective-dot candidates (dot-assignment-architecture-design.md):
    # present only for a run that had detect_dots_for_cameras enabled for at
    # least one camera (MarkerDetectionPipeline) -- a no-op copy otherwise, since
    # _copy_region's own query simply finds no rows.
    dot_filter = (
        _make_dot_mask_filter(session, dot_mask_seg_run_id, dot_mask_dilate_px)
        if dot_mask_seg_run_id is not None else None
    )
    _copy_region(DOT_TRACK_ID, DOT_REGION_TYPE, "dots", blob_filter=dot_filter)

    session.commit()
    return seq_id
