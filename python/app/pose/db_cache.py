# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""db_cache.py — Read/write helpers for detection pipeline DB tables."""
from __future__ import annotations

import datetime
import json
import sqlite3
import struct
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from posetrak.analysis.decoder_configuration import (
    DecoderConfiguration,
    require_decoder_configuration,
)
from posetrak.db.db import generate_id
from posetrak.db.run_names import detection_run_kind, next_detection_run_name
from posetrak.detection import stage_timing as st
from posetrak.detection.kp_candidates import PersonLinker, TrackletIds, decode_kp_candidates_blob, encode_kp_candidates_blob
from posetrak.db.observation_merge import (
    BODY_SOURCE,
    apply_edit,
    full_width,
    widen,
    infer_body_width,
    merge_observation_sources,
    pad_to_common_width,
)
from posetrak.db.run_status import touch_progress

_CROP_JPEG_QUALITY = 75
_CROP_TARGET_HEIGHT = 240
_CROP_MARGIN = 0.20  # fraction of bbox dimension added on each side


# ---------------------------------------------------------------------------
# Detection run
# ---------------------------------------------------------------------------

@dataclass
class DetectionRunInfo:
    id: str
    shot_id: str
    sync_config_id: str
    time_start_s: float
    time_end_s: float
    detector_model: str
    pose_model: str
    detector_version: str
    pose_version: str
    detector_conf: float
    pose_conf_threshold: float
    pose_input_width: int
    pose_input_height: int
    status: str
    created_at: str
    completed_at: str | None


def create_detection_run(
    session: sqlite3.Connection,
    shot_id: str,
    sync_config_id: str,
    time_start_s: float,
    time_end_s: float,
    detector_model: str,
    pose_model: str,
    trial_id: str | None = None,
    detector_version: str = "",
    pose_version: str = "",
    detector_conf: float = 0.3,
    pose_conf_threshold: float = 0.3,
    pose_input_width: int = 0,
    pose_input_height: int = 0,
    detector_type: str = "pose",
    config_json: str | None = None,
    seg_quality_run_id: str | None = None,
    seg_revision: int | None = None,
    source_detection_run_id: str | None = None,
) -> str:
    run_id = generate_id()
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    name = next_detection_run_name(session, shot_id, trial_id, detection_run_kind(detector_type, config_json))
    if trial_id:
        # Before the insert: the new run must not count as the trial's earlier work.
        from posetrak.db.trial_sync import TimingChoiceRequired, pin_trial_timing
        try:
            pin_trial_timing(session, trial_id, sync_config_id)
        except TimingChoiceRequired:
            pass    # the trial's runs disagree; the run is made on the timing it was given and nothing is pinned
    session.execute(
        "INSERT INTO detection_runs "
        "(id, shot_id, sync_config_id, trial_id, time_start_s, time_end_s, "
        " detector_model, pose_model, detector_version, pose_version, "
        " detector_conf, pose_conf_threshold, "
        " pose_input_width, pose_input_height, status, created_at, "
        " detector_type, config_json, seg_quality_run_id, seg_revision, source_detection_run_id, name) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'running',?,?,?,?,?,?,?)",
        (run_id, shot_id, sync_config_id, trial_id, time_start_s, time_end_s,
         detector_model, pose_model, detector_version, pose_version,
         detector_conf, pose_conf_threshold,
         pose_input_width, pose_input_height, now,
         detector_type, config_json, seg_quality_run_id, seg_revision, source_detection_run_id, name),
    )
    session.commit()
    return run_id


def create_marker_detection_run(
    session: sqlite3.Connection,
    shot_id: str,
    sync_config_id: str,
    time_start_s: float,
    time_end_s: float,
    dictionary: str,
    marker_ids: list[str],
    min_marker_perimeter_rate: float | None = None,
    frame_step: int = 1,
    trial_id: str | None = None,
    capture_object_id: str | None = None,
    marker_body_definition_id: str | None = None,
    dot_detection_config: dict | None = None,
    decoder_configuration: DecoderConfiguration | None = None,
    seg_quality_run_id: str | None = None,
    seg_revision: int | None = None,
) -> str:
    """Create a detection_runs row for an ArUco marker detection pass.

    The standalone case gives *dictionary*/*marker_ids* directly, with no
    `marker_body_definitions`/`capture_objects` row involved
    (marker-mocap-design.md §7.1). `MarkerDetectionPipeline` driven through
    `load_pipeline_for_capture_object` additionally passes
    *capture_object_id* and *marker_body_definition_id* once a real
    object/registered body drives the run. `config_json`'s
    `marker_ids` is the corner-blob decode key for `detection_keypoints`
    (§4.1) in both cases: a run's coded-marker corner slots are ordered
    list-position-major by this list, so re-deriving the blob layout later
    only ever needs this one field, not a second lookup -- even for a
    marker-body-driven run, where *dictionary* itself is only a best-effort
    single value (a body spanning more than one ArUco dictionary has no one
    right answer for it; the per-marker dictionaries live in the marker
    body definition itself, reachable via `marker_body_definition_id`).

    `capture_object_id` also becomes `detection_runs.capture_object_id`
    (not just a `config_json` field) so a run's object is directly
    queryable -- `config_json.marker_ids` alone can't disambiguate two
    `capture_objects` rows that reference the *same* marker body
    definition (e.g. two physically-identical props in one capture),
    mirroring why `tracking_run_persons.capture_object_id` (design §4.2)
    is an explicit column rather than left as convention.

    `dot_detection_config`, when given, is recorded verbatim under
    `config_json["dot_detection"]` -- whatever dot-detection settings
    (`MarkerDetectionPipeline`'s `dot_bg_subtract`/`dot_max_saturation`/
    `dot_bg_sample_count`) were actually used for this run,
    purely for later inspection/reproducibility, the same way every other
    detector setting above is recorded.
    """
    config = {
        "dictionary": dictionary,
        "marker_ids": list(marker_ids),
        "min_marker_perimeter_rate": min_marker_perimeter_rate,
        "frame_step": frame_step,
    }
    if decoder_configuration is not None:
        config["native_decoder"] = require_decoder_configuration(
            decoder_configuration
        ).audit()
    if marker_body_definition_id is not None:
        config["marker_body_definition_id"] = marker_body_definition_id
    if capture_object_id is not None:
        config["capture_object_id"] = capture_object_id
    if dot_detection_config is not None:
        # Recorded here (not a separate table) for the same reason every other
        # detector setting above is -- so a run can be inspected/reproduced later.
        # See dot_blob_detector.py's docstring for what these settings mean.
        config["dot_detection"] = dot_detection_config
    run_id = create_detection_run(
        session,
        shot_id=shot_id,
        sync_config_id=sync_config_id,
        time_start_s=time_start_s,
        time_end_s=time_end_s,
        detector_model=f"aruco:{dictionary}",
        pose_model="",  # no pose model for a marker run; NOT NULL, so "" not NULL
        trial_id=trial_id,
        detector_type="aruco",
        config_json=json.dumps(config),
        seg_quality_run_id=seg_quality_run_id,
        seg_revision=seg_revision,
    )
    if capture_object_id is not None:
        session.execute(
            "UPDATE detection_runs SET capture_object_id = ? WHERE id = ?",
            (capture_object_id, run_id),
        )
        session.commit()
    return run_id


def mark_run_complete(session: sqlite3.Connection, run_id: str, status: str = "complete") -> None:
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    session.execute(
        "UPDATE detection_runs SET status=?, completed_at=? WHERE id=?",
        (status, now, run_id),
    )
    session.execute("DELETE FROM run_progress WHERE run_id = ?", (run_id,))
    session.commit()


def list_detection_runs(
    session: sqlite3.Connection, shot_id: str
) -> list[dict]:
    rows = session.execute(
        "SELECT id, detector_model, pose_model, time_start_s, time_end_s, "
        "       status, created_at, completed_at "
        "FROM detection_runs WHERE shot_id=? ORDER BY created_at DESC",
        (shot_id,),
    ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Per-frame detection batch writer
# ---------------------------------------------------------------------------

_BATCH_SIZE = 200


def _encode_crop(img: "np.ndarray", bbox: tuple) -> "tuple[bytes, int, int, int, int, int, int] | None":
    """Crop *img* by *bbox* (cx, cy, w, h) with margin and return
    (jpeg, jpeg_w, jpeg_h, src_x, src_y, src_w, src_h).

    src_* are the crop coordinates in the original full-resolution frame
    before any JPEG downscale.
    """
    cx, cy, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    mx, my = w * _CROP_MARGIN, h * _CROP_MARGIN
    x1 = max(0, int(cx - w / 2 - mx))
    y1 = max(0, int(cy - h / 2 - my))
    x2 = min(img.shape[1], int(cx + w / 2 + mx))
    y2 = min(img.shape[0], int(cy + h / 2 + my))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = img[y1:y2, x1:x2]
    src_w, src_h = x2 - x1, y2 - y1
    if crop.shape[0] > _CROP_TARGET_HEIGHT:
        scale = _CROP_TARGET_HEIGHT / crop.shape[0]
        crop = cv2.resize(crop, (int(crop.shape[1] * scale), _CROP_TARGET_HEIGHT))
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, _CROP_JPEG_QUALITY])
    if not ok:
        return None
    return buf.tobytes(), crop.shape[1], crop.shape[0], x1, y1, src_w, src_h


KP_CANDIDATES_REGION = "kp_candidates"


def _first_free_tracklet_id(session: sqlite3.Connection, run_id: str, shot_video_id: str) -> TrackletIds:
    """Tracklet ids of a camera continue after the ones the run already holds (a refreshed or resumed run)."""
    highest = -1
    for (blob,) in session.execute(
            "SELECT keypoints FROM detection_keypoints WHERE detection_run_id=? AND shot_video_id=? AND region_type=?",
            (run_id, shot_video_id, KP_CANDIDATES_REGION)):
        table = decode_kp_candidates_blob(bytes(blob))
        if len(table):
            highest = max(highest, int(table[:, 5].max()))
    return TrackletIds(highest + 1)


class DetectionBatchWriter:
    """Accumulates detection rows and flushes to DB in batches."""

    def __init__(
        self,
        session: sqlite3.Connection,
        detection_run_id: str,
        shot_video_id: str,
        pose_input_width: int,
        candidates=None,      # CandidateOptions: also write and link the keypoint candidates of the pose results
    ) -> None:
        self._session = session
        self._run_id = detection_run_id
        self._svid = shot_video_id
        self._pose_input_width = pose_input_width
        self._candidates = candidates
        self._linkers: dict[int, PersonLinker] = {}
        self._tracklet_ids = _first_free_tracklet_id(session, detection_run_id, shot_video_id) if candidates else None
        self._det_rows: list[tuple] = []
        self._kp_rows: list[tuple] = []
        self._crop_rows: list[tuple] = []
        # track_id -> (first_frame, last_frame)
        self._track_spans: dict[int, tuple[int, int]] = {}

    def add_frame(
        self,
        video_frame: int,
        detections,           # list[PersonDetection]
        pose_results,         # list[PoseResult]
        model_name: str,
        img: np.ndarray | None = None,  # BGR frame for crop storage
    ) -> None:
        kp_by_track = {pr.track_id: pr.keypoints for pr in pose_results}
        pose_noise_scale = {pr.track_id: pr.noise_scale for pr in pose_results if pr.noise_scale is not None}
        candidates_by_track = {pr.track_id: pr.candidates for pr in pose_results if pr.candidates is not None}

        for det in detections:
            self._det_rows.append((
                self._run_id, self._svid, video_frame,
                det.track_id, "full_body", model_name,
                float(det.bbox[0]), float(det.bbox[1]),
                float(det.bbox[2]), float(det.bbox[3]),
                float(det.confidence),
            ))

            if det.track_id in kp_by_track:
                kp = kp_by_track[det.track_id]
                noise_scale = pose_noise_scale.get(det.track_id)
                if noise_scale is None and self._pose_input_width > 0:
                    noise_scale = float(det.bbox[2]) / self._pose_input_width
                self._kp_rows.append((
                    self._run_id, self._svid, video_frame,
                    det.track_id, "full_body",
                    kp.astype(np.float32).tobytes(),
                    noise_scale,
                ))

            if self._candidates is not None and det.track_id in candidates_by_track:
                self._add_candidates(video_frame, det, candidates_by_track[det.track_id], pose_noise_scale.get(det.track_id))

            if img is not None:
                with st.stage("preview_encode"):
                    result = _encode_crop(img, det.bbox)
                if result is not None:
                    jpeg, wpx, hpx, src_x, src_y, src_w, src_h = result
                    self._crop_rows.append((
                        self._svid, video_frame, "person_crop",
                        det.track_id, "full_body", wpx, hpx, jpeg, self._run_id,
                        src_x, src_y, src_w, src_h,
                    ))

            first, last = self._track_spans.get(det.track_id, (video_frame, video_frame))
            self._track_spans[det.track_id] = (min(first, video_frame), max(last, video_frame))

        if len(self._det_rows) >= _BATCH_SIZE:
            self._flush()

    def _add_candidates(self, video_frame: int, det, table: np.ndarray, noise_scale: float | None) -> None:
        """Link a person's candidates to the earlier frames' and queue the ``kp_candidates`` row."""
        linker = self._linkers.get(det.track_id)
        if linker is None:
            linker = self._linkers[det.track_id] = PersonLinker(
                self._tracklet_ids, self._candidates.max_gap_frames, self._candidates.gate_box_frac)
        with st.stage("candidate_link"):
            tracklets = linker.link(video_frame, table, float(max(det.bbox[2], det.bbox[3])))
        blob = encode_kp_candidates_blob(table[:, 0], table[:, 1], table[:, 2], table[:, 3], table[:, 4], tracklets)
        self._kp_rows.append((self._run_id, self._svid, video_frame, det.track_id, KP_CANDIDATES_REGION, blob, noise_scale))

    def add_hand_rows(self, video_frame: int, track_id: int, rows) -> None:
        """Refined hand keypoints of a person: ``(region_type, hand_kp[21, 3], noise_scale)`` rows."""
        for region_type, hand_kp, noise_scale in rows:
            self._kp_rows.append((
                self._run_id, self._svid, video_frame, track_id, region_type,
                hand_kp.astype(np.float32).tobytes(), noise_scale,
            ))

    def _flush(self) -> None:
        with st.stage("db_write"):
            self._flush_rows()

    def _flush_rows(self) -> None:
        if self._det_rows:
            self._session.executemany(
                "INSERT OR REPLACE INTO person_detections "
                "(detection_run_id, shot_video_id, video_frame, track_id, region_type, "
                " model_name, bbox_x, bbox_y, bbox_w, bbox_h, confidence) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                self._det_rows,
            )
            self._det_rows.clear()
        if self._kp_rows:
            self._session.executemany(
                "INSERT OR REPLACE INTO detection_keypoints "
                "(detection_run_id, shot_video_id, video_frame, track_id, region_type, "
                " keypoints, noise_scale) "
                "VALUES (?,?,?,?,?,?,?)",
                self._kp_rows,
            )
            self._kp_rows.clear()
        if self._crop_rows:
            self._session.executemany(
                "INSERT OR REPLACE INTO frame_cache_entries "
                "(shot_video_id, frame_idx, cache_type, track_id, region_type, "
                " width_px, height_px, image_data, detection_run_id, "
                " src_x, src_y, src_w, src_h) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                self._crop_rows,
            )
            self._crop_rows.clear()
        touch_progress(self._session, self._run_id)
        self._session.commit()

    def finalise(self) -> None:
        """Flush remaining rows and write track spans."""
        self._flush()
        rows = [
            (generate_id(), self._run_id, self._svid, tid, first, last)
            for tid, (first, last) in self._track_spans.items()
        ]
        if rows:
            self._session.executemany(
                "INSERT OR REPLACE INTO person_tracks "
                "(id, detection_run_id, shot_video_id, track_id, first_frame, last_frame) "
                "VALUES (?,?,?,?,?,?)",
                rows,
            )
            self._session.commit()


# ---------------------------------------------------------------------------
# Coded-marker (ArUco) keypoint writer
# ---------------------------------------------------------------------------

MARKER_TRACK_ID = 0       # one prop = one track (aruco-prop-tracking-design.md)
MARKER_REGION_TYPE = "markers"

# The tracker's measurement noise splits into two independent pieces
# (Observation::measurement_noise_std(ep, ec) = ep*crop_scale + ec):
# ep ("pose_noise_std") is the detection algorithm's own localization error,
# scaled by crop_scale -- how much the algorithm's fixed input resolution
# was stretched to cover the real-world crop, so a farther/bigger bbox
# means more real pixels of error per network-input pixel. ec
# ("calib_noise_std") is camera-specific error (extrinsics inaccuracy,
# autofocus drift affecting intrinsics, ...) that applies regardless of
# detection method. A coded ArUco corner is found by direct sub-pixel
# corner refinement on the full-resolution frame -- there is no
# fixed-input-resolution network stage for crop_scale to describe, and the
# corner-finding error itself is negligible next to ec -- so crop_scale
# should be ~0 for markers (letting ec alone dominate), not the person
# pipeline's 1.0 default. Reusing that default would apply the full ep
# contribution meant for a markerless pose network, under-trusting
# sub-pixel-precise corners relative to a ~5-25px interpolated keypoint.
_MARKER_CROP_SCALE = 0.0


class MarkerKeypointWriter:
    """Accumulates coded-marker corner rows and flushes to DB in batches.

    Fixed-slot layout per marker-mocap-design.md §4.1: one row per (frame,
    camera), track_id=0, region_type='markers'. The blob is
    float32[4 * len(marker_ids), 3] (x, y, confidence), ordered
    list-position-major by *marker_ids* with corners 0-3 within each
    marker (real ``cv2.aruco`` corner order -- see
    ``fiducial_markers.ArucoDetector``'s own docstring). A marker not seen
    in a given frame keeps NaN x/y and confidence 0 at its slot -- exactly
    an occluded keypoint, so the same NaN-handling code paths used for pose
    keypoints apply unchanged.
    """

    def __init__(
        self,
        session: sqlite3.Connection,
        detection_run_id: str,
        shot_video_id: str,
        marker_ids: list[str],
    ) -> None:
        self._session = session
        self._run_id = detection_run_id
        self._svid = shot_video_id
        self._marker_ids = list(marker_ids)
        self._slot_of = {mid: i for i, mid in enumerate(self._marker_ids)}
        self._rows: list[tuple] = []

    def add_frame(self, video_frame: int, detections: list) -> None:
        """*detections* is the ``ArucoDetector.detect()`` result for this frame."""
        n = len(self._marker_ids)
        kp = np.full((4 * n, 3), np.nan, dtype=np.float32)
        kp[:, 2] = 0.0  # confidence -- overwritten to 1.0 per corner actually seen
        for det in detections:
            slot = self._slot_of.get(det.marker_id)
            if slot is None:
                continue  # a marker outside this prop's configured id list -- ignore
            for corner in det.corners:
                idx = slot * 4 + corner.corner_index
                kp[idx, 0] = corner.px
                kp[idx, 1] = corner.py
                kp[idx, 2] = 1.0
        self._rows.append((
            self._run_id, self._svid, video_frame, MARKER_TRACK_ID, MARKER_REGION_TYPE,
            kp.tobytes(), _MARKER_CROP_SCALE,
        ))
        if len(self._rows) >= _BATCH_SIZE:
            self._flush()

    def _flush(self) -> None:
        if self._rows:
            self._session.executemany(
                "INSERT OR REPLACE INTO detection_keypoints "
                "(detection_run_id, shot_video_id, video_frame, track_id, region_type, "
                " keypoints, noise_scale) "
                "VALUES (?,?,?,?,?,?,?)",
                self._rows,
            )
            self._rows.clear()
            touch_progress(self._session, self._run_id)
            self._session.commit()

    def finalise(self) -> None:
        """Flush remaining rows."""
        self._flush()


# ---------------------------------------------------------------------------
# Anonymous reflective-dot candidate writer -- see
# docs/roadmap/features/marker-based-mocap/dot-assignment-architecture-design.md
# ---------------------------------------------------------------------------

DOT_TRACK_ID = 0       # dots are scene-wide, not tied to any one tracked
                       # subject -- reuses the "one implicit subject" slot
                       # MARKER_TRACK_ID already established for this table.
DOT_REGION_TYPE = "dots"

# Same reasoning as _MARKER_CROP_SCALE above: a dot's centroid comes from
# thresholding + connected components directly on the full-resolution frame,
# not a fixed-input-resolution network's output, so there is no crop_scale
# to describe -- letting Observation::measurement_noise_std()'s calibration
# term (ec) alone dominate, rather than double-counting a pose-network-style
# detection error that doesn't apply here.
_DOT_CROP_SCALE = 0.0

# px, py, area, compactness, major_axis_px, minor_axis_px, dir_x, dir_y,
# tracklet_id -- see encode_dot_candidates() for the blob layout these are
# packed into.
_DOT_CANDIDATE_FLOATS = 9


def encode_dot_candidates(candidates: list) -> bytes:
    """Encode one frame's dot_blob_detector.BlobCandidate list into the
    'dots' blob format: a little-endian int32 candidate count, followed by
    float32[count, 9] (px, py, area, compactness, major_axis_px,
    minor_axis_px, dir_x, dir_y, tracklet_id). The major/minor axis pair
    `resolve_dot_assignment()` (dot_assignment.cpp) uses to inflate a
    motion-blur streak's measurement noise; dir_x/dir_y is the streak's own
    (canonicalized, direction-ambiguous) unit axis (see
    dot_blob_detector.py), feeding the streak-velocity design
    (docs/roadmap/features/marker-based-mocap/streak-velocity-design.md);
    tracklet_id (dot_tracklet.py) is a per-camera frame-to-frame identity
    `resolve_dot_assignment()` uses to relax its own assignment gate for a
    candidate continuing an already-established track -- stored as a float
    (exact for any realistic per-capture tracklet count, well under 2^24) to
    keep this one flat float32 array rather than a mixed-type layout.

    Explicitly versioned via a leading count field, rather than inferring
    N from raw byte length the way the original float32[N,4] format did:
    byte-length inference is genuinely ambiguous once the per-candidate
    width changes -- some real candidate counts make an old-format blob's
    length also land on an exact multiple of a new, wider stride, decoding
    as a different (wrong) N silently rather than failing loudly. A count
    prefix removes the ambiguity outright, at the cost of earlier layouts
    (float32[N,4], [N,6] and [N,8]) no longer being decodable. They are not
    migrated: a run written in an older layout is re-detected.
    """
    arr = np.array(
        [(c.cx, c.cy, c.area, c.compactness, c.major_axis_px, c.minor_axis_px,
          c.dir_x, c.dir_y, c.tracklet_id)
         for c in candidates],
        dtype=np.float32,
    ).reshape(len(candidates), _DOT_CANDIDATE_FLOATS)
    return struct.pack("<i", len(candidates)) + arr.tobytes()


def decode_dot_candidates(blob: bytes) -> np.ndarray:
    """Decode a 'dots' blob (see encode_dot_candidates()) -> float32[N, 9]."""
    if len(blob) < 4:
        raise ValueError(f"dot candidate blob too short: {len(blob)} bytes")
    (n,) = struct.unpack_from("<i", blob, 0)
    expected_bytes = 4 + n * _DOT_CANDIDATE_FLOATS * 4
    if n < 0 or len(blob) != expected_bytes:
        raise ValueError(
            f"dot candidate blob malformed, or written in an older "
            f"format: header says {n} candidates ({expected_bytes} "
            f"bytes expected), got {len(blob)} bytes -- re-run detection"
        )
    return np.frombuffer(blob, dtype=np.float32, offset=4).reshape(n, _DOT_CANDIDATE_FLOATS)


class DotCandidateWriter:
    """Accumulates anonymous reflective-dot candidate rows and flushes to DB
    in batches.

    Unlike MarkerKeypointWriter's fixed-slot layout, a frame's candidate
    count is whatever the detector actually found (dot-assignment-
    architecture-design.md §3) -- see encode_dot_candidates() for the blob
    layout. Always writes a row even when N=0, so "this frame was
    processed and saw nothing" stays distinguishable from "this frame was
    never processed" -- the same reasoning MarkerKeypointWriter's
    always-write-a-row behavior follows.
    """

    def __init__(
        self,
        session: sqlite3.Connection,
        detection_run_id: str,
        shot_video_id: str,
    ) -> None:
        self._session = session
        self._run_id = detection_run_id
        self._svid = shot_video_id
        self._rows: list[tuple] = []

    def add_frame(self, video_frame: int, candidates: list) -> None:
        """*candidates* is the ``dot_blob_detector.detect_blobs()`` result
        for this frame (a list of ``BlobCandidate``)."""
        self._rows.append((
            self._run_id, self._svid, video_frame, DOT_TRACK_ID, DOT_REGION_TYPE,
            encode_dot_candidates(candidates), _DOT_CROP_SCALE,
        ))
        if len(self._rows) >= _BATCH_SIZE:
            self._flush()

    def _flush(self) -> None:
        if self._rows:
            self._session.executemany(
                "INSERT OR REPLACE INTO detection_keypoints "
                "(detection_run_id, shot_video_id, video_frame, track_id, region_type, "
                " keypoints, noise_scale) "
                "VALUES (?,?,?,?,?,?,?)",
                self._rows,
            )
            self._rows.clear()
            self._session.commit()

    def finalise(self) -> None:
        """Flush remaining rows."""
        self._flush()


def read_dot_candidates_for_run(
    session: sqlite3.Connection,
    detection_run_id: str,
    shot_video_id: str,
) -> dict[int, np.ndarray]:
    """Return {video_frame: float32[N, 6]} for a dot-candidate detection run.

    See decode_dot_candidates() for the blob layout.
    """
    rows = session.execute(
        "SELECT video_frame, keypoints FROM detection_keypoints "
        "WHERE detection_run_id=? AND shot_video_id=? AND track_id=? AND region_type=? "
        "ORDER BY video_frame",
        (detection_run_id, shot_video_id, DOT_TRACK_ID, DOT_REGION_TYPE),
    ).fetchall()
    return {row["video_frame"]: decode_dot_candidates(bytes(row["keypoints"])) for row in rows}


def read_marker_keypoints_for_run(
    session: sqlite3.Connection,
    detection_run_id: str,
    shot_video_id: str,
) -> dict[int, np.ndarray]:
    """Return {video_frame: float32[4*n_markers, 3]} for a coded-marker run."""
    rows = session.execute(
        "SELECT video_frame, keypoints FROM detection_keypoints "
        "WHERE detection_run_id=? AND shot_video_id=? AND track_id=? AND region_type=? "
        "ORDER BY video_frame",
        (detection_run_id, shot_video_id, MARKER_TRACK_ID, MARKER_REGION_TYPE),
    ).fetchall()
    result = {}
    for row in rows:
        kp_bytes = bytes(row["keypoints"])
        n = len(kp_bytes) // (3 * 4)
        result[row["video_frame"]] = np.frombuffer(kp_bytes, dtype=np.float32).reshape(n, 3)
    return result


def read_detections_for_run(
    session: sqlite3.Connection,
    detection_run_id: str,
    shot_video_id: str,
) -> list[dict]:
    """Return all detection rows for one camera in a run, ordered by frame."""
    rows = session.execute(
        "SELECT video_frame, track_id, bbox_x, bbox_y, bbox_w, bbox_h, confidence "
        "FROM person_detections "
        "WHERE detection_run_id=? AND shot_video_id=? "
        "ORDER BY video_frame, track_id",
        (detection_run_id, shot_video_id),
    ).fetchall()
    return [dict(r) for r in rows]


def read_keypoints_for_run(
    session: sqlite3.Connection,
    detection_run_id: str,
    shot_video_id: str,
    track_id: int,
) -> dict[int, np.ndarray]:
    """Return {video_frame: keypoints float32[N,3]} for one track."""
    rows = session.execute(
        "SELECT video_frame, keypoints FROM detection_keypoints "
        "WHERE detection_run_id=? AND shot_video_id=? AND track_id=? "
        "AND region_type='full_body' ORDER BY video_frame",
        (detection_run_id, shot_video_id, track_id),
    ).fetchall()
    result = {}
    for row in rows:
        kp_bytes = bytes(row["keypoints"])
        n = len(kp_bytes) // (3 * 4)  # float32, 3 values per kp
        result[row["video_frame"]] = np.frombuffer(kp_bytes, dtype=np.float32).reshape(n, 3)
    return result


def read_observations_with_edits(
    session: sqlite3.Connection,
    sequence_id: str,
    camera_instance_id: str,
    primary_source: str = BODY_SOURCE,
) -> dict[int, np.ndarray]:
    """Return {video_frame: float32[N,3]} for one camera, with pose_observation_edits applied.

    Each frame's keypoint array matches the float32[N,3] format used in
    pose_observations.kp_blob.  If a frame has rows from multiple detection
    sources (e.g. 'body' plus refined 'hand_l'/'hand_r' passes), they are
    merged first via observation_merge.merge_observation_sources.  Edited
    slots (bit set in kp_mask) have their x/y replaced by the edit values;
    if the edit marks a keypoint as outlier (is_outlier != 0) its confidence
    is zeroed.

    *primary_source* (default `BODY_SOURCE`) names the source this
    sequence's single "real" row uses as its base layer -- pass a
    sequence's own source (e.g. 'markers' for a marker-based-mocap object
    sequence) when it isn't 'body', so that sequence's row is correctly
    treated as the base layer instead of a same-width zero body silently
    overwriting it once any edit exists (see `merge_observation_sources`'s
    docstring).

    Rows with source `DOT_REGION_TYPE` ('dots') are excluded: they hold
    anonymous reflective-dot candidates in a different blob layout
    (float32[N,4]: px, py, area, compactness -- see `DotCandidateWriter`),
    not the float32[N,3] named-keypoint layout every other source uses.
    They aren't part of the per-subject keypoint display/edit this
    function serves.
    """
    obs_rows = session.execute(
        "SELECT video_frame, source, kp_blob FROM pose_observations"
        " WHERE sequence_id = ? AND camera_instance_id = ? AND source NOT IN (?, ?)"
        " ORDER BY video_frame",
        (sequence_id, camera_instance_id, DOT_REGION_TYPE, KP_CANDIDATES_REGION),
    ).fetchall()
    if not obs_rows:
        return {}

    by_frame: dict[int, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for row in obs_rows:
        kp = np.frombuffer(bytes(row["kp_blob"]), dtype=np.float32).reshape(-1, 3).copy()
        by_frame[row["video_frame"]].append((row["source"], kp))

    edit_rows = session.execute(
        "SELECT video_frame, kp_blob, kp_mask FROM pose_observation_edits"
        " WHERE sequence_id = ? AND camera_instance_id = ?"
        " ORDER BY video_frame",
        (sequence_id, camera_instance_id),
    ).fetchall()
    edits: dict[int, tuple[np.ndarray, bytes]] = {
        r["video_frame"]: (
            np.frombuffer(bytes(r["kp_blob"]), dtype=np.float32).reshape(-1, 3),
            bytes(r["kp_mask"]),
        )
        for r in edit_rows
    }

    default_width = infer_body_width(by_frame.values(), primary_source=primary_source)
    if default_width is None and edits:
        default_width = next(iter(edits.values()))[0].shape[0]

    result: dict[int, np.ndarray] = {}
    for frame, rows in by_frame.items():
        kp = merge_observation_sources(rows, default_width=default_width, primary_source=primary_source)
        if kp is None:
            # No primary-source row for this frame and no other frame in
            # this camera had one either (default_width also came up
            # empty) -- nothing establishes the true width, so fall back
            # to whichever row is
            # present rather than dropping the frame.
            kp = rows[0][1]
        result[frame] = kp
    pad_to_common_width(result)
    width = full_width(default_width or 0, primary_source)
    for frame, kp in result.items():
        kp = widen(kp, width)
        result[frame] = apply_edit(kp, *edits[frame]) if frame in edits else kp

    # Include ghost frames: edit rows with no backing pose_observations row.
    for frame, (edit_kp, mask) in edits.items():
        if frame in result:
            continue
        base = np.zeros((max(width, edit_kp.shape[0]), 3), dtype=np.float32)  # all-zero confidence
        result[frame] = apply_edit(base, edit_kp, mask)

    return result


def write_observation_edit(
    session: sqlite3.Connection,
    sequence_id: str,
    camera_instance_id: str,
    video_frame: int,
    kp: np.ndarray,
    kp_mask: bytes,
) -> None:
    """Upsert one pose_observation_edits row.

    Parameters
    ----------
    kp:
        float32[N,3] array (x, y, is_outlier) for all N keypoint slots.
        Only slots with the corresponding bit set in kp_mask are applied at
        read time; the others are stored but ignored.
    kp_mask:
        uint8 bytes, ceil(N/8) length.  Bit i set → slot i is overridden.
    """
    kp_blob = kp.astype(np.float32).tobytes()
    edit_id = generate_id()
    session.execute(
        "INSERT INTO pose_observation_edits"
        " (id, sequence_id, camera_instance_id, video_frame, kp_blob, kp_mask)"
        " VALUES (?, ?, ?, ?, ?, ?)"
        " ON CONFLICT(sequence_id, camera_instance_id, video_frame)"
        " DO UPDATE SET kp_blob=excluded.kp_blob, kp_mask=excluded.kp_mask",
        (edit_id, sequence_id, camera_instance_id, video_frame, kp_blob, kp_mask),
    )
    session.commit()


def update_single_keypoint_edit(
    session: sqlite3.Connection,
    sequence_id: str,
    camera_instance_id: str,
    video_frame: int,
    kp_idx: int,
    new_x: float,
    new_y: float,
    is_outlier: bool = False,
    source: str = BODY_SOURCE,
) -> None:
    """Update one keypoint slot in pose_observation_edits, preserving other slots.

    Reads the existing edit row (if any), merges the new slot into it, and
    writes back with an upsert.  is_outlier=True marks the slot as rejected
    (confidence → 0); is_outlier=False sets the new x/y position (confidence → 1).

    Works on ghost frames (no pose_observations row) by inferring the keypoint
    count from any other observation in the same camera.

    The keypoint count is inferred from a *source*-tagged row (default
    `BODY_SOURCE`, i.e. 'body' — every existing person-panel call site):
    a frame may also have 'hand_l'/'hand_r' rows (narrower, 21-point
    arrays) that must not be mistaken for the frame's full keypoint width.
    A sequence with no 'body' source at all (marker-based-mocap object
    sequences, source='markers') passes its own *source* here instead,
    since 'body' will never exist for it.
    """
    obs_row = session.execute(
        "SELECT kp_blob FROM pose_observations"
        " WHERE sequence_id = ? AND camera_instance_id = ? AND video_frame = ?"
        " AND source = ?",
        (sequence_id, camera_instance_id, video_frame, source),
    ).fetchone()

    if obs_row is not None:
        n_kp = len(bytes(obs_row["kp_blob"])) // (3 * 4)
    else:
        # Ghost frame: infer n_kp from any other same-source observation in this camera.
        any_obs = session.execute(
            "SELECT kp_blob FROM pose_observations"
            " WHERE sequence_id = ? AND camera_instance_id = ? AND source = ? LIMIT 1",
            (sequence_id, camera_instance_id, source),
        ).fetchone()
        if any_obs is None:
            return  # no observations at all — cannot determine keypoint count
        n_kp = len(bytes(any_obs["kp_blob"])) // (3 * 4)

    n_kp = full_width(n_kp, source)
    n_mask_bytes = (n_kp + 7) // 8

    edit_row = session.execute(
        "SELECT kp_blob, kp_mask FROM pose_observation_edits"
        " WHERE sequence_id = ? AND camera_instance_id = ? AND video_frame = ?",
        (sequence_id, camera_instance_id, video_frame),
    ).fetchone()

    if edit_row is not None:
        edit_kp = np.frombuffer(bytes(edit_row["kp_blob"]), dtype=np.float32).reshape(-1, 3).copy()
        mask = bytearray(bytes(edit_row["kp_mask"]))
        edit_kp = widen(edit_kp, n_kp)  # a row that covers only part of the layout
        mask.extend(bytes(max(0, n_mask_bytes - len(mask))))
    else:
        edit_kp = np.zeros((n_kp, 3), dtype=np.float32)
        mask = bytearray(n_mask_bytes)

    edit_kp[kp_idx, 0] = new_x
    edit_kp[kp_idx, 1] = new_y
    edit_kp[kp_idx, 2] = 1.0 if is_outlier else 0.0
    mask[kp_idx // 8] |= 1 << (kp_idx % 8)

    write_observation_edit(session, sequence_id, camera_instance_id, video_frame, edit_kp, bytes(mask))


def clear_single_keypoint_edit(
    session: sqlite3.Connection,
    sequence_id: str,
    camera_instance_id: str,
    video_frame: int,
    kp_idx: int,
) -> None:
    """Clear one keypoint slot's override, reverting it to the original detection.

    Clears the kp_mask bit for kp_idx; if no slots remain overridden, deletes
    the row entirely.  No-op if there is no edit row for this frame.
    """
    edit_row = session.execute(
        "SELECT kp_mask FROM pose_observation_edits"
        " WHERE sequence_id = ? AND camera_instance_id = ? AND video_frame = ?",
        (sequence_id, camera_instance_id, video_frame),
    ).fetchone()
    if edit_row is None:
        return

    mask = bytearray(bytes(edit_row["kp_mask"]))
    byte_idx, bit_idx = divmod(kp_idx, 8)
    if byte_idx >= len(mask):
        return
    mask[byte_idx] &= ~(1 << bit_idx)

    if any(mask):
        session.execute(
            "UPDATE pose_observation_edits SET kp_mask = ?"
            " WHERE sequence_id = ? AND camera_instance_id = ? AND video_frame = ?",
            (bytes(mask), sequence_id, camera_instance_id, video_frame),
        )
    else:
        session.execute(
            "DELETE FROM pose_observation_edits"
            " WHERE sequence_id = ? AND camera_instance_id = ? AND video_frame = ?",
            (sequence_id, camera_instance_id, video_frame),
        )
    session.commit()


# Idea 3 (automated post-edit hand redetection): interactively-redetected
# hands are their own pose_observations row, source='hand_l.refined'/
# 'hand_r.refined' -- see posetrak.db.observation_merge's generic
# <base>.refined precedence convention. 'side' matches the vocabulary
# posetrak.detection.hand_refinement already uses ("left"/"right").
_HAND_REFINED_SOURCE = {"left": "hand_l.refined", "right": "hand_r.refined"}


def write_hand_refinement(
    session: sqlite3.Connection,
    sequence_id: str,
    camera_instance_id: str,
    video_frame: int,
    person_id: int,
    timestamp_s: float,
    side: str,
    kp: np.ndarray,
    noise_scale: float,
) -> None:
    """Upsert one interactively-redetected hand as its own pose_observations row.

    Never overwrites the original batch 'hand_l'/'hand_r' row for the same
    frame -- a different `source` value is a different primary-key row
    (`sequence_id, camera_instance_id, video_frame, person_id, source`) --
    and is itself always overridden by a human edit on the same slot at
    load time (pose_observation_edits applies last, unchanged). Callers in
    "auto-detect" mode should immediately follow a successful write with
    `clear_disabled_hand_edits` for the same (frame, side) -- see that
    function's docstring for why.

    `detection_run_id` is left NULL: there is no dedicated "interactive
    redetection" detection run, since minting one per edit wouldn't scale
    (a real editing session produces thousands of these writes). Re-writing
    for the same (camera, frame, side) is a plain overwrite, not
    accumulation -- consistent with how edits and the batch hand pass
    already behave.

    Parameters
    ----------
    kp:
        float32[21,3] hand21-order keypoints (x, y, confidence), full-frame
        pixel coordinates -- same shape/format as a batch hand_l/hand_r row.
    """
    source = _HAND_REFINED_SOURCE[side]
    kp_blob = kp.astype(np.float32).tobytes()
    session.execute(
        "INSERT OR REPLACE INTO pose_observations"
        " (sequence_id, camera_instance_id, video_frame, timestamp_s, person_id,"
        "  source, detection_run_id, kp_blob, noise_scale)"
        " VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)",
        (sequence_id, camera_instance_id, video_frame, timestamp_s, person_id,
         source, kp_blob, noise_scale),
    )
    session.commit()


def revert_hand_refinement(
    session: sqlite3.Connection,
    sequence_id: str,
    camera_instance_id: str,
    video_frame: int,
    person_id: int,
    side: str,
) -> None:
    """Delete an interactively-redetected hand row ("reject", per the design doc).

    Reverting falls back to whatever the batch 'hand_l'/'hand_r' row (or
    nothing) provides for that slot, the same graceful-degradation
    tolerance as any other sparse observation. No-op if there is no such
    row.
    """
    source = _HAND_REFINED_SOURCE[side]
    session.execute(
        "DELETE FROM pose_observations"
        " WHERE sequence_id = ? AND camera_instance_id = ? AND video_frame = ?"
        " AND person_id = ? AND source = ?",
        (sequence_id, camera_instance_id, video_frame, person_id, source),
    )
    session.commit()


def clear_disabled_hand_edits(
    session: sqlite3.Connection,
    sequence_id: str,
    camera_instance_id: str,
    video_frame: int,
    side: str,
) -> None:
    """Clear disable-edits (not repositioning edits) within *side*'s
    21-keypoint range for this frame, as the "auto-detect" half of Idea 3's
    two-mode design (see the design doc's "Idea 3" section, "auto-detect vs
    keep existing state"): once the wrist/elbow has moved enough to trigger
    a fresh redetection, whatever was true about this hand's fingers before
    -- the original detection, or a prior "disable this" edit -- is
    presumed stale, and the fresh redetection should not be silently
    shadowed by it.

    A prior *repositioning* edit (is_outlier=False, an actual hand-placed
    x/y) is deliberately left untouched -- that is a much stronger claim
    ("here is the correct value") that a redetection should never discard;
    this is what makes "user decides to edit the auto-refined kps" still
    work after this function runs. Call this once, right after a
    successful `write_hand_refinement`, only when "auto-detect" mode is
    active -- in "keep existing state" mode, redetection (and this
    function) never runs at all, so prior edits are never touched by
    anything automatic.
    """
    from posetrak.detection.hand_refinement import _HAND_BASE_IDX, _HAND_N_KP

    edit_row = session.execute(
        "SELECT kp_blob, kp_mask FROM pose_observation_edits"
        " WHERE sequence_id = ? AND camera_instance_id = ? AND video_frame = ?",
        (sequence_id, camera_instance_id, video_frame),
    ).fetchone()
    if edit_row is None:
        return

    edit_kp = np.frombuffer(bytes(edit_row["kp_blob"]), dtype=np.float32).reshape(-1, 3)
    mask = bytearray(bytes(edit_row["kp_mask"]))
    base = _HAND_BASE_IDX[side]
    if edit_kp.shape[0] < 133:  # a narrow body row: the hands are appended after its 77 keypoints
        base = 77 + (_HAND_N_KP if side == "right" else 0)
    changed = False
    for i in range(base, min(base + _HAND_N_KP, edit_kp.shape[0])):
        byte_idx, bit_idx = divmod(i, 8)
        if byte_idx >= len(mask) or not (mask[byte_idx] >> bit_idx) & 1:
            continue  # not edited at all
        if edit_kp[i, 2] == 0.0:
            continue  # a repositioning edit, not a disable -- leave it alone
        mask[byte_idx] &= ~(1 << bit_idx)
        changed = True

    if not changed:
        return
    if any(mask):
        session.execute(
            "UPDATE pose_observation_edits SET kp_mask = ?"
            " WHERE sequence_id = ? AND camera_instance_id = ? AND video_frame = ?",
            (bytes(mask), sequence_id, camera_instance_id, video_frame),
        )
    else:
        session.execute(
            "DELETE FROM pose_observation_edits"
            " WHERE sequence_id = ? AND camera_instance_id = ? AND video_frame = ?",
            (sequence_id, camera_instance_id, video_frame),
        )
    session.commit()


def read_track_spans(
    session: sqlite3.Connection,
    detection_run_id: str,
    shot_video_id: str,
) -> list[dict]:
    rows = session.execute(
        "SELECT track_id, first_frame, last_frame FROM person_tracks "
        "WHERE detection_run_id=? AND shot_video_id=? ORDER BY track_id",
        (detection_run_id, shot_video_id),
    ).fetchall()
    return [dict(r) for r in rows]
