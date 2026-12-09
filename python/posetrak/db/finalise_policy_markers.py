# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Atomic finalisation of marker and dot detections on a time map, with coverage diagnostics."""

from collections import Counter
from dataclasses import dataclass
import json
import logging

from posetrak.calibration.fiducial_markers import load_marker_body_yaml
from posetrak.sync.job import ProducerBindingError, SyncJobContext
from app.pose.db_cache import (
    DOT_REGION_TYPE,
    DOT_TRACK_ID,
    MARKER_REGION_TYPE,
    MARKER_TRACK_ID,
)
from .db import generate_id
from .detection_producers import DetectionProducerRepository

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MarkerTimingCount:
    video_id: str
    reason: str
    frames: int


@dataclass(frozen=True, slots=True)
class MarkerFinalisation:
    sequence_id: str
    counts: tuple[MarkerTimingCount, ...]


def finalise_policy_markers(connection, run_id, policy, *, notes=""):
    row = connection.execute(
        "SELECT shot_id,sync_config_id,time_start_s,time_end_s,status,capture_object_id,config_json,detector_model,detector_type FROM detection_runs WHERE id=?",
        (run_id,),
    ).fetchone()
    if (
        row is None
        or tuple(row[:2]) != (policy.capture_id, policy.config_id)
        or row[4] != "complete"
        or not row[5]
        or row[8] != "aruco"
    ):
        raise ProducerBindingError(
            "A completed object-bound native marker run is required",
            code="producer_identity",
        )
    if connection.execute(
        "SELECT 1 FROM pose_observation_sequences WHERE detection_run_id=?", (run_id,)
    ).fetchone():
        raise ProducerBindingError(
            "Canonical finalisation is append-only; create a new detection attempt",
            code="immutable_producer",
        )
    repository = DetectionProducerRepository(connection)
    producers = repository.load(run_id, policy)
    if {p.video_id for p in producers} != {
        v.video_id for v in policy.configuration.videos
    }:
        raise ProducerBindingError(
            "Missing native producer metadata; legacy detections cannot be promoted",
            code="unverified_index_space",
        )
    body = connection.execute(
        "SELECT b.yaml_content,o.capture_id,o.marker_body_definition_id FROM capture_objects o JOIN marker_body_definitions b ON b.id=o.marker_body_definition_id WHERE o.id=?",
        (row[5],),
    ).fetchone()
    if body is None or body[1] != policy.capture_id:
        raise ProducerBindingError(
            "Missing marker body for this capture object", code="producer_identity"
        )
    rig = load_marker_body_yaml(body[0])
    settings = json.loads(row[6] or "{}")
    ids = tuple(settings.get("marker_ids") or ())
    has_dots = connection.execute(
        "SELECT 1 FROM detection_keypoints WHERE detection_run_id=? AND track_id=? AND region_type=? LIMIT 1",
        (run_id, DOT_TRACK_ID, DOT_REGION_TYPE),
    ).fetchone() is not None
    if (
        not (ids or has_dots)
        or len(set(ids)) != len(ids)
        or not set(ids) <= set(rig.marker_corners)
        or settings.get("marker_body_definition_id", body[2]) != body[2]
    ):
        raise ProducerBindingError(
            "Marker slot order/body ownership is invalid", code="producer_identity"
        )
    names = tuple(
        f"{rig.marker_names.get(mid, mid)}:c{corner}"
        for mid in ids
        for corner in range(4)
    )
    sequence = generate_id()
    reasons = {}  # per (video, frame): a frame's marker and dot rows share its time
    connection.execute("SAVEPOINT finalise_policy_markers")
    try:
        connection.execute(
            "INSERT INTO pose_observation_sequences(id,shot_id,sync_config_id,time_start_s,time_end_s,pose_model,notes,pixels_are_undistorted,detection_run_id) VALUES (?,?,?,?,?,?,?,0,?)",
            (
                sequence,
                policy.capture_id,
                policy.config_id,
                row[2],
                row[3],
                row[7],
                notes,
                run_id,
            ),
        )
        connection.executemany(
            "INSERT INTO pose_sequence_keypoints(sequence_id,obs_source,keypoint_idx,name,source) VALUES (?,'markers',?,?,'aruco')",
            [(sequence, i, name) for i, name in enumerate(names)],
        )
        bindings = repository.bind_sequence(sequence, producers, policy=policy)
        from .recording_policy import RecordingPolicyConfig, RecordingBindingRepository
        from posetrak.sync.time_map import TimeMap
        from posetrak.sync.recording import ChapterFrameAddress
        from fractions import Fraction
        recording_clocks = {}
        if isinstance(policy, RecordingPolicyConfig):
            policy.validate_window(row[2], row[3])
            parents = RecordingBindingRepository(connection).bind_sequence(sequence, policy, bindings)
            for clock in parents:
                for chapter in clock.index.recording.chapters:
                    recording_clocks[chapter.source_video_id] = (clock, chapter)
            files = tuple(b for b in bindings if b.video_id in policy.file_video_ids)
            file_job = (SyncJobContext.build(TimeMap.from_snapshot(policy.configuration), files,
                                           config_id=policy.config_id) if files else None)
            clocks = {b.video_id:file_job.bind_video(b.video_id) for b in files}
        else:
            job = SyncJobContext.build(policy.clock(), bindings, config_id=policy.config_id)
            clocks = {b.video_id: job.bind_video(b.video_id) for b in bindings}
        cameras = {p.video_id: p.camera_id for p in producers}
        for vid, frame, region, blob, noise in connection.execute(
            "SELECT shot_video_id,video_frame,region_type,keypoints,noise_scale FROM detection_keypoints "
            "WHERE detection_run_id=? AND ((track_id=? AND region_type=?) OR (track_id=? AND region_type=?)) "
            "ORDER BY region_type DESC,shot_video_id,video_frame",
            (run_id, MARKER_TRACK_ID, MARKER_REGION_TYPE, DOT_TRACK_ID, DOT_REGION_TYPE),
        ):
            if (vid not in clocks and vid not in recording_clocks) or (
                    region == MARKER_REGION_TYPE and len(blob) != len(names) * 3 * 4):
                raise ProducerBindingError(
                    "Detection row does not match its producer/slot layout",
                    code="producer_identity",
                )
            output_frame = frame
            if vid in recording_clocks:
                clock, chapter = recording_clocks[vid]
                if type(frame) is not int or not 0 <= frame < len(chapter.ledger.frames):
                    raise ProducerBindingError("Raw chapter ordinal outside native ledger", code="producer_identity")
                native = chapter.ledger.frames[frame]
                address = clock.index.camera_address(ChapterFrameAddress(vid,chapter.ledger.id,frame,
                    native.pts,Fraction(native.time_base),native.pts_segment,chapter.ledger.transform_id))
                output_frame = address.ordinal
                estimate = clock.time_for_frame(address).native
            else:
                estimate = clocks[vid].time_for_frame(frame)
            reason = (
                str(estimate.reason)
                if not estimate.usable
                else (
                    "accepted"
                    if row[2] <= estimate.time_s < row[3]
                    else "outside_window"
                )
            )
            reasons[vid, frame] = reason
            if reason != "accepted":
                continue
            # The region type of a detection row is the source of its observation.
            connection.execute(
                "INSERT INTO pose_observations(sequence_id,camera_instance_id,video_frame,timestamp_s,person_id,source,detection_run_id,kp_blob,noise_scale) VALUES (?,?,?,?,0,?,?,?,?)",
                (sequence, cameras[vid], output_frame, estimate.time_s, region, run_id, blob, noise),
            )
        connection.execute("RELEASE finalise_policy_markers")
    except BaseException:
        connection.execute("ROLLBACK TO finalise_policy_markers")
        connection.execute("RELEASE finalise_policy_markers")
        raise
    counts = Counter((vid, reason) for (vid, _), reason in reasons.items())
    report = MarkerFinalisation(
        sequence,
        tuple(
            MarkerTimingCount(vid, reason, count)
            for (vid, reason), count in sorted(counts.items())
        ),
    )
    for c in report.counts:
        _log.info(
            "Marker timing video=%s reason=%s frames=%s", c.video_id, c.reason, c.frames
        )
    return report
