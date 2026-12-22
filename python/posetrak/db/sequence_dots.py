# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""sequence_dots.py — attach a detection run's reflective-dot candidates to a sequence.

``SessionReader::load_unlabeled_candidates()`` reads the anonymous dot
candidates of a tracking subject from its own observation sequence
(``pose_observations`` rows with ``source='dots'``). A sequence made by
``finalise_object_to_db`` gets them from the marker run that produced it. A
person's sequence is made from a pose run and carries none, so the dots worn
on the person, detected by a separate dots run, are added afterwards with
:func:`add_dots_to_sequence`.

On a time map a frame number means a frame of one verified file, so a camera's
dots are copied only if the dots run and the sequence record the same frame
numbering for it.

The copy is additive: body and hand rows of the sequence are untouched, and
each copied row records the dots run it came from in
``pose_observations.detection_run_id``. Dots from several runs may be added to
one sequence, for instance a hand-tracked run on some cameras and an automatic
run on another.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Collection
from typing import NamedTuple

from posetrak.db.detection_producers import DetectionProducerRepository
from posetrak.db.sync_lookup import load_sync_table
from posetrak.db.sync_repository import POLICY, SyncConfigRepository, same_timing
from posetrak.db.timed_observations import build_sync_job


class AddDotsResult(NamedTuple):
    """Rows written by :func:`add_dots_to_sequence`, and rows it had to leave out."""

    inserted: int
    skipped_no_camera: int
    skipped_no_timestamp: int


def _time_map_times(
    session: sqlite3.Connection,
    detection_run_id: str,
    sequence_id: str,
    videos: dict[str, str],
) -> Callable[[int, str], float | None]:
    """``(frame, video id) -> shared time`` on the sequence's time map, for *videos* (video id
    to camera name), after checking that run and sequence number their frames alike."""
    produced = {p.video_id: p for p in DetectionProducerRepository(session).load(detection_run_id)}
    for video_id, camera in videos.items():
        bound = session.execute(
            "SELECT ledger_id,index_space_id,verification_json FROM sync_observation_spaces "
            "WHERE sequence_id=? AND shot_video_id=?", (sequence_id, video_id)).fetchone()
        if bound is None:
            raise ValueError(
                f"camera {camera}: the sequence records no verified frame numbering for it, so its "
                "dots cannot be added; leave the camera out (--camera)")
        run = produced.get(video_id)
        if run is None or (run.ledger_id, run.index_space_id, run.image_transform_id) != (
                bound[0], bound[1], json.loads(bound[2]).get("image_transform_id")):
            raise ValueError(
                f"camera {camera}: the dots run and the sequence do not number its frames alike")
    job = build_sync_job(session, sequence_id, video_ids=tuple(videos))
    clocks = {video_id: job.bind_video(video_id) for video_id in videos}

    def time_of(frame: int, video_id: str) -> float | None:
        if video_id not in clocks:
            return None
        estimate = clocks[video_id].time_for_frame(frame)
        return estimate.time_s if estimate.usable else None

    return time_of


def add_dots_to_sequence(
    session: sqlite3.Connection,
    detection_run_id: str,
    sequence_id: str,
    *,
    cameras: Collection[str] | None = None,
    replace: bool = False,
) -> AddDotsResult:
    """Copy one run's dot candidates into an existing sequence.

    Parameters
    ----------
    session:
        Open connection to a posetrak session database.
    detection_run_id:
        A run that detected dots: a marker run, or an imported external 2D run.
    sequence_id:
        The ``pose_observation_sequences`` row that receives them. Its sync
        configuration must be the run's, or frames would map to the wrong
        timestamps; a version of the same timing with other cameras will do.
    cameras:
        ``camera_instances`` IDs to copy dots for; all cameras of the run when
        omitted.
    replace:
        Delete the sequence's existing dot rows for the cameras being copied
        first. Without it, a camera the sequence already has dots for is an
        error: a sequence holds one dot row per camera and frame, whichever run
        it came from. Refused for a sequence that has tracking runs or manual
        edits, because the dots those results were computed from would no longer
        exist.

    Returns
    -------
    AddDotsResult
        Rows inserted, and rows skipped because their video has no camera or
        their frame has no sync timestamp.

    Raises
    ------
    ValueError
        If the sequence or run does not exist, their sync configurations
        differ, the run has no dot candidates, or none of them map to a camera
        and sync timestamp of the sequence.
    RuntimeError
        If the sequence already has dots for a camera being copied and *replace*
        is false, or is tracked or edited and *replace* is true.
    """
    # Imported here: it lives in the GUI application's package.
    from app.pose.db_cache import DOT_REGION_TYPE, DOT_TRACK_ID

    seq = session.execute(
        "SELECT shot_id, sync_config_id FROM pose_observation_sequences WHERE id = ?",
        (sequence_id,),
    ).fetchone()
    if seq is None:
        raise ValueError(f"no pose_observation_sequences row with id {sequence_id!r}")
    shot_id, sync_config_id = seq[0], seq[1]

    run = session.execute(
        "SELECT sync_config_id FROM detection_runs WHERE id = ?", (detection_run_id,)
    ).fetchone()
    if run is None:
        raise ValueError(f"no detection_runs row with id {detection_run_id!r}")
    if not same_timing(session, run[0], sync_config_id):
        raise ValueError(
            f"sync_config_id mismatch: sequence uses {sync_config_id!r}, detection run uses "
            f"{run[0]!r}; the frame-to-timestamp mapping would be wrong"
        )

    kp_rows = session.execute(
        "SELECT shot_video_id, video_frame, keypoints, noise_scale FROM detection_keypoints "
        "WHERE detection_run_id = ? AND track_id = ? AND region_type = ? "
        "ORDER BY shot_video_id, video_frame",
        (detection_run_id, DOT_TRACK_ID, DOT_REGION_TYPE),
    ).fetchall()
    if not kp_rows:
        raise ValueError(
            f"detection run {detection_run_id!r} has no dot candidates; run "
            "`detect run --type dots` (or --dots-camera with --type aruco) first"
        )

    camera_by_video = {}
    camera_names = {}
    for video_id, camera_id, label in session.execute(
        "SELECT v.id, v.camera_instance_id, c.label FROM capture_videos v "
        "LEFT JOIN camera_instances c ON c.id = v.camera_instance_id WHERE v.shot_id = ?", (shot_id,)
    ):
        camera_by_video[video_id] = camera_id
        camera_names[video_id] = label or camera_id
    timing = SyncConfigRepository(session)
    config_format = timing._header(sync_config_id)[1]
    if config_format == POLICY:
        # The run may be on a version of this timing that has more cameras; theirs have no time here.
        timed = {row[0] for row in session.execute(
            "SELECT shot_video_id FROM sync_map_videos WHERE sync_config_id=?", (sync_config_id,))}
        copied = {
            row[0]: camera_names[row[0]] for row in kp_rows
            if row[0] in timed and row[0] in camera_by_video and (cameras is None or camera_by_video[row[0]] in cameras)
        }
        time_of = _time_map_times(session, detection_run_id, sequence_id, copied) if copied else None
    else:
        time_of = load_sync_table(session, sync_config_id).frame_to_global_time

    obs_rows = []
    skipped_no_camera = skipped_no_timestamp = 0
    for shot_video_id, video_frame, keypoints, noise_scale in kp_rows:
        camera_instance_id = camera_by_video.get(shot_video_id)
        if camera_instance_id is None:
            skipped_no_camera += 1
            continue
        if cameras is not None and camera_instance_id not in cameras:
            continue
        timestamp_s = time_of(int(video_frame), shot_video_id)
        if timestamp_s is None:
            skipped_no_timestamp += 1
            continue
        # person_id is unused for dots: the candidates are scene-wide.
        obs_rows.append((
            sequence_id, camera_instance_id, int(video_frame), timestamp_s,
            0, "dots", detection_run_id, bytes(keypoints), noise_scale,
        ))

    if not obs_rows:
        raise ValueError(
            f"none of the {len(kp_rows)} dot rows of run {detection_run_id!r} could be mapped to a "
            "camera and a sync timestamp of this sequence"
        )
    target_cameras = sorted({row[1] for row in obs_rows})
    placeholders = ",".join("?" * len(target_cameras))
    existing = session.execute(
        "SELECT COUNT(*) FROM pose_observations "
        f"WHERE sequence_id = ? AND source = 'dots' AND camera_instance_id IN ({placeholders})",
        (sequence_id, *target_cameras),
    ).fetchone()[0]
    if existing:
        if not replace:
            raise RuntimeError(
                f"sequence {sequence_id!r} already has {existing} dot rows for these cameras; "
                "restrict the copy to other cameras (--camera), or pass replace (--replace on the "
                "command line) to swap them for this run's"
            )
        tracked_or_edited = session.execute(
            "SELECT 1 FROM tracking_runs WHERE observation_sequence_id = ? "
            "UNION SELECT 1 FROM pose_observation_edits WHERE sequence_id = ? LIMIT 1",
            (sequence_id, sequence_id),
        ).fetchone()
        if tracked_or_edited:
            raise RuntimeError(
                f"sequence {sequence_id!r} has tracking results or manual edits, so its dots "
                "cannot be replaced; make a new sequence instead"
            )
        session.execute(
            "DELETE FROM pose_observations "
            f"WHERE sequence_id = ? AND source = 'dots' AND camera_instance_id IN ({placeholders})",
            (sequence_id, *target_cameras),
        )
    session.executemany(
        "INSERT INTO pose_observations "
        "(sequence_id, camera_instance_id, video_frame, timestamp_s, "
        " person_id, source, detection_run_id, kp_blob, noise_scale) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        obs_rows,
    )
    session.commit()
    return AddDotsResult(len(obs_rows), skipped_no_camera, skipped_no_timestamp)
