# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Typed body-observation reads using one explicitly supplied timing context."""

from collections import Counter
from dataclasses import dataclass
import struct
from posetrak.sync.job import (
    ProducerBinding,
    ProducerBindingError,
    SyncJobContext,
    ObservationQuery,
    SharedTimeWindow,
    TimingCount,
    TimingSample,
    TimingReport,
)
from posetrak.sync.values import TimeEstimate
from .time_maps import load_time_map


@dataclass(frozen=True, slots=True)
class LabelledPoint:
    keypoint_index: int
    x: float
    y: float
    confidence: float


@dataclass(frozen=True, slots=True)
class LabelledFrame:
    camera_id: str
    video_id: str
    producer_ordinal: int
    person_id: int
    pixels_are_undistorted: bool
    estimate: TimeEstimate
    points: tuple[LabelledPoint, ...]


@dataclass(frozen=True, slots=True)
class ObservationReadResult:
    frames: tuple[LabelledFrame, ...]
    report: TimingReport


class ObservationReadError(ValueError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def build_sync_job(
    session, sequence_id, *, video_ids=None, requirements=None, sync_config_id=None, policy=None
):
    """Bind a sequence's videos to a timing configuration for typed observation reads.

    Args:
        session: Session database connection.
        sequence_id: ``pose_observation_sequences.id``.
        video_ids: ``capture_videos.id`` of the producers to bind; every video of the
            time map when None.
        requirements: ``ConsumerRequirements`` of the reader; the defaults when None.
        sync_config_id: Timing configuration to read on; the sequence's own when None.
        policy: The configuration's ``PolicyConfig`` when the caller has loaded it
            already, which spares loading and validating the map a second time.

    Returns:
        A ``SyncJobContext``, or a recording job for a recording-map configuration.

    Raises:
        ProducerBindingError: A video lacks a verified binding, or the configuration
            does not belong to the sequence's capture.
    """
    row = session.execute(
        "SELECT seq.sync_config_id,seq.shot_id,config.shot_id FROM pose_observation_sequences seq JOIN sync_configs config ON config.id=seq.sync_config_id WHERE seq.id=?",
        (sequence_id,),
    ).fetchone()
    if row is None or row[1] != row[2]:
        raise ProducerBindingError(
            "Sequence/capture configuration mismatch", code="sequence_mismatch"
        )
    built_with_config, capture_id = row[0], row[1]
    config = sync_config_id or built_with_config
    selected = session.execute(
        "SELECT shot_id FROM sync_configs WHERE id=?", (config,)
    ).fetchall()
    if len(selected) != 1 or selected[0][0] != capture_id:
        raise ProducerBindingError(
            "Selected timing configuration does not belong to this sequence capture",
            code="sequence_mismatch",
        )
    from .sync_repository import SyncConfigRepository
    from .recording_policy import FORMAT, load_recording_job
    repository = SyncConfigRepository(session)
    if repository._header(config)[1] == FORMAT:
        if config != built_with_config:
            raise ProducerBindingError(
                "A sequence-built recording map cannot be replaced by another config",
                code="unsupported_retiming",
            )
        if video_ids is not None:
            raise ProducerBindingError('Select recording owners rather than child files', code='recording_binding_required')
        return load_recording_job(session,sequence_id,repository.load_recording(config),requirements=requirements)
    if policy is not None and policy.config_id != config:
        raise ValueError("The loaded policy is not the selected configuration")
    timeline = policy.clock() if policy is not None else load_time_map(session, config)
    if timeline is None:
        raise ProducerBindingError(
            "Typed observation reader requires a policy configuration", code="unsupported_format"
        )
    video_ids = tuple(timeline.videos) if video_ids is None else tuple(video_ids)
    if len(set(video_ids)) != len(video_ids):
        raise ProducerBindingError("Duplicate selected video", code="ambiguous_producer")
    producers = []
    for video_id in video_ids:
        record = session.execute(
            "SELECT v.shot_id,v.camera_instance_id,p.ledger_id,p.index_space_id,p.verification_json FROM capture_videos v JOIN sync_observation_spaces p ON p.shot_video_id=v.id AND p.sequence_id=? WHERE v.id=?",
            (sequence_id, video_id),
        ).fetchone()
        if record is None or record[0] != capture_id or video_id not in timeline.videos:
            raise ProducerBindingError(
                "Missing verified sequence/video binding", code="unverified_index_space"
            )
        ledger = timeline.videos[video_id].ledger
        producers.append(
            ProducerBinding(
                video_id,
                record[1],
                record[3],
                record[2],
                "sequence",
                sequence_id,
                ledger.transform_id,
                record[4],
            )
        )
    return SyncJobContext.build(timeline, producers, config_id=config, requirements=requirements)


def load_sequence_frames(session, sequence_id, sync_config_id):
    """Policy frame timing for showing a sequence's observations on a configuration.

    The stored frame numbers are used as native ledger ordinals, so every video
    with observations needs a verified producer binding in the ledger's own index
    space. The configuration's map is loaded and validated once.

    Args:
        session: Session database connection.
        sequence_id: ``pose_observation_sequences.id``.
        sync_config_id: ``sync_configs.id`` of a policy time map of the sequence's capture.

    Returns:
        ``PolicyFrames`` over the configuration.

    Raises:
        ValueError: The configuration is not a policy map of this capture, or a video
            with observations has no verified binding in its ledger's index space.
    """
    from posetrak.sync.policy_frames import PolicyFrames
    from .sync_repository import SyncConfigRepository

    observed = tuple(row[0] for row in session.execute(
        "SELECT DISTINCT v.id FROM pose_observations o "
        "JOIN pose_observation_sequences s ON s.id=o.sequence_id "
        "JOIN capture_videos v ON v.shot_id=s.shot_id AND v.camera_instance_id=o.camera_instance_id "
        "WHERE o.sequence_id=? ORDER BY v.id", (sequence_id,)))
    policy = SyncConfigRepository(session).load_policy(sync_config_id)
    job = build_sync_job(session, sequence_id, video_ids=observed, sync_config_id=sync_config_id,
                         policy=policy)
    if any(p.index_space_id != p.canonical_ledger_id for p in job.producers):
        raise ProducerBindingError(
            "The sequence's frame numbers are in a translated index space",
            code="unverified_index_space",
        )
    return PolicyFrames(policy)


def detected_ordinals(session, sequence_id):
    """{camera instance id: frame ordinals with a stored detection} of a sequence.

    The tracker reads keypoint edits only together with a stored detection of the
    same camera and frame.
    """
    result = {}
    for camera_id, frame in session.execute(
            "SELECT camera_instance_id, video_frame FROM pose_observations "
            "WHERE sequence_id=? AND source NOT IN ('dots', 'kp_candidates')", (sequence_id,)):
        result.setdefault(camera_id, set()).add(frame)
    return {camera_id: frozenset(frames) for camera_id, frames in result.items()}


def _person(session, query):
    if query.person_id is not None:
        return query.person_id
    if query.subject_id is None:
        raise ValueError("Labelled reads need a person or subject selector")
    matches = session.execute(
        "SELECT person_id FROM sequence_persons WHERE sequence_id=? AND subject_id=?",
        (query.sequence_id, query.subject_id),
    ).fetchall()
    if len(matches) != 1:
        raise ValueError("Subject is not uniquely assigned in this sequence")
    return matches[0][0]


def read_labelled_observations(session, query, job, *, sample_limit=0):
    from .recording_policy import RecordingSyncJob
    if isinstance(job, RecordingSyncJob):
        raise ProducerBindingError('Body observations do not have a recording producer', code='unsupported_format')
    if query.sources != ("body",):
        raise ValueError("Typed Python reader supports the body source only")
    if type(sample_limit) is not int or sample_limit < 0:
        raise ValueError("Nonnegative sample limit required")
    if any(p.owner_kind != "sequence" or p.owner_id != query.sequence_id for p in job.producers):
        raise ProducerBindingError(
            "Query owner does not match the timing job", code="owner_mismatch"
        )
    row = session.execute(
        "SELECT sync_config_id,pixels_are_undistorted FROM pose_observation_sequences WHERE id=?",
        (query.sequence_id,),
    ).fetchone()
    if row is None:
        raise ProducerBindingError("Sequence not found", code="sequence_mismatch")
    if row[0] != job.config_id:
        owner = session.execute(
            "SELECT shot_id FROM pose_observation_sequences WHERE id=?",
            (query.sequence_id,),
        ).fetchone()
        selected = session.execute(
            "SELECT shot_id FROM sync_configs WHERE id=?", (job.config_id,)
        ).fetchall()
        if owner is None or len(selected) != 1 or owner[0] != selected[0][0]:
            raise ProducerBindingError(
                "Timing configuration does not belong to the sequence capture",
                code="configuration_mismatch",
            )
    person = _person(session, query)
    clocks = {p.camera_id: job.bind_video(p.video_id) for p in job.producers}
    frames = []
    counts = Counter()
    samples = []
    inputs = kept = outside = rejected = 0

    def report():
        return TimingReport(
            query.sequence_id,
            "labelled",
            inputs,
            kept,
            outside,
            tuple(
                TimingCount(camera, video, reason, count)
                for (camera, video, reason), count in sorted(
                    counts.items(), key=lambda item: (item[0][0], item[0][1], str(item[0][2]))
                )
            ),
            tuple(samples),
            rejected > len(samples),
        )

    rows = session.execute(
        "SELECT camera_instance_id,video_frame,kp_blob FROM pose_observations WHERE sequence_id=? AND person_id=? AND source='body' ORDER BY camera_instance_id,video_frame",
        (query.sequence_id, person),
    )
    try:
        for camera, ordinal, blob in rows:
            clock = clocks.get(camera)
            if clock is None:
                continue
            inputs += 1
            estimate = clock.time_for_frame(ordinal)
            if not estimate.usable:
                counts[(camera, clock.video_id, estimate.reason)] += 1
                rejected += 1
                if len(samples) < sample_limit:
                    samples.append(TimingSample(clock.video_id, ordinal, estimate))
                continue
            if query.shared_window is not None and not query.shared_window.contains(
                estimate.time_s
            ):
                outside += 1
                continue
            points = tuple(
                LabelledPoint(i, x, y, confidence)
                for i, (x, y, confidence) in enumerate(struct.iter_unpack("<fff", bytes(blob)))
                if confidence > 0
            )
            frames.append(
                LabelledFrame(
                    camera, clock.video_id, ordinal, person, bool(row[1]), estimate, points
                )
            )
            kept += 1
    except (ValueError, struct.error) as error:
        raise ObservationReadError(str(error), report()) from error
    frames.sort(key=lambda frame: (frame.estimate.time_s, frame.camera_id, frame.producer_ordinal))
    return ObservationReadResult(tuple(frames), report())
