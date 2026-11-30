# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Immutable detection producer ownership and policy marker job preflight."""

from dataclasses import dataclass, replace

from posetrak.analysis.native_source import NativeIndex, DECODER
from posetrak.sync.identity import frame_ledger_id
from posetrak.sync.job import ProducerBinding, ProducerBindingError
from posetrak.sync.values import NATIVE_VIEWS, opaque
from .sync_repository import POLICY, SyncConfigRepository, PolicyConfig


@dataclass(frozen=True, slots=True)
class MarkerSource:
    video_id: str
    camera_id: str
    path: str
    width: int | None
    height: int | None


@dataclass(frozen=True, slots=True)
class MarkerJob:
    policy: PolicyConfig
    sources: tuple[MarkerSource, ...]


def prepare_marker_job(connection, capture_id, config_id):
    if SyncConfigRepository(connection)._header(config_id)[1] == "policy-recording-map-v1":
        return prepare_recording_marker_job(connection,capture_id,config_id)
    policy = SyncConfigRepository(connection).load(config_id)
    if not isinstance(policy, PolicyConfig):
        return None
    if policy.capture_id != capture_id:
        raise ProducerBindingError(
            "Marker job capture/configuration mismatch", code="producer_capture"
        )
    sources = []
    for video in policy.configuration.videos:
        rows = connection.execute(
            "SELECT v.id,v.file_path,m.width_px,m.height_px FROM capture_videos v LEFT JOIN camera_modes m ON m.id=v.camera_mode_id WHERE v.shot_id=? AND v.camera_instance_id=? ORDER BY v.id",
            (capture_id, video.camera_id),
        ).fetchall()
        if len(rows) != 1 or rows[0][0] != video.video_id:
            files = ", ".join(str(r[1]) for r in rows) or "(none)"
            raise ProducerBindingError(
                f"Camera {video.camera_id} has {len(rows)} source files ({files}). Verified chapter support is unavailable; select a validated single-file recording before starting marker detection.",
                code="chaptered_marker_job",
            )
        row = rows[0]
        sources.append(
            MarkerSource(video.video_id, video.camera_id, row[1], row[2], row[3])
        )
    if not sources:
        raise ProducerBindingError(
            "Marker job has no source videos", code="missing_job_binding"
        )
    return MarkerJob(policy, tuple(sources))


def prepare_recording_marker_job(connection, capture_id, config_id):
    policy = SyncConfigRepository(connection).load_recording(config_id)
    if policy.capture_id != capture_id:
        raise ProducerBindingError("Marker job capture/configuration mismatch", code="producer_capture")
    sources = []
    for video in policy.configuration.videos:
        row = connection.execute(
            "SELECT v.file_path,m.width_px,m.height_px FROM capture_videos v "
            "LEFT JOIN camera_modes m ON m.id=v.camera_mode_id WHERE v.id=? AND v.shot_id=? AND v.camera_instance_id=?",
            (video.video_id, capture_id, video.camera_id)).fetchone()
        if row is None:
            raise ProducerBindingError("Missing recording chapter source", code="producer_identity")
        sources.append(MarkerSource(video.video_id,video.camera_id,row[0],row[1],row[2]))
    return MarkerJob(policy,tuple(sources))


@dataclass(frozen=True, slots=True)
class DetectionProducer:
    run_id: str
    video_id: str
    camera_id: str
    ledger_id: str
    index_space_id: str
    image_transform_id: str
    coordinate_domain: str
    width: int
    height: int
    decoder_version: str
    producer_version: str
    source_index_digest: str
    source_sha256: str

    def sequence_binding(self, sequence_id):
        # JSON is a persistence codec for the existing sequence binding, not a job interface.
        verification = opaque(
            dict(
                source_sha256=self.source_sha256,
                validation_method="full-native-frame-sequence-match",
                decoder_version=self.decoder_version,
                producer_version=self.producer_version,
                source_index_digest=self.source_index_digest,
                image_transform_id=self.image_transform_id,
                coordinate_domain=self.coordinate_domain,
                width=self.width,
                height=self.height,
                detection_run_id=self.run_id,
            )
        )
        return ProducerBinding(
            self.video_id,
            self.camera_id,
            self.index_space_id,
            self.ledger_id,
            "sequence",
            sequence_id,
            self.image_transform_id,
            verification,
        )


@dataclass(frozen=True, slots=True)
class DetectionRunSpan:
    """What a detection run covers: its owner, timing, pose model and shared-time range."""

    run_id: str
    capture_id: str
    config_id: str
    pose_model: str
    status: str
    start_s: float
    end_s: float


def policy_run_span(connection, run_id):
    """The span of a pose detection run on a policy time map, or None for any other run."""
    row = connection.execute(
        "SELECT r.shot_id,r.sync_config_id,r.pose_model,r.status,r.time_start_s,r.time_end_s "
        "FROM detection_runs r JOIN sync_configs c ON c.id=r.sync_config_id "
        "WHERE r.id=? AND r.detector_type='pose' AND c.format=?", (run_id, POLICY)
    ).fetchone()
    return DetectionRunSpan(run_id, *row) if row else None


@dataclass(frozen=True)
class SequenceCamera:
    """The frames one camera contributes to a person sequence."""

    sequence_id: str
    person_name: str
    video_id: str
    camera_id: str
    ordinals: tuple[int, ...]  # video frames with a body observation


def run_sequence_cameras(connection, run_id):
    """Per person sequence of a detection run and per camera, in person then camera order."""
    grouped = {}
    for *key, ordinal in connection.execute(
        "SELECT s.id,p.person_name,v.id,o.camera_instance_id,o.video_frame "
        "FROM pose_observation_sequences s "
        "JOIN sequence_persons p ON p.sequence_id=s.id "
        "JOIN pose_observations o ON o.sequence_id=s.id AND o.person_id=p.person_id AND o.source='body' "
        "JOIN capture_videos v ON v.shot_id=s.shot_id AND v.camera_instance_id=o.camera_instance_id "
        "WHERE s.detection_run_id=? ORDER BY p.person_name,s.id,v.id,o.video_frame", (run_id,)
    ):
        grouped.setdefault(tuple(key), []).append(ordinal)
    return tuple(SequenceCamera(*key, tuple(ordinals)) for key, ordinals in grouped.items())


class DetectionProducerRepository:
    def __init__(self, connection):
        self.connection = connection

    def verify_index(self, job, index):
        if not isinstance(job, MarkerJob) or not isinstance(index, NativeIndex):
            raise TypeError(
                "A typed marker job and completed native index are required"
            )
        video = next(
            (
                v
                for v in job.policy.configuration.videos
                if v.video_id == index.video_id
            ),
            None,
        )
        source = next((s for s in job.sources if s.video_id == index.video_id), None)
        if video is None or source is None:
            raise ProducerBindingError(
                "Native index belongs to another marker job", code="producer_identity"
            )
        ledger = index.ledger
        if (
            ledger.id != frame_ledger_id(ledger.to_dict())
            or ledger.source_sha256 != video.ledger.source_sha256
            or ledger.frames != video.ledger.frames
            or ledger.stream_index != video.ledger.stream_index
        ):
            raise ProducerBindingError(
                "Decoded source/index does not match the complete policy ledger",
                code="producer_ledger",
            )
        if (
            ledger.decoder != DECODER
            or index.view.transform_id != video.ledger.transform_id
            or index.view.transform_id not in NATIVE_VIEWS.values()
            or index.view.coordinates != "native-distorted-pixels"
            or (index.view.width, index.view.height) != (source.width, source.height)
        ):
            raise ProducerBindingError(
                "Native view does not match the declared camera image domain",
                code="producer_transform",
            )
        if len(index.identities) != len(ledger.frames) or any(
            (r.ordinal, r.pts, str(r.time_base), r.pts_segment)
            != (f.ordinal, f.pts, f.time_base, f.pts_segment)
            or (r.width, r.height) != (index.view.width, index.view.height)
            for r, f in zip(index.identities, ledger.frames)
        ):
            raise ProducerBindingError(
                "Native identity/view sequence is inconsistent", code="producer_ledger"
            )
        return video

    def register(self, run_id, job, index):
        video = self.verify_index(job, index)
        row = self.connection.execute(
            "SELECT shot_id,sync_config_id,status FROM detection_runs WHERE id=?",
            (run_id,),
        ).fetchone()
        if row is None or tuple(row[:2]) != (
            job.policy.capture_id,
            job.policy.config_id,
        ):
            raise ProducerBindingError(
                "Detection owner does not match marker job", code="producer_identity"
            )
        producer = DetectionProducer(
            run_id,
            video.video_id,
            video.camera_id,
            video.ledger.id,
            video.ledger.id,
            index.view.transform_id,
            index.view.coordinates,
            index.view.width,
            index.view.height,
            DECODER,
            index.producer_version,
            index.ledger.id,
            index.ledger.source_sha256,
        )
        existing = next(
            (p for p in self.load(run_id, job.policy) if p.video_id == video.video_id),
            None,
        )
        if existing is not None:
            if existing != producer:
                raise ProducerBindingError(
                    "Immutable detection producer already differs",
                    code="immutable_producer",
                )
            return existing
        if (
            row[2] != "running"
            or self.connection.execute(
                "SELECT 1 FROM detection_keypoints WHERE detection_run_id=? AND shot_video_id=? LIMIT 1",
                (run_id, video.video_id),
            ).fetchone()
        ):
            raise ProducerBindingError(
                "Existing detections cannot be relabelled canonical; create a new run",
                code="legacy_producer",
            )
        self.connection.execute(
            "INSERT INTO detection_video_spaces VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                run_id,
                video.video_id,
                producer.ledger_id,
                producer.index_space_id,
                producer.image_transform_id,
                producer.coordinate_domain,
                producer.width,
                producer.height,
                producer.decoder_version,
                producer.producer_version,
                producer.source_index_digest,
            ),
        )
        return producer

    def load(self, run_id, policy=None):
        row = self.connection.execute(
            "SELECT shot_id,sync_config_id FROM detection_runs WHERE id=?", (run_id,)
        ).fetchone()
        if row is None:
            raise ProducerBindingError(
                "Unknown detection owner", code="producer_identity"
            )
        if policy is None:
            repository = SyncConfigRepository(self.connection)
            policy = (repository.load_recording(row[1])
                      if repository._header(row[1])[1] == "policy-recording-map-v1"
                      else repository.load_policy(row[1]))
        if not isinstance(policy, PolicyConfig) or (
            policy.capture_id,
            policy.config_id,
        ) != tuple(row):
            raise ProducerBindingError(
                "Detection configuration mismatch", code="producer_identity"
            )
        result = []
        for r in self.connection.execute(
            "SELECT p.*,v.camera_instance_id,v.shot_id,l.source_sha256,m.width_px,m.height_px FROM detection_video_spaces p LEFT JOIN capture_videos v ON v.id=p.shot_video_id LEFT JOIN sync_frame_ledgers l ON l.id=p.ledger_id LEFT JOIN camera_modes m ON m.id=v.camera_mode_id WHERE p.detection_run_id=? ORDER BY p.shot_video_id",
            (run_id,),
        ):
            video = next(
                (v for v in policy.configuration.videos if v.video_id == r[1]), None
            )
            if (
                video is None
                or r[11] != video.camera_id
                or r[12] != policy.capture_id
                or r[2] != video.ledger.id
                or r[3] != r[2]
                or r[4] != video.ledger.transform_id
                or r[4] not in NATIVE_VIEWS.values()
                or r[5] != "native-distorted-pixels"
                or r[6] <= 0
                or r[7] <= 0
                or (r[6], r[7]) != (r[14], r[15])
                or r[8] != DECODER
                or not r[9]
                or r[10]
                != frame_ledger_id(replace(video.ledger, decoder=DECODER).to_dict())
                or r[13] != video.ledger.source_sha256
            ):
                raise ProducerBindingError(
                    "Stored detection producer mismatch", code="producer_ledger"
                )
            p = DetectionProducer(
                run_id,
                r[1],
                r[11],
                r[2],
                r[3],
                r[4],
                r[5],
                r[6],
                r[7],
                r[8],
                r[9],
                r[10],
                r[13],
            )
            result.append(p)
        return tuple(result)

    def bind_sequence(self, sequence_id, producers, *, policy=None):
        row = self.connection.execute(
            "SELECT detection_run_id,shot_id,sync_config_id FROM pose_observation_sequences WHERE id=?",
            (sequence_id,),
        ).fetchone()
        if row is None or not producers or any(p.run_id != row[0] for p in producers):
            raise ProducerBindingError(
                "Sequence does not own these detection producers",
                code="producer_identity",
            )
        owner = self.connection.execute(
            "SELECT shot_id,sync_config_id FROM detection_runs WHERE id=?", (row[0],)
        ).fetchone()
        if owner is None or tuple(owner) != (row[1], row[2]):
            raise ProducerBindingError(
                "Sequence configuration differs from detection owner",
                code="producer_identity",
            )
        policy = policy or SyncConfigRepository(self.connection).load_policy(row[2])
        actual = self.load(row[0], policy)
        if tuple(producers) != actual:
            raise ProducerBindingError(
                "Sequence producer set differs from persisted detections",
                code="producer_identity",
            )
        if policy.capture_id != row[1]:
            raise ProducerBindingError(
                "Sequence capture mismatch", code="producer_capture"
            )
        bindings = tuple(p.sequence_binding(sequence_id) for p in actual)
        pending = []
        for p in bindings:
            old = self.connection.execute(
                "SELECT ledger_id,index_space_id,verification_json FROM sync_observation_spaces WHERE sequence_id=? AND shot_video_id=?",
                (sequence_id, p.video_id),
            ).fetchone()
            values = (p.canonical_ledger_id, p.index_space_id, p.verification)
            if old is not None and tuple(old) != values:
                raise ProducerBindingError(
                    "Immutable sequence producer already differs",
                    code="immutable_producer",
                )
            if old is None:
                pending.append((sequence_id, p.video_id, *values))
        self.connection.execute("SAVEPOINT bind_detection_sequence")
        try:
            self.connection.executemany(
                "INSERT INTO sync_observation_spaces VALUES (?,?,?,?,?)", pending
            )
            self.connection.execute("RELEASE bind_detection_sequence")
        except BaseException:
            self.connection.execute("ROLLBACK TO bind_detection_sequence")
            self.connection.execute("RELEASE bind_detection_sequence")
            raise
        return bindings
