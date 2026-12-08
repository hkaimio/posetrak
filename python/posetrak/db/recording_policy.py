# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Normalized recording policy selection and explicit camera-wide bindings."""
from dataclasses import dataclass

from posetrak.sync.job import ConsumerRequirements, SyncJobContext, ProducerBindingError
from posetrak.sync.recording import RecordingIndex, require
from posetrak.sync.recording_clock import RecordingClock
from posetrak.sync.time_map import TimeMap
from .sync_repository import PolicyConfig
from .recordings import RecordingRepository
from .recording_boundaries import BoundaryRepository

FORMAT = 'policy-recording-map-v1'
CAPABILITIES = ('frame-ledger-v1', 'support-intervals-v1', 'spatial-reference-v1',
                'camera-recordings-v1', 'boundary-support-v1')


@dataclass(frozen=True, slots=True)
class RecordingSelection:
    index: RecordingIndex
    proofs: tuple


@dataclass(frozen=True, slots=True)
class RecordingPolicyConfig(PolicyConfig):
    format: str = FORMAT
    selections: tuple[RecordingSelection, ...] = ()
    file_video_ids: tuple[str, ...] = ()

    def clock(self):
        raise ProducerBindingError('Recording timing requires an explicit recording binding',
                                   code='recording_binding_required')

    def validate_window(self, start, end):
        import math
        require(math.isfinite(start) and math.isfinite(end) and start < end,
                'Finite ordered recording window required', 'invalid_window')
        timeline = TimeMap.from_snapshot(self.configuration)
        references, epochs = set(), set()
        bounds = {}
        for v in self.configuration.videos:
            valid = []
            for frame in v.ledger.frames:
                estimate = timeline.time_for_frame(timeline.address(v.video_id, frame.ordinal))
                if estimate.usable:
                    valid.append(estimate.time_s)
                    if start <= estimate.time_s < end:
                        model = next(m for m in v.models if m.id == estimate.model_id)
                        references.add((model.reference.id, model.reference.kind))
                        epochs.add(model.reference.epoch)
            bounds[v.video_id] = (min(valid), max(valid)) if valid else None
        require(len(references) <= 1 and len(epochs) <= 1,
                'Selected window has incompatible timing references or epochs', 'reference_mismatch')
        for selection in self.selections:
            recording = selection.index.recording
            groups, group = [], []
            for n, chapter in enumerate(recording.chapters):
                if n and selection.proofs[n-1].decision.status != 'supported':
                    groups.append(group)
                    group = []
                group.append((n, bounds[chapter.source_video_id]))
            groups.append(group)
            touched = []
            for group in groups:
                values = [b for _, b in group if b is not None]
                if values:
                    lo, hi = min(b[0] for b in values), max(b[1] for b in values)
                    if lo < end and hi >= start:
                        touched.append((group, lo, hi))
            require(len(touched) == 1,
                    'Window crosses unsupported or ambiguous recording components', 'unsupported_boundary')
            group, lo, hi = touched[0]
            require((group[0][0] == 0 or start >= lo)
                    and (group[-1][0] == len(recording.chapters)-1 or end <= hi),
                    'Window extends into an unsupported recording boundary', 'unsupported_boundary')

    def bind_recording(self, recording_id, children):
        selection = next((s for s in self.selections if s.index.recording.id == recording_id), None)
        require(selection is not None, 'Recording is not selected by this policy', 'producer_identity')
        expected = {c.source_video_id for c in selection.index.recording.chapters}
        children = tuple(children)
        require({p.video_id for p in children} == expected and len(children) == len(expected),
                'Complete recording child bindings required', 'producer_identity')
        require(len({(p.owner_kind,p.owner_id) for p in children}) == 1,
                'Recording child observation owner mismatch', 'producer_identity')
        timeline = TimeMap.from_snapshot(self.configuration)
        # Per-child jobs preserve the one-video-per-camera invariant of file-bound jobs.
        clocks = tuple(SyncJobContext.build(timeline,(p,),config_id=self.config_id).bind_video(p.video_id)
                       for p in children)
        return RecordingClock(selection.index,clocks,tuple(p.decision for p in selection.proofs))


def load_recording_policy(connection, base, requirements):
    missing = set(CAPABILITIES)-set(requirements.capabilities)
    require(not missing,'Consumer lacks recording timing capabilities','unsupported_capability')
    groups = {}
    for rid,left,right,proof in connection.execute(
        'SELECT recording_id,left_position,right_position,verification_id FROM sync_recording_policies WHERE sync_config_id=? ORDER BY recording_id,left_position',
        (base.config_id,)):
        groups.setdefault(rid,[]).append((left,right,proof))
    require(bool(groups),'Recording policy has no selected recordings','missing_recording')
    selections,covered,cameras = [],set(),set()
    for rid,rows in groups.items():
        recording = RecordingRepository(connection).load(rid)
        require(recording.capture_id == base.capture_id,'Recording capture mismatch','producer_capture')
        require(recording.camera_instance_id not in cameras,'Multiple recording owners for one camera','ambiguous_producer')
        require([(r[0],r[1]) for r in rows] == [(n,n+1) for n in range(len(recording.chapters)-1)],
                'Complete ordered recording boundary selection required','missing_boundary')
        require(recording.frame_count <= 2**31-1,
                'Recording exceeds consumer ordinal limit', 'unsupported_range')
        proofs=[]
        for left,right,key in rows:
            proof = BoundaryRepository(connection).load(key)
            require((proof.evidence.recording_id,proof.evidence.left_position,proof.evidence.right_position) == (rid,left,right),
                    'Recording boundary selection scope mismatch','invalid_binding')
            proofs.append(proof)
        modes = set()
        for chapter in recording.chapters:
            v = next((v for v in base.configuration.videos if v.video_id == chapter.source_video_id),None)
            require(v is not None and v.camera_id == recording.camera_instance_id and v.ledger == chapter.ledger,
                    'Recording chapter differs from policy native ledger','producer_ledger')
            require(v.video_id not in covered,'Source selected by multiple recordings','ambiguous_producer')
            dimensions = connection.execute(
                'SELECT m.width_px,m.height_px,v.camera_mode_id,v.intrinsics_calibration_id FROM capture_videos v JOIN camera_modes m ON m.id=v.camera_mode_id WHERE v.id=?',
                (chapter.source_video_id,)).fetchone()
            require(dimensions is not None and tuple(dimensions[:2])==(chapter.width,chapter.height),
                    'Recording native view differs from the camera mode', 'producer_transform')
            modes.add(tuple(dimensions[2:]))
            covered.add(v.video_id)
        require(len(modes) == 1, 'Recording chapters change camera mode or intrinsics', 'producer_transform')
        evaluator = TimeMap.from_snapshot(base.configuration)
        for n, proof in enumerate(proofs):
            if proof.decision.status != 'supported':
                continue
            for chapter, ordinal, interval in (
                (recording.chapters[n], len(recording.chapters[n].ledger.frames)-1, proof.evidence.left_interval),
                (recording.chapters[n+1], 0, proof.evidence.right_interval)):
                estimate = evaluator.time_for_frame(evaluator.address(chapter.source_video_id, ordinal))
                require(estimate.usable and interval is not None
                        and interval[0] <= estimate.time_s <= interval[1],
                        'Chapter clock contradicts selected boundary endpoint evidence', 'contradictory_evidence')
                video = evaluator.videos[chapter.source_video_id]
                model = next(m for m in video.models if m.id == estimate.model_id)
                require(model.reference.id == proof.evidence.reference_key
                        and model.reference.epoch.epoch_id == proof.evidence.emission_epoch_key,
                        'Chapter clock reference or epoch differs from boundary proof', 'reference_mismatch')
        cameras.add(recording.camera_instance_id)
        selections.append(RecordingSelection(RecordingIndex(recording),tuple(proofs)))
    files=[]
    for v in base.configuration.videos:
        if v.video_id in covered:
            continue
        require(v.camera_id not in cameras and
                sum(x.camera_id==v.camera_id for x in base.configuration.videos)==1,
                'Chaptered camera requires an explicit recording selection','missing_recording')
        files.append(v.video_id)
    return RecordingPolicyConfig(base.config_id,base.capture_id,base.configuration,
                                 selections=tuple(selections),file_video_ids=tuple(files))


from .run_names import next_sync_config_name


def import_recording_policy(connection,capture_id,document,recordings,proof_ids,*,verify_sources=True):
    """New configuration, complete edge selection, no reinterpretation of old keys."""
    from .time_maps import import_time_map
    recordings=tuple(recordings)
    require(recordings and all(len(r.chapters)>1 for r in recordings),
            'Recording policy selection requires chapter boundaries','missing_boundary')
    connection.execute('SAVEPOINT import_recording_policy')
    try:
        config=import_time_map(connection,capture_id,document,verify_sources=verify_sources,reuse=False)
        connection.execute('UPDATE sync_configs SET format=?,name=? WHERE id=?',
                           (FORMAT,next_sync_config_name(connection,capture_id,'Recording sync'),config))
        for recording in recordings:
            RecordingRepository(connection).put(recording)
            keys=tuple(proof_ids[recording.id])
            require(len(keys) == len(recording.chapters)-1,'Complete proof selection required','missing_boundary')
            for n,key in enumerate(keys):
                proof=BoundaryRepository(connection).load(key)
                require((proof.evidence.recording_id,proof.evidence.left_position,proof.evidence.right_position) == (recording.id,n,n+1),
                        'Proof belongs to another recording edge','invalid_binding')
                connection.execute('INSERT INTO sync_recording_policies VALUES (?,?,?,?,?)',(config,recording.id,n,n+1,key))
        from .sync_repository import SyncConfigRepository
        base=SyncConfigRepository(connection)._policy(config,capture_id,ConsumerRequirements())
        value=load_recording_policy(connection,base,ConsumerRequirements(capabilities=CAPABILITIES))
        connection.execute('RELEASE import_recording_policy')
        return value
    except BaseException:
        connection.execute('ROLLBACK TO import_recording_policy')
        connection.execute('RELEASE import_recording_policy')
        raise


class RecordingBindingRepository:
    """Parent recording rows compose existing child producer proofs; no raw key rewrite."""
    def __init__(self,connection):
        self.connection=connection

    def register(self,run_id,policy):
        from .detection_producers import DetectionProducerRepository
        producers=DetectionProducerRepository(self.connection).load(run_id,policy)
        require({p.video_id for p in producers} == {v.video_id for v in policy.configuration.videos},
                'Complete native child producer set required','producer_identity')
        owner=self.connection.execute('SELECT shot_id,sync_config_id,status FROM detection_runs WHERE id=?',(run_id,)).fetchone()
        require(owner is not None and tuple(owner)==(policy.capture_id,policy.config_id,'running'),
                'Running detection owner required','producer_identity')
        require(not self.connection.execute('SELECT 1 FROM detection_keypoints WHERE detection_run_id=? LIMIT 1',(run_id,)).fetchone(),
                'Existing detections cannot be relabelled as a recording','legacy_producer')
        rows=tuple((run_id,s.index.recording.id,s.index.recording.index_space_id) for s in policy.selections)
        self.connection.execute('SAVEPOINT bind_recording_detection')
        try:
            self.connection.executemany('INSERT INTO detection_recording_spaces VALUES (?,?,?)',rows)
            self.load(run_id,policy)
            self.connection.execute('RELEASE bind_recording_detection')
        except BaseException:
            self.connection.execute('ROLLBACK TO bind_recording_detection')
            self.connection.execute('RELEASE bind_recording_detection')
            raise

    def load(self,run_id,policy):
        owner=self.connection.execute('SELECT shot_id,sync_config_id FROM detection_runs WHERE id=?',(run_id,)).fetchone()
        require(owner is not None and tuple(owner)==(policy.capture_id,policy.config_id),'Recording detection owner mismatch','producer_identity')
        actual={tuple(r) for r in self.connection.execute('SELECT recording_id,index_space_id FROM detection_recording_spaces WHERE detection_run_id=?',(run_id,))}
        expected={(s.index.recording.id,s.index.recording.index_space_id) for s in policy.selections}
        require(actual==expected,'Missing or conflicting recording producer binding','producer_identity')
        return policy.selections

    def sequence_clocks(self, sequence_id, policy, children):
        from .detection_producers import DetectionProducerRepository
        row = self.connection.execute(
            'SELECT s.detection_run_id,s.shot_id,s.sync_config_id,r.status,r.detector_type,s.time_start_s,s.time_end_s '
            'FROM pose_observation_sequences s JOIN detection_runs r ON r.id=s.detection_run_id WHERE s.id=?',
            (sequence_id,)).fetchone()
        require(row is not None and tuple(row[1:5]) == (policy.capture_id,policy.config_id,'complete','aruco'),
                'Recording sequence owner mismatch', 'producer_identity')
        selections = self.load(row[0],policy)
        actual = DetectionProducerRepository(self.connection).load(row[0],policy)
        expected = tuple(p.sequence_binding(sequence_id) for p in actual)
        children = tuple(children)
        require(len(children) == len(expected) and {p.video_id:p for p in children} == {p.video_id:p for p in expected},
                'Sequence child bindings differ from persisted detection producers','producer_identity')
        stored = {r[0]:tuple(r[1:]) for r in self.connection.execute(
            'SELECT shot_video_id,ledger_id,index_space_id,verification_json FROM sync_observation_spaces WHERE sequence_id=?',
            (sequence_id,))}
        require(stored == {p.video_id:(p.canonical_ledger_id,p.index_space_id,p.verification) for p in expected},
                'Sequence child metadata differs from detection proofs','producer_identity')
        policy.validate_window(row[5],row[6])
        return tuple(policy.bind_recording(s.index.recording.id,
                     tuple(p for p in children if p.camera_id == s.index.recording.camera_instance_id))
                     for s in selections)

    def bind_sequence(self,sequence_id,policy,children):
        clocks = self.sequence_clocks(sequence_id,policy,children)
        expected = {(c.index.recording.id,c.index.recording.index_space_id) for c in clocks}
        stored = {tuple(r) for r in self.connection.execute(
            'SELECT recording_id,index_space_id FROM sync_recording_spaces WHERE sequence_id=?',(sequence_id,))}
        require(stored <= expected,'Immutable sequence recording binding differs','immutable_producer')
        self.connection.execute('SAVEPOINT bind_recording_sequence')
        try:
            self.connection.executemany('INSERT INTO sync_recording_spaces VALUES (?,?,?)',
                ((sequence_id,rid,space) for rid,space in sorted(expected-stored)))
            self.connection.execute('RELEASE bind_recording_sequence')
        except BaseException:
            self.connection.execute('ROLLBACK TO bind_recording_sequence')
            self.connection.execute('RELEASE bind_recording_sequence')
            raise
        return clocks

    def load_sequence(self,sequence_id,policy,children):
        clocks = self.sequence_clocks(sequence_id,policy,children)
        actual = {tuple(r) for r in self.connection.execute(
            'SELECT recording_id,index_space_id FROM sync_recording_spaces WHERE sequence_id=?',(sequence_id,))}
        require(actual == {(c.index.recording.id,c.index.recording.index_space_id) for c in clocks},
                'Missing or conflicting recording sequence binding','producer_identity')
        return clocks


@dataclass(frozen=True, slots=True)
class RecordingSyncJob:
    policy: RecordingPolicyConfig
    sequence_id: str
    producers: tuple
    recording_clocks: tuple
    file_job: object

    @property
    def config_id(self):
        return self.policy.config_id

    @property
    def configuration(self):
        return self.policy.configuration

    def bind_video(self, video_id):
        require(video_id in self.policy.file_video_ids and self.file_job is not None,
                'A chapter requires its explicit recording owner', 'recording_binding_required')
        return self.file_job.bind_video(video_id)

    def clock_for_camera(self, camera_id):
        for clock in self.recording_clocks:
            if clock.index.recording.camera_instance_id == camera_id:
                return clock
        child = next((p for p in self.producers if p.camera_id == camera_id
                      and p.video_id in self.policy.file_video_ids),None)
        require(child is not None,'Camera is outside the sequence producer set','producer_identity')
        return self.bind_video(child.video_id)


def load_recording_job(connection, sequence_id, policy, *, requirements=None):
    from .detection_producers import DetectionProducerRepository
    require(requirements is None or not set(CAPABILITIES)-set(requirements.capabilities),
            'Consumer lacks recording capabilities','unsupported_capability')
    row = connection.execute('SELECT detection_run_id,shot_id,sync_config_id FROM pose_observation_sequences WHERE id=?',
                             (sequence_id,)).fetchone()
    require(row is not None and tuple(row[1:]) == (policy.capture_id,policy.config_id),
            'Recording sequence configuration mismatch','producer_identity')
    producers = DetectionProducerRepository(connection).load(row[0],policy)
    bindings = tuple(p.sequence_binding(sequence_id) for p in producers)
    clocks = RecordingBindingRepository(connection).load_sequence(sequence_id,policy,bindings)
    files = tuple(p for p in bindings if p.video_id in policy.file_video_ids)
    file_job = SyncJobContext.build(TimeMap.from_snapshot(policy.configuration),files,
        config_id=policy.config_id,requirements=requirements) if files else None
    return RecordingSyncJob(policy,sequence_id,bindings,clocks,file_job)
