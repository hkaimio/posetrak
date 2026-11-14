-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS camera_recordings (
    -- Content-qualified immutable recording manifest identity.
    id TEXT PRIMARY KEY,
    -- Owning captures.id.
    capture_id TEXT NOT NULL REFERENCES captures(id),
    -- Owning camera_instances.id in the registry.
    camera_instance_id TEXT NOT NULL,
    -- Versioned canonical recording identity contract.
    identity_version TEXT NOT NULL,
    -- Content digest identifying this recording complete-file segment map; not a ledger ID.
    index_space_id TEXT NOT NULL UNIQUE,
    -- Number of retained decoded frames, not elapsed time.
    frame_count INTEGER NOT NULL CHECK(frame_count > 0) ,
    UNIQUE(id,index_space_id)
);

CREATE TRIGGER IF NOT EXISTS immutable_camera_recordings_update BEFORE UPDATE ON camera_recordings
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_camera_recordings_delete BEFORE DELETE ON camera_recordings
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS recording_chapters (
    -- Owning camera_recordings.id.
    recording_id TEXT NOT NULL REFERENCES camera_recordings(id),
    -- Zero-based immutable source order within the recording.
    position INTEGER NOT NULL CHECK(position >= 0),
    -- Actual chapter capture_videos.id; its locator is not identity.
    source_video_id TEXT NOT NULL REFERENCES capture_videos(id),
    -- Complete native sync_frame_ledgers.id; authoritative source hash, transform and PTS domains.
    ledger_id TEXT NOT NULL REFERENCES sync_frame_ledgers(id),
    -- Decoded native image width in pixels.
    width INTEGER NOT NULL CHECK(width > 0),
    -- Decoded native image height in pixels; coordinates are native-distorted-pixels.
    height INTEGER NOT NULL CHECK(height > 0),
    -- Inclusive camera-wide ordinal; local ordinal is global minus this value.
    global_first INTEGER NOT NULL CHECK(global_first >= 0),
    -- Exclusive camera-wide ordinal; chapter is the complete local range [0,end-first).
    global_end INTEGER NOT NULL CHECK(global_end > global_first) ,
    PRIMARY KEY(recording_id,position),
    UNIQUE(recording_id,source_video_id)
);

CREATE TRIGGER IF NOT EXISTS immutable_recording_chapters_update BEFORE UPDATE ON recording_chapters
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_recording_chapters_delete BEFORE DELETE ON recording_chapters
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS recording_boundary_verifications (
    -- Digest of immutable compiled boundary proof and producer evidence fingerprint.
    id TEXT PRIMARY KEY,
    -- Owning camera_recordings.id.
    recording_id TEXT NOT NULL REFERENCES camera_recordings(id),
    -- Left recording_chapters.position scoped by recording_id.
    left_position INTEGER NOT NULL,
    -- Adjacent right recording_chapters.position scoped by recording_id.
    right_position INTEGER NOT NULL CHECK(right_position = left_position + 1),
    -- Producer evidence category; optical is required for support.
    evidence_kind TEXT NOT NULL,
    -- Compiled conservative bridge qualification, not producer authority.
    status TEXT NOT NULL CHECK(status IN ('supported','unsupported')),
    -- Stable reason for support or refusal.
    reason_code TEXT NOT NULL,
    -- Version of producer empirical verifier.
    verifier_version TEXT NOT NULL,
    -- Validated optical/cadence profile version.
    profile_version TEXT NOT NULL,
    -- Common temporal reference; NULL means unknown.
    reference_key TEXT,
    -- Common emission epoch; NULL means unknown.
    emission_epoch_key TEXT,
    -- Conservative lower endpoint gap in seconds; NULL means unknown.
    delta_lower REAL,
    -- Conservative upper endpoint gap in seconds; NULL means unknown.
    delta_upper REAL,
    -- Conservative minimum missing sample count; NULL means unknown.
    missing_min INTEGER,
    -- Conservative maximum missing sample count; NULL means unknown.
    missing_max INTEGER,
    -- Known conservative bounds or unknown, including systematic terms.
    uncertainty_kind TEXT NOT NULL,
    -- Canonical SHA-256 of validated producer input, excluding compiled decisions.
    evidence_sha256 TEXT NOT NULL ,
    FOREIGN KEY(recording_id,left_position) REFERENCES recording_chapters(recording_id,position),
    FOREIGN KEY(recording_id,right_position) REFERENCES recording_chapters(recording_id,position),
    UNIQUE(id,recording_id,left_position,right_position),
    CHECK((delta_lower IS NULL AND delta_upper IS NULL) OR (delta_lower IS NOT NULL AND delta_upper IS NOT NULL AND delta_lower <= delta_upper)),
    CHECK((missing_min IS NULL AND missing_max IS NULL) OR (missing_min >= 0 AND missing_max >= missing_min))
);

CREATE TRIGGER IF NOT EXISTS immutable_recording_boundary_verifications_update BEFORE UPDATE ON recording_boundary_verifications
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_recording_boundary_verifications_delete BEFORE DELETE ON recording_boundary_verifications
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS recording_boundary_evidence (
    -- Owning immutable recording_boundary_verifications.id.
    verification_id TEXT PRIMARY KEY REFERENCES recording_boundary_verifications(id),
    -- Versioned canonical producer inputs only; normalized decision columns are excluded.
    payload_json TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS immutable_recording_boundary_evidence_update BEFORE UPDATE ON recording_boundary_evidence
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_recording_boundary_evidence_delete BEFORE DELETE ON recording_boundary_evidence
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS sync_recording_policies (
    -- Selecting sync_configs.id.
    sync_config_id TEXT NOT NULL REFERENCES sync_configs(id),
    -- Selected camera_recordings.id, deriving camera ownership.
    recording_id TEXT NOT NULL REFERENCES camera_recordings(id),
    -- Left chapter position selected by this policy.
    left_position INTEGER NOT NULL,
    -- Adjacent right chapter position selected by this policy.
    right_position INTEGER NOT NULL,
    -- Selected proof with matching recording and edge.
    verification_id TEXT NOT NULL REFERENCES recording_boundary_verifications(id) ,
    PRIMARY KEY(sync_config_id,recording_id,left_position),
    FOREIGN KEY(verification_id,recording_id,left_position,right_position) REFERENCES recording_boundary_verifications(id,recording_id,left_position,right_position)
);

CREATE TRIGGER IF NOT EXISTS immutable_sync_recording_policies_update BEFORE UPDATE ON sync_recording_policies
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_sync_recording_policies_delete BEFORE DELETE ON sync_recording_policies
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS detection_recording_spaces (
    -- Owning detection_runs.id; child raw detections stay chapter-local.
    detection_run_id TEXT NOT NULL REFERENCES detection_runs(id),
    -- Recording whose camera owns this run binding.
    recording_id TEXT NOT NULL REFERENCES camera_recordings(id),
    -- camera_recordings.index_space_id scoped to the same recording.
    index_space_id TEXT NOT NULL ,
    PRIMARY KEY(detection_run_id,recording_id),
    FOREIGN KEY(recording_id,index_space_id) REFERENCES camera_recordings(id,index_space_id)
);

CREATE TRIGGER IF NOT EXISTS immutable_detection_recording_spaces_update BEFORE UPDATE ON detection_recording_spaces
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_detection_recording_spaces_delete BEFORE DELETE ON detection_recording_spaces
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS sync_recording_spaces (
    -- Owning pose_observation_sequences.id.
    sequence_id TEXT NOT NULL REFERENCES pose_observation_sequences(id),
    -- Recording whose global ordinals identify observations.
    recording_id TEXT NOT NULL REFERENCES camera_recordings(id),
    -- camera_recordings.index_space_id scoped to the same recording.
    index_space_id TEXT NOT NULL ,
    PRIMARY KEY(sequence_id,recording_id),
    FOREIGN KEY(recording_id,index_space_id) REFERENCES camera_recordings(id,index_space_id)
);

CREATE TRIGGER IF NOT EXISTS immutable_sync_recording_spaces_update BEFORE UPDATE ON sync_recording_spaces
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_sync_recording_spaces_delete BEFORE DELETE ON sync_recording_spaces
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;
