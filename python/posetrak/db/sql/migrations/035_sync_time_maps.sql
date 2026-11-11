-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0
-- The migration owner adds the format column before executing these table statements.

-- Policy-bearing configurations are deliberately distinct from legacy anchor configs.
CREATE TABLE IF NOT EXISTS sync_map_policies (
    sync_config_id TEXT PRIMARY KEY REFERENCES sync_configs(id), -- owning sync_configs.id
    schema_id TEXT NOT NULL, -- versioned time-map JSON schema identifier
    policy_json TEXT NOT NULL, -- lookup policy and required-capability JSON object
    metadata_json TEXT NOT NULL -- top-level source/analysis provenance JSON object
);
-- Immutable encoded-frame ledgers; IDs include source and decoder-index provenance.
CREATE TABLE IF NOT EXISTS sync_frame_ledgers (
    id TEXT PRIMARY KEY, -- canonical frame-index-space identity
    source_sha256 TEXT NOT NULL, -- SHA-256 of the encoded source file
    payload_json TEXT NOT NULL -- native integer PTS/time bases, ordinals, decoder policy and qualified translations
);
-- A video outcome in one configuration, including cameras with no usable model.
CREATE TABLE IF NOT EXISTS sync_map_videos (
    sync_config_id TEXT NOT NULL REFERENCES sync_configs(id), -- owning sync configuration
    shot_video_id TEXT NOT NULL REFERENCES capture_videos(id), -- source capture_videos.id, chapter-specific
    ledger_id TEXT NOT NULL REFERENCES sync_frame_ledgers(id), -- immutable native frame index
    metadata_json TEXT NOT NULL, -- camera/mode/transform/source-outcome JSON; excludes models and intervals
    PRIMARY KEY (sync_config_id, shot_video_id)
);
-- Clock/reference candidates exist independently of their qualified support intervals.
CREATE TABLE IF NOT EXISTS sync_clock_models (
    sync_config_id TEXT NOT NULL REFERENCES sync_configs(id), -- owning sync configuration
    shot_video_id TEXT NOT NULL REFERENCES capture_videos(id), -- native video domain
    model_id TEXT NOT NULL, -- model identity local to this video and configuration
    pts_segment INTEGER NOT NULL, -- zero-based native PTS continuity domain
    payload_json TEXT NOT NULL, -- posetrak.sync-model-body.v1 envelope; body excludes SQL id/pts_segment; null uncertainty stays unknown
    PRIMARY KEY (sync_config_id, shot_video_id, model_id)
);
-- Half-open canonical frame intervals; invalid holes are stored explicitly.
CREATE TABLE IF NOT EXISTS sync_time_intervals (
    sync_config_id TEXT NOT NULL REFERENCES sync_configs(id), -- owning sync configuration
    shot_video_id TEXT NOT NULL REFERENCES capture_videos(id), -- native video domain
    ordinal INTEGER NOT NULL, -- stable interval ordering inside this video
    first_frame INTEGER NOT NULL, -- inclusive canonical native ordinal
    end_frame INTEGER NOT NULL, -- exclusive canonical native ordinal
    model_id TEXT, -- sync_clock_models.model_id; NULL for an interval with no candidate model
    support TEXT NOT NULL, -- observed-supported, interpolated, extrapolated or invalid
    payload_json TEXT NOT NULL, -- posetrak.sync-interval-body.v1 envelope; body excludes SQL bounds/model/support; model_reference_present preserves absent vs NULL
    PRIMARY KEY (sync_config_id, shot_video_id, ordinal)
);
-- Explicit producer-index identity for an observation sequence and source video.
CREATE TABLE IF NOT EXISTS sync_observation_spaces (
    sequence_id TEXT NOT NULL REFERENCES pose_observation_sequences(id), -- owning immutable observation sequence
    shot_video_id TEXT NOT NULL REFERENCES capture_videos(id), -- encoded source video
    ledger_id TEXT NOT NULL REFERENCES sync_frame_ledgers(id), -- canonical ledger validated against this source
    index_space_id TEXT NOT NULL, -- canonical ledger ID or a validated translation ID
    verification_json TEXT NOT NULL, -- source hash, producer/validation provenance; never inferred from FPS
    PRIMARY KEY (sequence_id, shot_video_id)
);

-- Qualified foreign decoder translations are separate from the immutable canonical ledger.
CREATE TABLE IF NOT EXISTS sync_index_translations (
    id TEXT PRIMARY KEY, -- content-qualified translation identity
    payload_json TEXT NOT NULL -- source hash, decoder policy and explicit foreign-to-canonical rows
);
