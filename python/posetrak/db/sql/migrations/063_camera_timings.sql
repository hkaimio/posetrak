-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v108 -> v109: the timing of each camera by itself. The caller adds
-- trial_sync_config_history.selected_by and sets the version. Column documentation lives in session_schema.sql.
CREATE TABLE IF NOT EXISTS camera_timings (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES capture_videos(id),
    video_sha256 TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('whole')),
    status TEXT NOT NULL CHECK (status IN ('fine_decoded', 'ambiguous', 'coarse_only', 'not_found')),
    input_sha256 TEXT NOT NULL,
    target_sha256 TEXT NOT NULL,
    camera_mode_id TEXT NOT NULL,
    intrinsics_calibration_id TEXT,
    readout_ms REAL,
    options_json TEXT NOT NULL,
    clocks_json TEXT NOT NULL,
    decoder_json TEXT,
    bundle TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_camera_timings_input ON camera_timings(video_id, input_sha256);
