-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v110 -> v111: a camera's timing may come from a few stretches of its video
-- (camera_timings.mode 'quick'). SQLite cannot change a CHECK, so the table is made again; no other table
-- refers to it. The caller sets the version. Column documentation lives in session_schema.sql.
BEGIN;
CREATE TABLE camera_timings_new (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES capture_videos(id),
    video_sha256 TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('whole', 'quick')),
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
INSERT INTO camera_timings_new SELECT * FROM camera_timings;
DROP TABLE camera_timings;
ALTER TABLE camera_timings_new RENAME TO camera_timings;
CREATE INDEX idx_camera_timings_input ON camera_timings(video_id, input_sha256);
COMMIT;
