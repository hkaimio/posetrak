-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v100 -> v101: subject calibration. Column documentation lives in session_schema.sql.
-- The columns trials.role and capture_persons/capture_objects.default_calibration_id are added by the caller.
BEGIN;

CREATE TABLE IF NOT EXISTS subject_calibrations (
    id                    TEXT PRIMARY KEY,
    subject_id            TEXT NOT NULL,
    trial_id              TEXT NOT NULL REFERENCES trials(id),
    kind                  TEXT NOT NULL CHECK (kind IN ('check', 'body', 'markers')),
    parent_id             TEXT,
    source_calibration_id TEXT,
    pose_detection_run_id TEXT,
    dot_detection_run_id  TEXT,
    skeleton_id           TEXT,
    placement_set_id      TEXT,
    method_json           TEXT NOT NULL,
    metrics_json          TEXT NOT NULL,
    created_at            TEXT NOT NULL,
    accepted_at           TEXT
);
CREATE INDEX IF NOT EXISTS idx_subject_calibrations_trial ON subject_calibrations (trial_id, subject_id, kind);
CREATE TABLE IF NOT EXISTS subject_keypoint_models (
    calibration_id TEXT NOT NULL REFERENCES subject_calibrations(id),
    landmark       TEXT NOT NULL,
    parent_joint   TEXT NOT NULL,
    offset_x       REAL NOT NULL,
    offset_y       REAL NOT NULL,
    offset_z       REAL NOT NULL,
    view_shift     BLOB,
    view_spread    BLOB,
    PRIMARY KEY (calibration_id, landmark)
);

PRAGMA user_version = 101;
COMMIT;
