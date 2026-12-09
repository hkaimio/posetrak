-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v89 -> v90: the table dot_flag_dismissals. Column documentation lives in
-- session_schema.sql.
BEGIN;

CREATE TABLE IF NOT EXISTS dot_flag_dismissals (
    id                 TEXT    PRIMARY KEY,
    trial_id           TEXT    NOT NULL REFERENCES trials(id),
    detection_run_id   TEXT    NOT NULL REFERENCES detection_runs(id),
    camera_instance_id TEXT    NOT NULL,
    tracklet_id        INTEGER NOT NULL,
    first_frame        INTEGER NOT NULL,
    slot_name          TEXT    NOT NULL,
    reasons_json       TEXT    NOT NULL,
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_dot_flag_dismissals_lookup
    ON dot_flag_dismissals (trial_id, detection_run_id);

PRAGMA user_version = 90;
COMMIT;
