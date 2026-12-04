-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v87 -> v88: the table dot_review_ranges. Column documentation lives in
-- session_schema.sql.
BEGIN;

CREATE TABLE IF NOT EXISTS dot_review_ranges (
    id                 TEXT    PRIMARY KEY,
    trial_id           TEXT    NOT NULL REFERENCES trials(id),
    detection_run_id   TEXT    NOT NULL REFERENCES detection_runs(id),
    name               TEXT    NOT NULL,
    time_start_s       REAL    NOT NULL,
    time_end_s         REAL    NOT NULL,
    role               TEXT    NOT NULL CHECK (role IN ('learn', 'score')),
    shown_proposal_set TEXT,
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_dot_review_ranges_lookup
    ON dot_review_ranges (trial_id, detection_run_id);

PRAGMA user_version = 88;
COMMIT;
