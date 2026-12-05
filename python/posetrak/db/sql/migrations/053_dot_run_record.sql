-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v92 -> v93: what a tracking run was given for its dots (columns of
-- tracking_run_persons, tracking_dot_rules) and what a proposal pass was run on
-- (dot_proposal_passes). Column documentation lives in session_schema.sql.
BEGIN;

ALTER TABLE tracking_run_persons ADD COLUMN dot_rules_recorded INTEGER;
ALTER TABLE tracking_run_persons ADD COLUMN dot_detection_run_id TEXT;
ALTER TABLE tracking_run_persons ADD COLUMN dot_edits_trial_id TEXT;
ALTER TABLE tracking_run_persons ADD COLUMN placement_set_id TEXT;

CREATE TABLE IF NOT EXISTS tracking_dot_rules (
    run_id             TEXT    NOT NULL REFERENCES tracking_runs(id),
    person_id          INTEGER NOT NULL,
    row_idx            INTEGER NOT NULL,
    camera_instance_id TEXT    NOT NULL,
    tracklet_id        INTEGER NOT NULL,
    first_frame        INTEGER,
    last_frame         INTEGER,
    kind               TEXT    NOT NULL CHECK (kind IN ('assign', 'suggest', 'forbid', 'reject', 'other')),
    slot_name          TEXT,
    origin             TEXT    NOT NULL CHECK (origin IN ('proposal', 'edit')),
    proposal_set       TEXT,
    PRIMARY KEY (run_id, person_id, row_idx)
);

CREATE TABLE IF NOT EXISTS dot_proposal_passes (
    id                 TEXT    PRIMARY KEY,
    proposal_set       TEXT    NOT NULL,
    detection_run_id   TEXT    NOT NULL REFERENCES detection_runs(id),
    subject_id         TEXT    NOT NULL,
    placement_set_id   TEXT,
    pose_run_id        TEXT,
    time_start_s       REAL    NOT NULL,
    time_end_s         REAL    NOT NULL,
    seg_quality_run_id TEXT,
    seg_revision       INTEGER,
    mask_label         INTEGER,
    skipped_cameras    TEXT    NOT NULL,
    max_cost_px        REAL    NOT NULL,
    sure_limit_px      REAL    NOT NULL,
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_dot_proposal_passes_set ON dot_proposal_passes (proposal_set);

PRAGMA user_version = 93;
COMMIT;
