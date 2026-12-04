-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v86 -> v87: dot_assignment_edits gains the kind 'split' (a tracklet cut into
-- parts) and the column method. The kind is in a CHECK constraint, so the table is rebuilt; the
-- rowid is copied because it orders edits made within the same second. Decisions made before keep
-- every value, with method NULL. Column documentation lives in session_schema.sql.
BEGIN;

CREATE TABLE dot_assignment_edits_new (
    id                 TEXT    PRIMARY KEY,
    trial_id           TEXT    NOT NULL REFERENCES trials(id),
    detection_run_id   TEXT    NOT NULL REFERENCES detection_runs(id),
    subject_id         TEXT,
    camera_instance_id TEXT    NOT NULL,
    tracklet_id        INTEGER NOT NULL,
    first_frame        INTEGER,
    last_frame         INTEGER,
    kind               TEXT    NOT NULL CHECK (kind IN ('assign', 'forbid', 'reject', 'other', 'split')),
    slot_name          TEXT,
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
    method             TEXT    CHECK (method IN ('one', 'bulk', 'carried'))
);
INSERT INTO dot_assignment_edits_new (rowid, id, trial_id, detection_run_id, subject_id, camera_instance_id,
        tracklet_id, first_frame, last_frame, kind, slot_name, created_at)
    SELECT rowid, id, trial_id, detection_run_id, subject_id, camera_instance_id,
        tracklet_id, first_frame, last_frame, kind, slot_name, created_at FROM dot_assignment_edits;
DROP TABLE dot_assignment_edits;
ALTER TABLE dot_assignment_edits_new RENAME TO dot_assignment_edits;
CREATE INDEX IF NOT EXISTS idx_dot_assignment_edits_lookup
    ON dot_assignment_edits (trial_id, detection_run_id, camera_instance_id, tracklet_id);

PRAGMA user_version = 87;
COMMIT;
