-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v90 -> v91: marker placement sets (marker_placement_sets, marker_placements,
-- marker_fit_inputs, marker_unplaced_clusters), capture_objects.default_skeleton_id and
-- dot_assignment_proposals.unsettled_previous_slot. Column documentation lives in session_schema.sql.
BEGIN;

ALTER TABLE capture_objects ADD COLUMN default_skeleton_id TEXT;
ALTER TABLE dot_assignment_proposals ADD COLUMN unsettled_previous_slot TEXT;

CREATE TABLE IF NOT EXISTS marker_placement_sets (
    id                 TEXT    PRIMARY KEY,
    subject_id         TEXT    NOT NULL,
    parent_id          TEXT,
    origin             TEXT    NOT NULL CHECK (origin IN ('calibrate', 'refit', 'review', 'edit', 'import')),
    name               TEXT    NOT NULL,
    note               TEXT,
    base_skeleton_id   TEXT    NOT NULL,
    skeleton_id        TEXT,
    pose_run_id        TEXT,
    detection_run_id   TEXT,
    seg_quality_run_id TEXT,
    seg_revision       INTEGER,
    truth_id           TEXT,
    time_start_s       REAL,
    time_end_s         REAL,
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_marker_placement_sets_subject
    ON marker_placement_sets (subject_id);

CREATE TABLE IF NOT EXISTS marker_placements (
    set_id             TEXT    NOT NULL REFERENCES marker_placement_sets(id),
    marker_name        TEXT    NOT NULL,
    row_idx            INTEGER NOT NULL,
    parent_joint       TEXT    NOT NULL,
    offset_x           REAL    NOT NULL,
    offset_y           REAL    NOT NULL,
    offset_z           REAL    NOT NULL,
    normal_x           REAL,
    normal_y           REAL,
    normal_z           REAL,
    marker_type        TEXT,
    source             TEXT    NOT NULL CHECK (source IN ('fitted', 'manual', 'nominal', 'imported')),
    fit_method         TEXT    CHECK (fit_method IN ('window', 'median', 'rays')),
    locked             INTEGER NOT NULL DEFAULT 0 CHECK (locked IN (0, 1)),
    review             TEXT    CHECK (review IN ('accepted', 'rejected')),
    n_samples          INTEGER,
    n_windows          INTEGER,
    n_cameras          INTEGER,
    spread_m           REAL,
    rms_px             REAL,
    runner_up          TEXT,
    runner_up_margin   REAL,
    confidence         TEXT    CHECK (confidence IN ('high', 'medium', 'low')),
    locked_disagreement_m REAL,
    PRIMARY KEY (set_id, marker_name)
);

CREATE TABLE IF NOT EXISTS marker_fit_inputs (
    set_id             TEXT    NOT NULL REFERENCES marker_placement_sets(id),
    detection_run_id   TEXT    NOT NULL,
    camera_instance_id TEXT    NOT NULL,
    tracklet_id        INTEGER NOT NULL,
    first_frame        INTEGER NOT NULL,
    last_frame         INTEGER NOT NULL,
    marker_name        TEXT    NOT NULL,
    PRIMARY KEY (set_id, detection_run_id, camera_instance_id, tracklet_id, first_frame)
);

CREATE TABLE IF NOT EXISTS marker_unplaced_clusters (
    set_id             TEXT    NOT NULL REFERENCES marker_placement_sets(id),
    cluster_idx        INTEGER NOT NULL,
    parent_joint       TEXT    NOT NULL,
    offset_x           REAL    NOT NULL,
    offset_y           REAL    NOT NULL,
    offset_z           REAL    NOT NULL,
    n_samples          INTEGER NOT NULL,
    n_windows          INTEGER NOT NULL,
    PRIMARY KEY (set_id, cluster_idx)
);

PRAGMA user_version = 91;
COMMIT;
