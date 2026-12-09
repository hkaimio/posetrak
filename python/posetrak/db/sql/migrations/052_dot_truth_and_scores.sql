-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v91 -> v92: frozen dot truth (dot_truth_sets, dot_truth_segments), dot scores
-- (dot_scores, dot_score_counts) and dot_assignment_proposals.placement_set_id. Column
-- documentation lives in session_schema.sql.
BEGIN;

ALTER TABLE dot_assignment_proposals ADD COLUMN placement_set_id TEXT;

CREATE TABLE IF NOT EXISTS dot_truth_sets (
    id               TEXT    PRIMARY KEY,
    trial_id         TEXT    NOT NULL REFERENCES trials(id),
    detection_run_id TEXT    NOT NULL REFERENCES detection_runs(id),
    range_id         TEXT,
    name             TEXT    NOT NULL,
    description      TEXT,
    time_start_s     REAL    NOT NULL,
    time_end_s       REAL    NOT NULL,
    proposal_set     TEXT,
    created_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
    UNIQUE (trial_id, detection_run_id, name)
);

CREATE TABLE IF NOT EXISTS dot_truth_segments (
    truth_id           TEXT    NOT NULL REFERENCES dot_truth_sets(id),
    camera_instance_id TEXT    NOT NULL,
    tracklet_id        INTEGER NOT NULL,
    first_frame        INTEGER NOT NULL,
    last_frame         INTEGER NOT NULL,
    label_kind         TEXT    NOT NULL CHECK (label_kind IN ('slot', 'not_a_marker', 'other')),
    subject_id         TEXT,
    slot_name          TEXT,
    method             TEXT    CHECK (method IN ('one', 'bulk', 'carried')),
    PRIMARY KEY (truth_id, camera_instance_id, tracklet_id, first_frame)
);

CREATE TABLE IF NOT EXISTS dot_scores (
    id                  TEXT    PRIMARY KEY,
    truth_id            TEXT    NOT NULL REFERENCES dot_truth_sets(id),
    subject_id          TEXT    NOT NULL,
    kind                TEXT    NOT NULL CHECK (kind IN ('tracking', 'proposals')),
    run_id              TEXT,
    proposal_set        TEXT,
    placement_set_id    TEXT,
    independence        TEXT    NOT NULL CHECK (independence IN ('independent', 'not_independent', 'unknown')),
    independence_reason TEXT,
    shown_in_review     INTEGER NOT NULL CHECK (shown_in_review IN (0, 1)),
    created_at          TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_dot_scores_truth ON dot_scores (truth_id);

CREATE TABLE IF NOT EXISTS dot_score_counts (
    score_id   TEXT    NOT NULL REFERENCES dot_scores(id),
    truth_kind TEXT    NOT NULL CHECK (truth_kind IN ('slot', 'not_a_marker', 'other')),
    truth_slot TEXT    NOT NULL,
    got_slot   TEXT    NOT NULL,
    confidence TEXT    NOT NULL,
    method     TEXT    NOT NULL,
    n          INTEGER NOT NULL,
    PRIMARY KEY (score_id, truth_kind, truth_slot, got_slot, confidence, method)
);

PRAGMA user_version = 92;
COMMIT;
