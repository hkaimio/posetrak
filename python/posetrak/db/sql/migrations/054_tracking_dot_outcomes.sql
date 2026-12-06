-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v94 -> v95: per-candidate outcomes of the tracker's dot assignment. Column documentation
-- lives in session_schema.sql.
BEGIN;

-- What the dot assignment did with each dot candidate of a tracking run: one row per candidate, camera and
-- tracker step, written by posetrak-tracker for every run with dot slots (switched off by --no-dot-outcomes).
-- It is the per-candidate summary of what tracking_assignment_trace holds per (candidate, slot) pair, so it is
-- small enough to keep always. Keypoint candidates are not recorded. Written once per run and subject:
-- a candidate that two subjects of a joint run may claim is recorded with the subject it was assigned to, else
-- with the subject of its cheapest slot.
CREATE TABLE IF NOT EXISTS tracking_dot_outcomes (
    run_id        TEXT    NOT NULL REFERENCES tracking_runs(id), -- the tracking run
    tracker_step  INTEGER NOT NULL,  -- tracker step the assignment was solved for
    camera_idx    INTEGER NOT NULL,  -- index into the run's active_camera_ids
    candidate_row INTEGER NOT NULL,  -- index into that camera/step's raw candidate list (as in tracking_assignment_trace)
    tracklet_id   INTEGER NOT NULL,  -- detector tracklet id of the candidate; -1 if it has none
    video_frame   INTEGER NOT NULL,  -- video frame of the camera the candidate was detected in
    x             REAL    NOT NULL,  -- candidate position x, undistorted pixels
    y             REAL    NOT NULL,  -- candidate position y, undistorted pixels
    -- assigned: won a slot; slot_taken: within the gate of a slot but that slot or the candidate went to
    -- another pairing; outside_gate: no slot within its gate; excluded: every slot was excluded by a cost
    -- modifier (excluded_by names the one that excluded the cheapest); no_slot: the camera had no slot to
    -- compare against
    outcome       TEXT    NOT NULL CHECK (outcome IN ('assigned', 'slot_taken', 'outside_gate', 'excluded', 'no_slot')),
    person_id     INTEGER NOT NULL,  -- subject index within the run (as in tracking_results) whose slot marker_idx is
    marker_idx    INTEGER,           -- index into the run's marker_names: the assigned slot, else the cheapest one; NULL for no_slot
    mahal_cost    REAL,              -- squared Mahalanobis distance to marker_idx after cost modifiers (raw when excluded); NULL for no_slot
    excluded_by   TEXT    NOT NULL DEFAULT '',  -- name of the cost modifier that excluded the pair (e.g. segmentation_mask) when outcome is excluded, else ''
    PRIMARY KEY (run_id, tracker_step, camera_idx, candidate_row)
) WITHOUT ROWID;

PRAGMA user_version = 95;
COMMIT;
