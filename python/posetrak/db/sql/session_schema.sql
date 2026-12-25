-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- session_schema.sql
-- Schema for per-session posetrak databases.
-- user_version is set programmatically by posetrak_db.py, not here.
--
-- Session databases are separate SQLite files from the registry.
-- Foreign keys into registry tables (camera_instances, intrinsics_calibrations, etc.)
-- are stored as TEXT IDs but CANNOT use SQLite REFERENCES across separate DB files.
-- Such cross-DB constraints are noted in comments only.
--
-- SELF-CONTAINMENT REQUIREMENT:
--   A session DB file must be fully portable — it must not depend on the registry DB
--   being present on the destination machine.  Concretely this means:
--     • camera_models, camera_modes, camera_instances rows that are referenced by
--       this session are duplicated into the session DB at creation time.
--     • intrinsics_calibrations rows are mirrored into the session DB whenever a
--       calibration is saved (even if the primary write goes to the registry DB).
--   The UI enforces this by writing to both connections whenever a separate registry
--   DB is in use (see IntrinsicsCalibDialog._mirror_to_session and the dual-write
--   pattern in InlineCreateModelDialog / InlineCreateCameraDialog).
--
-- Terminology:
--   capture     — one continuous camera recording (cameras on → off); owns video files.
--   trial       — a named, bounded time window within a capture (one technique/attempt).
--   detection_run — one pose-detection execution over a trial's time window.
-- FK columns referencing captures(id) and capture_videos(id) retain the historical
-- names shot_id / shot_video_id to avoid table-recreation migrations.

-- Top-level session record
CREATE TABLE IF NOT EXISTS mocap_sessions (
    id           TEXT PRIMARY KEY,
    recorded_at  TEXT NOT NULL,
    location     TEXT,
    notes        TEXT
);

-- Cameras that participated in this session.
-- Mode and intrinsics are per-video (on capture_videos), not per-session-camera,
-- so the same physical camera can be used in different modes across captures.
-- camera_instance_id  -- references registry: camera_instances(id)
CREATE TABLE IF NOT EXISTS session_cameras (
    session_id         TEXT NOT NULL REFERENCES mocap_sessions(id),
    camera_instance_id TEXT NOT NULL, -- references registry: camera_instances(id)
    label              TEXT,
    PRIMARY KEY (session_id, camera_instance_id)
);

-- A camera calibration of the session: one set of camera positions (extrinsic_entries) in one
-- world frame. Written once by a calibration method (posetrak.db.calibrations.insert_calibration);
-- only the name changes afterwards. Any capture of the session may use it
-- (captures.extrinsic_calibration_id), whichever capture it was calculated from.
CREATE TABLE IF NOT EXISTS extrinsic_calibrations (
    -- uuid of the calibration
    id            TEXT PRIMARY KEY,
    -- the session it belongs to: mocap_sessions.id
    session_id    TEXT NOT NULL REFERENCES mocap_sessions(id),
    -- when it was calculated or imported: UTC timestamp, ISO 8601; older rows may hold a date only
    calibrated_at TEXT NOT NULL,
    -- how it was made: 'wand-video-candidate', 'wand-positions' (a few resting positions of the
    -- wand and the scene markers), 'moving-box-anchor', 'rig-anchor', 'reanchor',
    -- 'pose2sim' (imported file), 'auto-sift' (control points and markers), 'dot-refinement'
    -- (another calibration refined from a tracking run's observations, see extrinsic_refinements) or a name given on
    -- the command line; NULL when not recorded
    method        TEXT,
    -- legacy: no current writer fills it; the fit is stored per camera, in fit_px of the entries
    rms_error     REAL,
    -- name given by the user; NULL shows the method with the local date and time
    name          TEXT,
    -- the capture whose footage the positions were calculated from: captures.id. Provenance only,
    -- without a foreign key: that capture may since have been deleted, or have stayed behind in a
    -- transfer. NULL for an imported file and where it was not recorded
    source_capture_id    TEXT,
    -- that capture's label when the calibration was made, which names it when the capture is not
    -- in this database, with its number in front ("12 Wand") in a calibration that came in a capture
    -- folder without that capture; NULL when source_capture_id is NULL
    source_capture_label TEXT,
    -- start of the footage used, seconds on the shared time of the source capture; NULL when the
    -- whole take or single frames were used, or it was not recorded
    source_start_s       REAL,
    -- end of that footage, seconds, exclusive; NULL exactly when source_start_s is NULL
    source_end_s         REAL,
    -- 1: the world frame has a floor (Z up, Z = 0 on the floor); 0: it has none (the frame of one
    -- camera); NULL: not recorded
    floor                INTEGER CHECK (floor IN (0, 1)),
    -- 1: calculated with a lens calibration that is not verified for the camera unit, so using it
    -- needs consent; 0: verified; NULL: not recorded
    provisional          INTEGER CHECK (provisional IN (0, 1))
);

-- How a calibration was refined from the observations of tracking runs: one row per calibration written by
-- `posetrak extrinsics refine` (posetrak.calibration.camera_refinement.store_refinement), with the row of
-- extrinsic_calibrations it describes. The base calibration and its lens calibrations are never changed.
CREATE TABLE IF NOT EXISTS extrinsic_refinements (
    -- the refined calibration: extrinsic_calibrations.id
    extrinsic_calibration_id TEXT PRIMARY KEY REFERENCES extrinsic_calibrations(id) ON DELETE CASCADE,
    -- the calibration the refinement started from, whose extrinsics the runs used:
    -- extrinsic_calibrations.id. Provenance only, without a foreign key, so that it may be deleted
    base_calibration_id      TEXT NOT NULL,
    -- what the fit used, JSON: the tracking_runs.id of the fitted and held-out runs, lens calibrations
    -- given on the command line (intrinsics_calibrations.id per camera label), step sampling, marker patterns, wand-corner file and weight, priors (rotation degrees, centre metres, relative
    -- focal; 0 held fixed), loss scale in pixels and the solver's evaluations
    inputs_json              TEXT NOT NULL,
    -- one object per camera, JSON list: label (camera_instances.label), camera_instance_id, base_lens_id
    -- (intrinsics_calibrations.id the runs were undistorted with), lens_id (the lens calibration to use with this calibration: a new row when focal_scale
    -- differs from 1, else base_lens_id), focal_scale (new over old focal length), rotation_deg (angle
    -- of the rotation change) and centre_shift_m (change of the centre in world coordinates, metres)
    cameras_json             TEXT NOT NULL,
    -- leave-one-camera-out residuals, JSON: for the fitted points ("fit") and each held-out run (keyed by
    -- tracking_runs.id), "before" and "after" lists of {label, kind ('run' or 'wand'), n, mean_px [x, y],
    -- rms_px}; undistorted pixels, observed minus projected, residuals over 30 px left out
    residuals_json           TEXT NOT NULL
);

-- The position of one camera in an extrinsic calibration; written with the calibration.
CREATE TABLE IF NOT EXISTS extrinsic_entries (
    -- the calibration: extrinsic_calibrations.id
    extrinsic_calibration_id  TEXT NOT NULL REFERENCES extrinsic_calibrations(id),
    -- the camera placed: camera_instances.id
    camera_instance_id        TEXT NOT NULL, -- references registry: camera_instances(id)
    -- world to camera rotation, 9 little-endian float64, row-major
    R                         BLOB NOT NULL,
    -- world to camera translation in metres, 3 little-endian float64
    t                         BLOB NOT NULL,
    -- reprojection error of this camera in pixels, as its method measures it: wand video, 95th
    -- percentile of held-out observations; box video, median over the box corners; control points,
    -- rig and stage markers, mean over the points. NULL: not recorded
    fit_px                    REAL,
    PRIMARY KEY (extrinsic_calibration_id, camera_instance_id)
);

-- A wand calibration is retained as an unapplied candidate until an explicit CLI apply action.
CREATE TABLE IF NOT EXISTS wand_extrinsic_candidates (
    -- Owning camera-pose set in extrinsic_calibrations.id; this is also the candidate ID.
    extrinsic_calibration_id TEXT PRIMARY KEY REFERENCES extrinsic_calibrations(id) ON DELETE CASCADE,
    -- Capture whose frames were used; references captures.id.
    capture_id TEXT NOT NULL REFERENCES captures(id),
    -- Pinned clock used to select and time native frames; references sync_configs.id.
    sync_config_id TEXT NOT NULL REFERENCES sync_configs(id),
    -- Immutable wand target geometry revision; references marker_body_definitions.id.
    marker_body_definition_id TEXT NOT NULL REFERENCES marker_body_definitions(id),
    -- Canonical JSON with selected stops, support mix, guard provenance, intrinsics, gauge and checks.
    -- A transfer carries the rows named by the ids in it that no column repeats (transfer_plan.py,
    -- JSON_PARENTS): add new ones there. Key intrinsics lists per solved camera camera_label,
    -- intrinsics_id (intrinsics_calibrations.id used by the solve) and provisional.
    -- Key floor_observations.periods lists the stationary wand periods of the take. Per period: id
    -- (1-based, time order), start_s and end_s (seconds on sync_config_id), usable and, when false,
    -- reason; and per label of each camera in one of the period's intervals: frames (ledger frame ordinal and native pts of the scanned frame
    -- nearest the middle), corners (per marker id four [x, y] distorted pixels of the oriented
    -- frame, averaged over the period, null for a corner that was not still, no entry for a marker
    -- without a still corner) and samples (per marker id, scanned frames showing it). A candidate
    -- without floor_observations cannot have its floor chosen; its analysis has to be run again.
    -- Key ground_frame with schema posetrak.wand-ground-frame.v2 (candidates made by choosing the
    -- floor of a stored one): status "ready"; derived_from (parent candidate id);
    -- operator_confirmed_flat; primary_period and secondary_periods (period ids); floor_reference
    -- (the offset record and body_revision_id, the marker_body_definitions.id it came from);
    -- plane (unit normal n and offset d in metres in the parent frame, height_sigma_m,
    -- direction_sigma_deg); T_ground_from_parent (R, t in metres); stops (per selected period:
    -- period_id, role, kind, height_residual_m, direction_difference_deg, rigid_fit_rms_m, flagged,
    -- leave_one_out with up_change_deg and largest_camera_height_change_m, null for a single stop);
    -- stop_spread_m (null for a single stop); warnings; floor_check (over the usable periods:
    -- margin_m, poses_checked, below, warning, not_checked, scope); cameras (heights in metres and
    -- optical-axis tilts in the ground frame).
    diagnostics_json TEXT NOT NULL,
    -- True when one or more camera intrinsics lack per-unit calibration.
    provisional INTEGER NOT NULL CHECK (provisional IN (0, 1)),
    -- UTC time it was applied to the capture above; NULL while that capture has never used it
    -- (another capture using it does not set this).
    applied_at TEXT,
    -- True only when the explicit --allow-provisional option was supplied at application.
    provisional_confirmation INTEGER NOT NULL DEFAULT 0 CHECK (provisional_confirmation IN (0, 1)),
    -- Inclusive shared-time start in seconds on sync_config_id; NULL for a whole-take solve.
    start_s REAL,
    -- Exclusive shared-time end in seconds on sync_config_id; NULL for a whole-take solve.
    end_s REAL CHECK ((start_s IS NULL AND end_s IS NULL)
                      OR (start_s IS NOT NULL AND end_s IS NOT NULL AND start_s < end_s))
);

-- Solved marker-body poses for this session: the portable calibration
-- rig's own anchor pose, and/or ordinary scattered scene tags. One row per
-- solved body INSTANCE, not per marker -- a rigid multi-marker body only
-- ever needs one pose, since every marker's world position follows from
-- definition + this pose (see anchor_from_marker_rig in
-- app/setup/fiducial_markers.py). marker_body_definition_id is NULL for a
-- lone scattered tag -- its local geometry is always just a single
-- marker's own square, nothing worth a bespoke YAML definition for -- and
-- the marker_type/dictionary/marker_id/marker_size columns cover that case
-- inline instead. See docs/roadmap/features/extrinsics-improvements/
-- extrinsics-improvements-design.md, section 10 (supersedes that design
-- doc's earlier scene_fiducial_markers sketch, which was never
-- implemented).
-- marker_body_definition_id -- references marker_body_definitions(id),
--   embedded in this session DB (see the SELF-CONTAINMENT REQUIREMENT
--   header above) -- not a SQL REFERENCES constraint, matching this file's
--   existing convention for columns pointing at a registry-origin table
--   (e.g. extrinsic_entries.camera_instance_id above).
-- R and t are little-endian float64 blobs (R: 9 elements row-major, t: 3
--   elements), body-local -> world, same convention as extrinsic_entries.
CREATE TABLE IF NOT EXISTS scene_marker_bodies (
    id                               TEXT PRIMARY KEY,
    session_id                       TEXT NOT NULL REFERENCES mocap_sessions(id),
    label                            TEXT NOT NULL,
    -- User-chosen name grouping every marker anchored together in one
    -- physical space (e.g. "room7") -- '' (not NULL -- SQLite's unique
    -- index treats every NULL as distinct, which would silently defeat
    -- this column's role in the uniqueness constraint below) for
    -- legacy/ungrouped rows. Lets a later capture in the same room pick
    -- "room7" from a list instead of the session's markers from every
    -- room loading together indiscriminately. Part of (session_id,
    -- group_name, label)'s uniqueness so two rooms can reuse the same
    -- tag id without colliding.
    group_name                       TEXT NOT NULL DEFAULT '',
    marker_body_definition_id        TEXT,
    marker_type                      TEXT,
    dictionary                       TEXT,
    marker_id                        TEXT,
    marker_size                      REAL,
    R                                BLOB NOT NULL,
    t                                BLOB NOT NULL,
    is_primary_anchor                INTEGER NOT NULL DEFAULT 0,
    source_extrinsic_calibration_id  TEXT REFERENCES extrinsic_calibrations(id),
    updated_at                       TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS scene_marker_bodies_unique
    ON scene_marker_bodies (session_id, group_name, label);

-- A capture is a single continuous camera recording within a session.
-- extrinsic_calibration_id is nullable: captures may be created before extrinsics are imported.
-- shot_id FK columns in other tables reference captures(id) (historical naming).
-- default_tracker_config_id -- references tracker_configs(id) (registry table,
--   also embedded in this session DB -- see the SELF-CONTAINMENT REQUIREMENT
--   header). Added in schema migration v38. Resolved trial -> capture ->
--   a checked-in baseline config when starting a new tracking run; NULL
--   falls through to the next level. Never mutated in place once set --
--   "editing" the default always creates a new tracker_configs row via
--   manage_config.edit_config() and repoints this column to it. See
--   docs/roadmap/features/configuration-improvements/config-improvements-design.md.
CREATE TABLE IF NOT EXISTS captures (
    id                       TEXT PRIMARY KEY, -- UUID; the capture daemon's id is kept by capture import
    session_id               TEXT NOT NULL REFERENCES mocap_sessions(id), -- the mocap session the capture belongs to
    extrinsic_calibration_id TEXT REFERENCES extrinsic_calibrations(id), -- camera calibration of the capture; NULL until one is solved or chosen
    capture_number           INTEGER NOT NULL, -- number within the session (capture-NNN folders)
    label                    TEXT, -- name of the capture, or NULL / ''
    notes                    TEXT, -- free-text comments, or NULL / ''
    default_tracker_config_id TEXT, -- registry tracker_configs.id new runs of the capture use; NULL: a checked-in baseline (see above)
    plan_id                  TEXT REFERENCES capture_plans(id) -- the capture's plan (capture_plans.id, a copy is in this session); NULL: none
);

-- A trial is a named, bounded time window within a capture: one technique, one attempt.
-- The user-facing unit of analysis (e.g. "shomenuchi shihonage take 1").
-- default_tracker_config_id -- see captures.default_tracker_config_id above;
--   resolved before the capture-level default when starting a new run.
CREATE TABLE IF NOT EXISTS trials (
    id           TEXT PRIMARY KEY, -- unique id of the trial
    capture_id   TEXT NOT NULL REFERENCES captures(id), -- the capture the trial is a time window of
    name         TEXT,             -- display name, or NULL
    time_start_s REAL,             -- start on the capture timeline, seconds; NULL: from the start of the capture
    time_end_s   REAL,             -- end on the capture timeline, seconds; NULL: to the end of the capture
    notes        TEXT,             -- free text, or NULL
    default_tracker_config_id TEXT, -- registry tracker_configs.id to track the trial with; NULL: the capture's default
    role         TEXT CHECK (role IN ('calibration')) -- 'calibration': a subject calibration trial; NULL: an ordinary trial
);

-- Named performers, defined once per capture rather than per detection run --
-- trials within one capture are near-certain to share the same physical
-- performers (see
-- docs/roadmap/features/configuration-improvements/config-improvements-design.md,
-- "Person model: promote identity to capture level"). A trial-level override
-- of an existing capture person's skeleton belongs to tracking_run_persons,
-- not here.
-- default_skeleton_id -- references registry: skeletons(id); nullable until assigned.
CREATE TABLE IF NOT EXISTS capture_persons (
    id                  TEXT PRIMARY KEY, -- unique id of the person in this capture; its subject has the same id
    capture_id          TEXT NOT NULL REFERENCES captures(id), -- the capture the person takes part in
    name                TEXT NOT NULL,    -- display name
    default_skeleton_id TEXT,             -- registry skeletons.id to track the person with; NULL until assigned
    notes               TEXT,             -- free text, or NULL
    created_at          TEXT NOT NULL,    -- UTC time the person was added
    default_calibration_id TEXT           -- subject_calibrations.id that made default_skeleton_id; NULL: chosen by hand or by another step
);

-- The object analog of capture_persons (marker-based-mocap design doc
-- §4.2): a physical prop instance participating in a capture. Carries no
-- geometry itself -- that lives in marker_body_definition_id's row; a
-- tracking skeleton is generated from it (posetrak.skeleton.
-- marker_body_to_skeleton), not authored here.
CREATE TABLE IF NOT EXISTS capture_objects (
    id                         TEXT PRIMARY KEY, -- unique id of the object; its subject has the same id
    capture_id                 TEXT NOT NULL REFERENCES captures(id), -- the capture it takes part in
    name                       TEXT NOT NULL,    -- display name
    marker_body_definition_id  TEXT NOT NULL REFERENCES marker_body_definitions(id), -- its geometry
    notes                      TEXT,             -- free text, or NULL
    created_at                 TEXT NOT NULL,    -- UTC time the object was added
    default_skeleton_id        TEXT,             -- registry skeletons.id to track it with; NULL: generated from the geometry
    default_calibration_id     TEXT              -- subject_calibrations.id that made default_skeleton_id; NULL: chosen by hand or by another step
);

-- A video file of a capture, one or more per camera (a long recording may be split into chapters).
-- Written by the setup wizard when videos are added by hand and by the capture daemon when it
-- registers files copied off the cameras. Other tables' shot_video_id columns reference
-- capture_videos(id) (historical naming).
CREATE TABLE IF NOT EXISTS capture_videos (
    id                        TEXT PRIMARY KEY, -- UUID, calculated from shot_id, the file's size and its first and last megabyte when the video is added (posetrak.db.db.video_id_for); random for a file that could not be read then, a second file of the same content in the capture, and videos of earlier versions; other tables refer to it as shot_video_id
    shot_id                   TEXT NOT NULL REFERENCES captures(id), -- the capture the video belongs to (historical column name)
    camera_instance_id        TEXT NOT NULL, -- references registry: camera_instances(id); the camera that recorded the video
    file_path                 TEXT NOT NULL, -- path of the file; relative paths are resolved against the registry's project_root, in the capture.db of a capture folder against that folder
    first_video_frame         INTEGER NOT NULL, -- index of the first frame of the file that belongs to the capture, 0-based
    last_video_frame          INTEGER NOT NULL, -- index of the last frame that belongs to the capture, inclusive
    actual_fps                REAL NOT NULL, -- frames per second the video was recorded at (119.88 for a nominal 120)
    camera_mode_id            TEXT,          -- references registry: camera_modes(id); the mode the video was recorded in; NULL if not known
    intrinsics_calibration_id TEXT,          -- references registry: intrinsics_calibrations(id); calibration used for this video; NULL if none chosen
    collected_at              TEXT,          -- ISO 8601 UTC time the file was copied into the capture folder, from the camera or from where a person had it; NULL for a file used where it is
    source_path               TEXT,          -- where the file was on the camera ('100GOPRO/GX010038.MP4'), or the full path it was copied from when that is not known; NULL if it was not copied
    sha256                    TEXT,          -- SHA-256 (lowercase hex) of the file: of the bytes received from the camera, or computed from the file on disk after it was added; NULL if not computed yet
    verify_status             TEXT,          -- what the check of the file against the capture found: 'ok', 'mode_mismatch', 'mode_assumed', 'mode_unknown' or 'unreadable'; NULL if not checked
    verify_notes              TEXT           -- explanation of verify_status for a person; NULL if none
);

-- Synchronisation configuration: maps each camera to a common time axis
CREATE TABLE IF NOT EXISTS sync_configs (
    id         TEXT PRIMARY KEY, -- synchronization configuration identity
    shot_id    TEXT NOT NULL REFERENCES captures(id), -- owning captures.id (historical column name)
    created_by TEXT, -- producing tool/method; NULL for unknown legacy provenance
    notes      TEXT, -- human notes; NULL when absent
    format     TEXT NOT NULL DEFAULT 'legacy-anchors', -- legacy-anchors, policy-time-map-v2 or policy-recording-map-v1; mandatory reader policy
    -- readable name, "Wand sync 2": "<kind> <n>" numbered per capture and kind, set when a time map is imported,
    -- renamable; NULL for configurations made by other tools (shown as created_by)
    name       TEXT
);

-- Per-camera sync points within a sync configuration.
-- Multiple rows per camera are allowed; the tracker uses all of them for
-- piecewise-linear timestamp interpolation between anchor frames.
-- camera_instance_id -- references registry: camera_instances(id)
CREATE TABLE IF NOT EXISTS sync_points (
    sync_config_id     TEXT    NOT NULL REFERENCES sync_configs(id),
    camera_instance_id TEXT    NOT NULL, -- references registry: camera_instances(id)
    shot_video_id      TEXT    NOT NULL REFERENCES capture_videos(id),
    video_frame        INTEGER NOT NULL,
    timestamp_s        REAL    NOT NULL,
    PRIMARY KEY (sync_config_id, camera_instance_id, video_frame)
);

-- Input layer for the graph-based sync solver (see sync_solver.py).
-- Each sync_anchor records one real-world event (e.g. LED flash, clap)
-- that was simultaneously visible in two or more camera videos.
CREATE TABLE IF NOT EXISTS sync_anchors (
    id         TEXT PRIMARY KEY,
    shot_id    TEXT NOT NULL REFERENCES captures(id),
    notes      TEXT
);

-- Per-video observation of a sync_anchor event.
-- video_frame: integer frame number (0-based) where the event is visible.
-- subframe: fractional frame from LED brightness peak fit; 0.0 for manual.
CREATE TABLE IF NOT EXISTS sync_anchor_observations (
    id             TEXT    PRIMARY KEY,
    sync_anchor_id TEXT    NOT NULL REFERENCES sync_anchors(id),
    shot_video_id  TEXT    NOT NULL REFERENCES capture_videos(id),
    video_frame    INTEGER NOT NULL,
    subframe       REAL    NOT NULL DEFAULT 0.0,
    UNIQUE (sync_anchor_id, shot_video_id)
);

-- A sequence of 2-D pose observations covering a time window of a capture.
-- name: user-assigned label (e.g. performer name or role).
-- pixels_are_undistorted: 1 if keypoint coordinates are already in undistorted
--   pixel space (K_new) and must NOT be undistorted by the tracker again;
--   0 if coordinates are in distorted pixel space (K_original) and the tracker
--   must apply undistortion.  Default 1 matches the current pipeline where pose
--   estimation runs on pre-undistorted video frames.
-- detection_run_id: optional link to the detection run that produced the observations.
CREATE TABLE IF NOT EXISTS pose_observation_sequences (
    id                      TEXT PRIMARY KEY,
    shot_id                 TEXT NOT NULL REFERENCES captures(id),
    sync_config_id          TEXT NOT NULL REFERENCES sync_configs(id),
    time_start_s            REAL NOT NULL,
    time_end_s              REAL NOT NULL,
    name                    TEXT,
    pose_model              TEXT,
    notes                   TEXT,
    pixels_are_undistorted  INTEGER NOT NULL DEFAULT 1,
    detection_run_id        TEXT REFERENCES detection_runs(id)
);

-- Maps integer person_id → human-readable person name within a sequence.
-- Written by finalise_to_db so assignment colours can be restored on reopen.
-- capture_person_id -- links to this capture's named performer (nullable:
--   NULL for rows written before the person model existed, or where the
--   free-text name wasn't matched to a capture_persons row); person_name
--   stays the display/CSV-export field regardless, mirroring the linked
--   row's name when set.
CREATE TABLE IF NOT EXISTS sequence_persons (
    sequence_id       TEXT    NOT NULL REFERENCES pose_observation_sequences(id), -- the sequence
    person_id         INTEGER NOT NULL,  -- index inside the sequence's blobs; 0 for the single person a finalised sequence holds
    person_name       TEXT    NOT NULL,  -- display / CSV-export name, mirrors the linked person's name when set
    capture_person_id TEXT    REFERENCES capture_persons(id), -- the capture's person; NULL for rows that predate the person model
    subject_id        TEXT,              -- capture_subjects.id of that person (the same value as capture_person_id); NULL if unknown. Object sequences have no row here, see manage_subject.subject_id_for_sequence
    PRIMARY KEY (sequence_id, person_id)
);

-- Individual 2-D pose observations: one row per (sequence, camera, frame, person, source)
-- kp_blob: little-endian float32 array shaped [n_keypoints, 3] (x, y, confidence)
-- camera_instance_id -- references registry: camera_instances(id)
-- noise_scale: measurement noise scale factor (bbox_w / pose_input_width)
-- source: 'body' | 'hand_l' | 'hand_r' | 'kp_candidates' — matches detection_keypoints.region_type's
--   spelling ('full_body' rows become source='body' here). 'kp_candidates' rows hold the several heatmap maxima
--   per keypoint of a candidate detection run (blob: int32 n, int32 n_fields, float32[n, n_fields] with
--   keypoint_idx, x, y, peak, rank, tracklet_id; not the [n_keypoints, 3] layout above; peak times the pose model's
--   confidence scale, like the confidence of the body row), their keypoint_idx
--   named by the sequence's pose_sequence_keypoints rows with obs_source 'kp_candidates'. Multiple sources can
--   coexist for the same (sequence, camera, frame, person); the C++ loader merges
--   them into one dense per-marker array, each source keeping its own noise_scale.
-- detection_run_id: the detection run that produced this row. Usually matches the
--   sequence's own detection_run_id, but tracked per-row so a source's provenance
--   is unambiguous even if that changes in the future.
CREATE TABLE IF NOT EXISTS pose_observations (
    sequence_id        TEXT    NOT NULL REFERENCES pose_observation_sequences(id),
    camera_instance_id TEXT    NOT NULL, -- references registry: camera_instances(id)
    video_frame        INTEGER NOT NULL,
    timestamp_s        REAL    NOT NULL,
    person_id          INTEGER NOT NULL,
    source             TEXT    NOT NULL DEFAULT 'body',
    detection_run_id   TEXT    REFERENCES detection_runs(id),
    kp_blob            BLOB    NOT NULL,
    noise_scale        REAL,
    PRIMARY KEY (sequence_id, camera_instance_id, video_frame, person_id, source)
);

-- Non-destructive keypoint edits applied on top of pose_observations.
-- kp_blob: float32[N,3] (x, y, is_outlier) — same N as pose_observations for the sequence.
-- kp_mask: uint8[ceil(N/8)] bitmask; bit i set means slot i is overridden.
CREATE TABLE IF NOT EXISTS pose_observation_edits (
    id                 TEXT PRIMARY KEY,
    sequence_id        TEXT NOT NULL REFERENCES pose_observation_sequences(id),
    camera_instance_id TEXT NOT NULL, -- references registry: camera_instances(id)
    video_frame        INTEGER NOT NULL,
    kp_blob            BLOB NOT NULL,
    kp_mask            BLOB NOT NULL,
    created_at         TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);

CREATE UNIQUE INDEX IF NOT EXISTS pose_observation_edits_unique
    ON pose_observation_edits (sequence_id, camera_instance_id, video_frame);

-- Keypoint manifest: names the slots of the keypoint blobs of one pose_observation_sequences row, per observation
-- source. Written by finalisation for every new sequence (a body pose model's keypoints, the hand21 keypoints of each
-- refined hand source, an object's marker corners). The reader binds a slot to the skeleton marker whose landmark
-- equals the row's name. A source of a sequence without rows here has the COCO-133 layout implied by
-- pose_observation_sequences.pose_model (every sequence finalised before this table was filled).
CREATE TABLE IF NOT EXISTS pose_sequence_keypoints (
    -- the sequence the slot belongs to: pose_observation_sequences.id
    sequence_id   TEXT NOT NULL REFERENCES pose_observation_sequences(id),
    -- the pose_observations.source whose kp_blob the row indexes: 'body', 'hand_l', 'hand_r' or 'kp_candidates' (the
    -- keypoint_idx column of a candidate blob; same names as the sequence's 'body' rows) (the '.refined' variant
    -- of a hand source uses its plain source's rows). 'body' also stands for the primary row of a sequence that has no
    -- body, such as the 'markers' row of an object sequence.
    obs_source    TEXT NOT NULL DEFAULT 'body',
    -- slot (0-based) in that kp_blob, an array of float32 (x, y, confidence)
    keypoint_idx  INTEGER NOT NULL,
    -- landmark the slot is matched against skeleton Marker.landmark with: '<model>:<keypoint>' ('soma77:LeftHand',
    -- 'coco133:left_elbow', 'hand21:left_index_1'), or '<marker>:c<0-3>' for a marker corner. A name without a model
    -- prefix (older SOMA sequences) also matches the landmark '<source>:<name>'.
    name          TEXT NOT NULL,
    -- model or detector the slot comes from: 'soma77', 'coco133', 'hand21' or 'aruco'
    source        TEXT NOT NULL,
    PRIMARY KEY (sequence_id, obs_source, keypoint_idx)
);

-- A single tracker execution record: one row per tracker execution, written by posetrak-tracker when it creates the run and updated when it ends.
CREATE TABLE IF NOT EXISTS tracking_runs (
    -- uuid of the run
    id                       TEXT PRIMARY KEY,
    -- the pose observations (one person or object) the run tracked: pose_observation_sequences.id
    observation_sequence_id  TEXT NOT NULL REFERENCES pose_observation_sequences(id),
    -- the tracker configuration used, a copy kept in this database: registry tracker_configs.id;
    -- '' for a calibration pose, which no tracker configuration made
    tracker_config_id        TEXT NOT NULL, -- references registry: tracker_configs(id)
    -- the skeleton tracked, a copy kept in this database: registry skeletons.id (per-person overrides are in tracking_run_persons)
    skeleton_id              TEXT NOT NULL, -- references registry: skeletons(id)
    -- the extrinsic calibration (camera poses) the run used
    extrinsic_calibration_id TEXT NOT NULL REFERENCES extrinsic_calibrations(id),
    -- the sync configuration (camera frame to time mapping) the run used
    sync_config_id           TEXT NOT NULL REFERENCES sync_configs(id),
    -- when the run was made: UTC timestamp, ISO 8601 with a trailing Z
    ran_at                   TEXT NOT NULL,
    -- version (git commit), build time and path of the tracker binary that produced the run; for a binary
    -- without --version the Python runner adds its path and file time; older rows hold no path
    -- 'calibration pose' marks a run that no tracker made: per-frame inverse kinematics of a calibration
    -- trial (posetrak.subject.pose), with no per-camera observation results and zero cov_diag
    posetrak_version         TEXT NOT NULL,
    -- JSON array of the run's camera labels, sorted: the cameras with observations for any subject tracked
    -- together (the order is the camera index in the result blobs and in the tracker config's camera lists)
    active_camera_ids        TEXT NOT NULL,
    -- JSON array of the marker names of the skeleton (the column order of the marker-indexed blobs)
    marker_names             TEXT NOT NULL,
    -- free text about the run; NULL when there is none
    notes                    TEXT,
    -- the trial the run belongs to: trials.id; NULL when it was run on a sequence outside a trial
    trial_id                 TEXT REFERENCES trials(id),
    -- display name the user gave the run, shown in the session tree and searched by it; NULL until the run is named
    name                     TEXT,
    -- 'running' while the tracker works, 'complete' after its last stage, 'failed' when it
    -- stopped with an error; a 'running' row with no recent run_progress is shown as
    -- interrupted and set 'failed' by "posetrak runs cleanup". Rows from before this
    -- column are 'complete'.
    status                   TEXT NOT NULL DEFAULT 'complete'
                             CHECK (status IN ('running', 'complete', 'failed')),
    -- when the run ended: UTC timestamp, ISO 8601 with a trailing Z; NULL while running
    -- and for runs from before the column
    completed_at             TEXT,
    -- error text of a failed run; NULL for any other status
    failure                  TEXT
);

-- Who a tracking run tracked (one row per tracked person or object in the run) and
-- the skeleton used for them. The tracker writes the row when it creates the run;
-- older runs were backfilled by migration v59.
CREATE TABLE IF NOT EXISTS tracking_run_persons (
    run_id      TEXT    NOT NULL REFERENCES tracking_runs(id), -- the tracking run
    person_id   INTEGER NOT NULL,  -- subject index used in this run's tracking_results rows
    skeleton_id TEXT    NOT NULL,  -- registry skeletons.id used for this subject (per-person override)
    capture_object_id TEXT REFERENCES capture_objects(id), -- set when the subject is a tracked object; NULL for a person
    subject_id  TEXT,              -- capture_subjects.id of the tracked person or object; NULL if it could not be resolved
    seg_quality_run_id TEXT REFERENCES seg_quality_runs(id), -- segmentation run whose masks gated this subject's candidates; NULL without a mask gate
    seg_mask_label INTEGER,        -- the subject's label (1-255) in those masks; NULL when seg_quality_run_id is NULL
    seg_revision INTEGER,          -- mask revision read; NULL when the masks are unversioned or there is no gate
    dot_rules_recorded INTEGER,    -- 1: tracking_dot_rules holds every dot rule the run was given for this subject, possibly none; NULL: not recorded (older runs, a tracker started outside the Python runner)
    dot_detection_run_id TEXT,     -- detection_runs.id whose tracklet ids the rules refer to; NULL without rules, or once that run is deleted
    dot_edits_trial_id TEXT,       -- trials.id whose review decisions the run was given; NULL without decisions, or once the trial is deleted
    placement_set_id TEXT,         -- marker_placement_sets.id the run was asked to track with (its composed skeleton is skeleton_id); NULL when the run was given a skeleton, or once that set is gone
    PRIMARY KEY (run_id, person_id)
);

-- The dot-tracklet rules a tracking run was given, one row per rule, copied by the Python
-- runner so that later edits and proposal passes do not change what the run is known to
-- have used. A subject with tracking_run_persons.dot_rules_recorded = 1 and no row here
-- was given none.
CREATE TABLE IF NOT EXISTS tracking_dot_rules (
    -- the tracking run
    run_id             TEXT    NOT NULL REFERENCES tracking_runs(id),
    -- subject index within the run (as in tracking_run_persons)
    person_id          INTEGER NOT NULL,
    -- position of the rule in what the tracker read; a later rule overrides an earlier one
    row_idx            INTEGER NOT NULL,
    -- the camera of the tracklet; references registry: camera_instances(id)
    camera_instance_id TEXT    NOT NULL,
    -- detector tracklet id in tracking_run_persons.dot_detection_run_id
    tracklet_id        INTEGER NOT NULL,
    -- first video frame the rule covers; NULL with last_frame: the whole tracklet
    first_frame        INTEGER,
    -- last video frame the rule covers; NULL with first_frame
    last_frame         INTEGER,
    -- 'assign' (the tracklet is the slot), 'suggest' (the slot only gets cheaper), 'forbid' (it is
    -- not the slot), 'reject' (not a marker) or 'other' (a marker of something else)
    kind               TEXT    NOT NULL CHECK (kind IN ('assign', 'suggest', 'forbid', 'reject', 'other')),
    -- marker name of the slot; NULL for 'reject' and 'other'
    slot_name          TEXT,
    -- 'proposal' (an automatic proposal) or 'edit' (a decision of a person)
    origin             TEXT    NOT NULL CHECK (origin IN ('proposal', 'edit')),
    -- dot_assignment_proposals.proposal_set the rule came from; NULL for an 'edit'
    proposal_set       TEXT,
    PRIMARY KEY (run_id, person_id, row_idx)
);

-- One execution of the proposal pass (`posetrak markers propose`): what its rows of
-- dot_assignment_proposals were computed from. A proposal set that was extended over
-- further time ranges has one row per pass. Sets saved from a review have none.
CREATE TABLE IF NOT EXISTS dot_proposal_passes (
    -- unique id of the pass (generate_id)
    id                 TEXT    PRIMARY KEY,
    -- dot_assignment_proposals.proposal_set the pass wrote its rows to
    proposal_set       TEXT    NOT NULL,
    -- detection_runs.id of the dot candidates assigned
    detection_run_id   TEXT    NOT NULL REFERENCES detection_runs(id),
    -- capture_subjects.id of the person or object whose slots were assigned
    subject_id         TEXT    NOT NULL,
    -- marker_placement_sets.id that predicted the slots; NULL once that set is gone
    placement_set_id   TEXT,
    -- tracking_runs.id of the pose run that predicted the bones; NULL once that run is deleted
    pose_run_id        TEXT,
    -- start of the range, seconds on the detection run's timing
    time_start_s       REAL    NOT NULL,
    -- end of the range, same time scale
    time_end_s         REAL    NOT NULL,
    -- seg_quality_runs.id of the mask tracklets had to lie on; NULL without a mask, or once deleted
    seg_quality_run_id TEXT,
    -- revision of that mask that was read; NULL without a mask or when it is unversioned
    seg_revision       INTEGER,
    -- the subject's label (1-255) in that mask; NULL without a mask, and for a subject of a masked
    -- pass over several that has no label and whose tracklets were taken by nearness to its slots
    mask_label         INTEGER,
    -- JSON array of camera labels left out of the pass; '[]' for none
    skipped_cameras    TEXT    NOT NULL,
    -- furthest a tracklet could be from a slot it was proposed as, distorted pixels
    max_cost_px        REAL    NOT NULL,
    -- furthest a proposal tagged high could be from its slot, distorted pixels
    sure_limit_px      REAL    NOT NULL,
    -- UTC time the pass was stored
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_dot_proposal_passes_set ON dot_proposal_passes (proposal_set);

-- When a running job (a tracking_runs or detection_runs row) last made progress, so
-- a job whose process died can be told from one that is still working: a 'running'
-- row whose updated_at is older than posetrak.db.run_status.STALE_AFTER_S is
-- interrupted. Written by the tracker with each batch of results and by the
-- detection writers with each batch of detections; the row is deleted when the job
-- ends or is cleaned up. No row means the job has not reported yet (its start time
-- is used instead).
CREATE TABLE IF NOT EXISTS run_progress (
    -- tracking_runs.id or detection_runs.id of the running job (no foreign key: it names a row of either table)
    run_id     TEXT PRIMARY KEY,
    -- UTC time of the newest batch written, ISO 8601 with a trailing Z
    updated_at TEXT NOT NULL
);

-- Per-frame tracking results
-- state    : little-endian float64 blob, STORAGE-indexed:
--              [root_pos(3), root_axis_angle(3), joint_angles(K_storage),
--               root_vel(3), root_angvel(3), joint_velocities(K_storage)]
--            where K_storage = SkeletonLayout::total_storage_dof_count() --
--            every SPHERICAL joint always occupies 3 slots here, even if one
--            of its axes is locked by equal limits.
-- cov_diag : little-endian float64 blob, ERROR-STATE-indexed (the diagonal
--            of the UKF's own covariance matrix):
--              [root_pos(3), root_ori(3), joint_pos(K_active),
--               root_vel(3), root_angvel(3), joint_vel(K_active)]
--            where K_active = SkeletonLayout::joint_active_dof_count() -- a
--            locked SPHERICAL axis contributes no slot here. K_active <
--            K_storage whenever any joint in the skeleton has a locked axis,
--            so state and cov_diag are NOT the same length in general and
--            must never be indexed with the same offset arithmetic; see
--            SkeletonLayout::build_index_map_from() (state, storage-indexed)
--            vs. build_error_index_map_from() (cov_diag, error-indexed).
--
-- Hierarchical solver runs (see tracking_run_stages below and
-- docs/roadmap/features/hierarchical-solver/hierarchical-solver-design.md):
-- each row still spans the person's FULL, unmodified skeleton -- there is no
-- separate run/row per stage -- even though every stage's own Tracker only
-- estimates a subset of joints (e.g. "main", "HandL", "HandR"). Each stage
-- read-modify-writes only the index range it owns:
--   * The first stage to write a row (the one holding the skeleton's true
--     floating root) expands both state and cov_diag to full width before
--     writing. State's not-yet-solved range is filled with rest-pose
--     defaults; cov_diag's is filled with a placeholder variance derived
--     from the run's own tracker_configs.init_joint_std/init_velocity_std
--     (NOT a real per-DOF uncertainty).
--   * Every later stage (e.g. a hand child) patches its own owned range in
--     both blobs with its real solved values -- state via
--     build_index_map_from(), cov_diag via build_error_index_map_from().
-- Whether a given DOF's cov_diag entry is a real value or still the
-- placeholder is NOT recoverable by sniffing the blob -- check
-- tracking_run_stages.status for that DOF's owning group instead.
CREATE TABLE IF NOT EXISTS tracking_results (
    run_id                TEXT    NOT NULL REFERENCES tracking_runs(id),
    person_id             INTEGER NOT NULL,
    tracker_step          INTEGER NOT NULL,
    is_smoothed           INTEGER NOT NULL DEFAULT 0,
    timestamp_s           REAL    NOT NULL,
    tracking_lost         INTEGER NOT NULL DEFAULT 0,
    n_inlier_observations INTEGER,
    cov_condition_number  REAL,
    nis_value             REAL,
    nis_dof               INTEGER,
    state                 BLOB    NOT NULL,
    cov_diag              BLOB    NOT NULL,
    PRIMARY KEY (run_id, person_id, tracker_step, is_smoothed)
);

-- Per-frame observation residuals / projected observations
-- obs_blob: little-endian float32 blob — projected 2-D marker observations
CREATE TABLE IF NOT EXISTS tracking_obs_results (
    run_id       TEXT    NOT NULL REFERENCES tracking_runs(id),
    person_id    INTEGER NOT NULL,
    tracker_step INTEGER NOT NULL,
    obs_blob     BLOB    NOT NULL,
    PRIMARY KEY (run_id, person_id, tracker_step)
);

-- Assignment-decision trace: every (candidate, marker slot) pair the shared
-- dot-assignment phase (dot_assignment.cpp, resolve_dot_assignment()) costed
-- for a frame, not just the winner tracking_obs_results records -- the "why
-- was detection N (not) assigned to slot X in frame F" instrumentation.
-- Opt-in and scoped to a requested
-- step range at tracking time (--trace-assignment-start/--trace-assignment-end
-- on posetrak-tracker track); a run made without those flags writes no rows
-- here at all. camera_idx/marker_idx index into the owning tracking_runs
-- row's own active_camera_ids/marker_names JSON arrays, the same convention
-- tracking_obs_results.obs_blob's two axes already use.
CREATE TABLE IF NOT EXISTS tracking_assignment_trace (
    run_id              TEXT    NOT NULL REFERENCES tracking_runs(id), -- the tracking run
    person_id           INTEGER NOT NULL,  -- subject index within the run (as in tracking_results)
    tracker_step        INTEGER NOT NULL,  -- tracker step the assignment was solved for
    camera_idx          INTEGER NOT NULL,  -- index into the run's active_camera_ids
    candidate_row       INTEGER NOT NULL,  -- index into that camera/step's raw candidate list
    tracklet_id         INTEGER NOT NULL,  -- detector tracklet id of the candidate; -1 if it has none
    candidate_x         REAL    NOT NULL,  -- candidate position x, undistorted pixels
    candidate_y         REAL    NOT NULL,  -- candidate position y, undistorted pixels
    marker_idx          INTEGER NOT NULL,  -- index into the run's marker_names: the slot this row costs the candidate against
    mahal_cost          REAL    NOT NULL,  -- raw squared Mahalanobis distance, before modifiers
    final_cost          REAL    NOT NULL,  -- cost after modifiers (== mahal_cost if none fired); 1e9 when a modifier excluded the pair
    excluded_by         TEXT    NOT NULL DEFAULT '',  -- name of the CostModifier that excluded the pair (e.g. segmentation_mask), or ''
    in_final_assignment INTEGER NOT NULL DEFAULT 0     -- 1 iff this pair won its camera's Hungarian solve
);
CREATE INDEX IF NOT EXISTS idx_tracking_assignment_trace_lookup
    ON tracking_assignment_trace (run_id, person_id, tracker_step);

-- What the dot assignment did with each dot candidate of a tracking run: one row per candidate, camera and
-- tracker step, written by posetrak-tracker for a run whose explain topics (tracker_configs.explain) include
-- 'dots' and that has dot slots. It is the per-candidate summary of what tracking_assignment_trace holds per
-- (candidate, slot) pair; it is large (about 100 MB per minute of tracking), hence opt-in. Keypoint candidates
-- are not recorded. Written once per run and subject:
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
);

-- The heatmap maximum a tracking run took for each keypoint of each frame when it chose keypoint candidates
-- over a time window (tracker_configs.kp_candidate_choice = 'window'): the picks the run's filter used as its
-- fixed observations, so an editor shows them without recomputing the choice. One row per (run, person,
-- camera), written by posetrak-tracker when the choice phase has finished. A run with the per-step assignment
-- or without candidates writes none.
CREATE TABLE IF NOT EXISTS tracking_kp_picks (
    -- the tracking run
    run_id                      TEXT    NOT NULL REFERENCES tracking_runs(id),
    -- subject index within the run (as in tracking_results)
    person_id                   INTEGER NOT NULL,
    -- the camera of the picks; references registry: camera_instances(id)
    camera_instance_id          TEXT    NOT NULL,
    -- number of frames of the camera the person has candidates for, within the loaded window
    n_frames                    INTEGER NOT NULL,
    -- width of the picks arrays: the highest keypoint index of the sequence's candidate manifest plus one
    n_keypoints                 INTEGER NOT NULL,
    -- little-endian int32[n_frames]: video frame (capture_videos frame index) of each row, ascending
    video_frames                BLOB    NOT NULL,
    -- little-endian int32[n_frames, n_keypoints], row-major: detection tracklet id of the candidate picked
    -- for the keypoint in that frame; -1 = no pick (no candidate left, or the keypoint is not bound to a
    -- marker of the skeleton); -2 = picked but the candidate has no tracklet
    tracklet_ids                BLOB    NOT NULL,
    -- int8[n_frames, n_keypoints], row-major: heatmap rank of the picked candidate (0 = the strongest
    -- maximum of its keypoint in that frame); -1 = no pick
    ranks                       BLOB    NOT NULL,
    -- keypoint-frames of this camera with at least one candidate before the strict mask filter
    n_candidate_keypoint_frames INTEGER NOT NULL,
    -- of those, the keypoint-frames the strict mask filter left without a candidate; 0 when the filter is off
    n_filter_emptied            INTEGER NOT NULL,
    -- keypoint-frames with a pick
    n_picked                    INTEGER NOT NULL,
    PRIMARY KEY (run_id, person_id, camera_instance_id)
);

-- Automatic proposals of which marker slot each dot tracklet is, made without the
-- tracker from the stored poses of a tracking run (posetrak.markers.autolabel).
-- One row per tracklet lying on the subject, assigned or not. Written
-- by the proposal pass, one proposal_set per execution, and only read by the
-- review tools; a re-run adds a new set, it never rewrites an old one.
CREATE TABLE IF NOT EXISTS dot_assignment_proposals (
    -- unique id of the proposal (generate_id)
    id                 TEXT    PRIMARY KEY,
    -- the detection run whose dot candidates carry the tracklet
    detection_run_id   TEXT    NOT NULL REFERENCES detection_runs(id),
    -- capture_subjects.id of the person or object the slot belongs to; NULL if the capture has a single subject
    subject_id         TEXT,
    -- the camera that saw the tracklet; references registry: camera_instances(id)
    camera_instance_id TEXT    NOT NULL,
    -- detector tracklet id, unique per detection run and camera
    tracklet_id        INTEGER NOT NULL,
    -- first video frame (of that camera's video) of the tracklet
    first_frame        INTEGER NOT NULL,
    -- last video frame of the tracklet
    last_frame         INTEGER NOT NULL,
    -- the proposed marker: a Marker name of the skeleton, e.g. wrist_rad_L; NULL for a tracklet on
    -- the person that no slot fitted (confidence 'none'), kept so that it can be assigned by hand
    slot_name          TEXT,
    -- median distance in distorted pixels between the tracklet and the slot's predicted position
    cost_px            REAL    NOT NULL,
    -- extra cost in pixels of the next best free slot; large means unambiguous
    margin_px          REAL    NOT NULL,
    -- cross-camera check: 'corroborated', 'conflict' or 'alone'
    support            TEXT    NOT NULL,
    -- 'high', 'medium' or 'review': how far the proposal can be trusted without a human; 'none' without a slot
    confidence         TEXT    NOT NULL,
    -- the tracking run whose stored poses predicted the slots; NULL if unknown
    pose_run_id        TEXT    REFERENCES tracking_runs(id),
    -- groups the rows of one execution of the proposal pass
    proposal_set       TEXT    NOT NULL,
    -- UTC time the row was written
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
    -- why a proposal with a slot is not 'high': 'may_switch' (part of the tracklet sits on another slot),
    -- 'conflict' (another camera's tracklet of the slot does not meet it), 'slot_taken' (a nearer slot was
    -- held by another tracklet), 'far' (cost_px over the sure limit) or 'small_margin'; the first that
    -- applies in this order. NULL for a 'high' row, a row without a slot and rows written before this column
    check_reason       TEXT,
    -- first video frame of the longest stretch in which another slot is clearly nearer than slot_name;
    -- NULL if there is no such stretch or the row predates the test
    switch_first_frame INTEGER,
    -- last video frame of that stretch; NULL as above
    switch_last_frame  INTEGER,
    -- the nearer slot in that stretch, a Marker name of the skeleton, or '<subject name>/<marker>'
    -- where subjects of a joint pass share the marker name; NULL as above
    switch_slot        TEXT,
    -- for a proposal that a refit had changed and nobody had decided when the set was saved from a
    -- review: the slot proposed before the change, '' if it had none. NULL: no unsettled change
    unsettled_previous_slot TEXT,
    -- marker_placement_sets.id whose placements predicted the slots of this proposal set; NULL if not
    -- recorded (the proposals were made from a file) or once that set is gone
    placement_set_id   TEXT
);
CREATE INDEX IF NOT EXISTS idx_dot_assignment_proposals_lookup
    ON dot_assignment_proposals (detection_run_id, camera_instance_id, tracklet_id);

-- Human decisions about dot tracklets, made in the dot-assignment review and kept per
-- trial like keypoint edits. 'assign' says the tracklet is slot_name, 'forbid' that it
-- is not slot_name (many forbids may apply to one tracklet), 'reject' that it is not
-- a marker at all (clutter, a reflection) and 'other' that it is a marker of another subject
-- (a prop, another person) and so belongs to no slot of this one; both have slot_name NULL. The frame range limits an edit to part of a
-- tracklet, whose identity can jump between dots; NULL range means the whole tracklet.
-- A later row overrides an earlier one for the same tracklet, slot and frames.
-- 'split' is not a decision about identity: it says that a further part of the tracklet begins at
-- first_frame, so that the parts are shown and decided separately (by ranged edits). It is not
-- passed to the tracker, and deleting it joins the parts.
CREATE TABLE IF NOT EXISTS dot_assignment_edits (
    -- unique id of the edit (generate_id)
    id                 TEXT    PRIMARY KEY,
    -- the trial the edit belongs to
    trial_id           TEXT    NOT NULL REFERENCES trials(id),
    -- the detection run whose tracklet ids the edit refers to
    detection_run_id   TEXT    NOT NULL REFERENCES detection_runs(id),
    -- capture_subjects.id the slot belongs to; NULL if the capture has a single subject
    subject_id         TEXT,
    -- the camera that saw the tracklet; references registry: camera_instances(id)
    camera_instance_id TEXT    NOT NULL,
    -- detector tracklet id, unique per detection run and camera
    tracklet_id        INTEGER NOT NULL,
    -- video frame range the edit covers, inclusive; both NULL for the whole tracklet.
    -- For 'split', the first frame of the part that begins there
    first_frame        INTEGER,
    -- last frame of the range, inclusive; NULL with first_frame, and for 'split'
    last_frame         INTEGER,
    -- 'assign', 'forbid', 'reject', 'other' or 'split'
    kind               TEXT    NOT NULL CHECK (kind IN ('assign', 'forbid', 'reject', 'other', 'split')),
    -- Marker name the edit is about; NULL for 'reject', 'other' and 'split'
    slot_name          TEXT,
    -- UTC time the edit was made; the latest edit wins
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
    -- how the decision was made: 'one' (decided on this tracklet or part), 'bulk' (set on many at
    -- once without opening each) or 'carried' (copied from another detection run).
    -- NULL for 'split' and for edits stored before the method was recorded
    method             TEXT    CHECK (method IN ('one', 'bulk', 'carried')),
    -- dot_assignment_edits.id of the decision of another detection run that a 'carried' edit was
    -- copied from; that row may have been removed since. NULL for every other edit
    carried_from_id    TEXT
);
CREATE INDEX IF NOT EXISTS idx_dot_assignment_edits_lookup
    ON dot_assignment_edits (trial_id, detection_run_id, camera_instance_id, tracklet_id);

-- Time ranges of a dot-assignment review, per trial and detection run, made in the review or by
-- 'posetrak markers range'. A 'learn' range is footage whose decisions may be used to fit and
-- propose; a 'score' range is held out to score against. Time outside every range counts as
-- learning footage. A score range overlaps no other range of its trial and detection run.
CREATE TABLE IF NOT EXISTS dot_review_ranges (
    -- unique id of the range (generate_id)
    id                 TEXT    PRIMARY KEY,
    -- the trial the range belongs to
    trial_id           TEXT    NOT NULL REFERENCES trials(id),
    -- the detection run whose timing and tracklets the review is about
    detection_run_id   TEXT    NOT NULL REFERENCES detection_runs(id),
    -- display name, unique per trial and detection run, e.g. A
    name               TEXT    NOT NULL,
    -- start of the range, seconds on the detection run's timing
    time_start_s       REAL    NOT NULL,
    -- end of the range (excluded), same time scale
    time_end_s         REAL    NOT NULL,
    -- 'learn' or 'score'
    role               TEXT    NOT NULL CHECK (role IN ('learn', 'score')),
    -- score range: dot_assignment_proposals.proposal_set shown inside it during the review; set when
    -- the range is first shown and a set covers it. NULL before that, and for a learn range
    shown_proposal_set TEXT,
    -- UTC time the range was made
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_dot_review_ranges_lookup
    ON dot_review_ranges (trial_id, detection_run_id);

-- Flags of a dot review that a person has cleared: a row says that what the review flagged about a
-- decision (geometry disagreeing with it) is no cause for concern. Written by the review
-- ('Clear flag'), removed by 'Restore' or undo; the decision itself is not touched. The rows of a
-- decision count together: its flag stays hidden while it says nothing that none of them records.
CREATE TABLE IF NOT EXISTS dot_flag_dismissals (
    -- unique id of the dismissal (generate_id)
    id                 TEXT    PRIMARY KEY,
    -- the trial of the review
    trial_id           TEXT    NOT NULL REFERENCES trials(id),
    -- the detection run whose tracklet ids the row refers to
    detection_run_id   TEXT    NOT NULL REFERENCES detection_runs(id),
    -- the camera that saw the tracklet; references registry: camera_instances(id)
    camera_instance_id TEXT    NOT NULL,
    -- detector tracklet id, unique per detection run and camera
    tracklet_id        INTEGER NOT NULL,
    -- first video frame of the decided stretch of the tracklet that was flagged
    first_frame        INTEGER NOT NULL,
    -- marker name decided on that stretch; a stretch decided differently is flagged anew
    slot_name          TEXT    NOT NULL,
    -- what the flag said when cleared, a JSON list of ["twice" | "rays", "camera id#tracklet id" of
    -- the other dot], ["far", nearer marker name] and ["switch", nearer marker name, first frame,
    -- last frame]
    reasons_json       TEXT    NOT NULL,
    -- UTC time the flag was cleared
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_dot_flag_dismissals_lookup
    ON dot_flag_dismissals (trial_id, detection_run_id);

-- One immutable version of one subject's marker placements: where the dot slots of a person or a
-- rigid object sit in the bone frames of a base skeleton. Written by 'posetrak markers import' and
-- by 'Save placements' in the dot review. A set is never updated; every change writes a new set.
-- Rows lose a reference below when the row referred to is deleted.
CREATE TABLE IF NOT EXISTS marker_placement_sets (
    -- unique id of the set (generate_id)
    id                 TEXT    PRIMARY KEY,
    -- capture_subjects.id of the person or object the markers are on
    subject_id         TEXT    NOT NULL,
    -- marker_placement_sets.id this version was made from; NULL for a first version or once that set is gone
    parent_id          TEXT,
    -- what made it: 'calibrate', 'refit', 'review' (saved from the refit of a dot review), 'edit'
    -- (a change by hand) or 'import' (read from an attachment set file)
    origin             TEXT    NOT NULL CHECK (origin IN ('calibrate', 'refit', 'review', 'edit', 'import')),
    -- display name
    name               TEXT    NOT NULL,
    -- free text, or NULL
    note               TEXT,
    -- skeletons.id whose bone frames the offsets are expressed in
    base_skeleton_id   TEXT    NOT NULL,
    -- skeletons.id composed from the base and the usable rows of this set, the one the tracker is
    -- given; NULL if no row is usable
    skeleton_id        TEXT,
    -- tracking_runs.id of the pose run the fit used; NULL for 'import' and 'edit', or once deleted
    pose_run_id        TEXT,
    -- detection_runs.id of the dot detection run the fit used; NULL as above
    detection_run_id   TEXT,
    -- seg_quality_runs.id of the mask the fit used; NULL without a mask, or once deleted
    seg_quality_run_id TEXT,
    -- revision of that mask that was read; NULL without a mask or when it is unversioned
    seg_revision       INTEGER,
    -- dot_truth_sets.id a refit used; NULL otherwise, for a refit from several truth sets (its fit
    -- inputs say what it used) and once that truth set is gone
    truth_id           TEXT,
    -- start of the calibrated range, seconds on the detection run's timing; NULL if not a calibration
    time_start_s       REAL,
    -- end of that range (excluded), same time scale; NULL with time_start_s
    time_end_s         REAL,
    -- UTC time the set was written
    created_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_marker_placement_sets_subject
    ON marker_placement_sets (subject_id);

-- One dot slot of a placement set.
CREATE TABLE IF NOT EXISTS marker_placements (
    -- marker_placement_sets.id of the set
    set_id             TEXT    NOT NULL REFERENCES marker_placement_sets(id),
    -- slot name, a Marker name of the composed skeleton
    marker_name        TEXT    NOT NULL,
    -- position of the row in the set, from 0; the order of the markers in the composed skeleton
    row_idx            INTEGER NOT NULL,
    -- joint of the base skeleton the marker rides on
    parent_joint       TEXT    NOT NULL,
    -- centre of the observed dot in that bone's frame, metres
    offset_x           REAL    NOT NULL,
    offset_y           REAL    NOT NULL, -- second coordinate of that position, metres
    offset_z           REAL    NOT NULL, -- third coordinate of that position, metres
    -- outward direction in the bone's frame, a unit vector; all three NULL: visible from any side
    normal_x           REAL,
    normal_y           REAL,             -- second component of the normal, or NULL
    normal_z           REAL,             -- third component of the normal, or NULL
    -- the physical marker, free text such as 'flat' or 'ball'; NULL if not recorded; informative only
    marker_type        TEXT,
    -- 'fitted' (from footage), 'manual' (set by hand), 'nominal' (a catalog or body-model position,
    -- not measured) or 'imported' (read from a file)
    source             TEXT    NOT NULL CHECK (source IN ('fitted', 'manual', 'nominal', 'imported')),
    -- 'window', 'median' (of triangulated dots) or 'rays' (least squares on camera rays); NULL unless fitted
    fit_method         TEXT    CHECK (fit_method IN ('window', 'median', 'rays')),
    -- 1: calibration and refit copy the row unchanged
    locked             INTEGER NOT NULL DEFAULT 0 CHECK (locked IN (0, 1)),
    -- NULL (not judged), 'accepted' or 'rejected'; a rejected row is not in the composed skeleton,
    -- a nominal one only if accepted
    review             TEXT    CHECK (review IN ('accepted', 'rejected')),
    -- samples behind the fit (two-camera moments, or ray observations for 'rays'); NULL if not recorded
    n_samples          INTEGER,
    -- calibration windows behind the fit; NULL if not recorded
    n_windows          INTEGER,
    -- cameras that saw the labelled dots; 1 means the position is unverified; NULL if not recorded
    n_cameras          INTEGER,
    -- scatter of the samples in the bone frame, metres; NULL if not computed
    spread_m           REAL,
    -- reprojection error of the fit, pixels; NULL if not computed
    rms_px             REAL,
    -- the next best slot for the same dots, a marker name; NULL if none
    runner_up          TEXT,
    -- its extra cost over this slot, in the units of the calibration's cost; NULL if none
    runner_up_margin   REAL,
    -- 'high', 'medium' or 'low'; NULL if not rated
    confidence         TEXT    CHECK (confidence IN ('high', 'medium', 'low')),
    -- distance of the latest fit from a locked row's offset, metres; NULL if the row is not locked or
    -- no fit was made
    locked_disagreement_m REAL,
    PRIMARY KEY (set_id, marker_name)
);

-- The labelled dots a fit used, one row per tracklet and slot: with the rows of the parent sets this
-- says which footage a placement has seen. A set made by calibration records its range in the header
-- and no rows; an imported set records neither.
CREATE TABLE IF NOT EXISTS marker_fit_inputs (
    -- marker_placement_sets.id of the fitted set
    set_id             TEXT    NOT NULL REFERENCES marker_placement_sets(id),
    -- detection_runs.id whose tracklet ids and frames the row refers to
    detection_run_id   TEXT    NOT NULL,
    -- the camera that saw the tracklet; references registry: camera_instances(id)
    camera_instance_id TEXT    NOT NULL,
    -- detector tracklet id, unique per detection run and camera
    tracklet_id        INTEGER NOT NULL,
    -- first video frame used
    first_frame        INTEGER NOT NULL,
    -- last video frame used, inclusive; frames between that fall in a score range were not used
    last_frame         INTEGER NOT NULL,
    -- slot the dots were labelled as, a marker name of the set
    marker_name        TEXT    NOT NULL,
    PRIMARY KEY (set_id, detection_run_id, camera_instance_id, tracklet_id, first_frame)
);

-- A frozen copy of human decisions about the dot tracklets of a stretch of footage: what proposals
-- and tracking runs are scored against. Written by "posetrak markers freeze" from a review range or
-- from a truth file, and never changed.
CREATE TABLE IF NOT EXISTS dot_truth_sets (
    -- unique id of the truth set (generate_id)
    id               TEXT    PRIMARY KEY,
    -- the trial whose review was frozen: trials.id
    trial_id         TEXT    NOT NULL REFERENCES trials(id),
    -- detection_runs.id whose tracklet ids and frames the segments refer to
    detection_run_id TEXT    NOT NULL REFERENCES detection_runs(id),
    -- dot_review_ranges.id that was frozen; NULL for truth imported from a file. The range may have
    -- been removed since; the span below is what counts
    range_id         TEXT,
    -- display name, unique per trial and detection run
    name             TEXT    NOT NULL,
    -- free text, or NULL
    description      TEXT,
    -- start of the frozen span, seconds on the detection run's timing
    time_start_s     REAL    NOT NULL,
    -- end of the span (excluded), same time scale
    time_end_s       REAL    NOT NULL,
    -- dot_assignment_proposals.proposal_set pinned on a score range, on screen while it was reviewed;
    -- NULL for a learn range (what was on screen is not recorded) and for imported truth
    proposal_set     TEXT,
    -- UTC time the set was frozen
    created_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
    UNIQUE (trial_id, detection_run_id, name)
);

-- The decided stretches of a truth set, one row per tracklet and run of frames with one label.
-- Frames nobody had decided about have no row and are not scored.
CREATE TABLE IF NOT EXISTS dot_truth_segments (
    -- dot_truth_sets.id of the set
    truth_id           TEXT    NOT NULL REFERENCES dot_truth_sets(id),
    -- the camera that saw the tracklet; references registry: camera_instances(id)
    camera_instance_id TEXT    NOT NULL,
    -- detector tracklet id, unique per detection run and camera
    tracklet_id        INTEGER NOT NULL,
    -- first video frame (of that camera's video) of the stretch
    first_frame        INTEGER NOT NULL,
    -- last video frame of the stretch, inclusive
    last_frame         INTEGER NOT NULL,
    -- what the person said the dot is: 'slot' (a marker slot), 'not_a_marker' (clutter) or 'other'
    -- (a marker of something that is not a subject of the capture)
    label_kind         TEXT    NOT NULL CHECK (label_kind IN ('slot', 'not_a_marker', 'other')),
    -- capture_subjects.id of the subject whose slot it is; NULL unless label_kind is 'slot'
    subject_id         TEXT,
    -- the marker slot, a Marker name of that subject's skeleton; NULL unless label_kind is 'slot'
    slot_name          TEXT,
    -- how it was decided: 'one', 'bulk' or 'carried', as for a review decision; NULL if the
    -- decision did not record it or came from a truth file
    method             TEXT    CHECK (method IN ('one', 'bulk', 'carried')),
    PRIMARY KEY (truth_id, camera_instance_id, tracklet_id, first_frame)
);

-- One result of scoring proposals or a tracking run against a truth set, for one subject. Written by
-- "posetrak markers score" and never changed; the figures are queries on dot_score_counts.
CREATE TABLE IF NOT EXISTS dot_scores (
    -- unique id of the score (generate_id)
    id                  TEXT    PRIMARY KEY,
    -- dot_truth_sets.id scored against
    truth_id            TEXT    NOT NULL REFERENCES dot_truth_sets(id),
    -- capture_subjects.id of the scored person or object
    subject_id          TEXT    NOT NULL,
    -- what was scored: 'tracking' (run_id) or 'proposals' (proposal_set)
    kind                TEXT    NOT NULL CHECK (kind IN ('tracking', 'proposals')),
    -- tracking_runs.id scored; NULL for 'proposals' and once that run is deleted
    run_id              TEXT,
    -- dot_assignment_proposals.proposal_set scored; NULL for 'tracking'
    proposal_set        TEXT,
    -- marker_placement_sets.id behind what was scored; NULL if the records name none or several,
    -- and once that set is gone
    placement_set_id    TEXT,
    -- whether anything that produced what is scored had seen the truth's span: 'independent',
    -- 'not_independent' or 'unknown' (the records do not say)
    independence        TEXT    NOT NULL CHECK (independence IN ('independent', 'not_independent', 'unknown')),
    -- why it is not independent or not known; NULL if independent
    independence_reason TEXT,
    -- 1 if the scored proposals were the ones on screen while the score range was reviewed, else 0
    shown_in_review     INTEGER NOT NULL CHECK (shown_in_review IN (0, 1)),
    -- UTC time the score was computed
    created_at          TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_dot_scores_truth ON dot_scores (truth_id);

-- Frame counts of a score by what the truth says and what was given. Truth tracklets with frames
-- used in a fit behind the scored placements are left out.
CREATE TABLE IF NOT EXISTS dot_score_counts (
    -- dot_scores.id of the score
    score_id   TEXT    NOT NULL REFERENCES dot_scores(id),
    -- the truth label: 'slot' (a slot of the scored subject), 'not_a_marker', or 'other' (a marker
    -- that is not the scored subject's, another subject's slot included)
    truth_kind TEXT    NOT NULL CHECK (truth_kind IN ('slot', 'not_a_marker', 'other')),
    -- the slot of the truth, a Marker name; for truth_kind 'other' that is another subject's slot,
    -- '<subject name>:<marker>'; '' otherwise
    truth_slot TEXT    NOT NULL,
    -- the slot of the scored subject that was proposed or took the dot, a Marker name; '<subject
    -- name>:<marker>' for a proposal of another subject's slot (not a slot given by the scored
    -- subject); '' for none
    got_slot   TEXT    NOT NULL,
    -- proposal scores: the confidence tag of the scored proposal, 'none' for a tracklet without
    -- one; '' for tracking scores
    confidence TEXT    NOT NULL,
    -- how the truth was decided ('one', 'bulk' or 'carried'), '' where the truth does not say
    method     TEXT    NOT NULL,
    -- frames: tracklet-frames of the truth for 'proposals', every third labelled frame the tracker
    -- stepped at for 'tracking'
    n          INTEGER NOT NULL,
    PRIMARY KEY (score_id, truth_kind, truth_slot, got_slot, confidence, method)
);

-- Rigid dot clusters a calibration found that no slot took: where missing slots, and markers worn but
-- not in the catalog, show up.
CREATE TABLE IF NOT EXISTS marker_unplaced_clusters (
    -- marker_placement_sets.id of the calibration
    set_id             TEXT    NOT NULL REFERENCES marker_placement_sets(id),
    -- number of the cluster within the set, from 0
    cluster_idx        INTEGER NOT NULL,
    -- joint of the base skeleton the cluster moves with
    parent_joint       TEXT    NOT NULL,
    -- position in that bone's frame, metres
    offset_x           REAL    NOT NULL,
    offset_y           REAL    NOT NULL, -- second coordinate of that position, metres
    offset_z           REAL    NOT NULL, -- third coordinate of that position, metres
    -- samples behind the position
    n_samples          INTEGER NOT NULL,
    -- calibration windows the cluster was seen in
    n_windows          INTEGER NOT NULL,
    PRIMARY KEY (set_id, cluster_idx)
);

-- Hierarchical body/hand solver: one row per (run, person, skeleton group)
-- the solver treats as its own filter pass (e.g. "main", "HandL", "HandR").
-- Every stage read-modify-writes the same tracking_results/
-- tracking_obs_results rows for its owned DOF/marker range rather than
-- getting its own run_id -- this table gives an atomic per-stage
-- completion boundary, the staleness flag a parent re-run needs to
-- invalidate every child stage that consumed its smoothed trajectory, and
-- a progress surface for the UI. See
-- docs/roadmap/features/hierarchical-solver/hierarchical-solver-design.md.
CREATE TABLE IF NOT EXISTS tracking_run_stages (
    run_id       TEXT    NOT NULL REFERENCES tracking_runs(id),
    person_id    INTEGER NOT NULL,
    group_name   TEXT    NOT NULL,
    status       TEXT    NOT NULL DEFAULT 'pending'
                 CHECK (status IN ('pending', 'running', 'complete', 'stale')),
    started_at   TEXT,
    completed_at TEXT,
    PRIMARY KEY (run_id, person_id, group_name)
);

-- Detection runs: one row per execution of a detection pipeline (person pose, coded
-- markers or reflective dots). Written by `detect run`, the GUI detection dialogs and the
-- import commands; append-only: a finished run is never rewritten (a new stage reads it
-- and writes a new run).
CREATE TABLE IF NOT EXISTS detection_runs (
    -- uuid of the run
    id                  TEXT PRIMARY KEY,
    -- captures.id (historical column name)
    shot_id             TEXT NOT NULL REFERENCES captures(id),
    -- sync_configs.id the run's range (time_start_s, time_end_s) and the seconds of its results are on, and that
    -- maps its frames to capture time. Stored frame numbers (detection_keypoints.video_frame and what refers to them)
    -- are the video file's own: on a time map the position in the file's frame list, whatever timing, so runs
    -- reading the same files can share decisions across timings. Steps that combine cameras need the timing.
    sync_config_id      TEXT NOT NULL REFERENCES sync_configs(id),
    -- trials.id the run belongs to; NULL when the run is not tied to a trial
    trial_id            TEXT REFERENCES trials(id),
    -- start of the covered range on the capture timeline, seconds
    time_start_s        REAL NOT NULL,
    -- end of that range, seconds
    time_end_s          REAL NOT NULL,
    -- box source: person detector name ('yolox-x'), 'segmentation' (boxes from mask labels),
    -- 'detection-run' (boxes copied from source_detection_run_id), or 'aruco:<dictionary>'
    detector_model      TEXT NOT NULL,
    -- pose model name ('rtmpose-l-133kp', 'soma77-vitpose-h'); '' for marker runs
    pose_model          TEXT NOT NULL,
    -- version of the person detector; NULL or '' when unknown
    detector_version    TEXT,
    -- version of the pose model; NULL or '' when unknown
    pose_version        TEXT,
    -- person detector confidence threshold the run was made with
    detector_conf       REAL NOT NULL DEFAULT 0.3,
    -- keypoint confidence threshold recorded with the run
    pose_conf_threshold REAL NOT NULL DEFAULT 0.3,
    -- pose model input width, pixels; NULL for marker runs
    pose_input_width    INTEGER,
    -- pose model input height, pixels; NULL for marker runs
    pose_input_height   INTEGER,
    -- 'running', 'complete' or 'failed'
    status              TEXT NOT NULL DEFAULT 'running',
    -- UTC ISO-8601 time the run started
    created_at          TEXT NOT NULL,
    -- UTC ISO-8601 time the run ended; NULL while it is running
    completed_at        TEXT,
    -- 'pose' (every run before markers existed), 'aruco' (coded-marker and dot runs), 'blob', ...
    detector_type       TEXT NOT NULL DEFAULT 'pose',
    -- detector and estimator options as JSON: pose runs record the estimator options (flip test,
    -- crop enlargement, refinement, decoding, mask gate, hand pass); marker runs the dictionary,
    -- marker ids and dot settings (marker-mocap-design.md §4.1); NULL for older runs
    config_json         TEXT,
    -- capture_objects.id of the object a marker run tracks; NULL for person (pose) runs
    capture_object_id   TEXT REFERENCES capture_objects(id),
    -- seg_quality_runs.id whose masks gave the boxes or gated the heatmaps of a pose run, or kept the
    -- subject out of the dot detector's background in a marker run; NULL when no mask was used
    -- (and for every run made before this column existed)
    seg_quality_run_id  TEXT REFERENCES seg_quality_runs(id),
    -- mask revision of that segmentation run that was read; NULL while masks are not versioned
    seg_revision        INTEGER,
    -- detection_runs.id whose person boxes this run copied instead of detecting them; NULL otherwise
    source_detection_run_id TEXT REFERENCES detection_runs(id),
    -- readable name, "<kind> <n>" ("Dots 4", "Markers 1", "Pose 2"), numbered per trial (per capture for a run
    -- outside a trial) and kind and never reused; set when the run is created, renamable; NULL = not named
    name                TEXT
);

-- Raw keypoints produced by pose estimation, keyed by detection run.
-- keypoints: float32 blob shaped [n_kp, 3] (x, y, confidence) in distorted px; for region_type 'kp_candidates'
--   the candidate blob instead (int32 n, int32 n_fields = 6, float32[n, 6]: keypoint_idx, x, y, peak, rank,
--   tracklet_id; x, y in distorted px, rank 0 = strongest maximum of the keypoint, tracklet_id -1 = unlinked and
--   unique per (detection run, camera) otherwise), written by detection runs made with candidates.
-- region_type: 'full_body' | 'hand_l' | 'hand_r' | 'kp_candidates' | 'dots' | 'markers'.
-- noise_scale: bbox_w / pose_input_width, used when converting to pose_observations.
CREATE TABLE IF NOT EXISTS detection_keypoints (
    detection_run_id    TEXT NOT NULL REFERENCES detection_runs(id),
    shot_video_id       TEXT NOT NULL REFERENCES capture_videos(id),
    video_frame         INTEGER NOT NULL,
    track_id            INTEGER NOT NULL,
    region_type         TEXT NOT NULL DEFAULT 'full_body',
    keypoints           BLOB NOT NULL,
    noise_scale         REAL,
    PRIMARY KEY (detection_run_id, shot_video_id, video_frame, track_id, region_type)
);

-- Person detections: one row per (detection run, video, frame, track, region type).
-- Model-agnostic; supports full-body, face, and hand detection models.
-- region_type: 'full_body' | 'face' | 'hand_l' | 'hand_r'
-- track_id: detection tracker ID, assigned before person identity is known.
CREATE TABLE IF NOT EXISTS person_detections (
    detection_run_id    TEXT NOT NULL REFERENCES detection_runs(id),
    shot_video_id       TEXT NOT NULL REFERENCES capture_videos(id),
    video_frame         INTEGER NOT NULL,
    track_id            INTEGER NOT NULL,
    region_type         TEXT    NOT NULL DEFAULT 'full_body',
    model_name          TEXT,
    bbox_x              REAL,
    bbox_y              REAL,
    bbox_w              REAL,
    bbox_h              REAL,
    confidence          REAL,
    PRIMARY KEY (detection_run_id, shot_video_id, video_frame, track_id, region_type)
);

CREATE INDEX IF NOT EXISTS idx_person_detections_run_video
    ON person_detections(detection_run_id, shot_video_id, video_frame);

-- Segmentation quality run: parameters and provenance for one segmentation
-- (Cutie interactive init, or the offline add_seg_quality tool).
-- Time-range-scoped on the capture's own timeline, not tied to any one
-- detection run -- a segmentation is reusable by any detection run/trial
-- whose range it covers (containment: shot_id matches, and
-- time_start_s <= trial.time_start_s AND time_end_s >= trial.time_end_s).
-- See docs/roadmap/features/segmentation-reuse/segmentation-reuse-design.md.
-- Columns:
--   id             -- UUID of the segmentation run.
--   shot_id        -- captures.id the masks belong to (the capture, despite the name).
--   trial_id       -- trials.id it was created from; optional provenance, not a scoping
--                     constraint. NULL when created outside a trial.
--   time_start_s   -- start of the range the segmentation covers, capture timeline,
--                     seconds. Editing may extend it; seg_masks holds the real extent.
--   time_end_s     -- end of that range, seconds.
--   created_at     -- ISO 8601 UTC creation time.
--   quality_source -- how the masks were made: 'cutie' (offline batch),
--                     'cutie-interactive' (interactive editor), or another tool's name.
--   erosion_px     -- mask erosion (pixels) applied when scoring keypoints against it.
--   mask_dir       -- optional directory of per-video NPZ debug mask files; NULL if none.
--   notes          -- free-text notes; NULL if none.
--   persons_json   -- LEGACY, no longer read or written. It was a JSON array of names
--                     (index i = mask label i+1). Label meanings now come from the
--                     capture_subjects registry plus seg_quality_run_subjects (see
--                     docs/roadmap/features/subject-identity/subject-identity-design.md);
--                     migration v60 moved every name in it into the registry. The
--                     column stays only so old data remains readable.
--   name           -- optional display name; NULL shows a timestamp instead.
CREATE TABLE IF NOT EXISTS seg_quality_runs (
    id             TEXT PRIMARY KEY,                      -- UUID of the run
    shot_id        TEXT NOT NULL REFERENCES captures(id), -- capture the masks belong to
    trial_id       TEXT REFERENCES trials(id),            -- trial it was created from; optional
    time_start_s   REAL NOT NULL,                         -- covered range start, seconds
    time_end_s     REAL NOT NULL,                         -- covered range end, seconds
    created_at     TEXT NOT NULL,                         -- ISO 8601 UTC
    quality_source TEXT NOT NULL DEFAULT 'cutie',         -- how the masks were made
    erosion_px     INTEGER NOT NULL DEFAULT 5,            -- mask erosion, pixels
    mask_dir       TEXT,                                  -- optional NPZ debug directory
    notes          TEXT,                                  -- free-text notes
    persons_json   TEXT,                                  -- LEGACY, unused (see above)
    name           TEXT,                                  -- optional display name
    -- What the frame_idx of this run's masks counts: 'video-index' (the frame index of the video file as
    -- OpenCV numbers it) or 'native-ordinal' (the frame ordinal of the video's ledger in a policy time
    -- map). Readers refuse a run whose identity is not the one of their frames
    -- (posetrak.db.seg_revisions.FrameIdentity).
    frame_identity TEXT NOT NULL DEFAULT 'video-index'
        CHECK (frame_identity IN ('video-index', 'native-ordinal'))
);

-- User-marked "split points": frames where a single Cutie tracking pass
-- would likely diverge (e.g. two people crossing paths), so segmentation
-- should be seeded independently on each side instead. Capture-scoped,
-- not tied to any one seg_quality_runs row's lifecycle -- a hard moment
-- is a property of the footage, not of one attempt at segmenting it.
-- time_s is global time, same convention as trials/seg_quality_runs.
-- shot_video_id scopes a split point to one camera -- usually camera-
-- angle-dependent (nullable: only unset for a handful of pre-camera-
-- scoping rows from before this column existed).
CREATE TABLE IF NOT EXISTS capture_segmentation_hints (
    id            TEXT PRIMARY KEY,
    capture_id    TEXT NOT NULL REFERENCES captures(id),
    shot_video_id TEXT REFERENCES capture_videos(id),
    time_s        REAL NOT NULL,
    note          TEXT,
    created_at    TEXT NOT NULL
);

-- Per-keypoint segmentation quality scores, aligned with detection_keypoints.
-- quality_blob: little-endian float32 array of length N_KEYPOINTS (133).
-- Values: 1.0=inside, 0.5=boundary, 0.0=outside, -1.0=unavailable.
-- One row per (seg_run, video, frame, track_id); mirrors detection_keypoints PK.
CREATE TABLE IF NOT EXISTS keypoint_obs_quality (
    seg_run_id    TEXT    NOT NULL,  -- references seg_quality_runs(id)
    shot_video_id TEXT    NOT NULL,  -- references capture_videos(id)
    video_frame   INTEGER NOT NULL,
    track_id      INTEGER NOT NULL,
    quality_blob  BLOB    NOT NULL,
    PRIMARY KEY (seg_run_id, shot_video_id, video_frame, track_id)
);

CREATE INDEX IF NOT EXISTS idx_keypoint_obs_quality_video_frame
    ON keypoint_obs_quality (shot_video_id, video_frame);

-- Person tracks: one row per continuous track span within a detection run.
CREATE TABLE IF NOT EXISTS person_tracks (
    id                  TEXT PRIMARY KEY,
    detection_run_id    TEXT NOT NULL REFERENCES detection_runs(id),
    shot_video_id       TEXT NOT NULL REFERENCES capture_videos(id),
    track_id            INTEGER NOT NULL,
    first_frame         INTEGER NOT NULL,
    last_frame          INTEGER NOT NULL,
    UNIQUE (detection_run_id, shot_video_id, track_id)
);

-- Frame cache: stores decoded/cropped image data for fast UI access.
-- cache_type: 'full_frame' | 'thumb' | 'person_crop'  (CacheType.value)
-- track_id:   -1 for cache types that do not require a person track (e.g. thumb)
-- region_type: '' for thumb/full_frame; 'full_body'/'face'/'hand_l'/'hand_r' for person_crop
-- width_px / height_px: output image dimensions (0 if not applicable).
-- detection_run_id: '' for non-run-linked entries; run ID for person_crop entries.
--   Included in the PK so crops from multiple detection runs on the same shot
--   coexist without conflict.
CREATE TABLE IF NOT EXISTS frame_cache_entries (
    shot_video_id       TEXT    NOT NULL REFERENCES capture_videos(id),
    frame_idx           INTEGER NOT NULL,
    cache_type          TEXT    NOT NULL,
    track_id            INTEGER NOT NULL DEFAULT -1,
    region_type         TEXT    NOT NULL DEFAULT '',
    width_px            INTEGER NOT NULL DEFAULT 0,
    height_px           INTEGER NOT NULL DEFAULT 0,
    image_data          BLOB    NOT NULL,
    detection_run_id    TEXT    NOT NULL DEFAULT '',
    -- Source rectangle in original full-resolution frame (pixels).
    -- Set for PERSON_CROP; NULL for FULL_FRAME and THUMB.
    -- src_w/src_h are the crop dimensions BEFORE any JPEG downscale.
    src_x               INTEGER,
    src_y               INTEGER,
    src_w               INTEGER,
    src_h               INTEGER,
    PRIMARY KEY (shot_video_id, frame_idx, cache_type, track_id, region_type, width_px, detection_run_id)
);

-- Explicit track_id → person_name assignments from the pose extraction UI.
-- Allows restoring assignments when a detection run is reopened.
-- capture_person_id -- see sequence_persons.capture_person_id above; same
--   nullable, additive-not-replacing relationship to person_name.
CREATE TABLE IF NOT EXISTS detection_track_assignments (
    detection_run_id  TEXT    NOT NULL REFERENCES detection_runs(id), -- the detection run the track belongs to
    shot_video_id     TEXT    NOT NULL,  -- capture_videos.id (one camera) the track was seen in
    track_id          INTEGER NOT NULL,  -- person_tracks.track_id: the detector's track id, or the mask label in a segmentation-driven run
    person_name       TEXT    NOT NULL,  -- name the track was assigned to (display)
    capture_person_id TEXT    REFERENCES capture_persons(id), -- the capture's person it was assigned to; NULL for old rows
    subject_id        TEXT,              -- capture_subjects.id it was assigned to; NULL if unknown
    first_frame       INTEGER NOT NULL,  -- first video frame of the assigned segment
    last_frame        INTEGER NOT NULL,  -- last video frame of the assigned segment (inclusive)
    PRIMARY KEY (detection_run_id, shot_video_id, track_id, first_frame)
);
-- Revisions of a segmentation run. A run's masks are append-only: each explicit save of the
-- segmentation panel (also closing the panel, or the end of a propagation job) closes one
-- revision, and derived results (detection runs, tracking runs) record the revision they read.
-- Written by the segmentation panel and the migration to schema 68. See
-- docs/roadmap/features/segmentation-versioning/segmentation-versioning-design.md.
-- Columns:
--   seg_quality_run_id -- seg_quality_runs.id the revision belongs to.
--   revision           -- 0 for the masks the run had when versioning started (or when it was
--                         created by a tool that does not version), then 1, 2, ... in order. A
--                         revision opens only after the previous one is closed, so the closed
--                         revisions of a run are always a prefix 0..n.
--   created_at         -- ISO 8601 UTC time the revision was opened.
--   closed_at          -- ISO 8601 UTC time the revision was saved; NULL while it is open for
--                         editing. Rows of an open revision are invisible to every reader but the
--                         panel that owns it.
--   note               -- free text (for example 'recovered after a crash'); NULL if none.
CREATE TABLE IF NOT EXISTS seg_mask_revisions (
    seg_quality_run_id TEXT    NOT NULL REFERENCES seg_quality_runs(id), -- the segmentation run
    revision           INTEGER NOT NULL,  -- 0, 1, 2, ...
    created_at         TEXT    NOT NULL,  -- ISO 8601 UTC, opened
    closed_at          TEXT,              -- ISO 8601 UTC, saved; NULL while open
    note               TEXT,              -- free text; NULL if none
    PRIMARY KEY (seg_quality_run_id, revision)
);
-- At most one open revision per segmentation run: one editor at a time.
CREATE UNIQUE INDEX IF NOT EXISTS idx_seg_mask_revisions_open
    ON seg_mask_revisions (seg_quality_run_id) WHERE closed_at IS NULL;

-- Segmentation masks for the interactive Cutie init widget, append-only by revision.
-- A row holds the mask a frame has from its revision on, until a later row of the same frame.
-- Only frames changed by a revision have a row in it. Written by the segmentation panel and by
-- tools that create a segmentation (revision 0).
-- Columns:
--   seg_quality_run_id -- seg_quality_runs.id the mask belongs to.
--   shot_video_id      -- capture_videos.id: the camera view the mask is for.
--   frame_idx          -- frame of the video the mask is for, 0-based. On a capture timed by a
--                         policy time map it is the native ordinal of the video (the frame ledger
--                         row, as in pose observations on that timing). On other captures it is
--                         the OpenCV file frame index.
--   revision           -- seg_mask_revisions.revision that wrote the row.
--   mask_blob          -- indexed (greyscale) PNG at reduced resolution, label 0 = background,
--                         1..255 = the subject's mask label. NULL records that the frame has
--                         no mask from this revision on (a deletion).
-- The mask of a frame at revision r is the row with the largest revision <= r for that frame;
-- no row, or a NULL blob, means no mask.
CREATE TABLE IF NOT EXISTS seg_masks (
    seg_quality_run_id TEXT    NOT NULL REFERENCES seg_quality_runs(id), -- the segmentation run
    shot_video_id      TEXT    NOT NULL REFERENCES capture_videos(id),   -- camera view
    frame_idx          INTEGER NOT NULL,  -- 0-based frame number of the kind the run's frame_identity names
    revision           INTEGER NOT NULL DEFAULT 0, -- seg_mask_revisions.revision that wrote the row
    mask_blob          BLOB,              -- indexed PNG, 0 = background, 1..255 = subject label; NULL = no mask from this revision on
    PRIMARY KEY (seg_quality_run_id, shot_video_id, frame_idx, revision)
);

-- The masks as they are now: per frame the newest row among closed revisions, frames without a
-- mask (NULL blob) left out. For readers that show or count current masks; a result that must
-- be reproduced reads at a recorded revision instead (posetrak.db.seg_revisions).
CREATE VIEW IF NOT EXISTS seg_masks_latest AS
SELECT m.seg_quality_run_id, m.shot_video_id, m.frame_idx, m.revision, m.mask_blob
FROM seg_masks m
WHERE m.mask_blob IS NOT NULL
  AND m.revision = (
      SELECT MAX(m2.revision)
      FROM seg_masks m2
      JOIN seg_mask_revisions r2
        ON r2.seg_quality_run_id = m2.seg_quality_run_id AND r2.revision = m2.revision
      WHERE m2.seg_quality_run_id = m.seg_quality_run_id
        AND m2.shot_video_id = m.shot_video_id
        AND m2.frame_idx = m.frame_idx
        AND r2.closed_at IS NOT NULL);

-- Every segmentation run starts with a closed revision 0, so masks written for it by tools that
-- do not version (revision defaults to 0) are visible to readers.
CREATE TRIGGER IF NOT EXISTS trg_seg_quality_runs_revision0
AFTER INSERT ON seg_quality_runs
BEGIN
    INSERT INTO seg_mask_revisions (seg_quality_run_id, revision, created_at, closed_at)
    VALUES (NEW.id, 0, NEW.created_at, NEW.created_at);
END;

-- Capture-scoped identity for persons and objects: a permanent integer label
-- per subject, used directly as its segmentation-mask label. Kept in step
-- with capture_persons/capture_objects by the triggers below. See
-- docs/roadmap/features/subject-identity/subject-identity-design.md and
-- migrations/028_capture_subjects.sql.
CREATE TABLE IF NOT EXISTS capture_subjects (
    id         TEXT PRIMARY KEY,  -- equals capture_persons.id or capture_objects.id of the subject
    capture_id TEXT NOT NULL,     -- captures.id; no FK, rows are created only by the triggers below
    kind       TEXT NOT NULL CHECK (kind IN ('person', 'object')), -- which table the subject lives in
    label      INTEGER NOT NULL CHECK (label BETWEEN 1 AND 255),   -- permanent mask label: MAX+1 per capture, never reused
    name       TEXT NOT NULL,     -- current name; follows renames of the person or object
    deleted    INTEGER NOT NULL DEFAULT 0, -- 1 once the person or object was deleted; the row and its label stay so old masks keep a readable name
    UNIQUE (capture_id, label)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_capture_subjects_live_name
    ON capture_subjects (capture_id, name) WHERE deleted = 0;

CREATE TABLE IF NOT EXISTS seg_quality_run_subjects (
    seg_quality_run_id TEXT    NOT NULL REFERENCES seg_quality_runs(id), -- the segmentation
    label              INTEGER NOT NULL, -- mask label (pixel value) in that segmentation
    subject_id         TEXT    REFERENCES capture_subjects(id), -- subject the label means there; NULL = explicitly unassigned
    PRIMARY KEY (seg_quality_run_id, label)
);

-- A deleted subject's row stays (its label is never reused: the next label is
-- MAX over all rows, deleted included).
CREATE TRIGGER IF NOT EXISTS trg_capture_persons_subject_ins
AFTER INSERT ON capture_persons
BEGIN
    INSERT INTO capture_subjects (id, capture_id, kind, label, name)
    VALUES (NEW.id, NEW.capture_id, 'person',
            COALESCE((SELECT MAX(label) FROM capture_subjects
                      WHERE capture_id = NEW.capture_id), 0) + 1,
            NEW.name);
END;
CREATE TRIGGER IF NOT EXISTS trg_capture_objects_subject_ins
AFTER INSERT ON capture_objects
BEGIN
    INSERT INTO capture_subjects (id, capture_id, kind, label, name)
    VALUES (NEW.id, NEW.capture_id, 'object',
            COALESCE((SELECT MAX(label) FROM capture_subjects
                      WHERE capture_id = NEW.capture_id), 0) + 1,
            NEW.name);
END;
CREATE TRIGGER IF NOT EXISTS trg_capture_persons_subject_rename
AFTER UPDATE OF name ON capture_persons
BEGIN
    UPDATE capture_subjects SET name = NEW.name WHERE id = NEW.id;
END;
CREATE TRIGGER IF NOT EXISTS trg_capture_objects_subject_rename
AFTER UPDATE OF name ON capture_objects
BEGIN
    UPDATE capture_subjects SET name = NEW.name WHERE id = NEW.id;
END;
CREATE TRIGGER IF NOT EXISTS trg_capture_persons_subject_del
AFTER DELETE ON capture_persons
BEGIN
    UPDATE capture_subjects SET deleted = 1 WHERE id = OLD.id;
END;
CREATE TRIGGER IF NOT EXISTS trg_capture_objects_subject_del
AFTER DELETE ON capture_objects
BEGIN
    UPDATE capture_subjects SET deleted = 1 WHERE id = OLD.id;
END;

-- Capture-control event log: one row per camera per capture, recording when the start and stop
-- commands were sent, executed and confirmed. Written by the capture daemon
-- (pipeline.capture); see docs/roadmap/features/camera-control/camera-control-design.md.
-- A row also says that a video of the camera is expected, or that a person skipped it
-- (posetrak.db.missing_videos, which adds a row without commands for a camera that has none).
-- All timestamps are ISO-8601 UTC on the controller's clock, which is not the cameras' clock.
CREATE TABLE IF NOT EXISTS capture_events (
    capture_id         TEXT NOT NULL REFERENCES captures(id), -- the capture the commands belonged to
    camera_instance_id TEXT NOT NULL,  -- registry camera_instances.id of the camera
    start_cmd_ts       TEXT,  -- start command sent by the controller; NULL if never sent
    start_ack_ts       TEXT,  -- camera (or its bridge) acknowledged executing the start; NULL if not
    start_confirm_ts   TEXT,  -- positive confirmation that the camera is recording; NULL when the camera type cannot confirm
    stop_cmd_ts        TEXT,  -- stop command sent by the controller; NULL if never sent
    stop_ack_ts        TEXT,  -- camera (or its bridge) acknowledged executing the stop; NULL if not
    stop_confirm_ts    TEXT,  -- positive confirmation that the camera has stopped; NULL when the camera type cannot confirm
    confidence         TEXT NOT NULL CHECK (confidence IN ('confirmed', 'commanded', 'manual')), -- how far the times can be trusted: confirmed by the camera, only commanded, or operated by hand
    status             TEXT NOT NULL CHECK (status IN ('ok', 'failed', 'operator_override')), -- outcome for this camera
    notes              TEXT,  -- free text, for example the reason of a failure; NULL if none
    camera_mode_id     TEXT,  -- registry camera_modes.id the camera was armed with; NULL if it was not armed with a registry mode
    settings_json      TEXT,  -- JSON object of the settings the camera ended up with (read back), or was asked to have for a camera whose settings are set by hand; NULL if none were applied
    skipped_at         TEXT,  -- ISO 8601 UTC time a person said that no video of this camera will come, so that it does not count as missing; NULL if not skipped. Cleared when a video of the camera is added
    PRIMARY KEY (capture_id, camera_instance_id)
);
CREATE TRIGGER IF NOT EXISTS trg_capture_videos_unskip
AFTER INSERT ON capture_videos
BEGIN
    UPDATE capture_events SET skipped_at = NULL
    WHERE capture_id = NEW.shot_id AND camera_instance_id = NEW.camera_instance_id AND skipped_at IS NOT NULL;
END;

-- A bookmark: a point in a capture's time with an optional note, marked while recording (a press of
-- the web client's BOOKMARK button) or later. A hint for review and calibration, never a required
-- input. Its capture time is not stored: it is derived from the stamp of its source when read, so a
-- better time map moves every bookmark with it. Written by the capture daemon and by
-- `posetrak capture import`, which merges by id (docs/capture-folder-format.md).
CREATE TABLE IF NOT EXISTS capture_bookmarks (
    id             TEXT PRIMARY KEY, -- UUID made by the writer; every copy of the bookmark (daemon session, capture.json, imported sessions) has the same id
    capture_id     TEXT NOT NULL REFERENCES captures(id), -- the capture the bookmark is a point in
    source         TEXT NOT NULL CHECK (source IN ('daemon', 'beacon', 'timeline')), -- the clock that stamped it: 'daemon' = pressed_utc; 'beacon' and 'timeline' are reserved for stamps on a beacon's code clock and on a capture's time line, whose columns come with their writers
    pressed_utc    TEXT, -- when the bookmark was pressed, on the capture daemon's clock (not the client's): ISO 8601 UTC with milliseconds, the time the daemon received it minus pressed_ago_ms; NULL for other sources
    pressed_ago_ms INTEGER NOT NULL DEFAULT 0 CHECK (pressed_ago_ms >= 0), -- how long before the daemon received it the client says the press happened (a press queued while the connection was down), milliseconds; 0 when sent at once
    note           TEXT, -- free text added to the bookmark, or NULL
    created_by     TEXT, -- who made it: 'web:<client label>', 'cli', 'app'; NULL if not known
    created_at     TEXT NOT NULL, -- UTC time the row was made, ISO 8601
    updated_at     TEXT NOT NULL, -- UTC time of the last change to note or deleted, ISO 8601
    deleted        INTEGER NOT NULL DEFAULT 0 CHECK (deleted IN (0, 1)), -- 1: undone; the row stays as a tombstone so that an import of an older copy does not bring the bookmark back
    plan_id        TEXT REFERENCES capture_plans(id), -- for a press of a plan's topic button: capture_plans.id of the capture's plan at the press; NULL for a plain bookmark
    topic_id       TEXT -- the topic's id within plan_id's content_json (the button pressed); NULL for a plain bookmark. Its label is the bookmark's visible name; note adds to it
);
CREATE INDEX IF NOT EXISTS idx_capture_bookmarks_capture ON capture_bookmarks (capture_id);

-- What the rows of a capture looked like when they last arrived in a capture folder's capture.db: one row per
-- imported row that a person can change or delete. Comparing it with the row here and the row in the folder
-- tells which side changed since. Written by `posetrak capture import` (posetrak.db.capture_db); kept when
-- the row itself is deleted, so that a deleted row does not come back. A capture.db carries it, which tells
-- the computer it is moved back to what the other one had received.
CREATE TABLE IF NOT EXISTS capture_import_rows (
    capture_id        TEXT NOT NULL REFERENCES captures(id), -- captures.id of the imported capture
    source_session_id TEXT NOT NULL, -- mocap_sessions.id of the session the folder was written from, on the other computer; not a row of this database
    table_name        TEXT NOT NULL, -- table of the imported row, such as 'trials'
    row_key           TEXT NOT NULL, -- primary key of that row; several columns are joined with ':'
    content_sha256    TEXT NOT NULL, -- SHA-256 of the row's content as it arrived (posetrak.db.capture_db.content_sha256): without paths, the session and other values that belong to one computer
    import_number     INTEGER NOT NULL, -- 1, 2, ... in the order the two computers imported the capture from each other; the higher of two records of a row is the newer
    PRIMARY KEY (capture_id, source_session_id, table_name, row_key)
);

-- The folder of a capture and the capture.db (its export) this session knows there: one row per capture that has a
-- folder. Written by posetrak.db.folder_writer, by an import and, when a recording starts, by the capture daemon. A
-- capture.db holds one row, with only capture_id and file_id: file_id is that file's own name.
CREATE TABLE IF NOT EXISTS capture_folder_writes (
    capture_id     TEXT PRIMARY KEY REFERENCES captures(id), -- captures.id of the capture in the folder
    folder         TEXT, -- absolute path of the capture folder on this computer, used while no video of the capture is in one; NULL where only the videos tell it
    kept_by        TEXT, -- unused; earlier versions: path of the session database that kept capture.db up to date by itself. Nothing does that now
    kept_on        TEXT, -- unused; earlier versions: name of the computer kept_by is a path on
    file_id        TEXT, -- the capture.db this session last wrote or imported: file_id of the row in that file, or 'SIZE:MTIME_NS' (bytes, nanoseconds) for a file without one. Another file in the folder has work that is not in this session and is not replaced. NULL: none yet
    writing_id     TEXT, -- file_id of the export that was started last, also of one into another folder. Its file is known like that of file_id, also when the program ended before it recorded file_id; NULL: none since the last import
    content_sha256 TEXT, -- unused; earlier versions: SHA-256 of the capture's rows at the last write
    written_at     TEXT, -- unused; earlier versions: UTC time of the last write, ISO 8601. The time of the last export is that of the file
    duration_s     REAL, -- unused; earlier versions: how long that write took, seconds
    error          TEXT -- unused; earlier versions: why the last write failed
);

-- Policy-bearing configurations are deliberately distinct from legacy anchor configs.
CREATE TABLE IF NOT EXISTS sync_map_policies (
    sync_config_id TEXT PRIMARY KEY REFERENCES sync_configs(id), -- owning sync_configs.id
    schema_id TEXT NOT NULL, -- versioned time-map JSON schema identifier
    policy_json TEXT NOT NULL, -- lookup policy and required-capability JSON object
    metadata_json TEXT NOT NULL -- top-level source/analysis provenance JSON object
);
-- Immutable encoded-frame ledgers; IDs include source and decoder-index provenance.
CREATE TABLE IF NOT EXISTS sync_frame_ledgers (
    id TEXT PRIMARY KEY, -- canonical frame-index-space identity
    source_sha256 TEXT NOT NULL, -- SHA-256 of the encoded source file
    payload_json TEXT NOT NULL -- native integer PTS/time bases, ordinals, decoder policy and qualified translations
);
-- A video outcome in one configuration, including cameras with no usable model.
CREATE TABLE IF NOT EXISTS sync_map_videos (
    sync_config_id TEXT NOT NULL REFERENCES sync_configs(id), -- owning sync configuration
    shot_video_id TEXT NOT NULL REFERENCES capture_videos(id), -- source capture_videos.id, chapter-specific
    ledger_id TEXT NOT NULL REFERENCES sync_frame_ledgers(id), -- immutable native frame index
    metadata_json TEXT NOT NULL, -- camera/mode/transform/source-outcome JSON; excludes models and intervals
    PRIMARY KEY (sync_config_id, shot_video_id)
);
-- Clock/reference candidates exist independently of their qualified support intervals.
CREATE TABLE IF NOT EXISTS sync_clock_models (
    sync_config_id TEXT NOT NULL REFERENCES sync_configs(id), -- owning sync configuration
    shot_video_id TEXT NOT NULL REFERENCES capture_videos(id), -- native video domain
    model_id TEXT NOT NULL, -- model identity local to this video and configuration
    pts_segment INTEGER NOT NULL, -- zero-based native PTS continuity domain
    payload_json TEXT NOT NULL, -- posetrak.sync-model-body.v1 envelope; body excludes SQL id/pts_segment; null uncertainty stays unknown
    PRIMARY KEY (sync_config_id, shot_video_id, model_id)
);
-- Half-open canonical frame intervals with a candidate clock and observed, predicted, coarse or unqualified
-- support. Written with its configuration by the time-map import; never changed after.
CREATE TABLE IF NOT EXISTS sync_time_intervals (
    sync_config_id TEXT NOT NULL REFERENCES sync_configs(id), -- owning sync configuration
    shot_video_id TEXT NOT NULL REFERENCES capture_videos(id), -- native video domain
    ordinal INTEGER NOT NULL, -- stable interval ordering inside this video
    first_frame INTEGER NOT NULL, -- inclusive canonical native ordinal
    end_frame INTEGER NOT NULL, -- exclusive canonical native ordinal
    model_id TEXT, -- sync_clock_models.model_id; NULL for an interval with no candidate model
    support TEXT NOT NULL, -- observed, predicted, coarse (wand code locks only; payload states its tolerance) or unqualified
    payload_json TEXT NOT NULL, -- interval distances, tested limits, anchors, evidence, reason and a coarse interval's tolerance (s, s per s, reference native s); SQL columns hold bounds/model/support kind
    PRIMARY KEY (sync_config_id, shot_video_id, ordinal)
);
-- Explicit producer-index identity for an observation sequence and source video.
CREATE TABLE IF NOT EXISTS sync_observation_spaces (
    sequence_id TEXT NOT NULL REFERENCES pose_observation_sequences(id), -- owning immutable observation sequence
    shot_video_id TEXT NOT NULL REFERENCES capture_videos(id), -- encoded source video
    ledger_id TEXT NOT NULL REFERENCES sync_frame_ledgers(id), -- canonical ledger validated against this source
    index_space_id TEXT NOT NULL, -- canonical ledger ID or a validated translation ID
    verification_json TEXT NOT NULL, -- source hash, producer/validation provenance; never inferred from FPS
    PRIMARY KEY (sequence_id, shot_video_id)
);

-- Qualified foreign decoder translations are separate from the immutable canonical ledger.
CREATE TABLE IF NOT EXISTS sync_index_translations (
    id TEXT PRIMARY KEY, -- content-qualified translation identity
    payload_json TEXT NOT NULL -- source hash, decoder policy and explicit foreign-to-canonical rows
);

-- The content of one video file, whatever its name or place. Written by `posetrak video index`;
-- never changed.
CREATE TABLE IF NOT EXISTS video_source_assets (
    id         TEXT PRIMARY KEY, -- UUID of this asset
    sha256     TEXT NOT NULL UNIQUE, -- SHA-256 (lowercase hex) of every byte of the file
    byte_size  INTEGER NOT NULL CHECK (byte_size > 0), -- file length in bytes
    created_at TEXT NOT NULL -- ISO 8601 UTC time an index of this content was first stored
);

-- A path at which an asset was read completely, with the file as it then was. Building the index
-- again for the same asset and path refreshes the row.
CREATE TABLE IF NOT EXISTS video_source_locations (
    id            TEXT PRIMARY KEY, -- UUID of this location
    asset_id      TEXT NOT NULL REFERENCES video_source_assets(id), -- content found at the path
    path          TEXT NOT NULL, -- absolute file path as verified; specific to the computer
    file_identity TEXT, -- "device:file number" from the file system; NULL where it reports none
    mtime_ns      INTEGER NOT NULL, -- modification time, nanoseconds since the Unix epoch
    byte_size     INTEGER NOT NULL CHECK (byte_size > 0), -- file length in bytes
    verified_at   TEXT NOT NULL, -- ISO 8601 UTC time the path was last stored after a complete hash
    UNIQUE (asset_id, path)
);

-- The complete list of presentation frames of one video stream of an asset, proved by decoding
-- the whole stream. Immutable: a different result is a new row.
CREATE TABLE IF NOT EXISTS video_stream_indexes (
    id                   TEXT PRIMARY KEY, -- SHA-256 over the asset hash and every column below up to payload_digest
    asset_id             TEXT NOT NULL REFERENCES video_source_assets(id), -- indexed content
    stream_index         INTEGER NOT NULL CHECK (stream_index >= 0), -- zero-based stream number in the container
    container_format     TEXT NOT NULL, -- FFmpeg demuxer name
    codec                TEXT NOT NULL, -- FFmpeg decoder name
    stream_time_base_num INTEGER NOT NULL CHECK (stream_time_base_num > 0), -- container stream clock tick in seconds, numerator
    stream_time_base_den INTEGER NOT NULL CHECK (stream_time_base_den > 0), -- container stream clock tick in seconds, denominator
    decoded_pixel_format TEXT NOT NULL, -- FFmpeg pixel format of the decoded pictures
    decoder_profile      TEXT NOT NULL, -- frame-order algorithm and PyAV version that decoded the stream
    -- Image view of the frames: 'native-v1' is the decoded picture as stored in the file;
    -- 'native-rot90-v1', 'native-rot180-v1' and 'native-rot270-v1' are that picture turned
    -- clockwise by the degrees named, the rotation the file states.
    transform_id         TEXT NOT NULL,
    pixel_width          INTEGER NOT NULL CHECK (pixel_width > 0), -- picture width in pixels in the transform_id view, the same for every frame
    pixel_height         INTEGER NOT NULL CHECK (pixel_height > 0), -- picture height in pixels in the transform_id view, the same for every frame
    format_version       INTEGER NOT NULL, -- version of the meaning and digest encoding of this row and its frames
    verification_kind    TEXT NOT NULL CHECK (verification_kind IN ('sequential-decode')), -- proof class: every frame decoded in order and matched with the demuxed packet times
    -- Edit lists of the MP4/MOV video tracks: 'absent' (none, or another container), 'identity' (one
    -- edit from media time zero at normal rate) or 'non-identity' (anything else). A record only:
    -- the frames are what the complete decode gave, and no value permits seeking.
    edit_list            TEXT NOT NULL CHECK (edit_list IN ('absent', 'identity', 'non-identity')),
    frame_count          INTEGER NOT NULL CHECK (frame_count > 0), -- number of presentation frames
    -- Identity of the frame ledger the native source producer builds from these frames, as in
    -- detection_video_spaces.source_index_digest; such a ledger need not be stored. A ledger of the
    -- same frames written under another decoder name has another identity.
    ledger_id            TEXT NOT NULL,
    payload_digest       TEXT NOT NULL, -- SHA-256 over the ordered frame rows
    created_at           TEXT NOT NULL -- ISO 8601 UTC time the index was stored
);

-- One presentation frame of a stream index.
CREATE TABLE IF NOT EXISTS video_index_frames (
    index_id      TEXT NOT NULL REFERENCES video_stream_indexes(id), -- owning index
    ordinal       INTEGER NOT NULL CHECK (ordinal >= 0), -- zero-based position in decoded presentation order, counted from the start of this file
    pts           INTEGER NOT NULL, -- raw presentation timestamp in units of the time base
    time_base_num INTEGER NOT NULL CHECK (time_base_num > 0), -- seconds per pts unit, numerator
    time_base_den INTEGER NOT NULL CHECK (time_base_den > 0), -- seconds per pts unit, denominator
    is_keyframe   INTEGER NOT NULL CHECK (is_keyframe IN (0, 1)), -- 1 if the decoder reports a key frame; no proof that decoding can start here
    packet_offset INTEGER, -- byte position in the file of the packet with this pts; NULL if the demuxer gives none
    PRIMARY KEY (index_id, ordinal)
);

-- The index of a capture video's file, as last built. One row per capture video.
CREATE TABLE IF NOT EXISTS capture_video_indexes (
    capture_video_id TEXT PRIMARY KEY REFERENCES capture_videos(id) ON DELETE CASCADE, -- the video (one chapter file)
    index_id         TEXT NOT NULL REFERENCES video_stream_indexes(id), -- frames of its file
    location_id      TEXT NOT NULL REFERENCES video_source_locations(id) -- where the file was verified
);

-- Immutable native producer association, admitted before a new marker run writes corners.
CREATE TABLE IF NOT EXISTS detection_video_spaces (
    detection_run_id TEXT NOT NULL REFERENCES detection_runs(id), -- owning append-only detection_runs.id
    shot_video_id TEXT NOT NULL REFERENCES capture_videos(id), -- encoded chapter-specific capture_videos.id; a recording parent composes sibling files
    ledger_id TEXT NOT NULL REFERENCES sync_frame_ledgers(id), -- verified policy canonical ledger
    index_space_id TEXT NOT NULL REFERENCES sync_frame_ledgers(id), -- canonical frame index; translated producer spaces are not admitted here
    -- Image view of the corners, as video_stream_indexes.transform_id; not a database row key.
    image_transform_id TEXT NOT NULL,
    coordinate_domain TEXT NOT NULL, -- native-distorted-pixels; marker blobs retain raw pixel coordinates
    width INTEGER NOT NULL CHECK(width > 0), -- image width in pixels in the image_transform_id view
    height INTEGER NOT NULL CHECK(height > 0), -- image height in pixels in the image_transform_id view
    decoder_version TEXT NOT NULL, -- native presentation-order algorithm version
    producer_version TEXT NOT NULL, -- implementation/runtime version that verified every frame
    source_index_digest TEXT NOT NULL, -- content digest of the complete decoded producer index, distinct from policy decoder identity
    PRIMARY KEY (detection_run_id, shot_video_id)
);

-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS camera_recordings (
    -- Content-qualified immutable recording manifest identity.
    id TEXT PRIMARY KEY,
    -- Owning captures.id.
    capture_id TEXT NOT NULL REFERENCES captures(id),
    -- Owning camera_instances.id in the registry.
    camera_instance_id TEXT NOT NULL,
    -- Versioned canonical recording identity contract.
    identity_version TEXT NOT NULL,
    -- Content digest identifying this recording complete-file segment map; not a ledger ID.
    index_space_id TEXT NOT NULL UNIQUE,
    -- Number of retained decoded frames, not elapsed time.
    frame_count INTEGER NOT NULL CHECK(frame_count > 0) ,
    UNIQUE(id,index_space_id)
);

CREATE TRIGGER IF NOT EXISTS immutable_camera_recordings_update BEFORE UPDATE ON camera_recordings
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_camera_recordings_delete BEFORE DELETE ON camera_recordings
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS recording_chapters (
    -- Owning camera_recordings.id.
    recording_id TEXT NOT NULL REFERENCES camera_recordings(id),
    -- Zero-based immutable source order within the recording.
    position INTEGER NOT NULL CHECK(position >= 0),
    -- Actual chapter capture_videos.id; its locator is not identity.
    source_video_id TEXT NOT NULL REFERENCES capture_videos(id),
    -- Complete native sync_frame_ledgers.id; authoritative source hash, transform and PTS domains.
    ledger_id TEXT NOT NULL REFERENCES sync_frame_ledgers(id),
    -- Decoded native image width in pixels.
    width INTEGER NOT NULL CHECK(width > 0),
    -- Decoded native image height in pixels; coordinates are native-distorted-pixels.
    height INTEGER NOT NULL CHECK(height > 0),
    -- Inclusive camera-wide ordinal; local ordinal is global minus this value.
    global_first INTEGER NOT NULL CHECK(global_first >= 0),
    -- Exclusive camera-wide ordinal; chapter is the complete local range [0,end-first).
    global_end INTEGER NOT NULL CHECK(global_end > global_first) ,
    PRIMARY KEY(recording_id,position),
    UNIQUE(recording_id,source_video_id)
);

CREATE TRIGGER IF NOT EXISTS immutable_recording_chapters_update BEFORE UPDATE ON recording_chapters
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_recording_chapters_delete BEFORE DELETE ON recording_chapters
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS recording_boundary_verifications (
    -- Digest of immutable compiled boundary proof and producer evidence fingerprint.
    id TEXT PRIMARY KEY,
    -- Owning camera_recordings.id.
    recording_id TEXT NOT NULL REFERENCES camera_recordings(id),
    -- Left recording_chapters.position scoped by recording_id.
    left_position INTEGER NOT NULL,
    -- Adjacent right recording_chapters.position scoped by recording_id.
    right_position INTEGER NOT NULL CHECK(right_position = left_position + 1),
    -- Producer evidence category; optical is required for support.
    evidence_kind TEXT NOT NULL,
    -- Compiled conservative bridge qualification, not producer authority.
    status TEXT NOT NULL CHECK(status IN ('supported','unsupported')),
    -- Stable reason for support or refusal.
    reason_code TEXT NOT NULL,
    -- Version of producer empirical verifier.
    verifier_version TEXT NOT NULL,
    -- Validated optical/cadence profile version.
    profile_version TEXT NOT NULL,
    -- Common temporal reference; NULL means unknown.
    reference_key TEXT,
    -- Common emission epoch; NULL means unknown.
    emission_epoch_key TEXT,
    -- Conservative lower endpoint gap in seconds; NULL means unknown.
    delta_lower REAL,
    -- Conservative upper endpoint gap in seconds; NULL means unknown.
    delta_upper REAL,
    -- Conservative minimum missing sample count; NULL means unknown.
    missing_min INTEGER,
    -- Conservative maximum missing sample count; NULL means unknown.
    missing_max INTEGER,
    -- Known conservative bounds or unknown, including systematic terms.
    uncertainty_kind TEXT NOT NULL,
    -- Canonical SHA-256 of validated producer input, excluding compiled decisions.
    evidence_sha256 TEXT NOT NULL ,
    FOREIGN KEY(recording_id,left_position) REFERENCES recording_chapters(recording_id,position),
    FOREIGN KEY(recording_id,right_position) REFERENCES recording_chapters(recording_id,position),
    UNIQUE(id,recording_id,left_position,right_position),
    CHECK((delta_lower IS NULL AND delta_upper IS NULL) OR (delta_lower IS NOT NULL AND delta_upper IS NOT NULL AND delta_lower <= delta_upper)),
    CHECK((missing_min IS NULL AND missing_max IS NULL) OR (missing_min >= 0 AND missing_max >= missing_min))
);

CREATE TRIGGER IF NOT EXISTS immutable_recording_boundary_verifications_update BEFORE UPDATE ON recording_boundary_verifications
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_recording_boundary_verifications_delete BEFORE DELETE ON recording_boundary_verifications
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS recording_boundary_evidence (
    -- Owning immutable recording_boundary_verifications.id.
    verification_id TEXT PRIMARY KEY REFERENCES recording_boundary_verifications(id),
    -- Versioned canonical producer inputs only; normalized decision columns are excluded.
    payload_json TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS immutable_recording_boundary_evidence_update BEFORE UPDATE ON recording_boundary_evidence
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_recording_boundary_evidence_delete BEFORE DELETE ON recording_boundary_evidence
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS sync_recording_policies (
    -- Selecting sync_configs.id.
    sync_config_id TEXT NOT NULL REFERENCES sync_configs(id),
    -- Selected camera_recordings.id, deriving camera ownership.
    recording_id TEXT NOT NULL REFERENCES camera_recordings(id),
    -- Left chapter position selected by this policy.
    left_position INTEGER NOT NULL,
    -- Adjacent right chapter position selected by this policy.
    right_position INTEGER NOT NULL,
    -- Selected proof with matching recording and edge.
    verification_id TEXT NOT NULL REFERENCES recording_boundary_verifications(id) ,
    PRIMARY KEY(sync_config_id,recording_id,left_position),
    FOREIGN KEY(verification_id,recording_id,left_position,right_position) REFERENCES recording_boundary_verifications(id,recording_id,left_position,right_position)
);

CREATE TRIGGER IF NOT EXISTS immutable_sync_recording_policies_update BEFORE UPDATE ON sync_recording_policies
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_sync_recording_policies_delete BEFORE DELETE ON sync_recording_policies
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS detection_recording_spaces (
    -- Owning detection_runs.id; child raw detections stay chapter-local.
    detection_run_id TEXT NOT NULL REFERENCES detection_runs(id),
    -- Recording whose camera owns this run binding.
    recording_id TEXT NOT NULL REFERENCES camera_recordings(id),
    -- camera_recordings.index_space_id scoped to the same recording.
    index_space_id TEXT NOT NULL ,
    PRIMARY KEY(detection_run_id,recording_id),
    FOREIGN KEY(recording_id,index_space_id) REFERENCES camera_recordings(id,index_space_id)
);

CREATE TRIGGER IF NOT EXISTS immutable_detection_recording_spaces_update BEFORE UPDATE ON detection_recording_spaces
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_detection_recording_spaces_delete BEFORE DELETE ON detection_recording_spaces
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- Immutable recording repository rows; writers validate scope before publication.
CREATE TABLE IF NOT EXISTS sync_recording_spaces (
    -- Owning pose_observation_sequences.id.
    sequence_id TEXT NOT NULL REFERENCES pose_observation_sequences(id),
    -- Recording whose global ordinals identify observations.
    recording_id TEXT NOT NULL REFERENCES camera_recordings(id),
    -- camera_recordings.index_space_id scoped to the same recording.
    index_space_id TEXT NOT NULL ,
    PRIMARY KEY(sequence_id,recording_id),
    FOREIGN KEY(recording_id,index_space_id) REFERENCES camera_recordings(id,index_space_id)
);

CREATE TRIGGER IF NOT EXISTS immutable_sync_recording_spaces_update BEFORE UPDATE ON sync_recording_spaces
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

CREATE TRIGGER IF NOT EXISTS immutable_sync_recording_spaces_delete BEFORE DELETE ON sync_recording_spaces
BEGIN SELECT RAISE(ABORT, 'Immutable recording storage'); END;

-- The timing of one camera of a capture: what an analysis read from one video, by itself. A row is never
-- changed, except for `bundle`; a better timing of the same video is another row. Written by `posetrak sync
-- analyze`, the timing dialog, the capture daemon and `posetrak capture import`. The capture's timing
-- (sync_configs with sync_wand_analyses) is put together from these without reading the videos again; its
-- manifest names the rows it was made from.
CREATE TABLE IF NOT EXISTS camera_timings (
    id                        TEXT PRIMARY KEY, -- SHA-256 over the inputs, the result and the evidence files, so the same timing has the same id on every computer
    video_id                  TEXT NOT NULL REFERENCES capture_videos(id), -- the video that was timed
    video_sha256              TEXT NOT NULL, -- SHA-256 of the file that was read
    mode                      TEXT NOT NULL CHECK (mode IN ('whole', 'quick')), -- how much of the video was read: 'whole' = every frame; 'quick' = single pictures and a few short stretches, whose frames alone are in the evidence files
    status                    TEXT NOT NULL CHECK (status IN ('fine_decoded', 'ambiguous', 'coarse_only', 'not_found')), -- what the decoder found: a fine clock, contradicting ones, the slow code only, or nothing
    input_sha256              TEXT NOT NULL, -- SHA-256 over everything the result depends on (video, target, options, camera mode, lens, readout), not the decoder version; a video with a usable row of the same value is not decoded again
    target_sha256             TEXT NOT NULL, -- fingerprint of the wand or beacon target
    camera_mode_id            TEXT NOT NULL, -- camera_modes.id the video was recorded in
    intrinsics_calibration_id TEXT, -- intrinsics_calibrations.id of the lens used; NULL if the analysis named none
    readout_ms                REAL, -- sensor readout given to the analysis, milliseconds; NULL when it was fitted from the video (moving target)
    options_json              TEXT NOT NULL, -- JSON: the decoder options, defaults included
    clocks_json               TEXT NOT NULL, -- JSON list, one per run of continuous time stamps in the file: pts_segment, rate (s/s) and offset_s of beacon time = file time * rate + offset_s; both null without a fine clock
    decoder_json              TEXT, -- JSON: package, version, algorithm and source hash of the decoder; NULL if the result did not record it
    bundle                    TEXT NOT NULL, -- folder of the evidence files on this computer; in a capture.db the path relative to the capture folder
    created_at                TEXT NOT NULL  -- UTC time the row was written, ISO 8601
);
CREATE INDEX IF NOT EXISTS idx_camera_timings_input ON camera_timings(video_id, input_sha256);

-- One block of a camera's video that was read again, frame by frame, for fine timing: 2 s on the beacon's
-- clock, the same blocks for every camera. The LED places, brightness and clock of the camera's timing are taken
-- as they are. A row is never changed, and never changes the camera's timing or a timing of the capture; a new
-- version of the capture's timing (sync_configs, `fine_timing` in the provenance of its time map) uses the
-- blocks. Written by `posetrak sync refine`, and by dot detection, assignment and tracking for their range.
CREATE TABLE IF NOT EXISTS fine_timing_blocks (
    camera_timing_id TEXT NOT NULL REFERENCES camera_timings(id), -- the camera timing whose clock the block was compared with; also gives the readout and the lens
    block            INTEGER NOT NULL, -- number of the block: it covers beacon time block * 2 s up to (block + 1) * 2 s
    first_frame      INTEGER NOT NULL, -- first frame of the video read, native ordinal
    end_frame        INTEGER NOT NULL, -- one past the last frame read
    correction_ms    REAL, -- what to add to the camera's clock here, ms: the middle of the readings, of the longer part when the clock jumps inside the block; NULL when the beacon was hidden or the slow code settled no value
    spread_ms        REAL, -- 80 % of the readings lie within this of the correction, ms; NULL when the beacon was hidden
    code_agreement   REAL, -- share of the slow code that agrees with the correction, 0..1; NULL when too little of it was seen
    shutter_ms       REAL, -- exposure time that fits the LEDs of the block best, ms; NULL when the beacon was hidden
    pieces_json      TEXT NOT NULL, -- JSON list of the parts of the block with one correction each, two when the clock jumps inside it, empty when the beacon was hidden: first_frame, end_frame, clock_ms (their middle by the camera's clock), correction_ms, phase_ms (the correction within the 12 ms round of the fine LEDs), agreement, spread_ms, tail_ms (as spread_ms, 95 %), readings (frames with one), symbols (of the slow code)
    readings         BLOB NOT NULL, -- compressed .npz, a value per frame: ordinals, phase_ms (time within the 12 ms round, NaN without a reading), code (slow code, positive for a 1, times its weight) and weight (0 where it was not seen)
    decoder_json     TEXT NOT NULL, -- JSON: package, version, algorithm and source hash of the decoder
    created_at       TEXT NOT NULL, -- UTC time the row was written, ISO 8601
    PRIMARY KEY (camera_timing_id, block)
);

-- What a person said about the timing of a camera that the beacon or wand did not time: which of its pictures show
-- the same moments as pictures of a timed camera, or that it is not to be timed. The clock that follows from the
-- moments is not stored here: a version of the capture's timing has it (sync_configs, `manual_sync` in the
-- provenance of its time map), and each new timing of the capture gets one from this row. A row has no effect while
-- the beacon or wand times the camera. Written by posetrak.db.manual_sync (`posetrak sync link`, `sync leave-out`).
CREATE TABLE IF NOT EXISTS manual_syncs (
    capture_id         TEXT NOT NULL REFERENCES captures(id), -- the capture
    camera_instance_id TEXT NOT NULL, -- camera_instances.id of the camera
    left_out           INTEGER NOT NULL DEFAULT 0 CHECK (left_out IN (0, 1)), -- 1: a person said that the camera is not to be timed, so that it does not count as missing; the moments are kept and used again when that is taken back
    video_id           TEXT REFERENCES capture_videos(id), -- the camera's video the moments are in; NULL when it has no manual sync
    reference_video_id TEXT REFERENCES capture_videos(id), -- the video of the camera it was matched with, which the beacon or wand timed; NULL when it has no manual sync
    moments_json       TEXT, -- JSON list of [frame of video_id, frame of reference_video_id], native ordinals of pictures that show the same moment, two or more; NULL when it has no manual sync
    updated_at         TEXT NOT NULL, -- UTC time of the last change, ISO 8601
    PRIMARY KEY (capture_id, camera_instance_id)
);

-- Completed immutable analysis manifests and qualification, alongside normalized maps.
-- External artifact paths are relative names/content hashes in the manifest, not DB owners.
CREATE TABLE IF NOT EXISTS sync_wand_analyses (
    sync_config_id TEXT PRIMARY KEY REFERENCES sync_configs(id) ON DELETE CASCADE, -- owning sync_configs.id
    manifest_json TEXT NOT NULL, -- versioned artifact hashes, candidate identity and host binding snapshot; no media bytes
    manifest_sha256 TEXT NOT NULL, -- SHA256 of canonical manifest_json; detects changed immutable contents
    qualification_json TEXT NOT NULL, -- versioned qualification referencing the unmodified diagnostic candidate; unknown covariance/systematic uncertainty
    qualification_sha256 TEXT NOT NULL -- SHA256 of canonical qualification_json; detects changed qualification contents
);

-- The selected wand timing of a capture. Written by `posetrak sync select` and the timing dialog, and by the
-- capture daemon, `posetrak sync analyze` and `posetrak capture import` for a usable result when the capture has no row, or one that
-- was not chosen by a person and covers no camera that the result lacks.
-- Existing automatic legacy selection/readers do not consult this opt-in pointer.
CREATE TABLE IF NOT EXISTS capture_sync_selections (
    capture_id TEXT PRIMARY KEY REFERENCES captures(id) ON DELETE CASCADE, -- owning captures.id
    sync_config_id TEXT NOT NULL REFERENCES sync_wand_analyses(sync_config_id) ON DELETE CASCADE, -- chosen qualified analysis/configuration; group admission is rechecked before writing
    selected_by TEXT NOT NULL DEFAULT 'manual' CHECK (selected_by IN ('manual', 'daemon', 'import')) -- who chose it: 'manual' a person (here, or on the capture computer), 'daemon' the capture daemon or `posetrak sync analyze` by itself after its analysis, 'import' `posetrak capture import` by itself. Only a 'daemon' or 'import' choice may ever be replaced automatically; rows from before the column are 'manual'
);

-- Immutable changes to the effective synchronization configuration of a trial.
CREATE TABLE IF NOT EXISTS trial_sync_config_history (
    id TEXT PRIMARY KEY, -- unique history entry
    trial_id TEXT NOT NULL REFERENCES trials(id) ON DELETE CASCADE, -- owning trial
    sync_config_id TEXT NOT NULL REFERENCES sync_configs(id), -- configuration made effective
    set_at TEXT NOT NULL, -- UTC time of the change
    reason TEXT, -- optional operator explanation
    selected_by TEXT NOT NULL DEFAULT 'manual' CHECK (selected_by IN ('manual', 'automatic')), -- who chose it: 'manual' a person, 'automatic' the program, at the trial's first run or as the default of a new trial. An 'automatic' choice follows versions of the same timing that cover more cameras
    UNIQUE (trial_id, id)
);

-- Current trial selection. Transfer copies history without moving this pointer.
CREATE TABLE IF NOT EXISTS trial_sync_config_pointers (
    trial_id TEXT PRIMARY KEY REFERENCES trials(id) ON DELETE CASCADE, -- owning trial
    history_id TEXT NOT NULL, -- effective entry for this trial
    FOREIGN KEY (trial_id, history_id) REFERENCES trial_sync_config_history(trial_id, id) ON DELETE CASCADE
);

-- One result of one calibration step of one subject on one calibration trial, so a trial shared by several
-- subjects holds separate rows for each. Rows are only added: the newest of a kind is the step's state, and
-- an earlier step with a newer accepted row makes the later ones out of date. kind 'check' is written by
-- the trial check, 'body' by the body calibration and 'markers' by the marker calibration.
CREATE TABLE IF NOT EXISTS subject_calibrations (
    id                    TEXT PRIMARY KEY, -- unique id of the result
    subject_id            TEXT NOT NULL,    -- capture_subjects.id of the person or object
    trial_id              TEXT NOT NULL REFERENCES trials(id), -- the calibration trial it was made on
    kind                  TEXT NOT NULL CHECK (kind IN ('check', 'body', 'markers')), -- which step
    parent_id             TEXT,             -- subject_calibrations.id a markers result builds on (its body result) or a refinement started from; NULL otherwise
    source_calibration_id TEXT,             -- body result taken from an existing skeleton: the subject_calibrations.id it came from, possibly of another session; NULL: measured, or that result was deleted
    pose_detection_run_id TEXT,             -- detection_runs.id of the pose detection used; NULL without one, or once deleted
    dot_detection_run_id  TEXT,             -- detection_runs.id of the dot detection used (markers); NULL otherwise
    skeleton_id           TEXT,             -- registry skeletons.id the step produced; NULL for 'check'
    placement_set_id      TEXT,             -- marker_placement_sets.id the step produced (markers); NULL otherwise
    method_json           TEXT NOT NULL,    -- JSON: how it was made (thresholds, gates, loss, folds, frames used, optional parts used; body: shoulder_centre, which shoulder centre the skeleton takes)
    metrics_json          TEXT NOT NULL,    -- JSON: what it measured (check: value and verdict per part, coverage per camera and keypoint; body: value and spread per dimension, and the functional shoulder fit (shoulder_fit, mm); markers: fold scores per slot)
    created_at            TEXT NOT NULL,    -- UTC time the row was written
    accepted_at           TEXT              -- UTC time the user accepted the result; NULL: not accepted (always for 'check')
);
CREATE INDEX IF NOT EXISTS idx_subject_calibrations_trial ON subject_calibrations (trial_id, subject_id, kind);

-- The pose model's keypoint offsets and their spread by view direction, measured by one body calibration.
-- One row per body result and landmark.
CREATE TABLE IF NOT EXISTS subject_keypoint_models (
    calibration_id TEXT NOT NULL REFERENCES subject_calibrations(id), -- the body result
    landmark       TEXT NOT NULL, -- model-qualified landmark, such as 'soma77:LeftLeg'
    parent_joint   TEXT NOT NULL, -- joint of the skeleton whose bone frame the offset is in
    offset_x       REAL NOT NULL, -- keypoint position in that bone frame, metres
    offset_y       REAL NOT NULL, -- as offset_x
    offset_z       REAL NOT NULL, -- as offset_x
    view_shift     BLOB,          -- float32[8, 3]: median shift per camera azimuth bin around the person (45 degrees each, bin 0 centred on the camera in front, counterclockwise seen from above), metres in the body frame (left, forward, up); NaN for a bin without data; NULL: not measured
    view_spread    BLOB,          -- float32[8]: spread of the keypoint about that shift per azimuth bin, metres; NaN for a bin without data; NULL: not measured
    PRIMARY KEY (calibration_id, landmark)
);
