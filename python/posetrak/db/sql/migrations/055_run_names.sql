-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v98 -> v99: readable names of detection runs and sync configurations. Column documentation
-- lives in session_schema.sql. Existing rows are numbered per trial (per capture without a trial) and kind in
-- creation order; the kinds are those of posetrak.db.run_names.
-- The columns are added by the caller (an upgrade may already have them from the schema script).
BEGIN;

CREATE TEMP VIEW run_kinds AS
SELECT id, COALESCE(trial_id, shot_id) AS grp, created_at,
       CASE WHEN detector_type = 'pose' THEN 'Pose'
            WHEN detector_type = 'aruco' AND json_valid(config_json)
                 AND json_extract(config_json, '$.dot_detection') IS NOT NULL THEN 'Dots'
            WHEN detector_type = 'aruco' THEN 'Markers'
            ELSE 'Detection' END AS kind
FROM detection_runs;

UPDATE detection_runs SET name = (SELECT k.kind || ' ' || (SELECT count(*) FROM run_kinds o JOIN detection_runs od ON od.id = o.id
                                                           WHERE o.grp = k.grp AND o.kind = k.kind
                                                             AND (o.created_at < k.created_at
                                                                  OR (o.created_at = k.created_at AND od.rowid <= detection_runs.rowid)))
                                  FROM run_kinds k WHERE k.id = detection_runs.id);
DROP VIEW run_kinds;

UPDATE sync_configs SET name = (CASE format WHEN 'policy-time-map-v2' THEN 'Wand sync '
                                             WHEN 'policy-recording-map-v1' THEN 'Recording sync ' END)
    || (SELECT count(*) FROM sync_configs o WHERE o.shot_id = sync_configs.shot_id AND o.format = sync_configs.format
                                               AND o.rowid <= sync_configs.rowid)
WHERE format IN ('policy-time-map-v2', 'policy-recording-map-v1');

PRAGMA user_version = 99;
COMMIT;
