-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Registry schema v30 -> v31 and session schema v105 -> v106: capture plans.
-- Both databases hold the registry tables; the session migration also adds captures.plan_id and
-- capture_bookmarks.plan_id / topic_id. The caller sets each one's version.
-- Column documentation lives in registry_schema.sql and session_schema.sql.
CREATE TABLE IF NOT EXISTS capture_plans (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    kind         TEXT NOT NULL CHECK (kind IN ('shot_list', 'person_calibration', 'extrinsics_calibration', 'beacon')),
    content_json TEXT NOT NULL,
    derived_from TEXT,
    created_at   TEXT NOT NULL
);
