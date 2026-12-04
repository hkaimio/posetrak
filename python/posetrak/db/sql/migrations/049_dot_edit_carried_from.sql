-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v88 -> v89: dot_assignment_edits.carried_from_id. Column documentation lives in
-- session_schema.sql.
BEGIN;

ALTER TABLE dot_assignment_edits ADD COLUMN carried_from_id TEXT;

PRAGMA user_version = 89;
COMMIT;
