-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v102 -> v103: the record of a calibration refined from a tracking run's observations.
-- Column documentation lives in session_schema.sql.
BEGIN;

CREATE TABLE IF NOT EXISTS extrinsic_refinements (
    extrinsic_calibration_id TEXT PRIMARY KEY REFERENCES extrinsic_calibrations(id) ON DELETE CASCADE,
    base_calibration_id      TEXT NOT NULL,
    inputs_json              TEXT NOT NULL,
    cameras_json             TEXT NOT NULL,
    residuals_json           TEXT NOT NULL
);

PRAGMA user_version = 103;
COMMIT;
