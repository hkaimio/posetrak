-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Registry schema v31 -> v32: ids replaced when duplicate camera rows are merged. Registry only; the
-- caller sets the version. Column documentation lives in registry_private_schema.sql.
CREATE TABLE IF NOT EXISTS superseded_ids (
    table_name    TEXT NOT NULL CHECK (table_name IN (
                      'camera_models', 'camera_modes', 'camera_instances', 'intrinsics_calibrations')),
    old_id        TEXT NOT NULL,
    new_id        TEXT NOT NULL,
    row_json      TEXT NOT NULL,
    superseded_at TEXT NOT NULL,
    PRIMARY KEY (table_name, old_id)
);

CREATE TRIGGER IF NOT EXISTS superseded_camera_models BEFORE INSERT ON camera_models
WHEN EXISTS (SELECT 1 FROM superseded_ids WHERE table_name = 'camera_models' AND old_id = NEW.id)
BEGIN SELECT RAISE(IGNORE); END;
CREATE TRIGGER IF NOT EXISTS superseded_camera_modes BEFORE INSERT ON camera_modes
WHEN EXISTS (SELECT 1 FROM superseded_ids WHERE table_name = 'camera_modes' AND old_id = NEW.id)
BEGIN SELECT RAISE(IGNORE); END;
CREATE TRIGGER IF NOT EXISTS superseded_camera_instances BEFORE INSERT ON camera_instances
WHEN EXISTS (SELECT 1 FROM superseded_ids WHERE table_name = 'camera_instances' AND old_id = NEW.id)
BEGIN SELECT RAISE(IGNORE); END;
CREATE TRIGGER IF NOT EXISTS superseded_intrinsics_calibrations BEFORE INSERT ON intrinsics_calibrations
WHEN EXISTS (SELECT 1 FROM superseded_ids WHERE table_name = 'intrinsics_calibrations' AND old_id = NEW.id)
BEGIN SELECT RAISE(IGNORE); END;
