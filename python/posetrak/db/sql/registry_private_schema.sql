-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- registry_private_schema.sql
-- Tables that exist only in the registry database and are never part of a session database.
--
-- A session database embeds registry_schema.sql so that it stays usable on its own, and
-- sessions are archived and shared with the captures. Nothing in this file may be copied
-- into a session or exported with one.

-- COHN credentials of the cameras: how to reach a Hero13 on a WLAN. The password gives full
-- control of the camera, so this table is private to the registry. Written by
-- `posetrak-capture provision`; read by the capture daemon.
CREATE TABLE IF NOT EXISTS control_credentials (
    camera_instance_id TEXT NOT NULL REFERENCES camera_instances(id), -- the camera the credentials open
    ssid               TEXT NOT NULL,  -- WLAN the credentials were created on; a camera has one entry per WLAN
    ip_address         TEXT NOT NULL,  -- address the camera got on that WLAN when it was provisioned
    username           TEXT NOT NULL,  -- HTTP basic authentication user name
    password           TEXT NOT NULL,  -- HTTP basic authentication password; grants full control of the camera
    certificate        TEXT NOT NULL,  -- PEM certificate the camera presents; connections are pinned to it
    PRIMARY KEY (camera_instance_id, ssid)
);

-- Ids of camera rows that were merged into another row. Two computers that each register the same camera
-- give it two ids; `posetrak registry merge` keeps one row, moves what refers to the other one to it, deletes
-- the other one and records its id here. One row per replaced id. Lookups by id follow old_id to new_id
-- (posetrak.db.db.current_id), so an id stored in an older session or capture folder still finds the camera.
-- Sessions hold their own copies of the camera rows and are not changed. Written by the merge only.
CREATE TABLE IF NOT EXISTS superseded_ids (
    -- registry table the ids belong to
    table_name    TEXT NOT NULL CHECK (table_name IN (
                      'camera_models', 'camera_modes', 'camera_instances', 'intrinsics_calibrations')),
    old_id        TEXT NOT NULL, -- id of the row that was merged away; no longer an id in table_name
    new_id        TEXT NOT NULL, -- id in table_name of the row that replaces it; never itself an old_id
    row_json      TEXT NOT NULL, -- the replaced row and rows of it that were dropped, a JSON object of table name -> rows as in the "cameras" of capture.json (docs/capture-folder-format.md); undistortion maps and credentials left out
    superseded_at TEXT NOT NULL, -- UTC time of the merge, ISO 8601
    PRIMARY KEY (table_name, old_id)
);

-- A replaced row stays away: copying an older session's camera rows into the registry skips it.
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
