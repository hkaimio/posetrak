-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Registry schema v29 -> v30 and session schema v103 -> v104: the effective readout of a camera mode.
-- Both databases hold the registry tables; the caller sets each one's version.
-- Column documentation lives in registry_schema.sql.
CREATE TABLE IF NOT EXISTS camera_mode_readouts (
    camera_mode_id TEXT PRIMARY KEY REFERENCES camera_modes(id),
    readout_ms     REAL NOT NULL CHECK (readout_ms >= 0 AND readout_ms <= 12),
    source         TEXT NOT NULL CHECK (source IN ('user', 'wand-analysis')),
    sync_config_id TEXT,
    set_at         TEXT NOT NULL
);
