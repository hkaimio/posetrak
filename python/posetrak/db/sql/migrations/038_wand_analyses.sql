-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0

-- Completed immutable analysis manifests and qualification, alongside normalized maps.
-- External artifact paths are relative names/content hashes in the manifest, not DB owners.
CREATE TABLE IF NOT EXISTS sync_wand_analyses (
    sync_config_id TEXT PRIMARY KEY REFERENCES sync_configs(id) ON DELETE CASCADE, -- owning sync_configs.id
    manifest_json TEXT NOT NULL, -- versioned artifact hashes, candidate identity and host binding snapshot; no media bytes
    manifest_sha256 TEXT NOT NULL, -- SHA256 of canonical manifest_json; detects changed immutable contents
    qualification_json TEXT NOT NULL, -- versioned qualification referencing the unmodified diagnostic candidate; unknown covariance/systematic uncertainty
    qualification_sha256 TEXT NOT NULL -- SHA256 of canonical qualification_json; detects changed qualification contents
);

-- Explicit capture-level wand selection; import never writes this table.
-- Existing automatic legacy selection/readers do not consult this opt-in pointer.
CREATE TABLE IF NOT EXISTS capture_sync_selections (
    capture_id TEXT PRIMARY KEY REFERENCES captures(id) ON DELETE CASCADE, -- owning captures.id
    sync_config_id TEXT NOT NULL REFERENCES sync_wand_analyses(sync_config_id) ON DELETE CASCADE -- chosen qualified analysis/configuration; group admission is rechecked before writing
);
