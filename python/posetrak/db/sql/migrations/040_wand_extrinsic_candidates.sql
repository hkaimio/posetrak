-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0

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
    diagnostics_json TEXT NOT NULL,
    -- True when one or more camera intrinsics lack per-unit calibration.
    provisional INTEGER NOT NULL CHECK (provisional IN (0, 1)),
    -- UTC application time; NULL while the candidate has never been applied.
    applied_at TEXT,
    -- True only when the explicit --allow-provisional option was supplied at application.
    provisional_confirmation INTEGER NOT NULL DEFAULT 0 CHECK (provisional_confirmation IN (0, 1))
);
