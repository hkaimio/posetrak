-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0

-- Immutable changes to the effective synchronization configuration of a trial.
CREATE TABLE IF NOT EXISTS trial_sync_config_history (
    id TEXT PRIMARY KEY, -- unique history entry
    trial_id TEXT NOT NULL REFERENCES trials(id) ON DELETE CASCADE, -- owning trial
    sync_config_id TEXT NOT NULL REFERENCES sync_configs(id), -- configuration made effective
    set_at TEXT NOT NULL, -- UTC time of the change
    reason TEXT, -- optional operator explanation
    UNIQUE (trial_id, id)
);

-- Current trial selection. Transfer copies history without moving this pointer.
CREATE TABLE IF NOT EXISTS trial_sync_config_pointers (
    trial_id TEXT PRIMARY KEY REFERENCES trials(id) ON DELETE CASCADE, -- owning trial
    history_id TEXT NOT NULL, -- effective entry for this trial
    FOREIGN KEY (trial_id, history_id) REFERENCES trial_sync_config_history(trial_id, id) ON DELETE CASCADE
);
