-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v104 -> v105: bookmarks of a capture. The caller sets the version.
-- Column documentation lives in session_schema.sql.
CREATE TABLE IF NOT EXISTS capture_bookmarks (
    id             TEXT PRIMARY KEY,
    capture_id     TEXT NOT NULL REFERENCES captures(id),
    source         TEXT NOT NULL CHECK (source IN ('daemon', 'beacon', 'timeline')),
    pressed_utc    TEXT,
    pressed_ago_ms INTEGER NOT NULL DEFAULT 0 CHECK (pressed_ago_ms >= 0),
    note           TEXT,
    created_by     TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    deleted        INTEGER NOT NULL DEFAULT 0 CHECK (deleted IN (0, 1))
);
CREATE INDEX IF NOT EXISTS idx_capture_bookmarks_capture ON capture_bookmarks (capture_id);
