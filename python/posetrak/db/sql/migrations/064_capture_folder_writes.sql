-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema -> v110: whether the capture.db of each capture folder is up to date. The caller sets the
-- version. Column documentation lives in session_schema.sql.
CREATE TABLE IF NOT EXISTS capture_folder_writes (
    capture_id     TEXT PRIMARY KEY REFERENCES captures(id),
    folder         TEXT,
    kept_by        TEXT,
    kept_on        TEXT,
    file_id        TEXT,
    writing_id     TEXT,
    content_sha256 TEXT,
    written_at     TEXT,
    duration_s     REAL,
    error          TEXT
);
