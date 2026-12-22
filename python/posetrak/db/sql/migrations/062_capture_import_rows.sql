-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema v107 -> v108: what the rows of a capture looked like when they were imported. The caller sets
-- the version. Column documentation lives in session_schema.sql.
CREATE TABLE IF NOT EXISTS capture_import_rows (
    capture_id        TEXT NOT NULL REFERENCES captures(id),
    source_session_id TEXT NOT NULL,
    table_name        TEXT NOT NULL,
    row_key           TEXT NOT NULL,
    content_sha256    TEXT NOT NULL,
    import_number     INTEGER NOT NULL,
    PRIMARY KEY (capture_id, source_session_id, table_name, row_key)
);
