-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0
--
-- Session schema 113: blocks of a camera's video read again for fine timing.
CREATE TABLE IF NOT EXISTS fine_timing_blocks (
    camera_timing_id TEXT NOT NULL REFERENCES camera_timings(id),
    block            INTEGER NOT NULL,
    first_frame      INTEGER NOT NULL,
    end_frame        INTEGER NOT NULL,
    correction_ms    REAL,
    spread_ms        REAL,
    code_agreement   REAL,
    shutter_ms       REAL,
    pieces_json      TEXT NOT NULL,
    readings         BLOB NOT NULL,
    decoder_json     TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    PRIMARY KEY (camera_timing_id, block)
);
