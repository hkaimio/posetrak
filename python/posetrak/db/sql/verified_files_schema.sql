-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0
--
-- verified_files_schema.sql
-- Tables of verified-files.db, a file of one computer's own that sits beside its registry. It is
-- never part of a session database or of an export: what it says holds only where it was written.
-- Deleting it is safe; files are then hashed again. See posetrak/db/video_hashes.py.

-- One row per computer and file: the SHA-256 that reading that file gave, and the state the file
-- was in from the first to the last byte read. Written after a complete read of the file at that
-- path; replaced by the next one, and removed when a read in the same or another state gives a
-- different hash that is not the expected one.
CREATE TABLE IF NOT EXISTS verified_files (
    computer      TEXT NOT NULL,     -- host name of the computer that read the file
    path          TEXT NOT NULL,     -- absolute path of the file on that computer
    file_identity TEXT,              -- "device:inode" (Windows: volume serial and file index); NULL if the file system gives no file number
    byte_size     INTEGER NOT NULL,  -- file length in bytes
    mtime_ns      INTEGER NOT NULL,  -- modification time, nanoseconds since the Unix epoch
    sha256        TEXT NOT NULL,     -- lowercase hex SHA-256 of the whole content
    verified_at   TEXT NOT NULL,     -- UTC time (ISO 8601) the read finished
    PRIMARY KEY (computer, path)
);
