-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0

-- The content of one video file, whatever its name or place. Written by `posetrak video index`;
-- never changed.
CREATE TABLE IF NOT EXISTS video_source_assets (
    id         TEXT PRIMARY KEY, -- UUID of this asset
    sha256     TEXT NOT NULL UNIQUE, -- SHA-256 (lowercase hex) of every byte of the file
    byte_size  INTEGER NOT NULL CHECK (byte_size > 0), -- file length in bytes
    created_at TEXT NOT NULL -- ISO 8601 UTC time an index of this content was first stored
);

-- A path at which an asset was read completely, with the file as it then was. Building the index
-- again for the same asset and path refreshes the row.
CREATE TABLE IF NOT EXISTS video_source_locations (
    id            TEXT PRIMARY KEY, -- UUID of this location
    asset_id      TEXT NOT NULL REFERENCES video_source_assets(id), -- content found at the path
    path          TEXT NOT NULL, -- absolute file path as verified; specific to the computer
    file_identity TEXT, -- "device:file number" from the file system; NULL where it reports none
    mtime_ns      INTEGER NOT NULL, -- modification time, nanoseconds since the Unix epoch
    byte_size     INTEGER NOT NULL CHECK (byte_size > 0), -- file length in bytes
    verified_at   TEXT NOT NULL, -- ISO 8601 UTC time the path was last stored after a complete hash
    UNIQUE (asset_id, path)
);

-- The complete list of presentation frames of one video stream of an asset, proved by decoding
-- the whole stream. Immutable: a different result is a new row.
CREATE TABLE IF NOT EXISTS video_stream_indexes (
    id                   TEXT PRIMARY KEY, -- SHA-256 over the asset hash and every column below up to payload_digest
    asset_id             TEXT NOT NULL REFERENCES video_source_assets(id), -- indexed content
    stream_index         INTEGER NOT NULL CHECK (stream_index >= 0), -- zero-based stream number in the container
    container_format     TEXT NOT NULL, -- FFmpeg demuxer name
    codec                TEXT NOT NULL, -- FFmpeg decoder name
    stream_time_base_num INTEGER NOT NULL CHECK (stream_time_base_num > 0), -- container stream clock tick in seconds, numerator
    stream_time_base_den INTEGER NOT NULL CHECK (stream_time_base_den > 0), -- container stream clock tick in seconds, denominator
    decoded_pixel_format TEXT NOT NULL, -- FFmpeg pixel format of the decoded pictures
    decoder_profile      TEXT NOT NULL, -- frame-order algorithm and PyAV version that decoded the stream
    transform_id         TEXT NOT NULL, -- image view of the frames; 'native-v1' is the unrotated decoded picture
    pixel_width          INTEGER NOT NULL CHECK (pixel_width > 0), -- decoded picture width in pixels, the same for every frame
    pixel_height         INTEGER NOT NULL CHECK (pixel_height > 0), -- decoded picture height in pixels, the same for every frame
    format_version       INTEGER NOT NULL, -- version of the meaning and digest encoding of this row and its frames
    verification_kind    TEXT NOT NULL CHECK (verification_kind IN ('sequential-decode')), -- proof class: every frame decoded in order and matched with the demuxed packet times
    -- Edit lists of the MP4/MOV video tracks: 'absent' (none, or another container), 'identity' (one
    -- edit from media time zero at normal rate) or 'non-identity' (anything else). A record only:
    -- the frames are what the complete decode gave, and no value permits seeking.
    edit_list            TEXT NOT NULL CHECK (edit_list IN ('absent', 'identity', 'non-identity')),
    frame_count          INTEGER NOT NULL CHECK (frame_count > 0), -- number of presentation frames
    ledger_id            TEXT NOT NULL, -- identity a time map frame ledger of these frames has; such a ledger need not be stored
    payload_digest       TEXT NOT NULL, -- SHA-256 over the ordered frame rows
    created_at           TEXT NOT NULL -- ISO 8601 UTC time the index was stored
);

-- One presentation frame of a stream index.
CREATE TABLE IF NOT EXISTS video_index_frames (
    index_id      TEXT NOT NULL REFERENCES video_stream_indexes(id), -- owning index
    ordinal       INTEGER NOT NULL CHECK (ordinal >= 0), -- zero-based position in decoded presentation order, counted from the start of this file
    pts           INTEGER NOT NULL, -- raw presentation timestamp in units of the time base
    time_base_num INTEGER NOT NULL CHECK (time_base_num > 0), -- seconds per pts unit, numerator
    time_base_den INTEGER NOT NULL CHECK (time_base_den > 0), -- seconds per pts unit, denominator
    is_keyframe   INTEGER NOT NULL CHECK (is_keyframe IN (0, 1)), -- 1 if the decoder reports a key frame; no proof that decoding can start here
    packet_offset INTEGER, -- byte position in the file of the packet with this pts; NULL if the demuxer gives none
    PRIMARY KEY (index_id, ordinal)
) WITHOUT ROWID;

-- The index of a capture video's file, as last built. One row per capture video.
CREATE TABLE IF NOT EXISTS capture_video_indexes (
    capture_video_id TEXT PRIMARY KEY REFERENCES capture_videos(id) ON DELETE CASCADE, -- the video (one chapter file)
    index_id         TEXT NOT NULL REFERENCES video_stream_indexes(id), -- frames of its file
    location_id      TEXT NOT NULL REFERENCES video_source_locations(id) -- where the file was verified
);
