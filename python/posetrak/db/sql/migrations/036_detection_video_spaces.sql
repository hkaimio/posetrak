-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0
-- Immutable native producer association, admitted before a new marker run writes corners.
CREATE TABLE IF NOT EXISTS detection_video_spaces (
    detection_run_id TEXT NOT NULL REFERENCES detection_runs(id), -- owning append-only detection_runs.id
    shot_video_id TEXT NOT NULL REFERENCES capture_videos(id), -- source capture_videos.id, exactly one file per camera
    ledger_id TEXT NOT NULL REFERENCES sync_frame_ledgers(id), -- verified policy canonical ledger
    index_space_id TEXT NOT NULL REFERENCES sync_frame_ledgers(id), -- canonical frame index; translated producer spaces are not admitted here
    image_transform_id TEXT NOT NULL, -- native-v1 identity image-view transform, not a database row key
    coordinate_domain TEXT NOT NULL, -- native-distorted-pixels; marker blobs retain raw pixel coordinates
    width INTEGER NOT NULL CHECK(width > 0), -- decoded native image width in pixels
    height INTEGER NOT NULL CHECK(height > 0), -- decoded native image height in pixels
    decoder_version TEXT NOT NULL, -- native presentation-order algorithm version
    producer_version TEXT NOT NULL, -- implementation/runtime version that verified every frame
    source_index_digest TEXT NOT NULL, -- content digest of the complete decoded producer index, distinct from policy decoder identity
    PRIMARY KEY (detection_run_id, shot_video_id)
);
