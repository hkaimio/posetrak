-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0
--
-- Session schema 114: manual syncs of single cameras, and cameras that are not to be timed.
CREATE TABLE IF NOT EXISTS manual_syncs (
    capture_id         TEXT NOT NULL REFERENCES captures(id),
    camera_instance_id TEXT NOT NULL,
    left_out           INTEGER NOT NULL DEFAULT 0 CHECK (left_out IN (0, 1)),
    video_id           TEXT REFERENCES capture_videos(id),
    reference_video_id TEXT REFERENCES capture_videos(id),
    moments_json       TEXT,
    updated_at         TEXT NOT NULL,
    PRIMARY KEY (capture_id, camera_instance_id)
);
