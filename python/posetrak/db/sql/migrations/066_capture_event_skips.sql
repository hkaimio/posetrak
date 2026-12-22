-- SPDX-FileCopyrightText: 2026 Harri Kaimio
--
-- SPDX-License-Identifier: Apache-2.0

-- Session schema -> v112: a camera of a capture can be skipped. The caller adds capture_events.skipped_at and
-- sets the version. Column documentation lives in session_schema.sql.
CREATE TRIGGER IF NOT EXISTS trg_capture_videos_unskip
AFTER INSERT ON capture_videos
BEGIN
    UPDATE capture_events SET skipped_at = NULL
    WHERE capture_id = NEW.shot_id AND camera_instance_id = NEW.camera_instance_id AND skipped_at IS NOT NULL;
END;
