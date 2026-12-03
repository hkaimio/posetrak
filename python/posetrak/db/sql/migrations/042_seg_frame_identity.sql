-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0

-- Which frame number a segmentation run's masks (seg_masks.frame_idx) are keyed by. Runs stored
-- before the column number frames by video index.
ALTER TABLE seg_quality_runs ADD COLUMN frame_identity TEXT NOT NULL DEFAULT 'video-index'
    CHECK (frame_identity IN ('video-index', 'native-ordinal'));
