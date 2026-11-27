-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0

-- Shared-time range a wand extrinsics candidate was solved over; NULL for whole-take solves.
ALTER TABLE wand_extrinsic_candidates ADD COLUMN start_s REAL;
ALTER TABLE wand_extrinsic_candidates ADD COLUMN end_s REAL
    CHECK ((start_s IS NULL AND end_s IS NULL)
           OR (start_s IS NOT NULL AND end_s IS NOT NULL AND start_s < end_s));
