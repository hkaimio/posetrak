-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0

-- Why a dot-to-slot proposal is worth a look, and the stretch of a tracklet that sits on another slot.
ALTER TABLE dot_assignment_proposals ADD COLUMN check_reason TEXT;
ALTER TABLE dot_assignment_proposals ADD COLUMN switch_first_frame INTEGER;
ALTER TABLE dot_assignment_proposals ADD COLUMN switch_last_frame INTEGER;
ALTER TABLE dot_assignment_proposals ADD COLUMN switch_slot TEXT;
