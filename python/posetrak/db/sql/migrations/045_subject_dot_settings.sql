-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0

-- Dot measurement noise, assignment gate and outlier limit of a person's dots and of an object's,
-- and the measurement noise and outlier limit of an object's labelled marker points, each NULL to take
-- the general setting.
ALTER TABLE tracker_configs ADD COLUMN person_dot_noise_std REAL;
ALTER TABLE tracker_configs ADD COLUMN person_dot_gate_mahalanobis REAL;
ALTER TABLE tracker_configs ADD COLUMN person_dot_outlier_threshold REAL;
ALTER TABLE tracker_configs ADD COLUMN object_dot_noise_std REAL;
ALTER TABLE tracker_configs ADD COLUMN object_dot_gate_mahalanobis REAL;
ALTER TABLE tracker_configs ADD COLUMN object_dot_outlier_threshold REAL;
ALTER TABLE tracker_configs ADD COLUMN object_corner_noise_std REAL;
ALTER TABLE tracker_configs ADD COLUMN object_corner_outlier_threshold REAL;
