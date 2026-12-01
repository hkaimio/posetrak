-- SPDX-FileCopyrightText: 2026 Harri Kaimio
-- SPDX-License-Identifier: Apache-2.0

-- Each calibration's name and origin, so that it stays meaningful when other captures use it and
-- after the capture it was calculated from is gone.
ALTER TABLE extrinsic_calibrations ADD COLUMN name TEXT;
ALTER TABLE extrinsic_calibrations ADD COLUMN source_capture_id TEXT;
ALTER TABLE extrinsic_calibrations ADD COLUMN source_capture_label TEXT;
ALTER TABLE extrinsic_calibrations ADD COLUMN source_start_s REAL;
ALTER TABLE extrinsic_calibrations ADD COLUMN source_end_s REAL;
ALTER TABLE extrinsic_calibrations ADD COLUMN floor INTEGER CHECK (floor IN (0, 1));
ALTER TABLE extrinsic_calibrations ADD COLUMN provisional INTEGER CHECK (provisional IN (0, 1));
ALTER TABLE extrinsic_entries ADD COLUMN fit_px REAL;

-- Stored wand results recorded their origin beside the calibration.
UPDATE extrinsic_calibrations SET
    (source_capture_id, source_capture_label, source_start_s, source_end_s, provisional, floor) = (
        SELECT w.capture_id, c.label, w.start_s, w.end_s, w.provisional,
               CASE
                   WHEN NOT json_valid(w.diagnostics_json) THEN NULL
                   ELSE (SELECT CASE WHEN frame IS NULL THEN NULL ELSE frame <> 'camera-origin' END
                         FROM (SELECT COALESCE(
                             json_extract(w.diagnostics_json, '$.coordinate_frame'),
                             json_extract(w.diagnostics_json, '$.solver.gauge.kind')) AS frame))
               END
        FROM wand_extrinsic_candidates w JOIN captures c ON c.id = w.capture_id
        WHERE w.extrinsic_calibration_id = extrinsic_calibrations.id)
    WHERE source_capture_id IS NULL
      AND id IN (SELECT extrinsic_calibration_id FROM wand_extrinsic_candidates);

UPDATE extrinsic_entries SET fit_px = (
    SELECT CASE WHEN json_valid(w.diagnostics_json) THEN json_extract(
               w.diagnostics_json,
               '$.solver.splits[0].held_out.reprojection_px."' || i.label || '".p95') END
    FROM wand_extrinsic_candidates w
    JOIN camera_instances i ON i.id = extrinsic_entries.camera_instance_id
    WHERE w.extrinsic_calibration_id = extrinsic_entries.extrinsic_calibration_id)
WHERE fit_px IS NULL
  AND extrinsic_calibration_id IN (SELECT extrinsic_calibration_id FROM wand_extrinsic_candidates);
