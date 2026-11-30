# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Export and import of segmentations and of camera positions that nothing has applied yet."""

from posetrak.db.db import create_session, open_session
from posetrak.db.trial_export import AnchorSpec, import_trials, open_source_readonly

from .transfer_fixture import insert, make_fixture


def rows(conn, table):
    return sorted((tuple(r) for r in conn.execute(f"SELECT * FROM {table}")), key=repr)


def add_segmentation(conn, capture, video):
    insert(conn, "seg_quality_runs", id="seg", shot_id=capture, time_start_s=0, time_end_s=1,
           created_at="made", frame_identity="native-ordinal")
    conn.execute("UPDATE seg_mask_revisions SET closed_at='saved' WHERE seg_quality_run_id='seg'")
    insert(conn, "seg_mask_revisions", seg_quality_run_id="seg", revision=1, created_at="edited")
    insert(conn, "seg_masks", seg_quality_run_id="seg", shot_video_id=video, frame_idx=0,
           revision=1, mask_blob=b"mask")


def add_unapplied_candidate(conn, session, capture, config):
    insert(conn, "marker_body_definitions", id="wand", name="wand", yaml_content="markers: []",
           created_at="made")
    insert(conn, "extrinsic_calibrations", id="candidate", session_id=session, calibrated_at="made")
    insert(conn, "wand_extrinsic_candidates", extrinsic_calibration_id="candidate",
           capture_id=capture, sync_config_id=config, marker_body_definition_id="wand",
           diagnostics_json="{}", provisional=0)


def test_policy_session_with_segmentation_and_candidate_arrives(tmp_path):
    fixture = make_fixture(tmp_path / "source.db")
    conn = open_session(fixture.path)
    add_segmentation(conn, "capture", "video0")
    add_unapplied_candidate(conn, "session", "capture", fixture.config_id)
    conn.commit()
    conn.close()
    src = open_source_readonly(fixture.path)
    dst = create_session(tmp_path / "destination.db")
    for _ in range(2):  # a repeated import changes nothing
        import_trials(src, dst)
        for table in ("seg_quality_runs", "seg_mask_revisions", "seg_masks",
                      "extrinsic_calibrations", "wand_extrinsic_candidates"):
            assert rows(dst, table) == rows(src, table), table
    assert not dst.execute("PRAGMA foreign_key_check").fetchall()
    src.close()
    dst.close()
