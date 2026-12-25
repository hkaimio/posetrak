# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""A session with two captures, "A" and "B", that have a row in every table a deletion can reach.

Every id starts with the capture's letter and a dash, so the rows of one capture are those with such a
value.
"""
from posetrak.db.db import create_session


def row(conn, table, **values):
    """Insert a row, filling the required columns not given with an empty value of their type."""
    for _, name, kind, required, default, primary in conn.execute(f"PRAGMA table_info({table})"):
        if name not in values and (required or primary) and default is None:
            values[name] = {"INTEGER": 0, "REAL": 0.0, "BLOB": b""}.get(kind.upper(), "")
    conn.execute(f"INSERT INTO {table} ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
                 tuple(values.values()))


def make_session(path):
    conn = create_session(path)
    row(conn, "mocap_sessions", id="s", recorded_at="2026-01-01")
    row(conn, "marker_body_definitions", id="body", name="wand")
    row(conn, "sync_frame_ledgers", id="ledger")
    row(conn, "extrinsic_calibrations", id="rig", session_id="s")
    row(conn, "video_source_assets", id="asset", sha256="x", byte_size=1)
    row(conn, "video_source_locations", id="location", asset_id="asset", byte_size=1)
    row(conn, "video_stream_indexes", id="index", asset_id="asset", stream_time_base_num=1,
        stream_time_base_den=1, pixel_width=1, pixel_height=1, verification_kind="sequential-decode",
        edit_list="absent", frame_count=1)
    for number, letter in enumerate("AB", 1):
        _capture(conn, letter, number)
    conn.commit()
    return conn


def _capture(conn, p, number):
    capture, video, person, thing = f"{p}-capture", f"{p}-video", f"{p}-person", f"{p}-object"
    sync, trial, seg = f"{p}-sync", f"{p}-trial", f"{p}-seg"
    row(conn, "captures", id=capture, session_id="s", capture_number=number, extrinsic_calibration_id="rig")
    row(conn, "capture_videos", id=video, shot_id=capture)
    row(conn, "capture_persons", id=person, capture_id=capture, name="person")
    row(conn, "capture_objects", id=thing, capture_id=capture, name="object", marker_body_definition_id="body")
    row(conn, "capture_events", capture_id=capture, camera_instance_id="cam", confidence="manual", status="ok")
    row(conn, "capture_bookmarks", id=f"{p}-bookmark", capture_id=capture, source="daemon", created_at="t", updated_at="t")
    row(conn, "capture_import_rows", capture_id=capture, source_session_id="other", table_name="captures",
        row_key=capture, content_sha256="s", import_number=1)
    row(conn, "camera_timings", id=f"{p}-timing", video_id=video, mode="whole", status="fine_decoded")
    row(conn, "fine_timing_blocks", camera_timing_id=f"{p}-timing", block=1)
    row(conn, "capture_folder_writes", capture_id=capture)
    row(conn, "manual_syncs", capture_id=capture, camera_instance_id=f"{p}-other", video_id=video, updated_at="t")
    row(conn, "capture_segmentation_hints", id=f"{p}-hint", capture_id=capture, shot_video_id=video)
    row(conn, "capture_video_indexes", capture_video_id=video, index_id="index", location_id="location")
    row(conn, "sync_configs", id=sync, shot_id=capture)
    row(conn, "sync_points", sync_config_id=sync, shot_video_id=video)
    row(conn, "sync_anchors", id=f"{p}-anchor", shot_id=capture)
    row(conn, "sync_anchor_observations", id=f"{p}-mark", sync_anchor_id=f"{p}-anchor", shot_video_id=video)
    row(conn, "sync_map_policies", sync_config_id=sync)
    row(conn, "sync_map_videos", sync_config_id=sync, shot_video_id=video, ledger_id="ledger")
    row(conn, "sync_clock_models", sync_config_id=sync, shot_video_id=video)
    row(conn, "sync_time_intervals", sync_config_id=sync, shot_video_id=video)
    row(conn, "sync_wand_analyses", sync_config_id=sync)
    row(conn, "capture_sync_selections", capture_id=capture, sync_config_id=sync)
    row(conn, "extrinsic_calibrations", id=f"{p}-wand", session_id="s")
    row(conn, "extrinsic_entries", extrinsic_calibration_id=f"{p}-wand", camera_instance_id="cam")
    row(conn, "wand_extrinsic_candidates", extrinsic_calibration_id=f"{p}-wand", capture_id=capture,
        sync_config_id=sync, marker_body_definition_id="body", provisional=0)
    row(conn, "trials", id=trial, capture_id=capture, name="trial")
    row(conn, "trial_sync_config_history", id=f"{p}-history", trial_id=trial, sync_config_id=sync)
    row(conn, "trial_sync_config_pointers", trial_id=trial, history_id=f"{p}-history")
    row(conn, "seg_quality_runs", id=seg, shot_id=capture, trial_id=trial)
    row(conn, "seg_masks", seg_quality_run_id=seg, shot_video_id=video)
    row(conn, "seg_quality_run_subjects", seg_quality_run_id=seg, label=1, subject_id=person)
    row(conn, "keypoint_obs_quality", seg_run_id=seg, shot_video_id=video)
    first, second = f"{p}-detection", f"{p}-detection2"
    for run, source in ((first, None), (second, first)):
        row(conn, "detection_runs", id=run, shot_id=capture, sync_config_id=sync, trial_id=trial,
            status="complete", source_detection_run_id=source,
            seg_quality_run_id=seg, seg_revision=0, capture_object_id=thing if source else None)
    row(conn, "detection_keypoints", detection_run_id=first, shot_video_id=video)
    row(conn, "person_detections", detection_run_id=first, shot_video_id=video)
    row(conn, "person_tracks", id=f"{p}-track", detection_run_id=first, shot_video_id=video)
    row(conn, "detection_track_assignments", detection_run_id=first, shot_video_id=video,
        capture_person_id=person, subject_id=person)
    row(conn, "detection_video_spaces", detection_run_id=first, shot_video_id=video, ledger_id="ledger",
        index_space_id="ledger", width=1, height=1)
    row(conn, "frame_cache_entries", detection_run_id=first, shot_video_id=video)
    row(conn, "run_progress", run_id=first)
    for suffix, detection in (("", first), ("2", second)):
        sequence, run = f"{p}-sequence{suffix}", f"{p}-run{suffix}"
        row(conn, "pose_observation_sequences", id=sequence, shot_id=capture, sync_config_id=sync,
            detection_run_id=detection)
        # The second sequence also holds a row that came from the first detection run.
        row(conn, "pose_observations", sequence_id=sequence, camera_instance_id="cam", detection_run_id=first)
        row(conn, "pose_observation_edits", id=f"{p}-edit{suffix}", sequence_id=sequence,
            camera_instance_id="cam")
        row(conn, "pose_sequence_keypoints", sequence_id=sequence)
        row(conn, "sequence_persons", sequence_id=sequence, capture_person_id=person, subject_id=person)
        row(conn, "sync_observation_spaces", sequence_id=sequence, shot_video_id=video, ledger_id="ledger")
        row(conn, "tracking_runs", id=run, observation_sequence_id=sequence, extrinsic_calibration_id="rig",
            sync_config_id=sync, trial_id=trial, status="complete")
        row(conn, "tracking_run_persons", run_id=run, person_id=0, capture_object_id=thing, subject_id=person,
            seg_quality_run_id=seg, seg_mask_label=1, seg_revision=0)
        for table in ("tracking_results", "tracking_obs_results", "tracking_assignment_trace", "tracking_dot_outcomes",
                      "tracking_kp_picks", "tracking_run_stages"):
            extra = {"tracking_run_stages": {"status": "complete"}, "tracking_dot_outcomes": {"outcome": "no_slot"}}.get(table, {})
            row(conn, table, run_id=run, **extra)
        row(conn, "run_progress", run_id=run)
        row(conn, "tracking_dot_rules", run_id=run, person_id=0, row_idx=0, camera_instance_id="cam",
            kind="reject", origin="edit")
        row(conn, "dot_proposal_passes", id=f"{p}-pass{suffix}", proposal_set=f"{p}-set{suffix}",
            detection_run_id=detection, subject_id=person, placement_set_id=f"{p}-places{suffix}",
            pose_run_id=run, seg_quality_run_id=seg, seg_revision=0)
        row(conn, "dot_assignment_proposals", id=f"{p}-proposal{suffix}", detection_run_id=detection,
            subject_id=person, pose_run_id=run)
        row(conn, "dot_assignment_edits", id=f"{p}-dot{suffix}", trial_id=trial, detection_run_id=detection,
            subject_id=person, kind="reject")
        row(conn, "dot_flag_dismissals", id=f"{p}-flag{suffix}", trial_id=trial, detection_run_id=detection)
        calibration = f"{p}-calibration{suffix}"
        row(conn, "subject_calibrations", id=calibration, subject_id=person, trial_id=trial, kind="body",
            pose_detection_run_id=detection, dot_detection_run_id=detection,
            parent_id=f"{p}-calibration" if suffix else None, source_calibration_id=f"{p}-calibration" if suffix else None,
            placement_set_id=f"{p}-places{suffix}")
        row(conn, "subject_keypoint_models", calibration_id=calibration, landmark="soma77:Head", parent_joint="head")
        conn.execute("UPDATE capture_persons SET default_calibration_id = ? WHERE id = ?", (calibration, person))
        placed = f"{p}-places{suffix}"
        row(conn, "marker_placement_sets", id=placed, subject_id=person, origin="review", detection_run_id=detection,
            pose_run_id=run, seg_quality_run_id=seg, seg_revision=0, parent_id=f"{p}-places" if suffix else None)
        row(conn, "marker_placements", set_id=placed, marker_name="m", source="fitted")
        row(conn, "marker_fit_inputs", set_id=placed, detection_run_id=detection, camera_instance_id="cam")
        row(conn, "marker_unplaced_clusters", set_id=placed)
        frozen, score = f"{p}-truth{suffix}", f"{p}-score{suffix}"
        row(conn, "dot_truth_sets", id=frozen, trial_id=trial, detection_run_id=detection, name=frozen)
        row(conn, "dot_truth_segments", truth_id=frozen, camera_instance_id="cam", label_kind="slot",
            subject_id=person, slot_name="m")
        row(conn, "dot_scores", id=score, truth_id=frozen, subject_id=person, kind="tracking", run_id=run,
            placement_set_id=placed, independence="unknown")
        row(conn, "dot_score_counts", score_id=score, truth_kind="slot")
        row(conn, "dot_review_ranges", id=f"{p}-range{suffix}", trial_id=trial, detection_run_id=detection,
            role="learn")
