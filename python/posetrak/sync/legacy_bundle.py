# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Import bounded legacy optical bundles without the optional decoder package."""
import hashlib
import json
import math
from pathlib import Path

def import_bundle(session, capture_id: str, bundle: Path, camera_instances: dict[str, str]):
    """Explicit opt-in import with complete, unambiguous capture assignments.

    Requires the Posetrak Python package. Creates a new config, without selecting
    it for the capture. The caller owns that separate application decision.
    """
    from posetrak.db.import_sync_json import import_sync_json
    from posetrak.db.video_hashes import verified_sha256

    payload = (bundle / "sync.json").read_bytes()
    quality = json.loads((bundle / "quality.json").read_text(encoding="utf-8"))
    if quality["schema"] != "sync-device.posetrak-bundle.v1" or hashlib.sha256(payload).hexdigest() != quality["sync_sha256"]:
        raise ValueError("Bundle version or sync checksum mismatch")
    if "capture_id" in quality and quality["capture_id"] != capture_id:
        raise ValueError("Bundle belongs to a different capture")
    if "analysis_result_sha256" in quality:
        from .from_analysis import fingerprint, validate_observed_result as validate_result
        request = json.loads((bundle / "analysis-request.json").read_text(encoding="utf-8"))
        analysis = json.loads((bundle / "analysis-result.json").read_text(encoding="utf-8"))
        validate_result(request, analysis)
        if fingerprint(request) != quality["request_sha256"] or fingerprint(analysis) != quality["analysis_result_sha256"]:
            raise ValueError("Analysis provenance checksum mismatch")
    sync = json.loads(payload)
    if set(sync) != set(camera_instances) or set(sync) != set(quality["cameras"]):
        raise ValueError("Every exported camera requires exactly one explicit instance assignment")
    if len(set(camera_instances.values())) != len(camera_instances):
        raise ValueError("Camera instance assignments must be one-to-one")
    # Validate all anchors before the existing importer starts a transaction.
    for camera, value in sync.items():
        points = value["syncpoints"]
        if len(points) < 2 or not math.isfinite(value["fps"]) or value["fps"] <= 0:
            raise ValueError(f"Invalid anchors/FPS for {camera}")
        previous_frame, previous_time = -1, -math.inf
        for point in points:
            frame, timestamp = point["frame"], point["timestamp"]
            if type(frame) is not int or frame <= previous_frame or not math.isfinite(timestamp) or timestamp <= previous_time:
                raise ValueError(f"Non-increasing or invalid anchors for {camera}")
            previous_frame, previous_time = frame, timestamp
        support = quality["cameras"][camera]
        if support["frame_range"] != [points[0]["frame"], points[-1]["frame"]] or support["timestamp_range_s"] != [points[0]["timestamp"], points[-1]["timestamp"]]:
            raise ValueError(f"Anchor/quality bounds mismatch for {camera}")
    support_by_video = {}
    for camera, instance in camera_instances.items():
        rows = session.execute(
            "SELECT id, first_video_frame, last_video_frame, actual_fps, file_path FROM capture_videos "
            "WHERE shot_id=? AND camera_instance_id=?", (capture_id, instance)).fetchall()
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one capture video for {camera}")
        video_id, first, last, fps, file_path = rows[0]
        if Path(file_path).resolve() != Path(quality["cameras"][camera]["file"]).resolve():
            raise ValueError(f"Capture video path mismatch for {camera}")
        expected = quality["cameras"][camera]["source_sha256"]
        if verified_sha256(file_path, expected) != expected:
            raise ValueError(f"Capture source fingerprint mismatch for {camera}")
        points = sync[camera]["syncpoints"]
        if not points or first > points[0]["frame"] or last < points[-1]["frame"] or not math.isclose(fps, sync[camera]["fps"], rel_tol=1e-6):
            raise ValueError(f"Capture video frame bounds or FPS mismatch for {camera}")
        support_by_video[video_id] = quality["cameras"][camera]
    result = import_sync_json(session, capture_id, bundle / "sync.json", camera_instances,
                              notes="Experimental optical-wand anchors; use bundle quality bounds")
    return result, support_by_video
