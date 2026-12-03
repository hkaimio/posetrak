# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Lossless rendered marker videos and independent per-image truth."""

from dataclasses import dataclass
from fractions import Fraction
import hashlib
from pathlib import Path

import av
import cv2
import numpy as np

WIDTH, HEIGHT = 960, 720
K = np.array([[850.0, 0, 480.0], [0, 850.0, 360.0], [0, 0, 1.0]])
CORNERS = {
    str(mid): np.array(
        [
            [x - 0.08, y - 0.08, 0],
            [x + 0.08, y - 0.08, 0],
            [x + 0.08, y + 0.08, 0],
            [x - 0.08, y + 0.08, 0],
        ],
        dtype=float,
    )
    for mid, x, y in ((10, -0.22, -0.12), (11, 0.0, 0.12), (12, 0.22, -0.12))
}
CENTERS = ((-0.7, -0.15, 0), (0, 0.4, 0), (0.7, -0.15, 0))


def pose(seconds):
    return np.array(
        [0.02 * np.sin(seconds), 0.02 * (np.cos(seconds) - 1), 0.06 * np.sin(seconds)]
    ), np.array(
        [
            0.06 * np.sin(1.2 * seconds),
            0.04 * (np.cos(0.8 * seconds) - 1),
            2.5 + 0.03 * np.sin(0.6 * seconds),
        ]
    )


def image(camera, sample, seconds):
    result = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    rotation, position = pose(seconds)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    projected = {}
    for mid, corners in CORNERS.items():
        points, _ = cv2.projectPoints(
            corners, rotation, position - np.array(CENTERS[camera]), K, np.zeros(5)
        )
        points = points.reshape(4, 2)
        projected[mid] = points
        tag = cv2.aruco.generateImageMarker(dictionary, int(mid), 160)
        transform = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [159, 0], [159, 159], [0, 159]]),
            points.astype(np.float32),
        )
        warped = cv2.warpPerspective(
            tag, transform, (WIDTH, HEIGHT), flags=cv2.INTER_NEAREST, borderValue=255
        )
        result = np.minimum(result, cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR))
    # Independent binary image identifier, away from marker detections.
    code = (camera << 12) | sample
    for bit in range(16):
        result[4:16, 4 + bit * 12 : 14 + bit * 12] = 0 if code & (1 << bit) else 200
    return result, projected


@dataclass(frozen=True)
class RenderedVideo:
    path: Path
    camera: int
    origin: int
    samples: tuple[int, ...]
    ticks: tuple[int, ...]
    hashes: tuple[str, ...]


def render_video(
    path, camera=0, *, origin=None, vfr=None, omit=(9, 23), ambiguous=False
):
    origin = (2700, 0, 5300)[camera] if origin is None else origin
    vfr = camera != 0 if vfr is None else vfr
    ticks = []
    samples = []
    hashes = []
    elapsed = 0
    with av.open(
        str(path), "w", format="matroska", options={"fflags": "+bitexact"}
    ) as container:
        stream = container.add_stream("ffv1", rate=25)
        stream.codec_context.flags |= av.codec.context.Flags.bitexact.value
        stream.width = WIDTH
        stream.height = HEIGHT
        stream.pix_fmt = "bgr0"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        for sample in range(64):
            tick = origin + elapsed
            if sample not in omit:
                pixels, _ = image(camera, sample, elapsed / 1000)
                frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
                frame.pts = tick
                frame.time_base = Fraction(1, 1000)
                for packet in stream.encode(frame):
                    if ambiguous and len(ticks) == 5:
                        packet.pts = packet.dts = ticks[-1]
                    container.mux(packet)
                ticks.append(tick)
                samples.append(sample)
                hashes.append(hashlib.sha256(pixels.tobytes()).hexdigest())
            elapsed += (40, 20, 60, 80, 40)[sample % 5] if vfr else 40
        for packet in stream.encode():
            container.mux(packet)
    return RenderedVideo(
        path, camera, origin, tuple(samples), tuple(ticks), tuple(hashes)
    )


@dataclass(frozen=True)
class MarkerFixture:
    path: Path
    config_id: str
    videos: tuple[RenderedVideo, ...]
    indexes: tuple
    object_id: str


def seed_session(root, videos):
    import json, struct, yaml
    from posetrak.analysis.native_source import NativeSource
    from posetrak.db.db import create_session
    from posetrak.db.time_maps import import_time_map
    from posetrak.db.manage_capture_object import create_capture_object
    from posetrak.calibration.fiducial_markers import load_marker_body_yaml
    from posetrak.skeleton.marker_body_to_skeleton import generate_prop_skeleton_yaml
    from .transfer_fixture import insert

    path = root / "marker.db"
    conn = create_session(path)
    insert(conn, "mocap_sessions", id="session", recorded_at="fixture")
    insert(
        conn, "camera_models", id="model", manufacturer="fixture", model_name="pinhole"
    )
    insert(
        conn,
        "camera_modes",
        id="mode",
        camera_model_id="model",
        width_px=WIDTH,
        height_px=HEIGHT,
        nominal_fps=25,
    )
    insert(
        conn,
        "intrinsics_calibrations",
        id="intrinsics",
        camera_mode_id="mode",
        calibrated_at="fixture",
        fx=850,
        fy=850,
        cx=480,
        cy=360,
        image_width=WIDTH,
        image_height=HEIGHT,
        distortion_model="radtan",
    )
    insert(
        conn,
        "extrinsic_calibrations",
        id="extrinsics",
        session_id="session",
        calibrated_at="fixture",
    )
    insert(
        conn,
        "captures",
        id="capture",
        session_id="session",
        capture_number=1,
        extrinsic_calibration_id="extrinsics",
    )
    body = yaml.safe_dump(
        dict(
            name="rendered_board",
            units="meters",
            markers=[
                dict(
                    id=int(mid),
                    name="tag" + mid,
                    type="aruco",
                    dictionary="DICT_4X4_1000",
                    corners=corners.tolist(),
                )
                for mid, corners in CORNERS.items()
            ],
        )
    )
    rig = load_marker_body_yaml(body)
    insert(
        conn,
        "marker_body_definitions",
        id="body",
        name="rendered",
        yaml_content=body,
        created_at="fixture",
    )
    skeleton = generate_prop_skeleton_yaml(rig)
    insert(
        conn,
        "skeletons",
        id="skeleton",
        name="rendered",
        yaml_content=skeleton,
        created_at="fixture",
    )
    insert(
        conn,
        "tracker_configs",
        id="tracker",
        name="rendered",
        created_at="fixture",
        alpha=0.5,
        beta=2,
        kappa=0,
        tracker_fps=25,
        process_noise_std=0.001,
        process_noise_vel_std=0.01,
        measurement_noise_std=1,
        outlier_threshold=100,
        min_cameras_for_init=3,
        ik_max_iterations=100,
        ik_tolerance=1e-8,
        init_position_std=0.01,
        init_orientation_std=0.01,
        init_joint_std=0.01,
        init_velocity_std=0.1,
        kp_candidates_enabled=0,
        use_relative_observations=0,
        edited_kp_noise_std=0.5,
    )
    outcomes = {}
    indexes = []
    for video in videos:
        n = video.camera
        camera = f"camera{n}"
        vid = f"video{n}"
        index = NativeSource(video.path, vid).scan()
        indexes.append(index)
        insert(
            conn, "camera_instances", id=camera, camera_model_id="model", label=camera
        )
        insert(
            conn,
            "session_cameras",
            session_id="session",
            camera_instance_id=camera,
            label=camera,
        )
        conn.execute(
            "INSERT INTO extrinsic_entries(extrinsic_calibration_id,camera_instance_id,R,t) VALUES (?,?,?,?)",
            (
                "extrinsics",
                camera,
                struct.pack("<9d", 1, 0, 0, 0, 1, 0, 0, 0, 1),
                struct.pack("<3d", *[-v for v in CENTERS[n]]),
            ),
        )
        insert(
            conn,
            "capture_videos",
            id=vid,
            shot_id="capture",
            camera_instance_id=camera,
            file_path=str(video.path),
            first_video_frame=0,
            last_video_frame=len(index.identities) - 1,
            actual_fps=25,
            camera_mode_id="mode",
            intrinsics_calibration_id="intrinsics",
        )
        bad = [
            i
            for i, p in enumerate(video.ticks)
            if 0.8 <= (p - video.origin) / 1000 < 1.12
        ]
        intervals = [
            dict(
                first_frame=0,
                end_frame=bad[0],
                model_id="clock",
                support_kind="observed",
                evidence="manual_anchor",
            ),
            dict(
                first_frame=bad[0],
                end_frame=bad[-1] + 1,
                model_id="clock",
                support_kind="unqualified",
                evidence="none",
                anchor_pts_s=[video.ticks[bad[0] - 1] / 1000, video.ticks[bad[-1] + 1] / 1000],
                reason="outside_tested_envelope",
            ),
            dict(
                first_frame=bad[-1] + 1,
                end_frame=len(video.samples),
                model_id="clock",
                support_kind="observed",
                evidence="manual_anchor",
            ),
        ]
        outcomes[vid] = dict(
            camera_id=camera,
            mode_id="mode",
            source_sha256=index.ledger.source_sha256,
            ledger=index.ledger.to_dict(),
            models=[
                dict(
                    id="clock",
                    pts_segment=0,
                    rate=1.0,
                    offset_s=-video.origin / 1000,
                    source_kind="manual",
                    reference=dict(
                        id="simulation",
                        kind="integration_center",
                        location=[480.0, 360.0],
                    ),
                    uncertainty=dict(covariance=None, systematic_status="unknown"),
                )
            ],
            intervals=intervals,
        )
    document = dict(
        schema="posetrak.time-map.v2",
        required_capabilities=[
            "frame-ledger-v1",
            "support-intervals-v2",
            "spatial-reference-v1",
        ],
        policy=dict(id="qualified"),
        videos=outcomes,
    )
    config = import_time_map(conn, "capture", document, verify_sources=True)
    conn.commit()
    obj = create_capture_object(conn, "capture", "rendered", "body")
    conn.close()
    return MarkerFixture(path, config, tuple(videos), tuple(indexes), obj)
