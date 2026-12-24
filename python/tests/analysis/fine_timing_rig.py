# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""A small capture of a static beacon, drawn and encoded, timed quickly by the real decoder."""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import cache
import hashlib
import json

import av
import cv2
import numpy as np

from posetrak.db.db import create_session
from posetrak.db.mode_readouts import USER, set_mode_readout

FPS, SECONDS = 60, 72
CENTRES = np.linspace(61.5, 178.5, 14)
START_S = {"left": 4.123, "middle": 6.5, "right": 3.0}  # beacon time of each video's start


# A quick timing of a take this long reads 0-6, 33-39 and 66-72 s: what is wrong between them it does not see.


def moved(t):
    """The exposure time of the left camera's frames: one is lost at 15 s, one is there twice at 23 s."""
    return t + (1 / FPS if 15 <= t < 23 else 0)


def hidden(t):
    """When the beacon is hidden from the middle camera."""
    return 6.5 <= t < 32


def uneven(t):
    """The right camera's frame times, off by up to 3 ms between 50 and 56 s."""
    return t + (0.003 * np.sin(t * 777) if 50 <= t < 56 else 0)


@cache
def tag():
    """The picture without its LEDs."""
    image = np.full((160, 240), 20, np.uint8)
    image[41:99, 91:149] = 255
    image[49:91, 99:141] = cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000), 51, 42)
    return image


def draw(device_ms):
    """The beacon's tag and its 14 LEDs at a time of its clock."""
    from sync_device.row_clock import response
    from sync_device.sequence import PERIOD, bits

    image = tag().copy()
    fine = response(np.array([[device_ms]]), np.zeros((1, 12)), 5, 0.01, 0.6)[0]
    bit = int(bits()[int(device_ms // 32) % PERIOD])
    for x, level in zip(CENTRES, [*fine * 0.92, bit * 0.35, (1 - bit) * 0.35]):
        cv2.circle(image, (int(round(x)), 103), 3, int(20 + 235 * level), -1)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def write_take(path, start_s, at=lambda t: t, dark=lambda t: False):
    """Encode a take whose frame at file time t shows the beacon as it was at t + *start_s*."""
    with av.open(str(path), "w", options={"use_editlist": "0"}) as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 240, 160, "yuv420p"
        stream.codec_context.gop_size, stream.codec_context.max_b_frames = 30, 0
        stream.options = {"crf": "8", "preset": "ultrafast"}
        for n in range(SECONDS * FPS):
            t = n / FPS
            picture = np.full((160, 240, 3), 20, np.uint8) if dark(t) else draw((at(t) + start_s) * 1000)
            frame = av.VideoFrame.from_ndarray(picture, "bgr24")
            frame.pts, frame.time_base = n, Fraction(1, FPS)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def make_capture(folder, takes=None):
    """A session with one capture of three cameras, timed quickly.

    Args:
        folder: Where its files go.
        takes: Camera -> what :func:`write_take` is given for it; None for the errors described above.

    Returns:
        (session path, timing id).
    """
    from posetrak.analysis import wand_demonstrator as service

    marker = [[-.07, .07, 0], [.07, .07, 0], [.07, -.07, 0], [-.07, -.07, 0]]
    leds = np.c_[np.linspace(-.195, .195, 14), np.full(14, -.11), np.zeros(14)].tolist()
    target = folder / "target.json"
    target.write_text(json.dumps(dict(target=dict(
        schema="sync-device.wand-target.v1", id="test-beacon", dictionary="DICT_4X4_1000",
        waveform="ring12-prbs17-32ms", markers=[dict(id=51, corners=marker)],
        banks=[dict(id=1, marker_id=51, points=leds)], static=True))))
    path = folder / "session.db"
    conn = create_session(path)
    K = np.array([[300., 0, 120], [0, 300, 70], [0, 0, 1]])

    def row(table, **values):
        conn.execute(f"INSERT INTO {table} ({','.join(values)}) VALUES ({','.join('?' * len(values))})",
                     tuple(values.values()))

    row("camera_models", id="model", manufacturer="test", model_name="camera")
    row("camera_modes", id="mode", camera_model_id="model", width_px=240, height_px=160, nominal_fps=FPS)
    row("intrinsics_calibrations", id="lens", camera_mode_id="mode", calibrated_at="t", fx=300, fy=300, cx=120, cy=70,
        matrix_original=K.tobytes(), dist_coeffs=np.zeros(5).tobytes(), image_width=240, image_height=160)
    row("mocap_sessions", id="session", recorded_at="t")
    row("captures", id="capture", session_id="session", capture_number=1)
    takes = takes or dict(left=dict(at=moved), middle=dict(dark=hidden), right=dict(at=uneven))
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda name: write_take(folder / f"{name}.mp4", START_S[name], **takes[name]), takes))
    for name in takes:
        video = folder / f"{name}.mp4"
        row("camera_instances", id=name, camera_model_id="model", label=name)
        row("session_cameras", session_id="session", camera_instance_id=name)
        row("capture_videos", id=f"{name}-video", shot_id="capture", camera_instance_id=name, file_path=str(video),
            first_video_frame=0, last_video_frame=SECONDS * FPS - 1, actual_fps=FPS, camera_mode_id="mode",
            intrinsics_calibration_id="lens", sha256=hashlib.sha256(video.read_bytes()).hexdigest())
    set_mode_readout(conn, "mode", 0.01, USER, None)
    conn.commit()
    request, sources = service.default_inputs(conn, "capture", target_path=target, quick=True)
    key = service.analyze(conn, "capture", output=folder / "analysis", request=request, sources=sources,
                          workers=3)["sync_config_id"]
    from posetrak.db.wand_analysis import select_ready_timing, wand_qualification

    select_ready_timing(conn, "capture", key, wand_qualification(conn, key).bundle, selected_by="daemon")
    conn.commit()
    conn.close()
    return path, key
