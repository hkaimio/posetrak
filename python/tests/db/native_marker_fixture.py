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
    with av.open(str(path), "w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=25)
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
