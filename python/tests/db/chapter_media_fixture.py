# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Encoded chapter truth independent of the recording ordinal resolver."""

from dataclasses import dataclass
from fractions import Fraction
import hashlib

import av
import numpy as np


@dataclass(frozen=True)
class ChapterMedia:
    sources: tuple
    render_ids: tuple
    image_hashes: tuple


def pixels(sample, camera, beacon=True):
    image = np.full((48, 80, 3), 24 + camera * 16, dtype=np.uint8)
    for bit in range(16):
        image[0:8, bit * 5 : (bit + 1) * 5] = 255 if sample & (1 << bit) else 0
    # A visible fine bank and complementary coarse emitters. This image generator
    # is not the empirical optical decoder and does not grant join support.
    if beacon:
        image[20:28, (sample % 12) * 5 : (sample % 12 + 1) * 5] = 255
        bit = ((sample * 17 + 3) ^ (sample >> 2)) & 1
        image[36:44, 60:65] = 255 if bit else 0
        image[36:44, 70:75] = 0 if bit else 255
    return image


def barcode(image):
    return sum((int(image[3, bit * 5 + 2].mean()) > 128) << bit for bit in range(16))


def render_chapters(root, camera=0, *, case="contiguous", beacon=True, codec="ffv1"):
    sources, render_ids, hashes = [], [], []
    for chapter in range(2):
        ids = list(range(chapter * 12, (chapter + 1) * 12))
        if case == "drop_left" and chapter == 0:
            ids.pop()
        if case == "drop_right" and chapter == 1:
            ids.pop(0)
        if case == "overlap" and chapter == 1:
            ids = list(range(11, 23))
        path = root / f"camera{camera}-chapter{chapter}-{case}-{codec}.mkv"
        with av.open(str(path), "w") as container:
            stream = container.add_stream(codec, rate=25)
            stream.width, stream.height = 80, 48
            stream.pix_fmt = "bgr0" if codec == "ffv1" else "yuv420p"
            stream.time_base = Fraction(1, 1000)
            if codec != "ffv1":
                stream.codec_context.gop_size = 10
                stream.codec_context.max_b_frames = 2
            elapsed = 0 if case == "reset_pts" else chapter * 480
            for sample in ids:
                image = pixels(sample, camera, beacon)
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                if case == "reset_pts":
                    elapsed = (sample - chapter * 12) * 40
                elif case == "vfr":
                    elapsed = sum((20, 40, 60)[n % 3] for n in range(sample))
                elif case == "cadence_change" and chapter == 1:
                    elapsed = 480 + (sample - 12) * 20
                else:
                    elapsed = sample * 40
                frame.pts = elapsed
                frame.time_base = Fraction(1, 1000)
                for packet in stream.encode(frame):
                    container.mux(packet)
                render_ids.append(sample)
                hashes.append(hashlib.sha256(image.tobytes()).hexdigest())
            for packet in stream.encode():
                container.mux(packet)
        sources.append((f"camera{camera}-chapter{chapter}", path))
    return ChapterMedia(tuple(sources), tuple(render_ids), tuple(hashes))
