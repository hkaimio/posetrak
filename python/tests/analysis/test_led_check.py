# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Where a beacon's LEDs are seen, against its survey, when its code cannot be read; on rendered pictures."""

from fractions import Fraction
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from posetrak.analysis import quick_wand
from posetrak.sync.wand_qualification import _displaced_banks

pytest.importorskip("sync_device.wand_quick")

WIDTH, HEIGHT, FPS, SECONDS = 960, 540, 60, 48
K = [[900.0, 0, 480], [0, 900.0, 270], [0, 0, 1]]
TAG, PITCH = 0.14, 0.033
OPTIONS = dict(quick=True)


def target():
    h = TAG / 2
    leds = np.c_[(np.arange(14) - 6.5) * PITCH, np.full(14, -0.12), np.zeros(14)]
    return dict(schema="sync-device.wand-target.v1", id="rendered", dictionary="DICT_4X4_1000",
                waveform="ring12-prbs17-32ms", static=True, provenance="rendered",
                markers=[dict(id=58, corners=[[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])],
                banks=[dict(id=1, marker_id=58, points=leds.tolist())])


def levels(t):
    """Brightness of the 14 LEDs of the timing pattern at *t*."""
    from sync_device.row_clock import response
    from sync_device.sequence import PERIOD, bits

    device = t * 1000 + 4123.0
    ring = response(np.array([[device]]), np.zeros((1, 12)), 5, 0, 0.6)[0]
    bit = int(bits()[int(np.floor(device / 32)) % PERIOD])
    return np.r_[ring * 0.92, bit * 0.35, (1 - bit) * 0.35]


class Beacon:
    """A camera's view of the beacon, read like a ``QuickFrames``; *moved* gives each LED's shift in pitches."""

    jumps = True

    def __init__(self, moved=0.0, across=0.0, distance=1.3, pattern=levels, blur=0.0):
        self.moved, self.across, self.pattern, self.blur = np.broadcast_to(moved, 14), across, pattern, blur
        self.scale = K[0][0] / distance

    def bgr(self, t):
        centre = np.array([480.0, 230.0])
        side = int(round(TAG * self.scale / 6)) * 6
        image = np.full((HEIGHT, WIDTH, 3), 30, np.uint8)
        tag = cv2.aruco.generateImageMarker(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000), 58, side)
        x, y = (centre - side / 2).astype(int)
        border = side // 6
        image[y - border:y + side + border, x - border:x + side + border] = 255
        image[y:y + side, x:x + side] = tag[:, :, None]
        corner = np.array([x, y]) + (side - 1) / 2
        scale = side / TAG
        for i, level in enumerate(self.pattern(t)):
            at = corner + [(i + self.moved[i] - 6.5) * PITCH * scale, (0.12 + self.across * PITCH) * scale]
            value = int(30 + 225 * min(1.0, level * 1.1))
            cv2.circle(image, tuple(int(round(v * 16)) for v in at), int(16 * max(1.5, 0.22 * PITCH * scale)),
                       (value,) * 3, -1, cv2.LINE_AA, 4)
        return cv2.GaussianBlur(image, (0, 0), self.blur) if self.blur else image

    def _frame(self, r):
        from sync_device.analysis_contract import FrameInput

        image = self.bgr(float(r.pts * r.time_base))

        def bgr(region=None):
            if region is None:
                return image
            x, y, w, h = region
            return image[y:y + h, x:x + w]

        return FrameInput(r, SimpleNamespace(bgr=bgr))

    def references(self):
        from sync_device.analysis_contract import FrameReference

        return [FrameReference("v", n, n, Fraction(1, FPS), WIDTH, HEIGHT, "bgr24") for n in range(SECONDS * FPS)]

    def pictures(self, video, references, times_s):
        # Off the pattern's own period, as key pictures are.
        return (self._frame(references[min(len(references) - 1, int(t * FPS) + 7 * i % 11)])
                for i, t in enumerate(times_s))

    def frames(self, video, references, ordinals):
        return (self._frame(references[n]) for n in ordinals)


VIDEO = dict(video_id="v", camera_id="c", source_sha256="a" * 64, camera_model=dict(
    id="c", coordinates="native-distorted-pixels", K=K, distortion=[0.0] * 5, width=WIDTH, height=HEIGHT,
    readout_ms=0.0))


def check(beacon):
    return quick_wand.led_check(beacon, VIDEO, target(), OPTIONS).get("1")


@pytest.mark.parametrize("moved,shift", [(1.0, 1), (-1.0, -1), (2.0, 2)])
def test_a_strip_moved_by_whole_leds_shows_its_code_beside_its_place(moved, shift):
    found = check(Beacon(moved))
    assert found["displaced"] and found["shift"] == shift


@pytest.mark.parametrize("beacon", [Beacon(0.5), Beacon(-0.45), Beacon(across=0.7),
                                    Beacon(np.linspace(0.0, 1.2, 14)), Beacon(np.linspace(1.2, 0.0, 14))],
                         ids=["half", "half back", "sideways", "far end bent", "near end bent"])
def test_a_strip_moved_by_a_part_of_an_led_or_bent_shows_its_lights_beside_their_places(beacon):
    found = check(beacon)
    assert found["displaced"] and found["lights"] >= 12


@pytest.mark.parametrize("beacon", [
    Beacon(), Beacon(0.15), Beacon(pattern=lambda t: np.zeros(14)), Beacon(pattern=lambda t: np.ones(14)),
    Beacon(pattern=lambda t: (np.arange(14) + int(t * 3)) % 3 == 0), Beacon(distance=6.0),
    Beacon(blur=6.0), Beacon(1.0, blur=6.0)],
    ids=["in place", "within tolerance", "off", "all on", "another pattern", "too far", "blurred",
         "blurred and moved"])
def test_a_beacon_that_shows_no_displaced_leds_is_not_said_to_have_moved(beacon):
    found = check(beacon)
    assert found is None or not found["displaced"]


def _video(contributors=(), **checks):
    clock = dict(contributors=[dict(bank=b) for b in contributors]) if contributors else None
    return dict(domains=[dict(clock=clock)], led_check={k[1:]: dict(displaced=d, shift=s) for k, (d, s) in checks.items()})


def test_a_bank_has_moved_only_if_no_camera_reads_it_or_sees_it_in_place():
    moved, unclear, in_place = (True, 1), (False, None), (False, 0)
    assert _displaced_banks([_video(b1=moved), _video(b1=moved)]) == {"1"}
    assert _displaced_banks([_video(b1=moved), _video(b1=unclear), _video()]) == {"1"}
    assert _displaced_banks([_video(b1=moved), _video(b1=in_place)]) == set()  # one camera's lens or pose
    assert _displaced_banks([_video(b1=moved), _video([1])]) == set()
    assert _displaced_banks([_video(b1=moved), _video([2])]) == {"1"}  # the beacon's other face
    assert _displaced_banks([_video(b1=unclear), _video()]) == set()


@pytest.mark.parametrize("moved,read", [(1.0, False), (0.0, True)])
def test_the_quick_analysis_does_not_read_a_moved_strip(moved, read):
    from sync_device.wand_decode import FileMarkers

    from posetrak.analysis.quick_wand import analyze_quick_wand_video

    result = analyze_quick_wand_video(VIDEO, target(), Beacon(moved), FileMarkers("DICT_4X4_1000"),
                                      options=OPTIONS).result
    assert (result["status"] == "fine_decoded") is read


@pytest.mark.parametrize("error,distance,read", [(0.30, 1.3, True), (-0.30, 2.2, True), (0.5, 1.3, False)])
def test_a_survey_with_a_wrong_strip_end_times_right_or_not_at_all(error, distance, read):
    from sync_device.wand_decode import FileMarkers

    from posetrak.analysis.quick_wand import analyze_quick_wand_video

    document = target()
    for i, point in enumerate(document["banks"][0]["points"]):
        point[0] += error * PITCH * (i / 13) ** 2
    result = analyze_quick_wand_video(VIDEO, document, Beacon(distance=distance), FileMarkers("DICT_4X4_1000"),
                                      options=OPTIONS).result
    assert (result["status"] == "fine_decoded") is read
    if read:
        clock = result["domains"][0]["clock"]
        assert clock["offset_s"] + clock["rate"] * 24.0 == pytest.approx(24.0 + 4.123, abs=5e-5)
