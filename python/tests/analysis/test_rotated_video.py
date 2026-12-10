# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Recordings that state a rotation: one upright picture for every reader, refusals by name.

The rotation is written the way phones and cameras write it, as the display matrix of the MP4
track header.
"""
from fractions import Fraction
from pathlib import Path
import sqlite3
import struct

import av
import cv2
import numpy as np
import pytest

from posetrak.analysis.native_source import NativeSource, ledger_of, source_hash
from posetrak.analysis.native_video import (
    UnsupportedOrientation,
    VideoFrames,
    VideoView,
    check_calibration_orientation,
    file_view,
    rotate,
)
from posetrak.analysis.video_index import build_index
from posetrak.db.db import add_capture_video, check_video_calibration_orientation, create_session
from posetrak.detection.frame_source import iter_frames, iter_frames_at
from posetrak.detection.proxy_cache import open_video

WIDTH, HEIGHT, FRAMES = 96, 64, 8
ONE = 1 << 16
# (a, b, c, d) of the display matrix
MATRICES = {0: (ONE, 0, 0, ONE), 90: (0, ONE, -ONE, 0), 180: (-ONE, 0, 0, -ONE),
            270: (0, -ONE, ONE, 0)}
HALF_TURN = round(ONE * 0.5 ** 0.5)
REFUSED = {
    "horizontal flip": ((-ONE, 0, 0, ONE), "mirrored"),
    "vertical flip": ((ONE, 0, 0, -ONE), "mirrored"),
    "transpose": ((0, ONE, ONE, 0), "mirrored"),
    "45 degrees": ((HALF_TURN, HALF_TURN, -HALF_TURN, HALF_TURN), "rotation of 45 degrees"),
    "scaled": ((2 * ONE, 0, 0, ONE), "scaled or skewed"),
}


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    path = tmp_path_factory.mktemp("rotated") / "plain.mp4"
    noise = np.random.default_rng(1).integers(0, 255, (HEIGHT // 8, WIDTH // 8, 3), np.uint8)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=30, options={"g": "4"})
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        for i in range(FRAMES):
            image = np.roll(noise.repeat(8, 0).repeat(8, 1), 3 * i, 1)
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="bgr24")
            frame.pts, frame.time_base = i, Fraction(1, 30)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


def retag(source, target, abcd):
    """A stream copy of *source* whose video track header states the display matrix *abcd*."""
    data = bytearray(Path(source).read_bytes())
    box = data.index(b"tkhd")
    assert data[box + 4] == 0  # the version with 32-bit times
    a, b, c, d = abcd
    data[box + 44:box + 80] = struct.pack(">9i", a, b, 0, c, d, 0, 0, 0, 1 << 30)
    Path(target).write_bytes(data)
    return str(target)


def native(path):
    source = VideoFrames(path, "video")
    return source, [(f.reference, f.image.bgr()) for f in source]


def opencv(path):
    capture = cv2.VideoCapture(str(path))
    images = []
    while (read := capture.read())[0]:
        images.append(read[1])
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    capture.release()
    return size, images


@pytest.mark.parametrize("degrees", [0, 90, 180, 270])
def test_every_reader_gives_the_same_upright_picture(plain, tmp_path, degrees):
    path = retag(plain, tmp_path / "video.mp4", MATRICES[degrees])
    expected = [rotate(image, degrees) for _, image in native(str(plain))[1]]
    height, width = expected[0].shape[:2]
    assert (width, height) == ((HEIGHT, WIDTH) if degrees in (90, 270) else (WIDTH, HEIGHT))

    source, frames = native(path)
    assert source.rotation == degrees
    assert {(r.width, r.height) for r, _ in frames} == {(width, height)}
    size, from_opencv = opencv(path)
    assert size == (width, height)
    container, stream, rotation = open_video(path)
    with container:
        from_proxy = [rotate(f.to_ndarray(format="bgr24"), rotation) for f in container.decode(stream)]
    for images in ([image for _, image in frames], from_opencv, from_proxy,
                   [image for _, image in iter_frames(path, 0, FRAMES)],
                   [image for _, image in iter_frames_at(path, range(FRAMES))]):
        assert len(images) == FRAMES
        for image, wanted in zip(images, expected):
            np.testing.assert_array_equal(image, wanted)
    assert file_view(path) == VideoView(degrees, width, height)


@pytest.mark.parametrize("degrees", [90, 180, 270])
@pytest.mark.parametrize("region", [(0, 0, 32, 16), (10, 6, 20, 30), (7, 3, 21, 11)])
def test_region_is_a_slice_of_the_upright_picture(plain, tmp_path, degrees, region):
    path = retag(plain, tmp_path / "video.mp4", MATRICES[degrees])
    x, y, w, h = region
    for frame in VideoFrames(path, "video"):
        crop = frame.image.bgr(region)
        np.testing.assert_array_equal(crop, frame.image.bgr()[y:y + h, x:x + w])


@pytest.mark.parametrize("degrees", [0, 90, 180, 270])
def test_index_and_ledger_name_the_picture_view(plain, tmp_path, degrees):
    path = retag(plain, tmp_path / "video.mp4", MATRICES[degrees])
    transform = "native-v1" if not degrees else f"native-rot{degrees}-v1"
    index = NativeSource(path, "video").scan()
    assert (index.view.transform_id, index.ledger.transform_id) == (transform, transform)
    assert (index.view.width, index.view.height) == (file_view(path).width, file_view(path).height)
    assert index.ledger.id == ledger_of(index.ledger.source_sha256, index.identities, transform).id
    stored = build_index(path).index
    assert (stored.transform_id, stored.width, stored.height) == (
        transform, index.view.width, index.view.height)
    assert stored.ledger_id == index.ledger.id
    if degrees:  # the same frames in the unrotated view are another ledger
        assert ledger_of(index.ledger.source_sha256, index.identities).id != index.ledger.id


@pytest.mark.parametrize("name", REFUSED)
def test_other_orientations_are_refused_by_name(plain, tmp_path, name):
    matrix, reason = REFUSED[name]
    path = retag(plain, tmp_path / "video.mp4", matrix)
    for read in (lambda: native(path), lambda: next(iter_frames(path, 0, 1)),
                 lambda: open_video(path), lambda: file_view(path),
                 lambda: add_capture_video(sqlite3.connect(":memory:"), "c", "i", path, 0, 1, 30)):
        with pytest.raises(UnsupportedOrientation, match=reason):
            read()


def remux(source, target, rotate_tag=None):
    with av.open(str(source)) as incoming, av.open(str(target), "w") as outgoing:
        stream = incoming.streams.video[0]
        copy = outgoing.add_stream_from_template(stream)
        if rotate_tag:
            copy.metadata["rotate"] = rotate_tag
        for packet in incoming.demux(stream):
            if packet.dts is not None:
                packet.stream = copy
                outgoing.mux(packet)
    return str(target)


@pytest.mark.parametrize("container", ["mkv", "nut"])
def test_rotation_stated_outside_mp4_is_refused(plain, tmp_path, container):
    assert file_view(remux(plain, tmp_path / f"plain.{container}")).rotation == 0
    tagged = remux(plain, tmp_path / f"tagged.{container}", rotate_tag="90")
    with pytest.raises(UnsupportedOrientation, match="only MP4/MOV"):
        file_view(tagged)
    with pytest.raises(UnsupportedOrientation, match="only MP4/MOV"):
        native(tagged)


def test_calibration_of_exchanged_size_is_refused(plain, tmp_path):
    path = retag(plain, tmp_path / "video.mp4", MATRICES[90])
    with pytest.raises(UnsupportedOrientation, match=f"calibration is for a {WIDTH}x{HEIGHT}"):
        check_calibration_orientation(path, (WIDTH, HEIGHT))
    assert "rotated 90 degrees" in check_calibration_orientation(path, (HEIGHT, WIDTH))
    assert "rotated 90 degrees" in check_calibration_orientation(path, (None, None))
    with pytest.raises(UnsupportedOrientation, match="camera mode is for"):
        check_calibration_orientation(plain, (HEIGHT, WIDTH), "camera mode")
    assert check_calibration_orientation(plain, (WIDTH, HEIGHT)) is None
    assert check_calibration_orientation(plain, (0, 0)) is None
    assert check_calibration_orientation(tmp_path / "missing.mp4", (HEIGHT, WIDTH)) is None


@pytest.mark.parametrize("degrees", [0, 90, 270])
def test_review_reader_reads_the_upright_picture(plain, tmp_path, degrees):
    from app.setup.review_frame_reader import ReviewDecoder

    path = retag(plain, tmp_path / "video.mp4", MATRICES[degrees])
    index = NativeSource(path, "video").scan()
    reader = ReviewDecoder(path, index.ledger)
    expected = [image for _, image in native(path)[1]]
    np.testing.assert_array_equal(reader.read(5), expected[5])
    assert reader.frame_size == (index.view.width, index.view.height)
    reader.max_width = reader.frame_size[0] // 2
    assert reader.read(2).shape[:2] == (index.view.height // 2, index.view.width // 2)
    reader.close()


@pytest.mark.parametrize("degrees", [0, 90, 180, 270])
def test_wand_request_states_the_rotation_the_decoders_find(plain, tmp_path, degrees):
    pytest.importorskip("sync_device.wand_decode")
    from sync_device.video import frame_rotation as standalone_rotation
    from sync_device.wand_decode import FileFrames
    from sync_device.wand_models import CameraModel, VideoSpec

    from posetrak.analysis.reusable_wand import NativeWandFrames
    from posetrak.analysis.wand_demonstrator import capture_inputs
    from posetrak.db.wand_analysis import WandVideo

    path = retag(plain, tmp_path / "video.mp4", MATRICES[degrees])
    view = file_view(path)
    model = dict(id="c", width=view.width, height=view.height, coordinates="native-distorted-pixels",
                 K=[[50, 0, view.width / 2], [0, 50, view.height / 2], [0, 0, 1]],
                 distortion=[0] * 5)
    video = WandVideo("video", "camera", path, 0, FRAMES - 1, 30.0, "a" * 64, None, "mode",
                      dict(width=view.width, height=view.height, fps=30), model)
    row = capture_inputs("capture", [video], {}, {})[0]["videos"][0]
    assert row.get("image_rotation_deg", 0) == degrees
    assert ("image_rotation_deg" in row) == bool(degrees)

    spec = VideoSpec("video", "camera", "a" * 64, CameraModel.from_dict(model),
                     image_rotation_deg=degrees)
    expected = [image for _, image in native(path)[1]]
    for frames in (NativeWandFrames({"video": path}), FileFrames({"video": path})):
        for packet, wanted in zip(frames(spec), expected, strict=True):
            assert (packet.reference.width, packet.reference.height) == (view.width, view.height)
            np.testing.assert_array_equal(packet.image.bgr(), wanted)
            np.testing.assert_array_equal(packet.image.bgr((2, 4, 20, 10)), wanted[4:14, 2:22])
    wrong = VideoSpec("video", "camera", "a" * 64, spec.camera,
                      image_rotation_deg=(degrees + 90) % 360)
    for frames in (NativeWandFrames({"video": path}), FileFrames({"video": path})):
        with pytest.raises(ValueError, match="rotation"):
            next(iter(frames(wrong)))
    with av.open(path) as container:
        stream = container.streams.video[0]
        assert standalone_rotation(container, stream, next(container.decode(stream)), path) == degrees


@pytest.mark.parametrize("name", REFUSED)
def test_standalone_decoder_refuses_the_same_orientations(plain, tmp_path, name):
    video = pytest.importorskip("sync_device.video")
    matrix, reason = REFUSED[name]
    with pytest.raises(ValueError, match=reason):
        video.file_rotation(retag(plain, tmp_path / "video.mp4", matrix))


@pytest.mark.parametrize("degrees", [90, 180, 270])
def test_sensor_row_does_not_depend_on_how_the_picture_is_turned(degrees):
    models = pytest.importorskip("sync_device.wand_models")
    width, height = 40, 20  # stored picture
    stored = np.array([[0.0, 0.0], [7.0, 3.0], [39.0, 19.0]])
    x, y = stored[:, 0], stored[:, 1]
    turned = {90: (height - 1 - y, x), 180: (width - 1 - x, height - 1 - y),
              270: (y, width - 1 - x)}[degrees]
    size = (height, width) if degrees != 180 else (width, height)

    def spec(w, h, rotation):
        camera = models.CameraModel("c", w, h, ((1, 0, 0), (0, 1, 0), (0, 0, 1)), (0,) * 5)
        return models.VideoSpec("v", "camera", "a" * 64, camera, image_rotation_deg=rotation)

    upright = spec(*size, degrees)
    assert upright.sensor_height == height
    np.testing.assert_allclose(upright.sensor_rows(np.stack(turned, -1)),
                               spec(width, height, 0).sensor_rows(stored))


@pytest.mark.parametrize("degrees", [0, 90])
def test_wand_capture_analysis_records_the_view_of_each_video(plain, tmp_path, degrees):
    pytest.importorskip("sync_device.wand_decoder")
    from posetrak.analysis.wand_capture import analyze_reusable_wand_capture
    from posetrak.analysis.wand_demonstrator import capture_inputs
    from posetrak.db.wand_analysis import WandVideo, _require_file_view

    videos = []
    for i in range(3):
        path = retag(plain, tmp_path / f"camera{i}.mp4", MATRICES[degrees])
        view = file_view(path)
        model = dict(id="c", width=view.width, height=view.height,
                     coordinates="native-distorted-pixels",
                     K=[[80, 0, view.width / 2], [0, 80, view.height / 2], [0, 0, 1]],
                     distortion=[0] * 5, provenance="fixture", readout_ms=None)
        videos.append(WandVideo(
            f"v{i}", f"c{i}", path, 0, FRAMES - 1, 30.0, source_hash(path), None, "mode",
            dict(width=view.width, height=view.height, fps=30), model))
    target = dict(
        schema="sync-device.wand-target.v1", id="fixture", dictionary="DICT_4X4_1000",
        waveform="ring12-prbs17-32ms", provenance="fixture",
        markers=[dict(id=51, corners=[[-.07, .07, 0], [.07, .07, 0], [.07, -.07, 0], [-.07, -.07, 0]])],
        banks=[dict(id=1, marker_id=51, points=[[i * .01, -.1, 0] for i in range(14)])])
    request, sources = capture_inputs("capture", videos, target, {})
    candidate = analyze_reusable_wand_capture(
        request, sources=sources, output=tmp_path / "analysis", capture_id="capture", workers=1)

    transform = "native-rot90-v1" if degrees else "native-v1"
    session = sqlite3.connect(":memory:")
    session.execute("CREATE TABLE capture_videos (id TEXT, file_path TEXT)")
    for video in videos:
        ledger = candidate["time_map"]["videos"][video.video_id]["ledger"]
        assert ledger["transform_id"] == transform
        session.execute("INSERT INTO capture_videos VALUES (?,?)", (video.video_id, video.path))
        _require_file_view(session, video.video_id, transform)
    other = "native-v1" if degrees else "native-rot90-v1"
    with pytest.raises(ValueError, match="analyze the video again"):
        _require_file_view(session, "v0", other)


UPRIGHT, STORED = (HEIGHT, WIDTH), (WIDTH, HEIGHT)  # of a video turned a quarter


@pytest.mark.parametrize("mode, calibration, refused_by", [
    (STORED, UPRIGHT, None),  # the calibration's own size decides
    (UPRIGHT, STORED, "calibration"),
    (STORED, (None, None), "camera mode"),  # no calibration size: the mode's decides
    (UPRIGHT, (None, None), None),
    (STORED, None, "camera mode"),  # no calibration
])
def test_session_calibration_size_decides_over_the_camera_mode(
        plain, tmp_path, mode, calibration, refused_by):
    path = retag(plain, tmp_path / "video.mp4", MATRICES[270])
    session = create_session(tmp_path / "session.db")
    session.execute("PRAGMA foreign_keys = OFF")  # the video's owners play no part
    session.execute(
        "INSERT INTO camera_modes (id,camera_model_id,width_px,height_px,nominal_fps) "
        "VALUES ('mode','model',?,?,30)", mode)
    if calibration is not None:
        session.execute(
            "INSERT INTO intrinsics_calibrations (id,camera_mode_id,calibrated_at,fx,fy,cx,cy,"
            "image_width,image_height) VALUES ('cal','mode','2000-01-01',1,1,0,0,?,?)", calibration)
    session.execute(
        "INSERT INTO capture_videos (id,shot_id,camera_instance_id,file_path,first_video_frame,"
        "last_video_frame,actual_fps,camera_mode_id,intrinsics_calibration_id) "
        "VALUES ('v','c','i',?,0,1,30,'mode',?)", (path, None if calibration is None else "cal"))
    if refused_by is None:
        assert "rotated 270" in check_video_calibration_orientation(session, "v", path)
    else:
        with pytest.raises(UnsupportedOrientation, match=f"{refused_by} is for"):
            check_video_calibration_orientation(session, "v", path)


@pytest.mark.parametrize("mode, calibration, problem", [
    (UPRIGHT, UPRIGHT, None),
    (STORED, UPRIGHT, "camera mode is for"),  # the analysis takes the mode's size
    (UPRIGHT, STORED, "calibration is for"),
])
def test_wand_preflight_needs_both_sizes_upright(plain, tmp_path, mode, calibration, problem):
    from posetrak.analysis.wand_demonstrator import source_note, source_problems
    from posetrak.db.wand_analysis import WandVideo

    path = retag(plain, tmp_path / "video.mp4", MATRICES[90])
    model = dict(width=mode[0], height=mode[1])
    video = WandVideo("v", "c", path, 0, FRAMES - 1, 30.0, "a" * 64, None, "mode", model, model,
                      calibration)
    problems = source_problems(video)
    if problem is None:
        assert problems == [] and "rotated 90" in source_note(video)
    else:
        assert len(problems) == 1 and problem in problems[0] and source_note(video) is None


def test_reading_the_rotation_frees_each_picture_at_once(plain, tmp_path):
    """Decoded pictures are freed as the reader advances, not by the cyclic collector."""
    import gc

    path = retag(plain, tmp_path / "turned.mp4", MATRICES[90])
    gc.collect()
    gc.disable()
    try:
        for frame in VideoFrames(path, "video"):
            frame.image.bgr()
        waiting = sum(isinstance(o, av.VideoFrame) for o in gc.get_objects())
    finally:
        gc.enable()
    assert waiting < FRAMES // 2  # the codec keeps one or two
