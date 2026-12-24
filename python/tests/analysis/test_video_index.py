# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The video index on synthetic videos: proof, refusals, storage and staleness."""

import dataclasses
from fractions import Fraction
import json
import os
from types import SimpleNamespace

import av
from click.testing import CliRunner
import numpy as np
import pytest

from posetrak.analysis import video_index as service
from posetrak.analysis.decoder_configuration import DecoderConfiguration
from posetrak.analysis.native_source import NativeSource, packet_index, percent_reporter, scan_all
from posetrak.analysis.native_video import FrameIdentity, VideoFrames
from posetrak.analysis.video_index import IndexStatus, Refusal, VideoIndexRefused
from posetrak.cli.main import main
from posetrak.db import video_indexes as storage
from posetrak.db.db import create_session
from posetrak.db.video_indexes import EditList

FRAMES = 40


def write_video(path, *, codec="libx264", pts=range(FRAMES), size=(64, 48), options=None,
                codec_options=None):
    """B-frame H.264 by default; *pts* in units of 1/30 s."""
    if codec_options is None:
        codec_options = {"bf": "2", "g": "10"} if codec == "libx264" else {}
    with av.open(str(path), "w", options=options or {}) as container:
        stream = container.add_stream(codec, rate=30, options=codec_options)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 30)
        for i, stamp in enumerate(pts):
            image = np.zeros((size[1], size[0], 3), np.uint8)
            image[:, (i * 3) % size[0]:] = (i * 7) % 255
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base = stamp, Fraction(1, 30)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


@pytest.fixture(scope="module")
def good_video(tmp_path_factory):
    # Without an edit list the B-frame delay stays in the timestamps.
    return write_video(tmp_path_factory.mktemp("video") / "good.mp4",
                       options={"use_editlist": "0", "movflags": "faststart"})


def copy(source, target):
    target.write_bytes(source.read_bytes())
    return target


def refusal(path, **kwargs):
    with pytest.raises(VideoIndexRefused) as caught:
        service.build_index(path, **kwargs)
    return caught.value.reason


def session_with(tmp_path, *paths, sha256=None):
    conn = create_session(tmp_path / "session.db")
    conn.execute("PRAGMA foreign_keys = OFF")  # the video's owners play no part
    for i, path in enumerate(paths):
        conn.execute(
            "INSERT INTO capture_videos (id,shot_id,camera_instance_id,file_path,"
            "first_video_frame,last_video_frame,actual_fps,sha256) VALUES (?,?,?,?,0,?,30,?)",
            (f"video{i}", "capture", "camera", str(path), FRAMES - 1, sha256))
    conn.commit()
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def repeat_times(path, out, pts):
    """Rewrite the packet times; the encoder itself refuses a repeated one."""
    with av.open(str(path)) as source, av.open(str(out), "w") as target:
        stream = target.add_stream_from_template(source.streams.video[0])
        for stamp, packet in zip(pts, (p for p in source.demux(video=0) if p.size)):
            packet.time_base = Fraction(1, 30)
            packet.pts = packet.dts = stamp
            packet.stream = stream
            target.mux(packet)


def test_index_equals_the_native_ledger_in_presentation_order(good_video):
    result = service.build_index(good_video)
    native = NativeSource(good_video, "v", decoder_config=DecoderConfiguration.for_machine()).scan()
    index = result.index
    assert index.ledger_id == native.ledger.id and index.sha256 == native.ledger.source_sha256
    assert [(f.ordinal, f.pts, str(f.time_base)) for f in index.frames] == [
        (f.ordinal, f.pts, f.time_base) for f in native.ledger.frames]
    assert len(index.frames) == FRAMES and index.frames[0].is_keyframe
    assert index.edit_list == EditList.ABSENT
    assert result.keyframe_disagreements == 0
    offsets = [f.packet_offset for f in index.frames]
    assert None not in offsets and offsets != sorted(offsets)  # coding order differs


@pytest.mark.parametrize("name, kwargs, edits", [
    # the muxer removes the B-frame delay by an edit
    ("composition.mp4", {}, 1),
    # a late start becomes an empty edit followed by the identity
    ("delayed.mp4", {"pts": range(15, 15 + FRAMES), "codec_options": {"bf": "0"}}, 2),
])
def test_edit_list_that_keeps_every_frame_is_admitted_and_flagged(tmp_path, name, kwargs, edits):
    path = write_video(tmp_path / name, **kwargs)
    assert len(service.video_edits(path)[0]) == edits
    index = service.build_index(path).index
    assert index.edit_list == EditList.NON_IDENTITY and len(index.frames) == FRAMES
    native = NativeSource(path, "v", decoder_config=DecoderConfiguration.for_machine()).scan()
    assert index.ledger_id == native.ledger.id


def test_edit_list_that_hides_frames_is_refused(tmp_path):
    path = write_video(tmp_path / "trimmed.mp4", codec_options={"bf": "0", "g": "40"},
                       options={"movflags": "faststart"}, pts=range(FRAMES))
    data = bytearray(path.read_bytes())
    at = data.index(b"elst")
    # version 0 entry: type, version/flags, count, duration, then the media time
    media_time = at + 16
    assert int.from_bytes(data[media_time:media_time + 4], "big") == 0
    ticks = int.from_bytes(data[data.index(b"mdhd") + 16:data.index(b"mdhd") + 20], "big")
    data[media_time:media_time + 4] = (ticks // 3).to_bytes(4, "big")  # start 10 frames in
    path.write_bytes(data)
    assert refusal(path) == Refusal.INCOMPLETE  # the demuxer leaves the hidden samples out


def test_packet_without_a_decoded_frame_is_a_mismatch():
    base = Fraction(1, 30)
    rows = [FrameIdentity("v", i, i + 1, base, 64, 48) for i in range(3)]
    packets = [(i, base, i == 0, i, i == 0, False) for i in range(4)]  # first one is preroll
    with pytest.raises(VideoIndexRefused) as caught:
        service._prove(rows, [True, False, False], packets, 4)
    assert caught.value.reason == Refusal.PACKET_MISMATCH
    assert "1 marked discard" in caught.value.detail


def test_duplicate_pts_is_refused(tmp_path):
    pts = [*range(10), 9, *range(10, 20)]
    path = write_video(tmp_path / "duplicate.mkv", codec="ffv1", pts=range(len(pts)))
    out = tmp_path / "repeated.mkv"
    repeat_times(path, out, pts)
    assert refusal(out) == Refusal.DUPLICATE_PTS


@pytest.mark.parametrize("size, reason", [((64, 48), Refusal.PTS_RESET),
                                          ((96, 64), Refusal.CHANGED_DIMENSIONS)])
def test_concatenated_streams_are_refused(tmp_path, size, reason):
    first = write_video(tmp_path / "a.ts", codec_options={"bf": "0"})
    second = write_video(tmp_path / "b.ts", size=size, codec_options={"bf": "0"})
    joined = tmp_path / "joined.ts"
    joined.write_bytes(first.read_bytes() + second.read_bytes())
    assert refusal(joined) == reason


def test_truncated_file_is_refused(good_video, tmp_path):
    data = good_video.read_bytes()
    path = tmp_path / "short.mp4"
    path.write_bytes(data[:len(data) * 2 // 3])
    assert refusal(path) == Refusal.INCOMPLETE


def test_unreadable_missing_and_wrong_files_are_refused(good_video, tmp_path):
    junk = tmp_path / "junk.mkv"
    junk.write_bytes(b"not a video" * 100)
    assert refusal(junk) == Refusal.UNREADABLE
    assert refusal(tmp_path / "absent.mp4") == Refusal.MISSING_FILE
    assert refusal(good_video, expected_sha256="0" * 64) == Refusal.HASH_MISMATCH


def test_cancel_and_change_during_indexing(good_video, tmp_path):
    path = copy(good_video, tmp_path / "v.mp4")
    seen = []
    with pytest.raises(InterruptedError):
        service.build_index(path, cancelled=lambda: len(seen) > 5,
                            progress=lambda phase, done, total: seen.append(done))

    def touch(phase, done, total):
        if done == 1:
            os.utime(path, ns=(0, 0))

    assert refusal(path, progress=touch) == Refusal.SOURCE_CHANGED


def test_stored_index_and_staleness(good_video, tmp_path):
    path = copy(good_video, tmp_path / "v.mp4")
    conn = session_with(tmp_path, path)
    assert service.verified_index(conn, "video0").status == IndexStatus.ABSENT
    built = service.build_index(path)
    index_id = storage.store_index(conn, "video0", built.index, built.file)
    assert storage.store_index(conn, "video0", built.index, built.file) == index_id
    found = service.verified_index(conn, "video0", evidence=True)
    assert found.status == IndexStatus.VERIFIED and found.stored.index == built.index
    assert service.check_parity(conn, found.stored).matches

    # Same size and time, other bytes: this computer has hashed that state, so
    # only a full check, or a computer that has not, sees it.
    stat = path.stat()
    data = bytearray(path.read_bytes())
    data[-20] ^= 1
    path.write_bytes(data)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert service.verified_index(conn, "video0").status == IndexStatus.VERIFIED
    assert service.verified_index(conn, "video0", evidence=True).status == IndexStatus.VERIFIED
    stale = service.verified_index(conn, "video0", evidence=True, full=True)
    assert stale.status == IndexStatus.STALE and stale.stored is None
    assert "content differs" in stale.reason

    os.utime(path, ns=(0, 0))
    assert "modification time" in service.verified_index(conn, "video0").reason
    path.unlink()
    assert "cannot be read" in service.verified_index(conn, "video0").reason
    conn.execute("UPDATE capture_videos SET file_path=?", (str(good_video),))
    assert "path differs" in service.verified_index(conn, "video0").reason
    with pytest.raises(ValueError, match="changed while"):
        storage.store_index(conn, "video0", built.index, built.file)


def test_parity_reports_differences_from_a_time_map_ledger(good_video, tmp_path):
    conn = session_with(tmp_path, good_video)
    built = service.build_index(good_video)
    storage.store_index(conn, "video0", built.index, built.file)
    native = NativeSource(good_video, "v", decoder_config=DecoderConfiguration.for_machine()).scan()
    document = native.ledger.to_dict()
    document["frames"][4]["pts"] += 1
    conn.execute("INSERT INTO sync_frame_ledgers VALUES ('other',?,?)",
                 (built.index.sha256, json.dumps(document)))
    report = service.check_parity(conn, storage.load_index(conn, "video0"))
    assert not report.matches and report.first_mismatch is None
    assert [(l.mismatches, l.same_id) for l in report.ledgers] == [(1, False)]


def test_a_stored_location_is_hashed_on_a_computer_that_has_not_read_the_file(
        good_video, tmp_path, monkeypatch):
    """A session can carry a location whose path and file state match here."""
    path = copy(good_video, tmp_path / "v.mp4")
    conn = session_with(tmp_path, path)
    built = service.build_index(path)
    storage.store_index(conn, "video0", built.index, built.file)
    stat = path.stat()
    data = bytearray(path.read_bytes())
    data[-20] ^= 1
    path.write_bytes(data)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    monkeypatch.setattr("posetrak.db.video_hashes.platform.node", lambda: "another-computer")
    stale = service.verified_index(conn, "video0", evidence=True)
    assert stale.status == IndexStatus.STALE and "content differs" in stale.reason


def test_cli_builds_checks_and_refuses_a_changed_copy(good_video, tmp_path):
    path = copy(good_video, tmp_path / "v.mp4")
    sha256 = service.source_hash(path)
    session_with(tmp_path, path, sha256=sha256).close()

    def run(*args):
        return CliRunner().invoke(
            main, ["--session", str(tmp_path / "session.db"), "video", "index", *args])

    result = run("video0", "--check")
    assert result.exit_code == 1 and "absent" in result.output
    result = run("video0")
    assert result.exit_code == 0 and f"indexed {FRAMES} frames" in result.output
    result = run("video0", "--check")
    assert result.exit_code == 0 and f"match: stored {FRAMES}, decoded {FRAMES}" in result.output
    path.write_bytes(path.read_bytes() + bytes(8))
    result = run("video0", "--check")
    assert result.exit_code == 1 and "stale" in result.output
    result = run("video0")
    assert result.exit_code == 1 and "refused: hash_mismatch" in result.output
    assert run("nothing").exit_code == 1


def scan_with_provider(conn, path, **kwargs):
    said = []
    source = NativeSource(path, "video0", index_provider=service.SessionIndexProvider(conn), **kwargs)
    return source.scan(report=said.append), said


def forbid_decoding(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("decoded")

    monkeypatch.setattr("posetrak.analysis.native_source.VideoFrames", refuse)


@pytest.mark.parametrize("options", [{"use_editlist": "0"}, {}], ids=["b-frames", "edit-list"])
def test_scan_stores_the_index_and_then_returns_it_without_decoding(tmp_path, monkeypatch, options):
    path = write_video(tmp_path / "v.mp4", options=options)
    conn = session_with(tmp_path, path)
    full = NativeSource(path, "video0").scan()
    first, said = scan_with_provider(conn, path)
    assert first == full
    assert said[1:] == ["checking video", "frame list stored for next time"]
    assert storage.load_index(conn, "video0").index == service.build_index(path).index

    forbid_decoding(monkeypatch)
    second, said = scan_with_provider(conn, path)
    assert second == full and said[-1] == "using stored frame list"


def test_scan_of_a_changed_file_says_why_and_decodes_again(good_video, tmp_path, monkeypatch):
    path = copy(good_video, tmp_path / "v.mp4")
    conn = session_with(tmp_path, path)
    first, _ = scan_with_provider(conn, path)
    # Same size and time, other bytes: only a full check sees it.
    stat = path.stat()
    data = bytearray(path.read_bytes())
    data[-20] ^= 1
    path.write_bytes(data)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    monkeypatch.setenv("POSETRAK_FULL_HASH", "1")
    changed, said = scan_with_provider(conn, path)
    assert changed == NativeSource(path, "video0").scan() != first
    assert said[1] == ("stored frame list not used: file content differs from the indexed "
                       "content; checking video")
    assert said[-1] == "frame list stored for next time"


def test_scan_of_a_video_the_index_refuses_is_unchanged_and_says_why(tmp_path):
    pts = [*range(10), 9, *range(10, 20)]
    source = write_video(tmp_path / "duplicate.mkv", codec="ffv1", pts=range(len(pts)))
    path = tmp_path / "repeated.mkv"
    repeat_times(source, path, pts)
    conn = session_with(tmp_path, path)
    for _ in range(2):
        index, said = scan_with_provider(conn, path)
        assert index == NativeSource(path, "video0").scan()
        assert said[-1].startswith("frame list not stored: duplicate_pts")
        assert said[-1].endswith("; the video is checked again next run")
        assert storage.load_index(conn, "video0") is None


def test_scan_of_another_file_neither_uses_nor_replaces_the_index(good_video, tmp_path):
    conn = session_with(tmp_path, good_video)
    scan_with_provider(conn, good_video)
    stored = storage.load_index(conn, "video0")
    other = copy(good_video, tmp_path / "other.mp4")
    _, said = scan_with_provider(conn, other)
    assert "not the video's verified file" in said[1] and "not stored" in said[-1]
    assert storage.load_index(conn, "video0") == stored


def test_cancel_during_the_evidence_hash(good_video, tmp_path, monkeypatch):
    conn = session_with(tmp_path, good_video)
    scan_with_provider(conn, good_video)
    forbid_decoding(monkeypatch)
    with pytest.raises(InterruptedError):
        scan_with_provider(conn, good_video, cancelled=lambda: True)


def read(source, index, ordinals):
    return [(f.reference, f.image.bgr().copy()) for f in source.selected(index, ordinals)]


@pytest.mark.parametrize("codec", ["libx264", "libx265"])
@pytest.mark.parametrize("options", [{"use_editlist": "0"}, {}], ids=["b-frames", "edit-list"])
def test_selected_range_equals_a_read_from_the_start_without_decoding_it(
        tmp_path, monkeypatch, codec, options):
    # Open GOPs: frames shown before a key frame may be coded after it.
    params = ({"bf": "2", "g": "10"} if codec == "libx264"
              else {"x265-params": "keyint=10:min-keyint=10:open-gop=1:bframes=3:log-level=none"})
    path = write_video(tmp_path / "v.mp4", codec=codec, options=options, codec_options=params)
    source = NativeSource(path, "video0")
    index = source.scan()
    whole = read(source, index, range(FRAMES))
    for first in range(FRAMES):
        part = read(source, index, [first, FRAMES - 1])
        assert [r for r, _ in part] == [index.identities[first], index.identities[-1]][first == FRAMES - 1:]
        assert np.array_equal(part[0][1], whole[first][1])
        assert np.array_equal(part[-1][1], whole[-1][1])

    decoded = []
    original = VideoFrames.__iter__

    def counting(self):
        for frame in original(self):
            decoded.append(frame.reference.ordinal)
            yield frame

    monkeypatch.setattr(VideoFrames, "__iter__", counting)
    read(source, index, [35, 36])
    assert decoded[0] > 0 and decoded[-1] == 36


def test_a_missed_seek_reads_from_the_start(good_video, monkeypatch):
    source = NativeSource(good_video, "video0")
    index = source.scan()
    expected = read(source, index, [25])
    opened = av.open

    class Late:
        """A container whose every seek lands past the wanted frame."""

        def __init__(self, path):
            self.container = opened(path)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.container.close()

        def __getattr__(self, name):
            return getattr(self.container, name)

        def seek(self, offset, **kwargs):
            self.container.seek(index.identities[-5].pts, **kwargs)

    monkeypatch.setattr("posetrak.analysis.native_video.av",
                        SimpleNamespace(open=Late, FFmpegError=av.FFmpegError))
    got = read(source, index, [25])
    assert got[0][0] == expected[0][0] and np.array_equal(got[0][1], expected[0][1])


def test_scan_all_equals_one_scan_per_file_and_stores_each(good_video, tmp_path):
    paths = [good_video, write_video(tmp_path / "other.mp4", pts=range(0, 2 * FRAMES, 2))]
    conn = session_with(tmp_path, *paths)
    sources = [NativeSource(p, f"video{i}", index_provider=service.SessionIndexProvider(conn))
               for i, p in enumerate(paths)]
    said = []
    found = scan_all(sources, report=lambda source, text: said.append((source.video_id, text)))
    assert found == [NativeSource(p, f"video{i}").scan() for i, p in enumerate(paths)]
    for i in range(2):
        assert (f"video{i}", f"video {i + 1} of 2: frame list stored for next time") in said
        assert storage.load_index(conn, f"video{i}").index == service.build_index(paths[i]).index
    assert scan_all(sources) == found


def record_pass(path, *, stop=None):
    """What a reader that decodes *path* for another purpose records of its pass;
    the reader stops after *stop* frames, or reads it all."""
    recorder = service.PassRecorder()
    source = VideoFrames(path, "video0", on_packet=recorder.start())
    frames = iter(source)
    for n, frame in enumerate(frames):
        recorder.key(frame)
        if stop is not None and n + 1 >= stop:
            frames.close()
            break
    else:
        recorder.finish(source)
    return recorder


def recorded_and_published(conn, path, recorder, tmp_path, *, published_sha256=None, change=None):
    sha256 = service.source_hash(path)
    recording = service.SessionIndexProvider(conn).record("video0", path)
    saved = tmp_path / "pass.npz"
    assert recorder.save(saved, sha256)
    if change:
        with np.load(saved) as z:
            arrays = {k: z[k] for k in z.files}
        change(arrays)
        np.savez_compressed(saved, **arrays)
    return service.publish_pass(recording, saved, "video0", published_sha256 or sha256)


@pytest.mark.parametrize("options", [{"use_editlist": "0"}, {}], ids=["b-frames", "edit-list"])
def test_index_of_a_reader_pass_equals_the_one_the_index_decode_builds(tmp_path, options):
    path = write_video(tmp_path / "v.mp4", options=options)
    conn = session_with(tmp_path, path)
    recorder = record_pass(path)
    assert recorder.complete
    assert recorded_and_published(conn, path, recorder, tmp_path) == ""
    stored = service.verified_index(conn, "video0", evidence=True)
    assert stored.status == IndexStatus.VERIFIED
    assert stored.stored.index == service.build_index(path).index


def test_a_pass_that_ended_early_records_nothing_and_the_next_one_is_recorded(good_video):
    recorder = record_pass(good_video, stop=10)
    assert not recorder.complete and not recorder.save("unused.npz", "0" * 64)
    recorder.reset()
    assert recorder.start() is not None  # the next pass may be recorded
    recorder.reset()
    assert record_pass(good_video).complete
    full = service.PassRecorder()
    full.start()
    assert full.start() is None  # one recorded pass at a time


@pytest.mark.parametrize("change", [
    lambda a: a.update(packet_pts=a["packet_pts"][:-1], packet_time_base=a["packet_time_base"][:-1],
                       packet_flags=a["packet_flags"][:-1], packet_pos=a["packet_pos"][:-1]),
    lambda a: a.update(keys=a["keys"][:-1]),
    lambda a: a.update(row_pts=a["row_pts"] + 1),
], ids=["packet-missing", "key-flags-missing", "times-differ"])
def test_a_refused_pass_stores_nothing_and_the_scan_builds_the_index(
        good_video, tmp_path, change):
    path = copy(good_video, tmp_path / "v.mp4")
    conn = session_with(tmp_path, path)
    why = recorded_and_published(conn, path, record_pass(path), tmp_path, change=change)
    assert why
    assert service.verified_index(conn, "video0").status == IndexStatus.ABSENT
    built, said = scan_with_provider(conn, path)
    assert said[-1] == "frame list stored for next time"
    assert built == NativeSource(path, "video0").scan()
    assert service.verified_index(conn, "video0").status == IndexStatus.VERIFIED


def test_a_pass_of_another_file_content_is_refused(good_video, tmp_path):
    path = copy(good_video, tmp_path / "v.mp4")
    conn = session_with(tmp_path, path)
    why = recorded_and_published(conn, path, record_pass(path), tmp_path,
                                published_sha256="1" * 64)
    assert "another file content" in why
    assert service.verified_index(conn, "video0").status == IndexStatus.ABSENT


@pytest.mark.parametrize("options", [{"use_editlist": "0"}, {}], ids=["b-frames", "edit-list"])
def test_scan_takes_the_timings_frame_list_from_the_packets(tmp_path, monkeypatch, options):
    path = write_video(tmp_path / "v.mp4", options=options)
    conn = session_with(tmp_path, path)
    full = NativeSource(path, "video0").scan()
    keys = [f.ordinal for f in service.build_index(path).index.frames if f.is_keyframe]
    forbid_decoding(monkeypatch)
    said = []
    source = NativeSource(path, "video0", index_provider=service.SessionIndexProvider(conn),
                          timing_ledger=full.ledger)
    assert source.scan(report=said.append) == full
    assert list(source.key_frames) == keys
    assert said[1:] == ["reading the frame list", "frame list read"]
    assert storage.load_index(conn, "video0") is None  # only a complete decode is stored


def test_scan_decodes_a_file_whose_packets_give_another_list_than_its_timing(good_video, tmp_path):
    full = NativeSource(good_video, "video0").scan()
    frames = full.ledger.frames
    ledger = dataclasses.replace(full.ledger, frames=frames[:-1])
    with pytest.raises(ValueError, match="another frame list"):
        packet_index(good_video, "video0", ledger)
    with pytest.raises(ValueError, match="not the one that was timed"):
        packet_index(good_video, "video0", dataclasses.replace(full.ledger, source_sha256="0" * 64))
    conn = session_with(tmp_path, good_video)
    index, said = scan_with_provider(conn, good_video, timing_ledger=ledger)
    assert index == full and said[-1] == "frame list stored for next time"


def test_the_time_left_is_told_once_the_speed_is_known(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("posetrak.analysis.native_source.time.monotonic", lambda: now[0])
    said = []
    report = percent_reporter(said.append)
    now[0] = 101
    report(10, 1000)
    now[0] = 110
    report(100, 1000)
    assert said == ["checking video: 1 % (10 of 1000 frames)",
                    "checking video: 10 % (100 of 1000 frames), about 1:30 left"]


def test_an_interrupted_scan_of_several_files_stops_every_decode(tmp_path):
    paths = [write_video(tmp_path / f"long{i}.mkv", codec="ffv1", pts=range(520)) for i in range(2)]
    sources = [NativeSource(p, f"video{i}") for i, p in enumerate(paths)]

    def interrupt(source, text):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        scan_all(sources, report=interrupt)
    assert all(source.cancelled() for source in sources)


def test_scan_reports_the_percent_of_the_frames_decoded(tmp_path):
    path = write_video(tmp_path / "long.mkv", codec="ffv1", pts=range(700))
    said = []
    NativeSource(path, "video0").scan(report=said.append)
    assert said == ["checking video: 36 % (256 of 700 frames)",
                    "checking video: 73 % (512 of 700 frames)"]


def test_scan_all_reports_each_file_percent_on_the_calling_thread(tmp_path):
    import threading
    paths = [write_video(tmp_path / f"long{i}.mkv", codec="ffv1", pts=range(520)) for i in range(2)]
    sources = [NativeSource(p, f"video{i}") for i, p in enumerate(paths)]
    said = []
    scan_all(sources, report=lambda source, text:
             said.append((source.video_id, text, threading.current_thread())))
    assert {t for _, _, t in said} == {threading.current_thread()}
    for i in range(2):
        assert [t for v, t, _ in said if v == f"video{i}"] == [
            f"video {i + 1} of 2: checking video: 49 % (256 of 520 frames)",
            f"video {i + 1} of 2: checking video: 98 % (512 of 520 frames)"]


def test_wand_reader_reports_progress_and_records_only_its_first_complete_pass(
        tmp_path, monkeypatch):
    from posetrak.analysis import reusable_wand

    path = write_video(tmp_path / "long.mkv", codec="ffv1", pts=range(500))
    contract = SimpleNamespace(FrameReference=lambda *args: args,
                               FrameInput=lambda reference, image: reference)
    monkeypatch.setattr(reusable_wand, "_decoder_api", lambda: (None, None, contract))
    progress, recorder = [], service.PassRecorder()
    reader = reusable_wand.NativeWandFrames(
        {"video0": path}, recorder=recorder, on_progress=lambda *args: progress.append(args))
    video = SimpleNamespace(video_id="video0", image_rotation_deg=0)
    assert len(list(reader(video))) == 500
    assert progress == [("video0", 240, 500), ("video0", 480, 500)]
    assert recorder.complete and len(recorder.rows) == len(recorder.keys) == 500
    first = recorder.packets
    list(reader(video))
    assert recorder.packets is first  # the second pass is not recorded
