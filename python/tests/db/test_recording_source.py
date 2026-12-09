# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Recording decode preserves actual images, gaps, native PTS and source identity."""

from contextlib import closing
import hashlib

import pytest

from posetrak.analysis.recording_source import RecordingSource
from posetrak.sync.recording import RecordingError
from .chapter_media_fixture import render_chapters, barcode


@pytest.mark.parametrize(
    "case",
    [
        "contiguous",
        "drop_left",
        "drop_right",
        "reset_pts",
        "overlap",
        "vfr",
        "cadence_change",
    ],
)
@pytest.mark.parametrize("beacon", [True, False])
def test_actual_three_camera_chapters_and_global_stride(tmp_path, case, beacon):
    for camera in range(3):
        media = render_chapters(tmp_path, camera, case=case, beacon=beacon)
        source = RecordingSource(media.sources, "capture", f"camera{camera}")
        scan = source.scan()
        observed = []
        with closing(source.sequential(scan)) as frames:
            for frame in frames:
                n = frame.address.ordinal
                image = frame.native_frame.image.bgr()
                observed.append(barcode(image))
                assert (
                    hashlib.sha256(image.tobytes()).hexdigest() == media.image_hashes[n]
                )
                assert (
                    scan.index.camera_address(scan.index.locate(frame.address))
                    == frame.address
                )
        assert tuple(observed) == media.render_ids
        assert scan.index.recording.frame_count == len(media.render_ids)
        # Step 5 deliberately does not divide a chapter length of 12.
        sparse = [
            (f.address.ordinal, barcode(f.native_frame.image.bgr()))
            for f in source.sequential(scan, step=5)
        ]
        assert sparse == [
            (n, media.render_ids[n]) for n in range(0, len(media.render_ids), 5)
        ]
        chosen = [13, 11, 12, 0, 13]
        selected = [
            (f.address.ordinal, barcode(f.native_frame.image.bgr()))
            for f in source.selected(scan, chosen)
        ]
        assert selected == [(n, media.render_ids[n]) for n in sorted(set(chosen))]


def test_long_gop_selected_reads_show_expected_barcode(tmp_path):
    media = render_chapters(tmp_path, codec="mpeg4")
    source = RecordingSource(media.sources, "capture", "camera")
    scan = source.scan()
    values = [
        (f.address.ordinal, barcode(f.native_frame.image.bgr()))
        for f in source.selected(scan, [23, 12, 11, 1])
    ]
    assert values == [(n, media.render_ids[n]) for n in [1, 11, 12, 23]]


def test_missing_replaced_reordered_and_all_member_preflight(tmp_path):
    media = render_chapters(tmp_path)
    source = RecordingSource(media.sources, "capture", "camera")
    scan = source.scan()
    reordered = RecordingSource(tuple(reversed(media.sources)), "capture", "camera")
    reverse_scan = reordered.scan()
    assert reverse_scan.index.recording.id != scan.index.recording.id
    with pytest.raises(RecordingError, match="order"):
        list(reordered.selected(scan, [0]))
    # Replacement preserves frame count but changes bytes and must fail before
    # even an unchanged first-chapter frame is yielded.
    replacement = render_chapters(tmp_path, 1)
    path = media.sources[1][1]
    old = path.read_bytes()
    path.write_bytes(replacement.sources[1][1].read_bytes())
    frames = source.selected(scan, [0])
    with pytest.raises(RecordingError, match="bytes"):
        next(frames)
    path.write_bytes(old)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        next(source.selected(scan, [0]))
    with pytest.raises(FileNotFoundError):
        source.scan()


def test_cancelled_scan_and_selected_read_release_decoder(tmp_path):
    media = render_chapters(tmp_path)
    cancelled = False
    source = RecordingSource(
        media.sources, "capture", "camera", cancelled=lambda: cancelled
    )
    scan = source.scan()
    cancelled = True
    with pytest.raises(InterruptedError):
        source.scan()
    with pytest.raises(InterruptedError):
        list(source.selected(scan, [0, 12]))
    cancelled = False
    with closing(source.sequential(scan)) as frames:
        next(frames)
    assert len(list(source.selected(scan, [11, 12]))) == 2


@pytest.mark.parametrize("ordinals", [[1, True], [True, 1], [1, 1.0], [-1], [24]])
def test_selected_checks_every_input_before_deduplication(tmp_path, ordinals):
    media = render_chapters(tmp_path)
    source = RecordingSource(media.sources, "capture", "camera")
    scan = source.scan()
    with pytest.raises(RecordingError):
        list(source.selected(scan, ordinals))


def test_source_changed_after_yield_fails_before_successful_exhaustion(tmp_path):
    media = render_chapters(tmp_path)
    source = RecordingSource(media.sources, "capture", "camera")
    scan = source.scan()
    frames = source.selected(scan, [0])
    next(frames)
    path = media.sources[0][1]
    path.write_bytes(path.read_bytes() + b"changed-after-first-image")
    with pytest.raises(RecordingError, match="bytes"):
        next(frames)


def test_unselected_chapter_identity_snapshot_is_rechecked_before_yield(tmp_path):
    from dataclasses import replace

    media = render_chapters(tmp_path)
    source = RecordingSource(media.sources, "capture", "camera")
    scan = source.scan()
    second = scan.native_indexes[1]
    wrong = replace(second.identities[0], pts=second.identities[0].pts + 1)
    forged = replace(second, identities=(wrong, *second.identities[1:]))
    bad = replace(scan, native_indexes=(scan.native_indexes[0], forged))
    with pytest.raises(RecordingError, match="identities"):
        next(source.selected(bad, [0]))
