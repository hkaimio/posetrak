# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The serial number and creation time that a video file states, read from files made up here."""

import struct

from posetrak.db.video_origin import read_origin


def _box(kind, *content):
    body = b"".join(content)
    return struct.pack(">I4s", 8 + len(body), kind) + body


def _moov(*udta):
    return _box(b"moov", _box(b"mvhd", struct.pack(">IIII", 0, 3_872_000_000, 0, 1000) + bytes(84)), _box(b"udta", *udta))


def _insta(record, indexed):
    info = b"\n\x0eIXYZ1234567890\x12\x03Ace" + record
    first = b"\0" * 20
    if indexed:
        index = struct.pack("<HII", 0x200, 20, 0) + struct.pack("<HII", 0x101, len(info), 20)
        block, last = first + info + index, struct.pack("<HI", 0, len(index))
    else:
        block, last = first + info, struct.pack("<HI", 0x101, len(info))
    return block + last + bytes(32) + struct.pack("<II", len(block) + 78, 3) + b"8db42d694ccc418790edff439fe026bf"


def test_serial_numbers_and_times_are_read_from_the_file(tmp_path):
    path = tmp_path / "v.mp4"
    gopro = _box(b"GPMF", b"DEVC....CASNc\x01\x00\x0fC0000000000001\x00MINFc")
    for content, serial in (
            (_box(b"mdat", bytes(100)) + _moov(gopro), "C0000000000001"),
            (_box(b"mdat", bytes(100)) + _moov() + _insta(b"", False), "IXYZ1234567890"),
            (_box(b"mdat", bytes(100)) + _moov() + _box(b"inst", _insta(b"x", True)), "IXYZ1234567890"),
            (_moov(), None)):
        path.write_bytes(content)
        origin = read_origin(path)
        assert (origin.serial_number, origin.created.year) == (serial, 2026)
    for broken in (b"", b"abc", _moov(gopro)[:-30], _insta(b"", True)[40:], struct.pack(">I4s", 3, b"moov")):
        path.write_bytes(broken)
        read_origin(path)
