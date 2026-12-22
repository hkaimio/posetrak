# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Which camera a video file is from and when it was recorded, read from the file itself.

Only the file's headers are read, so it takes no time for a file of many gigabytes and needs no other
program. The serial number is found in

- GoPro files: the entry ``CASN`` of the settings in ``moov/udta/GPMF``;
- Insta360 files: the first field of the information record (id 0x101) in the block after the video, which
  ends with a fixed signature. Older cameras put that record last, newer ones list it in an index.

Phones state none. A Canon states it only in its EXIF block, which is left to exiftool.
"""

from __future__ import annotations

import datetime
import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

_INSTA_SIGNATURE = b"8db42d694ccc418790edff439fe026bf"
_INSTA_END = 78  # bytes: the last record's id and size, 32 zeros, block size, version and the signature
_INSTA_INFO = 0x101
_MP4_EPOCH = datetime.datetime(1904, 1, 1, tzinfo=datetime.timezone.utc)
_MAX_RECORD = 1 << 20  # no record read here is larger; a damaged size must not fill the memory


@dataclass(frozen=True)
class VideoOrigin:
    """What a file says about its recording; None for what it does not say."""

    serial_number: str | None = None
    #: the file's creation time. Cameras write the start or the end of the recording, often in local time.
    created: datetime.datetime | None = None


def _boxes(file: BinaryIO, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    """(type, first and last byte of the content) of the MP4 boxes between two positions."""
    while start + 8 <= end:
        file.seek(start)
        head = file.read(16)
        if len(head) < 8:
            return
        size, kind = struct.unpack(">I4s", head[:8])
        content = 8
        if size == 1 and len(head) == 16:
            size, content = struct.unpack(">Q", head[8:])[0], 16
        elif size == 0:
            size = end - start
        if size < content:
            return
        yield kind, start + content, min(start + size, end)
        start += size


def _gopro_serial(settings: bytes) -> str | None:
    at = settings.find(b"CASNc\x01")  # key, type "characters" of one byte each, then their number
    if at < 0 or at + 8 > len(settings):
        return None
    count, = struct.unpack(">H", settings[at + 6:at + 8])
    return settings[at + 8:at + 8 + count].rstrip(b"\0 ").decode("ascii", "replace") or None


def _insta360_serial(file: BinaryIO, size: int) -> str | None:
    if size < _INSTA_END:
        return None
    file.seek(size - _INSTA_END)
    end = file.read(_INSTA_END)
    if not end.endswith(_INSTA_SIGNATURE):
        return None
    kind, length = struct.unpack("<HI", end[:6])
    block, = struct.unpack("<I", end[38:42])
    at = size - _INSTA_END - length
    if at < 0 or length > _MAX_RECORD:
        return None
    file.seek(at)
    record = file.read(length)
    if kind != _INSTA_INFO:  # the index: id, size and position in the block of each record
        found = next(((n, p) for k, n, p in struct.iter_unpack("<HII", record[:length // 10 * 10])
                      if k == _INSTA_INFO), None)
        if found is None or found[0] > _MAX_RECORD or not 0 <= size - block + found[1] < size:
            return None
        file.seek(size - block + found[1])
        record = file.read(found[0])
    match = re.match(rb"\n([\x01-\x7f])", record)  # field 1, a text and its length
    return record[2:2 + match[1][0]].decode("ascii", "replace") if match else None


def read_origin(path: Path) -> VideoOrigin:
    """Read the serial number and the creation time a video file states.

    Args:
        path: The file; of any format.

    Returns:
        What was found.

    Raises:
        OSError: If the file cannot be read.
    """
    serial = created = None
    with open(path, "rb") as file:
        size = file.seek(0, 2)
        for kind, start, end in _boxes(file, 0, size):
            for inner, a, b in _boxes(file, start, end) if kind == b"moov" else ():
                if inner == b"mvhd":
                    file.seek(a)
                    head = file.read(12)
                    if len(head) == 12:
                        seconds = struct.unpack(">Q", head[4:])[0] if head[0] else struct.unpack(">I", head[4:8])[0]
                        if 0 < seconds < 1 << 33:  # cameras without a clock write 0
                            created = _MP4_EPOCH + datetime.timedelta(seconds=seconds)
                for entry, c, d in _boxes(file, a, b) if inner == b"udta" else ():
                    if entry == b"GPMF":
                        file.seek(c)
                        serial = _gopro_serial(file.read(min(d - c, _MAX_RECORD)))
        serial = serial or _insta360_serial(file, size)
    return VideoOrigin(serial, created)
