# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A lock between programs of one computer that the operating system releases when its holder dies."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

#: Where the locks lie that hold for the whole computer, not for one session.
COMPUTER = Path(tempfile.gettempdir())


class FileLock:
    """An exclusive lock on a file made for it; the empty file stays when it is released."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._file = None

    def acquire(self) -> bool:
        """Take the lock without waiting; returns whether this object holds it now."""
        if self._file is not None:
            return True
        file = self.path.open("a+b")
        try:
            file.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            file.close()
            return False
        self._file = file
        return True

    def taken(self) -> bool:
        """Whether another holder has the lock; looking takes a free one for an instant."""
        if not self.acquire():
            return True
        self.release()
        return False

    def release(self) -> None:
        """Give the lock back; does nothing when it is not held."""
        if self._file is None:
            return
        self._file.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
        self._file.close()  # releases the POSIX lock
        self._file = None
