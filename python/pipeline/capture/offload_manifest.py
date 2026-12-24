# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""What the copy of a capture is expected to hold, and what of it is still missing.

When the recordings of a capture have been listed, the camera paths of the files to copy are
written to ``manifest.json`` in the capture's directory. A file is missing while the capture
has no registered video for it; a file that stalled halfway also leaves a ``.part`` file, which
names a missing file even in a directory without a manifest. Missing files are what "copy the
missing videos" finishes, and they stay known after the daemon restarts.

A camera that could not list its recordings after the take has no files in the manifest but ``before``, the
videos that were on it when it was armed. What the take recorded is told from that list later.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from posetrak.db.capture_json import holds_other_capture

MANIFEST_NAME = "manifest.json"
PART_SUFFIX = ".part"


@dataclass(frozen=True)
class ManifestEntry:
    """The files expected from one camera."""

    camera_instance_id: str
    mode_id: str | None
    files: tuple[str, ...]
    #: size in bytes the camera announced, by camera path; a file whose size it did not say is absent
    sizes: dict[str, int] = field(default_factory=dict)
    #: videos on the camera before the take, while its new ones are not listed yet; None once they are
    before: tuple[str, ...] | None = None


@dataclass
class IncompleteCamera:
    """Files of one camera that a capture is still missing."""

    #: camera paths (``100GOPRO/GX010001.MP4``)
    files: list[str] = field(default_factory=list)
    #: bytes already on disk of files that stalled halfway, by camera path
    partial: dict[str, int] = field(default_factory=dict)
    #: as in :class:`ManifestEntry`; None when the files are known
    before: tuple[str, ...] | None = None


@dataclass
class IncompleteCapture:
    capture_id: str
    number: int
    cameras: dict[str, IncompleteCamera]
    #: mode each camera was armed with, from the manifest
    modes: dict[str, str | None] = field(default_factory=dict)

    def view(self) -> dict[str, Any]:
        return {
            "capture_id": self.capture_id,
            "number": self.number,
            "cameras": {label: {"files": list(c.files), "partial": dict(c.partial)} for label, c in self.cameras.items()},
        }


def capture_dir(destination: Path, number: int | None) -> Path:
    return destination / (f"capture-{number:03d}" if number is not None else "capture")


def highest_number(destination: Path) -> int:
    """The highest number of a capture folder in *destination*, of any session; 0 if there is none.

    Raises:
        OSError: If the destination cannot be read. One that is only not made yet is empty.
    """
    try:
        names = os.listdir(destination)
    except FileNotFoundError:
        if not Path(destination).parent.is_dir():  # a drive that is not there
            raise
        return 0
    return max((int(m[1]) for m in map(re.compile(r"capture-(\d+)").fullmatch, names) if m), default=0)


def record(root: Path, label: str, camera_instance_id: str, mode_id: str | None, files: list[str],
           sizes: dict[str, int] | None = None, before: list[str] | None = None) -> None:
    """Put a camera into the manifest of the capture directory *root*, in place of what it says of the camera.

    Args:
        root: The capture directory; made if it is not there.
        label: The camera's label.
        camera_instance_id: ``camera_instances.id``.
        mode_id: ``camera_modes.id`` it was armed with, if any.
        files: Camera paths of the files to copy.
        sizes: Their sizes in bytes, by camera path, where known.
        before: The videos that were on the camera before the take, when *files* cannot be told yet.
    """
    manifest = load(root)
    manifest[label] = ManifestEntry(camera_instance_id, mode_id, tuple(files), sizes or {},
                                    None if before is None else tuple(before))
    root.mkdir(parents=True, exist_ok=True)
    data = {
        name: {"camera_instance_id": e.camera_instance_id, "mode_id": e.mode_id, "files": list(e.files),
               "sizes": e.sizes, **({} if e.before is None else {"before": list(e.before)})}
        for name, e in sorted(manifest.items())
    }
    path = root / MANIFEST_NAME
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"cameras": data}, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load(root: Path) -> dict[str, ManifestEntry]:
    """The manifest of a capture directory; empty if there is none or it cannot be read."""
    try:
        data = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))["cameras"]
        return {
            label: ManifestEntry(e["camera_instance_id"], e.get("mode_id"), tuple(e["files"]), e.get("sizes") or {},
                                 None if e.get("before") is None else tuple(e["before"]))
            for label, e in data.items()
        }
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def find_incomplete(destination: Path, session: sqlite3.Connection, session_id: str) -> list[IncompleteCapture]:
    """The captures in *destination* that are missing files, oldest first; not those of cameras a person skipped."""
    found = []
    for root in sorted(destination.glob("capture-*")):
        try:
            number = int(root.name.split("-", 1)[1])
        except ValueError:
            continue
        row = session.execute(
            "SELECT id FROM captures WHERE session_id = ? AND capture_number = ?", (session_id, number)
        ).fetchone()
        if row is None or holds_other_capture(session, row[0], root):
            continue
        capture_id = row[0]
        registered = {
            (r[0], r[1])
            for r in session.execute(
                "SELECT camera_instance_id, source_path FROM capture_videos WHERE shot_id = ?", (capture_id,)
            )
        }
        # A video that was imported can lack its path on the camera; its file has that path below the camera's folder.
        paths = {Path(r[0]) for r in session.execute(
            "SELECT file_path FROM capture_videos WHERE shot_id = ?", (capture_id,))}
        skipped = {r[0] for r in session.execute(
            "SELECT camera_instance_id FROM capture_events WHERE capture_id = ? AND skipped_at IS NOT NULL",
            (capture_id,))}
        cameras: dict[str, IncompleteCamera] = {}
        manifest = load(root)
        modes = {label: e.mode_id for label, e in manifest.items()}
        for label, entry in manifest.items():
            missing = [f for f in entry.files
                       if (entry.camera_instance_id, f) not in registered and root / label / f not in paths]
            unlisted = entry.before is not None and entry.camera_instance_id not in {key for key, _ in registered}
            if missing or unlisted:
                cameras[label] = IncompleteCamera(missing, before=entry.before if unlisted else None)
        for part in root.rglob("*" + PART_SUFFIX):
            relative = part.relative_to(root)
            label, camera_path = relative.parts[0], "/".join(relative.parts[1:])[: -len(PART_SUFFIX)]
            camera = cameras.setdefault(label, IncompleteCamera())
            if camera_path not in camera.files:
                camera.files.append(camera_path)
            camera.partial[camera_path] = part.stat().st_size
        for label in [label for label in cameras if label in manifest and manifest[label].camera_instance_id in skipped]:
            del cameras[label]
        if cameras:
            found.append(IncompleteCapture(capture_id, number, cameras, modes))
    return found
