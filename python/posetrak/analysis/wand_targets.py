# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Surveyed wand targets kept with a session, and the target chosen by the tags a capture shows.

A surveyed beacon target is a small JSON file in ``<session stem>.wand-targets/`` beside
the session database, next to its wand analyses (``<stem>.wand-analyses/``). An analysis
copies the target it used into its request, so a stored timing does not depend on the file.

When an analysis is started without a target, a few frames of each video are searched
for ArUco tags. A stored target whose tags are seen is chosen, the one with the most of
its tags seen and then the newest; otherwise the bundled T-wand target. A beacon wins
over the T-wand even when the wand's tags are seen too, because a beacon is surveyed
while the wand rests in view.

A capture that is timed already, such as an imported one, keeps the survey it was timed with, unless a newer
stored one is seen.

The capture daemon keeps a copy of its own target (``wand_request``) in the same folder. It is the one used
when no stored target's tags are seen, so that an analysis made by hand uses the beacon the daemon uses.
"""

from dataclasses import dataclass
import datetime
import json
import os
from pathlib import Path
import re

import cv2
import numpy as np

from posetrak.sync.qualification_text import survey_note

TARGET_SCHEMA = "sync-device.wand-target.v1"
SAMPLES_PER_VIDEO = 5
DAEMON_TARGET = "capture-daemon.json"  # the daemon's own target in the folder of a session's targets


def targets_dir(session_path):
    """The folder of a session's surveyed targets: ``<stem>.wand-targets`` beside it."""
    session_path = Path(session_path)
    return session_path.parent / f"{session_path.stem}.wand-targets"


def stored_targets(session_path):
    """The session's surveyed targets, newest first.

    Args:
        session_path: The session database.

    Returns:
        [(path, target)] of the readable wand target files; other files are ignored.
    """
    found = []
    for path in targets_dir(session_path).glob("*.json"):
        try:
            target = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(target, dict) and target.get("schema") == TARGET_SCHEMA:
            found.append((path.stat().st_mtime, path, target))
    return [(p, t) for _, p, t in sorted(found, key=lambda r: r[0], reverse=True)]


def store_target(session_path, target):
    """Write a surveyed target into the session's target folder.

    Args:
        session_path: The session database.
        target: The target document; its ``id`` names the file.

    Returns:
        The file's path.

    Raises:
        ValueError: If a target of that id is already stored.
    """
    folder = targets_dir(session_path)
    folder.mkdir(exist_ok=True)
    path = folder / f"{target['id']}.json"
    if path.exists():
        raise ValueError(f"A target {target['id']} is already stored: {path}")
    path.write_text(json.dumps(target, indent=1) + "\n", encoding="utf-8")
    return path


def describe_target(session_path, target):
    """What a person is told about a target.

    Args:
        session_path: The session database, beside which the report of its survey may be.
        target: The target document.

    Returns:
        ``id``; ``beacon`` (it stands still; else a wand); ``markers`` (ids of its tags); ``surveyed`` (local
        time, or only the date, ISO 8601, as its id states it; None when it does not); ``led_error`` (the
        largest LED error of its survey, as a share of the LED spacing; None without a report) and ``note``
        (:func:`~posetrak.sync.qualification_text.survey_note`).
    """
    surveyed = error = None
    if stamp := re.search(r"-(\d{8})(?:-(\d{6}))?(?=-|$)", str(target.get("id"))):
        day, time = stamp.groups()
        try:
            at = datetime.datetime.strptime(day + (time or ""), "%Y%m%d%H%M%S" if time else "%Y%m%d")
            surveyed = at.isoformat() if time else at.date().isoformat()
        except ValueError:
            pass  # digits that are no date
    try:
        report = targets_dir(session_path) / f"{target.get('id')}.survey-report.json"
        error = max(b["max_residual_pitch"] for b in json.loads(report.read_text(encoding="utf-8"))["banks"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return dict(id=target.get("id"), beacon=target.get("static") is True,
                markers=[m.get("id") for m in target.get("markers", [])], surveyed=surveyed, led_error=error,
                note=survey_note(target))


def same_wand(body_corners, target):
    """Whether a marker body has the markers of a timing target, in the same places within 1 mm.

    Args:
        body_corners: ``{marker id: 4x3 corners in metres}`` of the marker body.
        target: The target document.
    """
    corners = {str(m.get("id")): m.get("corners") for m in target.get("markers", [])}
    return corners.keys() == {str(k) for k in body_corners} and all(
        np.allclose(body_corners[k], corners[str(k)], rtol=0, atol=1e-3) for k in body_corners)


def keep_daemon_target(session_path, request_path):
    """Keep the target the capture daemon uses beside the session, or forget it.

    Args:
        session_path: The session database.
        request_path: The daemon's ``wand_request`` file, a JSON object with the ``target``; None when it has none.

    Raises:
        OSError: If a file cannot be read or written.
        ValueError: If the request holds no target.
    """
    path = targets_dir(session_path) / DAEMON_TARGET
    if request_path is None:
        path.unlink(missing_ok=True)
        return
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    if not isinstance(request, dict) or not isinstance(request.get("target"), dict):
        raise ValueError(f"{request_path} holds no target")
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(request["target"], indent=1) + "\n", encoding="utf-8")
    # As old as the request: of two targets with the same tags the newer one is used, and a survey made after
    # the request was written is newer whenever the daemon starts.
    os.utime(temporary, (os.stat(request_path).st_mtime,) * 2)
    temporary.replace(path)


def capture_tag_ids(paths, dictionaries, samples=SAMPLES_PER_VIDEO):
    """The ArUco tag ids seen in a few frames spread over each video.

    Args:
        paths: The video files; unreadable ones are skipped.
        dictionaries: ArUco dictionary names to look for; unknown names are ignored.
        samples: Frames per video.

    Returns:
        The set of ids seen.
    """
    import av

    detectors = [cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, d)),
                                         cv2.aruco.DetectorParameters())
                 for d in sorted(filter(None, dictionaries)) if hasattr(cv2.aruco, d)]
    seen = set()
    for path in paths:
        try:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                if not stream.duration:
                    continue
                for i in range(samples):
                    pts = int((stream.start_time or 0) + stream.duration * (i + 0.5) / samples)
                    container.seek(pts, stream=stream, backward=True)
                    frame = next(container.decode(stream))
                    gray = frame.to_ndarray(format="gray")
                    for detector in detectors:
                        ids = detector.detectMarkers(gray)[1]
                        seen.update(() if ids is None else (int(k) for k in ids.ravel()))
        except (av.FFmpegError, OSError, StopIteration):
            continue
    return seen


@dataclass(frozen=True)
class TargetChoice:
    """The target an analysis without one uses, and why."""

    path: Path
    reason: str


def choose_target(session_path, seen_ids, own=None):
    """The stored target with at least two of its tags seen (all if fewer), else the one the capture was timed with,
    else the capture daemon's target, else the bundled T-wand target.

    Args:
        session_path: The session database.
        seen_ids: Tag ids seen in the capture (``capture_tag_ids``).
        own: The request of the capture's timing (:func:`posetrak.db.wand_analysis.timing_request`), or None. Only
            a stored target that is not known to be an older survey goes before its target.

    Returns:
        A ``TargetChoice``.
    """
    from posetrak.data.wand import TARGET_PATH

    best = daemon = None
    for path, target in stored_targets(session_path):
        if path.name == DAEMON_TARGET:
            daemon = path, target
        ids = {m.get("id") for m in target.get("markers", [])}
        hits = len(ids & set(seen_ids))
        if hits >= min(2, len(ids)) and hits and (best is None or hits > best[0]):
            best = (hits, path, target, ids)
    if own is not None:
        target = json.loads(Path(own).read_text(encoding="utf-8"))["target"]
        surveyed = describe_target(session_path, target)["surveyed"] or ""
        if best is None or best[1].name == DAEMON_TARGET or (
                describe_target(session_path, best[2])["surveyed"] or surveyed) < surveyed:
            return TargetChoice(Path(own), f"target {target.get('id')}, which the capture was timed with")
    if best is not None:
        hits, path, target, ids = best
        kind = "the capture daemon's" if path.name == DAEMON_TARGET else "stored"
        return TargetChoice(path, f"{kind} target {target.get('id')}: {hits} of its "
                                  f"{len(ids)} markers ({', '.join(map(str, sorted(ids)))}) seen")
    shown = ", ".join(map(str, sorted(seen_ids))) or "none"
    if daemon is not None:
        path, target = daemon
        return TargetChoice(path, f"the capture daemon's target {target.get('id')}: no other stored target's "
                                  f"markers seen (markers seen: {shown})")
    return TargetChoice(Path(TARGET_PATH), f"bundled T-wand target: no stored beacon target's "
                                           f"markers seen (markers seen: {shown})")


def choose_for_capture(session_path, videos, own=None):
    """The target for a capture's videos, searching them for tags only when it matters.

    Args:
        session_path: The session database.
        videos: The capture's ``WandVideo`` objects.
        own: As in :func:`choose_target`.

    Returns:
        A ``TargetChoice``.
    """
    from posetrak.data.wand import TARGET_PATH

    stored = stored_targets(session_path)
    if not stored and own is not None:
        return choose_target(session_path, (), own)
    if not stored:
        return TargetChoice(Path(TARGET_PATH), "bundled T-wand target: the session has no "
                                               "surveyed beacon target")
    seen = capture_tag_ids([v.path for v in videos], {t.get("dictionary") for _, t in stored})
    return choose_target(session_path, seen, own)
