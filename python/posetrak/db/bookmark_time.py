# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Times of a capture's bookmarks, derived when read.

A bookmark stamped by the capture daemon (``capture_bookmarks.pressed_utc``) is on the daemon's
clock, the clock ``capture_events`` records each camera's start and stop commands on. For a camera
c whose start was acknowledged at ``start_ack_ts`` and confirmed at ``start_confirm_ts``, the
recording began somewhere in between: with ``S_c`` the midpoint and ``u_c`` half the interval,

    video_time_c = pressed_utc - S_c                 (+- u_c)
    shared_c     = time_map_c(video_time_c)

and the bookmark's shared time is the median of ``shared_c`` over the cameras whose start the
camera confirmed (over the merely commanded ones when none was confirmed), with the uncertainty
``max(median u_c, half the spread of shared_c)``. A camera whose recorded length (frames / fps)
differs from its stop minus start by more than :data:`LENGTH_TOLERANCE_S` is left out: its start
time is not trustworthy. A camera with no start time (operated by hand) needs none once one timed
camera gives a shared time: its video time is read back from the time map.

The time map is the capture's selected sync configuration. Without one, each camera gets only its
own video time. Expected accuracy is a few hundred milliseconds (command latency and status
polling).
"""

from __future__ import annotations

import datetime
import sqlite3
import statistics
from dataclasses import dataclass, field

import numpy as np

from posetrak.db.sync_repository import POLICY, SyncConfigRepository
from posetrak.sync.values import SyncLoadError

#: A camera whose recorded length differs from stop minus start by more than this, in seconds,
#: has an untrustworthy start time and is left out of the shared estimate.
LENGTH_TOLERANCE_S = 0.5

#: Uncertainty added per second of ``pressed_ago_ms``: a press queued while the client was offline
#: carries the client's own delay measurement and an unknown delivery latency.
QUEUED_UNCERTAINTY_PER_S = 0.1


@dataclass(frozen=True)
class CameraBookmarkTime:
    """Where a bookmark falls in one camera's recording.

    Attributes:
        camera_instance_id: ``camera_instances.id`` of the camera.
        label: The camera's label, or its id when it has none.
        confidence: ``capture_events.confidence`` of the camera; None without an event row.
        video_time_s: Seconds from the camera's first recorded frame (chapters concatenated);
            None when neither a start time nor the time map places the bookmark.
        video_time_from: ``'start'`` (from the camera's start time) or ``'time map'`` (read back
            from the bookmark's shared time); None with no video time.
        uncertainty_s: Uncertainty of ``video_time_s`` in seconds; None with no video time.
        shared_time_s: This camera's estimate of the bookmark's shared time, from its start time;
            None when it gives none.
        flags: Why the camera's time is doubtful or left out of the shared estimate:
            ``'before start'`` (pressed before the camera started; the video time is clamped to 0
            and the uncertainty widened by the difference), ``'after end'``, ``'length mismatch'``,
            ``'no start time'``, ``'not on time map'``.
    """

    camera_instance_id: str
    label: str
    confidence: str | None
    video_time_s: float | None = None
    video_time_from: str | None = None
    uncertainty_s: float | None = None
    shared_time_s: float | None = None
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class BookmarkTime:
    """A bookmark with its derived times.

    Attributes:
        bookmark: The ``capture_bookmarks`` row, keyed by column name.
        cameras: One entry per camera of the capture, in label order.
        shared_time_s: The bookmark on the capture's shared time, seconds; None without a time map
            or when no timed camera covers it.
        shared_uncertainty_s: Uncertainty of ``shared_time_s``, seconds; None with it.
        shared_from: ``'confirmed'`` or ``'commanded'``: the camera starts the estimate used.
    """

    bookmark: dict[str, object]
    cameras: tuple[CameraBookmarkTime, ...]
    shared_time_s: float | None = None
    shared_uncertainty_s: float | None = None
    shared_from: str | None = None


@dataclass(frozen=True)
class CaptureBookmarkTimes:
    """The bookmarks of a capture with their times.

    Attributes:
        capture_id: ``captures.id``.
        sync_config_id: The ``sync_configs.id`` the shared times are on; None without one.
        time_map_note: Why this configuration gives no shared times; None otherwise.
        bookmarks: The bookmarks in the order they were pressed.
    """

    capture_id: str
    sync_config_id: str | None
    time_map_note: str | None
    bookmarks: tuple[BookmarkTime, ...] = field(default=())


def _utc(text: str | None) -> float | None:
    """Seconds since the epoch of an ISO 8601 time; None for None. A time without zone is UTC."""
    if not text:
        return None
    moment = datetime.datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=datetime.timezone.utc)
    return moment.timestamp()


def _interval(times: list[float | None]) -> tuple[float, float] | None:
    """(midpoint, half width) of the known times in *times*; None when none is known."""
    known = [t for t in times if t is not None]
    if not known:
        return None
    return (min(known) + max(known)) / 2, (max(known) - min(known)) / 2


@dataclass
class _Camera:
    """A camera of the capture as the mapping needs it."""

    id: str
    label: str
    confidence: str | None = None
    start: tuple[float, float] | None = None  # (midpoint, half width), daemon clock
    length_ok: bool = True
    recorded_s: float | None = None
    # (video id, first frame time in the camera's recording) of each chapter, in recording order
    chapters: list[tuple[str, float]] = field(default_factory=list)


def _cameras(conn: sqlite3.Connection, capture_id: str) -> list[_Camera]:
    """The capture's cameras (those with a video or an event row) with their start times."""
    cameras: dict[str, _Camera] = {}
    labels = dict(conn.execute("SELECT id, label FROM camera_instances").fetchall())

    def camera(camera_id: str) -> _Camera:
        return cameras.setdefault(camera_id, _Camera(camera_id, labels.get(camera_id) or camera_id))

    for video_id, camera_id, first, last, fps in conn.execute(
            "SELECT id, camera_instance_id, first_video_frame, last_video_frame, actual_fps "
            "FROM capture_videos WHERE shot_id = ? ORDER BY COALESCE(source_path, file_path), file_path, id",
            (capture_id,)):
        cam = camera(camera_id)
        offset = cam.recorded_s or 0.0
        cam.chapters.append((video_id, offset))
        cam.recorded_s = offset + (last - first + 1) / fps
    for row in conn.execute(
            "SELECT camera_instance_id, confidence, status, start_cmd_ts, start_ack_ts, start_confirm_ts, "
            "stop_cmd_ts, stop_ack_ts, stop_confirm_ts FROM capture_events WHERE capture_id = ?",
            (capture_id,)):
        cam = camera(row[0])
        cam.confidence = row[1]
        if row[1] == "manual" or row[2] == "failed":
            continue
        start_cmd, start_ack, start_confirm, stop_cmd, stop_ack, stop_confirm = map(_utc, row[3:])
        # Confirmed: the recording began between acknowledgement and confirmation. Commanded:
        # between the command and its acknowledgement, the closest the controller knows.
        if start_confirm is not None:
            cam.start = _interval([start_ack or start_cmd, start_confirm])
        else:
            cam.start = _interval([start_cmd, start_ack])
        stop = _interval([stop_ack or stop_cmd, stop_confirm] if stop_confirm else [stop_cmd, stop_ack])
        if cam.start and stop and cam.recorded_s is not None:
            cam.length_ok = abs((stop[0] - cam.start[0]) - cam.recorded_s) <= LENGTH_TOLERANCE_S
    return sorted(cameras.values(), key=lambda c: c.label)


def start_times(conn: sqlite3.Connection, capture_id: str) -> dict[str, float]:
    """When the cameras of a capture began to record: ``camera_instances.id`` -> seconds on the clock of the
    computer that started them. Known to some tenths of a second; a camera started otherwise is not in it."""
    return {c.id: c.start[0] for c in _cameras(conn, capture_id) if c.start}


class _Clocks:
    """Video time to shared time and back, per camera, through a policy time map."""

    def __init__(self, time_map):
        self._curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for video_id, video in time_map.videos.items():
            pts = np.array([row.seconds for row in video.ledger.frames], dtype=float)
            shared = np.array(time_map.frame_times(video_id), dtype=float)
            usable = np.isfinite(shared)
            if usable.sum() >= 2:
                # Seconds from the file's first frame, so a chapter's time is its offset plus this.
                self._curves[video_id] = (pts[usable] - pts[0], shared[usable])

    def covers(self, cam: _Camera) -> bool:
        """Whether any chapter of *cam* is on the time map."""
        return any(video_id in self._curves for video_id, _ in cam.chapters)

    def shared(self, cam: _Camera, video_time: float) -> float | None:
        """Shared time of *video_time* in *cam*'s recording; None where the map does not cover it."""
        for video_id, offset in reversed(cam.chapters):
            if video_time >= offset:
                curve = self._curves.get(video_id)
                local = video_time - offset
                if curve is None or not curve[0][0] <= local <= curve[0][-1]:
                    return None
                return float(np.interp(local, *curve))
        return None

    def video_time(self, cam: _Camera, shared: float) -> float | None:
        """Time in *cam*'s recording at *shared*; None where the map does not cover it."""
        for video_id, offset in cam.chapters:
            curve = self._curves.get(video_id)
            if curve is not None and curve[1][0] <= shared <= curve[1][-1]:
                return offset + float(np.interp(shared, curve[1], curve[0]))
        return None


def _clocks(conn: sqlite3.Connection, capture_id: str,
            config_id: str | None) -> tuple[str | None, _Clocks | None, str | None]:
    """(config id, clocks, note) of a time map, None for the capture's selected one; the note says why it gives none."""
    row = (config_id,) if config_id else conn.execute(
        "SELECT s.sync_config_id FROM capture_sync_selections s JOIN sync_configs c "
        "ON c.id = s.sync_config_id AND c.shot_id = s.capture_id WHERE s.capture_id = ?",
        (capture_id,)).fetchone()
    if row is None:
        return None, None, None
    repository = SyncConfigRepository(conn)
    try:
        fmt = repository._header(row[0])[1]
        if fmt != POLICY:
            return row[0], None, f"time map format {fmt!r} gives no shared time for bookmarks"
        return row[0], _Clocks(repository.load(row[0]).clock()), None
    except SyncLoadError as exc:
        return row[0], None, f"time map could not be loaded: {exc}"


def _bookmark_time(bookmark: dict[str, object], cameras: list[_Camera], clocks: _Clocks | None) -> BookmarkTime:
    """Times of one bookmark."""
    pressed = _utc(bookmark.get("pressed_utc"))  # type: ignore[arg-type]
    queued = QUEUED_UNCERTAINTY_PER_S * int(bookmark.get("pressed_ago_ms") or 0) / 1000
    own: dict[str, tuple[float, float, list[str]]] = {}  # camera id: (video time, uncertainty, flags)
    estimates: dict[str, list[tuple[float, float]]] = {"confirmed": [], "commanded": []}
    shared_of: dict[str, float] = {}
    for cam in cameras:
        if cam.start is None or pressed is None:
            continue
        video_time, uncertainty, flags = pressed - cam.start[0], cam.start[1] + queued, []
        if video_time < 0:
            flags.append("before start")
            video_time, uncertainty = 0.0, uncertainty - video_time
        elif cam.recorded_s is not None and video_time > cam.recorded_s:
            flags.append("after end")
        if not cam.length_ok:
            flags.append("length mismatch")
        own[cam.id] = (video_time, uncertainty, flags)
        if clocks is None:
            continue
        shared = clocks.shared(cam, video_time)
        if shared is None:
            if "after end" not in flags:
                flags.append("not on time map")
            continue
        shared_of[cam.id] = shared
        if cam.length_ok and cam.confidence in estimates:
            estimates[cam.confidence].append((shared, uncertainty))

    shared_time = shared_uncertainty = shared_from = None
    for confidence in ("confirmed", "commanded"):
        if estimates[confidence]:
            values = [s for s, _ in estimates[confidence]]
            shared_time = statistics.median(values)
            shared_uncertainty = max(statistics.median(u for _, u in estimates[confidence]),
                                     (max(values) - min(values)) / 2)
            shared_from = confidence
            break

    out = []
    for cam in cameras:
        flags = list(own.get(cam.id, (None, None, []))[2])
        from_map = None
        if not (cam.id in own and cam.length_ok) and shared_time is not None and clocks is not None:
            from_map = clocks.video_time(cam, shared_time)
        if cam.id in own and cam.length_ok:
            video_time, uncertainty, _ = own[cam.id]
            source = "start"
        elif from_map is not None:
            video_time, uncertainty, source = from_map, shared_uncertainty, "time map"
        elif cam.id in own:  # an untrustworthy start time is still better than none
            video_time, uncertainty, _ = own[cam.id]
            source = "start"
        else:
            video_time = uncertainty = source = None
        if cam.start is None:
            flags.append("no start time")
        if clocks is not None and not clocks.covers(cam) and "not on time map" not in flags:
            flags.append("not on time map")
        out.append(CameraBookmarkTime(cam.id, cam.label, cam.confidence, video_time, source, uncertainty,
                                      shared_of.get(cam.id), tuple(flags)))
    return BookmarkTime(bookmark, tuple(out), shared_time, shared_uncertainty, shared_from)


def bookmark_times(conn: sqlite3.Connection, capture_id: str, *, include_deleted: bool = False,
                   config_id: str | None = None) -> CaptureBookmarkTimes:
    """The bookmarks of a capture with their video and shared times.

    Only bookmarks stamped on the daemon clock (``source = 'daemon'``) get times; other sources
    are listed without.

    Args:
        conn: The session database.
        capture_id: ``captures.id``.
        include_deleted: List undone bookmarks (tombstones) too.
        config_id: ``sync_configs.id`` of the time map to use; None takes the capture's selected one.

    Returns:
        The bookmarks with their times on that time map.
    """
    from posetrak.db.capture_control import list_bookmarks

    cameras = _cameras(conn, capture_id)
    config_id, clocks, note = _clocks(conn, capture_id, config_id)
    bookmarks = [b for b in list_bookmarks(conn, capture_id) if include_deleted or not b["deleted"]]
    return CaptureBookmarkTimes(
        capture_id, config_id, note,
        tuple(_bookmark_time(b, cameras if b["source"] == "daemon" else [], clocks) for b in bookmarks))
