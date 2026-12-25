# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Where a capture stands in the three steps of work: timing, camera positions, trials.

Everything is read from stored rows without loading a time map, so a state can be
computed for every capture of a session on the UI thread.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

from posetrak.db.calibrations import calibration_for_capture
from posetrak.db.manual_sync import ManualSync, listed
from posetrak.db.sync_repository import LEGACY, POLICY, SyncConfigRepository
from posetrak.db.wand_analysis import wand_qualification
from posetrak.db.wand_candidates import list_wand_candidates
from posetrak.sync.qualification_text import aside_words, camera_problem, timing_words

# Time map format written before the current one; no reader accepts it.
OLD_POLICY = "policy-time-map-v1"


class TimingKind(Enum):
    NONE = "none"
    MANUAL = "manual"          # sync points set by hand
    WAND = "wand"              # a time map from the wand analysis
    UNREADABLE = "unreadable"  # a format this application cannot show


@dataclass(frozen=True)
class SupportShares:
    """Shares of the timed cameras' frames, 0 to 1, by how their time is supported."""

    observed: float     # the wand was decoded nearby
    predicted: float    # bridged within tested limits
    unqualified: float  # estimated beyond them
    coarse: float = 0.0  # timed by the wand's code alone, to a few milliseconds
    quick: float = 0.0  # between the stretches read of a quickly timed camera


@dataclass(frozen=True)
class TimingStatus:
    kind: TimingKind
    config_id: str | None = None
    format: str | None = None
    support: SupportShares | None = None  # wand timing only
    # False for a wand timing that is only shown, being the oldest of a capture
    # that has no selected one; a trial cannot be made on it.
    selected: bool = True
    cameras_timed: int = 0  # cameras of the capture the timing covers
    cameras: int = 0        # cameras of the capture
    words: str = ""  # a wand timing's state as it is shown everywhere; empty for a record that cannot be read
    # (label, code of qualification_text.PROBLEMS or "") of the cameras that have a video but no time in the timing.
    # A camera with a manual sync in use, or that a person left out, is not among them.
    untimed: tuple[tuple[str, str], ...] = ()
    manual: tuple[ManualSync, ...] = ()  # what a person said about single cameras
    ids: dict[str, str] = field(default_factory=dict, compare=False)  # label -> camera_instances.id

    @property
    def left_out(self) -> tuple[str, ...]:
        """Labels of the cameras that a person left out."""
        return tuple(c.camera for c in self.manual if c.state == "left_out")

    @property
    def aside(self) -> str:
        """The manual syncs in use and the cameras left out, as said after a count of timed cameras."""
        return aside_words(sum(c.state == "used" for c in self.manual), self.left_out)


@dataclass(frozen=True)
class PositionsStatus:
    calibration_id: str | None  # the calibration the capture uses
    name: str | None            # what to call it
    cameras_covered: int        # cameras of the capture it places
    cameras: int
    missing: tuple[str, ...]    # labels of the cameras it does not place
    fit_px: float | None        # largest per-camera fit error; None where not recorded
    floor: bool | None          # whether it has a floor; None where not recorded
    waiting_id: str | None      # a calculated calibration of this capture not applied yet

    @property
    def usable(self) -> bool:
        return self.cameras_covered > 0


@dataclass(frozen=True)
class TrialSummary:
    trial_id: str
    name: str
    start_s: float | None
    end_s: float | None


@dataclass(frozen=True)
class CaptureStatus:
    timing: TimingStatus
    positions: PositionsStatus
    trials: tuple[TrialSummary, ...]


def capture_sync_config(conn: sqlite3.Connection, capture_id: str) -> tuple[str, str] | None:
    """(config id, format) of the capture's timing, or None without one.

    The explicit selection wins; otherwise the oldest configuration is used.
    """
    row = conn.execute(
        "SELECT c.id FROM capture_sync_selections s JOIN sync_configs c "
        "ON c.id = s.sync_config_id AND c.shot_id = s.capture_id WHERE s.capture_id = ?",
        (capture_id,),
    ).fetchone() or conn.execute(
        "SELECT id FROM sync_configs WHERE shot_id = ? ORDER BY rowid", (capture_id,)
    ).fetchone()
    if row is None:
        return None
    return row[0], SyncConfigRepository(conn)._header(row[0])[1]


def _cameras(conn: sqlite3.Connection, capture_id: str) -> dict[str, str]:
    """{camera instance id: label} of the cameras with a video in the capture."""
    return {
        row[0]: row[1] for row in conn.execute(
            "SELECT DISTINCT v.camera_instance_id, COALESCE(i.label, v.camera_instance_id) "
            "FROM capture_videos v LEFT JOIN camera_instances i ON i.id = v.camera_instance_id "
            "WHERE v.shot_id = ? ORDER BY 2", (capture_id,))
    }


def timing_status(conn: sqlite3.Connection, capture_id: str) -> TimingStatus:
    labels = _cameras(conn, capture_id)
    cameras = len(labels)
    config = capture_sync_config(conn, capture_id)
    manual = tuple(listed(conn, capture_id))
    said = dict(manual=manual, ids={label: key for key, label in labels.items()})
    if config is None:
        return TimingStatus(TimingKind.NONE, cameras=cameras, **said)
    config_id, fmt = config
    if fmt == LEGACY:
        stored = SyncConfigRepository(conn).load_legacy(config_id, consumer="capture status")
        timed = sum(video.capture_id == capture_id for video in stored.videos)
        kind = TimingKind.MANUAL if timed else TimingKind.NONE
        connected = {video.camera_id for video in stored.videos}
        untimed = tuple((label, "") for key, label in labels.items() if key not in connected) if timed else ()
        return TimingStatus(kind, config_id, fmt, cameras_timed=timed, cameras=cameras, untimed=untimed, **said)
    if fmt != POLICY:
        return TimingStatus(TimingKind.UNREADABLE, config_id, fmt, cameras=cameras, **said)
    try:
        record = wand_qualification(conn, config_id)
    except ValueError:
        record = None
    frames = Counter()
    for camera, support, count in conn.execute(
            "SELECT v.camera_instance_id, i.support, SUM(i.end_frame - i.first_frame) FROM sync_time_intervals i "
            "JOIN capture_videos v ON v.id = i.shot_video_id WHERE i.sync_config_id = ? GROUP BY 1, 2", (config_id,)):
        frames["quick" if support == "unqualified" and record and camera in record.quick else support] += count
    total = sum(frames.values())
    support = SupportShares(*(
        frames[name] / total for name in ("observed", "predicted", "unqualified", "coarse", "quick")
    )) if total else None
    in_map = [row[0] for row in conn.execute(
        "SELECT v.camera_instance_id FROM sync_map_videos m JOIN capture_videos v ON v.id = m.shot_video_id "
        "WHERE m.sync_config_id = ?", (config_id,))]
    levels = (record.camera_levels if record else None) or {}
    dealt = {c.camera_id for c in manual if c.state in ("used", "left_out")}
    untimed = tuple(
        (label, camera_problem(record.reasons, key, analysed=key in levels, left_out=record.left_out) if levels else "")
        for key, label in labels.items() if (key not in in_map or levels.get(key) == "none") and key not in dealt)
    selected = conn.execute(
        "SELECT 1 FROM capture_sync_selections WHERE capture_id = ? AND sync_config_id = ?",
        (capture_id, config_id)).fetchone() is not None
    words = "" if record is None else timing_words(
        record.status, record.camera_levels, bool(record.quick), cameras, len(record.manual), record.unwanted.values())
    return TimingStatus(TimingKind.WAND, config_id, fmt, support, selected, len(in_map), cameras, words, untimed,
                        **said)


def _calibration_in_use(conn: sqlite3.Connection, capture_id: str):
    """((id, time) or (None, None), camera instance ids it places).

    Only the capture's own link counts, because tracking reads
    ``captures.extrinsic_calibration_id``: a calibration of the same cameras
    elsewhere in the session does not give this capture camera positions.
    """
    row = conn.execute(
        "SELECT e.id, e.calibrated_at FROM captures c "
        "JOIN extrinsic_calibrations e ON e.id = c.extrinsic_calibration_id WHERE c.id = ?",
        (capture_id,)).fetchone()
    calibration = tuple(row) if row else (None, None)
    return calibration, {r[0] for r in conn.execute(
        "SELECT camera_instance_id FROM extrinsic_entries WHERE extrinsic_calibration_id = ?",
        calibration[:1])}


def positions_status(conn: sqlite3.Connection, capture_id: str) -> PositionsStatus:
    cameras = _cameras(conn, capture_id)
    (calibration_id, calibrated_at), placed = _calibration_in_use(conn, capture_id)
    candidates = list_wand_candidates(conn, capture_id)  # oldest first
    used = None if calibration_id is None else calibration_for_capture(
        conn, capture_id, calibration_id)
    waiting = None
    if candidates:
        newest = candidates[-1]
        calculated_at = conn.execute(
            "SELECT calibrated_at FROM extrinsic_calibrations WHERE id = ?",
            (newest.candidate_id,)).fetchone()[0]
        # Offered only while it is newer than the calibration in use.
        if newest.applied_at is None and not newest.in_use and (
                calibrated_at is None or calculated_at > calibrated_at):
            waiting = newest.candidate_id
    return PositionsStatus(
        calibration_id=calibration_id,
        name=used and used.name,
        cameras_covered=len(placed & cameras.keys()),
        cameras=len(cameras),
        missing=tuple(label for camera, label in cameras.items() if camera not in placed)
        if calibration_id else (),
        fit_px=used and used.fit_px,
        floor=used and used.floor,
        waiting_id=waiting,
    )


def capture_status(conn: sqlite3.Connection, capture_id: str) -> CaptureStatus:
    trials = tuple(TrialSummary(row[0], row[1] or "Unnamed trial", row[2], row[3])
                   for row in conn.execute(
                       "SELECT id, name, time_start_s, time_end_s FROM trials "
                       "WHERE capture_id = ? ORDER BY time_start_s", (capture_id,)))
    return CaptureStatus(timing_status(conn, capture_id), positions_status(conn, capture_id), trials)


def tree_label(conn: sqlite3.Connection, capture_id: str) -> str:
    """What the session tree says after a capture's name: what is missing, or a check mark."""
    timing = timing_status(conn, capture_id)
    if timing.kind is TimingKind.NONE:
        return "no timing"
    if timing.kind is TimingKind.UNREADABLE:
        return "timing cannot be read"
    if not timing.selected:
        return "no timing selected"
    if timing.untimed:
        said = sum(c.state in ("used", "left_out") for c in timing.manual)
        return f"timing {timing.cameras - len(timing.untimed) - said}/{timing.cameras}{timing.aside}"
    cameras = {key for label, key in timing.ids.items() if label not in timing.left_out}
    covered = len(_calibration_in_use(conn, capture_id)[1] & cameras)
    if not covered:
        return "no calibration"
    if covered < len(cameras):
        return f"positions {covered}/{len(cameras)}"
    return "✓"
