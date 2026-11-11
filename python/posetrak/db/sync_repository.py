# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Single loading and format-admission boundary for stored timing."""

from dataclasses import dataclass
import sqlite3

from posetrak.sync.job import ConsumerRequirements, SyncReferenceError
from posetrak.sync.legacy import SyncPoint, SyncTable
from posetrak.sync.time_map import TimeMap
from posetrak.sync.values import ParsedTimeMap, SyncLoadError

LEGACY = "legacy-anchors"
POLICY = "policy-time-map-v1"


class UnsupportedSyncFormat(SyncLoadError):
    def __init__(self, config_id, actual_format, requested_format=None, *, consumer=None):
        self.config_id = config_id
        self.actual_format = actual_format
        self.requested_format = requested_format
        self.consumer = consumer
        if consumer and requested_format == LEGACY and actual_format == POLICY:
            message = (
                f"{consumer} requires a validated native frame-index producer for policy timing"
            )
        else:
            prefix = f"{consumer}: " if consumer else ""
            message = f"{prefix}Unsupported sync configuration format {actual_format!r}"
            if requested_format:
                message += f"; expected {requested_format}"
        ValueError.__init__(self, message)
        self.code, self.path = "unsupported_format", "$.format"


@dataclass(frozen=True, slots=True)
class LegacyConfig:
    config_id: str
    capture_id: str
    anchors: tuple[SyncPoint, ...]
    fps_by_video: tuple[tuple[str, float | None], ...]
    format: str = LEGACY

    def table(self):
        return SyncTable(list(self.anchors), {video: float(fps) for video, fps in self.fps_by_video})


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    config_id: str
    capture_id: str
    configuration: ParsedTimeMap
    format: str = POLICY

    def clock(self):
        return TimeMap.from_snapshot(self.configuration)


class SyncConfigRepository:
    """Borrow a connection for a load; returned values own all their data."""

    def __init__(self, connection):
        self._connection = connection

    def _header(self, config_id):
        columns = {row[1] for row in self._connection.execute("PRAGMA table_info(sync_configs)")}
        if not columns:
            raise SyncLoadError("Missing sync configuration storage", code="missing_storage")
        fmt = "format" if "format" in columns else "'legacy-anchors'"
        row = self._connection.execute(
            f"SELECT shot_id,{fmt} FROM sync_configs WHERE id=?", (config_id,)
        ).fetchone()
        if row is None:
            raise SyncLoadError("Unknown sync configuration", code="unknown_config")
        return row[0], row[1]

    def load(self, config_id, requirements=None):
        try:
            capture, fmt = self._header(config_id)
            if fmt == LEGACY:
                return self._legacy(config_id, capture)
            if fmt == POLICY:
                return self._policy(config_id, capture, requirements or ConsumerRequirements())
            raise UnsupportedSyncFormat(config_id, fmt)
        except sqlite3.DatabaseError as error:
            raise SyncLoadError(str(error), code="invalid_storage") from error

    def load_legacy(self, config_id, *, consumer):
        if not isinstance(consumer, str) or not consumer.strip():
            raise ValueError("A legacy consumer name is required")
        try:
            capture, fmt = self._header(config_id)
            if fmt != LEGACY:
                raise UnsupportedSyncFormat(config_id, fmt, LEGACY, consumer=consumer)
            return self._legacy(config_id, capture)
        except sqlite3.DatabaseError as error:
            raise SyncLoadError(str(error), code="invalid_storage") from error

    def load_policy(self, config_id, requirements=None):
        try:
            capture, fmt = self._header(config_id)
            if fmt != POLICY:
                raise UnsupportedSyncFormat(config_id, fmt, POLICY)
            return self._policy(config_id, capture, requirements or ConsumerRequirements())
        except sqlite3.DatabaseError as error:
            raise SyncLoadError(str(error), code="invalid_storage") from error

    def _legacy(self, config_id, capture):
        rows = self._connection.execute(
            "SELECT sp.camera_instance_id,sp.shot_video_id,sp.video_frame,sp.timestamp_s,sv.actual_fps "
            "FROM sync_points sp JOIN capture_videos sv ON sv.id=sp.shot_video_id "
            "WHERE sp.sync_config_id=?",
            (config_id,),
        ).fetchall()
        anchors = tuple(SyncPoint(row[0], row[1], row[2], row[3]) for row in rows)
        fps = tuple(sorted({row[1]: row[4] for row in rows}.items()))
        return LegacyConfig(config_id, capture, anchors, fps)

    def _policy(self, config_id, capture, requirements):
        from .time_maps import _load_policy_payload

        try:
            timeline = _load_policy_payload(self._connection, config_id)
        except SyncLoadError:
            raise
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            raise SyncLoadError(str(error), code="invalid_storage") from error
        for video in timeline.videos.values():
            row = self._connection.execute(
                "SELECT shot_id,camera_instance_id,camera_mode_id,first_video_frame,last_video_frame FROM capture_videos WHERE id=?",
                (video.video_id,),
            ).fetchone()
            if (
                row is None
                or row[0] != capture
                or row[1] != video.camera_id
                or (video.mode_id is not None and row[2] != video.mode_id)
                or row[3] > 0
                or row[4] < len(video.ledger.frames) - 1
            ):
                raise SyncLoadError(
                    "Policy capture/video/camera association mismatch", code="invalid_binding"
                )
        if set(timeline.snapshot.required_capabilities) - set(requirements.capabilities):
            raise SyncLoadError(
                "Consumer lacks required timing capabilities", code="unsupported_capability"
            )
        if all(
            value is None
            for value in (
                requirements.reference_id,
                requirements.reference_kind,
                requirements.epoch_id,
            )
        ):
            return PolicyConfig(config_id, capture, timeline.snapshot)
        for video in timeline.videos.values():
            for interval in video.intervals:
                if interval.model_id is None:
                    continue
                if not any(
                    timeline.time_for_frame(timeline.address(video.video_id, n)).usable
                    for n in range(interval.first_frame, interval.end_frame)
                ):
                    continue
                model = next(m for m in video.models if m.id == interval.model_id)
                ref = model.reference
                if (
                    requirements.reference_id is not None and ref.id != requirements.reference_id
                ) or (
                    requirements.reference_kind is not None
                    and ref.kind != requirements.reference_kind
                ):
                    raise SyncReferenceError(
                        "Required physical reference mismatch", code="reference_mismatch"
                    )
                if (
                    requirements.epoch_id is not None
                    and ref.epoch.epoch_id != requirements.epoch_id
                ):
                    raise SyncReferenceError(
                        "Required emission epoch mismatch", code="epoch_mismatch"
                    )
        return PolicyConfig(config_id, capture, timeline.snapshot)
