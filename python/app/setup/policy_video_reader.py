# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Exact policy-bound object review without FPS seeking or file-key aliases."""
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
import threading
import uuid

from PySide6.QtCore import QThread, Signal

from posetrak.analysis.native_source import NativeSource, NativeIndex, NativeView, source_hash
from posetrak.analysis.native_video import FrameIdentity
from posetrak.analysis.recording_source import RecordingSource, RecordingScan
from posetrak.sync.recording import require
from posetrak.sync.recording_clock import RecordingClock


@dataclass(frozen=True, slots=True)
class ReviewOwner:
    kind: str
    id: str
    index_space_id: str
    image_transform_id: str
    camera_id: str


@dataclass(frozen=True, slots=True)
class ReviewSource:
    owner: ReviewOwner
    clock: object
    sources: tuple
    indexes: tuple

    def ordinal_at_time(self, seconds):
        estimate = self.clock.frame_at_time(seconds)
        if not estimate.usable:
            return None
        return (estimate.address.ordinal if isinstance(self.clock, RecordingClock)
                else estimate.producer_ordinal)

    def read(self, ordinal, region=None, *, cancelled=lambda: False):
        if isinstance(self.clock, RecordingClock):
            index = self.clock.index
            index.address(ordinal)
            source = RecordingSource(self.sources, index.recording.capture_id,
                                     self.owner.camera_id, cancelled=cancelled)
            with closing(source.selected(RecordingScan(index, self.indexes), (ordinal,))) as frames:
                copied = None
                for frame in frames:
                    copied = frame.native_frame.image.bgr(region).copy()
                    native = frame.native_frame.reference
            require(copied is not None, 'Exact recording frame unavailable', 'source_mismatch')
        else:
            video, path = self.sources[0]
            source = NativeSource(path, video, cancelled=cancelled)
            with closing(source.selected(self.indexes[0], (ordinal,))) as frames:
                copied = None
                for frame in frames:
                    copied = frame.image.bgr(region).copy()
                    native = frame.reference
            require(copied is not None, 'Exact native frame unavailable', 'source_mismatch')
            expected = self.indexes[0].ledger.source_sha256
            require(source_hash(path, cancelled, expected) == expected,
                    'Review source changed during decode', 'source_mismatch')
        copied.flags.writeable = False
        return copied, native


def review_sources(connection, job):
    """Bind immutable native image inputs on the UI thread; workers never use SQL."""
    from posetrak.db.recording_policy import RecordingSyncJob
    configuration = job.configuration
    by_camera = {}
    for producer in job.producers:
        by_camera.setdefault(producer.camera_id, []).append(producer)
    result = []
    for camera, children in sorted(by_camera.items()):
        clock = (job.clock_for_camera(camera) if isinstance(job, RecordingSyncJob)
                 else job.bind_video(children[0].video_id))
        if isinstance(clock, RecordingClock):
            ordered = tuple(c.source_video_id for c in clock.index.recording.chapters)
            owner_id, space, kind = clock.index.recording.id, clock.index.recording.index_space_id, 'recording'
        else:
            ordered = (children[0].video_id,)
            owner_id, space, kind = ordered[0], children[0].index_space_id, 'file'
        sources, indexes = [], []
        for video in ordered:
            ledger = next(v.ledger for v in configuration.videos if v.video_id == video)
            row = connection.execute(
                'SELECT v.file_path,m.width_px,m.height_px FROM capture_videos v '
                'JOIN camera_modes m ON m.id=v.camera_mode_id WHERE v.id=?', (video,)).fetchone()
            require(row is not None and row[0], 'Missing policy review source', 'source_mismatch')
            identities = tuple(FrameIdentity(video, f.ordinal, f.pts, Fraction(f.time_base),
                                            row[1], row[2], pts_segment=f.pts_segment)
                               for f in ledger.frames)
            indexes.append(NativeIndex(video, ledger, NativeView(row[1], row[2], ledger.transform_id), identities))
            sources.append((video, row[0]))
        result.append(ReviewSource(ReviewOwner(kind, owner_id, space, indexes[0].view.transform_id, camera),
                                  clock, tuple(sources), tuple(indexes)))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class ReviewReply:
    owner: ReviewOwner
    generation: str
    serial: int
    ordinal: int
    region: tuple | None
    native: FrameIdentity
    image: object


@dataclass(frozen=True, slots=True)
class ReviewFailure:
    owner: ReviewOwner
    generation: str
    serial: int
    reason: str


class PolicyFrameReader(QThread):
    """Coalesced exact requests; replies include owner, view, crop and generation."""
    frame_ready = Signal(object)
    failed = Signal(object)

    def __init__(self, source, parent=None):
        super().__init__(parent)
        self.source = source
        self._generation = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._pending = None
        self._serial = 0
        self._stop = False

    def request(self, ordinal, region=None):
        with self._lock:
            self._serial += 1
            self._pending = (self._serial, ordinal, region)
            self._event.set()
            return self._serial

    def is_current(self, reply):
        with self._lock:
            return (not self._stop and reply.owner == self.source.owner
                    and reply.generation == self._generation and reply.serial == self._serial
                    and (not isinstance(reply, ReviewReply)
                         or self._pending == (reply.serial,reply.ordinal,reply.region)))

    def shutdown(self):
        with self._lock:
            self._stop = True
        self._event.set()
        self.wait(2000)

    def run(self):
        while True:
            self._event.wait()
            self._event.clear()
            with self._lock:
                if self._stop:
                    return
                request = self._pending
            if request is None:
                continue
            serial, ordinal, region = request

            def cancelled():
                with self._lock:
                    return self._stop or serial != self._serial

            try:
                image, native = self.source.read(ordinal, region, cancelled=cancelled)
                if not cancelled():
                    self.frame_ready.emit(ReviewReply(self.source.owner, self._generation,
                        serial, ordinal, region, native, image))
            except InterruptedError:
                continue
            except (OSError, ValueError) as error:
                if not cancelled():
                    self.failed.emit(ReviewFailure(self.source.owner, self._generation,
                        serial, str(error)))
