# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""pipeline.py — the detection frame loop and the pipeline that runs it over a capture.

One loop serves every box source and pose model (design: docs/roadmap/features/detection-pipeline/
detection-pipeline-design.md, section 2). It is three stages joined by bounded queues:

1. **decode** — one thread per camera video reads frames (on that thread, or in a child process, see
   ``frame_readers``) and asks the box source to prepare them;
2. **infer** — a chain of threads, one per step, through which batches of frames from all cameras pass in
   order: *gather* takes ``batch_frames`` decoded frames from the cameras in turn, *boxes* asks the box source for their boxes and
   cuts the pose crops, *pose* runs the pose model on the crops of all persons of the batch, *keypoints* decodes the
   heatmaps, and *hands* runs the hand pass if enabled;
3. **write** — the thread that called :meth:`DetectionLoop.run` writes the rows (the database connection belongs
   to it) and reports progress.

The infer steps are separate threads so that the CPU work of one batch (crops, heatmap decoding, hand crop
planning) runs while the GPU computes another, and so that the model calls of different steps (person detector,
pose model, hand models) can be on the GPU at the same time: with one thread doing all of it in turn the GPU idles
during every CPU step and every call's launch and copy overhead. Each step is one thread, so batches leave every
step, and reach the writer, in the order they were gathered, and a box source's per-camera state (a tracker) sees
each camera's frames in order. Threads, not processes: the model calls and OpenCV release the GIL, and a frame
(25 MB at 4K) is shared instead of copied.

Coordinates are in original (distorted) pixel space throughout.
"""
from __future__ import annotations

import json
import logging
import queue
import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable

from posetrak.detection import stage_timing as st
from posetrak.detection.backends import PersonDetection, PersonDetector, PoseEstimator, PoseResult
from posetrak.detection.box_sources import BoxSource, FrameWork, MaskCoverage
from posetrak.detection.frame_readers import FrameReader, get_reader
from app.pose.db_cache import DetectionBatchWriter, create_detection_run, mark_run_complete
from posetrak.sync.legacy import SyncPoint, SyncTable

_log = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]  # done, total, camera_id

#: How the decode producers run unless the caller chooses (see ``frame_readers``).
DEFAULT_DECODE_MODE = "thread"


@dataclass
class CameraInfo:
    shot_video_id: str
    camera_instance_id: str
    file_path: str
    actual_fps: float
    ref_frame: int          # sync anchor frame number
    ref_timestamp_s: float  # sync anchor global time
    # Human-readable camera label (e.g. "gopro-11_mini_01") for progress/log
    # messages -- camera_instance_id is a UUID, not something a user reading
    # a progress bar can identify a camera by. Defaults to "" (not the UUID
    # itself) so call sites that never display it don't need updating;
    # _load_cameras() below always sets a real value.
    label: str = ""


@dataclass
class CameraJob:
    """One camera's frames to process: ``[first_frame, last_frame)`` of its video."""

    cam: CameraInfo
    first_frame: int
    last_frame: int
    frame_count: int | None = None  # frames the reader yields, when it skips some frames of the range


@dataclass
class PipelineResult:
    detection_run_id: str
    cameras_processed: list[str] = field(default_factory=list)
    frames_processed: int = 0
    status: str = "complete"
    #: Per camera label, for a run whose boxes came from segmentation masks; empty otherwise.
    mask_coverage: dict[str, MaskCoverage] = field(default_factory=dict)

    def mask_coverage_summary(self) -> str | None:
        """How many frames got no box from the masks, in one line; None when the boxes were not from masks."""
        if not self.mask_coverage:
            return None
        parts = [f"{label}: {c.no_mask} without a mask, {c.no_person} with no person in the mask, of {c.frames}"
                 for label, c in sorted(self.mask_coverage.items())]
        return ("Frames without a box from the segmentation (no detections or keypoints are stored for them) - "
                + "; ".join(parts) + ".")


class _Done:
    """Marks the end of a stream of frames (of one camera in the decode queue, of the run in the write queue)."""


@dataclass
class _Written:
    work: FrameWork
    detections: list[PersonDetection]
    poses: list[PoseResult]
    hands: dict[int, list]           # track_id -> (region_type, hand_kp, noise_scale) rows


@dataclass
class _Batch:
    """Frames of all cameras passing through the infer steps together, and what each step has added."""

    works: list[FrameWork]
    detections: dict[int, list[PersonDetection]] = field(default_factory=dict)  # id(work) -> its persons
    todo: list[tuple[FrameWork, list[PersonDetection]]] = field(default_factory=list)  # frames with persons
    prepared: Any = None             # the estimator's prepared crops (``prepare_batch``), or None
    maps: Any = None                 # the estimator's model outputs (``infer_batch``)
    poses: list[list[PoseResult]] = field(default_factory=list)  # per entry of ``todo``


class DetectionLoop:
    """The three-stage frame loop over a list of cameras, writing into an existing detection run."""

    def __init__(
        self,
        session: sqlite3.Connection,
        run_id: str,
        box_source: BoxSource,
        estimator: PoseEstimator,
        *,
        hand_pass=None,
        reader: FrameReader | None = None,
        batch_frames: int = 6,
        queue_frames: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._session, self._run_id = session, run_id
        self._box_source, self._estimator, self._hand_pass = box_source, estimator, hand_pass
        if callable(getattr(hand_pass, "choose_detector", None)):
            hand_pass.choose_detector(box_source)
        self._reader = reader or get_reader(DEFAULT_DECODE_MODE)
        self._batch_frames, self._queue_frames = batch_frames, queue_frames
        self._stop = stop_event or threading.Event()
        self._abort = threading.Event()      # an error in one stage: the others stop too
        self._closed = threading.Event()     # the writer has left: nobody reads the write queue any more
        self._errors: list[BaseException] = []
        self._infer_threads: list[threading.Thread] = []   # the infer steps, first (gather) to last

    # -- queues ------------------------------------------------------------

    def _halted(self) -> bool:
        return self._stop.is_set() or self._abort.is_set()

    def _put(self, q: queue.Queue, item: Any) -> bool:
        """Put with a periodic look at the stop event; False if the loop is stopping."""
        while not self._halted():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _get(self, q: queue.Queue) -> Any:
        """Get with a periodic look at the stop event.

        Args:
            q: The queue to read.

        Returns:
            The next item, or None if the loop is stopping.
        """
        while not self._halted():
            try:
                return q.get(timeout=0.2)
            except queue.Empty:
                continue
        return None

    def _put_end(self, q: queue.Queue, consumer: threading.Thread | None) -> None:
        """Put an end marker even while stopping: the consumer of *q* keeps draining it until it has them all.

        Gives up when nobody reads *q* any more: *consumer* (the thread that reads it) has ended, or, when *q* is
        the writer's queue (*consumer* None), the writer has left. An infer step still drains its inbox after the
        writer has left, so it must get its end marker then too.
        """
        while True:
            try:
                q.put(_Done(), timeout=0.2)
                return
            except queue.Full:
                if not consumer.is_alive() if consumer is not None else self._closed.is_set():
                    return

    # -- stages ------------------------------------------------------------

    def _decode(self, job: CameraJob, out: queue.Queue) -> None:
        cam = job.cam
        try:
            self._box_source.start_camera(cam, job.first_frame, job.last_frame)
            frames = st.timed_iter("decode", self._reader(cam.file_path, job.first_frame, job.last_frame))
            for frame, img in frames:
                if self._halted():
                    break
                if self._box_source.wants(cam, frame):
                    work = FrameWork(cam, frame, img, self._box_source.prepare(cam, frame, img))
                else:
                    work = FrameWork(cam, frame, None)
                if not self._put(out, work):
                    break
        except BaseException as exc:
            _log.exception("decode of %s failed", cam.file_path)
            self._errors.append(exc)
            self._abort.set()
        finally:
            self._put_end(out, self._infer_threads[0] if self._infer_threads else None)

    def _gather(self, decoded: list[queue.Queue], out: queue.Queue, consumer: threading.Thread) -> None:
        """First infer step: batches of ``batch_frames`` decoded frames, taken from the cameras in turn.

        Each camera has its own queue, and the frames are taken one per camera in camera order, skipping the
        cameras whose video has ended; a batch is always full until the last one. So the same frames always form
        the same batches, however fast each decoder and step runs. That matters because a model call's numbers
        depend on its batch size and on the other inputs in it: a crop's keypoints differ by a fraction of a pixel
        (and, at an ambiguous heatmap peak, jump) with another batch composition, and a run must repeat exactly.
        Decoding is several times faster than inference, so waiting for a given camera costs nothing.
        Each camera's reader must deliver frames while the other cameras' readers wait on their full queues: readers
        that take turns would leave the gather waiting for a camera that cannot start. Once the loop is stopping
        the gather stops waiting.

        Args:
            decoded: The decoders' queues, in camera order.
            out: The queue of the next step.
            consumer: The thread that reads *out*.
        """
        try:
            live, pending = list(decoded), []
            while live:
                for q in list(live):
                    with st.stage("wait/gather"):
                        item = self._get(q)
                    if item is None:            # stopping: a camera it waits for may never deliver
                        return
                    if isinstance(item, _Done):
                        live.remove(q)
                        continue
                    pending.append(item)
                    if len(pending) == self._batch_frames:
                        if not self._halted():
                            with st.stage("wait/gather_put"):
                                self._put(out, _Batch(pending))
                        pending = []
            if pending and not self._halted():
                self._put(out, _Batch(pending))
        except BaseException as exc:
            _log.exception("inference failed")
            self._errors.append(exc)
            self._abort.set()
        finally:
            self._put_end(out, consumer)

    def _step(self, name: str, fn: Callable[[_Batch], Any], inbox: queue.Queue, out: queue.Queue,
              consumer: threading.Thread | None) -> None:
        """An infer step: applies *fn* to every batch of *inbox* in order and passes the result on.

        Once the loop is stopping it takes the batches without working on them, until the end marker. After an
        error it ends; the step before it then stops waiting on the full queue (see :meth:`_put_end`).
        """
        try:
            while True:
                with st.stage(f"wait/{name}"):
                    item = inbox.get()
                if isinstance(item, _Done):
                    break
                if not self._halted():
                    result = fn(item)
                    with st.stage(f"wait/{name}_put"):
                        self._put(out, result)
        except BaseException as exc:
            _log.exception("inference step %s failed", name)
            self._errors.append(exc)
            self._abort.set()
        finally:
            self._put_end(out, consumer)

    def _boxes(self, batch: _Batch) -> _Batch:
        """The persons of each frame of *batch*, and the estimator's crops of them."""
        wanted = [w for w in batch.works if w.image is not None]
        if wanted:
            batch.detections = dict(zip((id(w) for w in wanted), self._box_source.detect(wanted)))
        batch.todo = [(w, batch.detections[id(w)]) for w in wanted if batch.detections[id(w)]]
        prepare = getattr(self._estimator, "prepare_batch", None)
        if batch.todo and prepare is not None:
            batch.prepared = prepare([(w.image, d) for w, d in batch.todo])
        return batch

    def _pose(self, batch: _Batch) -> _Batch:
        """The model outputs of the crops of *batch*; the poses themselves for an estimator without steps."""
        if not batch.todo:
            return batch
        if batch.prepared is not None:
            batch.maps = self._estimator.infer_batch(batch.prepared)
        else:
            batch.poses = self._estimator.estimate_batch([(w.image, d) for w, d in batch.todo])
        return batch

    def _keypoints(self, batch: _Batch) -> _Batch:
        """The poses of *batch* from its model outputs."""
        if batch.prepared is not None:
            batch.poses = self._estimator.finish_batch(batch.prepared, batch.maps)
            batch.prepared = batch.maps = None
        return batch

    def _hands(self, batch: _Batch) -> list[_Written]:
        """The hand rows of the poses of *batch*, and the rows of every frame for the writer."""
        pose_of = {id(w): p for (w, _), p in zip(batch.todo, batch.poses)}
        hands: dict[int, dict[int, list]] = {}
        if self._hand_pass is not None and batch.todo:
            jobs = [(w.image, r.keypoints, id(w), r.track_id) for (w, _), p in zip(batch.todo, batch.poses) for r in p]
            rows = self._hand_pass.refine([(img, kp) for img, kp, _, _ in jobs])
            for (_, _, key, track_id), hand_rows in zip(jobs, rows):
                if hand_rows:
                    hands.setdefault(key, {})[track_id] = hand_rows
        return [_Written(w, batch.detections.get(id(w), []), pose_of.get(id(w), []), hands.get(id(w), {}))
                for w in batch.works]

    def _start_infer(self, decoded: list[queue.Queue], written: queue.Queue) -> None:
        """Start the infer steps, last first so that each knows the thread that reads its output."""
        steps = [("boxes", self._boxes), ("pose", self._pose), ("keypoints", self._keypoints), ("hands", self._hands)]
        threads: list[threading.Thread] = []
        out, consumer = written, None
        for name, fn in reversed(steps):
            inbox: queue.Queue = queue.Queue(1)
            thread = threading.Thread(target=self._step, args=(name, fn, inbox, out, consumer),
                                      name=f"detect-{name}", daemon=True)
            threads.insert(0, thread)
            out, consumer = inbox, thread
        threads.insert(0, threading.Thread(target=self._gather, args=(decoded, out, consumer),
                                           name="detect-gather", daemon=True))
        self._infer_threads = threads
        for thread in threads:
            thread.start()

    # -- run ---------------------------------------------------------------

    def run(
        self,
        jobs: Sequence[CameraJob],
        on_progress: ProgressCallback | None = None,
        on_camera_done: Callable[[int, int], None] | None = None,
    ) -> int:
        """Process *jobs*; returns the number of frames written. Stops early, without error, when stopped."""
        jobs = list(jobs)
        if not jobs:
            return 0
        width = self._estimator.input_size[1]
        candidates = getattr(self._estimator, "candidates", None)
        writers = {j.cam.shot_video_id: DetectionBatchWriter(self._session, self._run_id, j.cam.shot_video_id, width,
                                                             candidates=candidates)
                   for j in jobs}
        totals = {j.cam.shot_video_id: max(1, j.frame_count or j.last_frame - j.first_frame) for j in jobs}
        done = dict.fromkeys(totals, 0)
        per_camera = max(2, (self._queue_frames or 2 * len(jobs)) // len(jobs))
        decoded = [queue.Queue(per_camera) for _ in jobs]    # one per camera, see _gather
        written: queue.Queue = queue.Queue(2)        # batches: lists of _Written
        self._errors = []
        self._abort.clear()
        self._closed.clear()
        self._start_infer(decoded, written)
        decoders = [threading.Thread(target=self._decode, args=(j, decoded[i]), name=f"detect-decode-{i}", daemon=True)
                    for i, j in enumerate(jobs)]
        for t in decoders:
            t.start()
        cameras_done, frames = 0, 0
        try:
            while True:
                with st.stage("wait/write"):
                    batch = written.get()
                if isinstance(batch, _Done):
                    break
                for item in batch:
                    work = item.work
                    svid = work.cam.shot_video_id
                    writer = writers[svid]
                    if item.detections:
                        writer.add_frame(work.video_frame, item.detections, item.poses, self._box_source.name,
                                         work.image)
                        for track_id, rows in item.hands.items():
                            writer.add_hand_rows(work.video_frame, track_id, rows)
                    done[svid] += 1
                    frames += 1
                    if on_progress:
                        on_progress(done[svid], totals[svid], work.cam.label or work.cam.camera_instance_id)
                    if done[svid] == totals[svid] and on_camera_done:
                        cameras_done += 1
                        on_camera_done(cameras_done, len(jobs))
        finally:
            self._abort.set()
            self._closed.set()
            for t in decoders:
                t.join(10.0)
            for t in self._infer_threads:
                t.join(10.0)
            for writer in writers.values():
                writer.finalise()
            recompute_track_spans(self._session, self._run_id, list(writers))
        if self._errors:
            raise self._errors[0]
        return frames


def recompute_track_spans(session: sqlite3.Connection, run_id: str, shot_video_ids: Sequence[str]) -> None:
    """Set each track's first and last frame from all its detections in the run, whatever part this call wrote."""
    for svid in shot_video_ids:
        for row in session.execute(
            "SELECT track_id, MIN(video_frame) AS first_f, MAX(video_frame) AS last_f FROM person_detections"
            " WHERE detection_run_id=? AND shot_video_id=? GROUP BY track_id", (run_id, svid),
        ).fetchall():
            session.execute(
                "UPDATE person_tracks SET first_frame=?, last_frame=?"
                " WHERE detection_run_id=? AND shot_video_id=? AND track_id=?",
                (row[1], row[2], run_id, svid, row[0]),
            )
    session.commit()


def run_config(box_source: BoxSource, estimator: PoseEstimator, hand_pass, decode_mode: str, batch_frames: int) -> dict:
    """The options of a run, as stored in ``detection_runs.config_json``.

    Args:
        box_source: The run's box source.
        estimator: The run's pose estimator.
        hand_pass: The hand pass, or None; it takes the box source's choice of hand detector
            (``choose_detector``), and its ``options()``, when it has them, go under ``hand_pass_options``.
        decode_mode: How the frames are decoded (``frame_readers``).
        batch_frames: Frames per batch of the infer steps.

    Returns:
        The options, JSON-serialisable.
    """
    config = {
        "box_source": {"name": box_source.name, **box_source.options()},
        "estimator": estimator.options(),
        "hand_pass": hand_pass is not None,
        "decode_mode": decode_mode,
        "batch_frames": batch_frames,
    }
    if callable(getattr(hand_pass, "choose_detector", None)):
        hand_pass.choose_detector(box_source)
    hand_options = getattr(hand_pass, "options", None)
    if callable(hand_options):
        config["hand_pass_options"] = hand_options()
    candidates = getattr(estimator, "candidates", None)
    if candidates is not None:
        config["candidates"] = candidates.to_config()
    return config


def record_run_options(session: sqlite3.Connection, run_id: str, box_source: BoxSource, config: dict) -> None:
    """Store *config* and the box source's run inputs on a run that was created without them.

    A run that already has options keeps them (several jobs may write into one run); a run input already set is kept.
    """
    session.execute("UPDATE detection_runs SET config_json = ? WHERE id = ? AND config_json IS NULL",
                    (json.dumps(config), run_id))
    for column, value in box_source.run_inputs().items():
        session.execute(f"UPDATE detection_runs SET {column} = ? WHERE id = ? AND {column} IS NULL", (value, run_id))
    session.commit()


class DetectionPipeline:
    """Run person detection and pose estimation for all cameras in a shot.

    Creates the detection run, runs :class:`DetectionLoop` over the cameras, writes results directly to the session
    DB and marks the run complete or failed. No intermediate files are created. The boxes come from *box_source*
    (or, for callers that have a YOLOX detector, from *detector*, which is wrapped in a
    :class:`~posetrak.detection.box_sources.YoloxBoxSource`).
    """

    def __init__(
        self,
        session: sqlite3.Connection,
        shot_id: str,
        sync_config_id: str,
        time_start_s: float,
        time_end_s: float,
        detector: PersonDetector | None = None,
        estimator: PoseEstimator | None = None,
        *,
        box_source: BoxSource | None = None,
        hand_pass=None,
        decode_mode: str | None = None,
        trial_id: str | None = None,
        stop_event: threading.Event | None = None,
        batch_frames: int = 6,
    ) -> None:
        if box_source is None and detector is not None:
            from posetrak.detection.box_sources import YoloxBoxSource

            box_source = YoloxBoxSource(detector)
        self._session = session
        self._shot_id = shot_id
        self._sync_config_id = sync_config_id
        self._time_start_s = time_start_s
        self._time_end_s = time_end_s
        self._box_source = box_source
        self._estimator = estimator
        self._hand_pass = hand_pass
        self._decode_mode = decode_mode or DEFAULT_DECODE_MODE
        self._trial_id = trial_id
        self._batch_frames = batch_frames
        self._stop_event = stop_event or threading.Event()
        from posetrak.db.db import check_video_calibration_orientation
        from posetrak.db.detection_producers import prepare_marker_job
        from posetrak.db.recording_policy import RecordingPolicyConfig

        self._native_job = prepare_marker_job(session, shot_id, sync_config_id)
        seg_run_id = getattr(box_source, "seg_quality_run_id", None)
        if seg_run_id is not None:
            from posetrak.db.seg_revisions import FrameIdentity, require_frame_identity

            require_frame_identity(
                session, seg_run_id,
                FrameIdentity.VIDEO_INDEX if self._native_job is None else FrameIdentity.NATIVE_ORDINAL,
            )
        if self._native_job is None:
            self._cameras, self._sync_table = self._load_cameras()
        else:
            if isinstance(self._native_job.policy, RecordingPolicyConfig):
                raise ValueError("Policy pose detection currently requires single-file camera sources")
            if decode_mode not in (None, "thread"):
                raise ValueError("Policy pose detection requires the native threaded reader")
            self._cameras = self._load_native_cameras()
            self._sync_table = None
        for camera in self._cameras:
            check_video_calibration_orientation(session, camera.shot_video_id, camera.file_path)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    @property
    def cameras(self) -> list[CameraInfo]:
        return self._cameras

    def run_config(self) -> dict:
        """The options of this run, as stored in ``detection_runs.config_json``."""
        return run_config(self._box_source, self._estimator, self._hand_pass, self._decode_mode, self._batch_frames)

    def run(
        self,
        on_progress: ProgressCallback | None = None,
        on_camera_done: Callable[[int, int], None] | None = None,
        on_prepare: Callable[[str, str], None] | None = None,
    ) -> PipelineResult:
        """Create the run and process every camera.

        On policy timing the frame list of each source video is established before the run is created, from a
        stored verified index, from its packets or by decoding the file in full. *on_prepare* is called with (camera label,
        text saying what is happening) during that.
        """
        box_source, estimator = self._box_source, self._estimator
        native = self._prepare_native_sources(on_prepare) if self._native_job is not None else None
        run_id = create_detection_run(
            self._session,
            shot_id=self._shot_id,
            sync_config_id=self._sync_config_id,
            time_start_s=self._time_start_s,
            time_end_s=self._time_end_s,
            detector_model=box_source.name,
            pose_model=estimator.name,
            trial_id=self._trial_id,
            detector_version=getattr(box_source, "version", ""),
            pose_version=getattr(estimator, "version", ""),
            detector_conf=getattr(box_source, "conf", 0.3),
            pose_conf_threshold=0.3,
            pose_input_width=estimator.input_size[1],   # (H, W) → W
            pose_input_height=estimator.input_size[0],
            config_json=json.dumps(self.run_config()),
            **box_source.run_inputs(),
        )

        result = PipelineResult(detection_run_id=run_id)
        try:
            if native is not None:
                from posetrak.db.detection_producers import DetectionProducerRepository
                repository = DetectionProducerRepository(self._session)
                with self._session:
                    for _, index, _ in native.values():
                        repository.register(run_id, self._native_job, index)

            jobs = []
            for cam in self._cameras:
                count = None
                if native is None:
                    first, last = self._frame_range(cam)
                else:
                    if cam.file_path not in native:
                        continue
                    _, _, ordinals = native[cam.file_path]
                    first, last, count = ordinals[0], ordinals[-1] + 1, len(ordinals)
                _log.info("run: %s (%s)  file=%s  frames %d–%d  fps=%.2f",
                          cam.label or cam.camera_instance_id, cam.camera_instance_id, cam.file_path,
                          first, last, cam.actual_fps)
                jobs.append(CameraJob(cam, first, last, count))
            loop = DetectionLoop(
                self._session, run_id, box_source, estimator, hand_pass=self._hand_pass,
                reader=get_reader(self._decode_mode) if native is None else self._native_reader(native),
                batch_frames=self._batch_frames, stop_event=self._stop_event,
            )
            result.frames_processed = loop.run(jobs, on_progress, on_camera_done)
            result.cameras_processed = [j.cam.camera_instance_id for j in jobs]
            coverage = getattr(box_source, "coverage", {})
            result.mask_coverage = {j.cam.label or j.cam.camera_instance_id: coverage[j.cam.shot_video_id]
                                    for j in jobs if j.cam.shot_video_id in coverage}
            result.status = "failed" if self._stop_event.is_set() else "complete"
            mark_run_complete(self._session, run_id, result.status)
        except Exception:
            mark_run_complete(self._session, run_id, "failed")
            raise
        return result

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _load_native_cameras(self):
        cameras = []
        for source in self._native_job.sources:
            row = self._session.execute(
                "SELECT v.actual_fps, c.label FROM capture_videos v "
                "JOIN camera_instances c ON c.id = v.camera_instance_id WHERE v.id = ?",
                (source.video_id,),
            ).fetchone()
            cameras.append(CameraInfo(source.video_id, source.camera_id, source.path,
                                      float(row[0] or 30), 0, 0.0, row[1]))
        return cameras

    def _prepare_native_sources(self, on_prepare=None):
        from posetrak.analysis.native_source import NativeSource, scan_all
        from posetrak.analysis.video_index import SessionIndexProvider
        from posetrak.db.detection_producers import DetectionProducerRepository
        from posetrak.sync.policy_frames import camera_timing, detection_ordinals

        repository = DetectionProducerRepository(self._session)
        clock = self._native_job.policy.clock()
        planned = {}
        for camera in self._cameras:
            if camera.file_path in planned:
                raise ValueError("Policy pose detection requires distinct camera source paths")
            label = camera.label or camera.camera_instance_id
            ordinals = detection_ordinals(camera_timing(clock, camera.shot_video_id), label,
                                          self._time_start_s, self._time_end_s)
            planned[camera.file_path] = (camera, ordinals)

        planned = {path: plan for path, plan in planned.items() if plan[1]}
        if not planned:
            raise ValueError("No policy frames in the requested shared-time interval")
        ledgers = {video.video_id: video.ledger for video in self._native_job.policy.configuration.videos}
        readers = [NativeSource(path, camera.shot_video_id, cancelled=self._stop_event.is_set,
                                index_provider=SessionIndexProvider(self._session),
                                timing_ledger=ledgers[camera.shot_video_id])
                   for path, (camera, _) in planned.items()]
        labels = {camera.shot_video_id: camera.label for camera, _ in planned.values()}

        def say(source, text):
            if on_prepare:
                on_prepare(labels[source.video_id], text)

        sources = {}
        for (path, (_, ordinals)), source, index in zip(planned.items(), readers, scan_all(readers, report=say)):
            repository.verify_index(self._native_job, index)
            sources[path] = (source, index, ordinals)
            say(source, "waiting for frames")
        return sources

    @staticmethod
    def _native_reader(sources):
        from contextlib import closing

        def read(path, first, end):
            source, index, ordinals = sources[path]
            # One reader per camera runs at the same time on its own thread. A reader that owns OpenCV's pool holds
            # a process-wide lock for its whole read, which would let one camera decode at a time; the loop gathers
            # its batches one frame per camera, so it would wait forever for a camera that cannot start.
            with closing(source.selected(index, ordinals, own_opencv_pool=False)) as frames:
                for frame in frames:
                    yield frame.reference.ordinal, frame.image.bgr()
        return read

    def _load_cameras(self) -> tuple[list[CameraInfo], SyncTable]:
        """Load shot videos and build a SyncTable from all sync points."""
        from posetrak.db.sync_repository import SyncConfigRepository
        legacy_timing = SyncConfigRepository(self._session).load_legacy(
            self._sync_config_id,
            consumer='OpenCV detection producer',
        )
        sp_rows = legacy_timing.records(
            (
                ('shot_video_id', 'shot_video_id'),
                ('video_frame', 'video_frame'),
                ('timestamp_s', 'timestamp_s'),
                ('actual_fps', 'actual_fps'),
            ),
            capture_id=self._shot_id,
            order_by=('shot_video_id', 'video_frame'),
        )

        sync_points: list[SyncPoint] = []
        fps_by_video: dict[str, float] = {}
        # First sync point per video used as the single-anchor fallback in CameraInfo
        anchor_by_video: dict[str, tuple[int, float]] = {}
        for r in sp_rows:
            svid = r["shot_video_id"]
            sync_points.append(SyncPoint(
                camera_instance_id=svid,
                shot_video_id=svid,
                video_frame=int(r["video_frame"]),
                timestamp_s=float(r["timestamp_s"]),
            ))
            fps_by_video.setdefault(svid, float(r["actual_fps"] or 30.0))
            if svid not in anchor_by_video:
                anchor_by_video[svid] = (int(r["video_frame"]), float(r["timestamp_s"]))

        sync_table = SyncTable(sync_points, fps_by_video)

        cam_rows = self._session.execute('SELECT sv.id, sv.camera_instance_id, sv.file_path, sv.actual_fps,       COALESCE(ci.label, sv.camera_instance_id) AS camera_label FROM capture_videos sv LEFT JOIN camera_instances ci ON ci.id = sv.camera_instance_id WHERE sv.id IN (' + (",".join("?" for _ in legacy_timing.video_ids()) or "NULL") + ')   AND sv.shot_id = ? ORDER BY sv.camera_instance_id', (*legacy_timing.video_ids(), self._shot_id)).fetchall()

        cameras = []
        for row in cam_rows:
            svid = row["id"]
            fps = float(row["actual_fps"] or 30.0)
            ref_frame, ref_ts = anchor_by_video.get(svid, (0, 0.0))
            cameras.append(CameraInfo(
                shot_video_id=svid,
                camera_instance_id=row["camera_instance_id"],
                file_path=row["file_path"],
                actual_fps=fps,
                ref_frame=ref_frame,
                ref_timestamp_s=ref_ts,
                label=row["camera_label"],
            ))

        _log.info(
            "_load_cameras: shot=%s sync=%s → %d cameras, %d sync points",
            self._shot_id, self._sync_config_id, len(cameras), len(sp_rows),
        )
        if not cameras:
            _log.warning(
                "_load_cameras: no cameras found — check that sync_points exist "
                "for sync_config_id=%s and shot_id=%s",
                self._sync_config_id, self._shot_id,
            )
        return cameras, sync_table

    def _frame_range(self, cam: CameraInfo) -> tuple[int, int]:
        """Convert global time range to (first_frame, last_frame_exclusive).

        Uses the SyncTable (piecewise-linear interpolation through all sync
        points) when available; falls back to single-anchor + fps extrapolation
        only when the SyncTable has no data for this camera.
        """
        first = self._sync_table.lookup(self._time_start_s, cam.shot_video_id)
        last = self._sync_table.lookup(self._time_end_s, cam.shot_video_id)
        if first is None or last is None:
            _log.warning(
                "_frame_range: no sync data for %s — falling back to fps extrapolation",
                cam.shot_video_id,
            )
            fps = cam.actual_fps
            first = cam.ref_frame + int((self._time_start_s - cam.ref_timestamp_s) * fps)
            last = cam.ref_frame + int((self._time_end_s - cam.ref_timestamp_s) * fps)
        first = max(0, first)
        return first, last
