# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""marker_pipeline.py — ArUco marker and reflective-dot detection pipeline.

See docs/roadmap/features/marker-based-mocap/marker-mocap-design.md §7.1.
Structurally parallel to ``pipeline.py``'s person ``DetectionPipeline``,
but for coded (ArUco) markers on a rigid prop.

Two ways to drive ``MarkerDetectionPipeline``, both writing the fixed-slot
corner blob described in the design doc's §4.1 to ``detection_keypoints``
via ``db_cache.MarkerKeypointWriter`` (detector-agnostic -- it only
consumes ``FiducialDetection`` objects, so it works unchanged either way):

- **Standalone**: pass ``marker_ids`` + a single
  ``dictionary`` directly, no ``capture_objects``/``marker_body_definitions``
  involved -- a plain ``ArucoDetector`` does the detecting. This is what a
  script or test drives without any GUI or registered marker body existing.
- **Marker-body-driven** (the GUI path): pass a
  ``rig_config`` (an ``app.setup.fiducial_markers.MarkerRigConfig``, e.g.
  from ``load_pipeline_for_capture_object`` below) -- a ``MarkerRigDetector``
  does the detecting instead, which additionally handles a body spanning
  more than one ArUco dictionary and filters out any marker not actually
  part of this body, such as a tag from a different object in the same
  scene (marker-mocap-algorithms.md §1.1). ``marker_ids`` is derived from the
  config, not given directly.

Either mode can skip coded-marker detection altogether (``detect_coded=False``)
and run only the reflective-dot detector, for props and persons that carry no
coded marker. No ``markers`` rows are written for such a run.

Either mode can additionally run anonymous reflective-dot blob detection
per camera (see ``__init__``'s ``detect_dots_for_cameras``) -- an
orthogonal, opt-in add-on to whichever coded-marker detector is already
running, not a third mode: same frame, same loop, a second writer
(``db_cache.DotCandidateWriter``) alongside the first.

With a segmentation run's masks (``dot_mask_seg_run``) the dot detector's
background is built, per pixel, only from the sampled frames in which no
segmented subject covers the pixel (grown by ``dot_mask_margin_px``). A sampled
frame without a stored mask counts as showing the background everywhere.

Camera/sync-table loading below duplicates ``pipeline.py``'s
``_load_cameras``/``_frame_range`` rather than sharing them, which keeps the
two pipelines independent; a shared helper is a reasonable extraction now
that both are stable.
"""
from __future__ import annotations

import functools
import logging
import sqlite3
from pathlib import Path
from posetrak.db.db import _connect
from posetrak.db.seg_revisions import newest_closed_revision, require_frame_identity, timing_identity
import threading
from posetrak.detection import step_log
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from dataclasses import asdict, dataclass, field
from collections.abc import Collection, Sequence
from typing import Callable, Iterator

import cv2
import numpy as np

from posetrak.analysis.decoder_configuration import (
    DecoderConfiguration,
    require_decoder_configuration,
)

from app.pose.db_cache import (
    DotCandidateWriter,
    MarkerKeypointWriter,
    create_marker_detection_run,
    mark_run_complete,
)
from posetrak.sync.legacy import SyncPoint, SyncTable
from app.setup.fiducial_markers import ArucoDetector, MarkerRigConfig, MarkerRigDetector, load_marker_body_yaml
from posetrak.detection.box_sources import load_mask
from posetrak.detection.dot_blob_detector import compute_background, detect_blobs
from posetrak.detection.dot_tracklet import MotionGatedLinker
from posetrak.detection.frame_source import iter_frames
from posetrak.db.manage_capture_object import get_capture_object

_log = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]  # done, total, camera_id
# Called with n, yields (frame number, upright BGR image) for every n-th frame of one camera's
# range, in order.
FrameSource = Callable[[int], Iterator[tuple[int, "np.ndarray"]]]


FRAME_PIXELS = 3840 * 2160           # the largest frame a camera is assumed to record
DECODE_WORKING_BYTES = 400 * 2 ** 20   # decoded frames, detection images and the writer, per camera in flight
MEMORY_SHARE = 0.7                     # of the memory available when the run starts, for the cameras in flight


def camera_bytes(bg_sample_count: int, masked: bool, pixels: int = FRAME_PIXELS) -> int:
    """Peak memory of one camera's dot detection: the grayscale background samples, the same number of
    subject masks when the background is made around the subject, a band of the median, and the working
    memory of the frame loop. The samples are held until the background is made, so this is the peak
    of the camera's whole run."""
    return bg_sample_count * pixels * (2 if masked else 1) + DECODE_WORKING_BYTES


def cameras_in_memory(wanted: int, per_camera: int, available: int | None = None) -> int:
    """How many of *wanted* cameras to run at a time so that they fit in *available* bytes of memory
    (default: what is free now) times MEMORY_SHARE; at least one, whatever it costs."""
    if available is None:
        import psutil
        available = psutil.virtual_memory().available
    return max(1, min(wanted, int(available * MEMORY_SHARE // max(per_camera, 1))))


@dataclass
class MarkerCameraInfo:
    shot_video_id: str
    camera_instance_id: str
    file_path: str
    actual_fps: float
    ref_frame: int          # sync anchor frame number
    ref_timestamp_s: float  # sync anchor global time
    label: str = ""


@dataclass
class MarkerPipelineResult:
    detection_run_id: str
    cameras_processed: list[str] = field(default_factory=list)
    frames_processed: int = 0
    status: str = "complete"


@dataclass
class DotDetectionConfig:
    """Plain-data snapshot of MarkerDetectionPipeline's dot-detection
    settings -- picklable, so a ProcessPoolExecutor worker (run_parallel(),
    below) can carry it across the process boundary unchanged, unlike the
    pipeline instance itself (holds a live sqlite3 connection and a
    threading.Event, neither of which survive pickling)."""
    threshold: int
    threshold_by_camera: dict[str, int]
    background_mode: str
    blacklist_frac: float
    blacklist_frac_by_camera: dict[str, float]
    blacklist_radius_px: int
    max_saturation: float
    max_saturation_by_camera: dict[str, float]
    bg_subtract: bool
    bg_sample_count: int
    # seg_quality_runs.id whose masks keep the subject out of the background, the mask revision
    # read (None while the run has no revisions) and the margin the masks are grown by
    mask_seg_run: str | None = None
    mask_revision: int | None = None
    mask_margin_px: float = 40.0
    min_area: float = 4.0
    min_area_by_camera: dict[str, float] = field(default_factory=dict)
    # 'blacklist' mode vetoes only where the bright background is still bright in the frame
    blacklist_unchanged: bool = True
    max_area: float = 400.0
    max_area_by_camera: dict[str, float] = field(default_factory=dict)
    # blobs grow from the threshold down to this level (hysteresis); None: one threshold
    grow_threshold: int | None = None

    @classmethod
    def from_record(cls, record: dict) -> "DotDetectionConfig":
        """The settings of a run from its ``config_json["dot_detection"]``. A record without
        ``blacklist_unchanged`` was made when any bright background pixel vetoed."""
        return cls(**{"blacklist_unchanged": False, **{k: v for k, v in record.items() if k != "cameras"}})

    def uses_background(self) -> bool:
        # 'blacklist' mode needs a background image just as much as 'subtract' does
        # (see detect_blobs()'s own docstring) -- gate on either, not bg_subtract
        # alone, so choosing background_mode='blacklist' without separately setting
        # bg_subtract=True doesn't silently run with background=None instead.
        return self.bg_subtract or self.background_mode == "blacklist"

    def detect_args(self, camera_id: str) -> dict:
        """The ``detect_blobs()`` settings of one camera, without the images."""
        return {
            "threshold": self.threshold_by_camera.get(camera_id, self.threshold),
            "min_area": self.min_area_by_camera.get(camera_id, self.min_area),
            "max_area": self.max_area_by_camera.get(camera_id, self.max_area),
            "background_mode": self.background_mode,
            "blacklist_frac": self.blacklist_frac_by_camera.get(camera_id, self.blacklist_frac),
            "blacklist_radius_px": self.blacklist_radius_px,
            "blacklist_unchanged": self.blacklist_unchanged,
            "max_saturation": self.max_saturation_by_camera.get(camera_id, self.max_saturation),
            "grow_threshold": self.grow_threshold,
        }


def dot_run_record(cameras, cfg: DotDetectionConfig) -> dict:
    """The dot-detection settings as stored in a run's ``config_json["dot_detection"]``."""
    return {"cameras": sorted(cameras), **asdict(cfg)}


@dataclass
class _DetectorSpec:
    """Picklable recipe to reconstruct either coded-marker detector kind in
    a fresh worker process -- see the class docstring's "Two ways to drive"
    section for what each kind is. `rig_config` is None for the standalone
    ArucoDetector kind."""
    dictionary: str
    min_marker_perimeter_rate: float | None
    rig_config: MarkerRigConfig | None = None


def _build_detector(spec: _DetectorSpec | None):
    if spec is None:
        return None
    if spec.rig_config is not None:
        return MarkerRigDetector(
            spec.rig_config, dictionary=spec.dictionary, min_marker_perimeter_rate=spec.min_marker_perimeter_rate,
        )
    return ArucoDetector(dictionary=spec.dictionary, min_marker_perimeter_rate=spec.min_marker_perimeter_rate)


def file_frames(file_path: str, first_frame: int, last_frame: int) -> FrameSource:
    """The frames [first_frame, last_frame) of a video file, numbered by ``iter_frames``."""
    def every(n: int):
        return ((frame, img) for frame, img in iter_frames(file_path, first_frame, last_frame)
                if (frame - first_frame) % n == 0)
    return every


def _subject_cover(conn, cfg: DotDetectionConfig, shot_video_id: str, frame: int,
                   shape: tuple[int, int]) -> np.ndarray | None:
    """Pixels of a frame of size *shape* that a segmented subject covers; None without a mask."""
    mask = load_mask(conn, cfg.mask_seg_run, shot_video_id, frame, cfg.mask_revision)
    if mask is None:
        return None
    subject = (mask > 0).astype(np.uint8)
    radius = round(cfg.mask_margin_px * mask.shape[1] / shape[1])
    if radius > 0:
        subject = cv2.dilate(subject, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
    return cv2.resize(subject, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def background_sample_frames(ordinals: Sequence[int], keyframes: Collection[int] | None, count: int) -> list[int]:
    """The frames of *ordinals* (ascending) a background of about *count* samples is made of.

    A frame is read by decoding from the key frame before it, so the choice minimises that decoding:
    key frames spread evenly over the range; when the range has fewer than *count*, all of them and
    then, round by round, the frame one after, two after, ... the key frames, spread evenly among the
    key frames, until there are *count*. Without a key frame list (*keyframes* None or none in
    reach) the frames are evenly spaced, one every ``len // count`` ordinals counted from the first.
    """
    if not ordinals:
        return []
    count = max(count, 1)
    present = set(ordinals)
    # a key frame just before the range also anchors the frames after it
    anchors = sorted(k for k in (keyframes or ()) if k in present)
    before = [k for k in (keyframes or ()) if k < ordinals[0]]
    if before:
        anchors.insert(0, max(before))
    if not anchors:
        step = max(1, (ordinals[-1] + 1 - ordinals[0]) // count)
        return [o for o in ordinals if (o - ordinals[0]) % step == 0]
    chosen: list[int] = []
    ends = anchors[1:] + [ordinals[-1] + 1]
    for after in range(max(ends[i] - a for i, a in enumerate(anchors))):
        if len(chosen) >= count:
            break
        found = [a + after for a, end in zip(anchors, ends) if a + after < end and a + after in present]
        need = count - len(chosen)
        if len(found) > need:
            found = [found[(2 * i + 1) * len(found) // (2 * need)] for i in range(need)]
        chosen += found
    return sorted(chosen)


def _compute_dot_background(frames: FrameSource, span: int, bg_sample_count: int, name: str,
                            cover: Callable[[int, tuple[int, int]], "np.ndarray | None"] | None = None,
                            sampled: Callable[[], Iterator[tuple[int, "np.ndarray"]]] | None = None):
    """Median background of about *bg_sample_count* frames spread over a range of *span* frames,
    read in one sequential pass, or of the frames *sampled* gives. *cover* (frame number, image
    size) says which pixels of a sample the subject hides (see ``compute_background``)."""
    samples, covered = [], []
    with closing(sampled() if sampled else frames(max(1, span // bg_sample_count))) as stream:
        for frame, img in stream:
            samples.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            covered.append(cover(frame, samples[-1].shape) if cover else None)
    if not samples:
        _log.warning("%s: no frames sampled, dot detection for this camera will run without a background", name)
        return None
    if cover is None:
        with step_log.step(name, "median", f"{len(samples)} samples"):
            return compute_background(samples)
    unmasked = sum(c is None for c in covered)
    hidden = np.ones(samples[0].shape, bool)
    for c in covered:
        hidden &= False if c is None else c
    _log.info("%s: background from %d samples, %d without a mask; %.2f%% of pixels covered in every sample "
              "(no background there)", name, len(samples), unmasked, 100.0 * hidden.mean())
    with step_log.step(name, "median", f"{len(samples)} samples, masked"):
        return compute_background(samples, covered)


def process_camera(
    conn,
    detector,
    run_id: str,
    cam: "MarkerCameraInfo",
    marker_ids: list[str],
    frame_step: int,
    cancelled: Callable[[], bool],
    detect_dots: bool,
    dot_cfg: DotDetectionConfig | None,
    frames: FrameSource,
    span: int,
    total: int,
    on_progress: ProgressCallback | None,
    background_samples: Callable[[], Iterator[tuple[int, "np.ndarray"]]] | None = None,
) -> int:
    """The per-camera detect and write loop, whatever supplies the frames. *background_samples*, if given,
    reads the frames the background is made of (:func:`background_sample_frames`). *span* is the
    number of frames from the first to the last of the camera's range, *total* the number of
    frames to process. Returns the number processed."""
    name = cam.label or cam.camera_instance_id
    _log.info("process_camera: %s (%s)  file=%s  %d frames (frame_step=%d)",
              name, cam.camera_instance_id, cam.file_path, total, frame_step)

    writer = None
    if detector is not None:
        writer = MarkerKeypointWriter(
            conn, detection_run_id=run_id, shot_video_id=cam.shot_video_id, marker_ids=marker_ids,
        )
    dot_writer = None
    dot_background = None
    dot_linker = None
    if detect_dots:
        dot_writer = DotCandidateWriter(conn, detection_run_id=run_id, shot_video_id=cam.shot_video_id)
        dot_linker = MotionGatedLinker()
        if dot_cfg.uses_background():
            cover = None
            if dot_cfg.mask_seg_run:
                cover = functools.partial(_subject_cover, conn, dot_cfg, cam.shot_video_id)
            dot_background = _compute_dot_background(frames, span, dot_cfg.bg_sample_count, cam.file_path, cover,
                                                    background_samples)

    frames_done = 0
    try:
        with closing(frames(frame_step)) as stream:
            for video_frame, img in stream:
                if cancelled():
                    break

                if writer is not None:
                    detections = detector.detect(img, video_id=cam.camera_instance_id, frame_idx=video_frame)
                    writer.add_frame(video_frame, detections)

                if dot_writer is not None:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    blobs = detect_blobs(gray, background=dot_background, bgr=img,
                                         **dot_cfg.detect_args(cam.camera_instance_id))
                    dot_linker.link_frame(video_frame, blobs)
                    dot_writer.add_frame(video_frame, blobs)

                frames_done += 1

                if on_progress:
                    on_progress(frames_done, total, name)
    finally:
        if writer is not None:
            writer.finalise()
        if dot_writer is not None:
            dot_writer.finalise()

    _log.info("process_camera: %s done -- %d frames", name, frames_done)
    return frames_done


def _process_file_camera(conn, detector, run_id, cam, marker_ids, frame_step, cancelled, detect_dots,
                         dot_cfg, first_frame, last_frame, on_progress) -> int:
    """``process_camera`` over a frame range of the camera's file."""
    span = last_frame - first_frame
    return process_camera(
        conn, detector, run_id, cam, marker_ids, frame_step, cancelled, detect_dots, dot_cfg,
        file_frames(cam.file_path, first_frame, last_frame), span,
        max(1, (span + frame_step - 1) // frame_step), on_progress,
    )


@dataclass
class _CameraJob:
    """Picklable unit of work for run_parallel()'s ProcessPoolExecutor --
    everything _run_camera_job needs, carried across the process boundary
    as plain data (no live connection, detector instance, or Event)."""
    session_path: str
    run_id: str
    cam: "MarkerCameraInfo"
    marker_ids: list[str]
    frame_step: int
    detector_spec: _DetectorSpec | None   # None: no coded-marker detection
    detect_dots: bool
    dot_cfg: DotDetectionConfig
    first_frame: int
    last_frame: int


def _run_camera_job(job: _CameraJob) -> tuple[str, int]:
    """ProcessPoolExecutor worker entry point (must be module-level to be
    picklable for Windows' spawn start method). Opens its own connection --
    SQLite connections cannot cross a process boundary -- with a real
    busy_timeout, since WAL mode (set once, persisted in the DB file itself
    by create_session) allows concurrent writers but still briefly
    serializes actual commits; the default 0 timeout would surface that as
    an immediate "database is locked" error instead of a short, harmless
    wait. No live stop_event or per-frame on_progress here -- see
    run_parallel()'s own docstring for why those don't cross the process
    boundary."""
    conn = _connect(Path(job.session_path))
    detector = _build_detector(job.detector_spec)
    try:
        frames_done = _process_file_camera(
            conn, detector, job.run_id, job.cam, job.marker_ids, job.frame_step,
            threading.Event().is_set, job.detect_dots, job.dot_cfg, job.first_frame, job.last_frame,
            on_progress=None,
        )
    finally:
        conn.close()
    return job.cam.camera_instance_id, frames_done


class MarkerDetectionPipeline:
    """Run ArUco marker detection for all cameras covering a shot/trial's
    synced time range.

    Coordinates are in original (distorted) pixel space, matching the
    pose-detection pipeline and every other detection-layer consumer.
    """

    def __init__(
        self,
        session,
        shot_id: str,
        sync_config_id: str,
        time_start_s: float,
        time_end_s: float,
        marker_ids: list[str] | None = None,
        dictionary: str = "DICT_4X4_50",
        rig_config: MarkerRigConfig | None = None,
        min_marker_perimeter_rate: float | None = None,
        frame_step: int = 1,
        trial_id: str | None = None,
        capture_object_id: str | None = None,
        marker_body_definition_id: str | None = None,
        stop_event: threading.Event | None = None,
        detect_dots_for_cameras: set[str] | None = None,
        dot_bg_subtract: bool = False,
        dot_threshold: int = 235,
        dot_threshold_by_camera: dict[str, int] | None = None,
        dot_background_mode: str = "subtract",
        dot_blacklist_frac: float = 0.7,
        dot_blacklist_frac_by_camera: dict[str, float] | None = None,
        dot_blacklist_radius_px: int = 6,
        dot_max_saturation: float = 255.0,
        dot_max_saturation_by_camera: dict[str, float] | None = None,
        dot_bg_sample_count: int = 40,
        detect_coded: bool = True,
        decoder_config: DecoderConfiguration | None = None,
        dot_mask_seg_run: str | None = None,
        dot_mask_margin_px: float = 40.0,
        dot_min_area: float = 4.0,
        dot_min_area_by_camera: dict[str, float] | None = None,
        dot_max_area: float = 400.0,
        dot_max_area_by_camera: dict[str, float] | None = None,
        dot_grow_threshold: int | None = None,
    ) -> None:
        """See the class docstring for the two ways to drive this pipeline.

        detect_coded: False skips coded-marker detection and runs only the
            reflective-dot detector, so *detect_dots_for_cameras* must name at
            least one camera. *marker_ids* and *rig_config* are then not needed
            (a *rig_config* is ignored) and no coded-marker rows are written.
            Only the named cameras are decoded. The run is still recorded as
            a marker run, with an empty ``marker_ids`` list. Pass *capture_object_id* and
            *marker_body_definition_id* to bind it to an object.

        detect_dots_for_cameras: camera_instance_ids to additionally run
            anonymous reflective-dot blob detection on, alongside the coded-
            marker detection every camera already gets (dot-assignment-
            architecture-design.md §7's write path). None/empty disables it
            for every camera -- the default, so every existing caller is
            unaffected. Per-camera rather than a single on/off switch because
            dot visibility depends on the physical rig (a ring light on the
            GoPros used to validate this detector, not necessarily on every
            camera in the same capture) -- the caller decides which cameras
            actually have one, this pipeline doesn't guess from a label.
        dot_bg_subtract, dot_threshold, dot_max_saturation, dot_bg_sample_count:
            opt-in, off by default (see dot_blob_detector.py's docstring for
            why) -- background-subtracted residual detection plus a chroma
            (saturation) filter, validated on a fast-swing capture but not
            broadly enough to be the default for every capture. dot_threshold
            defaults to
            detect_blobs()'s own raw-brightness default (235) so passing
            nothing changes nothing, but MUST be lowered (e.g. to somewhere
            in the tens, not hundreds) when dot_bg_subtract=True -- it gates
            the *residual* in that mode, a much smaller quantity than raw
            brightness, and 235 is unreachable for any realistic residual.
            When dot_bg_subtract is True, each dot-enabled camera gets one
            extra full sequential decode pass (roughly doubling that
            camera's decode time) to build its own median background frame
            from dot_bg_sample_count frames spread across the camera's own
            time range, before the real detection pass starts.
        dot_min_area, dot_min_area_by_camera:
            The smallest blob, as contour area in pixels, that is accepted, with
            per-camera overrides: a camera may render a small dot as only a few
            pixels above the threshold.
        dot_max_area, dot_max_area_by_camera:
            The largest round blob, as contour area in pixels, that is accepted, with
            per-camera overrides: a ball near a camera covers several hundred pixels.
            It also bounds the width of an accepted motion-blur streak.
        dot_threshold_by_camera, dot_background_mode, dot_blacklist_frac,
        dot_blacklist_radius_px:
            'subtract' (the default) has a failure mode on person-worn
            markers -- a marker on a subject in a pose the background
            samples didn't cover gets fused into one large, non-round blob
            with the subject's own limb and shape-rejected as a whole (see
            dot_blob_detector.py's "Background modes"). dot_background_mode=
            'blacklist' instead thresholds each frame's own raw brightness
            (shape classification never sees more than the marker's own
            local contour) and uses the background only to veto a spot that's
            already nearly as bright with no subject present. On real data it
            raises recall and precision together, not one at the expense of
            the other.
            dot_threshold still gates raw brightness in this mode (like its
            un-subtracted default already implies), but two different
            cameras' own sensors/tone-mapping can cap a real marker's peak
            brightness at very different absolute levels even under
            identical lighting -- dot_threshold_by_camera (camera_instance_id
            -> threshold) overrides dot_threshold for specific cameras, so a
            rig with mismatched cameras doesn't have to pick one global
            value that's wrong for some of them. dot_blacklist_frac/
            dot_blacklist_radius_px tune the veto itself; see
            detect_blobs()'s own docstring.
        dot_max_saturation_by_camera, dot_blacklist_frac_by_camera:
            The same per-camera-override need as dot_threshold_by_camera,
            for two more parameters that real data showed also need it. A
            capture mixing camera models can have
            some markers rendering meaningfully colour-tinted (real
            saturation 50-90, not near-0) only on specific cameras --
            dot_max_saturation must be loosened there without loosening it
            (and admitting more skin/fabric) on cameras where it doesn't
            need to be. Separately, dot_blacklist_frac=0.7 (tuned on a
            reflective-prop capture) is too tight for person-worn markers
            passing in front of bright background patches (a window-lit
            floor, say): it vetoes real markers, and a ground-truth sweep
            recovered recall by loosening it to 0.85-0.95 depending on the
            camera. Both dicts override their
            scalar default per camera_instance_id exactly like
            dot_threshold_by_camera; absent from the dict means "use the
            scalar".
        """
        from posetrak.db.detection_producers import prepare_marker_job
        self._decoder_config = require_decoder_configuration(
            DecoderConfiguration.for_machine() if decoder_config is None else decoder_config)
        self._policy_job = prepare_marker_job(session, shot_id, sync_config_id)
        job = self._policy_job
        if (job is not None and detect_dots_for_cameras
                and len(job.sources) != len({s.camera_id for s in job.sources})):
            raise ValueError("Reflective-dot detection on a time map needs one video file per camera: "
                             "dot tracklets would restart at each file.")
        if not detect_coded:
            if not detect_dots_for_cameras:
                raise ValueError(
                    "a run without coded-marker detection has nothing to do unless "
                    "detect_dots_for_cameras names at least one camera"
                )
            marker_ids = []
            rig_config = None
        elif rig_config is not None:
            if not rig_config.marker_corners:
                raise ValueError(
                    f"marker body {rig_config.rig_id!r} has no coded markers to detect "
                    "-- a dot-only body has no coded markers for this detector"
                )
            marker_ids = list(rig_config.marker_corners.keys())
        elif not marker_ids:
            raise ValueError(
                "marker_ids must list every coded marker id the prop carries -- "
                "it fixes the detection_keypoints corner-slot ordering (design §4.1), "
                "or pass rig_config instead to derive it from a marker body definition"
            )
        if frame_step < 1:
            raise ValueError("frame_step must be >= 1")
        self._session = session
        self._shot_id = shot_id
        self._sync_config_id = sync_config_id
        self._time_start_s = time_start_s
        self._time_end_s = time_end_s
        self._trial_id = trial_id
        self._dictionary = dictionary
        self._marker_ids = list(marker_ids)
        self._min_marker_perimeter_rate = min_marker_perimeter_rate
        self._frame_step = frame_step
        self._capture_object_id = capture_object_id
        self._marker_body_definition_id = marker_body_definition_id
        self._stop_event = stop_event or threading.Event()
        self._detect_dots_for_cameras = detect_dots_for_cameras or set()
        self._dot_bg_subtract = dot_bg_subtract
        self._dot_threshold = dot_threshold
        self._dot_threshold_by_camera = dot_threshold_by_camera or {}
        self._dot_background_mode = dot_background_mode
        self._dot_blacklist_frac = dot_blacklist_frac
        self._dot_blacklist_frac_by_camera = dot_blacklist_frac_by_camera or {}
        self._dot_blacklist_radius_px = dot_blacklist_radius_px
        self._dot_max_saturation = dot_max_saturation
        self._dot_max_saturation_by_camera = dot_max_saturation_by_camera or {}
        self._dot_bg_sample_count = dot_bg_sample_count
        self._dot_min_area = dot_min_area
        self._dot_min_area_by_camera = dot_min_area_by_camera or {}
        self._dot_max_area = dot_max_area
        self._dot_max_area_by_camera = dot_max_area_by_camera or {}
        self._dot_grow_threshold = dot_grow_threshold
        self._dot_mask_seg_run = dot_mask_seg_run
        self._dot_mask_margin_px = dot_mask_margin_px
        self._dot_mask_revision = None
        if dot_mask_seg_run is not None:
            self._dot_mask_revision = self._check_mask_run(dot_mask_seg_run)
        if not detect_coded:
            self._detector = None
        elif rig_config is not None:
            self._detector = MarkerRigDetector(
                rig_config, dictionary=dictionary, min_marker_perimeter_rate=min_marker_perimeter_rate,
            )
        else:
            self._detector = ArucoDetector(
                dictionary=dictionary,
                min_marker_perimeter_rate=min_marker_perimeter_rate,
            )
        self._cameras, self._sync_table = self._load_cameras()
        if not detect_coded:
            # Without a coded-marker pass a camera that is not a dot camera has nothing to do.
            self._cameras = [c for c in self._cameras if c.camera_instance_id in self._detect_dots_for_cameras]
        from posetrak.db.db import check_video_calibration_orientation

        for camera in self._cameras:
            check_video_calibration_orientation(session, camera.shot_video_id, camera.file_path)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    @property
    def cameras(self) -> list[MarkerCameraInfo]:
        return self._cameras

    def run(
        self,
        on_progress: ProgressCallback | None = None,
        on_camera_done: Callable[[int, int], None] | None = None,
        on_prepare: Callable[[str, str], None] | None = None,
        on_camera_progress: Callable[[str, int, int], None] | None = None,
    ) -> MarkerPipelineResult:
        """*on_prepare* is called with (camera, text) while a policy run establishes its frame lists.
        *on_camera_progress* is called with (camera, frames done, frames of the camera) by a policy run, whose
        *on_progress* counts the frames of the videos taken at a time together; a run on legacy timing reports
        each camera through *on_progress*. A policy run names a camera by its id, the other by its label."""
        if self._policy_job is not None:
            from .policy_markers import MarkerRunSettings, run_native_markers
            settings=MarkerRunSettings(tuple(self._marker_ids),self._dictionary,self._time_start_s,self._time_end_s,
                self._frame_step,self._min_marker_perimeter_rate,self._trial_id,self._capture_object_id,self._marker_body_definition_id,
                frozenset(self._detect_dots_for_cameras),self._dot_config())
            result=run_native_markers(self._session,self._policy_job,self._detector,settings,
                decoder_config=self._decoder_config,
                cancelled=self._stop_event.is_set,progress=on_progress,camera_done=on_camera_done,
                prepare=on_prepare,camera_progress=on_camera_progress)
            return MarkerPipelineResult(result.run_id,list(result.cameras),result.frames,result.status)
        run_id = create_marker_detection_run(
            self._session,
            shot_id=self._shot_id,
            sync_config_id=self._sync_config_id,
            time_start_s=self._time_start_s,
            time_end_s=self._time_end_s,
            dictionary=self._dictionary,
            marker_ids=self._marker_ids,
            min_marker_perimeter_rate=self._min_marker_perimeter_rate,
            frame_step=self._frame_step,
            trial_id=self._trial_id,
            capture_object_id=self._capture_object_id,
            marker_body_definition_id=self._marker_body_definition_id,
            dot_detection_config=self._dot_record(),
            **self._mask_columns(),
        )

        result = MarkerPipelineResult(detection_run_id=run_id)

        try:
            for cam in self._cameras:
                if self._stop_event.is_set():
                    break
                n = self._process_camera(run_id, cam, on_progress)
                result.cameras_processed.append(cam.camera_instance_id)
                result.frames_processed += n
                if on_camera_done:
                    on_camera_done(len(result.cameras_processed), len(self._cameras))

            result.status = "failed" if self._stop_event.is_set() else "complete"
            mark_run_complete(self._session, run_id, result.status)
        except Exception:
            mark_run_complete(self._session, run_id, "failed")
            raise

        return result

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _load_cameras(self) -> tuple[list[MarkerCameraInfo], SyncTable]:
        """Load shot videos and build a SyncTable from all sync points.

        Identical in structure to ``pipeline.DetectionPipeline._load_cameras``
        -- see this module's docstring for why it isn't shared yet.
        """
        if self._policy_job is not None:
            return [MarkerCameraInfo(s.video_id,s.camera_id,s.path,0.,0,0.,s.camera_id)
                    for s in self._policy_job.sources], None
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
            cameras.append(MarkerCameraInfo(
                shot_video_id=svid,
                camera_instance_id=row["camera_instance_id"],
                file_path=row["file_path"],
                actual_fps=fps,
                ref_frame=ref_frame,
                ref_timestamp_s=ref_ts,
                label=row["camera_label"],
            ))

        _log.info(
            "_load_cameras: shot=%s sync=%s -> %d cameras, %d sync points",
            self._shot_id, self._sync_config_id, len(cameras), len(sp_rows),
        )
        return cameras, sync_table

    def _frame_range(self, cam: MarkerCameraInfo) -> tuple[int, int]:
        """Convert global time range to (first_frame, last_frame_exclusive).

        Uses the SyncTable (piecewise-linear interpolation through all sync
        points) when available; falls back to single-anchor + fps
        extrapolation only when the SyncTable has no data for this camera.
        """
        first = self._sync_table.lookup(self._time_start_s, cam.shot_video_id)
        last = self._sync_table.lookup(self._time_end_s, cam.shot_video_id)
        if first is None or last is None:
            _log.warning(
                "_frame_range: no sync data for %s -- falling back to fps extrapolation",
                cam.shot_video_id,
            )
            fps = cam.actual_fps
            first = cam.ref_frame + int((self._time_start_s - cam.ref_timestamp_s) * fps)
            last = cam.ref_frame + int((self._time_end_s - cam.ref_timestamp_s) * fps)
        first = max(0, first)
        return first, last

    def _check_mask_run(self, seg_run_id: str) -> int | None:
        """The mask revision the run reads, fixed now so that a save made meanwhile does not
        change it. Raises ValueError for masks that cannot be used on this capture's frames."""
        if not self._detect_dots_for_cameras or not (self._dot_bg_subtract or self._dot_background_mode == "blacklist"):
            raise ValueError("Segmentation masks are only used to build the dot detector's background: "
                             "name dot cameras and use 'blacklist' mode or background subtraction.")
        row = self._session.execute(
            "SELECT shot_id FROM seg_quality_runs WHERE id = ?", (seg_run_id,)).fetchone()
        if row is None or row["shot_id"] != self._shot_id:
            raise ValueError(f"Segmentation {seg_run_id} is not a segmentation of this capture.")
        require_frame_identity(self._session, seg_run_id, timing_identity(self._session, self._sync_config_id))
        return newest_closed_revision(self._session, seg_run_id)

    def _mask_columns(self) -> dict:
        """The ``detection_runs`` columns that record which masks were read."""
        return {"seg_quality_run_id": self._dot_mask_seg_run, "seg_revision": self._dot_mask_revision}

    def _dot_record(self) -> dict | None:
        if not self._detect_dots_for_cameras:
            return None
        return dot_run_record(self._detect_dots_for_cameras, self._dot_config())

    def _dot_config(self) -> DotDetectionConfig:
        return DotDetectionConfig(
            threshold=self._dot_threshold,
            threshold_by_camera=self._dot_threshold_by_camera,
            background_mode=self._dot_background_mode,
            blacklist_frac=self._dot_blacklist_frac,
            blacklist_frac_by_camera=self._dot_blacklist_frac_by_camera,
            blacklist_radius_px=self._dot_blacklist_radius_px,
            max_saturation=self._dot_max_saturation,
            max_saturation_by_camera=self._dot_max_saturation_by_camera,
            bg_subtract=self._dot_bg_subtract,
            bg_sample_count=self._dot_bg_sample_count,
            mask_seg_run=self._dot_mask_seg_run,
            mask_revision=self._dot_mask_revision,
            mask_margin_px=self._dot_mask_margin_px,
            min_area=self._dot_min_area,
            min_area_by_camera=self._dot_min_area_by_camera,
            max_area=self._dot_max_area,
            max_area_by_camera=self._dot_max_area_by_camera,
            grow_threshold=self._dot_grow_threshold,
        )

    def _detector_spec(self) -> _DetectorSpec | None:
        if self._detector is None:
            return None
        rig_config = self._detector.config if isinstance(self._detector, MarkerRigDetector) else None
        return _DetectorSpec(
            dictionary=self._dictionary, min_marker_perimeter_rate=self._min_marker_perimeter_rate,
            rig_config=rig_config,
        )

    def _resolve_session_path(self) -> str:
        """The DB file backing `self._session`, needed because a
        ProcessPoolExecutor worker can't share this connection across a
        process boundary and must open its own (run_parallel())."""
        row = self._session.execute("PRAGMA database_list").fetchone()
        if row is None or not row[2]:
            raise RuntimeError(
                "run_parallel() needs a file-backed session (an in-memory or unnamed DB has no "
                "path a worker process could reopen) -- use run() instead for such a session"
            )
        return row[2]

    def _process_camera(
        self,
        run_id: str,
        cam: MarkerCameraInfo,
        on_progress: ProgressCallback | None,
    ) -> int:
        first_frame, last_frame = self._frame_range(cam)
        return _process_file_camera(
            self._session, self._detector, run_id, cam, self._marker_ids, self._frame_step,
            self._stop_event.is_set, cam.camera_instance_id in self._detect_dots_for_cameras,
            self._dot_config(), first_frame, last_frame, on_progress,
        )

    def run_parallel(
        self,
        max_workers: int | None = None,
        on_camera_done: Callable[[int, int], None] | None = None,
        on_prepare: Callable[[str, str], None] | None = None,
    ) -> MarkerPipelineResult:
        """Camera-level parallel variant of run() -- one process per camera
        via ProcessPoolExecutor, cameras being the natural parallel unit
        (each already has its own decoder, background model, and tracklet
        linker state). Ceiling is max(per-camera time) rather than
        sum(per-camera time) -- ~Nx on an N-camera capture, up to however
        many the machine can run at once.

        Profiling a representative camera showed ArUco detection
        (~35ms/frame) and video decode (~26ms/frame) are the two real
        costs, both genuinely per-camera-independent CPU work -- the thing
        this parallelizes. A single camera's own frame sequence is
        NOT parallelized here (MotionGatedLinker.link_frame() is inherently
        sequential -- each frame's linking depends on the previous frame's
        still-open tracklets), so a capture with fewer cameras than
        available cores still leaves some idle. Splitting a camera's
        frames into chunks would use them, but is harder because of that
        linker state, and is worth building only if this ceiling proves
        insufficient in practice.

        Two real trade-offs against run(), both because a worker process
        can't share this instance's live state:
        - No live cancellation -- self._stop_event's a threading.Event,
          meaningless across a process boundary, so a run already
          submitted to the pool runs to completion regardless.
        - No per-frame progress -- on_progress doesn't cross process
          boundaries cheaply, so this reports per-CAMERA completion only
          (on_camera_done), not the finer-grained on_progress run() offers.

        Requires a file-backed session (see _resolve_session_path()) --
        each worker opens its own connection to the same file (WAL mode,
        set once by create_session and persisted in the file itself, plus
        a per-connection busy_timeout here, so concurrent writers retry
        briefly on lock contention rather than failing immediately).
        """
        if self._policy_job is not None:
            _log.info("Time map marker runs use the cancellable verified source, not worker processes")
            return self.run(on_camera_done=on_camera_done, on_prepare=on_prepare)
        session_path = self._resolve_session_path()
        run_id = create_marker_detection_run(
            self._session,
            shot_id=self._shot_id,
            sync_config_id=self._sync_config_id,
            time_start_s=self._time_start_s,
            time_end_s=self._time_end_s,
            dictionary=self._dictionary,
            marker_ids=self._marker_ids,
            min_marker_perimeter_rate=self._min_marker_perimeter_rate,
            frame_step=self._frame_step,
            trial_id=self._trial_id,
            capture_object_id=self._capture_object_id,
            marker_body_definition_id=self._marker_body_definition_id,
            dot_detection_config=self._dot_record(),
            **self._mask_columns(),
        )

        detector_spec = self._detector_spec()
        dot_cfg = self._dot_config()
        jobs = []
        for cam in self._cameras:
            first_frame, last_frame = self._frame_range(cam)
            jobs.append(_CameraJob(
                session_path=session_path, run_id=run_id, cam=cam, marker_ids=self._marker_ids,
                frame_step=self._frame_step, detector_spec=detector_spec,
                detect_dots=cam.camera_instance_id in self._detect_dots_for_cameras,
                dot_cfg=dot_cfg, first_frame=first_frame, last_frame=last_frame,
            ))

        result = MarkerPipelineResult(detection_run_id=run_id)
        try:
            if max_workers is None and dot_cfg.uses_background():
                max_workers = cameras_in_memory(len(jobs), camera_bytes(dot_cfg.bg_sample_count,
                                                                        bool(dot_cfg.mask_seg_run)))
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_run_camera_job, job) for job in jobs]
                for future in as_completed(futures):
                    cam_id, n = future.result()
                    result.cameras_processed.append(cam_id)
                    result.frames_processed += n
                    if on_camera_done:
                        on_camera_done(len(result.cameras_processed), len(jobs))
            result.status = "complete"
            mark_run_complete(self._session, run_id, result.status)
        except Exception:
            mark_run_complete(self._session, run_id, "failed")
            raise

        return result


def load_pipeline_for_capture_object(
    session,
    capture_object_id: str,
    sync_config_id: str,
    time_start_s: float,
    time_end_s: float,
    min_marker_perimeter_rate: float | None = None,
    frame_step: int = 1,
    trial_id: str | None = None,
    stop_event: threading.Event | None = None,
    detect_dots_for_cameras: set[str] | None = None,
    dot_bg_subtract: bool = False,
    dot_threshold: int = 235,
    dot_threshold_by_camera: dict[str, int] | None = None,
    dot_background_mode: str = "subtract",
    dot_blacklist_frac: float = 0.7,
    dot_blacklist_frac_by_camera: dict[str, float] | None = None,
    dot_blacklist_radius_px: int = 6,
    dot_max_saturation: float = 255.0,
    dot_max_saturation_by_camera: dict[str, float] | None = None,
    dot_bg_sample_count: int = 40,
    detect_coded: bool = True,
    dot_mask_seg_run: str | None = None,
    dot_mask_margin_px: float = 40.0,
    dot_min_area: float = 4.0,
    dot_min_area_by_camera: dict[str, float] | None = None,
    dot_max_area: float = 400.0,
    dot_max_area_by_camera: dict[str, float] | None = None,
    dot_grow_threshold: int | None = None,
) -> MarkerDetectionPipeline:
    """Build a ``MarkerDetectionPipeline`` for an existing ``capture_objects``
    row -- resolves its marker body definition, loads the resolved rig
    geometry, and constructs the pipeline in marker-body-driven mode. This is
    the path the GUI's run-detection dialog uses; the plain constructor stays
    available for the standalone/scripted case.

    detect_dots_for_cameras, dot_bg_subtract, dot_threshold,
    dot_threshold_by_camera, dot_background_mode, dot_blacklist_frac,
    dot_blacklist_frac_by_camera, dot_blacklist_radius_px, dot_max_saturation,
    dot_max_saturation_by_camera, dot_bg_sample_count, dot_min_area,
    dot_min_area_by_camera, dot_max_area, dot_max_area_by_camera, detect_coded:
        forwarded to ``MarkerDetectionPipeline`` unchanged -- see its own
        docstring. The GUI's run-detection dialog does not yet expose a way
        to set any of these (no UI wiring exists for it yet); a caller
        building the pipeline directly can already use them. With
        ``detect_coded=False`` the marker body need not carry coded markers
        (a dot-only body), and its geometry is not loaded.

    Raises
    ------
    ValueError
        If *capture_object_id* or its marker body definition does not
        exist, or the marker body has no coded markers to detect (a
        dot-only body has no coded markers for this detector).
    """
    obj_row = get_capture_object(session, capture_object_id)
    if obj_row is None:
        raise ValueError(f"capture_objects row not found: {capture_object_id!r}")

    body_id = obj_row["marker_body_definition_id"]
    body_row = session.execute(
        "SELECT yaml_content FROM marker_body_definitions WHERE id = ?", (body_id,)
    ).fetchone()
    if body_row is None or body_row["yaml_content"] is None:
        raise ValueError(f"marker_body_definitions row not found or empty: {body_id!r}")

    rig_config = (
        load_marker_body_yaml(body_row["yaml_content"], rig_id=body_id) if detect_coded else None
    )

    return MarkerDetectionPipeline(
        session,
        shot_id=obj_row["capture_id"],
        sync_config_id=sync_config_id,
        time_start_s=time_start_s,
        time_end_s=time_end_s,
        rig_config=rig_config,
        min_marker_perimeter_rate=min_marker_perimeter_rate,
        frame_step=frame_step,
        trial_id=trial_id,
        capture_object_id=capture_object_id,
        marker_body_definition_id=body_id,
        stop_event=stop_event,
        detect_dots_for_cameras=detect_dots_for_cameras,
        dot_bg_subtract=dot_bg_subtract,
        dot_threshold=dot_threshold,
        dot_threshold_by_camera=dot_threshold_by_camera,
        dot_background_mode=dot_background_mode,
        dot_blacklist_frac=dot_blacklist_frac,
        dot_blacklist_frac_by_camera=dot_blacklist_frac_by_camera,
        dot_blacklist_radius_px=dot_blacklist_radius_px,
        dot_max_saturation=dot_max_saturation,
        dot_max_saturation_by_camera=dot_max_saturation_by_camera,
        dot_bg_sample_count=dot_bg_sample_count,
        detect_coded=detect_coded,
        dot_mask_seg_run=dot_mask_seg_run,
        dot_mask_margin_px=dot_mask_margin_px,
        dot_min_area=dot_min_area,
        dot_min_area_by_camera=dot_min_area_by_camera,
        dot_max_area=dot_max_area,
        dot_max_area_by_camera=dot_max_area_by_camera,
        dot_grow_threshold=dot_grow_threshold,
    )
