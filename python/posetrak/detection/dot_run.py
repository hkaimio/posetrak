# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""dot_run.py — reflective-dot detection settings, and the runs and frame checks made from them.

``detect run --type dots`` and the detection dialog build a run from the same option values
through :func:`build_dot_pipeline`, so that equal settings give equal rows. An option is named as
the command's parameter is (``dot_threshold``, ``dot_min_area_by_camera``, ...); a setting that
may differ per camera is given for all cameras and, in ``*_by_camera``, as ``LABEL=VALUE`` entries.
"""
from __future__ import annotations

import sqlite3
import threading
from collections.abc import Collection, Mapping
from contextlib import closing
from pathlib import Path

from posetrak.db.db import open_session, resolve_id_prefix
from posetrak.detection import step_log

# The value of every dot option when it is not given; the command's defaults.
DOT_DEFAULTS: dict[str, object] = {
    "dot_threshold": 235,
    "dot_min_area": 4.0,
    "dot_min_area_by_camera": (),
    "dot_max_area": 400.0,
    "dot_max_area_by_camera": (),
    "dot_threshold_by_camera": (),
    "dot_background_mode": "subtract",
    "dot_bg_subtract": False,
    "dot_blacklist_frac": 0.7,
    "dot_blacklist_frac_by_camera": (),
    "dot_blacklist_radius_px": 6,
    "dot_max_saturation": 255.0,
    "dot_max_saturation_by_camera": (),
    "dot_bg_sample_count": 40,
    "dot_mask_segmentation": None,
    "dot_mask_margin_px": 40.0,
    "dot_grow_threshold": None,
}

# option name -> MarkerDetectionPipeline argument, where they differ
_ARGUMENTS = {"dot_mask_segmentation": "dot_mask_seg_run"}

# Measured on 4K footage at 120 fps with six cameras detected at once: seconds of wall time per
# frame summed over the cameras, without and with a background (its sampling pass included).
SECONDS_PER_FRAME = 0.0125
SECONDS_PER_FRAME_BACKGROUND = 0.016


def resolve_camera(session: sqlite3.Connection, label: str, flag: str) -> str:
    """Resolve a camera_instances label to its ID."""
    rows = session.execute("SELECT id FROM camera_instances WHERE label = ?", (label,)).fetchall()
    if len(rows) != 1:
        raise ValueError(f"{flag}: {'no' if not rows else 'several'} camera_instances with label {label!r}.")
    return rows[0]["id"]


def per_camera(session: sqlite3.Connection, entries: Collection[str], flag: str, cast) -> dict[str, object]:
    """Parse ``LABEL=VALUE`` entries into ``{camera_instance_id: cast(VALUE)}``."""
    out: dict[str, object] = {}
    for entry in entries:
        label, sep, value = entry.partition("=")
        if not sep:
            raise ValueError(f"{flag}: expected LABEL=VALUE, got {entry!r}.")
        cid = resolve_camera(session, label, flag)
        try:
            out[cid] = cast(value)
        except ValueError:
            raise ValueError(f"{flag}: bad value in {entry!r}.") from None
    return out


def dot_arguments(session: sqlite3.Connection, options: Mapping[str, object]) -> dict:
    """``MarkerDetectionPipeline`` arguments for the values of the dot setting options."""
    out = {_ARGUMENTS.get(name, name): value for name, value in options.items()}
    for name, kind in (("dot_threshold_by_camera", int), ("dot_blacklist_frac_by_camera", float),
                       ("dot_max_saturation_by_camera", float), ("dot_min_area_by_camera", float),
                       ("dot_max_area_by_camera", float)):
        if name in out:
            out[name] = per_camera(session, out[name], "--" + name.replace("_", "-"), kind)
    if out.get("dot_mask_seg_run"):
        out["dot_mask_seg_run"] = resolve_id_prefix(session, "seg_quality_runs", out["dot_mask_seg_run"])
    return out


def build_dot_pipeline(
    session: sqlite3.Connection, capture_id: str, sync_id: str, start: float, end: float,
    cameras: Collection[str], options: Mapping[str, object] | None = None, *,
    trial_id: str | None = None, stop_event: threading.Event | None = None,
):
    """The pipeline of a run that detects dots only, on the cameras with these labels.

    *options* are the dot options that differ from :data:`DOT_DEFAULTS`. This is the pipeline
    ``detect run --type dots`` runs, without a coded-marker pass.
    """
    from posetrak.detection.marker_pipeline import MarkerDetectionPipeline

    if not cameras:
        raise ValueError("Choose at least one camera.")
    ids = {resolve_camera(session, label, "camera") for label in cameras}
    arguments = dot_arguments(session, {**DOT_DEFAULTS, **(options or {})})
    pipeline = MarkerDetectionPipeline(
        session, shot_id=capture_id, sync_config_id=sync_id, time_start_s=start, time_end_s=end,
        marker_ids=[], dictionary="DICT_4X4_50", min_marker_perimeter_rate=None, frame_step=1,
        trial_id=trial_id, detect_dots_for_cameras=ids, detect_coded=False, stop_event=stop_event,
        **arguments,
    )
    missing = ids - {c.camera_instance_id for c in pipeline.cameras}
    if missing:
        raise ValueError(f"No video in this capture and time range for {sorted(m[:8] for m in missing)}.")
    return pipeline


def _frames_in(session: sqlite3.Connection, capture_id: str, labels: Collection[str], start: float, end: float) -> float:
    """Frames of these cameras in the range, from the videos' frame rates."""
    fps = sum(r[0] for r in session.execute(
        "SELECT cv.actual_fps FROM capture_videos cv JOIN camera_instances ci ON ci.id = cv.camera_instance_id "
        f"WHERE cv.shot_id = ? AND ci.label IN ({','.join('?' * len(labels))})", (capture_id, *labels)))
    return max(end - start, 0.0) * fps


def estimated_seconds(session: sqlite3.Connection, capture_id: str, labels: Collection[str], start: float,
                      end: float, uses_background: bool, speeds: Mapping[str, float] | None = None) -> float:
    """Wall time of a run over these cameras and this range.

    *speeds* are the ones :func:`measured_speeds` made from this computer's earlier runs: seconds per frame
    summed over the cameras, without (``plain``) and with (``background``) a background, and the seconds a
    camera's background takes (``background_build``). A kind not measured yet uses the constants, which were
    measured on 4K footage at 120 fps with six cameras detected at once.
    """
    speeds = speeds or {}
    frames = _frames_in(session, capture_id, labels, start, end)
    if not uses_background:
        return frames * speeds.get("plain", SECONDS_PER_FRAME)
    if "background" in speeds:
        return frames * speeds["background"] + len(labels) * speeds.get("background_build", 0.0)
    return frames * SECONDS_PER_FRAME_BACKGROUND


def measured_speeds(previous: Mapping[str, float] | None, *, wall_s: float, prepare_s: float, frames: float,
                    cameras: int, uses_background: bool) -> dict[str, float]:
    """*previous* speeds updated with a finished run: *prepare_s* is the time before its first frame (the
    backgrounds), *frames* the frames of all cameras, *wall_s* the whole run."""
    out = dict(previous or {})
    if frames <= 0 or wall_s <= prepare_s:
        return out
    out["background" if uses_background else "plain"] = (wall_s - prepare_s) / frames
    if uses_background and cameras:
        out["background_build"] = prepare_s / cameras
    return out


def estimate_text(seconds: float) -> str:
    """``about 3 min``: under 2 min to 30 s, under 10 min to the minute, above to 5 min; nothing more is claimed."""
    if seconds < 15:
        return "under 30 s"
    if seconds < 120:
        n = max(round(seconds / 30), 1) * 30
        return f"about {n} s" if n < 60 else f"about {n // 60} min" if n % 60 == 0 else f"about {n} s"
    if seconds < 600:
        return f"about {round(seconds / 60)} min"
    return f"about {max(round(seconds / 300), 2) * 5} min"


class DotChecker:
    """Frames and detector verdicts of one capture, range and set of settings, without storing anything.

    The settings and their reading of frames and background are those of a run over the same range,
    as ``detect check`` reads them. A camera's video and background are made on first use; the
    background is kept beside the session as well. Not thread-safe: use it on one thread, with a
    connection of that thread.
    """

    def __init__(self, session: sqlite3.Connection, session_path: str | Path, capture_id: str, sync_id: str,
                 start: float, end: float, cameras: Collection[str], options: Mapping[str, object] | None = None,
                 *, run_id: str | None = None, reuse: "DotChecker | None" = None) -> None:
        """*reuse*: an earlier checker of the same capture whose cameras' decoders (open, with their files
        checked and frames decoded) this one takes over for a new range."""
        from posetrak.detection import dot_check

        self.session, self.session_path = session, str(session_path)
        if run_id is None:
            self.pipeline = build_dot_pipeline(session, capture_id, sync_id, start, end, cameras, options)
            self.config = self.pipeline._dot_config()
            self.labels = None
        else:
            # A finished run's own record: its settings, mask and veto rule.
            from posetrak.detection.marker_pipeline import MarkerDetectionPipeline

            self.labels = dot_check.RunLabels(session, run_id)
            wanted = self.labels.config
            ids = {resolve_camera(session, label, "camera") for label in cameras}
            self.pipeline = MarkerDetectionPipeline(
                session, shot_id=capture_id, sync_config_id=sync_id, time_start_s=start, time_end_s=end,
                detect_coded=False, detect_dots_for_cameras=ids, dot_mask_seg_run=wanted.mask_seg_run,
                dot_background_mode=wanted.background_mode, dot_bg_subtract=wanted.bg_subtract)
            self.config = wanted
            self.mask_run = wanted.mask_seg_run or session.execute(
                "SELECT seg_quality_run_id FROM detection_runs WHERE id = ?", (run_id,)).fetchone()[0]
        # a camera of a run on a time map carries its id where the other timing has its label
        names = {r[0]: r[1] for r in session.execute("SELECT id, label FROM camera_instances")}
        self._cams = {names.get(c.camera_instance_id, c.label): c for c in self.pipeline.cameras}
        self._videos: dict[str, list] = {}
        # the frame lists and frame times of the timing: the same for every camera and range, made once
        self._native, self._times = None, {}
        if reuse is not None and reuse.pipeline._sync_config_id == self.pipeline._sync_config_id:
            self._native, self._times = reuse._native, reuse._times
        self._reuse = {} if reuse is None else {l: e[0]._decoder for l, e in reuse._videos.items() if e[0]._decoder}
        self.on_file_check = None   # called with (camera label, share 0..1) while a video file's hash is read

    def labels_available(self) -> list[str]:
        return sorted(self._cams)

    def _entry(self, label: str) -> list:
        """[video, background, detect arguments, key of the background held]; opening a video makes no background."""
        from posetrak.detection import dot_check

        if label not in self._videos:
            cam = self._cams.get(label)
            if cam is None:
                raise ValueError(f"{label}: no video in this capture and time range.")
            if self._native is None and self.pipeline._policy_job is not None:
                from posetrak.db.seg_revisions import NativeMaskFrames
                from posetrak.sync.policy_frames import PolicyFrames

                policy = self.pipeline._policy_job.policy
                self._native = NativeMaskFrames(PolicyFrames(policy), {v.video_id: v.ledger for v in policy.configuration.videos})
            with step_log.step(label, "camera setup"):
                video = dot_check.CheckVideo(self.session, self.pipeline, cam, self.config,
                                             dot_check.cache_dir(self.session_path), self._reuse.pop(label, None),
                                             self._native, self._times)
            if video._decoder is not None:
                video._decoder.on_check = self._file_progress(label)
            self._videos[label] = [video, None, self.config.detect_args(cam.camera_instance_id), None]
        return self._videos[label]

    def _file_progress(self, label: str):
        shown = [-1]

        def progress(done: int, total: int) -> None:
            percent = int(100 * done / max(total, 1))
            if self.on_file_check is not None and percent != shown[0]:
                shown[0] = percent
                self.on_file_check(label, percent / 100)
        return progress

    def check_files(self, labels, cancelled=lambda: False, workers: int = 3) -> None:
        """Check the cameras' video files at a time (:meth:`CheckVideo.verify_file`); a file already checked is
        not read again. An error of one camera is raised after the others are done."""
        from concurrent.futures import ThreadPoolExecutor

        videos = {label: self._entry(label)[0] for label in labels}
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(videos)))) as pool:
            for job in [pool.submit(video.verify_file, cancelled) for video in videos.values()]:
                job.result()

    def needs_background(self, label: str) -> bool:
        """Whether the settings use a background the camera does not have yet."""
        entry = self._entry(label)
        key = entry[0].background_key()
        return key is not None and key != entry[3]

    def build_background(self, label: str, progress=None) -> None:
        """Make (or load from the cache) the camera's background for the current settings."""
        entry = self._entry(label)
        key = entry[0].background_key()
        entry[1], entry[3] = (entry[0].background(progress) if key is not None else None), key

    def build_backgrounds(self, labels, progress=None, done=None, cancelled=lambda: False, workers: int = 3) -> None:
        """:meth:`build_background` of several cameras at a time, each on a connection of its own.
        *progress* is called with (label, share) from the building threads, *done* with each label
        on the calling thread as its background is ready."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        entries = {label: self._entry(label) for label in labels}
        keys = {label: entry[0].background_key() for label, entry in entries.items()}

        def build(label):
            with closing(open_session(Path(self.session_path))) as session:
                return entries[label][0].background(
                    (lambda share: progress(label, share)) if progress else None, session, cancelled)

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(entries)))) as pool:
            jobs = {pool.submit(build, label): label for label in entries}
            for job in as_completed(jobs):
                label = jobs[job]
                try:
                    entries[label][1], entries[label][3] = job.result(), keys[label]
                except InterruptedError:
                    continue
                if done:
                    done(label)

    def _video(self, label: str):
        if self.needs_background(label):
            self.build_background(label)
        return tuple(self._entry(label)[:3])

    def set_options(self, options: Mapping[str, object]) -> None:
        """Change the settings of the same range and cameras: videos and the backgrounds the new settings
        still agree with are kept."""
        arguments = dot_arguments(self.session, {**DOT_DEFAULTS, **options})
        for name, value in arguments.items():
            if name == "dot_mask_seg_run":
                self.pipeline._dot_mask_revision = self.pipeline._check_mask_run(value) if value else None
            if hasattr(self.pipeline, "_" + name):
                setattr(self.pipeline, "_" + name, value)
        self.config = self.pipeline._dot_config()
        for label, entry in self._videos.items():
            entry[0].config = self.config
            entry[2] = self.config.detect_args(self._cams[label].camera_instance_id)

    def frame_number(self, label: str, time_s: float) -> int:
        return self._entry(label)[0].frame_at(time_s)

    def read(self, label: str, frame: int):
        return self._entry(label)[0].read(frame)

    def detect(self, label: str, frame: int, img=None, wait_for_background: bool = True):
        """``(image, accepted candidates, rejected blobs)`` of a frame. Without *wait_for_background* a background
        not made yet is left out, as if the settings used none."""
        from posetrak.detection import dot_check

        if wait_for_background:
            video, background, args = self._video(label)
        else:
            video, background, args = self._entry(label)[:3]
            background = None if self.needs_background(label) else background
        img = video.read(frame) if img is None else img
        with step_log.step(label, "detection", str(frame)):
            accepted, rejected = dot_check.detect(img, background, args)
        return img, accepted, rejected

    def explain(self, label: str, frame: int, point: tuple[float, float], img=None, radius: float | None = None) -> dict:
        """The detector's verdict at *point* of a frame (``dot_check.explain``) and the setting it was made with,
        under ``args``."""
        from posetrak.detection import dot_check

        video, background, args = self._video(label)
        img = video.read(frame) if img is None else img
        reach = {} if radius is None else {"radius": radius}
        result = {**dot_check.explain(img, background, args, point, **reach), "args": args, "camera": label,
                  "frame": frame}
        if self.labels is not None:
            result["run"] = self.labels.at_point(video, frame, img.shape[:2], point, self.mask_run, **reach)
        return result
