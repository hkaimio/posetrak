# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""dot_check.py — try dot detection settings on single frames and say why a dot is not detected.

Everything goes through ``detect_blobs()``, the detector of the detection runs: the reason of a
missing dot is the test that rejected its blob, and a setting is reported as letting it pass only
if the detector accepts a candidate there with that one setting changed. Nothing is written to
the session.

A frame and a background are those a detection run with the same time range and settings reads:
the same frame numbers, the same background samples. On a time map the frames are read by the
review reader, which finds a frame by its time stamp instead of decoding up to it. Backgrounds
take a pass over the range, so they are kept as PNG files in a directory beside the session.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from app.pose.db_cache import decode_dot_candidates
from posetrak.detection import step_log
from posetrak.detection.dot_blob_detector import BlobCandidate, RejectedBlob, detect_blobs
from posetrak.detection.marker_pipeline import (
    DotDetectionConfig, FrameSource, MarkerCameraInfo, MarkerDetectionPipeline, _compute_dot_background,
    _subject_cover, background_sample_frames, file_frames,
)
from posetrak.db.video_indexes import stored_keyframes
from posetrak.markers.review import SECTION_SLOTS, effective_slot, load_edits
from posetrak.markers.tracklets import collect_tracklets

POINT_RADIUS_PX = 10.0      # a blob this near the asked point is the dot asked about
SAME_PX = 3.0               # two runs' candidates this near are the same dot
SCREEN_MIN_FRAMES = 15      # proposals leave out shorter tracklets of a masked subject
SCREEN_MASK_PX = 8.0        # and grow the mask by this much
_TRACKLET_REACH = 600       # frames read on each side to measure a tracklet


def cache_dir(session_path: str | Path) -> Path:
    return Path(f"{session_path}.dot-backgrounds")


class CheckVideo:
    """One camera's frames and background, as a run of *pipeline*'s settings reads them."""

    def __init__(self, session: sqlite3.Connection, pipeline: MarkerDetectionPipeline, cam: MarkerCameraInfo,
                 config: DotDetectionConfig, cache: Path | None, decoder=None, native=None, times=None) -> None:
        """*decoder*: the decoder of an earlier :class:`CheckVideo` of the same file, kept open with its
        verified file and decoded frames when only the range changed. *native*: ``native_mask_frames`` of the
        pipeline's timing, which every camera of a checker shares (loading it reads all cameras' frame lists).
        *times*: a dict shared by a checker's cameras, which holds each file's frame times (the same for every
        range of one timing) once they are worked out."""
        self.session, self.cam, self.config, self.cache = session, cam, config, cache
        self._ordinal_cache, self._ordinal_source = None, None
        self.pipeline = pipeline
        job = pipeline._policy_job
        self._keyframes = None
        if job is None:
            self._decoder = None
            first, last = pipeline._frame_range(cam)
            self._ordinal_cache = range(first, last)
        else:
            from app.setup.review_frame_reader import ReviewDecoder
            from posetrak.db.seg_revisions import native_mask_frames
            from posetrak.detection.policy_markers import _frames_in_range
            from posetrak.sync.policy_frames import camera_timing
            from posetrak.sync.time_map import TimeMap

            native = native or native_mask_frames(session, pipeline._sync_config_id)
            if native is None:
                raise ValueError("Checking single frames of a chaptered recording is not supported.")
            ledger = native.ledgers[cam.shot_video_id]
            if decoder is not None and decoder.path == Path(cam.file_path) and decoder.ledger == ledger:
                self._decoder = decoder
            else:
                self._decoder = ReviewDecoder(cam.file_path, ledger)
            self._decoder.label = cam.label
            shared = {} if times is None else times

            def ordinals() -> range:
                # Only the background and a run read the range's frame list; showing a frame does not, so the
                # frame times (seconds on a long time map) are worked out when one of those asks.
                timeline = TimeMap.from_snapshot(job.policy.configuration)
                if cam.shot_video_id not in shared:
                    with step_log.step(cam.label, "frame times"):
                        shared[cam.shot_video_id] = camera_timing(timeline, cam.shot_video_id).times_s
                return _frames_in_range(timeline, cam.shot_video_id, pipeline._time_start_s, pipeline._time_end_s,
                                        shared[cam.shot_video_id])
            self._ordinal_source = ordinals
            self._timing = native.timing
            self._keyframes = stored_keyframes(session, cam.shot_video_id, len(ledger.frames))
            if self._keyframes is None:
                from posetrak.analysis.native_source import packet_index

                # A run without a stored frame list takes the key frames from the packets.
                try:
                    self._keyframes = packet_index(cam.file_path, cam.shot_video_id, ledger)[1]
                except (ValueError, OSError):
                    pass  # the run decodes the file for its list; until then the samples are evenly spaced

    @property
    def _ordinals(self) -> range:
        """The frame ordinals of the pipeline's range in this file."""
        if self._ordinal_cache is None:
            self._ordinal_cache = self._ordinal_source()
        return self._ordinal_cache

    @_ordinals.setter
    def _ordinals(self, value) -> None:
        self._ordinal_cache = value

    def verify_file(self, cancelled=lambda: False) -> None:
        """Check the video file against the timing's ledger now (once; reading a frame does not repeat it)."""
        if self._decoder is not None:
            self._decoder.verify(cancelled)

    def frame_at(self, time_s: float) -> int:
        timing = self.pipeline._sync_table if self._decoder is None else self._timing
        frame = timing.lookup(time_s, self.cam.shot_video_id)
        if frame is None:
            raise ValueError(f"{self.cam.label}: no frame at {time_s} s")
        return int(frame)

    def read(self, frame: int) -> np.ndarray:
        if self._decoder is not None:
            return self._decoder.read(frame)
        with closing(file_frames(self.cam.file_path, frame, frame + 1)(1)) as stream:
            for _, img in stream:
                return img
        raise ValueError(f"{self.cam.label}: frame {frame} cannot be read")

    def _frames(self) -> tuple[FrameSource, int]:
        ordinals = self._ordinals
        if not ordinals:
            raise ValueError(f"{self.cam.label}: no frames in the time range")
        if self._decoder is None:
            return file_frames(self.cam.file_path, ordinals[0], ordinals[-1] + 1), len(ordinals)

        def every(n: int):
            for o in ordinals:
                if (o - ordinals[0]) % n == 0:
                    yield o, self._decoder.read(o)
        return every, ordinals[-1] + 1 - ordinals[0]

    def background_samples(self) -> list[int] | None:
        """The frames the background is made of, as a run over the same range reads them (None: in one
        pass at even spacing, as a video file without frame list is read)."""
        if self._decoder is None or self._keyframes is None:
            return None
        return background_sample_frames(self._ordinals, self._keyframes, self.config.bg_sample_count)

    def background_key(self) -> list | None:
        """What the background depends on (None: the settings use none); equal keys give the same background."""
        cfg = self.config
        if not cfg.uses_background():
            return None
        stat = Path(self.cam.file_path).stat() if Path(self.cam.file_path).is_file() else None
        samples = self.background_samples()
        return [self.cam.shot_video_id, self.cam.file_path, stat and stat.st_size, stat and stat.st_mtime_ns,
                self._ordinals[0], self._ordinals[-1], len(self._ordinals), cfg.bg_sample_count,
                cfg.mask_seg_run, cfg.mask_revision, cfg.mask_margin_px if cfg.mask_seg_run else None,
                # the frames the median is taken over; a background of other frames is another picture
                "even" if samples is None else hashlib.sha256(json.dumps(samples).encode()).hexdigest()[:16]]

    def background(self, progress=None, session=None, cancelled=lambda: False) -> np.ndarray | None:
        """The background of the settings, from the cache if it holds it; None if they use none.
        *progress*, if given, is called with the share (0..1) of the sample frames read. *session* is a
        connection of the calling thread (default: the checker's); *cancelled* stops the reading."""
        cfg = self.config
        if not cfg.uses_background():
            return None
        session = session or self.session
        frames, span = self._frames()
        wanted = self.background_samples()
        total = len(wanted) if wanted is not None else max(cfg.bg_sample_count, 1)

        def reporting(stream):
            try:
                for done, item in enumerate(stream, 1):
                    if cancelled():
                        raise InterruptedError("Background cancelled")
                    if progress is not None:
                        progress(min(done / total, 1.0))
                    yield item
            finally:
                stream.close()

        sampled = None if wanted is None else (lambda: reporting(self._read_all(wanted)))
        path = None
        if self.cache is not None and Path(self.cam.file_path).is_file():
            key = self.background_key()
            path = self.cache / f"{hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24]}.png"
            if path.exists():
                return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        cover = None
        if cfg.mask_seg_run:
            def cover(frame, shape):
                return _subject_cover(session, cfg, self.cam.shot_video_id, frame, shape)
        every = (lambda step: reporting(frames(step))) if wanted is None else frames
        with step_log.step(self.cam.label, "background total"):
            background = _compute_dot_background(every, span, cfg.bg_sample_count, self.cam.label, cover, sampled)
        if path is not None and background is not None:
            path.parent.mkdir(exist_ok=True)
            cv2.imencode(".png", background)[1].tofile(path)
        return background

    def _read_all(self, wanted):
        spent = 0.0
        try:
            for ordinal in wanted:
                start = time.perf_counter()
                img = self._decoder.read(ordinal)
                spent += time.perf_counter() - start
                yield ordinal, img
        finally:
            step_log.write(self.cam.label, "background samples", spent, f"{len(wanted)} frames")


def detect(img: np.ndarray, background: np.ndarray | None, args: dict) -> tuple[list[BlobCandidate], list[RejectedBlob]]:
    """The candidates and the rejected blobs of a BGR frame; *args* from ``DotDetectionConfig.detect_args``."""
    rejected: list[RejectedBlob] = []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return detect_blobs(gray, background=background, bgr=img, rejected=rejected, **args), rejected


def _nearest_candidate(candidates, point, radius):
    near = [(math.hypot(b.cx - point[0], b.cy - point[1]), b) for b in candidates]
    near = [x for x in near if x[0] <= radius]
    return min(near, key=lambda x: x[0])[1] if near else None


def _passes(img, background, args, point, radius) -> list[dict]:
    """The single settings under which the detector accepts a candidate at *point*: for each setting
    the value nearest the current one. If none does, a lower threshold together with one other change:
    the veto only on unchanged background, or a smaller minimum area. A larger maximum area is tried
    only on its own."""
    # A crop wide enough that a blob it cuts is longer than any dot; the same detector on less picture.
    half = 160
    x0, y0 = max(0, int(point[0]) - half), max(0, int(point[1]) - half)
    cut = (slice(y0, int(point[1]) + half), slice(x0, int(point[0]) + half))
    crop, back = img[cut], None if background is None else background[cut]
    local = (point[0] - x0, point[1] - y0)

    def accepts(**change) -> bool:
        return _nearest_candidate(detect(crop, back, {**args, **change})[0], local, radius) is not None

    thresholds = range(args["threshold"] - 5, max(1, round(args["threshold"] * 0.4)) - 1, -5)
    ladders = {"threshold": thresholds,
               "min_area": [a for a in (3.0, 2.0, 1.0) if a < args["min_area"]]}
    ladders["max_area"] = [a for a in (600.0, 800.0, 1000.0, 1500.0, 2000.0) if a > args["max_area"]]
    if background is not None and args["background_mode"] == "blacklist":
        ladders["blacklist_frac"] = [f for f in (0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05) if f > args["blacklist_frac"]]
        if not args["blacklist_unchanged"]:
            ladders["blacklist_unchanged"] = [True]
    if args["max_saturation"] < 255.0:
        ladders["max_saturation"] = [v for v in range(int(args["max_saturation"]) + 10, 256, 10)] + [255.0]
    found = []
    for name, values in ladders.items():
        for value in values:
            if accepts(**{name: value}):
                found.append({name: value})
                break
    if not found:
        others = [{"min_area": a} for a in (2.0, 1.0) if a < args["min_area"]]
        if "blacklist_unchanged" in ladders:
            others.insert(0, {"blacklist_unchanged": True})
        for other in others:
            value = next((t for t in thresholds if accepts(threshold=t, **other)), None)
            if value is not None:
                return [{"threshold": value, **other}]
    return found


def explain(img: np.ndarray, background: np.ndarray | None, args: dict, point: tuple[float, float],
            radius: float = POINT_RADIUS_PX) -> dict:
    """Why the detector has, or has not, a candidate within *radius* of *point*.

    Returns
    -------
    dict
        ``reason``: ``detected``; ``below_threshold``; the test that rejected the nearest blob
        there (``too_small``, ``too_large``, ``shape``, ``saturation``, ``background``); or
        ``nothing`` (bright pixels, but no blob near the point). ``peak``: the brightest pixel
        within *radius* in what the threshold sees (the residual in 'subtract' mode); ``around``:
        the median brightness of a wider square, for the contrast. ``blob``: the candidate or the
        rejected blob. ``passes``: see :func:`_passes`; empty if detected.
    """
    accepted, rejected = detect(img, background, args)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x, y, r = round(point[0]), round(point[1]), round(radius)

    def window(a, half):
        return a[max(0, y - half):y + half + 1, max(0, x - half):x + half + 1]

    seen = cv2.subtract(gray, background) if background is not None and args["background_mode"] == "subtract" else gray
    disk = np.zeros(gray.shape, np.uint8)
    cv2.circle(disk, (x, y), r, 1, -1)
    out = {"peak": int(window(seen, r)[window(disk, r) > 0].max(initial=0)), "around": int(np.median(window(gray, 24))),
           "blob": None, "passes": []}
    found = _nearest_candidate(accepted, point, radius)
    if found is not None:
        return {**out, "reason": "detected",
                "blob": {"x": found.cx, "y": found.cy, "area": found.area, "compactness": found.compactness}}
    near = []
    for blob in rejected:
        inside = cv2.pointPolygonTest(blob.contour, (float(point[0]), float(point[1])), True)
        distance = 0.0 if inside >= 0 else -inside
        if distance <= radius:
            near.append((distance, math.hypot(blob.cx - point[0], blob.cy - point[1]), blob))
    if near:
        blob = min(near, key=lambda n: n[:2])[2]
        out["blob"] = {"x": blob.cx, "y": blob.cy, "area": blob.area, "compactness": blob.compactness,
                       "length": blob.major_axis_px, "width": blob.minor_axis_px, "value": blob.value}
        out["reason"] = blob.reason
    else:
        out["reason"] = "below_threshold" if out["peak"] <= args["threshold"] else "nothing"
    out["passes"] = _passes(img, background, args, point, radius)
    return out


class RunLabels:
    """A detection run's stored candidates and the review decisions about its tracklets."""

    def __init__(self, session: sqlite3.Connection, run_id: str) -> None:
        row = session.execute("SELECT trial_id, config_json, seg_quality_run_id, seg_revision FROM detection_runs"
                              " WHERE id = ?", (run_id,)).fetchone()
        record = json.loads(row["config_json"] or "{}").get("dot_detection")
        if record is None:
            raise ValueError(f"Detection run {run_id} detected no dots.")
        self.session, self.run_id = session, run_id
        self.config = DotDetectionConfig.from_record(record)
        trials = [row["trial_id"]] if row["trial_id"] else [r[0] for r in session.execute(
            "SELECT DISTINCT trial_id FROM dot_assignment_edits WHERE detection_run_id = ?", (run_id,))]
        self.edits: dict[tuple[str, int], list] = {}
        for trial in trials:
            for e in load_edits(session, trial, run_id):
                self.edits.setdefault((e.camera_id, e.tracklet_id), []).append(e)

    def candidates(self, video_id: str, frame: int) -> np.ndarray:
        row = self.session.execute(
            "SELECT keypoints FROM detection_keypoints WHERE detection_run_id = ? AND shot_video_id = ?"
            " AND video_frame = ? AND region_type = 'dots'", (self.run_id, video_id, frame)).fetchone()
        return decode_dot_candidates(bytes(row[0])) if row else np.zeros((0, 9))

    def label(self, camera_id: str, tracklet_id: int, frame: int) -> str | None:
        """The slot a person has decided the tracklet has at *frame*, None without one."""
        slot, origin = effective_slot(None, self.edits.get((camera_id, tracklet_id), []), frame)
        return slot if origin == "edit" and slot not in SECTION_SLOTS else None

    def on_mask(self, mask_run: str | None, video_id: str, frame: int, shape, point) -> bool | None:
        """Whether *point* is on a subject's mask as the proposals see it; None without a mask."""
        if mask_run is None:
            return None
        cfg = replace(self.config, mask_seg_run=mask_run, mask_margin_px=SCREEN_MASK_PX,
                      mask_revision=self.config.mask_revision if mask_run == self.config.mask_seg_run else None)
        if cfg.mask_revision is None:
            from posetrak.db.seg_revisions import newest_closed_revision
            cfg = replace(cfg, mask_revision=newest_closed_revision(self.session, mask_run))
        cover = _subject_cover(self.session, cfg, video_id, frame, shape)
        if cover is None:
            return None
        x, y = min(shape[1] - 1, max(0, int(point[0]))), min(shape[0] - 1, max(0, int(point[1])))
        return bool(cover[y, x])

    def at_point(self, video: CheckVideo, frame: int, shape, point, mask_run: str | None,
                 radius: float = POINT_RADIUS_PX) -> dict | None:
        """What the run has at *point*: the tracklet, how long it is, whether it is on the mask and
        what was decided about it. None if the run has no candidate there."""
        found = self.candidates(video.cam.shot_video_id, frame)
        if not len(found):
            return None
        distance = np.hypot(found[:, 0] - point[0], found[:, 1] - point[1])
        if distance.min() > radius:
            return None
        c = found[int(distance.argmin())]
        tracklet = int(c[8])
        frames = 1
        if tracklet >= 0:
            frames = len(collect_tracklets(self.session, self.run_id, video.cam.shot_video_id,
                                           frame - _TRACKLET_REACH, frame + _TRACKLET_REACH)[tracklet])
        return {"tracklet": tracklet, "tracklet_frames": frames, "too_short": frames < SCREEN_MIN_FRAMES,
                "on_mask": self.on_mask(mask_run, video.cam.shot_video_id, frame, shape, c[:2]),
                "slot": self.label(video.cam.camera_instance_id, tracklet, frame)}

    def compare(self, video: CheckVideo, frame: int, img: np.ndarray, background, args: dict,
                accepted: list[BlobCandidate], mask_run: str | None) -> dict:
        """Labelled dots of the run kept and lost under other settings at one frame, and the candidates
        the run does not have, in all and on the mask (None without a mask)."""
        old = self.candidates(video.cam.shot_video_id, frame)
        new = np.array([[b.cx, b.cy] for b in accepted]).reshape(-1, 2)

        def near(points, xy):
            return bool(len(points)) and float(np.hypot(*(points[:, :2] - xy).T).min()) <= SAME_PX

        kept, lost = 0, []
        for c in old:
            slot = self.label(video.cam.camera_instance_id, int(c[8]), frame)
            if slot is None:
                continue
            if near(new, c[:2]):
                kept += 1
            else:
                why = explain(img, background, args, (float(c[0]), float(c[1])), SAME_PX)
                lost.append({"slot": slot, "x": float(c[0]), "y": float(c[1]), "reason": why["reason"]})
        added = [xy for xy in new if not near(old, xy)]
        on = [self.on_mask(mask_run, video.cam.shot_video_id, frame, img.shape[:2], xy) for xy in added]
        return {"kept": kept, "lost": lost, "added": len(added),
                "added_on_mask": None if mask_run is None else sum(bool(o) for o in on)}


_REASON_TEXT = {
    "detected": "detected",
    "below_threshold": "no pixel above the threshold {threshold}",
    "too_small": "blob under the minimum area {min_area}",
    "too_large": "blob over the maximum area {max_area}",
    "shape": "blob is neither a round dot nor a blur streak",
    "saturation": "blob is too saturated for --dot-max-saturation {max_saturation}",
    "background": "vetoed: the background is bright there (--dot-blacklist-frac {blacklist_frac})",
    "nothing": "bright pixels, but no blob near the point",
}


def reason_text(reason: str, args: dict) -> str:
    """The sentence for a reason of :func:`explain`, with the settings it names filled in."""
    return _REASON_TEXT[reason].format(**args)


def change_text(change: dict) -> str:
    """The sentence for one entry of the ``passes`` of :func:`explain`: the single setting that lets the dot pass."""
    return " and ".join(
        "the veto only on unchanged background (--dot-veto-unchanged)" if k == "blacklist_unchanged"
        else f"--dot-{k.replace('_', '-')} {v:g}" for k, v in change.items())


def verdict_lines(result: dict) -> list[str]:
    """The answer of :func:`explain` for a person: the reason in words, what the detector saw there, the one setting that
    would let the dot pass if there is one and, if the result carries the stored run's view of the place
    (``run``), what the run has there."""
    args, blob = result["args"], result["blob"]
    lines = [f"{result['camera']} frame {result['frame']}: {reason_text(result['reason'], args)}",
             f"  peak {result['peak']}, surroundings {result['around']}"]
    if blob:
        lines.append("  blob: " + ", ".join(f"{k} {v:.2f}" for k, v in blob.items()))
    if result["reason"] != "detected":
        lines += ["  would be detected with " + change_text(change) for change in result["passes"]]
        if not result["passes"]:
            lines.append("  no setting tried lets it pass")
    if "run" in result:
        found = result["run"]
        if found is None:
            lines.append("  the run has no candidate here")
        else:
            screened = [f"under {SCREEN_MIN_FRAMES} frames" if found["too_short"] else "",
                        "off the mask" if found["on_mask"] is False else ""]
            lines.append(f"  the run has it: tracklet {found['tracklet']}, {found['tracklet_frames']} frames, "
                         f"decision {found['slot'] or 'none'}"
                         + "".join(f"; {s}: proposals leave it out" for s in screened if s))
    return lines


WHY_LINE_CHARS = 70
_WHY_SHORT = {
    "too_small": "too small", "too_large": "too large", "shape": "not round, not a streak",
    "saturation": "too coloured", "background": "background bright",
}
_PASS_NAME = {"threshold": "", "min_area": "min size ", "max_area": "max size ", "blacklist_frac": "veto ", "max_saturation": "saturation ",
              "blacklist_unchanged": "veto on changes only"}


def _passes_text(passes: list[dict]) -> str:
    if not passes:
        return ""
    change = passes[0]
    parts = []
    for name, value in change.items():
        word = _PASS_NAME.get(name, name)
        parts.append(word.strip() if value is True else f"{word}{value:g}")
    return " · passes at " + " and ".join(parts)


def why_line(result: dict) -> tuple[str, str]:
    """The answer of :func:`explain` as one line of at most :data:`WHY_LINE_CHARS` characters, and the details
    (the full sentences of :func:`verdict_lines`) for its tooltip.

    ``rejected: background bright (veto 0.70) · passes at veto 1.0``, ``no dot: brightest 162, threshold 235 ·
    passes at 160``, ``candidate · 4.4 px wide, round``.
    """
    args, blob, reason = result["args"], result["blob"], result["reason"]
    if reason == "detected":
        width = 2 * math.sqrt(max(blob["area"], 0.0) / math.pi)
        shape = "round" if blob["compactness"] >= 0.7 else "elongated"
        line = f"candidate · {width:.1f} px wide, {shape}"
    elif reason in _WHY_SHORT:
        setting = {"too_small": f" (min {args['min_area']:g})", "too_large": f" (max {args['max_area']:g})",
                   "background": f" (veto {args['blacklist_frac']:.2f})",
                   "saturation": f" (max {args['max_saturation']:g})"}.get(reason, "")
        line = f"rejected: {_WHY_SHORT[reason]}{setting}{_passes_text(result['passes'])}"
    elif reason == "below_threshold":
        line = f"no dot: brightest {result['peak']}, threshold {args['threshold']}{_passes_text(result['passes'])}"
    else:
        line = "no dot: bright pixels, but no blob here" + _passes_text(result["passes"])
    run = result.get("run")
    if "run" in result and reason != "detected" and run is not None:
        line += " · in the run"
    if len(line) > WHY_LINE_CHARS:
        line = line[:WHY_LINE_CHARS - 1] + "…"
    return line, "\n".join(verdict_lines(result))
