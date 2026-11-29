# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""hand_redetect_worker.py — Idea 3: automated hand redetection after a
manual edit, in the interactive keypoint editor.

Two request shapes, matching two access patterns already used elsewhere in
this codebase for the same underlying reason (seeking per-frame in
compressed video is expensive):

- `request_frame()`: a single (camera, frame) -- e.g. after a debounced
  post-edit trigger.
- `request_range()`: many frames across one contiguous span -- e.g. after an
  interpolation fill. Decoded as one forward walk over the span.

How a frame is read depends on the sequence's timing:

- Legacy sync anchors: frame numbers are OpenCV file frame indices. A single
  frame is one random seek, a range one seek and then sequential reads.
- A time map (the worker is given the frame ledgers): frame numbers are native
  ordinals, read through `ReviewDecoder`, one per video, which verifies the
  file and identifies each frame by its ledger timestamp. A frame it refuses or
  cannot read is skipped and reported through `skipped`; no other frame ever
  stands in for it.

Both call the same crop/candidate-selection/gate function the batch pipeline
already uses (`posetrak.detection.hand_refinement.detect_hand_in_crop`), and
on a pass, write the result via `app.pose.db_cache.write_hand_refinement`
(`source='hand_l.refined'`/`'hand_r.refined'`).

`redetect_hand` below is a small, pure function, separate from video, database
and Qt, in the same way as `HandRefinementPipeline._refine_one`.

See docs/roadmap/features/hand-detection-refinement/hand-detection-refinement-design.md,
"Idea 3" section.
"""
from __future__ import annotations

import collections
import logging
import sqlite3
from pathlib import Path
from posetrak.db.db import _connect
import threading
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QThread, Signal

_log = logging.getLogger(__name__)

try:
    # Importing backends_rtmpose first runs its Windows onnxruntime-gpu
    # DLL-path setup, which rtmlib.Hand also depends on internally -- same
    # reason posetrak.detection.hand_refinement does this.
    import posetrak.detection.backends_rtmpose as _rtmpose_backend  # noqa: F401
    from rtmlib import Hand as _Hand
    _RTMLIB_AVAILABLE = True
except ImportError:
    _RTMLIB_AVAILABLE = False


@dataclass(frozen=True, slots=True)
class HandRequest:
    """One hand to redetect on one frame, anchored on its wrist and elbow."""

    video_frame: int  # the frame number the sequence's observations use
    side: str  # "left" or "right"
    timestamp_s: float
    wrist: tuple[float, float]  # full-frame pixels
    elbow: tuple[float, float] | None  # None when not confidently known


def redetect_hand(
    hand_model,
    image: np.ndarray,
    wrist: tuple[float, float],
    elbow: tuple[float, float] | None,
) -> tuple[np.ndarray, float] | None:
    """Detect+gate one hand in *image*, returning (hand_kp[21,3], noise_scale)
    ready for `write_hand_refinement`, or None if no candidate passed the gate.

    Thin wrapper around `detect_hand_in_crop` -- kept separate from any
    video/DB/Qt machinery so it's directly unit-testable with a fake
    *hand_model* and a synthetic *image*, mirroring
    `HandRefinementPipeline._refine_one`'s same split in
    `posetrak.detection.hand_refinement`.
    """
    from posetrak.detection.hand_refinement import (
        _HAND_CONF_SCALE,
        _HAND_N_KP,
        _HAND_POSE_INPUT_WIDTH,
        detect_hand_in_crop,
    )

    result = detect_hand_in_crop(hand_model, image, wrist, elbow)
    if result is None:
        return None
    hand_kp = np.empty((_HAND_N_KP, 3), dtype=np.float32)
    hand_kp[:, 0] = result.keypoints[:, 0]
    hand_kp[:, 1] = result.keypoints[:, 1]
    hand_kp[:, 2] = result.scores * _HAND_CONF_SCALE
    noise_scale = result.crop_w_px / _HAND_POSE_INPUT_WIDTH
    return hand_kp, noise_scale


class HandRedetectWorker(QThread):
    """Background worker: redetect a hand on request, one frame or a range.

    Uses its own SQLite connection, like every other background worker in
    this codebase, so it never contends with the main thread's reads.
    Scoped to one (sequence, person) -- created/torn down alongside edit
    mode, the same lifecycle as `CropBackfillWorker`/`FrameCropCacheManager`
    (see `content_panels.py`'s `_set_edit_mode`).
    """

    result_ready = Signal(str, int)  # (camera_instance_id, video_frame)
    skipped = Signal(str)  # on a time map: which frames were not read, and why

    def __init__(
        self,
        db_path: str,
        sequence_id: str,
        person_id: int,
        cameras: list[dict],  # [{shot_video_id, camera_instance_id, file_path}, ...]
        parent=None,
        *,
        ledgers: dict | None = None,  # video id -> FrameLedger; only on a time map
    ) -> None:
        super().__init__(parent)
        if not _RTMLIB_AVAILABLE:
            raise ImportError(
                "rtmlib is required for HandRedetectWorker. "
                "Install from the rtmlib repository."
            )
        self._db_path = db_path
        self._sequence_id = sequence_id
        self._person_id = person_id
        self._file_path_by_svid = {c["shot_video_id"]: c["file_path"] for c in cameras}
        self._cam_id_by_svid = {c["shot_video_id"]: c["camera_instance_id"] for c in cameras}
        self._label_by_svid = {
            c["shot_video_id"]: c.get("label", c["camera_instance_id"]) for c in cameras
        }
        self._ledgers = ledgers
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._queue: collections.deque = collections.deque()
        self._hand_model = None

    def stop(self) -> None:
        """Signal the worker to stop and block until it actually has.

        Never return early -- see `CropBackfillWorker.stop()`/
        `WideCropExtractWorker.stop()` for why dropping the last reference to
        a QThread while it's still running is undefined behaviour in Qt.
        """
        with self._cv:
            self._stop_event.set()
            self._cv.notify_all()
        if not self.wait(3000):
            _log.warning("hand-redetect worker: still running 3s after stop() -- waiting")
            self.wait()

    def request_frame(self, svid: str, request: HandRequest) -> None:
        """Queue a single-frame redetect request (the debounced post-edit case)."""
        _log.info(
            "hand-redetect: queued single-frame request  svid=%s frame=%d side=%s",
            svid, request.video_frame, request.side,
        )
        with self._cv:
            self._queue.append(("frame", svid, (request,)))
            self._cv.notify_all()

    def request_range(self, svid: str, requests: list[HandRequest]) -> None:
        """Queue a range redetect request (the interpolation-fill case).

        Decoded as one forward walk from the first to the last requested frame,
        not a seek per frame; a frame requested for both hands is read once.
        """
        if not requests:
            _log.info(
                "hand-redetect: range request for svid=%s has no usable anchors, skipping", svid,
            )
            return
        frames = {r.video_frame for r in requests}
        _log.info(
            "hand-redetect: queued range request  svid=%s frames=[%d..%d] (%d frames, %d hands)",
            svid, min(frames), max(frames), len(frames), len(requests),
        )
        with self._cv:
            self._queue.append(("range", svid, tuple(requests)))
            self._cv.notify_all()

    def _get_hand_model(self):
        if self._hand_model is None:
            device = _rtmpose_backend._auto_device()
            self._hand_model = _Hand(to_openpose=False, backend="onnxruntime", device=device)
        return self._hand_model

    def run(self) -> None:  # noqa: C901
        import cv2

        from app.pose.db_cache import clear_disabled_hand_edits, write_hand_refinement

        try:
            conn = _connect(Path(self._db_path))  # Row factory: clear_disabled_hand_edits needs dict-style access
        except Exception:
            _log.exception("hand-redetect worker: failed to open DB")
            return

        caps: dict[str, object] = {}  # None sentinel = failed to open, don't retry
        decoders: dict = {}  # time map only: svid -> ReviewDecoder, used by this thread alone

        def get_cap(svid: str):
            if svid not in caps:
                cap = cv2.VideoCapture(self._file_path_by_svid.get(svid, ""))
                caps[svid] = cap if cap.isOpened() else None
                if caps[svid] is None:
                    _log.warning("hand-redetect worker: cannot open video svid=%s", svid)
            return caps[svid]

        def process_and_write(
            svid: str, frame_idx: int, timestamp_s: float, side: str, bgr,
            wrist: tuple[float, float], elbow: tuple[float, float] | None,
        ) -> None:
            # A bug in here must not kill the whole worker thread -- it did
            # exactly that during real-session testing (an uncaught
            # exception propagated out of the while-loop body, silently
            # ending run() after the very first request; every request
            # after that was queued but never processed again, with no
            # crash and no further log output). One bad request should log
            # and move on, not take the rest of the session down with it.
            try:
                _process_and_write_unsafe(
                    svid, frame_idx, timestamp_s, side, bgr, wrist, elbow,
                )
            except Exception:
                _log.exception(
                    "hand-redetect: unhandled error processing request  cam=%s frame=%d side=%s",
                    self._cam_id_by_svid.get(svid), frame_idx, side,
                )

        def _process_and_write_unsafe(
            svid: str, frame_idx: int, timestamp_s: float, side: str, bgr,
            wrist: tuple[float, float], elbow: tuple[float, float] | None,
        ) -> None:
            cam_id = self._cam_id_by_svid.get(svid)
            if cam_id is None:
                _log.warning(
                    "hand-redetect: no camera_instance_id for svid=%s -- check cameras list", svid,
                )
                return
            _log.info(
                "hand-redetect: processing  cam=%s frame=%d side=%s wrist=(%.1f,%.1f) elbow=%s",
                cam_id, frame_idx, side, wrist[0], wrist[1], elbow,
            )
            result = redetect_hand(self._get_hand_model(), bgr, wrist, elbow)
            if result is None:
                _log.info(
                    "hand-redetect: REJECTED (no candidate passed the gate)  cam=%s frame=%d side=%s",
                    cam_id, frame_idx, side,
                )
                return
            hand_kp, noise_scale = result
            write_hand_refinement(
                conn, self._sequence_id, cam_id, frame_idx, self._person_id,
                timestamp_s=timestamp_s, side=side, kp=hand_kp, noise_scale=noise_scale,
            )
            # "Auto-detect" mode's whole premise: a fresh redetection
            # supersedes stale disable-edits for this hand (never a
            # deliberate repositioning edit) -- see
            # clear_disabled_hand_edits' docstring. Requests only ever
            # reach this worker when the editor's "auto-detect" toggle is
            # on (see content_panels.py's _maybe_queue_hand_redetect /
            # _queue_hand_redetect_range), so this runs unconditionally
            # here -- the toggle is what gates it, not this call site.
            clear_disabled_hand_edits(conn, self._sequence_id, cam_id, frame_idx, side)
            _log.info(
                "hand-redetect: WROTE hand_%s.refined  cam=%s frame=%d  mean_conf=%.2f  noise_scale=%.3f",
                "l" if side == "left" else "r", cam_id, frame_idx,
                float(hand_kp[:, 2].mean()), noise_scale,
            )
            self.result_ready.emit(cam_id, frame_idx)

        def process_ledger_task(svid: str, by_frame: dict[int, list[HandRequest]]) -> None:
            from app.setup.review_frame_reader import ReviewDecoder

            failures: list[tuple[int, str]] = []
            # Ascending order lets the decoder carry on from one frame to the next.
            for frame_idx in sorted(by_frame):
                if self._stop_event.is_set():
                    _log.info("hand-redetect: stopped before frame=%d  svid=%s", frame_idx, svid)
                    break
                try:
                    if svid not in decoders:
                        ledger = self._ledgers.get(svid)
                        if ledger is None:
                            raise ValueError("not in the timing configuration")
                        decoders[svid] = ReviewDecoder(self._file_path_by_svid[svid], ledger)
                    # Hashing the file on first use and long decodes end on stop().
                    bgr = decoders[svid].read(frame_idx, self._stop_event.is_set)
                except InterruptedError:
                    _log.info("hand-redetect: stopped at frame=%d  svid=%s", frame_idx, svid)
                    break
                except Exception as error:
                    # A refusal, a missing file or a decode error: this frame is
                    # skipped and the others are still tried.
                    _log.warning(
                        "hand-redetect: frame not read, skipped  svid=%s frame=%d: %s",
                        svid, frame_idx, error,
                    )
                    failures.append((frame_idx, str(error)))
                    continue
                for r in by_frame[frame_idx]:
                    process_and_write(
                        svid, frame_idx, r.timestamp_s, r.side, bgr, r.wrist, r.elbow,
                    )
            if failures:
                first, reason = failures[0]
                more = f" and {len(failures) - 1} more" if len(failures) > 1 else ""
                self.skipped.emit(
                    f"Hands not redetected on {self._label_by_svid.get(svid, svid)} "
                    f"frame {first}{more}: {reason}"
                )

        def process_task(task) -> None:
            kind, svid, requests = task
            by_frame: dict[int, list[HandRequest]] = {}
            for r in requests:
                by_frame.setdefault(r.video_frame, []).append(r)
            if self._ledgers is not None:
                process_ledger_task(svid, by_frame)
                return
            cap = get_cap(svid)
            if cap is None:
                return
            if kind == "frame":
                (r,) = requests
                frame_idx = r.video_frame
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, bgr = cap.read()
                if not ok:
                    _log.warning(
                        "hand-redetect: frame read failed  svid=%s frame=%d", svid, frame_idx,
                    )
                    return
                actual = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                if actual != frame_idx:
                    # cv2's frame-index seeking is known to drift on
                    # inter-frame-coded video -- surface it rather than
                    # silently cropping around the wrong image.
                    _log.warning(
                        "hand-redetect: seek drift  requested frame=%d  actually decoded=%d"
                        "  svid=%s -- gate may reject due to wrong crop",
                        frame_idx, actual, svid,
                    )
                process_and_write(svid, frame_idx, r.timestamp_s, r.side, bgr, r.wrist, r.elbow)

            else:  # "range"
                last_frame = max(by_frame)
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(by_frame))
                while True:
                    if self._stop_event.is_set():
                        break
                    ok, bgr = cap.read()
                    if not ok:
                        _log.warning(
                            "hand-redetect: range read failed, stopping early  svid=%s"
                            " last_requested=%d", svid, last_frame,
                        )
                        break
                    # POS_FRAMES after read() reports the index of the
                    # *next* frame to decode -- one past what we just got.
                    # Trust this over a manually incremented counter: cv2's
                    # seek is known to drift on inter-frame-coded video,
                    # and a naive counter would silently process an anchor
                    # against the wrong image once that happens.
                    cur = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                    for r in by_frame.get(cur, ()):
                        process_and_write(
                            svid, cur, r.timestamp_s, r.side, bgr, r.wrist, r.elbow,
                        )
                    if cur >= last_frame:
                        break

        try:
            while True:
                with self._cv:
                    while not self._queue and not self._stop_event.is_set():
                        self._cv.wait(0.5)
                    if not self._queue and self._stop_event.is_set():
                        return
                    task = self._queue.popleft()

                try:
                    process_task(task)
                except Exception:
                    # Belt-and-braces on top of process_and_write's own
                    # try/except: anything unexpected here (video I/O,
                    # dequeue bookkeeping) must not silently end run() --
                    # see process_and_write's comment for why that's a real
                    # failure mode this worker already hit once.
                    _log.exception("hand-redetect: unhandled error processing task %r", task[0])
        finally:
            for cap in caps.values():
                if cap is not None:
                    cap.release()
            for decoder in decoders.values():
                decoder.close()
            conn.close()
