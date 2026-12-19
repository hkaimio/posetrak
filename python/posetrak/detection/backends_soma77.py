# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""backends_soma77.py — a 77-keypoint (SOMA-77) DINOv3 ViTPose model run through ONNX Runtime.

The model is the 2D pose network of NVIDIA's GEM-X release (``onnx/vitpose.onnx``): a DINOv3 ViT-H backbone with a
heatmap head, input 3 x 256 x 192, output 77 heatmaps of 64 x 48. The keypoints are the joint
centres of the SOMA skeleton (``pose_models.SOMA77_NAMES``), not surface landmarks.

Pre- and post-processing follow GEM-X's ``VitPoseExtractor``: the person box becomes a square of side
``s`` around its centre, warped to 256 x 256 of which the central 192 columns are the model input
(the model sees a window 192/255 s wide and 256/255 s high); heatmaps of the image and of its mirror are
averaged (mirrored through ``FLIP_PAIRS``) and decoded by the peak cell with a parabolic sub-cell refinement
(GEM-X's own quarter-cell step is available as ``refine="sign"``); the confidence is the heatmap peak.

A cell index ``i`` stands for the centre of the cell, ``i + 0.5``; GEM-X's decoder uses ``i``, which puts every
keypoint half a cell (about 1.3% of the person's box height) left of and above where the multi-camera geometry
places it. The difference is the same in every camera and does not matter for a single camera, but it is a
systematic triangulation error with several. It is independent of the crop size and of the refinement.

A box much wider than tall is clipped by the 192/255 window; callers that track people in horizontal
poses need to account for that.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from posetrak.detection import stage_timing as st
from posetrak.detection.backends import PersonDetection, PoseResult, register_estimator
from posetrak.detection.kp_candidates import CandidateOptions, extract_candidates
from posetrak.detection.pose_models import SOMA77_FLIP_PAIRS as FLIP_PAIRS
from posetrak.detection.pose_models import SOMA77_NAMES, SOMA77_PARENTS  # noqa: F401  (re-exported)

INPUT_H, INPUT_W = 256, 192
HEATMAP_H, HEATMAP_W = 64, 48
BOX_ENLARGE = 1.6         # box side = BOX_ENLARGE * the longer side of the person box; at 1.2 the model
                          # sometimes returns the whole pose at half scale about the crop centre when the
                          # person fills the crop, which a larger crop avoids (spike notes)
CROP_SPAN = 255.0         # the box side spans pixel indices 0..255 of the 256 x 256 crop: one crop pixel is s / 255
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def crop_square(bbox_cxcywh: np.ndarray, enlarge: float = BOX_ENLARGE) -> tuple[float, float, float]:
    """(cx, cy, s): the square the model's input window is cut from, from a centre-format box."""
    cx, cy, w, h = (float(v) for v in bbox_cxcywh)
    return cx, cy, max(w, h) * enlarge


def preprocess(frame_bgr: np.ndarray, cx: float, cy: float, s: float) -> np.ndarray:
    """float32 [3, 256, 192] model input for the square of side *s* centred on (cx, cy)."""
    half = s / 2
    src = np.array([[cx - half, cy - half], [cx + half, cy - half], [cx, cy]], dtype=np.float32)
    dst = np.array([[0, 0], [CROP_SPAN, 0], [CROP_SPAN / 2, CROP_SPAN / 2]], dtype=np.float32)
    crop = cv2.warpAffine(frame_bgr, cv2.getAffineTransform(src, dst), (256, 256), flags=cv2.INTER_LINEAR)
    rgb = (crop[..., ::-1].astype(np.float32) / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[:, :, 32:224])


def flip_heatmaps(heatmaps: np.ndarray) -> np.ndarray:
    """Heatmaps of a mirrored image turned back to the image's own left and right: [K, H, W]."""
    out = heatmaps.copy()
    for left, right in FLIP_PAIRS:
        out[left], out[right] = heatmaps[right], heatmaps[left]
    return out[:, :, ::-1]


def cells_to_frame(px, py, cx: float, cy: float, s: float):
    """Frame pixels of heatmap positions (*px*, *py*), given in cells with the cell index at its left edge.

    The window the model sees is 192 x 256 crop pixels of s / 255 frame pixels each, around (cx, cy); a position
    is placed at the centre of its cell, so index ``i`` maps to ``i + 0.5``.
    """
    # Cell i covers input pixels 4i..4i+3 of the window, whose first column is crop column 32; its centre in crop
    # pixel indices (pixel centres at integers) is 32 + 4i + 1.5 horizontally and 4i + 1.5 vertically, and the
    # crop centre 127.5 is the box centre.
    step = s / CROP_SPAN
    cell = INPUT_H / HEATMAP_H
    return (cx + ((np.asarray(px) + 0.5) * cell + 32 - 0.5 - CROP_SPAN / 2) * step,
            cy + ((np.asarray(py) + 0.5) * cell - 0.5 - CROP_SPAN / 2) * step)


def decode(heatmaps: np.ndarray, cx: float, cy: float, s: float, refine: str = "parabolic") -> np.ndarray:
    """float32 [K, 3] (x, y, confidence) in frame pixels from heatmaps [K, H, W].

    The peak is the heatmap's maximum cell. *refine* places the keypoint inside the cell: ``"parabolic"`` fits a
    parabola through the logarithm of the peak and its two neighbours on each axis (the position of a Gaussian
    peak, to a fraction of a cell), ``"sign"`` is GEM-X's step of a quarter cell towards the higher neighbour,
    which leaves the keypoints on a grid a quarter of a cell apart.
    """
    k, h, w = heatmaps.shape
    flat = heatmaps.reshape(k, -1)
    index = flat.argmax(-1)
    px = (index % w).astype(np.float64)
    py = (index // w).astype(np.float64)
    logs = np.log(np.maximum(heatmaps, 1e-4)) if refine == "parabolic" else None
    for i in range(k):
        x, y = int(px[i]), int(py[i])
        if refine == "sign":
            if 1 < x < w - 1:
                px[i] += np.sign(heatmaps[i, y, x + 1] - heatmaps[i, y, x - 1]) * 0.25
            if 1 < y < h - 1:
                py[i] += np.sign(heatmaps[i, y + 1, x] - heatmaps[i, y - 1, x]) * 0.25
        elif refine == "parabolic":
            if 0 < x < w - 1:
                before, peak, after = logs[i, y, x - 1], logs[i, y, x], logs[i, y, x + 1]
                curvature = before - 2 * peak + after
                if curvature < 0:
                    px[i] += np.clip(0.5 * (before - after) / curvature, -0.5, 0.5)
            if 0 < y < h - 1:
                before, peak, after = logs[i, y - 1, x], logs[i, y, x], logs[i, y + 1, x]
                curvature = before - 2 * peak + after
                if curvature < 0:
                    py[i] += np.clip(0.5 * (before - after) / curvature, -0.5, 0.5)
        else:
            raise ValueError(f"unknown refinement {refine!r}")
    out = np.empty((k, 3), dtype=np.float32)
    out[:, 0], out[:, 1] = cells_to_frame(px, py, cx, cy, s)
    out[:, 2] = flat.max(-1)
    return out


def mask_cells(inside: np.ndarray, native_w: float, native_h: float, cx: float, cy: float, s: float) -> np.ndarray:
    """float32 [64, 48]: 1 where the centre of a heatmap cell of the crop lies on the mask, else 0.

    *inside* is the mask (non-zero on the person, grown by a margin) at any resolution covering the whole
    frame of native size *native_w* x *native_h*; cells outside the frame count as off the mask.
    """
    mask_h, mask_w = inside.shape
    xs, ys = cells_to_frame(np.arange(HEATMAP_W) + 0.0, np.arange(HEATMAP_H) + 0.0, cx, cy, s)
    gx = np.clip((xs / native_w * mask_w).astype(int), 0, mask_w - 1)
    gy = np.clip((ys / native_h * mask_h).astype(int), 0, mask_h - 1)
    cells = inside[np.ix_(gy, gx)].astype(np.float32)
    on_frame = (xs[None, :] >= 0) & (xs[None, :] < native_w) & (ys[:, None] >= 0) & (ys[:, None] < native_h)
    return np.where(on_frame, cells, 0.0).astype(np.float32)


def gate_heatmaps(heatmaps: np.ndarray, cells: np.ndarray, floor: float = 0.0) -> np.ndarray:
    """Heatmaps [K, H, W] multiplied by the person-mask cells [H, W]; *floor* keeps that share of off-mask cells."""
    return heatmaps * (floor + (1.0 - floor) * cells)[None]


class Soma77Onnx:
    """The model in an ONNX Runtime session."""

    def __init__(self, model_path: str | Path, providers: tuple[str, ...] | None = None) -> None:
        import onnxruntime as ort

        try:                         # torch brings the CUDA runtime DLLs onnxruntime-gpu needs on Windows
            import torch  # noqa: F401
        except ImportError:
            pass
        options = ort.SessionOptions()
        options.log_severity_level = 3   # the exported graph declares its output batch size as 1; it takes any
        self.session = ort.InferenceSession(
            str(model_path), options, providers=list(providers or ("CUDAExecutionProvider", "CPUExecutionProvider")))

    def heatmaps(self, batch: np.ndarray) -> np.ndarray:
        """float32 [B, 77, 64, 48] for a batch [B, 3, 256, 192]."""
        return self.session.run(None, {"imgs": np.ascontiguousarray(batch, dtype=np.float32)})[0]

    def keypoints(self, frame_bgr: np.ndarray, bbox_cxcywh: np.ndarray, flip_test: bool = True,
                  enlarge: float = BOX_ENLARGE) -> np.ndarray:
        """float32 [77, 3] keypoints of the person in *bbox_cxcywh* (frame pixels)."""
        cx, cy, s = crop_square(bbox_cxcywh, enlarge)
        image = preprocess(frame_bgr, cx, cy, s)
        if not flip_test:
            return decode(self.heatmaps(image[None])[0], cx, cy, s)
        both = self.heatmaps(np.stack([image, image[:, :, ::-1]]))
        return decode((both[0] + flip_heatmaps(both[1])) * 0.5, cx, cy, s)


@dataclass
class _Crop:
    """One detection's crop: the item it belongs to, the square it was cut from and, until stacked, its input."""

    index: int                       # position of its (frame, detections) item in the batch
    det: PersonDetection
    frame_shape: tuple[int, ...]     # (height, width, channels) of the frame, for the mask gate
    image: np.ndarray | None         # float32 [3, 256, 192] model input; None once stacked into the call inputs
    cx: float                        # crop square centre and side, frame pixels (crop_square)
    cy: float
    s: float


@dataclass
class _Prepared:
    """A batch ready for the model: its crops, and the stacked input of each model call."""

    n_items: int
    jobs: list[_Crop]
    inputs: list[np.ndarray] = field(default_factory=list)   # per call [crops (x2 with flips), 3, 256, 192]


class Soma77WeightsMissing(RuntimeError):
    """The GEM-X weights are not on this machine, or their licences have not been accepted."""


@register_estimator
class Soma77Estimator:
    """SOMA-77 as a pose estimator of the detection loop: batched, with the options the spike validated.

    The options (``options()``, recorded in ``detection_runs.config_json``): the flip test, the crop enlargement,
    the sub-cell refinement, decoding at cell centres, the mask gate, which multiplies a person's heatmaps by
    the person's mask (``PersonDetection.mask``) when the box source provides one, and the precision the model ran
    at. *batch_crops* counts the crops of one model call including the flipped copies (16 is the measured 12 ms per
    crop at FP32).

    *precision* ``"fp16"`` runs an FP16 copy of the model (``model_weights.soma77_fp16_path``), about twice as fast
    on the GPU; it falls back to ``"fp32"`` when the copy cannot be made or the GPU is not used, and ``options()``
    records the precision that ran.
    """

    name = "soma77-vitpose-h"
    version = "gem-x onnx"
    input_size = (INPUT_H, INPUT_W)

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str | None = None,
        *,
        flip_test: bool = True,
        enlarge: float = BOX_ENLARGE,
        refine: str = "parabolic",
        mask_gate: bool = True,
        mask_gate_floor: float = 0.0,
        batch_crops: int = 16,
        candidates: CandidateOptions | None = None,
        onnx: Soma77Onnx | None = None,
        precision: str = "fp16",
    ) -> None:
        if precision not in ("fp16", "fp32"):
            raise ValueError(f"unknown precision {precision!r}")
        self.candidates = candidates
        self.flip_test, self.enlarge, self.refine = flip_test, enlarge, refine
        self.mask_gate, self.mask_gate_floor, self.batch_crops = mask_gate, mask_gate_floor, batch_crops
        if onnx is None:
            from posetrak.detection.model_weights import soma77_fp16_path, soma77_model_path

            path = Path(model_path) if model_path else soma77_model_path()
            if path is None:
                raise Soma77WeightsMissing("The SOMA-77 weights are not downloaded or their licences not accepted.")
            providers = ("CPUExecutionProvider",) if device == "cpu" else None
            fp16 = soma77_fp16_path(path) if precision == "fp16" and device != "cpu" else None
            try:
                onnx = Soma77Onnx(fp16, providers) if fp16 else None
            except Exception:  # noqa: BLE001 - a copy ONNX Runtime refuses leaves the FP32 model usable
                logging.getLogger(__name__).warning("The FP16 SOMA-77 model %s did not load; running FP32", fp16,
                                                    exc_info=True)
                onnx = fp16 = None
            if onnx is not None and "CUDAExecutionProvider" not in onnx.session.get_providers():
                onnx = fp16 = None                               # FP16 is slow on the CPU
            if onnx is None:
                onnx = Soma77Onnx(path, providers)
            self.precision = "fp16" if fp16 else "fp32"
            self._model_file = (fp16 or path).name
        else:
            self.precision = precision
            self._model_file = "injected"
        if self.precision == "fp16":
            self.version = "gem-x onnx fp16"
        session = getattr(onnx, "session", None)
        self.device = "cuda" if session is not None and "CUDAExecutionProvider" in session.get_providers() else "cpu"
        self._onnx = onnx

    def estimate(self, frame: np.ndarray, detections: list[PersonDetection]) -> list[PoseResult]:
        return self.estimate_batch([(frame, detections)])[0]

    def estimate_batch(self, items: Sequence[tuple[np.ndarray, list[PersonDetection]]]) -> list[list[PoseResult]]:
        prepared = self.prepare_batch(items)
        return self.finish_batch(prepared, self.infer_batch(prepared))

    # The three steps of estimate_batch, which the detection loop runs on separate threads: the CPU work of one
    # batch (prepare_batch, finish_batch) overlaps the model call of another (infer_batch).

    def prepare_batch(self, items: Sequence[tuple[np.ndarray, list[PersonDetection]]]) -> _Prepared:
        """The model inputs of every detection of every ``(frame, detections)`` item (CPU)."""
        jobs = []
        for index, (frame, detections) in enumerate(items):
            for det in detections:
                cx, cy, s = crop_square(det.bbox, self.enlarge)
                with st.stage("crop_preprocess"):
                    image = preprocess(frame, cx, cy, s)
                jobs.append(_Crop(index, det, frame.shape, image, cx, cy, s))
        per_call = max(1, self.batch_crops // (2 if self.flip_test else 1))
        with st.stage("crop_preprocess"):
            inputs = [np.stack([x for job in jobs[lo:lo + per_call]
                                for x in ((job.image, job.image[:, :, ::-1]) if self.flip_test else (job.image,))])
                      for lo in range(0, len(jobs), per_call)]
        for job in jobs:
            job.image = None                        # the stacked inputs hold the crops now
        return _Prepared(len(items), jobs, inputs)

    def infer_batch(self, prepared: _Prepared) -> list[np.ndarray]:
        """The heatmaps of every model call of *prepared* (GPU): [crops of the call (x2 with flips), 77, 64, 48]."""
        out = []
        for batch in prepared.inputs:
            with st.stage("inference"):
                out.append(self._onnx.heatmaps(batch))
        return out

    def finish_batch(self, prepared: _Prepared, maps: list[np.ndarray]) -> list[list[PoseResult]]:
        """The poses of the items of *prepared* from the heatmaps of its model calls (CPU)."""
        results: list[list[PoseResult]] = [[] for _ in range(prepared.n_items)]
        per_call = max(1, self.batch_crops // (2 if self.flip_test else 1))
        for n, job in enumerate(prepared.jobs):
            call, i = divmod(n, per_call)
            cx, cy, s, det = job.cx, job.cy, job.s, job.det
            with st.stage("heatmap_decode"):
                call_maps = maps[call]
                heat = (call_maps[2 * i] + flip_heatmaps(call_maps[2 * i + 1])) * 0.5 if self.flip_test else call_maps[i]
            found = None
            if self.candidates is not None:
                # The maxima come from the heatmap before the mask gate: the gate would remove exactly the
                # off-person alternatives the tracker may need to choose among.
                with st.stage("candidates"):
                    found = extract_candidates(heat, self.candidates, lambda fx, fy: cells_to_frame(fx, fy, cx, cy, s))
            if self.mask_gate and det.mask is not None:
                with st.stage("mask_gate"):
                    cells = mask_cells(det.mask, job.frame_shape[1], job.frame_shape[0], cx, cy, s)
                    heat = gate_heatmaps(heat, cells, self.mask_gate_floor)
            with st.stage("heatmap_decode"):
                kp = decode(heat, cx, cy, s, self.refine)
            results[job.index].append(PoseResult(det.track_id, kp, noise_scale=0.75 * s / INPUT_W, candidates=found))
        return results

    def options(self) -> dict:
        return {
            "model": self.name, "model_file": self._model_file, "flip_test": self.flip_test,
            "box_enlarge": self.enlarge, "refine": self.refine, "decoding": "cell-centre",
            "mask_gate": self.mask_gate, "mask_gate_floor": self.mask_gate_floor, "batch_crops": self.batch_crops,
            "precision": self.precision,
        }
