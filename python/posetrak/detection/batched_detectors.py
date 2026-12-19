# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""batched_detectors.py — run the rtmlib box detectors (YOLOX, the RTMDet hand detector) on many images per call.

The detector graphs rtmlib downloads (mmdeploy exports) take one image per call: the batch size 1 is written into
their Reshape targets, and the box suppression is inside the graph. In the detection loop the GPU is kept busy by
the pose model's large calls, and each small batch-1 call waits behind them: beside the SOMA-77 model a batch-1
call took about 8 times as long as alone, so one call per image (YOLOX) or per hand crop (the hand detector) bound
the whole loop. One call for all images of a batch waits once.

:func:`batched_detector_path` makes a batched copy of a downloaded detector on the user's machine, the same way the
FP16 SOMA-77 model is made (``model_weights.soma77_fp16_path``): the copy is derived from the file the user
downloaded and is never shipped. The copy is the original graph up to the decoded boxes and scores of every anchor,
before the suppression, with a free batch axis; :class:`BatchedDetector` runs it and applies the suppression of the
original graph (its thresholds are read from the graph and stored in the copy) per image in numpy. The boxes equal
the batch-1 graph's to a fraction of a pixel; a different convolution algorithm for another batch size explains
the difference.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

_log = logging.getLogger(__name__)

#: Keys of the suppression parameters stored in the batched copy's metadata.
_PARAMS = ("iou_threshold", "score_threshold", "max_per_class", "keep_top_k")


def batched_detector_path(source: Path) -> Path | None:
    """The batched copy of the detector *source*, made from it on first use; None when it cannot be made.

    The copy is written to ``<model dir>/batched`` under a name keyed by the SHA-256 of *source*, so a changed
    source gets a new copy. A failure (no ``onnx`` package, no disk space, a graph of another layout) is logged
    and returns None; the caller then runs the original graph one image at a time.

    Args:
        source: The downloaded ONNX detector (as rtmlib keeps it).

    Returns:
        The batched ONNX file, or None.
    """
    from posetrak.detection.model_weights import _source_hash, model_dir

    try:
        target = model_dir() / "batched" / f"{source.stem}.batched-{_source_hash(source)[:16]}.onnx"
        if not target.is_file():
            make_batched_detector(source, target)
        return target
    except Exception:  # noqa: BLE001 - any failure leaves the batch-1 graph usable
        _log.warning("No batched copy of %s could be made; running it one image per call", source, exc_info=True)
        return None


def make_batched_detector(source: Path, target: Path) -> None:
    """Write to *target* a copy of the detector *source* that takes a batch and stops before its suppression.

    *source* is an mmdeploy export whose graph ends in ``TopK`` (pre-selection), ``NonMaxSuppression`` and a final
    ``TopK`` (keep the best). The copy keeps the nodes that compute the two tensors the pre-selection gathers from,
    the boxes ``[batch, anchors, 4]`` (x1, y1, x2, y2 in model input pixels) and the scores ``[batch, anchors,
    classes]``, and makes them its outputs. Reshape targets whose first element is the batch size 1 get 0 (copy
    the input's batch). The suppression's thresholds and the final keep count are stored in the copy's metadata.
    Written beside *target* and moved into place, so *target* exists only when complete.

    Args:
        source: The ONNX detector.
        target: The batched ONNX file to write.

    Raises:
        ValueError: The graph does not have the layout described.
    """
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(source))
    graph = model.graph
    consts = {i.name: i for i in graph.initializer}
    const_nodes = {n.output[0]: n for n in graph.node if n.op_type == "Constant"}

    def value(name):
        if name in consts:
            return numpy_helper.to_array(consts[name])
        if name in const_nodes:
            return numpy_helper.to_array(const_nodes[name].attribute[0].t)
        raise ValueError(f"{name} is not a constant")

    producer = {out: n for n in graph.node for out in n.output}
    nms = [n for n in graph.node if n.op_type == "NonMaxSuppression"]
    if len(nms) != 1:
        raise ValueError(f"expected one NonMaxSuppression, found {len(nms)}")
    nms = nms[0]
    box_gather = producer[nms.input[0]]
    score_gather = producer[producer[nms.input[1]].input[0]]
    if box_gather.op_type != "Gather" or score_gather.op_type != "Gather":
        raise ValueError("the suppression's inputs are not gathered from the anchors")
    boxes, scores = box_gather.input[0], score_gather.input[0]
    # The final TopK keeps min(keep_top_k, found): its k is Where(Less(keep_top_k, n), keep_top_k, n).
    less = [n for n in graph.node if n.op_type == "Less"]
    if len(less) != 1:
        raise ValueError("no final keep count")
    params = {
        "max_per_class": int(value(nms.input[2]).ravel()[0]),
        "iou_threshold": float(value(nms.input[3]).ravel()[0]),
        "score_threshold": float(value(nms.input[4]).ravel()[0]),
        "keep_top_k": int(value(less[0].input[0]).ravel()[0]),
    }

    needed, kept = {boxes, scores}, []
    for node in reversed(graph.node):
        if any(out in needed for out in node.output):
            kept.append(node)
            needed.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(kept))
    for init in [i for i in graph.initializer if i.name not in needed]:
        graph.initializer.remove(init)
    del graph.value_info[:]
    del graph.output[:]
    graph.output.extend([
        helper.make_tensor_value_info(boxes, onnx.TensorProto.FLOAT, ["batch", "anchors", 4]),
        helper.make_tensor_value_info(scores, onnx.TensorProto.FLOAT, ["batch", "anchors", "classes"]),
    ])
    graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    for node in graph.node:
        if node.op_type != "Reshape":
            continue
        shape = value(node.input[1])
        if shape.ndim == 1 and shape.size > 1 and shape[0] == 1:
            shape = shape.copy()
            shape[0] = 0
            tensor = numpy_helper.from_array(shape, node.input[1])
            if node.input[1] in consts:
                consts[node.input[1]].CopyFrom(tensor)
            else:
                const_nodes[node.input[1]].attribute[0].t.CopyFrom(tensor)
    for key in _PARAMS:
        entry = model.metadata_props.add()
        entry.key, entry.value = f"posetrak_{key}", str(params[key])
    onnx.checker.check_model(model)
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_name(f".tmp-{os.getpid()}-{target.name}")
    try:
        onnx.save(model, str(scratch))
        os.replace(scratch, target)
    finally:
        scratch.unlink(missing_ok=True)


def suppress(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float, score_threshold: float,
             max_per_class: int, keep_top_k: int) -> np.ndarray:
    """The detections of one image as the original graph's suppression keeps them.

    Per class, greedy suppression in order of falling score (ONNX ``NonMaxSuppression``: a box is kept if its score
    is above *score_threshold* and its IoU with every kept box of the class is at most *iou_threshold*, up to
    *max_per_class*), then the *keep_top_k* best of all classes, best first.

    Args:
        boxes: ``[anchors, 4]`` x1, y1, x2, y2.
        scores: ``[anchors, classes]``.
        iou_threshold: IoU above which the lower-scored box is dropped.
        score_threshold: Scores at or below it are dropped.
        max_per_class: Boxes kept per class at most.
        keep_top_k: Detections kept at most.

    Returns:
        ``float32[n, 5]``: x1, y1, x2, y2, score.
    """
    kept = []
    for cls in range(scores.shape[1]):
        s = scores[:, cls]
        idx = np.flatnonzero(s > score_threshold)
        if not idx.size:
            continue
        idx = idx[np.argsort(-s[idx], kind="stable")]
        b = boxes[idx].astype(np.float64)
        x1, x2 = np.minimum(b[:, 0], b[:, 2]), np.maximum(b[:, 0], b[:, 2])
        y1, y2 = np.minimum(b[:, 1], b[:, 3]), np.maximum(b[:, 1], b[:, 3])
        area = (x2 - x1) * (y2 - y1)
        alive = np.ones(len(idx), dtype=bool)
        n_kept = 0
        for i in range(len(idx)):
            if not alive[i]:
                continue
            kept.append((idx[i], cls))
            n_kept += 1
            if n_kept == max_per_class:
                break
            rest = slice(i + 1, None)
            inter = (np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
                     * np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None))
            union = area[i] + area[rest] - inter
            iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            alive[rest] &= ~(iou > iou_threshold)
    if not kept:
        return np.zeros((0, 5), dtype=np.float32)
    dets = np.array([[*boxes[a], scores[a, c]] for a, c in kept], dtype=np.float32)
    return dets[np.argsort(-dets[:, 4], kind="stable")[:keep_top_k]]


class BatchedDetector:
    """A batched detector copy (:func:`make_batched_detector`) in an ONNX Runtime session.

    Args:
        path: The batched ONNX file.
        providers: The session's execution providers, as ``InferenceSession`` takes them.
        min_score: Detections at or below it are dropped before the suppression, for speed. Within a class a box
            is suppressed only by boxes of higher score, so this leaves the detections above *min_score* as the
            full suppression keeps them (unless more than ``keep_top_k`` of them were found).
    """

    def __init__(self, path: Path, providers, min_score: float = 0.0) -> None:
        import onnxruntime as ort

        self._session = ort.InferenceSession(str(path), providers=providers)
        meta = self._session.get_modelmeta().custom_metadata_map
        self._params = {key: (int if key in ("max_per_class", "keep_top_k") else float)(meta[f"posetrak_{key}"])
                        for key in _PARAMS}
        self._params["score_threshold"] = max(self._params["score_threshold"], min_score)
        self._input = self._session.get_inputs()[0].name

    def __call__(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """The detections of each preprocessed image, ``float32[n, 5]`` (x1, y1, x2, y2 in model input pixels, score).

        Args:
            images: ``HxWx3`` model inputs (the rtmlib model's ``preprocess`` output), all of the same size.

        Returns:
            One array per image.
        """
        if not images:
            return []
        batch = np.stack([np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32) for img in images])
        boxes, scores = self._session.run(None, {self._input: batch})
        return [suppress(b, s, **self._params) for b, s in zip(boxes, scores)]


def batched_session_for(model, min_score: float) -> BatchedDetector | None:
    """A :class:`BatchedDetector` for the rtmlib detector *model*, on the same execution providers; None if unavailable.

    Args:
        model: An rtmlib ``YOLOX`` or ``RTMDet`` with an ONNX Runtime session.
        min_score: See :class:`BatchedDetector`.

    Returns:
        The batched detector, or None when no copy can be made or loaded (the caller runs *model* per image).
    """
    source = Path(getattr(model, "onnx_model", "") or "")
    session = getattr(model, "session", None)
    if not source.is_file() or session is None or not hasattr(session, "get_providers"):
        return None
    path = batched_detector_path(source)
    if path is None:
        return None
    try:
        options = session.get_provider_options()
        providers = [(name, {"device_id": options[name]["device_id"]}) if "device_id" in options.get(name, {})
                     else name for name in session.get_providers()]
        return BatchedDetector(path, providers, min_score)
    except Exception:  # noqa: BLE001 - the batch-1 graph still works
        _log.warning("The batched copy %s could not be loaded; running %s one image per call", path, source,
                     exc_info=True)
        return None
