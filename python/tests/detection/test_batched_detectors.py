# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Batched copies of the batch-1 detectors: the graph cut, the suppression against ONNX Runtime's, the box source."""

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper

from posetrak.detection import batched_detectors as bd
from posetrak.detection.box_sources import FrameWork, YoloxBoxSource

ANCHORS, CLASSES, IOU, SCORE, KEEP = 12, 2, 0.5, 0.1, 5


def _detector(path):
    """An mmdeploy-like detector: input [1, 1, 1, ANCHORS * 6] holds per anchor x1, y1, x2, y2 and two class logits.

    The boxes and scores come out of Reshapes whose target has the batch size 1; the tail is a pre-selection
    TopK, NonMaxSuppression and the Less of the final keep count. The outputs are the suppression's indices and the
    pre-selection's order (the suppression's box index is a position in it).
    """
    i64 = lambda name, *v: numpy_helper.from_array(np.array(v, np.int64), name)   # noqa: E731
    nodes = [
        helper.make_node("Reshape", ["input", "shape"], ["anchors"]),
        helper.make_node("Slice", ["anchors", "s0", "s4", "ax2"], ["boxes"]),
        helper.make_node("Slice", ["anchors", "s4", "s6", "ax2"], ["logits"]),
        helper.make_node("Sigmoid", ["logits"], ["scores"]),
        helper.make_node("ReduceMax", ["scores"], ["best"], axes=[-1], keepdims=0),
        helper.make_node("Squeeze", ["best"], ["best1"], axes=[0]),
        helper.make_node("TopK", ["best1", "k"], ["top", "order"], axis=0),
        helper.make_node("Gather", ["boxes", "order"], ["sel_boxes"], axis=1),
        helper.make_node("Gather", ["scores", "order"], ["sel_scores"], axis=1),
        helper.make_node("Transpose", ["sel_scores"], ["sel_scores_t"], perm=[0, 2, 1]),
        helper.make_node("NonMaxSuppression", ["sel_boxes", "sel_scores_t", "max_out", "iou", "score"], ["picked"]),
        helper.make_node("Shape", ["picked"], ["n"]),
        helper.make_node("Less", ["keep", "n"], ["fewer"]),
    ]
    inits = [i64("shape", 1, -1, 6), i64("s0", 0), i64("s4", 4), i64("s6", 6), i64("ax2", 2),
             i64("k", ANCHORS), i64("max_out", 200), i64("keep", KEEP),
             numpy_helper.from_array(np.array([IOU], np.float32), "iou"),
             numpy_helper.from_array(np.array([SCORE], np.float32), "score")]
    graph = helper.make_graph(nodes, "det", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 1, ANCHORS * 6])],
                              [helper.make_tensor_value_info("picked", TensorProto.INT64, [None, 3]),
                               helper.make_tensor_value_info("order", TensorProto.INT64, [ANCHORS]),
                               helper.make_tensor_value_info("fewer", TensorProto.BOOL, None)], inits)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7), str(path))
    return path


def _images(seed, n):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 50, (n, ANCHORS, 2))
    wh = rng.uniform(5, 30, (n, ANCHORS, 2))
    return np.concatenate([xy, xy + wh, rng.normal(0, 2, (n, ANCHORS, CLASSES))], -1).astype(np.float32)


def test_batched_copy_runs_a_batch_and_suppresses_as_the_original_graph(tmp_path):
    source = _detector(tmp_path / "det.onnx")
    target = tmp_path / "out" / "det.batched.onnx"
    bd.make_batched_detector(source, target)
    original = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    batched = bd.BatchedDetector(target, ["CPUExecutionProvider"])
    images = _images(1, 6)
    # BatchedDetector takes HxWxC model inputs; the tiny graph's input is flat, so give it [1, N, 1] "images".
    found = batched([img.reshape(1, -1, 1) for img in images.reshape(6, -1)])
    for img, dets in zip(images, found):
        picked, order = original.run(["picked", "order"], {"input": img.reshape(1, 1, 1, -1)})
        boxes = img[:, :4]
        scores = 1 / (1 + np.exp(-img[:, 4:]))
        want = sorted(((scores[a, c], *boxes[a]) for _, c, a in ((b, c, order[i]) for b, c, i in picked)), reverse=True)[:KEEP]
        np.testing.assert_allclose(dets[:, [4, 0, 1, 2, 3]], np.array(want, np.float32).reshape(-1, 5), rtol=1e-6)
    # min_score drops the low detections and keeps the others as they are
    high = bd.BatchedDetector(target, ["CPUExecutionProvider"], min_score=0.6)([images[0].reshape(1, -1, 1)])[0]
    np.testing.assert_array_equal(high, found[0][found[0][:, 4] > 0.6])


def test_batched_detector_path_is_made_once_per_source_and_none_on_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("POSETRAK_MODEL_DIR", str(tmp_path / "models"))
    source = _detector(tmp_path / "det.onnx")
    first = bd.batched_detector_path(source)
    assert first is not None and first.parent == tmp_path / "models" / "batched"
    mtime = first.stat().st_mtime_ns
    assert bd.batched_detector_path(source) == first and first.stat().st_mtime_ns == mtime
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"not a model")
    assert bd.batched_detector_path(bad) is None


class _Tracker:
    def update(self, boxes):
        return [tuple(np.round(b, 3)) for b in boxes]


class _Model:
    def preprocess(self, image):
        return image, 2.0

    def inference(self, padded):
        return [padded]

    def postprocess(self, outputs, ratio):
        return outputs[:, :4] / ratio


def test_yolox_box_source_gives_the_same_boxes_batched_and_per_frame():
    class Det:
        name, version, _conf, _iou_thr, model = "yolox-x", "1", 0.3, 0.3, _Model()
        batched = None

        def new_tracker(self):
            return _Tracker()

    class BatchedDet(Det):
        def __init__(self):
            self.calls = 0

        def batched(self, images):
            self.calls += 1
            return list(images)

    frames = [np.array([[2.0 * i, 4.0, 8.0, 10.0, 0.9]], np.float32) for i in range(4)]
    cam = type("Cam", (), {"shot_video_id": "v"})()
    results = []
    for det in (Det(), BatchedDet()):
        source = YoloxBoxSource(det)
        source.start_camera(cam, 0, 4)
        works = [FrameWork(cam, i, f, source.prepare(cam, i, f)) for i, f in enumerate(frames)]
        results.append(source.detect(works))
    assert results[0] == results[1] and det.calls == 1
    assert YoloxBoxSource(BatchedDet()).options()["batched"] and not YoloxBoxSource(Det()).options()["batched"]


def test_hand_pass_takes_the_box_sources_choice_of_detector_unless_given():
    from posetrak.detection.hand_refinement import HandPass
    from posetrak.detection.pipeline import run_config

    class Est:
        input_size, candidates = (256, 192), None

        def options(self):
            return {}

    class Masks:
        name = "segmentation"

        def options(self):
            return {}

    yolox = YoloxBoxSource.__new__(YoloxBoxSource)
    yolox.name, yolox.conf, yolox._det = "yolox-x", 0.3, type("D", (), {"_iou_thr": 0.3, "batched": None})()
    assert run_config(Masks(), Est(), HandPass(), "thread", 6)["hand_pass_options"] == {"batched_detector": True}
    assert run_config(yolox, Est(), HandPass(), "thread", 6)["hand_pass_options"] == {"batched_detector": False}
    assert run_config(yolox, Est(), HandPass(batched_detector=True), "thread", 6)["hand_pass_options"] == {
        "batched_detector": True}
