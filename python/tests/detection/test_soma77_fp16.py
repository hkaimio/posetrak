# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The FP16 copy of the SOMA-77 model: conversion, its file name keyed by the source, and the FP32 fallback."""

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper

from posetrak.detection import backends_soma77 as soma
from posetrak.detection import model_weights

ANGLES = np.linspace(0.0, 100.0, 8, dtype=np.float32)   # rotary-embedding-like angles, where FP16 steps are 0.06 rad


def _model(path):
    """A tiny graph with the model's sensitive parts: imgs [B, 8] (through a Slice with constant bounds, which ONNX
    Runtime must find in the graph) * sin(constant angles) + bias, layer-normalised."""
    graph = helper.make_graph(
        [helper.make_node("Slice", ["imgs", "starts", "ends", "axes"], ["sliced"]),
         helper.make_node("Sin", ["angles"], ["sin"]), helper.make_node("Mul", ["sliced", "sin"], ["scaled"]),
         helper.make_node("Add", ["scaled", "bias"], ["summed"]),
         helper.make_node("LayerNormalization", ["summed", "scale", "shift"], ["heatmaps"])],
        "tiny",
        [helper.make_tensor_value_info("imgs", TensorProto.FLOAT, ["B", 8])],
        [helper.make_tensor_value_info("heatmaps", TensorProto.FLOAT, ["B", 8])],
        [numpy_helper.from_array(ANGLES, "angles"), numpy_helper.from_array(np.full(8, 0.5, np.float32), "bias"),
         numpy_helper.from_array(np.full(8, 2.0, np.float32), "scale"),
         numpy_helper.from_array(np.full(8, 0.1, np.float32), "shift"),
         *(numpy_helper.from_array(np.array([v], np.int64), n) for n, v in (("starts", 0), ("ends", 8), ("axes", 1)))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    model = onnx.shape_inference.infer_shapes(model)   # the converter places its casts by value_info, as GEM-X has
    onnx.save(model, str(path))
    return path


def _run(path, x):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {"imgs": x})[0]


def test_conversion_keeps_float32_io_and_folds_the_sines_before_rounding(tmp_path):
    source = _model(tmp_path / "vitpose.onnx")
    target = tmp_path / "out" / "fp16.onnx"
    model_weights.convert_soma77_fp16(source, target)

    converted = onnx.load(str(target))
    assert not [n for n in converted.graph.node if n.op_type in ("Sin", "Cos")]
    assert converted.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert converted.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    types = {i.name: i.data_type for i in converted.graph.initializer}
    assert types["scale"] == types["shift"] == TensorProto.FLOAT and types["bias"] == TensorProto.FLOAT16
    assert {i.data_type for i in converted.graph.initializer} - {TensorProto.INT64} == {TensorProto.FLOAT16, TensorProto.FLOAT}
    assert "angles" not in {i.name for i in converted.graph.initializer}
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["fp16.onnx"]     # no temporary directory left

    x = np.ones((2, 8), np.float32)
    assert np.abs(_run(target, x) - _run(source, x)).max() < 1e-2


def test_fp16_path_is_keyed_by_the_source_and_made_once(tmp_path, monkeypatch):
    monkeypatch.setenv(model_weights.MODEL_DIR_ENV, str(tmp_path / "models"))
    source = _model(tmp_path / "vitpose.onnx")
    calls = []
    real = model_weights.convert_soma77_fp16
    monkeypatch.setattr(model_weights, "convert_soma77_fp16", lambda s, t: (calls.append(t), real(s, t)))

    first = model_weights.soma77_fp16_path(source)
    assert first == model_weights.soma77_fp16_path(source)
    assert len(calls) == 1 and first.parent == tmp_path / "models" / "gem-x" / "onnx"

    (tmp_path / "vitpose.onnx.data").write_bytes(b"other weights")      # a changed source gets its own copy
    assert model_weights.soma77_fp16_path(source) != first


def test_fp16_path_is_none_when_the_conversion_fails(tmp_path, monkeypatch):
    monkeypatch.setenv(model_weights.MODEL_DIR_ENV, str(tmp_path / "models"))

    def fail(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(model_weights, "convert_soma77_fp16", fail)
    assert model_weights.soma77_fp16_path(_model(tmp_path / "vitpose.onnx")) is None


def test_estimator_runs_fp32_on_the_cpu_and_records_it(tmp_path, monkeypatch):
    monkeypatch.setattr(model_weights, "soma77_fp16_path", lambda source: pytest.fail("no FP16 copy on the CPU"))
    estimator = soma.Soma77Estimator(model_path=_model(tmp_path / "vitpose.onnx"), device="cpu")
    assert estimator.precision == "fp32" and estimator.options()["precision"] == "fp32"
    assert estimator.version == "gem-x onnx"


@pytest.mark.parametrize("copy", ["none", "loads", "broken"])
def test_estimator_falls_back_to_fp32_without_a_usable_copy_or_a_gpu(tmp_path, monkeypatch, copy):
    """No FP16 copy, one ONNX Runtime refuses, or one whose session did not get the GPU: the FP32 model runs, and
    the options say so."""
    source = _model(tmp_path / "vitpose.onnx")
    fp16 = {"none": None, "loads": _model(tmp_path / "copy.onnx"), "broken": tmp_path / "broken.onnx"}[copy]
    (tmp_path / "broken.onnx").write_bytes(b"not a model")
    monkeypatch.setattr(model_weights, "soma77_fp16_path", lambda path: fp16)
    real = soma.Soma77Onnx
    monkeypatch.setattr(soma, "Soma77Onnx", lambda path, providers=None: real(path, ("CPUExecutionProvider",)))
    estimator = soma.Soma77Estimator(model_path=source)
    assert estimator.options()["precision"] == "fp32"
    assert estimator.options()["model_file"] == "vitpose.onnx"


def test_estimator_rejects_an_unknown_precision():
    with pytest.raises(ValueError, match="precision"):
        soma.Soma77Estimator(onnx=object(), precision="int8")
