#!/usr/bin/env python3
"""TensorRT 11.5 FP32 latency benchmark for the FER2013 MobileNetV3 ONNX model.

Intended to be run on a GPU environment (the recorded run used a Kaggle T4).
TensorRT 11 uses strongly typed networks; the old BuilderFlag.FP16/INT8 flags
were removed. This script therefore measures FP32 only.

This is a latency benchmark, not a full accuracy re-evaluation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import onnx
import torch
import tensorrt as trt


ROOT = Path(__file__).resolve().parent.parent
ONNX_PATH = ROOT / "results" / "best_model.onnx"
RESULTS_PATH = ROOT / "tensorrt" / "tensorrt_results.json"


def build_engine(onnx_path: Path):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # TensorRT 11 uses strongly typed / explicit-batch networks by default.
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    started = time.time()
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT ONNX parse failed: " + " | ".join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    profile = builder.create_optimization_profile()
    input_name = network.get_input(0).name
    shape = (1, 3, 96, 96)
    profile.set_shape(input_name, shape, shape, shape)
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    build_seconds = time.time() - started
    engine_bytes = bytes(serialized)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_bytes)
    if engine is None:
        raise RuntimeError("TensorRT engine deserialization failed")
    return engine, build_seconds, len(engine_bytes), input_name


def run_benchmark(engine, input_name: str):
    context = engine.create_execution_context()
    input_shape = (1, 3, 96, 96)
    context.set_input_shape(input_name, input_shape)
    output_name = "logits"
    output_shape = tuple(int(x) for x in context.get_tensor_shape(output_name))
    torch.manual_seed(1234)
    input_tensor = torch.randn(input_shape, device="cuda", dtype=torch.float32)
    output_tensor = torch.empty(output_shape, device="cuda", dtype=torch.float32)
    context.set_tensor_address(input_name, input_tensor.data_ptr())
    context.set_tensor_address(output_name, output_tensor.data_ptr())
    stream = torch.cuda.current_stream().cuda_stream

    for _ in range(20):
        context.execute_async_v3(stream)
    torch.cuda.synchronize()

    times = []
    for _ in range(100):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        context.execute_async_v3(stream)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times = torch.tensor(times, dtype=torch.float64)
    return {
        "output_shape": list(output_shape),
        "runs": 100,
        "mean_ms": float(times.mean()),
        "p50_ms": float(times.median()),
        "p95_ms": float(torch.quantile(times, 0.95)),
        "min_ms": float(times.min()),
        "max_ms": float(times.max()),
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    merged = ROOT / "tensorrt" / "_best_model_single.onnx"
    model = onnx.load(str(ONNX_PATH), load_external_data=True)
    onnx.save_model(model, str(merged), save_as_external_data=False)
    engine, build_seconds, engine_size, input_name = build_engine(merged)
    latency = run_benchmark(engine, input_name)
    result = {
        "hardware": torch.cuda.get_device_name(0),
        "precision": "FP32",
        "batch_size": 1,
        "input_shape": [1, 3, 96, 96],
        "engine_size_bytes": engine_size,
        "build_seconds": build_seconds,
        "latency_ms": latency,
        "torch": torch.__version__,
        "tensorrt": trt.__version__,
        "onnx": onnx.__version__,
        "note": (
            "TensorRT 11.5 strongly typed FP32 inference benchmark; "
            "accuracy is measured by the PyTorch/ONNX Runtime FER2013 run, "
            "not re-evaluated here. FP16 requires ONNX/ModelOpt conversion."
        ),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
