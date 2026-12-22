# TensorRT benchmark (Tesla T4, FP32)

This is the TensorRT FP32 benchmark for the FER2013 MobileNetV3-Small ONNX
model. The run used a Kaggle Tesla T4 and TensorRT 11.5.0.63.

## Result

| Backend | Precision | Batch | Mean latency | P95 |
|---|---|---:|---:|---:|
| TensorRT 11.5 | FP32 | 1 | **0.888 ms** | 0.906 ms |

The TensorRT engine took 35.7 s to build and was 8,189,908 bytes.
See `tensorrt_results.json` for the raw values and `bench_tensorrt.py` for the
benchmark script.

The recorded run used Kaggle GPU T4, Python 3.13, `torch 2.11.0+cu130`,
`onnx 1.23.2`, and `tensorrt 11.5.0.63`. To reproduce, run on a CUDA GPU image
with `pip install tensorrt` available, then `python tensorrt/bench_tensorrt.py`
from the repository root.

## Why FP32?

TensorRT 11.x removed the old weak-typing precision flags such as
`BuilderFlag.FP16`/`INT8`; networks are now strongly typed. FP16 would require
converting the ONNX graph to mixed precision with a tool such as NVIDIA
ModelOpt AutoCast (or equivalent ONNX type conversion) first. That conversion
I haven't run that conversion.

## Accuracy

This benchmark measures latency only. The accuracy figures in the repository
come from the PyTorch/ONNX Runtime FER2013 evaluation; accuracy was not
re-evaluated inside TensorRT. I would re-run the full test set through the
TensorRT engine if I wanted to use it for predictions.
