# Face detection + facial-expression recognition (FER2013, ONNX/CPU/TensorRT)

After joining the Taurus vision group of the RoboMaster team at South China
Agricultural University, I spent much of my free time learning computer vision
and built this Face Detection + Facial-Expression Recognition project on my own.

I trained a small FER2013 facial-expression classifier. I first tried a CNN
from scratch, then an ImageNet-pretrained MobileNetV3-Small, and paired the
better model with OpenCV's pre-trained YuNet face detector. The classifier is
exported to ONNX and benchmarked with ONNX Runtime on CPU and TensorRT on a T4.
The code, ONNX weights and metrics are in this repository.

## Demo

Input image: NASA astronaut Robert Franklyn Overmyer, a public-domain NASA
photograph (`PD-USGov-NASA`). YuNet detects the face with score 0.921; the
classifier outputs `happy 0.911`.

![face detection + expression demo](demo/overmyer_prediction.jpg)

The demo image is only a pipeline check; the metrics below come from FER2013.
See [`ATTRIBUTION.md`](ATTRIBUTION.md).

## Results

Dataset: `deadskull7/fer2013` on Kaggle (official Training / PublicTest /
PrivateTest splits: 28,709 / 3,589 / 3,589 images). Images are 48×48
grayscale, 7 classes. The training set is imbalanced (e.g. only 436 “disgust”
images in Training), so I used class-weighted cross-entropy. Both models were
trained for 20 epochs with random horizontal flip + 10° rotation, AdamW, and
checkpoint selection on PublicTest accuracy; the numbers below are from the
held-out PrivateTest split.

| Model | Params | Input | Val acc | Test acc | Test macro-F1 |
|---|---:|---|---:|---:|---:|
| SmallCNN (from scratch) | 1.47M | 48×48 gray | 49.1% | 50.3% | 0.451 |
| MobileNetV3-Small (ImageNet-pretrained) | 1.53M | 96×96 RGB | 58.2% | **60.1%** | **0.591** |

The initial 8-epoch MobileNetV3-Small run reached 54.3% test accuracy; extending
it to 20 epochs raised it to 60.1%. The final run is `v2`; the earlier
measurement is in [`results/v1_metrics.json`](results/v1_metrics.json).

PrivateTest results for MobileNetV3-Small:

- best: `happy` F1 0.798, `surprise` F1 0.736
- worst: `fear` F1 0.432, `sad` F1 0.457
- `disgust` recall 0.745, but only 55 test examples
- full per-class numbers are in
  [`results/metrics.json`](results/metrics.json); the confusion matrix is below.

![MobileNetV3-Small confusion matrix](results/confusion_mobilenet.png)

### ONNX / CPU / TensorRT benchmark

I exported the classifier with `torch.onnx.export` (opset 17) and benchmarked
ONNX Runtime 1.32, batch size 1, on a Kaggle CPU (Intel Xeon @ 2.00 GHz). ONNX
Runtime and PyTorch predictions matched on the whole test set.

| Artifact | Size | Accuracy | CPU mean / P95 |
|---|---:|---:|---:|
| FP32 ONNX (`best_model.onnx` + external weights) | 6.4 MB | 60.07% | **0.81 / 0.92 ms** |
| Dynamic INT8 | 1.78 MB | 17.44% | 8.09 ms |

I also tried dynamic INT8 quantization. Accuracy dropped to 17.4% and inference
was slower, so I kept the FP32 model. I'd like to try static QDQ quantization
next.

TensorRT 11.5.0.63 (FP32) on a Tesla T4 measured **0.888 ms mean / 0.906 ms
P95** at batch 1 (engine 8.2 MB, 35.7 s build). TensorRT 11 uses strongly typed
networks; FP16 would need a separate ONNX conversion or precision annotations,
which I haven't done. See [`tensorrt/README.md`](tensorrt/README.md) for the
benchmark setup.

## Implementation

- Uses the official FER2013 split. PublicTest is used for model selection; the
  final numbers are from PrivateTest.
- Compares a small CNN with ImageNet-pretrained MobileNetV3-Small using the same
  training data and class-weighted loss.
- Saves per-class precision/recall, confusion matrices, sample predictions and
  run metadata.
- Exports an ONNX model, checks its predictions against PyTorch, and benchmarks
  inference on CPU and T4.

## Project layout

```text
.
├── README.md
├── ATTRIBUTION.md
├── requirements.txt
├── src/
│   ├── train_fer2013.py        # FER2013 training, evaluation, ONNX export/benchmark
│   └── infer_emotion.py        # face detection -> expression classification demo
├── kaggle/
│   ├── fer2013_face_emotion.ipynb
│   └── build_notebook.py
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── README.md
├── results/
│   ├── best_model.onnx + best_model.onnx.data
│   ├── labels.json / model_config.json / metrics.json
│   ├── v1_metrics.json
│   ├── confusion_mobilenet.png / confusion_cnn.png
│   └── sample_predictions.png
├── tensorrt/
│   ├── bench_tensorrt.py / tensorrt_results.json
│   └── README.md
├── demo/
│   └── overmyer_portrait.jpg / overmyer_prediction.jpg
└── data_docs/DATA_SOURCES.md
```

The FER2013 CSV isn't included. Training used the public Kaggle dataset
`deadskull7/fer2013`. The ONNX model references an external weights file, so
keep `best_model.onnx` and `best_model.onnx.data` together.

## Reproduce

```bash
python -m pip install -r requirements.txt

# Local image demo (classifier + pre-trained YuNet)
python src/infer_emotion.py \
  --image demo/overmyer_portrait.jpg \
  --output demo/overmyer_prediction.jpg
```

For training, attach `deadskull7/fer2013` in a Kaggle notebook and run
`src/train_fer2013.py` (the `kaggle/` directory contains a notebook version of
the training script). Set `FER_OUTPUT_DIR` to change the output directory.

## Caveats

- FER2013 labels are noisy, and this is a small experiment rather than a product
  for reading emotions.
- YuNet is the upstream pre-trained detector; I didn't train or fine-tune it.
- TensorRT numbers measure latency only. I didn't re-run accuracy inside
  TensorRT or test on mobile hardware.
- Training and evaluation use public FER2013 data only; no Taurus team data,
  labels or weights are included.

## Data and credits

See [`ATTRIBUTION.md`](ATTRIBUTION.md) for dataset, model and demo image
credits.

Author: Haochen Sun (GitHub: [SUNHC-SCAU](https://github.com/SUNHC-SCAU)).
