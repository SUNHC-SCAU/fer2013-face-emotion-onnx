#!/usr/bin/env python3
"""Train and evaluate lightweight FER2013 facial-expression classifiers.

Run inside a Kaggle notebook with the dataset `deadskull7/fer2013` attached.
The model is trained on the official Training split, checkpoint-selected on
PublicTest, and evaluated on PrivateTest. Outputs are written to
/kaggle/working/fer_emotion.
"""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


SEED = 42
NUM_CLASSES = 7
LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
OUT = Path(os.environ.get("FER_OUTPUT_DIR", "/kaggle/working/fer_emotion"))
OUT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE, "torch:", torch.__version__, flush=True)
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0), flush=True)
    print("cuda capability:", torch.cuda.get_device_capability(0), flush=True)


def ensure_module(module_name: str) -> None:
    """Best-effort install for optional export/benchmark dependencies."""
    try:
        __import__(module_name)
    except ModuleNotFoundError:
        print(f"installing missing package: {module_name}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", module_name]
        )
        __import__(module_name)


def find_fer2013_csv() -> Path:
    roots = [Path("/kaggle/input"), Path("/content"), Path(".")]
    for root in roots:
        if not root.exists():
            continue
        hits = list(root.rglob("fer2013.csv"))
        if hits:
            return hits[0]
    raise FileNotFoundError("fer2013.csv not found; attach deadskull7/fer2013")


class FERDataset(Dataset):
    def __init__(self, images, labels, transform, rgb=False):
        self.images = images
        self.labels = labels
        self.transform = transform
        self.rgb = rgb

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index]).convert("RGB" if self.rgb else "L")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])


class SmallCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.10),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.20),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.30),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.40),
            nn.Linear(256, num_classes),
        )

    def forward(self, input_tensor):
        return self.classifier(self.features(input_tensor))


def build_mobilenet():
    """Returns (model, error_string). Torchvision pretrained weights need internet."""
    try:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)
        return model, None
    except Exception as exc:  # noqa: BLE001
        return None, repr(exc)


def make_transforms(rgb: bool):
    if rgb:
        image_size = (96, 96)
        train_transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
                ),
            ]
        )
        eval_transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
                ),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )
        eval_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )
    return train_transform, eval_transform


def make_loaders(images, labels, splits, rgb: bool):
    train_transform, eval_transform = make_transforms(rgb)
    train_dataset = FERDataset(
        images[splits["Training"]], labels[splits["Training"]], train_transform, rgb
    )
    val_dataset = FERDataset(
        images[splits["PublicTest"]], labels[splits["PublicTest"]], eval_transform, rgb
    )
    test_dataset = FERDataset(
        images[splits["PrivateTest"]], labels[splits["PrivateTest"]], eval_transform, rgb
    )
    common = {
        "batch_size": 128,
        "num_workers": 2,
        "pin_memory": torch.cuda.is_available(),
    }
    return (
        DataLoader(train_dataset, shuffle=True, **common),
        DataLoader(val_dataset, shuffle=False, **common),
        DataLoader(test_dataset, shuffle=False, **common),
    )


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    y_true_parts = []
    y_pred_parts = []
    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * labels.size(0)
        y_true_parts.append(labels.detach().cpu().numpy())
        y_pred_parts.append(logits.argmax(dim=1).detach().cpu().numpy())
    y_true = np.concatenate(y_true_parts)
    y_pred = np.concatenate(y_pred_parts)
    metrics = {
        "loss": total_loss / len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    return metrics, y_true, y_pred


def make_report(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(NUM_CLASSES))
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        ),
    }


def save_confusion_matrix(y_true, y_pred, path, title):
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
        xticklabels=LABELS,
        yticklabels=LABELS,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    threshold = matrix.max() / 2.0 if matrix.max() else 0.0
    for row in range(NUM_CLASSES):
        for col in range(NUM_CLASSES):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_samples(images, labels, y_pred, path):
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(labels), size=min(12, len(labels)), replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(9, 7))
    for axis, index in zip(axes.ravel(), indices):
        axis.imshow(images[index], cmap="gray")
        axis.set_title(
            f"true: {LABELS[int(labels[index])]}\\npred: {LABELS[int(y_pred[index])]}",
            fontsize=8,
        )
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def train_model(name, model, train_loader, val_loader, test_loader, epochs, lr):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    best_val_accuracy = -1.0
    best_state = None
    history = []
    for epoch in range(1, epochs + 1):
        started = time.time()
        train_metrics, _, _ = run_epoch(model, train_loader, criterion, optimizer)
        val_metrics, _, _ = run_epoch(model, val_loader, criterion)
        scheduler.step(val_metrics["accuracy"])
        record = {
            "epoch": epoch,
            "seconds": time.time() - started,
            "train": train_metrics,
            "val": val_metrics,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        print(
            f"[{name}] epoch {epoch}/{epochs} "
            f"train_acc={train_metrics['accuracy']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"lr={record['lr']:.2e} "
            f"sec={record['seconds']:.1f}",
            flush=True,
        )
    if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError(f"{name}: no checkpoint saved")
    model.load_state_dict(best_state)
    val_metrics, _, _ = run_epoch(model, val_loader, criterion)
    test_metrics, test_y, test_pred = run_epoch(model, test_loader, criterion)
    torch.save(best_state, OUT / f"{name}.pt")
    return model, history, val_metrics, test_metrics, test_y, test_pred


def cpu_model_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def benchmark_onnx(onnx_path, test_loader, input_shape):
    report = {
        "model_path": str(onnx_path),
        "model_size_mb": round(onnx_path.stat().st_size / 1_000_000, 3),
        "input_shape": list(input_shape),
        "cpu": cpu_model_name(),
        "batch_size": 1,
        "runs": 100,
    }
    try:
        import onnxruntime as ort
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"onnxruntime unavailable: {exc!r}"
        return report, None, None

    report["onnxruntime_version"] = ort.__version__
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    input_data = np.random.default_rng(SEED).standard_normal(
        input_shape, dtype=np.float32
    )
    for _ in range(10):
        session.run(None, {input_name: input_data})
    times = []
    for _ in range(100):
        started = time.perf_counter()
        session.run(None, {input_name: input_data})
        times.append(time.perf_counter() - started)
    times = np.asarray(times) * 1000.0
    report["latency_ms"] = {
        "mean": float(times.mean()),
        "p50": float(np.percentile(times, 50)),
        "p95": float(np.percentile(times, 95)),
        "min": float(times.min()),
        "max": float(times.max()),
    }

    # ONNX accuracy on the same test split, batch by batch.
    y_true_parts = []
    y_pred_parts = []
    for images, labels in test_loader:
        logits = session.run(None, {input_name: images.numpy()})[0]
        y_true_parts.append(labels.numpy())
        y_pred_parts.append(logits.argmax(axis=1))
    y_true = np.concatenate(y_true_parts)
    y_pred = np.concatenate(y_pred_parts)
    report["test"] = make_report(y_true, y_pred)
    return report, y_true, y_pred


def maybe_quantize(onnx_path, test_loader, input_shape):
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except Exception as exc:  # noqa: BLE001
        return {"error": f"quantization unavailable: {exc!r}"}

    int8_path = OUT / "best_model_int8.onnx"
    try:
        quantize_dynamic(
            str(onnx_path),
            str(int8_path),
            weight_type=QuantType.QInt8,
        )
        # benchmark_onnx uses 100 timed runs; for int8 use fewer/no need to duplicate
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(int8_path), providers=["CPUExecutionProvider"]
        )
        input_name = session.get_inputs()[0].name
        input_data = np.random.default_rng(SEED).standard_normal(
            input_shape, dtype=np.float32
        )
        for _ in range(10):
            session.run(None, {input_name: input_data})
        times = []
        for _ in range(100):
            started = time.perf_counter()
            session.run(None, {input_name: input_data})
            times.append(time.perf_counter() - started)
        times = np.asarray(times) * 1000.0
        y_true_parts, y_pred_parts = [], []
        for images, labels in test_loader:
            logits = session.run(None, {input_name: images.numpy()})[0]
            y_true_parts.append(labels.numpy())
            y_pred_parts.append(logits.argmax(axis=1))
        y_true = np.concatenate(y_true_parts)
        y_pred = np.concatenate(y_pred_parts)
        return {
            "path": str(int8_path),
            "model_size_mb": round(int8_path.stat().st_size / 1_000_000, 3),
            "latency_ms": {
                "mean": float(times.mean()),
                "p50": float(np.percentile(times, 50)),
                "p95": float(np.percentile(times, 95)),
            },
            "test": make_report(y_true, y_pred),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}


print("Loading FER2013 csv ...", flush=True)
CSV_PATH = find_fer2013_csv()
print("csv:", CSV_PATH, flush=True)
frame = pd.read_csv(CSV_PATH)
print("rows:", len(frame), "columns:", list(frame.columns), flush=True)
if not {"emotion", "pixels", "Usage"}.issubset(frame.columns):
    raise ValueError(f"unexpected columns: {list(frame.columns)}")
print(frame["Usage"].value_counts().to_dict(), flush=True)
print("label counts:", frame["emotion"].value_counts().sort_index().to_dict(), flush=True)

images = np.empty((len(frame), 48, 48), dtype=np.uint8)
for index, pixel_string in enumerate(frame["pixels"].to_numpy()):
    pixels = np.fromstring(pixel_string, sep=" ", dtype=np.uint8)
    if pixels.size != 48 * 48:
        raise ValueError(f"row {index}: got {pixels.size} pixels")
    images[index] = pixels.reshape(48, 48)
labels = frame["emotion"].to_numpy(dtype=np.int64)
usage = frame["Usage"].to_numpy()
del frame

splits = {
    usage_name: np.where(usage == usage_name)[0]
    for usage_name in ("Training", "PublicTest", "PrivateTest")
}
if any(len(indices) == 0 for indices in splits.values()):
    raise ValueError(f"missing split: { {k: len(v) for k, v in splits.items()} }")
train_counts = np.bincount(labels[splits["Training"]], minlength=NUM_CLASSES)
class_weights_np = len(splits["Training"]) / (
    NUM_CLASSES * np.maximum(train_counts, 1).astype(np.float64)
)
CLASS_WEIGHTS = torch.tensor(class_weights_np, dtype=torch.float32, device=DEVICE)

dataset_info = {
    "seed": SEED,
    "device": str(DEVICE),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "split_sizes": {key: int(len(value)) for key, value in splits.items()},
    "training_label_counts": {
        LABELS[i]: int(train_counts[i]) for i in range(NUM_CLASSES)
    },
    "class_weights": {
        LABELS[i]: float(class_weights_np[i]) for i in range(NUM_CLASSES)
    },
}
print("dataset_info:", json.dumps(dataset_info), flush=True)

results = {}

cnn_loaders = make_loaders(images, labels, splits, rgb=False)
cnn_model = SmallCNN()
print(
    f"SmallCNN params: {sum(p.numel() for p in cnn_model.parameters()):,}",
    flush=True,
)
cnn_model, cnn_history, cnn_val, cnn_test, cnn_test_y, cnn_test_pred = train_model(
    "cnn",
    cnn_model,
    *cnn_loaders,
    epochs=20,
    lr=1e-3,
)
results["cnn"] = {
    "params": int(sum(p.numel() for p in cnn_model.parameters())),
    "val": cnn_val,
    "test": cnn_test,
    "history": cnn_history,
    "test_report": make_report(cnn_test_y, cnn_test_pred),
}
save_confusion_matrix(
    cnn_test_y, cnn_test_pred, OUT / "confusion_cnn.png", "FER2013 PrivateTest - SmallCNN"
)
print("cnn test:", json.dumps(cnn_test), flush=True)

mobilenet_loaders = make_loaders(images, labels, splits, rgb=True)
mobile_model, mobile_error = build_mobilenet()
if mobile_model is not None:
    print(
        f"MobileNetV3-Small params: {sum(p.numel() for p in mobile_model.parameters()):,}",
        flush=True,
    )
    mobile_model, mobile_history, mobile_val, mobile_test, mobile_test_y, mobile_test_pred = train_model(
        "mobilenet_v3_small",
        mobile_model,
        *mobilenet_loaders,
        epochs=20,
        lr=1e-4,
    )
    results["mobilenet_v3_small"] = {
        "params": int(sum(p.numel() for p in mobile_model.parameters())),
        "val": mobile_val,
        "test": mobile_test,
        "history": mobile_history,
        "test_report": make_report(mobile_test_y, mobile_test_pred),
    }
    save_confusion_matrix(
        mobile_test_y,
        mobile_test_pred,
        OUT / "confusion_mobilenet.png",
        "FER2013 PrivateTest - MobileNetV3-Small",
    )
    print("mobilenet test:", json.dumps(mobile_test), flush=True)
else:
    print("MobileNetV3 unavailable:", mobile_error, flush=True)
    results["mobilenet_v3_small"] = {"error": mobile_error}

available = [
    (name, data)
    for name, data in results.items()
    if "val" in data and "test" in data
]
if not available:
    raise RuntimeError("no model was trained")
best_name, best_result = max(
    available,
    key=lambda item: (
        item[1]["val"]["accuracy"],
        item[1]["val"]["macro_f1"],
    ),
)
print("best model:", best_name, flush=True)

best_model = cnn_model if best_name == "cnn" else mobile_model
best_test_y = cnn_test_y if best_name == "cnn" else mobile_test_y
best_test_pred = cnn_test_pred if best_name == "cnn" else mobile_test_pred
best_loader = (
    cnn_loaders[2] if best_name == "cnn" else mobilenet_loaders[2]
)
input_channels, input_height, input_width = (
    (1, 48, 48) if best_name == "cnn" else (3, 96, 96)
)

torch.save(
    {
        "model": best_name,
        "input_shape": [1, input_channels, input_height, input_width],
        "state_dict": best_model.state_dict(),
        "labels": LABELS,
    },
    OUT / "best_model.pt",
)

best_model.eval()
best_model_cpu = best_model.to("cpu")
dummy = torch.randn(1, input_channels, input_height, input_width)
onnx_path = OUT / "best_model.onnx"
try:
    ensure_module("onnxscript")
    ensure_module("onnxruntime")
except Exception as exc:  # noqa: BLE001
    print("dependency install failed; continuing to export fallback:", repr(exc), flush=True)
export_error = None
for export_extra in ({}, {"dynamo": False}):
    try:
        torch.onnx.export(
            best_model_cpu,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            do_constant_folding=True,
            **export_extra,
        )
        print("exported:", onnx_path, onnx_path.stat().st_size, "bytes", flush=True)
        break
    except Exception as exc:  # noqa: BLE001
        export_error = repr(exc)
        print("ONNX export attempt failed:", export_extra, export_error, flush=True)
if not onnx_path.exists():
    onnx_path = None

model_config = {
    "model_name": best_name,
    "num_classes": NUM_CLASSES,
    "labels": LABELS,
    "input_shape": [1, input_channels, input_height, input_width],
    "normalization": "imagenet_rgb" if input_channels == 3 else "mean_std_0.5_gray",
    "source_split": "FER2013 official Training / PublicTest / PrivateTest",
    "onnx_export_error": export_error,
}
with (OUT / "model_config.json").open("w", encoding="utf-8") as handle:
    json.dump(model_config, handle, ensure_ascii=False, indent=2)

benchmark = {}
if onnx_path is not None:
    fp32_report, onnx_y, onnx_pred = benchmark_onnx(
        onnx_path, best_loader, (1, input_channels, input_height, input_width)
    )
    benchmark["fp32"] = fp32_report
    benchmark["accuracy_agreement"] = {
        "torch_accuracy": float(accuracy_score(best_test_y, best_test_pred)),
        "onnx_accuracy": float(accuracy_score(onnx_y, onnx_pred)),
        "prediction_matches": float(np.mean(onnx_pred == best_test_pred)),
    }
    benchmark["dynamic_int8"] = maybe_quantize(
        onnx_path, best_loader, (1, input_channels, input_height, input_width)
    )

sample_indices = splits["PrivateTest"]
save_samples(
    images[sample_indices],
    best_test_y,
    best_test_pred,
    OUT / "sample_predictions.png",
)

summary = {
    "dataset": dataset_info,
    "models": {
        name: {
            key: value
            for key, value in data.items()
            if key != "history"
        }
        for name, data in results.items()
    },
    "best_model": best_name,
    "best_model_input_shape": [input_channels, input_height, input_width],
    "benchmark": benchmark,
    "environment": {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cpu": cpu_model_name(),
    },
}
with (OUT / "metrics.json").open("w", encoding="utf-8") as handle:
    json.dump(summary, handle, ensure_ascii=False, indent=2)
with (OUT / "labels.json").open("w", encoding="utf-8") as handle:
    json.dump({"labels": LABELS}, handle, ensure_ascii=False, indent=2)

print("DONE", flush=True)
print("output files:", sorted(p.name for p in OUT.iterdir()), flush=True)
print("summary:", json.dumps(summary["models"], ensure_ascii=False)[:2000], flush=True)
