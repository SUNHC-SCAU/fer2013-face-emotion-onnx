#!/usr/bin/env python3
"""Face detection + facial-expression classification demo.

Runs the FER2013 expression classifier inside a YuNet face box and writes an
annotated image.

Example:
    python src/infer_emotion.py \
        --image demo/overmyer_portrait.jpg \
        --output demo/overmyer_prediction.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parent.parent


def softmax(logits: np.ndarray) -> np.ndarray:
    values = logits.astype(np.float64)
    values = values - values.max(axis=-1, keepdims=True)
    exp = np.exp(values)
    return exp / exp.sum(axis=-1, keepdims=True)


def preprocess_face(face_bgr: np.ndarray, input_shape: list[int]) -> np.ndarray:
    _, channels, height, width = input_shape
    if channels == 1:
        image = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        image = image.astype(np.float32) / 255.0
        image = (image - 0.5) / 0.5
        return image[None, None, :, :]
    image = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    image = (image - mean) / std
    return image.transpose(2, 0, 1)[None, :, :, :]


def resolve(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    candidate = ROOT / path
    return candidate if candidate.exists() else path


def load_labels(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data["labels"]
    return [str(item) for item in data]


def detect_and_predict(
    image_path: Path,
    output_path: Path,
    model_path: Path,
    labels_path: Path,
    face_model_path: Path,
    face_threshold: float,
    padding: float,
) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    labels = load_labels(labels_path)
    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    if any(isinstance(dim, str) or dim is None for dim in input_shape):
        input_shape = [1, int(input_shape[1]), int(input_shape[2]), int(input_shape[3])]
    height, width = image.shape[:2]
    detector = cv2.FaceDetectorYN.create(
        str(face_model_path),
        "",
        (width, height),
        score_threshold=face_threshold,
        nms_threshold=0.3,
        top_k=5000,
    )
    _, faces = detector.detect(image)

    # Add a white footer so the disclaimer never overlaps the face.
    footer = max(26, int(height * 0.04))
    annotated = cv2.copyMakeBorder(
        image.copy(),
        0,
        footer,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )
    font_scale = 0.45 if width < 500 else max(0.50, min(0.90, width / 1800.0))
    thickness = 1 if width < 500 else 2
    if faces is None:
        cv2.putText(
            annotated,
            "No face detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 255),
            thickness,
            cv2.LINE_AA,
        )
    else:
        for face in faces:
            x, y, box_width, box_height = face[:4]
            score = float(face[14])
            x1 = max(0, int(round(x)))
            y1 = max(0, int(round(y)))
            x2 = min(width, int(round(x + box_width)))
            y2 = min(height, int(round(y + box_height)))
            if x2 <= x1 or y2 <= y1:
                continue
            margin_x = int((x2 - x1) * padding)
            margin_y = int((y2 - y1) * padding)
            crop_x1 = max(0, x1 - margin_x)
            crop_y1 = max(0, y1 - margin_y)
            crop_x2 = min(width, x2 + margin_x)
            crop_y2 = min(height, y2 + margin_y)
            face_crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
            if face_crop.size == 0:
                continue
            tensor = preprocess_face(face_crop, input_shape)
            logits = session.run(None, {input_name: tensor})[0][0]
            probabilities = softmax(logits)
            index = int(np.argmax(probabilities))
            label = labels[index] if index < len(labels) else str(index)
            confidence = float(probabilities[index])

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
            text = f"{label} {confidence:.2f}"
            cv2.putText(
                annotated,
                text,
                (x1, max(24, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 200, 0),
                thickness,
                cv2.LINE_AA,
            )
            print(f"face box=({x1},{y1},{x2},{y2}) score={score:.3f}")
            print(f"predicted expression={label} confidence={confidence:.3f}")

    cv2.putText(
        annotated,
        "FER2013 demo - not ground truth",
        (10, height + footer - max(7, int(footer * 0.28))),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.28, font_scale * 0.55),
        (20, 20, 220),
        1,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), annotated):
        raise OSError(f"failed to write: {output_path}")
    print("wrote", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--model", default="results/best_model.onnx")
    parser.add_argument("--labels", default="results/labels.json")
    parser.add_argument(
        "--face-model",
        default="models/face_detection_yunet_2023mar.onnx",
    )
    parser.add_argument("--face-threshold", type=float, default=0.7)
    parser.add_argument("--padding", type=float, default=0.1)
    args = parser.parse_args()

    image_path = resolve(args.image)
    output_path = (
        Path(args.output)
        if args.output
        else ROOT / "demo" / f"{image_path.stem}_prediction.jpg"
    )
    detect_and_predict(
        image_path=image_path,
        output_path=output_path,
        model_path=resolve(args.model),
        labels_path=resolve(args.labels),
        face_model_path=resolve(args.face_model),
        face_threshold=args.face_threshold,
        padding=args.padding,
    )


if __name__ == "__main__":
    main()
