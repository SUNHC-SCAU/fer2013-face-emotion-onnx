# Models

- `face_detection_yunet_2023mar.onnx` is the pre-trained YuNet face detector
  from OpenCV Zoo (Apache-2.0). I didn't train it.
- The facial-expression classifier comes from `src/train_fer2013.py`; the
  exported ONNX model is in `results/best_model.onnx`, with its external
  weights in `results/best_model.onnx.data`.
