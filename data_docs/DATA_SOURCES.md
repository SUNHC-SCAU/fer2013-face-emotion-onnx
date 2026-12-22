# Data sources and licenses

- **FER2013**: facial-expression dataset from Kaggle (`deadskull7/fer2013`),
  used for the emotion classifier. Images are 48×48 grayscale; labels are the
  seven FER2013 classes. The dataset has known label noise and demographic
  limitations.
- **Face detection**: OpenCV YuNet (`FaceDetectorYN`) from OpenCV Zoo, used as
  a pre-trained detector. The model file and license are listed in
  [ATTRIBUTION.md](../ATTRIBUTION.md).

The repository uses public FER2013 data and pre-trained YuNet weights only; no
Taurus RoboMaster team data, labels, weights or code are included.
