# Automated Calamansi Size Sorting System

A computer vision-based sorting system designed to detect, measure, and classify calamansi according to their estimated physical diameter. It integrates YOLO11 instance segmentation and OpenCV image processing to support automated fruit size classification.

## Core Features

- **Object Detection:** Identifies individual calamansi using a trained YOLO11 model.
- **Instance Segmentation:** Extracts individual fruit boundaries for measurement.
- **Shape Validation:** Evaluates circularity, aspect ratio, and solidity to filter invalid detections.
- **Diameter Estimation:** Calculates approximate fruit diameter using calibrated pixel measurements.
- **Size Classification:** Categorizes accepted fruits into Small, Medium, and Large.

## Size Classification

| Category | Diameter |
|---|---|
| Small | Below 25 mm |
| Medium | 25–30 mm |
| Large | Above 30 mm |

A 1 mm tolerance zone is applied around the classification boundaries to account for borderline measurements.

## Technology Stack

- Python
- YOLO11
- OpenCV
- NumPy
- PyTorch

## Installation

```bash
pip install ultralytics opencv-python numpy
```

## Configuration

Configure the model and input image paths in `Detector_test.py`:

```python
MODEL_PATH = "model/segment_best.pt"
IMAGE_PATH = "image/test_image.jpg"
```

Adjust detection confidence, shape validation thresholds, and pixel-to-centimeter calibration as required.

## Execution

```bash
python Detector_test.py
```

## Development Status

The current implementation supports image-based detection, instance segmentation, shape validation, and diameter estimation. Physical calibration, conveyor integration, and automated sorting are under development.
