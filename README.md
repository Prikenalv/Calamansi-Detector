# 🍋 Automated Calamansi Size Sorter

A computer vision-based automated sorting system designed to detect, measure, classify, and sort calamansi according to their physical diameter.

The project combines **YOLO11 instance segmentation, OpenCV image processing, and an embedded conveyor mechanism** to automate the identification and size classification of calamansi.

---

## 📌 Project Overview

Manual fruit sorting can be time-consuming and inconsistent. This project aims to develop an automated solution that identifies calamansi, estimates their diameter, and classifies them into different size categories.

A camera positioned above the conveyor captures images of passing calamansi. The trained YOLO11 segmentation model identifies the fruits and generates their segmentation masks. OpenCV then processes the detected contours, evaluates their circularity, and estimates their diameter.

Based on the measured diameter, each calamansi is assigned to a corresponding size category.

## 🎯 Project Objectives

- Develop a vision-based calamansi detection system.
- Identify individual calamansi using YOLO11 instance segmentation.
- Measure the approximate diameter of detected fruits using OpenCV.
- Filter out invalid detections using geometric shape analysis.
- Classify calamansi into Small, Medium, and Large categories.
- Integrate the vision system with an automated conveyor and sorting mechanism.

## ⚙️ System Workflow

1. **Image Acquisition** – A camera captures calamansi moving along the conveyor.
2. **Object Detection** – YOLO11 identifies calamansi in the captured image.
3. **Instance Segmentation** – The model generates individual fruit masks.
4. **Contour Extraction** – OpenCV extracts the fruit boundaries from the segmentation masks.
5. **Shape Validation** – Circularity, aspect ratio, and solidity are evaluated to reject unsuitable detections.
6. **Diameter Measurement** – The system estimates the fruit diameter using the detected contour and calibrated pixel-to-centimeter ratio.
7. **Size Classification** – Each accepted fruit is classified according to its measured diameter.
8. **Automated Sorting** – The embedded mechanism directs the fruit into its corresponding sorting category.

## 📏 Calamansi Size Classification

The intended classification thresholds are:

| Classification | Diameter |
|---|---|
| Small | Less than 25 mm |
| Medium | 25–30 mm |
| Large | Greater than 30 mm |

A 1 mm tolerance zone is applied around the 25 mm and 30 mm boundaries to identify borderline measurements.

## 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO11 | Calamansi object detection and instance segmentation |
| OpenCV | Image processing, contour extraction, and diameter measurement |
| NumPy | Numerical and array operations |
| PyTorch | Deep learning model execution |
| Roboflow | Dataset sourcing and model development |

## 🔍 Detection and Shape Validation

The system uses geometric properties to determine whether a detected object has a suitable fruit-like shape.

### Circularity

Circularity measures how closely an object's contour resembles a perfect circle.

Formula:

\[
C = \frac{4\pi A}{P^2}
\]

Where:

- \(A\) = Contour area
- \(P\) = Contour perimeter

A perfect circle has a circularity value of 1.0. Lower values indicate increasingly irregular shapes.

### Shape Filtering Parameters

The detection system includes adjustable parameters:

| Parameter | Purpose |
|---|---|
| `MIN_CIRCULARITY` | Controls tolerance for irregular fruit outlines |
| `MIN_ASPECT_RATIO` | Controls tolerance for elongated shapes |
| `MIN_SOLIDITY` | Controls tolerance for uneven or indented contours |
| `CONFIDENCE` | Sets the minimum YOLO detection confidence |

These parameters can be adjusted depending on the physical appearance and shape variations of the calamansi being tested.

## 📐 Diameter Measurement

The system uses OpenCV contour analysis to estimate the fruit's diameter.

The current implementation uses the minimum enclosing circle of the extracted contour.

\[
D_{cm} = \frac{D_{pixels}}{PPC}
\]

Where:

- \(D_{cm}\) = Estimated diameter in centimeters
- \(D_{pixels}\) = Measured diameter in pixels
- \(PPC\) = Calibrated pixels per centimeter

**Note:** The pixels-per-centimeter value must be calibrated using a known physical reference at the same height as the calamansi. Camera height alone does not establish this calibration.

## 🛠️ Hardware Components

The planned physical sorting system includes:

- Camera module for fruit image acquisition
- Conveyor belt assembly
- 12V DC gear motor
- Embedded controller
- Fruit sorting mechanism
- Power supply
- Supporting mechanical frame

A JGA25-370 12V gear motor (130 RPM variant) is among the motor options considered for the conveyor.

## 💻 Software Installation

### Requirements

- Python 3.10 or a compatible Python version
- pip package manager
- YOLO11 segmentation model weights

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install ultralytics opencv-python numpy
```

### 4. Configure the model and image paths

Open the Python detection script and configure:

```python
MODEL_PATH = "path/to/segment_best.pt"
IMAGE_PATH = "path/to/test_image.jpg"
```

Adjust the detection and measurement parameters according to your testing requirements.

### 5. Run the detection system

```bash
python Detector_test.py
```

The program processes the selected image, displays accepted detections on the original image, and saves the resulting annotated image in the output folder.

## 📂 Project Structure

```text
Automated-Calamansi-Size-Sorter/
│
├── model/
│   └── segment_best.pt
│
├── image/
│   └── test_image.jpg
│
├── results/
│   └── calamansi_result.jpg
│
├── Detector_test.py
│
├── requirements.txt
│
└── README.md
```

*The directory structure above is the suggested repository organization.*

## 🚧 Development Status

The project is being developed in stages.

- [x] YOLO11 model integration
- [x] Calamansi detection using a trained model
- [x] Image-based detection testing
- [x] Contour extraction and shape validation
- [x] Circularity-based filtering
- [x] Initial diameter measurement implementation
- [ ] Physical diameter calibration
- [ ] Camera and conveyor integration
- [ ] Embedded motor control
- [ ] Automated size-based fruit sorting
- [ ] Full-system testing and accuracy evaluation

## ⚠️ Current Limitations

- Diameter measurement depends on accurate pixel-to-centimeter calibration.
- Irregular fruit shapes may affect circularity-based filtering.
- Overlapping calamansi may affect individual segmentation.
- Lighting conditions and camera positioning can influence detection quality.
- The image-based prototype must be integrated and validated with the physical conveyor system.

## 👥 Project Information

**Project:** Automated Calamansi Size Sorter  
**Course:** CPE103 – Embedded Systems  
**Project Type:** Computer Vision and Embedded Systems  
**Primary Application:** Automated Agricultural Fruit Sorting

---

*This project aims to demonstrate how computer vision and embedded systems can be combined to improve the consistency and efficiency of agricultural fruit sorting.*
