
import cv2
import numpy as np
from ultralytics import YOLO
import os

# =====================================================
# 1. USER CONFIGURATION
# =====================================================

MODEL_PATH = r"C:/Users/Prince/VENVs/Calamansi/model/segment_best.pt"
IMAGE_PATH = r"C:/Users/Prince/VENVs/Calamansi/image/test3.jpg"

# ---------------------------------------------
# YOLO DETECTION SETTINGS
# ---------------------------------------------

CONFIDENCE = 0.6
IOU_THRESHOLD = 0.5
IMAGE_SIZE = 640
MAX_DETECTIONS = 20

# Set to None to accept all model classes.
# If your model has only one class, use [0].
TARGET_CLASS_IDS = None

# ---------------------------------------------
# SHAPE VALIDATION SETTINGS
# ---------------------------------------------

MIN_CIRCULARITY = 0.65 # Allows fruits with uneven or imperfect outlines.
MIN_ASPECT_RATIO = 0.65 # Allows fruits that are slightly elongated or oval.
MIN_SOLIDITY = 0.70 # Allows fruits with uneven edges, indentations, or less compact shapes.

MIN_MASK_AREA = 100
MIN_MASK_BOX_RATIO = 0.20

# ---------------------------------------------
# MEASUREMENT SETTINGS
# ---------------------------------------------

PIXELS_PER_CM = 45.0  # Temporary calibration

SMALL_MAX_MM = 25.0
LARGE_MIN_MM = 30.0
TOLERANCE_MM = 1.0

# ---------------------------------------------
# DISPLAY SETTINGS
# ---------------------------------------------

SHOW_DEBUG = False

DRAW_YOLO_BOX = False
DRAW_CONTOUR = True
DRAW_CIRCLE = True

DRAW_REJECTED = True

# Output directory
OUTPUT_FOLDER = "results"


# =====================================================
# 2. INITIALIZATION
# =====================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("\n========================================")
print("    STRICT CALAMANSI DETECTION SYSTEM")
print("========================================")

print("Loading YOLO segmentation model...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully.")
print("Available classes:", model.names)

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Cannot find image: {IMAGE_PATH}"
    )

output = image.copy()

image_height, image_width = image.shape[:2]


# =====================================================
# 3. SHAPE VALIDATION
# =====================================================

def validate_shape(contour, bbox_area, mask_area):

    # ---------------------------------------------
    # AREA VALIDATION
    # ---------------------------------------------

    if mask_area < MIN_MASK_AREA:
        return False, "MASK TOO SMALL", {}

    mask_box_ratio = mask_area / max(bbox_area, 1)

    if mask_box_ratio < MIN_MASK_BOX_RATIO:
        return False, "MASK TOO SMALL FOR BOX", {}

    # ---------------------------------------------
    # CONTOUR AREA
    # ---------------------------------------------

    area = cv2.contourArea(contour)

    if area <= 0:
        return False, "INVALID AREA", {}

    # ---------------------------------------------
    # CIRCULARITY
    # ---------------------------------------------

    perimeter = cv2.arcLength(
        contour,
        True
    )

    if perimeter <= 0:
        return False, "INVALID PERIMETER", {}

    circularity = (
        4 * np.pi * area
    ) / (perimeter ** 2)

    if circularity < MIN_CIRCULARITY:
        return False, "NOT CIRCULAR ENOUGH", {
            "circularity": circularity
        }

    # ---------------------------------------------
    # ASPECT RATIO
    # ---------------------------------------------

    rect = cv2.minAreaRect(contour)

    width, height = rect[1]

    if width <= 0 or height <= 0:
        return False, "INVALID DIMENSIONS", {}

    aspect_ratio = min(width, height) / max(width, height)

    if aspect_ratio < MIN_ASPECT_RATIO:
        return False, "TOO ELONGATED", {
            "circularity": circularity,
            "aspect_ratio": aspect_ratio
        }

    # ---------------------------------------------
    # SOLIDITY
    # ---------------------------------------------

    hull = cv2.convexHull(contour)

    hull_area = cv2.contourArea(hull)

    if hull_area <= 0:
        return False, "INVALID CONVEX HULL", {}

    solidity = area / hull_area

    if solidity < MIN_SOLIDITY:
        return False, "IRREGULAR SHAPE", {
            "circularity": circularity,
            "aspect_ratio": aspect_ratio,
            "solidity": solidity
        }

    # ---------------------------------------------
    # ACCEPTED
    # ---------------------------------------------

    metrics = {
        "area": area,
        "circularity": circularity,
        "aspect_ratio": aspect_ratio,
        "solidity": solidity,
        "mask_box_ratio": mask_box_ratio
    }

    return True, "ACCEPTED", metrics


# =====================================================
# 4. SIZE CLASSIFICATION
# =====================================================

def classify_size(diameter_mm):

    # 1 mm tolerance around 25 mm
    if (
        SMALL_MAX_MM - TOLERANCE_MM
        <= diameter_mm
        <= SMALL_MAX_MM + TOLERANCE_MM
    ):
        return "BORDERLINE S/M"

    # 1 mm tolerance around 30 mm
    if (
        LARGE_MIN_MM - TOLERANCE_MM
        <= diameter_mm
        <= LARGE_MIN_MM + TOLERANCE_MM
    ):
        return "BORDERLINE M/L"

    if diameter_mm < SMALL_MAX_MM - TOLERANCE_MM:
        return "SMALL"

    elif diameter_mm < LARGE_MIN_MM - TOLERANCE_MM:
        return "MEDIUM"

    else:
        return "LARGE"


# =====================================================
# 5. YOLO SEGMENTATION DETECTION
# =====================================================

results = model.predict(
    source=image,
    conf=CONFIDENCE,
    iou=IOU_THRESHOLD,
    imgsz=IMAGE_SIZE,
    max_det=MAX_DETECTIONS,
    classes=TARGET_CLASS_IDS,
    verbose=False
)

total_detections = 0
accepted_detections = 0
rejected_detections = 0

for result in results:

    if result.boxes is None or result.masks is None:
        print("No segmentation masks returned.")
        continue

    boxes = result.boxes
    masks = result.masks.data

    # ---------------------------------------------
    # PROCESS EACH YOLO DETECTION
    # ---------------------------------------------

    for i, box in enumerate(boxes):

        total_detections += 1

        confidence = float(box.conf[0].item())

        class_id = int(box.cls[0].item())

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].cpu().numpy()
        )

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image_width, x2)
        y2 = min(image_height, y2)

        bbox_area = max(
            0, x2 - x1
        ) * max(
            0, y2 - y1
        )

        # =========================================
        # GET YOLO SEGMENTATION MASK
        # =========================================

        mask = masks[i].cpu().numpy()

        # Resize mask if necessary
        if mask.shape != (image_height, image_width):

            mask = cv2.resize(
                mask,
                (image_width, image_height),
                interpolation=cv2.INTER_LINEAR
            )

        # Convert to binary mask
        binary_mask = (
            mask > 0.5
        ).astype(np.uint8) * 255

        # Restrict mask to its YOLO bounding box
        roi_mask = np.zeros_like(binary_mask)

        roi_mask[y1:y2, x1:x2] = (
            binary_mask[y1:y2, x1:x2]
        )

        mask_area = cv2.countNonZero(roi_mask)

        # =========================================
        # FIND SEGMENTATION CONTOURS
        # =========================================

        contours, _ = cv2.findContours(
            roi_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:

            rejected_detections += 1

            print(
                f"Detection #{total_detections}: "
                "REJECTED - NO CONTOUR"
            )

            continue

        contour = max(
            contours,
            key=cv2.contourArea
        )

        # =========================================
        # VALIDATE DETECTED SHAPE
        # =========================================

        accepted, reason, metrics = validate_shape(
            contour,
            bbox_area,
            mask_area
        )

        print("\n------------------------------------")
        print(f"DETECTION #{total_detections}")
        print(f"YOLO CONFIDENCE: {confidence:.3f}")
        print(f"CLASS: {model.names[class_id]}")
        print("VALIDATION:", reason)

        if metrics:
            for key, value in metrics.items():
                print(f"{key.upper()}: {value:.3f}")

        # =========================================
        # REJECT INVALID DETECTION
        # =========================================

        if not accepted:

            rejected_detections += 1

            if DRAW_REJECTED:

                cv2.rectangle(
                    output,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    2
                )

                cv2.putText(
                    output,
                    f"REJECTED: {reason}",
                    (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2
                )

            if SHOW_DEBUG:

                cv2.imshow(
                    f"Rejected Mask #{total_detections}",
                    roi_mask
                )

            continue

        # =========================================
        # ACCEPT VALID CALAMANSI
        # =========================================

        accepted_detections += 1

        # Find enclosing circle
        (cx, cy), radius = cv2.minEnclosingCircle(
            contour
        )

        center = (
            int(cx),
            int(cy)
        )

        radius = int(round(radius))

        diameter_pixels = radius * 2

        diameter_cm = (
            diameter_pixels / PIXELS_PER_CM
        )

        diameter_mm = diameter_cm * 10

        size = classify_size(diameter_mm)

        # =========================================
        # DRAW DETECTED CONTOUR
        # =========================================

        if DRAW_CONTOUR:

            cv2.drawContours(
                output,
                [contour],
                -1,
                (255, 0, 0),
                2
            )

        # =========================================
        # DRAW CIRCLE ONLY IF VALID
        # =========================================

        if DRAW_CIRCLE:

            cv2.circle(
                output,
                center,
                radius,
                (0, 255, 0),
                3
            )

            cv2.circle(
                output,
                center,
                4,
                (0, 0, 255),
                -1
            )

        # =========================================
        # OPTIONAL YOLO BOUNDING BOX
        # =========================================

        if DRAW_YOLO_BOX:

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (255, 255, 0),
                2
            )

        # =========================================
        # DISPLAY MEASUREMENT
        # =========================================

        label = (
            f"{diameter_mm:.1f} mm | {size}"
        )

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 12, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        print("RESULT: ACCEPTED")
        print(f"DIAMETER: {diameter_pixels} pixels")
        print(f"MEASUREMENT: {diameter_cm:.2f} cm")
        print(f"MEASUREMENT: {diameter_mm:.1f} mm")
        print("CLASSIFICATION:", size)

        # =========================================
        # DEBUG WINDOWS
        # =========================================

        if SHOW_DEBUG:

            crop = image[y1:y2, x1:x2]

            cv2.imshow(
                f"Accepted Crop #{total_detections}",
                crop
            )

            cv2.imshow(
                f"Accepted Mask #{total_detections}",
                roi_mask[y1:y2, x1:x2]
            )

            contour_preview = crop.copy()

            local_contour = contour.copy()

            local_contour[:, :, 0] -= x1
            local_contour[:, :, 1] -= y1

            cv2.drawContours(
                contour_preview,
                [local_contour],
                -1,
                (0, 0, 255),
                2
            )

            cv2.imshow(
                f"Accepted Contour #{total_detections}",
                contour_preview
            )


# =====================================================
# 6. FINAL OUTPUT
# =====================================================

print("\n========================================")
print("           FINAL SUMMARY")
print("========================================")

print("TOTAL DETECTIONS:", total_detections)
print("ACCEPTED:", accepted_detections)
print("REJECTED:", rejected_detections)

print("ACCEPTANCE RATE:",
      f"{(accepted_detections / max(total_detections, 1)) * 100:.1f}%")

# Save result
output_path = os.path.join(
    OUTPUT_FOLDER,
    "strict_cal amansi_result.jpg".replace(" ", "")
)

cv2.imwrite(
    output_path,
    output
)

print("\nSaved:", output_path)

# Display final image
cv2.imshow(
    "STRICT CALAMANSI DETECTION RESULT",
    output
)

print("\nPress any key to close all windows.")

cv2.waitKey(0)
cv2.destroyAllWindows()
