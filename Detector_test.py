import os
import time
import threading

import cv2
import numpy as np
from ultralytics import YOLO

# =====================================================
# 1. USER CONFIGURATION
# =====================================================

MODEL_PATH = r"model/segment_best.pt"
IMAGE_PATH = r"image/test3.jpg"

# ---------------------------------------------
# CAMERA SETTINGS (live mode)
# ---------------------------------------------
CAMERA_IP = "http://192.168.137.192:81/stream"
CAMERA_INDEX = CAMERA_IP
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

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

MIN_CIRCULARITY = 0.65   # Allows fruits with uneven or imperfect outlines.
MIN_ASPECT_RATIO = 0.65  # Allows fruits that are slightly elongated or oval.
MIN_SOLIDITY = 0.70      # Allows fruits with uneven edges or indentations.

MIN_MASK_AREA = 100
MIN_MASK_BOX_RATIO = 0.20

# ---------------------------------------------
# SHADOW REMOVAL SETTINGS
# ---------------------------------------------
# Removes dark (shadow) pixels from each YOLO mask before measuring.
# A pixel is kept if its brightness (HSV "V") >= reference brightness * SHADOW_V_RATIO.

REMOVE_SHADOW = True
SHADOW_MAX_V = 35            # Pixels darker than this (0-255) count as shadow.
                             # Raise to cut more shadow, lower if fruit gets clipped.
SHADOW_CLOSE_ITER = 2        # Fills fruit highlights/dark spots inside the outline.
SHADOW_OPEN_ITER = 2         # Removes thin leftover shadow edges.
SHADOW_MIN_KEEP_RATIO = 0.30 # If less than this fraction survives, keep the original mask.

# ---------------------------------------------
# MEASUREMENT SETTINGS
# ---------------------------------------------

PIXELS_PER_CM = 45.0  # Temporary calibration

# Valid calamansi size range. Anything outside MIN_MM..MAX_MM is ignored.
#   SMALL  : MIN_MM       - SMALL_MAX_MM   (15 - 25 mm)
#   MEDIUM : SMALL_MAX_MM - LARGE_MIN_MM   (25 - 30 mm)
#   LARGE  : LARGE_MIN_MM - MAX_MM         (30 - 40 mm)
MIN_MM = 15.0
SMALL_MAX_MM = 25.0
LARGE_MIN_MM = 30.0
MAX_MM = 40.0

# Borderline zone (+/-) around 25 mm only (small/medium). Set to 0 for a hard cutoff.
# Medium/large has no borderline: below 30 mm is MEDIUM, 30 mm and above is LARGE.
TOLERANCE_MM = 1.0

# ---------------------------------------------
# DISPLAY SETTINGS
# ---------------------------------------------

SHOW_DEBUG = False        # Extra mask/contour windows (image mode only)

DRAW_YOLO_BOX = False
DRAW_CONTOUR = False
DRAW_CIRCLE = True
DRAW_CENTER_DOT = False   # The small dot in the middle of the circle
DRAW_REJECTED = False

# Colors are BGR (Blue, Green, Red), each 0-255. OpenCV uses BGR, not RGB.
# Examples: red (0, 0, 255) | green (0, 255, 0) | blue (255, 0, 0)
#           yellow (0, 255, 255) | orange (0, 165, 255) | white (255, 255, 255)
COLOR_CONTOUR = (255, 0, 0)    # Outline of the fruit (blue)
COLOR_CIRCLE = (255, 255, 0)     # Measurement circle (green)
COLOR_CENTER = (0, 0, 255)     # Center dot (red), only if DRAW_CENTER_DOT = True
COLOR_LABEL = (0, 255, 0)      # "xx.x mm | SIZE" text (green)
COLOR_YOLO_BOX = (255, 255, 0) # YOLO box, only if DRAW_YOLO_BOX = True

SHOW_FPS = True

# Output directory
OUTPUT_FOLDER = "results"


# =====================================================
# 2. CAMERA THREAD
# =====================================================

class LatestFrameCamera:
    """Continuously reads the camera and keeps only the newest frame."""

    def __init__(self, camera_index):
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            self.cap.release()
            self.cap = cv2.VideoCapture(camera_index)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera {camera_index}. "
                "Check the connection or change CAMERA_INDEX."
            )

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.lock = threading.Lock()
        self.frame = None
        self.running = True

        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"[INFO] Camera: {w}x{h} @ {fps:.1f} FPS (reported)")

    def _reader(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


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

    perimeter = cv2.arcLength(contour, True)

    if perimeter <= 0:
        return False, "INVALID PERIMETER", {}

    circularity = (4 * np.pi * area) / (perimeter ** 2)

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

    if diameter_mm < MIN_MM:
        return "UNDERSIZE"

    if diameter_mm > MAX_MM:
        return "OVERSIZE"

    # 1 mm tolerance around 25 mm
    if SMALL_MAX_MM - TOLERANCE_MM <= diameter_mm <= SMALL_MAX_MM + TOLERANCE_MM:
        return "LARGE"

    if diameter_mm < SMALL_MAX_MM - TOLERANCE_MM:
        return "SMALL"

    elif diameter_mm < LARGE_MIN_MM:
        return "MEDIUM"

    else:
        return "LARGE"


# =====================================================
# 5. SHADOW REMOVAL
# =====================================================

def remove_shadow(image, roi_mask, x1, y1, x2, y2):
    """
    Removes darker shadow pixels from a YOLO mask.
    Returns a cleaned full-size mask (or the original mask if cleaning fails).
    """
    if x2 <= x1 or y2 <= y1:
        return roi_mask

    crop = image[y1:y2, x1:x2]
    mask_crop = roi_mask[y1:y2, x1:x2]

    inside = mask_crop > 0
    original_pixels = int(np.count_nonzero(inside))

    if original_pixels == 0:
        return roi_mask

    v_channel = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2]

    # Shadow is near-black; the fruit (even its darker side) is brighter.
    keep = inside & (v_channel >= SHADOW_MAX_V)
    keep = keep.astype(np.uint8) * 255

    # Remove thin shadow leftovers, then fill small holes inside the fruit
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    keep = cv2.morphologyEx(
        keep, cv2.MORPH_OPEN, kernel, iterations=SHADOW_OPEN_ITER
    )
    keep = cv2.morphologyEx(
        keep, cv2.MORPH_CLOSE, kernel, iterations=SHADOW_CLOSE_ITER
    )

    contours, _ = cv2.findContours(
        keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return roi_mask

    largest = max(contours, key=cv2.contourArea)

    # Convex hull gives a smooth round outline (fruit is convex)
    hull = cv2.convexHull(largest)

    cleaned = np.zeros_like(keep)
    cv2.drawContours(cleaned, [hull], -1, 255, -1)

    # Safety: don't destroy the mask if almost nothing survived
    if cv2.countNonZero(cleaned) < original_pixels * SHADOW_MIN_KEEP_RATIO:
        return roi_mask

    result = np.zeros_like(roi_mask)
    result[y1:y2, x1:x2] = cleaned
    return result


# =====================================================
# 6. PROCESS ONE FRAME / IMAGE
# =====================================================

def process_frame(model, image, verbose=False, debug=False):
    """
    Runs YOLO segmentation + shape validation + measurement on one image.
    Returns (annotated_image, total, accepted, rejected).
    verbose: print per-detection details to the console (image mode).
    debug:   open extra debug windows (image mode only).
    """

    def log(*args):
        if verbose:
            print(*args)

    output = image.copy()
    image_height, image_width = image.shape[:2]

    results = model.predict(
        source=image,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        imgsz=IMAGE_SIZE,
        max_det=MAX_DETECTIONS,
        classes=TARGET_CLASS_IDS,
        retina_masks=True,   # masks at original image resolution (no misalignment)
        verbose=False
    )

    total_detections = 0
    accepted_detections = 0
    rejected_detections = 0

    for result in results:

        if result.boxes is None or result.masks is None:
            log("No segmentation masks returned.")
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

            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(image_width, x2)
            y2 = min(image_height, y2)

            bbox_area = max(0, x2 - x1) * max(0, y2 - y1)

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
            binary_mask = (mask > 0.5).astype(np.uint8) * 255

            # Restrict mask to its YOLO bounding box
            roi_mask = np.zeros_like(binary_mask)
            roi_mask[y1:y2, x1:x2] = binary_mask[y1:y2, x1:x2]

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
                log(f"Detection #{total_detections}: REJECTED - NO CONTOUR")
                continue

            contour = max(contours, key=cv2.contourArea)

            # =========================================
            # VALIDATE DETECTED SHAPE
            # =========================================

            accepted, reason, metrics = validate_shape(
                contour,
                bbox_area,
                mask_area
            )

            log("\n------------------------------------")
            log(f"DETECTION #{total_detections}")
            log(f"YOLO CONFIDENCE: {confidence:.3f}")
            log(f"CLASS: {model.names[class_id]}")
            log("VALIDATION:", reason)

            if metrics:
                for key, value in metrics.items():
                    log(f"{key.upper()}: {value:.3f}")

            # =========================================
            # REJECT INVALID DETECTION
            # =========================================

            if not accepted:

                rejected_detections += 1

                if DRAW_REJECTED:
                    cv2.rectangle(output, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(
                        output,
                        f"REJECTED: {reason}",
                        (x1, max(y1 - 10, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        2
                    )

                if debug:
                    cv2.imshow(f"Rejected Mask #{total_detections}", roi_mask)

                continue

            # =========================================
            # ACCEPT VALID CALAMANSI
            # =========================================

            accepted_detections += 1

            # Shadow-free contour is used ONLY for measuring/drawing,
            # validation above already passed on YOLO's original mask.
            measure_contour = contour

            if REMOVE_SHADOW:
                cleaned_mask = remove_shadow(image, roi_mask, x1, y1, x2, y2)
                cleaned_contours, _ = cv2.findContours(
                    cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if cleaned_contours:
                    measure_contour = max(cleaned_contours, key=cv2.contourArea)

            # Find enclosing circle
            (cx, cy), radius = cv2.minEnclosingCircle(measure_contour)

            center = (int(cx), int(cy))
            radius = int(round(radius))

            diameter_pixels = radius * 2
            diameter_cm = diameter_pixels / PIXELS_PER_CM
            diameter_mm = diameter_cm * 10

            # Ignore anything outside the valid calamansi size range
            if not (MIN_MM <= diameter_mm <= MAX_MM):
                accepted_detections -= 1
                rejected_detections += 1
                log(f"IGNORED: {diameter_mm:.1f} mm is outside "
                    f"{MIN_MM:.0f}-{MAX_MM:.0f} mm")
                continue

            size = classify_size(diameter_mm)

            # =========================================
            # DRAW
            # =========================================

            if DRAW_CONTOUR:
                cv2.drawContours(output, [measure_contour], -1, COLOR_CONTOUR, 2)

            if DRAW_CIRCLE:
                cv2.circle(output, center, radius, COLOR_CIRCLE, 3)

            if DRAW_CENTER_DOT:
                cv2.circle(output, center, 4, COLOR_CENTER, -1)

            if DRAW_YOLO_BOX:
                cv2.rectangle(output, (x1, y1), (x2, y2), COLOR_YOLO_BOX, 2)

            label = f"{diameter_mm:.1f} mm | {size}"

            cv2.putText(
                output,
                label,
                (x1, max(y1 - 12, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                COLOR_LABEL,
                2
            )

            log("RESULT: ACCEPTED")
            log(f"DIAMETER: {diameter_pixels} pixels")
            log(f"MEASUREMENT: {diameter_cm:.2f} cm")
            log(f"MEASUREMENT: {diameter_mm:.1f} mm")
            log("CLASSIFICATION:", size)

            # =========================================
            # DEBUG WINDOWS
            # =========================================

            if debug:

                crop = image[y1:y2, x1:x2]

                cv2.imshow(f"Accepted Crop #{total_detections}", crop)
                cv2.imshow(
                    f"Accepted Mask #{total_detections}",
                    roi_mask[y1:y2, x1:x2]
                )

                contour_preview = crop.copy()
                local_contour = contour.copy()
                local_contour[:, :, 0] -= x1
                local_contour[:, :, 1] -= y1

                cv2.drawContours(
                    contour_preview, [local_contour], -1, (0, 0, 255), 2
                )
                cv2.imshow(
                    f"Accepted Contour #{total_detections}",
                    contour_preview
                )

    return output, total_detections, accepted_detections, rejected_detections


# =====================================================
# 6. RUN MODES
# =====================================================

def run_static_image(model):

    image = cv2.imread(IMAGE_PATH)

    if image is None:
        print(f"[ERROR] Cannot find image: {IMAGE_PATH}")
        return

    output, total, accepted, rejected = process_frame(
        model, image, verbose=True, debug=SHOW_DEBUG
    )

    print("\n========================================")
    print("           FINAL SUMMARY")
    print("========================================")

    print("TOTAL DETECTIONS:", total)
    print("ACCEPTED:", accepted)
    print("REJECTED:", rejected)
    print("ACCEPTANCE RATE:", f"{(accepted / max(total, 1)) * 100:.1f}%")

    output_path = os.path.join(OUTPUT_FOLDER, "strict_calamansi_result.jpg")
    cv2.imwrite(output_path, output)
    print("\nSaved:", output_path)

    cv2.imshow("STRICT CALAMANSI DETECTION RESULT", output)

    print("\nPress any key to close all windows.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_live_camera(model):

    try:
        camera = LatestFrameCamera(CAMERA_INDEX)
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        return

    window_name = "STRICT CALAMANSI - LIVE"
    fps = 0.0
    last_time = time.perf_counter()
    snapshot_count = 0

    print("[INFO] Live camera started.")
    print("[INFO] Press S to save a snapshot, Q or ESC to exit.")

    try:
        while True:

            frame = camera.read()

            if frame is None:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue

            output, total, accepted, rejected = process_frame(
                model, frame, verbose=False, debug=False
            )

            now = time.perf_counter()
            elapsed = now - last_time
            last_time = now
            instant_fps = 1.0 / elapsed if elapsed > 0 else 0.0
            fps = instant_fps if fps == 0 else (0.85 * fps + 0.15 * instant_fps)

            if SHOW_FPS:
                cv2.putText(
                    output,
                    f"FPS: {fps:.1f} | Calamansi: {accepted}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )

            cv2.imshow(window_name, output)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            if key == ord("s"):
                snapshot_count += 1
                path = os.path.join(
                    OUTPUT_FOLDER,
                    f"live_snapshot_{int(time.time())}_{snapshot_count}.jpg"
                )
                cv2.imwrite(path, output)
                print(f"[INFO] Saved snapshot: {path}")

    finally:
        camera.release()
        cv2.destroyAllWindows()


# =====================================================
# 7. MAIN
# =====================================================

def main():

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print("\n========================================")
    print("    STRICT CALAMANSI DETECTION SYSTEM")
    print("========================================")
    print("1. Static Image")
    print("2. Live Camera")
    print("Q. Exit")

    choice = input("Select mode: ").strip().lower()

    if choice == "q":
        return

    if choice not in ("1", "2"):
        print("[ERROR] Invalid selection.")
        return

    print("Loading YOLO segmentation model...")
    model = YOLO(MODEL_PATH)

    print("Model loaded successfully.")
    print("Available classes:", model.names)

    if choice == "1":
        run_static_image(model)
    else:
        run_live_camera(model)


if __name__ == "__main__":
    main()