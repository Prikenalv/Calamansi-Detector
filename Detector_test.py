import os
import json
import time
import threading
import urllib.request
from urllib.parse import urlparse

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

# Scale: pixels per cm. This is only a placeholder default.
# Run menu option 3 (Calibrate) once; it saves the real value to CALIBRATION_FILE,
# which is loaded automatically every time the script starts.
PIXELS_PER_CM = 47.0
CALIBRATION_FILE = "calibration.json"

# Valid calamansi size range. Anything outside MIN_MM..MAX_MM is ignored.
# Only three sizes exist, with hard cutoffs and no in-between:
#   SMALL  : MIN_MM       up to (not incl.) SMALL_MAX_MM   (15 - <25 mm)
#   MEDIUM : SMALL_MAX_MM up to (not incl.) LARGE_MIN_MM   (25 - <30 mm)
#   LARGE  : LARGE_MIN_MM up to MAX_MM                     (30 - 40 mm)
MIN_MM = 15.0
SMALL_MAX_MM = 25.0
LARGE_MIN_MM = 30.0
MAX_MM = 40.0

# ---------------------------------------------
# SUSTAINED DETECTION + ESP32 NOTIFY SETTINGS
# ---------------------------------------------
# A calamansi must keep the SAME size class for HOLD_SECONDS before anything
# is sent. The message is POSTed to the ESP32-CAM, which forwards it to the Nano.

SEND_RESULT = True
ESP32_URL = "http://" + urlparse(CAMERA_IP).hostname + "/detect"   # same IP as the camera
SEND_TIMEOUT_SEC = 2.0

HOLD_SECONDS = 0.2       # TWEAK: how long the size must be sustained
DROPOUT_TOLERANCE_SEC = 0.4 # Brief missed frames that do NOT reset the timer
REARM_SECONDS = 1.5         # Fruit must be gone this long before the next send

# ---------------------------------------------
# DISPLAY SETTINGS
# ---------------------------------------------

SHOW_DEBUG = False        # Extra mask/contour windows (image mode only)

DRAW_YOLO_BOX = False
DRAW_CONTOUR = True
DRAW_CIRCLE = True
DRAW_CENTER_DOT = False   # The small dot in the middle of the circle
DRAW_REJECTED = False

# Colors are BGR (Blue, Green, Red), each 0-255. OpenCV uses BGR, not RGB.
# Examples: red (0, 0, 255) | green (0, 255, 0) | blue (255, 0, 0)
#           yellow (0, 255, 255) | orange (0, 165, 255) | white (255, 255, 255)
COLOR_CONTOUR = (255, 0, 0)    # Outline of the fruit (blue)
COLOR_CIRCLE = (0, 255, 0)     # Measurement circle (green)
COLOR_CENTER = (0, 0, 255)     # Center dot (red), only if DRAW_CENTER_DOT = True
COLOR_LABEL = (0, 255, 0)      # "xx.x mm | SIZE" text (green)
COLOR_YOLO_BOX = (255, 255, 0) # YOLO box, only if DRAW_YOLO_BOX = True

SHOW_FPS = True
SHOW_PIXEL_DIAMETER = False   # Adds the circle diameter in pixels to the label (for checking)

# Output directory
OUTPUT_FOLDER = "results"


# =====================================================
# 2. CAMERA THREAD
# =====================================================

class LatestFrameCamera:
    """Continuously reads the camera and keeps only the newest frame."""

    RECONNECT_AFTER_SEC = 3.0   # stream URL only: reopen if no frame for this long

    def __init__(self, camera_index):
        self.camera_index = camera_index
        self.is_stream = isinstance(camera_index, str)
        self.cap = self._open()

        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(
                f"Could not open camera {camera_index}. "
                "Check the connection or change CAMERA_INDEX."
            )

        self.lock = threading.Lock()
        self.frame = None
        self.running = True

        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"[INFO] Camera: {w}x{h} @ {fps:.1f} FPS (reported)")

    def _open(self):
        if self.is_stream:
            # Network stream (ESP32-CAM). DSHOW cannot open URLs, so use FFMPEG.
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.camera_index)
        else:
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.camera_index)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _reader(self):
        last_ok = time.time()
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                last_ok = time.time()
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.005)
                if self.is_stream and time.time() - last_ok > self.RECONNECT_AFTER_SEC:
                    print("[WARNING] Stream lost, reconnecting...")
                    with self.lock:
                        self.frame = None   # never detect on a frozen old frame
                    self.cap.release()
                    time.sleep(1.0)
                    self.cap = self._open()
                    last_ok = time.time()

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

    if diameter_mm < SMALL_MAX_MM:
        return "SMALL"

    if diameter_mm < LARGE_MIN_MM:
        return "MEDIUM"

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
    Returns (annotated_image, total, accepted, rejected, detections).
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
    detections = []   # accepted calamansi: size class + diameter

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
            detections.append({"size": size, "diameter_mm": diameter_mm})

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

            if SHOW_PIXEL_DIAMETER:
                label += f" ({diameter_pixels} px)"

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

    return output, total_detections, accepted_detections, rejected_detections, detections


# =====================================================
# 6. CALIBRATION
# =====================================================

def load_calibration():
    """Loads the saved scale (pixels per cm) if it exists."""
    global PIXELS_PER_CM

    if os.path.exists(CALIBRATION_FILE):
        try:
            with open(CALIBRATION_FILE, "r") as f:
                data = json.load(f)
            PIXELS_PER_CM = float(data["pixels_per_cm"])
            print(f"[INFO] Calibration loaded: {PIXELS_PER_CM:.2f} px/cm")
            return
        except (OSError, ValueError, KeyError) as e:
            print(f"[WARNING] Could not read {CALIBRATION_FILE}: {e}")

    print(f"[WARNING] Using the placeholder scale ({PIXELS_PER_CM:.2f} px/cm). "
          "Run option 3 to calibrate.")


def grab_calibration_frame():
    """Returns a frame to calibrate on (camera snapshot or the static image)."""

    print("\nCalibrate from:")
    print("1. Live camera frame")
    print("2. Static image (IMAGE_PATH)")
    source = input("Select: ").strip()

    if source == "2":
        frame = cv2.imread(IMAGE_PATH)
        if frame is None:
            print(f"[ERROR] Cannot find image: {IMAGE_PATH}")
        return frame

    camera = LatestFrameCamera(CAMERA_INDEX)

    print("Place the ruler in view at the same height as the fruit.")
    print("Press SPACE to freeze the frame, Q to cancel.")

    try:
        while True:
            frame = camera.read()

            if frame is None:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    return None
                continue

            preview = frame.copy()
            cv2.putText(
                preview, "SPACE = freeze | Q = cancel", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA
            )
            cv2.imshow("CALIBRATION", preview)

            key = cv2.waitKey(1) & 0xFF

            if key == 32:
                return frame
            if key in (ord("q"), 27):
                return None
    finally:
        camera.release()
        cv2.destroyAllWindows()


def run_calibration():
    """Click both ends of a known distance; saves pixels-per-cm."""
    global PIXELS_PER_CM

    try:
        frame = grab_calibration_frame()
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        return

    if frame is None:
        print("[INFO] Calibration cancelled.")
        return

    points = []
    window = "CALIBRATION - click both ends of the ruler"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) >= 2:
                points.clear()
            points.append((x, y))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    print("\nClick the two ends of a known distance (e.g. 10 cm on a ruler).")
    print("ENTER = confirm | R = reset points | Q/ESC = cancel")

    confirmed = False

    while True:
        view = frame.copy()

        for p in points:
            cv2.circle(view, p, 5, (0, 0, 255), -1)

        if len(points) == 2:
            cv2.line(view, points[0], points[1], (0, 255, 255), 1)
            dist = float(np.hypot(points[1][0] - points[0][0],
                                  points[1][1] - points[0][1]))
            msg = f"{dist:.1f} px | ENTER = confirm, R = reset"
        else:
            msg = f"Click point {len(points) + 1} of 2"

        cv2.putText(
            view, msg, (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA
        )

        cv2.imshow(window, view)
        key = cv2.waitKey(20) & 0xFF

        if key in (13, 10) and len(points) == 2:
            confirmed = True
            break
        if key == ord("r"):
            points.clear()
        if key in (ord("q"), 27):
            break

    cv2.destroyAllWindows()

    if not confirmed:
        print("[INFO] Calibration cancelled.")
        return

    pixel_distance = float(np.hypot(points[1][0] - points[0][0],
                                    points[1][1] - points[0][1]))

    if pixel_distance < 10:
        print("[ERROR] The two points are too close together.")
        return

    try:
        real_mm = float(input("Real distance between the two points in mm (e.g. 100): ").strip())
        if real_mm <= 0:
            raise ValueError
    except ValueError:
        print("[ERROR] Enter a positive number.")
        return

    pixels_per_cm = pixel_distance / (real_mm / 10.0)

    with open(CALIBRATION_FILE, "w") as f:
        json.dump({
            "pixels_per_cm": pixels_per_cm,
            "reference_mm": real_mm,
            "pixel_distance": pixel_distance
        }, f, indent=2)

    PIXELS_PER_CM = pixels_per_cm

    print(f"\n[OK] {pixel_distance:.1f} px = {real_mm:.1f} mm")
    print(f"[OK] Scale: {pixels_per_cm:.2f} px/cm  (saved to {CALIBRATION_FILE})")


# =====================================================
# 7a. SUSTAINED-SIZE TRIGGER + NOTIFIER
# =====================================================

class SustainedSizeTrigger:
    """
    Fires once when the same size class has been seen continuously for
    HOLD_SECONDS. After firing it stays quiet until the fruit has been
    gone for REARM_SECONDS, so one fruit sends one message.
    With several fruits in view, the largest one is tracked.
    """

    def __init__(self, hold_s, dropout_s, rearm_s):
        self.hold_s = hold_s
        self.dropout_s = dropout_s
        self.rearm_s = rearm_s
        self.fired = False
        self.sent_label = ""
        self.gone_since = None
        self._reset_timer()

    def _reset_timer(self):
        self.size = None
        self.start = None
        self.last_seen = None
        self.diameters = []

    def update(self, detections, now):
        """Call once per frame. Returns None, or {'size', 'diameter_mm'} when it fires."""
        best = max(detections, key=lambda d: d["diameter_mm"]) if detections else None

        if best is None:
            # Ignore short dropouts (YOLO flicker); reset only if truly gone.
            if self.last_seen is not None and now - self.last_seen > self.dropout_s:
                self._reset_timer()
            if self.fired:
                if self.gone_since is None:
                    self.gone_since = now
                elif now - self.gone_since >= self.rearm_s:
                    self.fired = False
                    self.gone_since = None
            return None

        self.gone_since = None
        self.last_seen = now

        if self.fired:
            return None   # already reported this fruit; wait for it to leave

        if best["size"] != self.size:
            # New fruit or size class changed: restart the clock.
            self.size = best["size"]
            self.start = now
            self.diameters = []

        self.diameters.append(best["diameter_mm"])

        if now - self.start >= self.hold_s:
            event = {
                "size": self.size,
                "diameter_mm": float(np.median(self.diameters)),
            }
            self.fired = True
            self.sent_label = self.size
            return event

        return None

    def status(self, now):
        """(text, BGR color) for the on-screen overlay."""
        if self.fired:
            return f"SENT: {self.sent_label}", (0, 255, 0)
        if self.size is not None and self.start is not None:
            return (f"HOLD {self.size}: {now - self.start:.1f}/{self.hold_s:.1f}s",
                    (0, 255, 255))
        return "No calamansi", (200, 200, 200)


class Esp32Notifier:
    """POSTs the result to the ESP32-CAM without blocking detection."""

    def __init__(self, url, timeout):
        self.url = url
        self.timeout = timeout
        print(f"[SEND] Results will be POSTed to {url}")

    def send(self, size, diameter_mm):
        # Example body: CALAMANSI,MEDIUM,27.3
        payload = f"CALAMANSI,{size.replace(' ', '_')},{diameter_mm:.1f}"
        threading.Thread(target=self._post, args=(payload,), daemon=True).start()

    def _post(self, payload):
        req = urllib.request.Request(
            self.url,
            data=payload.encode("utf-8"),
            method="POST",
            headers={"Content-Type": "text/plain"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                print(f"[SEND] '{payload}' -> HTTP {resp.status}")
        except Exception as e:
            print(f"[SEND] FAILED '{payload}': {e}")

    def close(self):
        pass


# =====================================================
# 7. RUN MODES
# =====================================================

def run_static_image(model):

    image = cv2.imread(IMAGE_PATH)

    if image is None:
        print(f"[ERROR] Cannot find image: {IMAGE_PATH}")
        return

    output, total, accepted, rejected, _ = process_frame(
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

    trigger = SustainedSizeTrigger(HOLD_SECONDS, DROPOUT_TOLERANCE_SEC, REARM_SECONDS)
    notifier = Esp32Notifier(ESP32_URL, SEND_TIMEOUT_SEC) if SEND_RESULT else None

    print("[INFO] Live camera started.")
    print("[INFO] Press S to save a snapshot, Q or ESC to exit.")

    try:
        while True:

            frame = camera.read()

            if frame is None:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue

            output, total, accepted, rejected, detections = process_frame(
                model, frame, verbose=False, debug=False
            )

            t_now = time.perf_counter()
            event = trigger.update(detections, t_now)

            if event:
                print(f"[TRIGGER] {event['size']} ({event['diameter_mm']:.1f} mm) "
                      f"sustained for {HOLD_SECONDS:.1f}s")
                if notifier:
                    notifier.send(event["size"], event["diameter_mm"])

            status_text, status_color = trigger.status(t_now)
            cv2.putText(output, status_text, (12, 58), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, status_color, 2, cv2.LINE_AA)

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
        if notifier:
            notifier.close()
        cv2.destroyAllWindows()


# =====================================================
# 8. MAIN
# =====================================================

def main():

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print("\n========================================")
    print("    STRICT CALAMANSI DETECTION SYSTEM")
    print("========================================")
    print("1. Static Image")
    print("2. Live Camera")
    print("3. Calibrate scale (click two points on a ruler)")
    print("Q. Exit")

    choice = input("Select mode: ").strip().lower()

    if choice == "q":
        return

    if choice not in ("1", "2", "3"):
        print("[ERROR] Invalid selection.")
        return

    if choice == "3":
        run_calibration()
        return

    load_calibration()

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