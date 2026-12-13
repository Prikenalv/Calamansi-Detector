
import cv2
import numpy as np
from ultralytics import YOLO

# ======================================
# CONFIGURATION
# ======================================

MODEL_PATH = "C:/Users/Prince/VENVs/Calamansi/.venv/model/object_best.pt"
IMAGE_PATH = "C:/Users/Prince/VENVs/Calamansi/.venv/image/test5.jpg"

PIXELS_PER_CM = 45.0  # Temporary example
CONFIDENCE = 0.50

# ======================================
# LOAD MODEL AND IMAGE
# ======================================

model = YOLO(MODEL_PATH)

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Cannot find image: {IMAGE_PATH}"
    )

output = image.copy()

# ======================================
# DETECT CALAMANSI
# ======================================

results = model.predict(
    image,
    conf=CONFIDENCE,
    verbose=False
)

# ======================================
# PROCESS DETECTED OBJECTS
# ======================================

for result in results:

    for box in result.boxes:

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].cpu().numpy()
        )

        h, w = image.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        # ==================================
        # SEGMENT FRUIT USING GRABCUT
        # ==================================

        ch, cw = crop.shape[:2]

        if ch < 10 or cw < 10:
            continue

        mask = np.zeros((ch, cw), np.uint8)

        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)

        rect = (
            max(1, int(cw * 0.03)),
            max(1, int(ch * 0.03)),
            max(1, int(cw * 0.94)),
            max(1, int(ch * 0.94))
        )

        try:
            cv2.grabCut(
                crop,
                mask,
                rect,
                bg_model,
                fg_model,
                5,
                cv2.GC_INIT_WITH_RECT
            )
        except cv2.error:
            continue

        binary = np.where(
            (mask == cv2.GC_FGD) |
            (mask == cv2.GC_PR_FGD),
            255, 0
        ).astype(np.uint8)

        # Clean segmentation mask
        kernel = np.ones((5, 5), np.uint8)

        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, kernel
        )

        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, kernel
        )

        # ==================================
        # FIND FRUIT CONTOUR
        # ==================================

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            print("No contour detected.")
            continue

        contour = max(
            contours,
            key=cv2.contourArea
        )

        if cv2.contourArea(contour) < 100:
            continue

        # ==================================
        # MINIMUM ENCLOSING CIRCLE
        # ==================================

        (cx, cy), radius = cv2.minEnclosingCircle(
            contour
        )

        center = (
            int(cx + x1),
            int(cy + y1)
        )

        radius = int(radius)

        diameter_pixels = radius * 2

        # ==================================
        # PIXELS TO CENTIMETERS
        # ==================================

        diameter_cm = (
            diameter_pixels / PIXELS_PER_CM
        )

        # ==================================
        # SIZE CLASSIFICATION
        # ==================================

        if diameter_cm < 2.5:
            size = "SMALL"

        elif diameter_cm <= 3.0:
            size = "MEDIUM"

        else:
            size = "LARGE"

        # ==================================
        # DRAW CIRCLE ONLY
        # ==================================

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

        # Measurement label
        label = f"{diameter_cm:.2f} cm | {size}"

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 15, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        print("--------------------------------")
        print(f"Diameter: {diameter_pixels} pixels")
        print(f"Measurement: {diameter_cm:.2f} cm")
        print(f"Classification: {size}")
        print("--------------------------------")

# ======================================
# DISPLAY AND SAVE RESULT
# ======================================

cv2.imwrite(
    "calamansi_result.jpg",
    output
)

cv2.imshow(
    "Calamansi Measurement Result",
    output
)

cv2.waitKey(0)
cv2.destroyAllWindows()
