import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

VIDEO_PATH = "test_videos/front.mp4"
OUTPUT_PATH = "front_processed.mp4"

CONFIDENCE_THRESHOLD = 0.35
HIGH_AREA_THRESHOLD = 0.04
MEDIUM_AREA_THRESHOLD = 0.015

ROAD_USERS = {
    "person", "bicycle", "motorcycle",
    "car", "bus", "truck"
}

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Cannot open {VIDEO_PATH}. "
        "Keep it beside detect_road.py."
    )

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if not fps or fps <= 0:
    fps = 20.0

output_path = str(Path(OUTPUT_PATH).resolve())
writer = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")

frame_number = 0
print("Processing video. Press Q to stop early.")

while True:
    success, frame = cap.read()

    if not success:
        break

    frame_number += 1
    h, w = frame.shape[:2]

    path = np.array([
        [int(w * 0.35), int(h * 0.55)],
        [int(w * 0.65), int(h * 0.55)],
        [int(w * 0.95), h - 1],
        [int(w * 0.05), h - 1]
    ], dtype=np.int32)

    cv2.polylines(
        frame, [path], True, (255, 200, 0), 2
    )

    cv2.putText(
        frame, "ESTIMATED RIDER PATH",
        (int(w * 0.36), int(h * 0.53)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (255, 200, 0), 2
    )

    results = model.predict(
        frame,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )

    high_count = 0
    low_count = 0
    object_count = 0

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        label = model.names[class_id]
        confidence = float(box.conf[0])

        if label not in ROAD_USERS:
            continue

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))

        box_area = max(0, x2 - x1) * max(0, y2 - y1)
        area_ratio = box_area / (w * h)

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        bottom_inside = cv2.pointPolygonTest(
            path, (float(center_x), float(y2)), False
        ) >= 0

        center_inside = cv2.pointPolygonTest(
            path, (float(center_x), float(center_y)), False
        ) >= 0

        in_path = bottom_inside or center_inside

        score = 0
        reasons = []

        if in_path:
            score += 50
            reasons.append("in estimated path")

        if area_ratio >= HIGH_AREA_THRESHOLD:
            score += 30
            reasons.append("large in image")
        elif area_ratio >= MEDIUM_AREA_THRESHOLD:
            score += 15
            reasons.append("medium in image")
        else:
            reasons.append("small in image")

        score += 10
        reasons.append("road user")

        if score >= 70:
            priority = "HIGH"
            color = (0, 0, 255)
            high_count += 1
        elif score >= 50:
            priority = "LOW"
            color = (0, 165, 255)
            low_count += 1
        else:
            priority = "NO WARNING"
            color = (0, 200, 0)

        object_count += 1

        cv2.rectangle(
            frame, (x1, y1), (x2, y2), color, 2
        )

        label_text = (
            f"{label} {confidence:.2f} | "
            f"{priority} {score}"
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.48
        thickness = 1

        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, font, font_scale, thickness
        )

        label_y = y1 - 6

        if label_y - text_h - baseline < 0:
            label_y = min(h - baseline - 2, y1 + text_h + 8)

        label_top = max(0, label_y - text_h - baseline)
        label_right = min(w - 1, x1 + text_w + 8)

        cv2.rectangle(
            frame,
            (x1, label_top),
            (label_right, label_y + baseline),
            color,
            -1
        )

        cv2.putText(
            frame,
            label_text,
            (x1 + 4, label_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

        print(
            f"Frame {frame_number}: {label}, "
            f"score={score}, priority={priority}; "
            f"reason: {', '.join(reasons)}"
        )

    cv2.rectangle(
        frame, (10, 10), (285, 105), (35, 35, 35), -1
    )

    cv2.putText(
        frame, f"Objects: {object_count}",
        (22, 35), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 2
    )

    cv2.putText(
        frame, f"High priority: {high_count}",
        (22, 62), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (0, 0, 255), 2
    )

    cv2.putText(
        frame, f"Low priority: {low_count}",
        (22, 89), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (0, 165, 255), 2
    )

    writer.write(frame)
    cv2.imshow("Context-Aware Road Hazard Prioritization", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Stopped early by user.")
        break

cap.release()
writer.release()
cv2.destroyAllWindows()

print(f"\nProcessed {frame_number} frames.")
print(f"Saved output video to: {output_path}")