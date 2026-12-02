
import cv2
import csv
import os
import math
import numpy as np
from collections import defaultdict, deque
from ultralytics import YOLO

# Configuration
VIDEO_PATH = "test_videos/front.mp4"
OUTPUT_PATH = "improved_motion_front_video.mp4"
CSV_PATH = "improved_motion_data.csv"
MODEL_PATH = "yolo11n.pt"

CONFIDENCE_THRESHOLD = 0.35
HISTORY_LENGTH = 15
MAX_MISSING_FRAMES = 30

ROAD_USER_CLASSES = {0, 1, 2, 3, 5, 7}

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)

if not os.path.exists(VIDEO_PATH):
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open input video.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    fps = 30

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")

# Wider perspective-based rider-path ROI
roi = np.array([
    (int(0.28 * width), int(0.50 * height)),
    (int(0.72 * width), int(0.50 * height)),
    (int(0.97 * width), height),
    (int(0.03 * width), height)
], dtype=np.int32)

track_history = defaultdict(
    lambda: deque(maxlen=HISTORY_LENGTH)
)

last_seen = {}

frame_number = 0

csv_file = open(CSV_PATH, "w", newline="")
csv_writer = csv.writer(csv_file)

csv_writer.writerow([
    "frame",
    "timestamp_seconds",
    "track_id",
    "class",
    "confidence",
    "center_x",
    "center_y",
    "inside_roi",
    "area_ratio",
    "priority_score",
    "priority",
    "velocity_x_pixels_per_second",
    "velocity_y_pixels_per_second",
    "motion_rate_pixels_per_second"
])

print("Starting improved road-user analysis...")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1
        timestamp = (frame_number - 1) / fps

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

        result = results[0]

        # Draw rider-path region
        overlay = frame.copy()

        cv2.fillPoly(
            overlay,
            [roi],
            (255, 255, 0)
        )

        frame = cv2.addWeighted(
            overlay, 0.10,
            frame, 0.90,
            0
        )

        cv2.polylines(
            frame,
            [roi],
            True,
            (255, 255, 0),
            3
        )

        if result.boxes is not None:
            for box in result.boxes:

                class_id = int(box.cls[0])

                if class_id not in ROAD_USER_CLASSES:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                confidence = float(box.conf[0])
                class_name = model.names[class_id]

                track_id = -1

                if box.id is not None:
                    track_id = int(box.id[0])

                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)

                box_area = max(0, x2 - x1) * max(0, y2 - y1)
                area_ratio = box_area / (width * height)

                inside_roi = (
                    cv2.pointPolygonTest(
                        roi,
                        (float(center_x), float(center_y)),
                        False
                    ) >= 0
                )

                # Improved spatial priority score
                priority_score = 10

                if inside_roi:
                    priority_score += 40

                if area_ratio >= 0.04:
                    priority_score += 30
                elif area_ratio >= 0.015:
                    priority_score += 20

                # Three priority levels
                if priority_score >= 70:
                    priority = "HIGH"
                    color = (0, 0, 255)

                elif priority_score >= 40:
                    priority = "MEDIUM"
                    color = (0, 165, 255)

                elif priority_score >= 20:
                    priority = "LOW"
                    color = (0, 255, 255)

                else:
                    priority = "NO WARNING"
                    color = (0, 255, 0)

                velocity_x = 0.0
                velocity_y = 0.0
                motion_rate = 0.0

                if track_id >= 0:

                    last_seen[track_id] = frame_number

                    history = track_history[track_id]

                    history.append((
                        timestamp,
                        center_x,
                        center_y
                    ))

                    # Estimate motion using linear regression
                    if len(history) >= 3:

                        times = np.array(
                            [point[0] for point in history]
                        )

                        x_positions = np.array(
                            [point[1] for point in history]
                        )

                        y_positions = np.array(
                            [point[2] for point in history]
                        )

                        velocity_x = float(
                            np.polyfit(
                                times,
                                x_positions,
                                1
                            )[0]
                        )

                        velocity_y = float(
                            np.polyfit(
                                times,
                                y_positions,
                                1
                            )[0]
                        )

                        motion_rate = math.sqrt(
                            velocity_x ** 2 +
                            velocity_y ** 2
                        )

                    # Draw movement trail
                    points = np.array(
                        [
                            (point[1], point[2])
                            for point in history
                        ],
                        dtype=np.int32
                    )

                    if len(points) >= 2:
                        cv2.polylines(
                            frame,
                            [points],
                            False,
                            (255, 0, 255),
                            2
                        )

                    csv_writer.writerow([
                        frame_number,
                        round(timestamp, 3),
                        track_id,
                        class_name,
                        round(confidence, 3),
                        center_x,
                        center_y,
                        inside_roi,
                        round(area_ratio, 5),
                        priority_score,
                        priority,
                        round(velocity_x, 2),
                        round(velocity_y, 2),
                        round(motion_rate, 2)
                    ])

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.circle(
                    frame,
                    (center_x, center_y),
                    4,
                    color,
                    -1
                )

                label = (
                    f"ID:{track_id if track_id >= 0 else '?'} "
                    f"{class_name} {confidence:.2f} "
                    f"{priority} {priority_score}"
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                if track_id >= 0 and len(track_history[track_id]) >= 3:
                    motion_label = (
                        f"Motion: {motion_rate:.1f} px/s"
                    )

                    cv2.putText(
                        frame,
                        motion_label,
                        (x1, min(y2 + 20, height - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1
                    )

        # Remove stale tracking histories
        expired_ids = [
            tid for tid, last_frame in last_seen.items()
            if frame_number - last_frame > MAX_MISSING_FRAMES
        ]

        for tid in expired_ids:
            track_history.pop(tid, None)
            last_seen.pop(tid, None)

        cv2.putText(
            frame,
            f"Frame: {frame_number}/{total_frames}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        out.write(frame)

        cv2.imshow(
            "Improved Road Hazard Prioritization",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Processing stopped by user.")
            break

        if frame_number % 100 == 0:
            print(
                f"Processed {frame_number}/{total_frames} frames"
            )

finally:
    cap.release()
    out.release()
    csv_file.close()
    cv2.destroyAllWindows()

print("\nAnalysis completed.")
print(f"Video saved: {OUTPUT_PATH}")
print(f"CSV saved: {CSV_PATH}")
