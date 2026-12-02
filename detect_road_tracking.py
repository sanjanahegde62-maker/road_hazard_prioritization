
import cv2
from ultralytics import YOLO
import os

# Configuration
VIDEO_PATH = "test_videos/front.mp4"
OUTPUT_PATH = "tracked_front_video.mp4"
MODEL_PATH = "yolo11n.pt"

CONFIDENCE_THRESHOLD = 0.35

# COCO classes representing road users
ROAD_USER_CLASSES = {
    0,  # person
    1,  # bicycle
    2,  # car
    3,  # motorcycle
    5,  # bus
    7   # truck
}

# Load YOLO model
print("Loading YOLO model...")
model = YOLO(MODEL_PATH)

# Check input video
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

# Output video writer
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

# Rider-path region of interest
roi = [
    (int(0.35 * width), int(0.55 * height)),
    (int(0.65 * width), int(0.55 * height)),
    (int(0.95 * width), height),
    (int(0.05 * width), height)
]

roi_contour = __import__("numpy").array(roi, dtype="int32")

frame_number = 0

print("Starting ByteTrack object tracking...")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        # Detect and track objects across consecutive frames
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

        result = results[0]

        # Draw rider-path ROI
        cv2.polylines(
            frame,
            [roi_contour],
            True,
            (255, 255, 0),
            2
        )

        if result.boxes is not None:
            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                confidence = float(box.conf[0])
                class_id = int(box.cls[0])

                class_name = model.names[class_id]

                # Retrieve tracking ID
                track_id = -1

                if box.id is not None:
                    track_id = int(box.id[0])

                # Calculate bounding-box centre
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)

                # Calculate relative bounding-box area
                box_area = max(0, x2 - x1) * max(0, y2 - y1)
                frame_area = width * height

                area_ratio = box_area / frame_area

                # Check whether object centre lies inside ROI
                inside_roi = (
                    cv2.pointPolygonTest(
                        roi_contour,
                        (float(center_x), float(center_y)),
                        False
                    ) >= 0
                )

                # Priority scoring algorithm
                priority_score = 0

                if inside_roi:
                    priority_score += 50

                if area_ratio >= 0.04:
                    priority_score += 30
                elif area_ratio >= 0.015:
                    priority_score += 15

                if class_id in ROAD_USER_CLASSES:
                    priority_score += 10

                # Assign priority level
                if priority_score >= 70:
                    priority = "HIGH"
                    color = (0, 0, 255)

                elif priority_score >= 50:
                    priority = "LOW"
                    color = (0, 165, 255)

                else:
                    priority = "NO WARNING"
                    color = (0, 255, 0)

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # Display tracking ID and priority
                if track_id >= 0:
                    label = (
                        f"ID:{track_id} {class_name} "
                        f"{confidence:.2f} "
                        f"{priority} {priority_score}"
                    )
                else:
                    label = (
                        f"ID:? {class_name} "
                        f"{confidence:.2f} "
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

                # Draw object centre
                cv2.circle(
                    frame,
                    (center_x, center_y),
                    4,
                    color,
                    -1
                )

        # Display frame number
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

        cv2.imshow("YOLO + ByteTrack Road User Tracking", frame)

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
    cv2.destroyAllWindows()

print("Tracking process completed.")
print(f"Output saved as: {OUTPUT_PATH}")
