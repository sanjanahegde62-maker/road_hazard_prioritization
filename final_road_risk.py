import cv2
import csv
import os
import math
import numpy as np

from collections import defaultdict, deque
from ultralytics import YOLO

# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = "test_videos/front.mp4"
OUTPUT_PATH = "final_risk_video.mp4"
CSV_PATH = "final_risk_data.csv"
MODEL_PATH = "yolo11n.pt"

CONFIDENCE_THRESHOLD = 0.35
HISTORY_LENGTH = 15
MAX_MISSING_FRAMES = 30

PREDICTION_HORIZON = 1.0
PREDICTION_STEPS = 20
MIN_HISTORY_FOR_PREDICTION = 5

CONFIRMATION_WINDOW = 5
MIN_CONFLICT_OBSERVATIONS = 3

ROAD_USER_CLASSES = {0, 1, 2, 3, 5, 7}

MAX_FEATURES = 500
MIN_FEATURES = 15
MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.35
RANSAC_THRESHOLD = 2.5
MAX_REPROJECTION_ERROR = 3.5

# ============================================================
# CAMERA MOTION ESTIMATION
# ============================================================

def estimate_camera_motion(previous_gray, current_gray):
    """Estimate previous-frame -> current-frame global affine motion."""
    height, width = previous_gray.shape

    # Use the upper 65% to reduce contamination from nearby road users.
    feature_mask = np.zeros((height, width), dtype=np.uint8)
    feature_mask[:int(height * 0.65), :] = 255

    previous_points = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=MAX_FEATURES,
        qualityLevel=0.01,
        minDistance=8,
        mask=feature_mask,
        blockSize=7
    )

    if previous_points is None or len(previous_points) < MIN_FEATURES:
        return None, 0.0, 0.0, 0, 0.0, 0.0, False

    current_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        previous_points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            30,
            0.01
        )
    )

    if current_points is None or status is None:
        return None, 0.0, 0.0, 0, 0.0, 0.0, False

    valid = status.reshape(-1) == 1
    old_points = previous_points.reshape(-1, 2)[valid]
    new_points = current_points.reshape(-1, 2)[valid]

    if len(old_points) < MIN_FEATURES:
        return None, 0.0, 0.0, 0, 0.0, 0.0, False

    matrix, inliers = cv2.estimateAffinePartial2D(
        old_points,
        new_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD,
        maxIters=3000,
        confidence=0.99,
        refineIters=10
    )

    if matrix is None or inliers is None:
        return None, 0.0, 0.0, 0, 0.0, 0.0, False

    inlier_mask = inliers.reshape(-1).astype(bool)
    inlier_count = int(np.sum(inlier_mask))
    inlier_ratio = inlier_count / max(1, len(old_points))

    if inlier_count < MIN_INLIERS or inlier_ratio < MIN_INLIER_RATIO:
        return None, 0.0, 0.0, inlier_count, inlier_ratio, 0.0, False

    predicted = cv2.transform(
        old_points.reshape(-1, 1, 2),
        matrix
    ).reshape(-1, 2)

    errors = np.linalg.norm(predicted[inlier_mask] - new_points[inlier_mask], axis=1)
    median_error = float(np.median(errors)) if len(errors) else float("inf")

    if not np.isfinite(median_error) or median_error > MAX_REPROJECTION_ERROR:
        return None, 0.0, 0.0, inlier_count, inlier_ratio, 0.0, False

    return (
        matrix.astype(np.float64),
        float(matrix[0, 2]),
        float(matrix[1, 2]),
        inlier_count,
        inlier_ratio,
        median_error,
        True
    )


def apply_affine(point, matrix):
    """Apply a 2x3 affine transform to one (x,y) point."""
    p = np.array([point[0], point[1], 1.0], dtype=np.float64)
    q = matrix @ p
    return float(q[0]), float(q[1])


def transform_polygon(points, matrix):
    transformed = []
    for point in points:
        transformed.append(apply_affine(point, matrix))
    return np.array(transformed, dtype=np.float32)


def point_inside_polygon(point, polygon):
    return cv2.pointPolygonTest(
        polygon.astype(np.float32),
        (float(point[0]), float(point[1])),
        False
    ) >= 0


def check_path_conflict(current_point, predicted_point, stabilized_roi):
    if predicted_point is None:
        return "NOT AVAILABLE", None

    x0, y0 = current_point
    x1, y1 = predicted_point

    for step in range(1, PREDICTION_STEPS + 1):
        fraction = step / PREDICTION_STEPS
        sample = (
            x0 + fraction * (x1 - x0),
            y0 + fraction * (y1 - y0)
        )
        if point_inside_polygon(sample, stabilized_roi):
            return "PREDICTED CONFLICT", sample

    return "CLEAR", None


def predict_trajectory(history, current_stabilized_point):
    if len(history) < MIN_HISTORY_FOR_PREDICTION:
        return None, 0.0, 0.0, 0.0

    times = np.asarray([p[0] for p in history], dtype=np.float64)
    xs = np.asarray([p[1] for p in history], dtype=np.float64)
    ys = np.asarray([p[2] for p in history], dtype=np.float64)

    # Center time values to improve numerical conditioning.
    centered_times = times - times[-1]
    vx = float(np.polyfit(centered_times, xs, 1)[0])
    vy = float(np.polyfit(centered_times, ys, 1)[0])

    rate = math.hypot(vx, vy)
    predicted = (
        current_stabilized_point[0] + vx * PREDICTION_HORIZON,
        current_stabilized_point[1] + vy * PREDICTION_HORIZON
    )
    return predicted, vx, vy, rate


def priority_from_measurements(anchor_inside, overlap, area_ratio):
    score = 10
    if anchor_inside:
        score += 35
    if overlap >= 0.50:
        score += 20
    elif overlap >= 0.20:
        score += 10
    if area_ratio >= 0.04:
        score += 20
    elif area_ratio >= 0.015:
        score += 10

    score = min(score, 85)

    if score >= 65:
        return score, "HIGH", (0, 0, 255)
    if score >= 45:
        return score, "MEDIUM", (0, 165, 255)
    if score >= 20:
        return score, "LOW", (0, 255, 255)
    return score, "NO WARNING", (0, 255, 0)


# ============================================================
# LOAD MODEL AND VIDEO
# ============================================================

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
    fps = 30.0

out = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)
if not out.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")

# ROI is defined in the original camera image. It is transformed into
# the stabilized coordinate system on every frame before path testing.
roi = np.array([
    (int(0.28 * width), int(0.50 * height)),
    (int(0.72 * width), int(0.50 * height)),
    (int(0.97 * width), height - 1),
    (int(0.03 * width), height - 1)
], dtype=np.float32)

roi_mask = np.zeros((height, width), dtype=np.uint8)
cv2.fillPoly(roi_mask, [roi.astype(np.int32)], 1)

raw_history = defaultdict(lambda: deque(maxlen=HISTORY_LENGTH))
stabilized_history = defaultdict(lambda: deque(maxlen=HISTORY_LENGTH))
conflict_history = defaultdict(lambda: deque(maxlen=CONFIRMATION_WINDOW))
last_seen = {}

# Cumulative affine maps stabilized coordinates -> current image coordinates.
cumulative_transform = np.eye(3, dtype=np.float64)
previous_gray = None
frame_number = 0
camera_reset_count = 0

csv_file = open(CSV_PATH, "w", newline="", encoding="utf-8")
csv_writer = csv.writer(csv_file)
csv_writer.writerow([
    "frame", "timestamp_seconds", "track_id", "class", "confidence",
    "center_x", "bottom_center_x", "bottom_center_y",
    "anchor_inside_roi", "bbox_roi_overlap", "area_ratio",
    "priority_score", "priority",
    "camera_dx_pixels", "camera_dy_pixels",
    "camera_motion_estimated", "camera_inlier_count",
    "camera_inlier_ratio", "camera_median_reprojection_error",
    "stabilized_x", "stabilized_y",
    "stabilized_velocity_x_pixels_per_second",
    "stabilized_velocity_y_pixels_per_second",
    "stabilized_motion_rate_pixels_per_second",
    "predicted_stabilized_x_1s", "predicted_stabilized_y_1s",
    "raw_trajectory_status", "conflict_observations_last_5",
    "confirmed_conflict", "final_trajectory_status"
])

print("Starting stabilized temporal road-risk analysis...")
print(f"Input: {VIDEO_PATH}")
print(f"Output video: {OUTPUT_PATH}")
print(f"Output CSV: {CSV_PATH}")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1
        timestamp = (frame_number - 1) / fps
        current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        affine = np.eye(2, 3, dtype=np.float64)
        camera_dx = 0.0
        camera_dy = 0.0
        inlier_count = 0
        inlier_ratio = 0.0
        median_error = 0.0
        camera_success = False

        if previous_gray is not None:
            (
                estimated_affine, camera_dx, camera_dy,
                inlier_count, inlier_ratio, median_error, camera_success
            ) = estimate_camera_motion(previous_gray, current_gray)

            if camera_success:
                affine = estimated_affine
                step_transform = np.eye(3, dtype=np.float64)
                step_transform[:2, :] = affine
                cumulative_transform = step_transform @ cumulative_transform
            else:
                # A failed inter-frame transform breaks the coordinate chain.
                # Start a new local stabilization segment and clear old histories.
                cumulative_transform = np.eye(3, dtype=np.float64)
                raw_history.clear()
                stabilized_history.clear()
                conflict_history.clear()
                last_seen.clear()
                camera_reset_count += 1

        previous_gray = current_gray.copy()

        # inlier_ratio is measured against the actual valid optical-flow
        # correspondences used by RANSAC, not the configured feature cap.

        inverse_transform = np.linalg.inv(cumulative_transform)
        stabilized_roi = transform_polygon(roi, inverse_transform[:2, :])

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )
        result = results[0]

        # Draw current-frame ROI for visual reference.
        overlay = frame.copy()
        cv2.fillPoly(overlay, [roi.astype(np.int32)], (255, 255, 0))
        frame = cv2.addWeighted(overlay, 0.10, frame, 0.90, 0)
        cv2.polylines(frame, [roi.astype(np.int32)], True, (255, 255, 0), 3)

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])
                if class_id not in ROAD_USER_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                confidence = float(box.conf[0])
                class_name = model.names[class_id]
                track_id = int(box.id[0]) if box.id is not None else -1

                center_x = int((x1 + x2) / 2)
                bottom_x, bottom_y = center_x, y2

                bx1 = max(0, min(width, x1))
                by1 = max(0, min(height, y1))
                bx2 = max(0, min(width, x2))
                by2 = max(0, min(height, y2))

                box_area = max(0, bx2 - bx1) * max(0, by2 - by1)
                area_ratio = box_area / float(width * height)

                anchor_inside_roi = point_inside_polygon(
                    (bottom_x, bottom_y), roi
                )

                overlap_pixels = 0
                if bx2 > bx1 and by2 > by1:
                    overlap_pixels = int(np.sum(roi_mask[by1:by2, bx1:bx2]))
                bbox_roi_overlap = (
                    overlap_pixels / box_area if box_area > 0 else 0.0
                )

                priority_score, priority, color = priority_from_measurements(
                    anchor_inside_roi, bbox_roi_overlap, area_ratio
                )

                velocity_x = velocity_y = motion_rate = 0.0
                predicted_stabilized = None
                conflict_point_stabilized = None
                raw_status = "NOT AVAILABLE"
                final_status = "NOT AVAILABLE"
                conflict_count = 0
                confirmed_conflict = False
                predicted_x = predicted_y = ""

                if track_id >= 0:
                    last_seen[track_id] = frame_number
                    raw_point = (float(bottom_x), float(bottom_y))

                    # Map current image point into the stabilized coordinate frame.
                    stabilized_point = apply_affine(
                        raw_point, inverse_transform[:2, :]
                    )

                    raw_history[track_id].append(raw_point)
                    stabilized_history[track_id].append(
                        (timestamp, stabilized_point[0], stabilized_point[1])
                    )

                    (
                        predicted_stabilized,
                        velocity_x, velocity_y, motion_rate
                    ) = predict_trajectory(
                        stabilized_history[track_id], stabilized_point
                    )

                    if anchor_inside_roi:
                        raw_status = "CURRENTLY IN ROI"
                    elif predicted_stabilized is not None:
                        raw_status, conflict_point_stabilized = check_path_conflict(
                            stabilized_point, predicted_stabilized, stabilized_roi
                        )

                    if raw_status == "PREDICTED CONFLICT":
                        conflict_history[track_id].append(True)
                    elif raw_status == "CLEAR":
                        conflict_history[track_id].append(False)

                    conflict_count = sum(conflict_history[track_id])
                    confirmed_conflict = (
                        len(conflict_history[track_id]) == CONFIRMATION_WINDOW
                        and conflict_count >= MIN_CONFLICT_OBSERVATIONS
                    )

                    if raw_status == "CURRENTLY IN ROI":
                        final_status = "CURRENTLY IN ROI"
                    elif confirmed_conflict:
                        final_status = "CONFIRMED CONFLICT"
                    elif raw_status == "PREDICTED CONFLICT":
                        final_status = "POTENTIAL CONFLICT"
                    elif raw_status == "CLEAR":
                        final_status = "CLEAR"

                    # Convert stabilized prediction back to current image coordinates
                    # for display. This keeps the visual arrow aligned with the frame.
                    if predicted_stabilized is not None:
                        predicted_current = apply_affine(
                            predicted_stabilized, cumulative_transform[:2, :]
                        )
                        predicted_pixel = (
                            int(round(predicted_current[0])),
                            int(round(predicted_current[1]))
                        )
                        cv2.arrowedLine(
                            frame, (bottom_x, bottom_y), predicted_pixel,
                            (255, 255, 0), 2, tipLength=0.15
                        )
                        cv2.circle(frame, predicted_pixel, 6, (255, 255, 0), -1)
                        predicted_x = round(predicted_stabilized[0], 2)
                        predicted_y = round(predicted_stabilized[1], 2)

                    if conflict_point_stabilized is not None:
                        conflict_current = apply_affine(
                            conflict_point_stabilized, cumulative_transform[:2, :]
                        )
                        cv2.circle(
                            frame,
                            (int(round(conflict_current[0])),
                             int(round(conflict_current[1]))),
                            9, (0, 0, 255), 3
                        )

                    trail = np.array(
                        [(int(p[0]), int(p[1])) for p in raw_history[track_id]],
                        dtype=np.int32
                    )
                    if len(trail) >= 2:
                        cv2.polylines(frame, [trail], False, (255, 0, 255), 2)

                    csv_writer.writerow([
                        frame_number, round(timestamp, 3), track_id, class_name,
                        round(confidence, 3), center_x, bottom_x, bottom_y,
                        anchor_inside_roi, round(bbox_roi_overlap, 4),
                        round(area_ratio, 5), priority_score, priority,
                        round(camera_dx, 2), round(camera_dy, 2),
                        camera_success, inlier_count, round(inlier_ratio, 4),
                        round(median_error, 3),
                        round(stabilized_point[0], 2),
                        round(stabilized_point[1], 2),
                        round(velocity_x, 2), round(velocity_y, 2),
                        round(motion_rate, 2),
                        predicted_x, predicted_y, raw_status, conflict_count,
                        confirmed_conflict, final_status
                    ])

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, (bottom_x, bottom_y), 5, color, -1)

                display_id = str(track_id) if track_id >= 0 else "?"
                label = f"ID:{display_id} {class_name} {priority} {priority_score}"
                cv2.putText(
                    frame, label, (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )

                if final_status != "NOT AVAILABLE":
                    status_color = {
                        "CONFIRMED CONFLICT": (0, 0, 255),
                        "POTENTIAL CONFLICT": (0, 165, 255),
                        "CURRENTLY IN ROI": (0, 165, 255),
                        "CLEAR": (0, 255, 0)
                    }.get(final_status, (255, 255, 255))

                    label_status = final_status
                    if final_status in ("CONFIRMED CONFLICT", "POTENTIAL CONFLICT"):
                        label_status += f" ({conflict_count}/{CONFIRMATION_WINDOW})"

                    cv2.putText(
                        frame, label_status,
                        (x1, min(y2 + 20, height - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 2
                    )

        expired_ids = [
            tid for tid, last_frame in last_seen.items()
            if frame_number - last_frame > MAX_MISSING_FRAMES
        ]
        for tid in expired_ids:
            raw_history.pop(tid, None)
            stabilized_history.pop(tid, None)
            conflict_history.pop(tid, None)
            last_seen.pop(tid, None)

        camera_status = (
            "Camera motion: ESTIMATED"
            if camera_success or frame_number == 1
            else "Camera motion: RESET / UNAVAILABLE"
        )
        status_color = (
            (0, 255, 0)
            if camera_success or frame_number == 1
            else (0, 165, 255)
        )

        cv2.putText(
            frame, f"Frame: {frame_number}/{total_frames}",
            (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )
        cv2.putText(
            frame, camera_status, (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2
        )
        cv2.putText(
            frame, f"Prediction horizon: {PREDICTION_HORIZON:.1f} sec",
            (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
        )
        cv2.putText(
            frame, f"Camera resets: {camera_reset_count}",
            (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
        )

        out.write(frame)
        cv2.imshow("Stabilized Temporal Road Risk Analysis", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Processing stopped by user.")
            break

        if frame_number % 100 == 0:
            print(f"Processed {frame_number}/{total_frames} frames")

finally:
    cap.release()
    out.release()
    csv_file.close()
    cv2.destroyAllWindows()

print("\nStabilized temporal analysis completed.")
print(f"Video saved: {OUTPUT_PATH}")
print(f"CSV saved: {CSV_PATH}")
print(f"Camera-motion resets: {camera_reset_count}")
