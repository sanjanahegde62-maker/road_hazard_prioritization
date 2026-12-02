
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
OUTPUT_PATH = "temporal_risk_video.mp4"
CSV_PATH = "temporal_risk_data.csv"
MODEL_PATH = "yolo11n.pt"

CONFIDENCE_THRESHOLD = 0.35
HISTORY_LENGTH = 15
MAX_MISSING_FRAMES = 30

PREDICTION_HORIZON = 1.0
PREDICTION_STEPS = 20
MIN_HISTORY_FOR_PREDICTION = 4

# Temporal confirmation: 3 conflicts among the last 5 observations
CONFIRMATION_WINDOW = 5
MIN_CONFLICT_OBSERVATIONS = 3

ROAD_USER_CLASSES = {0, 1, 2, 3, 5, 7}

MAX_FEATURES = 300
MIN_FEATURES = 10
RANSAC_THRESHOLD = 3.0

# ============================================================
# CAMERA MOTION ESTIMATION
# ============================================================

def estimate_camera_motion(previous_gray, current_gray):

    height, width = previous_gray.shape

    # Prefer features in the upper/background part of the image.
    feature_mask = np.zeros((height, width), dtype=np.uint8)
    feature_mask[:int(height * 0.60), :] = 255

    previous_points = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=MAX_FEATURES,
        qualityLevel=0.01,
        minDistance=10,
        mask=feature_mask,
        blockSize=7
    )

    if previous_points is None:
        return None, 0.0, 0.0, False

    if len(previous_points) < MIN_FEATURES:
        return None, 0.0, 0.0, False

    current_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        previous_points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(
            cv2.TERM_CRITERIA_EPS |
            cv2.TERM_CRITERIA_COUNT,
            30,
            0.01
        )
    )

    if current_points is None or status is None:
        return None, 0.0, 0.0, False

    valid = status.reshape(-1) == 1

    old_points = previous_points.reshape(-1, 2)[valid]
    new_points = current_points.reshape(-1, 2)[valid]

    if len(old_points) < MIN_FEATURES:
        return None, 0.0, 0.0, False

    matrix, inliers = cv2.estimateAffinePartial2D(
        old_points,
        new_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD,
        maxIters=2000,
        confidence=0.99
    )

    if matrix is None or inliers is None:
        return None, 0.0, 0.0, False

    if int(np.sum(inliers)) < MIN_FEATURES:
        return None, 0.0, 0.0, False

    return (
        matrix,
        float(matrix[0, 2]),
        float(matrix[1, 2]),
        True
    )


def transform_point(point, matrix):

    x, y = point
    source = np.array([x, y, 1.0])

    transformed = matrix @ source

    return (
        float(transformed[0]),
        float(transformed[1])
    )


# ============================================================
# TRAJECTORY PREDICTION
# ============================================================

def predict_trajectory(history, current_raw_point):

    if len(history) < MIN_HISTORY_FOR_PREDICTION:
        return None, 0.0, 0.0, 0.0

    times = np.array([p[0] for p in history])
    x_positions = np.array([p[1] for p in history])
    y_positions = np.array([p[2] for p in history])

    velocity_x = float(np.polyfit(times, x_positions, 1)[0])
    velocity_y = float(np.polyfit(times, y_positions, 1)[0])

    motion_rate = math.sqrt(
        velocity_x ** 2 + velocity_y ** 2
    )

    # Approximate future displacement over the prediction horizon.
    future_dx = velocity_x * PREDICTION_HORIZON
    future_dy = velocity_y * PREDICTION_HORIZON

    predicted_point = (
        current_raw_point[0] + future_dx,
        current_raw_point[1] + future_dy
    )

    return predicted_point, velocity_x, velocity_y, motion_rate


def check_path_conflict(current_point, predicted_point, roi):

    if predicted_point is None:
        return "NOT AVAILABLE", None

    current_x, current_y = current_point
    future_x, future_y = predicted_point

    for step in range(1, PREDICTION_STEPS + 1):

        fraction = step / PREDICTION_STEPS

        sample_x = current_x + fraction * (future_x - current_x)
        sample_y = current_y + fraction * (future_y - current_y)

        inside = cv2.pointPolygonTest(
            roi,
            (float(sample_x), float(sample_y)),
            False
        ) >= 0

        if inside:
            return "PREDICTED CONFLICT", (
                int(sample_x),
                int(sample_y)
            )

    return "CLEAR", None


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
    fps = 30

out = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not out.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")

# ============================================================
# RIDER-PATH ROI
# ============================================================

roi = np.array([
    (int(0.28 * width), int(0.50 * height)),
    (int(0.72 * width), int(0.50 * height)),
    (int(0.97 * width), height),
    (int(0.03 * width), height)
], dtype=np.int32)

roi_mask = np.zeros((height, width), dtype=np.uint8)
cv2.fillPoly(roi_mask, [roi], 1)

# ============================================================
# TRACK HISTORIES
# ============================================================

raw_history = defaultdict(
    lambda: deque(maxlen=HISTORY_LENGTH)
)

motion_history = defaultdict(
    lambda: deque(maxlen=HISTORY_LENGTH)
)

# Stores the last five conflict/clear observations per track.
conflict_history = defaultdict(
    lambda: deque(maxlen=CONFIRMATION_WINDOW)
)

track_state = {}
last_seen = {}

previous_gray = None
frame_number = 0

# ============================================================
# CSV SETUP
# ============================================================

csv_file = open(CSV_PATH, "w", newline="")
csv_writer = csv.writer(csv_file)

csv_writer.writerow([
    "frame",
    "timestamp_seconds",
    "track_id",
    "class",
    "confidence",
    "center_x",
    "bottom_center_x",
    "bottom_center_y",
    "anchor_inside_roi",
    "bbox_roi_overlap",
    "area_ratio",
    "priority_score",
    "priority",
    "camera_dx_pixels",
    "camera_dy_pixels",
    "camera_motion_estimated",
    "compensated_velocity_x_pixels_per_second",
    "compensated_velocity_y_pixels_per_second",
    "compensated_motion_rate_pixels_per_second",
    "predicted_x_1s",
    "predicted_y_1s",
    "raw_trajectory_status",
    "conflict_observations_last_5",
    "confirmed_conflict",
    "final_trajectory_status"
])

print("Starting temporal conflict analysis...")

# ============================================================
# MAIN LOOP
# ============================================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1
        timestamp = (frame_number - 1) / fps

        current_gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # ----------------------------------------------------
        # ESTIMATE CAMERA MOTION
        # ----------------------------------------------------

        affine_matrix = None
        camera_dx = 0.0
        camera_dy = 0.0
        camera_success = False

        if previous_gray is not None:

            (
                affine_matrix,
                camera_dx,
                camera_dy,
                camera_success
            ) = estimate_camera_motion(
                previous_gray,
                current_gray
            )

        if not camera_success:

            affine_matrix = np.array([
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0]
            ], dtype=np.float64)

        previous_gray = current_gray.copy()

        # ----------------------------------------------------
        # YOLO OBJECT DETECTION + BYTETRACK
        # ----------------------------------------------------

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

        result = results[0]

        # ----------------------------------------------------
        # DRAW ROI
        # ----------------------------------------------------

        overlay = frame.copy()

        cv2.fillPoly(
            overlay,
            [roi],
            (255, 255, 0)
        )

        frame = cv2.addWeighted(
            overlay,
            0.10,
            frame,
            0.90,
            0
        )

        cv2.polylines(
            frame,
            [roi],
            True,
            (255, 255, 0),
            3
        )

        # ----------------------------------------------------
        # PROCESS DETECTED OBJECTS
        # ----------------------------------------------------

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

                bottom_x = center_x
                bottom_y = y2

                # --------------------------------------------
                # BOUNDING BOX MEASUREMENTS
                # --------------------------------------------

                bx1 = max(0, min(width, x1))
                by1 = max(0, min(height, y1))
                bx2 = max(0, min(width, x2))
                by2 = max(0, min(height, y2))

                box_area = (
                    max(0, bx2 - bx1) *
                    max(0, by2 - by1)
                )

                area_ratio = box_area / (width * height)

                # --------------------------------------------
                # ROI ANCHOR TEST
                # --------------------------------------------

                anchor_inside_roi = (
                    cv2.pointPolygonTest(
                        roi,
                        (float(bottom_x), float(bottom_y)),
                        False
                    ) >= 0
                )

                # --------------------------------------------
                # BOUNDING BOX / ROI OVERLAP
                # --------------------------------------------

                overlap_pixels = 0

                if bx2 > bx1 and by2 > by1:

                    overlap_pixels = int(
                        np.sum(
                            roi_mask[by1:by2, bx1:bx2]
                        )
                    )

                bbox_roi_overlap = (
                    overlap_pixels / box_area
                    if box_area > 0
                    else 0.0
                )

                # --------------------------------------------
                # SPATIAL PRIORITY SCORE
                # --------------------------------------------

                priority_score = 10

                if anchor_inside_roi:
                    priority_score += 35

                if bbox_roi_overlap >= 0.50:
                    priority_score += 20

                elif bbox_roi_overlap >= 0.20:
                    priority_score += 10

                if area_ratio >= 0.04:
                    priority_score += 20

                elif area_ratio >= 0.015:
                    priority_score += 10

                priority_score = min(priority_score, 85)

                if priority_score >= 65:
                    priority = "HIGH"
                    color = (0, 0, 255)

                elif priority_score >= 45:
                    priority = "MEDIUM"
                    color = (0, 165, 255)

                elif priority_score >= 20:
                    priority = "LOW"
                    color = (0, 255, 255)

                else:
                    priority = "NO WARNING"
                    color = (0, 255, 0)

                # --------------------------------------------
                # DEFAULT TRAJECTORY VALUES
                # --------------------------------------------

                velocity_x = 0.0
                velocity_y = 0.0
                motion_rate = 0.0

                predicted_point = None
                conflict_point = None

                raw_status = "NOT AVAILABLE"
                final_status = "NOT AVAILABLE"

                conflict_count = 0
                confirmed_conflict = False

                predicted_x = ""
                predicted_y = ""

                # --------------------------------------------
                # TRACKED OBJECT PROCESSING
                # --------------------------------------------

                if track_id >= 0:

                    last_seen[track_id] = frame_number

                    current_raw_point = (
                        float(bottom_x),
                        float(bottom_y)
                    )

                    state = track_state.get(track_id)

                    # If a track has a gap, reset its histories.
                    if (
                        state is None or
                        state["last_frame"] != frame_number - 1
                    ):

                        compensated_point = current_raw_point

                        raw_history[track_id].clear()
                        motion_history[track_id].clear()
                        conflict_history[track_id].clear()

                    else:

                        previous_raw = state["raw"]
                        previous_compensated = state["compensated"]

                        camera_predicted = transform_point(
                            previous_raw,
                            affine_matrix
                        )

                        residual_x = (
                            current_raw_point[0] -
                            camera_predicted[0]
                        )

                        residual_y = (
                            current_raw_point[1] -
                            camera_predicted[1]
                        )

                        compensated_point = (
                            previous_compensated[0] + residual_x,
                            previous_compensated[1] + residual_y
                        )

                    track_state[track_id] = {
                        "raw": current_raw_point,
                        "compensated": compensated_point,
                        "last_frame": frame_number
                    }

                    raw_history[track_id].append(
                        current_raw_point
                    )

                    motion_history[track_id].append((
                        timestamp,
                        compensated_point[0],
                        compensated_point[1]
                    ))

                    # ----------------------------------------
                    # PREDICT FUTURE POSITION
                    # ----------------------------------------

                    (
                        predicted_point,
                        velocity_x,
                        velocity_y,
                        motion_rate
                    ) = predict_trajectory(
                        motion_history[track_id],
                        current_raw_point
                    )

                    if predicted_point is not None:

                        predicted_x = round(predicted_point[0], 2)
                        predicted_y = round(predicted_point[1], 2)

                    # ----------------------------------------
                    # CHECK PREDICTED PATH
                    # ----------------------------------------

                    if anchor_inside_roi:

                        raw_status = "CURRENTLY IN ROI"

                    elif predicted_point is not None:

                        (
                            raw_status,
                            conflict_point
                        ) = check_path_conflict(
                            current_raw_point,
                            predicted_point,
                            roi
                        )

                    # ----------------------------------------
                    # UPDATE TEMPORAL CONFIRMATION
                    # ----------------------------------------

                    if raw_status == "PREDICTED CONFLICT":

                        conflict_history[track_id].append(True)

                    elif raw_status == "CLEAR":

                        conflict_history[track_id].append(False)

                    else:
                        # Current ROI or unavailable: do not count
                        # as a new predicted conflict observation.
                        # An object already in the ROI is handled separately.
                        pass

                    conflict_count = sum(
                        conflict_history[track_id]
                    )

                    confirmed_conflict = (
                        len(conflict_history[track_id]) ==
                        CONFIRMATION_WINDOW and
                        conflict_count >= MIN_CONFLICT_OBSERVATIONS
                    )

                    # ----------------------------------------
                    # FINAL DISPLAY STATUS
                    # ----------------------------------------

                    if raw_status == "CURRENTLY IN ROI":

                        final_status = "CURRENTLY IN ROI"

                    elif confirmed_conflict:

                        final_status = "CONFIRMED CONFLICT"

                    elif raw_status == "PREDICTED CONFLICT":

                        final_status = "POTENTIAL CONFLICT"

                    elif raw_status == "CLEAR":

                        final_status = "CLEAR"

                    # ----------------------------------------
                    # DRAW TRACK TRAIL
                    # ----------------------------------------

                    trail = np.array(
                        [
                            (int(p[0]), int(p[1]))
                            for p in raw_history[track_id]
                        ],
                        dtype=np.int32
                    )

                    if len(trail) >= 2:

                        cv2.polylines(
                            frame,
                            [trail],
                            False,
                            (255, 0, 255),
                            2
                        )

                    # ----------------------------------------
                    # DRAW PREDICTED POSITION
                    # ----------------------------------------

                    if predicted_point is not None:

                        predicted_pixel = (
                            int(predicted_point[0]),
                            int(predicted_point[1])
                        )

                        cv2.arrowedLine(
                            frame,
                            (bottom_x, bottom_y),
                            predicted_pixel,
                            (255, 255, 0),
                            3,
                            tipLength=0.15
                        )

                        cv2.circle(
                            frame,
                            predicted_pixel,
                            7,
                            (255, 255, 0),
                            -1
                        )

                    # ----------------------------------------
                    # DRAW CONFLICT LOCATION
                    # ----------------------------------------

                    if conflict_point is not None:

                        cv2.circle(
                            frame,
                            conflict_point,
                            10,
                            (0, 0, 255),
                            3
                        )

                    # ----------------------------------------
                    # SAVE CSV ROW
                    # ----------------------------------------

                    csv_writer.writerow([
                        frame_number,
                        round(timestamp, 3),
                        track_id,
                        class_name,
                        round(confidence, 3),
                        center_x,
                        bottom_x,
                        bottom_y,
                        anchor_inside_roi,
                        round(bbox_roi_overlap, 4),
                        round(area_ratio, 5),
                        priority_score,
                        priority,
                        round(camera_dx, 2),
                        round(camera_dy, 2),
                        camera_success,
                        round(velocity_x, 2),
                        round(velocity_y, 2),
                        round(motion_rate, 2),
                        predicted_x,
                        predicted_y,
                        raw_status,
                        conflict_count,
                        confirmed_conflict,
                        final_status
                    ])

                # --------------------------------------------
                # DRAW BOUNDING BOX
                # --------------------------------------------

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.circle(
                    frame,
                    (bottom_x, bottom_y),
                    5,
                    color,
                    -1
                )

                display_id = (
                    str(track_id)
                    if track_id >= 0
                    else "?"
                )

                label = (
                    f"ID:{display_id} "
                    f"{class_name} "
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

                # --------------------------------------------
                # DISPLAY FINAL TRAJECTORY STATUS
                # --------------------------------------------

                status_colors = {
                    "CONFIRMED CONFLICT": (0, 0, 255),
                    "POTENTIAL CONFLICT": (0, 165, 255),
                    "CURRENTLY IN ROI": (0, 165, 255),
                    "CLEAR": (0, 255, 0),
                    "NOT AVAILABLE": (255, 255, 255)
                }

                status_color = status_colors.get(
                    final_status,
                    (255, 255, 255)
                )

                if final_status != "NOT AVAILABLE":

                    status_label = final_status

                    if final_status in (
                        "CONFIRMED CONFLICT",
                        "POTENTIAL CONFLICT"
                    ):
                        status_label += (
                            f" ({conflict_count}/{CONFIRMATION_WINDOW})"
                        )

                    cv2.putText(
                        frame,
                        status_label,
                        (x1, min(y2 + 20, height - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        status_color,
                        2
                    )

        # ----------------------------------------------------
        # REMOVE EXPIRED TRACKS
        # ----------------------------------------------------

        expired_ids = [
            tid
            for tid, last_frame in last_seen.items()
            if frame_number - last_frame > MAX_MISSING_FRAMES
        ]

        for tid in expired_ids:

            raw_history.pop(tid, None)
            motion_history.pop(tid, None)
            conflict_history.pop(tid, None)
            track_state.pop(tid, None)
            last_seen.pop(tid, None)

        # ----------------------------------------------------
        # STATUS OVERLAY
        # ----------------------------------------------------

        camera_status = (
            "Camera motion: ESTIMATED"
            if camera_success
            else "Camera motion: UNAVAILABLE"
        )

        status_color = (
            (0, 255, 0)
            if camera_success
            else (0, 165, 255)
        )

        cv2.putText(
            frame,
            f"Frame: {frame_number}/{total_frames}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            camera_status,
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            status_color,
            2
        )

        cv2.putText(
            frame,
            f"Prediction horizon: {PREDICTION_HORIZON:.1f} sec",
            (20, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Confirmation: {MIN_CONFLICT_OBSERVATIONS}/"
            f"{CONFIRMATION_WINDOW} observations",
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # WRITE AND DISPLAY
        # ----------------------------------------------------

        out.write(frame)

        cv2.imshow(
            "Temporal Road Risk Analysis",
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

print("\nTemporal analysis completed.")
print(f"Video saved: {OUTPUT_PATH}")
print(f"CSV saved: {CSV_PATH}")
