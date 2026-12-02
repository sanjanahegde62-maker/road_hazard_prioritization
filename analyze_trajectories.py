
import csv
import cv2
import numpy as np
from collections import defaultdict

INPUT_CSV = "context_aware_risk_data.csv"
VIDEO_PATH = "test_videos/front.mp4"
OUTPUT_CSV = "trajectory_predictions.csv"

PREDICTION_SECONDS = 1.0
MIN_OBSERVATIONS = 5
HISTORY_LIMIT = 12

# Read video dimensions to construct the same forward ROI.
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

roi = np.array([
    (int(0.28 * width), int(0.50 * height)),
    (int(0.72 * width), int(0.50 * height)),
    (int(0.97 * width), height),
    (int(0.03 * width), height)
], dtype=np.int32)

# Read detections and group observations by tracked object.
tracks = defaultdict(list)

with open(INPUT_CSV, newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        tracks[row["track_id"]].append({
            "time": float(row["timestamp_seconds"]),
            "x": float(row["bottom_center_x"]),
            "y": float(row["bottom_center_y"]),
            "class": row["class"],
            "score": int(row["priority_score"]),
            "priority": row["priority"]
        })

results = []

for track_id, observations in tracks.items():
    observations.sort(key=lambda p: p["time"])
    history = observations[-HISTORY_LIMIT:]

    latest = history[-1]
    result = {
        "track_id": track_id,
        "class": latest["class"],
        "observations": len(history),
        "current_priority": latest["priority"],
        "current_score": latest["score"],
        "predicted_x_1s": "",
        "predicted_y_1s": "",
        "predicted_roi_intersection": "UNKNOWN",
        "predicted_conflict_time": "",
        "trajectory_status": "INSUFFICIENT_HISTORY"
    }

    if len(history) < MIN_OBSERVATIONS:
        results.append(result)
        continue

    times = np.array([p["time"] for p in history])
    xs = np.array([p["x"] for p in history])
    ys = np.array([p["y"] for p in history])

    # Fit x(t) and y(t) using least-squares linear regression.
    relative_times = times - times[-1]

    if times[-1] - times[0] < 0.25:
        results.append(result)
        continue

    vx, x_intercept = np.polyfit(relative_times, xs, 1)
    vy, y_intercept = np.polyfit(relative_times, ys, 1)

    predicted_x = x_intercept + vx * PREDICTION_SECONDS
    predicted_y = y_intercept + vy * PREDICTION_SECONDS

    result["predicted_x_1s"] = round(predicted_x, 2)
    result["predicted_y_1s"] = round(predicted_y, 2)

    # Sample the predicted path every 0.2 seconds.
    conflict_time = None

    for future_time in np.arange(0.2, PREDICTION_SECONDS + 0.01, 0.2):
        x = x_intercept + vx * future_time
        y = y_intercept + vy * future_time

        inside = cv2.pointPolygonTest(
            roi, (float(x), float(y)), False
        ) >= 0

        if inside:
            conflict_time = round(float(future_time), 2)
            break

    if conflict_time is not None:
        result["predicted_roi_intersection"] = "YES"
        result["predicted_conflict_time"] = conflict_time
        result["trajectory_status"] = "POTENTIAL_PATH_CONFLICT"
    else:
        result["predicted_roi_intersection"] = "NO"
        result["trajectory_status"] = "NO_PREDICTED_ROI_INTERSECTION"

    results.append(result)

# Save one prediction summary per track ID.
fieldnames = list(results[0].keys()) if results else []

with open(OUTPUT_CSV, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    if fieldnames:
        writer.writeheader()
        writer.writerows(results)

print("Trajectory analysis completed!")
print(f"Unique tracks analysed: {len(results)}")
print(f"Results saved to: {OUTPUT_CSV}")

conflicts = sum(
    r["predicted_roi_intersection"] == "YES" for r in results
)
insufficient = sum(
    r["trajectory_status"] == "INSUFFICIENT_HISTORY" for r in results
)

print(f"Potential ROI conflicts: {conflicts}")
print(f"Tracks with insufficient history: {insufficient}")
