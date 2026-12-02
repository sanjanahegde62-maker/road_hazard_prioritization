
import csv

VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080

with open("trajectory_predictions.csv", newline="") as file:
    rows = list(csv.DictReader(file))

valid = []
outside = []
unknown = []

for row in rows:
    if row["trajectory_status"] == "INSUFFICIENT_HISTORY":
        unknown.append(row)
        continue

    x = float(row["predicted_x_1s"])
    y = float(row["predicted_y_1s"])

    if 0 <= x < VIDEO_WIDTH and 0 <= y < VIDEO_HEIGHT:
        valid.append(row)
    else:
        outside.append(row)

print("TRAJECTORY VALIDATION")
print("---------------------")
print("Total tracks:", len(rows))
print("Predictions inside frame:", len(valid))
print("Predictions outside frame:", len(outside))
print("Insufficient history:", len(unknown))

print("\nOutside-frame predictions:")
for row in outside:
    print(
        "ID:", row["track_id"],
        "| Class:", row["class"],
        "| X:", row["predicted_x_1s"],
        "| Y:", row["predicted_y_1s"]
    )

print("\nValid potential ROI conflicts:")
for row in valid:
    if row["predicted_roi_intersection"] == "YES":
        print("ID:", row["track_id"], "|", row["class"])
