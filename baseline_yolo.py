
from ultralytics import YOLO
import cv2
import os

# Load the same pretrained YOLO model
model = YOLO("yolo11n.pt")

# Open the original road video
input_video = "road_video.mp4"
output_video = "baseline_yolo_video.mp4"

cap = cv2.VideoCapture(input_video)

if not cap.isOpened():
    print("Error: Could not open road_video.mp4")
    exit()

# Read video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 30

# Create output video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    output_video,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    print("Error: Could not create output video")
    cap.release()
    exit()

print("Running normal YOLO detection...")
print("Press Q to stop early, or wait for the full video.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Ordinary YOLO detection: no ROI or priority scoring
    results = model(frame, verbose=False)

    # Draw standard detection boxes and labels
    annotated_frame = results[0].plot()

    out.write(annotated_frame)

    cv2.imshow("Normal YOLO Baseline", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Baseline processing complete!")
print("Saved as:", os.path.abspath(output_video))
