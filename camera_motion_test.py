
import cv2
import numpy as np

VIDEO = "test_videos/front.mp4"
OUTPUT = "camera_motion_test.mp4"

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError("Could not open input video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = cv2.VideoWriter(
    OUTPUT,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create output video")

previous_gray = None
previous_points = None
frame_number = 0
motion_values = []

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if previous_gray is not None and previous_points is not None:

        next_points, status, errors = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            gray,
            previous_points,
            None
        )

        if next_points is not None and status is not None:

            good_old = previous_points[status.ravel() == 1]
            good_new = next_points[status.ravel() == 1]

            if len(good_old) >= 8:

                # Correctly reshape OpenCV feature-point arrays.
                good_old = good_old.reshape(-1, 2)
                good_new = good_new.reshape(-1, 2)

                # Calculate movement of tracked background features.
                displacement = good_new - good_old

                dx = float(np.median(displacement[:, 0]))
                dy = float(np.median(displacement[:, 1]))

                motion_values.append((frame_number, dx, dy))

                cv2.putText(
                    frame,
                    f"Camera motion: dx={dx:.2f}, dy={dy:.2f} px/frame",
                    (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                # Draw feature movement arrows.
                for old, new in zip(good_old[:40], good_new[:40]):

                    x1, y1 = old.astype(int)
                    x2, y2 = new.astype(int)

                    cv2.arrowedLine(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (255, 0, 255),
                        1
                    )

                previous_points = good_new.reshape(-1, 1, 2)

            else:
                previous_points = None

        else:
            previous_points = None

    writer.write(frame)

    # Detect new feature points when tracking is unavailable.
    if previous_points is None or len(previous_points) < 30:

        previous_points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=200,
            qualityLevel=0.01,
            minDistance=10,
            blockSize=7
        )

    previous_gray = gray
    frame_number += 1

cap.release()
writer.release()

print("\nCAMERA MOTION ANALYSIS")
print("----------------------")
print("Frames processed:", frame_number)
print("Motion estimates:", len(motion_values))
print("Output video:", OUTPUT)

if motion_values:

    dx_values = [value[1] for value in motion_values]
    dy_values = [value[2] for value in motion_values]

    print(
        "Average horizontal movement:",
        round(float(np.mean(dx_values)), 3),
        "pixels/frame"
    )

    print(
        "Average vertical movement:",
        round(float(np.mean(dy_values)), 3),
        "pixels/frame"
    )

else:
    print("Not enough optical-flow points to estimate camera movement.")
