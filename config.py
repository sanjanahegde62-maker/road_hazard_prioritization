"""
Context-Aware Road Hazard Prioritization for Two-Wheeler Safety
Configuration Module: Presets, Zone Polygons, and Hyperparameters.
"""

import numpy as np

# Detection & Tracking
MODEL_PATH = "yolo11n.pt"
CONFIDENCE_THRESHOLD = 0.35
ROAD_USER_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

# Object class baseline hazard weights (vulnerability & inertia)
CLASS_HAZARD_WEIGHTS = {
    "truck": 1.25,
    "bus": 1.25,
    "car": 1.0,
    "motorcycle": 1.15,
    "person": 1.30,
    "bicycle": 1.10
}

# Tracking & History
HISTORY_LENGTH = 15          # Sliding window for motion tracking
MIN_HISTORY_FOR_PREDICTION = 5  # Minimum frames needed for regression
MAX_MISSING_FRAMES = 25      # Frames before dropping track state

# Camera Motion Estimation (Lucas-Kanade + RANSAC Affine)
MAX_FEATURES = 500
MIN_FEATURES = 15
MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.30
RANSAC_THRESHOLD = 2.5
MAX_REPROJECTION_ERROR = 3.5

# Trajectory Prediction & Validation
PREDICTION_HORIZON = 1.0     # Extrapolate 1.0 second into the future
PREDICTION_STEPS = 20        # Steps to sample along the 1s predicted path
MAX_PLAUSIBLE_SPEED = 1400.0 # Pixels/sec sanity limit (outlier rejection)
MIN_MOTION_THRESHOLD = 15.0  # Pixels/sec threshold to declare intentional motion

# Temporal Confirmation Rules
CONFIRMATION_WINDOW = 5      # Rolling observation window
MIN_CONFLICT_OBSERVATIONS = 3 # Persisting conflict threshold for confirmation

# Inverse Perspective Mapping (IPM / Bird's-Eye View) Configuration
BEV_WIDTH = 300
BEV_HEIGHT = 600
BEV_EGO_RECT = [
    (100.0, 0.0),    # Top-left
    (200.0, 0.0),    # Top-right
    (200.0, 600.0),  # Bottom-right
    (100.0, 600.0),  # Bottom-left
]
BEV_MAX_PLAUSIBLE_SPEED = 1500.0  # BEV units/sec sanity limit
BEV_MIN_MOTION_THRESHOLD = 5.0    # BEV units/sec noise floor

# =====================================================================
# CAMERA PRESETS AND LANE GEOMETRY
# Polygons are defined as fractions of (width, height) for resolution invariance.
#
# NOTE ON METHODOLOGY:
# These polygons represent calibrated camera-perspective corridors.
# They are clearly documented as calibrated region models and do not
# pretend to be deep-learning semantic lane segmentation models.
# =====================================================================

CAMERA_PRESETS = {
    "front": {
        "name": "Front-Facing Mount",
        "description": "Forward camera mounted on two-wheeler fairing/handlebar.",
        # Upper mask region for camera motion estimation (avoids moving road users)
        "feature_mask_height_ratio": 0.55,
        # Ego-lane corridor polygon: [(x_frac, y_frac), ...]
        "ego_lane": [
            (0.45, 0.50),  # Top-left
            (0.68, 0.50),  # Top-right
            (0.79, 1.00),  # Bottom-right
            (0.34, 1.00),  # Bottom-left
        ],
        # Left adjacent lane / oncoming zone
        "left_lane": [
            (0.25, 0.50),
            (0.45, 0.50),
            (0.34, 1.00),
            (0.05, 1.00),
        ],

        "right_lane": [
            (0.68, 0.50),
            (0.85, 0.50),
            (0.98, 1.00),
            (0.79, 1.00),
        ],
        # Lateral buffer zone margin in pixels (at 1080p)
        "buffer_margin_pixels": 60,
    },
    "helmet": {
        "name": "Helmet-Mounted Action Cam",
        "description": "Helmet-mounted camera with rider head dynamics.",
        "feature_mask_height_ratio": 0.52,
        "ego_lane": [
            (0.46, 0.50),
            (0.64, 0.50),
            (0.75, 1.00),
            (0.36, 1.00),
        ],
        "left_lane": [
            (0.20, 0.50),
            (0.46, 0.50),
            (0.36, 1.00),
            (0.04, 1.00),
        ],
        "right_lane": [
            (0.64, 0.50),
            (0.85, 0.50),
            (0.98, 1.00),
            (0.75, 1.00),
        ],
        "buffer_margin_pixels": 65,
    },
    "rear": {
        "name": "Rear-Facing Overtaking Monitor",
        "description": "Rear camera monitoring trailing and overtaking traffic.",
        "feature_mask_height_ratio": 0.46,
        # Trailing corridor directly behind the rider
        "ego_lane": [
            (0.43, 0.45),
            (0.58, 0.45),
            (0.66, 1.00),
            (0.34, 1.00),
        ],
        # Left trailing / overtaking lane
        "left_lane": [
            (0.18, 0.45),
            (0.43, 0.45),
            (0.34, 1.00),
            (0.03, 1.00),
        ],
        # Right trailing / overtaking lane
        "right_lane": [
            (0.58, 0.45),
            (0.82, 0.45),
            (0.97, 1.00),
            (0.66, 1.00),
        ],
        "buffer_margin_pixels": 55,
    }
}


def get_preset_for_video(video_path, override_camera=None):
    """Detect appropriate preset from video filename or explicit override."""
    if override_camera and override_camera in CAMERA_PRESETS:
        return CAMERA_PRESETS[override_camera]

    lower = video_path.lower()
    if "helmet" in lower:
        return CAMERA_PRESETS["helmet"]
    elif "rear" in lower:
        return CAMERA_PRESETS["rear"]
    else:
        return CAMERA_PRESETS["front"]


def scale_polygon(frac_poly, width, height):
    """Convert normalized fractional coordinates to pixel coordinates."""
    pts = []
    for x_frac, y_frac in frac_poly:
        pts.append((int(round(x_frac * width)), int(round(y_frac * height))))
    return np.array(pts, dtype=np.int32)


def get_ipm_homography(preset_key, width, height):
    """
    Derive 4-point perspective homography matrices (M, M_inv) for a camera preset,
    mapping its calibrated ego-corridor trapezoid (top-left, top-right, bottom-right,
    bottom-left) onto the normalized Bird's-Eye View (BEV) ego-lane rectangle.
    """
    import cv2

    preset = CAMERA_PRESETS[preset_key]
    src_pts = np.array(
        [(x * width, y * height) for x, y in preset["ego_lane"]],
        dtype=np.float32,
    )
    dst_pts = np.array(BEV_EGO_RECT, dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    M_inv = cv2.getPerspectiveTransform(dst_pts, src_pts)
    return M, M_inv
