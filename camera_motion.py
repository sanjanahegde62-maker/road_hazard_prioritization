"""
Camera Motion Estimation and Compensation Module.
Computes 2D affine transformation between consecutive frames using Lucas-Kanade
optical flow and robust RANSAC, with graceful fallback on estimation failure.
"""

import cv2
import numpy as np
import config


class CameraMotionEstimator:
    def __init__(self, width, height, mask_height_ratio=0.55):
        self.width = width
        self.height = height
        self.mask_height_ratio = mask_height_ratio

        # Static background mask (upper region above typical road traffic)
        self.feature_mask = np.zeros((height, width), dtype=np.uint8)
        self.feature_mask[:int(height * self.mask_height_ratio), :] = 255

        self.previous_gray = None
        self.reset_count = 0
        self.total_frames = 0
        self.successful_frames = 0

    def estimate(self, current_gray):
        """
        Estimate 2x3 affine matrix mapping previous_frame -> current_frame coordinates.
        Returns:
            affine_matrix (np.ndarray 2x3)
            dx (float): horizontal camera shift in pixels
            dy (float): vertical camera shift in pixels
            inlier_count (int)
            inlier_ratio (float)
            median_error (float)
            success (bool)
        """
        self.total_frames += 1

        # Frame 0 or first frame after re-init
        if self.previous_gray is None:
            self.previous_gray = current_gray.copy()
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64), 0.0, 0.0, 0, 0.0, 0.0, True

        # Extract good features to track in upper background
        prev_pts = cv2.goodFeaturesToTrack(
            self.previous_gray,
            maxCorners=config.MAX_FEATURES,
            qualityLevel=0.01,
            minDistance=8,
            mask=self.feature_mask,
            blockSize=7
        )

        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

        if prev_pts is None or len(prev_pts) < config.MIN_FEATURES:
            self.previous_gray = current_gray.copy()
            self.reset_count += 1
            return identity, 0.0, 0.0, 0, 0.0, 0.0, False

        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            current_gray,
            prev_pts,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )

        if curr_pts is None or status is None:
            self.previous_gray = current_gray.copy()
            self.reset_count += 1
            return identity, 0.0, 0.0, 0, 0.0, 0.0, False

        valid = status.reshape(-1) == 1
        old_points = prev_pts.reshape(-1, 2)[valid]
        new_points = curr_pts.reshape(-1, 2)[valid]

        if len(old_points) < config.MIN_FEATURES:
            self.previous_gray = current_gray.copy()
            self.reset_count += 1
            return identity, 0.0, 0.0, 0, 0.0, 0.0, False

        matrix, inliers = cv2.estimateAffinePartial2D(
            old_points,
            new_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=config.RANSAC_THRESHOLD,
            maxIters=2500,
            confidence=0.99,
            refineIters=10
        )

        if matrix is None or inliers is None:
            self.previous_gray = current_gray.copy()
            self.reset_count += 1
            return identity, 0.0, 0.0, 0, 0.0, 0.0, False

        inlier_mask = inliers.reshape(-1).astype(bool)
        inlier_count = int(np.sum(inlier_mask))
        inlier_ratio = inlier_count / max(1, len(old_points))

        if inlier_count < config.MIN_INLIERS or inlier_ratio < config.MIN_INLIER_RATIO:
            self.previous_gray = current_gray.copy()
            self.reset_count += 1
            return identity, 0.0, 0.0, inlier_count, inlier_ratio, 0.0, False

        predicted = cv2.transform(old_points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        errors = np.linalg.norm(predicted[inlier_mask] - new_points[inlier_mask], axis=1)
        median_error = float(np.median(errors)) if len(errors) else float("inf")

        if not np.isfinite(median_error) or median_error > config.MAX_REPROJECTION_ERROR:
            self.previous_gray = current_gray.copy()
            self.reset_count += 1
            return identity, 0.0, 0.0, inlier_count, inlier_ratio, 0.0, False

        # Success: update reference and return estimated transform
        self.previous_gray = current_gray.copy()
        self.successful_frames += 1
        dx = float(matrix[0, 2])
        dy = float(matrix[1, 2])
        return matrix.astype(np.float64), dx, dy, inlier_count, inlier_ratio, median_error, True


def apply_affine_to_point(point, affine_2x3):
    """Transform point (x, y) by 2x3 affine matrix."""
    p = np.array([point[0], point[1], 1.0], dtype=np.float64)
    q = affine_2x3 @ p
    return float(q[0]), float(q[1])


def apply_affine_to_polygon(polygon_pts, affine_2x3):
    """Transform list or array of polygon vertices by 2x3 affine matrix."""
    transformed = []
    for pt in polygon_pts:
        transformed.append(apply_affine_to_point(pt, affine_2x3))
    return np.array(transformed, dtype=np.float32)
