"""
Lane Geometry and Corridor Spatial Analysis Module.

Provides polygon-based ego-corridor, adjacent lane, and buffer zone spatial checks.
NOTE: These corridors are manually calibrated for specific camera mount perspectives.
They serve as geometric context priors, not AI-predicted road boundaries.
"""

import cv2
import numpy as np
import config


class LaneCorridorManager:
    def __init__(self, ego_lane_poly, left_lane_poly, right_lane_poly, buffer_margin=60, width=1920, height=1080):
        self.width = width
        self.height = height
        self.ego_poly = np.array(ego_lane_poly, dtype=np.int32)
        self.left_poly = np.array(left_lane_poly, dtype=np.int32)
        self.right_poly = np.array(right_lane_poly, dtype=np.int32)
        self.buffer_margin = buffer_margin

        # Precompute binary masks for fast overlap calculations
        self.ego_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(self.ego_mask, [self.ego_poly], 1)

        self.road_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(self.road_mask, [self.left_poly, self.ego_poly, self.right_poly], 1)

        # Derive 4-point IPM homography mapping ego-lane trapezoid -> BEV rectangle
        src_pts = self.ego_poly.astype(np.float32)
        dst_pts = np.array(config.BEV_EGO_RECT, dtype=np.float32)
        self.bev_ego_poly = dst_pts
        self.ipm_matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        self.ipm_inv_matrix = cv2.getPerspectiveTransform(dst_pts, src_pts)

    def point_inside_polygon(self, point, polygon):
        """Returns True if (x, y) is inside or on the polygon boundary."""
        return cv2.pointPolygonTest(
            polygon.astype(np.float32),
            (float(point[0]), float(point[1])),
            False
        ) >= 0

    def distance_to_ego_boundary(self, point):
        """
        Returns signed distance to ego polygon boundary in pixels:
        Positive = inside polygon, Negative = outside polygon, 0 = on boundary.
        """
        return cv2.pointPolygonTest(
            self.ego_poly.astype(np.float32),
            (float(point[0]), float(point[1])),
            True
        )

    def classify_anchor_location(self, anchor_point):
        """
        Classify bottom-center anchor point relative to lane corridors.
        Returns:
            zone (str): 'INSIDE_EGO_LANE', 'BUFFER_ZONE', 'LEFT_ADJACENT_LANE',
                        'RIGHT_ADJACENT_LANE', or 'OUTSIDE_ROAD'
            signed_dist (float): signed distance to ego boundary
        """
        signed_dist = self.distance_to_ego_boundary(anchor_point)

        if signed_dist >= 0:
            return "INSIDE_EGO_LANE", signed_dist

        # If outside but within buffer margin of ego lane
        if abs(signed_dist) <= self.buffer_margin:
            # Check if it's generally left or right of ego
            if self.point_inside_polygon(anchor_point, self.left_poly):
                return "BUFFER_ZONE_LEFT", signed_dist
            elif self.point_inside_polygon(anchor_point, self.right_poly):
                return "BUFFER_ZONE_RIGHT", signed_dist
            else:
                return "BUFFER_ZONE", signed_dist

        # Outside buffer: check left or right adjacent lane
        if self.point_inside_polygon(anchor_point, self.left_poly):
            return "LEFT_ADJACENT_LANE", signed_dist
        elif self.point_inside_polygon(anchor_point, self.right_poly):
            return "RIGHT_ADJACENT_LANE", signed_dist

        return "OUTSIDE_ROAD", signed_dist

    def compute_bbox_overlap(self, bbox_xyxy):
        """
        Compute fraction of bounding box overlapping the ego corridor.
        bbox_xyxy: (x1, y1, x2, y2)
        """
        x1, y1, x2, y2 = bbox_xyxy
        bx1 = max(0, min(self.width, x1))
        by1 = max(0, min(self.height, y1))
        bx2 = max(0, min(self.width, x2))
        by2 = max(0, min(self.height, y2))

        area = max(0, bx2 - bx1) * max(0, by2 - by1)
        if area <= 0:
            return 0.0

        overlap_pixels = int(np.sum(self.ego_mask[by1:by2, bx1:bx2]))
        return overlap_pixels / float(area)

    def check_trajectory_corridor_intersection(self, current_point, predicted_point, steps=20):
        """
        Sample the path between current_point and predicted_point.
        Returns:
            intersects_ego (bool)
            intersection_step (int or None)
            intersection_point (tuple or None)
            approaching_ego (bool): True if distance to ego boundary decreases
        """
        if predicted_point is None:
            return False, None, None, False

        x0, y0 = current_point
        x1, y1 = predicted_point

        init_dist = self.distance_to_ego_boundary(current_point)
        pred_dist = self.distance_to_ego_boundary(predicted_point)
        approaching_ego = (pred_dist > init_dist)  # Getting closer or further inside

        for step in range(1, steps + 1):
            fraction = step / float(steps)
            sample_x = x0 + fraction * (x1 - x0)
            sample_y = y0 + fraction * (y1 - y0)

            if self.point_inside_polygon((sample_x, sample_y), self.ego_poly):
                return True, step, (sample_x, sample_y), approaching_ego

        return False, None, None, approaching_ego

    def image_to_bev(self, point):
        """Project a 2D image-space point (x, y) into BEV ground-plane coordinates."""
        pts = np.array([[[float(point[0]), float(point[1])]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pts, self.ipm_matrix)
        return (float(transformed[0, 0, 0]), float(transformed[0, 0, 1]))

    def bev_to_image(self, bev_point):
        """Project a BEV ground-plane point (x, y) back into 2D image coordinates."""
        pts = np.array([[[float(bev_point[0]), float(bev_point[1])]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pts, self.ipm_inv_matrix)
        return (float(transformed[0, 0, 0]), float(transformed[0, 0, 1]))

    def distance_to_bev_ego_boundary(self, bev_point):
        """Signed distance from a BEV point to the rectangular BEV ego-lane bounds."""
        return cv2.pointPolygonTest(
            self.bev_ego_poly,
            (float(bev_point[0]), float(bev_point[1])),
            True,
        )

    def check_bev_trajectory_corridor_intersection(self, bev_current, bev_predicted, steps=20):
        """
        Sample the predicted path in BEV coordinates against the rectangular BEV ego-lane.
        Returns:
            intersects_ego (bool)
            intersection_step (int or None)
            intersection_point_image (tuple or None): intersection projected back to image space
            approaching_ego (bool)
        """
        if bev_predicted is None or bev_current is None:
            return False, None, None, False

        x0, y0 = bev_current
        x1, y1 = bev_predicted

        init_dist = self.distance_to_bev_ego_boundary(bev_current)
        pred_dist = self.distance_to_bev_ego_boundary(bev_predicted)
        approaching_ego = (pred_dist > init_dist)

        x_min, y_min = config.BEV_EGO_RECT[0]
        x_max, y_max = config.BEV_EGO_RECT[2]

        for step in range(1, steps + 1):
            fraction = step / float(steps)
            sx = x0 + fraction * (x1 - x0)
            sy = y0 + fraction * (y1 - y0)

            if x_min <= sx <= x_max and y_min <= sy <= y_max:
                intersect_img = self.bev_to_image((sx, sy))
                return True, step, intersect_img, approaching_ego

        return False, None, None, approaching_ego
