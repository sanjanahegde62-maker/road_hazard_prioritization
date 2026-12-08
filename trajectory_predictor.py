
import math
from collections import defaultdict, deque
import numpy as np
import config
from camera_motion import apply_affine_to_point


class TrajectoryPredictor:
    def __init__(self, horizon_seconds=1.0, prediction_steps=20, use_ipm=False):
        self.horizon = horizon_seconds
        self.steps = prediction_steps
        self.use_ipm = use_ipm

        # Raw observation history per track: deque of (frame_idx, timestamp, (x, y))
        self.raw_history = defaultdict(lambda: deque(maxlen=config.HISTORY_LENGTH))

        # Recent conflict indicator history per track: deque of bool
        self.conflict_window = defaultdict(lambda: deque(maxlen=config.CONFIRMATION_WINDOW))

        # Cumulative transform queue for mapping historical frames into current frame
        # We store recent inter-frame affine matrices: frame_number -> 2x3 affine matrix
        self.frame_transforms = {}

        # Optional cache of latest (bev_current, bev_pred) per track when use_ipm=True
        self._bev_predictions = {}

    def record_step_transform(self, frame_number, affine_2x3):
        """Record affine transform from frame_number-1 to frame_number."""
        self.frame_transforms[frame_number] = affine_2x3

        # Prune old transforms beyond history length
        min_keep = frame_number - config.HISTORY_LENGTH - 5
        to_delete = [f for f in self.frame_transforms if f < min_keep]
        for f in to_delete:
            del self.frame_transforms[f]

    def add_observation(self, track_id, frame_number, timestamp, bottom_anchor):
        """Record a new observation for a tracked object."""
        self.raw_history[track_id].append((frame_number, timestamp, bottom_anchor))

    def prune_lost_tracks(self, active_track_ids, current_frame):
        """Clean up state for tracks that have disappeared beyond MAX_MISSING_FRAMES."""
        expired = []
        for tid, hist in self.raw_history.items():
            if hist and (current_frame - hist[-1][0] > config.MAX_MISSING_FRAMES):
                expired.append(tid)

        for tid in expired:
            del self.raw_history[tid]
            self.conflict_window.pop(tid, None)
            self._bev_predictions.pop(tid, None)

    def align_history_to_current_frame(self, track_id, current_frame):
        """
        Map historical observations of track_id into the coordinate system of current_frame.
        Returns:
            list of (relative_time, x_aligned, y_aligned)
        """
        hist = self.raw_history[track_id]
        if len(hist) < config.MIN_HISTORY_FOR_PREDICTION:
            return None

        current_time = hist[-1][1]
        aligned_pts = []

        for f_idx, t_stamp, raw_pt in hist:
            # Chain transforms from f_idx up to current_frame
            pt = (float(raw_pt[0]), float(raw_pt[1]))
            # Apply sequential transforms: f_idx -> f_idx+1 -> ... -> current_frame
            for step_f in range(f_idx + 1, current_frame + 1):
                mat = self.frame_transforms.get(step_f)
                if mat is not None:
                    pt = apply_affine_to_point(pt, mat)

            rel_t = t_stamp - current_time  # will be negative or 0
            aligned_pts.append((rel_t, pt[0], pt[1]))

        return aligned_pts

    def estimate_velocity_and_predict(
        self,
        track_id,
        current_frame,
        current_point,
        image_width=1920,
        image_height=1080,
        lane_manager=None,
    ):
        """
        Estimate image-space velocity (pixels/second) and 1.0s predicted point.
        When self.use_ipm is True and lane_manager is provided, fits linear regression
        in Bird's-Eye View (BEV) ground-plane space and projects back to image space.
        Returns:
            predicted_point: (pred_x, pred_y) or None
            vx: pixels/s
            vy: pixels/s
            speed: pixels/s
            is_valid: bool
            reject_reason: str or None
        """
        aligned = self.align_history_to_current_frame(track_id, current_frame)
        if aligned is None or len(aligned) < config.MIN_HISTORY_FOR_PREDICTION:
            self._bev_predictions.pop(track_id, None)
            return None, 0.0, 0.0, 0.0, False, "INSUFFICIENT_HISTORY"

        times = np.array([p[0] for p in aligned], dtype=np.float64)
        xs = np.array([p[1] for p in aligned], dtype=np.float64)
        ys = np.array([p[2] for p in aligned], dtype=np.float64)

        time_span = times[-1] - times[0]
        if time_span < 0.10:  # Need at least 100ms baseline
            self._bev_predictions.pop(track_id, None)
            return None, 0.0, 0.0, 0.0, False, "TIME_SPAN_TOO_SHORT"

        if self.use_ipm and lane_manager is not None:
            return self._predict_in_bev(
                track_id, times, xs, ys, current_point, image_width, image_height, lane_manager
            )

        # Fit robust 1st degree polynomial: x(t) = x0 + vx*t, y(t) = y0 + vy*t
        vx = float(np.polyfit(times, xs, 1)[0])
        vy = float(np.polyfit(times, ys, 1)[0])
        speed = math.hypot(vx, vy)

        # Sanity check 1: Reject implausible tracking jitter / ID teleportation
        if speed > config.MAX_PLAUSIBLE_SPEED:
            return None, vx, vy, speed, False, "SPEED_SANITY_EXCEEDED"

        # Sanity check 2: If motion is below noise floor, treat as stationary
        if speed < config.MIN_MOTION_THRESHOLD:
            # Stationary relative to current vehicle position
            return (current_point[0], current_point[1]), 0.0, 0.0, 0.0, True, None

        pred_x = current_point[0] + vx * self.horizon
        pred_y = current_point[1] + vy * self.horizon

        # Sanity check 3: Extreme coordinate explosion check (beyond extended frame bounds)
        if pred_x < -0.3 * image_width or pred_x > 1.3 * image_width or \
           pred_y < -0.3 * image_height or pred_y > 1.3 * image_height:
            return None, vx, vy, speed, False, "OUT_OF_BOUNDS_PREDICTION"

        return (pred_x, pred_y), vx, vy, speed, True, None

    def _predict_in_bev(
        self,
        track_id,
        times,
        xs,
        ys,
        current_point,
        image_width,
        image_height,
        lane_manager,
    ):
        """Fit 1.0s linear trajectory in IPM Bird's-Eye View space and project back."""
        bev_xs = []
        bev_ys = []
        for px, py in zip(xs, ys):
            bx, by = lane_manager.image_to_bev((px, py))
            if not (math.isfinite(bx) and math.isfinite(by)) or abs(bx) > 5000.0 or abs(by) > 10000.0:
                self._bev_predictions.pop(track_id, None)
                return None, 0.0, 0.0, 0.0, False, "BEV_PROJECTION_OUT_OF_RANGE"
            bev_xs.append(bx)
            bev_ys.append(by)

        bev_cur_x, bev_cur_y = lane_manager.image_to_bev(current_point)
        if not (math.isfinite(bev_cur_x) and math.isfinite(bev_cur_y)):
            self._bev_predictions.pop(track_id, None)
            return None, 0.0, 0.0, 0.0, False, "BEV_PROJECTION_OUT_OF_RANGE"

        bev_vx = float(np.polyfit(times, np.array(bev_xs, dtype=np.float64), 1)[0])
        bev_vy = float(np.polyfit(times, np.array(bev_ys, dtype=np.float64), 1)[0])
        bev_speed = math.hypot(bev_vx, bev_vy)

        if bev_speed > config.BEV_MAX_PLAUSIBLE_SPEED:
            self._bev_predictions.pop(track_id, None)
            return None, 0.0, 0.0, 0.0, False, "SPEED_SANITY_EXCEEDED"

        if bev_speed < config.BEV_MIN_MOTION_THRESHOLD:
            self._bev_predictions[track_id] = ((bev_cur_x, bev_cur_y), (bev_cur_x, bev_cur_y))
            return (current_point[0], current_point[1]), 0.0, 0.0, 0.0, True, None

        bev_pred_x = bev_cur_x + bev_vx * self.horizon
        bev_pred_y = bev_cur_y + bev_vy * self.horizon

        pred_x, pred_y = lane_manager.bev_to_image((bev_pred_x, bev_pred_y))
        if not (math.isfinite(pred_x) and math.isfinite(pred_y)):
            self._bev_predictions.pop(track_id, None)
            return None, 0.0, 0.0, 0.0, False, "OUT_OF_BOUNDS_PREDICTION"

        if pred_x < -0.3 * image_width or pred_x > 1.3 * image_width or \
           pred_y < -0.3 * image_height or pred_y > 1.3 * image_height:
            self._bev_predictions.pop(track_id, None)
            return None, 0.0, 0.0, 0.0, False, "OUT_OF_BOUNDS_PREDICTION"

        img_vx = (pred_x - current_point[0]) / max(1e-6, self.horizon)
        img_vy = (pred_y - current_point[1]) / max(1e-6, self.horizon)
        img_speed = math.hypot(img_vx, img_vy)

        self._bev_predictions[track_id] = ((bev_cur_x, bev_cur_y), (bev_pred_x, bev_pred_y))
        return (pred_x, pred_y), img_vx, img_vy, img_speed, True, None

    def evaluate_trajectory_state(
        self,
        track_id,
        current_anchor,
        predicted_point,
        ego_zone,
        lane_manager,
        is_pred_valid
    ):
        """
        Determine trajectory state and temporal confirmation.
        Returns:
            trajectory_state (str):
                'CURRENTLY IN EGO LANE', 'POTENTIAL LANE INTRUSION',
                'POTENTIAL PATH CONFLICT', 'CONFIRMED PREDICTED CONFLICT',
                'ADJACENT LANE', 'CLEAR', 'INSUFFICIENT HISTORY'
            conflict_confirmed (bool)
            conflict_count (int)
            conflict_point (tuple or None)
        """
        # If object is already in the ego lane corridor
        if ego_zone == "INSIDE_EGO_LANE":
            self.conflict_window[track_id].append(False)  # Not a future predicted conflict; it is CURRENT
            return "CURRENTLY IN EGO LANE", False, 0, None

        # If we do not have enough valid trajectory data yet
        if not is_pred_valid or predicted_point is None:
            self.conflict_window[track_id].append(False)
            if "ADJACENT" in ego_zone:
                return "ADJACENT LANE", False, 0, None
            return "INSUFFICIENT HISTORY", False, 0, None

        # Object is outside ego lane corridor. Check predicted path intersection.
        if self.use_ipm:
            bev_pair = self._bev_predictions.get(track_id)
            if bev_pair is not None:
                bev_cur, bev_pred = bev_pair
            else:
                bev_cur = lane_manager.image_to_bev(current_anchor)
                bev_pred = lane_manager.image_to_bev(predicted_point)
            intersects, step, intersect_pt, approaching = lane_manager.check_bev_trajectory_corridor_intersection(
                bev_cur, bev_pred, steps=self.steps
            )
        else:
            intersects, step, intersect_pt, approaching = lane_manager.check_trajectory_corridor_intersection(
                current_anchor, predicted_point, steps=self.steps
            )

        instant_conflict = False
        instant_state = "CLEAR"

        if intersects:
            instant_conflict = True
            if "ADJACENT" in ego_zone:
                instant_state = "POTENTIAL LANE INTRUSION"
            else:
                instant_state = "POTENTIAL PATH CONFLICT"
        elif "ADJACENT" in ego_zone:
            if approaching and "BUFFER" in ego_zone:
                # Approaching ego lane from buffer zone
                instant_state = "POTENTIAL LANE INTRUSION"
                instant_conflict = True
            else:
                instant_state = "ADJACENT LANE"
        else:
            instant_state = "CLEAR"

        # Record into sliding confirmation window
        self.conflict_window[track_id].append(instant_conflict)
        conflict_count = sum(self.conflict_window[track_id])

        # Temporal confirmation rule: at least MIN_CONFLICT_OBSERVATIONS out of CONFIRMATION_WINDOW
        is_confirmed = (
            len(self.conflict_window[track_id]) >= config.MIN_CONFLICT_OBSERVATIONS and
            conflict_count >= config.MIN_CONFLICT_OBSERVATIONS
        )

        if is_confirmed and (instant_conflict or conflict_count >= config.MIN_CONFLICT_OBSERVATIONS):
            final_state = "CONFIRMED PREDICTED CONFLICT"
        else:
            final_state = instant_state

        return final_state, is_confirmed, conflict_count, intersect_pt
