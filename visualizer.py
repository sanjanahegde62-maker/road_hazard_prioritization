import cv2
import numpy as np


class Visualizer:
    def __init__(self, camera_preset_name="front"):
        self.preset_name = camera_preset_name

    def draw_corridors(self, frame, lane_manager):
        """Draw translucent ego-corridor and subtle adjacent lane boundaries."""
        overlay = frame.copy()

        # Fill ego-lane with soft translucent cyan-green
        cv2.fillPoly(overlay, [lane_manager.ego_poly], (255, 230, 0))
        cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)

        # Draw solid contour for ego-corridor
        cv2.polylines(
            frame, [lane_manager.ego_poly], True,
            (255, 220, 0), 2, cv2.LINE_AA
        )

        # Draw thin lines for adjacent lanes
        cv2.polylines(
            frame, [lane_manager.left_poly], False,
            (180, 180, 180), 1, cv2.LINE_AA
        )
        cv2.polylines(
            frame, [lane_manager.right_poly], False,
            (180, 180, 180), 1, cv2.LINE_AA
        )

        # Corridor label at bottom center of ego polygon
        ego_pts = lane_manager.ego_poly
        mid_bottom_x = int((ego_pts[2][0] + ego_pts[3][0]) / 2)
        bottom_y = min(frame.shape[0] - 15, int(ego_pts[2][1]))

        cv2.putText(
            frame,
            "EGO-LANE CORRIDOR",
            (max(5, mid_bottom_x - 90), bottom_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

    def draw_object(
        self,
        frame,
        track_id,
        class_name,
        confidence,
        bbox_xyxy,
        bottom_anchor,
        risk_score,
        risk_category,
        risk_color,
        trajectory_state,
        conflict_confirmed,
        conflict_count,
        predicted_point,
        conflict_point,
        speed_px_sec
    ):
        """Draw bounding box, trajectory arrow, conflict target, and labels."""
        h, w = frame.shape[:2]

        x1, y1, x2, y2 = map(int, bbox_xyxy)
        bx, by = map(int, bottom_anchor)

        # Keep coordinates inside the frame
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))

        bx = max(0, min(w - 1, bx))
        by = max(0, min(h - 1, by))

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.30, min(0.45, (w / 1600.0) * 0.45))

        # 1. Bounding box and anchor dot
        cv2.rectangle(frame, (x1, y1), (x2, y2), risk_color, 2, cv2.LINE_AA)
        cv2.circle(frame, (bx, by), 4, risk_color, -1)

        # 2. Top label: ID, class, risk category and score
        tid_str = f"ID:{track_id}" if track_id >= 0 else "DET"
        top_label = f"{tid_str} {class_name} [{risk_category} {risk_score}]"

        (tw, th), _ = cv2.getTextSize(top_label, font, scale, 1)
        label_y = max(y1 - 6, th + 6)
        label_x = min(x1, max(0, w - tw - 8))

        cv2.rectangle(
            frame,
            (label_x, label_y - th - 4),
            (min(w - 1, label_x + tw + 6), label_y + 2),
            (20, 20, 20),
            -1
        )

        cv2.putText(
            frame,
            top_label,
            (label_x + 3, label_y - 2),
            font,
            scale,
            risk_color,
            1,
            cv2.LINE_AA
        )

        # 3. Bottom label: trajectory state badge
        state_color = {
            "CONFIRMED PREDICTED CONFLICT": (0, 0, 255),
            "POTENTIAL LANE INTRUSION": (0, 140, 255),
            "POTENTIAL PATH CONFLICT": (0, 165, 255),
            "CURRENTLY IN EGO LANE": (0, 220, 255),
            "ADJACENT LANE": (180, 200, 180),
            "CLEAR": (0, 255, 0),
            "INSUFFICIENT HISTORY": (160, 160, 160)
        }.get(trajectory_state, (200, 200, 200))

        state_text = trajectory_state
        if conflict_count > 0 and trajectory_state not in ("CURRENTLY IN EGO LANE", "ADJACENT LANE"):
            state_text += f" ({conflict_count}/5)"

        state_scale = max(0.28, min(0.40, (w / 1600.0) * 0.40))
        (sw, sh), _ = cv2.getTextSize(state_text, font, state_scale, 1)
        sub_y = min(h - 5, y2 + sh + 6)
        state_x = min(x1, max(0, w - sw - 8))

        cv2.rectangle(
            frame,
            (state_x, max(0, sub_y - sh - 2)),
            (min(w - 1, state_x + sw + 6), min(h - 1, sub_y + 4)),
            (25, 25, 25),
            -1
        )

        cv2.putText(
            frame,
            state_text,
            (state_x + 3, min(h - 2, sub_y + 1)),
            font,
            state_scale,
            state_color,
            1,
            cv2.LINE_AA
        )

        # 4. Trajectory vector arrow
        if predicted_point is not None and speed_px_sec >= 15.0:
            px = int(round(predicted_point[0]))
            py = int(round(predicted_point[1]))

            px_clamped = max(0, min(w - 1, px))
            py_clamped = max(0, min(h - 1, py))

            arrow_color = (0, 0, 255) if conflict_confirmed else (255, 220, 0)

            cv2.arrowedLine(
                frame,
                (bx, by),
                (px_clamped, py_clamped),
                arrow_color,
                2,
                tipLength=0.20,
                line_type=cv2.LINE_AA
            )
            cv2.circle(frame, (px_clamped, py_clamped), 4, arrow_color, -1)

        # 5. Conflict point marker
        if conflict_point is not None:
            cx = int(round(conflict_point[0]))
            cy = int(round(conflict_point[1]))

            if 0 <= cx < w and 0 <= cy < h:
                cv2.circle(frame, (cx, cy), 9, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

    def draw_hud(
        self,
        frame,
        frame_idx,
        total_frames,
        fps,
        camera_status,
        camera_dx,
        camera_dy,
        active_tracks_count,
        risk_counts,
        conflict_count
    ):
        """Draw a responsive, resolution-aware telemetry HUD."""
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Adapt font and spacing to video resolution
        base_scale = max(0.28, min(0.48, (w / 1400.0) * 0.48))
        thickness = 1

        row_gap = max(19, int(23 * base_scale / 0.48))
        top_padding = max(8, int(10 * base_scale / 0.48))

        # Four separate rows
        hud_h = min(h, top_padding * 2 + row_gap * 4 + 4)

        # Dark translucent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w - 1, hud_h - 1), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)
        cv2.line(frame, (0, hud_h - 1), (w - 1, hud_h - 1), (80, 80, 80), 1)

        # Automatically fit text within available width
        def put_fit(text, x, y, color, max_width=None):
            available_width = max_width if max_width is not None else w - x - 10
            scale = base_scale

            while scale > 0.20:
                (text_w, _), _ = cv2.getTextSize(text, font, scale, thickness)
                if text_w <= available_width:
                    break
                scale -= 0.02

            cv2.putText(
                frame,
                text,
                (x, y),
                font,
                max(0.20, scale),
                color,
                thickness,
                cv2.LINE_AA
            )

        # Row 1: Project title
        put_fit(
            "TWO-WHEELER HAZARD PRIORITIZATION",
            12,
            top_padding + row_gap,
            (0, 240, 255)
        )

        # Row 2: Video and processing information
        sub_info = (
            f"Frame: {frame_idx}/{total_frames} | "
            f"{fps:.1f} FPS | Camera: {self.preset_name.upper()}"
        )
        put_fit(sub_info, 12, top_padding + row_gap * 2, (210, 210, 210))

        # Row 3: Camera motion information
        cam_color = (
            (0, 255, 0)
            if "ESTIMATED" in str(camera_status).upper()
            else (0, 165, 255)
        )
        cam_text = (
            f"Ego Motion: {camera_status} | "
            f"dx: {camera_dx:+.1f} | "
            f"dy: {camera_dy:+.1f}"
        )
        put_fit(cam_text, 12, top_padding + row_gap * 3, cam_color)

        # Row 4: Tracks, conflicts and risk breakdown
        high_cnt = risk_counts.get("HIGH", 0)
        med_cnt = risk_counts.get("MEDIUM", 0)
        low_cnt = risk_counts.get("LOW", 0)

        risk_text = (
            f"Tracks: {active_tracks_count} | "
            f"Conflicts: {conflict_count} | "
            f"HIGH: {high_cnt} | "
            f"MED: {med_cnt} | "
            f"LOW: {low_cnt}"
        )
        put_fit(risk_text, 12, top_padding + row_gap * 4, (255, 255, 255))