"""
Context-Aware Risk Assessment Engine.

Computes a multi-factor hazard priority score (0-100) and maps to discrete
Risk Categories (NO WARNING, LOW, MEDIUM, HIGH) while maintaining strict
separation from Trajectory States.
"""

import config


class RiskEngine:
    def __init__(self):
        pass

    def evaluate(
        self,
        class_name,
        confidence,
        bbox_xyxy,
        bottom_anchor,
        ego_zone,
        ego_overlap,
        signed_dist_to_ego,
        trajectory_state,
        conflict_confirmed,
        frame_width=1920,
        frame_height=1080
    ):
        """
        Evaluate context-aware risk score and category.
        Returns:
            score (int: 0 to 100)
            category (str: 'NO WARNING', 'LOW', 'MEDIUM', 'HIGH')
            color (tuple BGR)
        """
        x1, y1, x2, y2 = bbox_xyxy
        bw = max(0, x2 - x1)
        bh = max(0, y2 - y1)
        area_ratio = (bw * bh) / float(frame_width * frame_height)

        # Bottom anchor proximity to rider (y2 closer to frame_height means closer to rider)
        y_proximity = max(0.0, min(1.0, (bottom_anchor[1] - 0.40 * frame_height) / (0.60 * frame_height)))

        # 1. Base Score
        score = 10.0

        # Class hazard weight
        class_weight = config.CLASS_HAZARD_WEIGHTS.get(class_name, 1.0)
        score += 5.0 * (class_weight - 1.0)

        # 2. Spatial Proximity Components
        # Bounding box size ratio
        if area_ratio >= 0.08:
            score += 25.0
        elif area_ratio >= 0.04:
            score += 18.0
        elif area_ratio >= 0.015:
            score += 10.0
        elif area_ratio >= 0.005:
            score += 5.0

        # Vertical proximity (closer objects along road)
        score += y_proximity * 15.0

        # Ego-corridor presence / overlap
        if ego_zone == "INSIDE_EGO_LANE":
            score += 25.0
            if ego_overlap >= 0.50:
                score += 10.0
            elif ego_overlap >= 0.20:
                score += 5.0
        elif "BUFFER" in ego_zone:
            score += 12.0
        elif "ADJACENT" in ego_zone:
            score += 2.0  # Minimal baseline addition for simply being on the road
        else:
            score += 0.0

        # 3. Trajectory & Dynamic Threat Components
        if conflict_confirmed:
            score += 25.0
        elif trajectory_state in ("POTENTIAL LANE INTRUSION", "POTENTIAL PATH CONFLICT"):
            score += 15.0
        elif trajectory_state == "CURRENTLY IN EGO LANE":
            score += 10.0
        elif trajectory_state == "ADJACENT LANE":
            # Driving parallel in adjacent lane is normal traffic: cap or attenuate risk
            score = min(score, 40.0)

        # Clamp score between 0 and 100
        final_score = int(round(max(0.0, min(100.0, score))))

        # Determine Risk Category
        if final_score >= 70:
            category = "HIGH"
            color = (0, 0, 255)       # Red
        elif final_score >= 45:
            category = "MEDIUM"
            color = (0, 165, 255)     # Orange
        elif final_score >= 20:
            category = "LOW"
            color = (0, 255, 255)     # Yellow
        else:
            category = "NO WARNING"
            color = (0, 255, 0)       # Green

        return final_score, category, color
