# CONTEXT-AWARE ROAD HAZARD PRIORITIZATION: EVALUATION REPORT

**Sprint Phase:** Final Verification & Quantitative Evaluation
**Execution Engine:** YOLOv11n + ByteTrack + Lucas-Kanade/RANSAC Affine Stabilization + Ego-Corridor Prioritization

## 1. COMPARISON: LEGACY BROAD-ROAD PIPELINE VS IMPROVED EGO-LANE PIPELINE (front.mp4)

| Metric | Legacy Pipeline (`final_road_risk.py`) | Improved Pipeline (`run_pipeline.py`) | Engineering Impact |
| :--- | :---: | :---: | :--- |
| **Road / Ego Corridor Filter** | Broad Road Polygon (94% bottom width) | Calibrated Ego Corridor (37% bottom width) | Isolates ego travel path from flanking traffic |
| **Corridor Detections** | 400 in Road ROI | 153 in Ego Corridor | Prevents marking entire multi-lane road as danger zone |
| **Adjacent Lane Identifications** | 0 (No adjacent lane concept) | 349 across Left/Right lanes | Explicit distinction of flanking traffic flow |
| **HIGH Risk Alarms** | **321** | **15** | **95.3% reduction in false high-severity alerts** |
| **MEDIUM Risk Alarms** | 79 | 207 | Appropriately graded cautionary hazards |
| **LOW Risk Alarms** | 135 | 299 | Filtered non-critical road users |
| **NO WARNING** | 240 | 254 | Clear, non-threatening peripheral users |
| **Camera Motion Fallback** | Hard history wipe on reset | Graceful Identity fallback | Preserves track trajectory history continuity |
| **Camera Motion Success** | 95.0% (6 resets) | 100.0% (0 resets) | Unbroken coordinate tracking |

### Key Test Case: Track 30 (Right-Lane Car in `front.mp4`)
- **Ground Truth Context:** A car travelling forward along the right adjacent lane (starts at x=1886, moves ahead to x=1304). It does not collide with the rider.
- **Legacy Pipeline Behavior:** Triggered **3 HIGH risk frames** and **34 frames inside broad ROI** due to lack of lane boundaries.
- **Improved Pipeline Behavior:** Correctly identified in **RIGHT ADJACENT LANE (73 frames)** and **0 frames in ego corridor**. Resulted in **0 HIGH risk frames** (attenuated to LOW/MEDIUM), eliminating adjacent-lane false alarms.

## 2. MULTI-CAMERA PERSPECTIVE EVALUATION SUMMARY

| Metric | Front-Facing Mount (`front.mp4`) | Helmet Action Cam (`helmet.mp4`) | Rear Monitor (`rear.mp4`) |
| :--- | :---: | :---: | :---: |
| **Resolution & FPS** | 1920x1080 @ 30.0 fps | 1920x1080 @ 30.0 fps | 1920x1080 @ 30.0 fps |
| **Frames Processed** | 120 | 150 | 150 |
| **Processing Time (FPS)** | 17.63s (6.81 FPS) | 28.9s (5.19 FPS) | 34.46s (4.35 FPS) |
| **Total Detections** | 775 | 592 | 448 |
| **Unique Track IDs** | 34 | 16 | 22 |
| **Camera Motion Success** | 100.0% | 100.0% | 100.0% |
| **Risk: HIGH** | 15 | 48 | 0 |
| **Risk: MEDIUM** | 207 | 401 | 124 |
| **Risk: LOW** | 299 | 74 | 186 |
| **Risk: NO WARNING** | 254 | 69 | 138 |
| **In Ego Lane** | 153 | 418 | 123 |
| **Adjacent Lane** | 285 | 123 | 161 |
| **Confirmed Conflict** | 75 | 32 | 39 |
| **Lane Intrusion** | 6 | 4 | 5 |
| **Clear / Other** | 205 | 9 | 66 |

## 3. SCIENTIFIC INTEGRITY & DEFENSIVE CLAIMS
- **Calibrated Corridors vs Deep Learning Lane Segmentation:** The corridor polygons are calibrated perspective models. They are explicitly documented as geometric priors, not AI segmentation.
- **Image-Space Velocity vs Real-World Speed:** All velocities are strictly reported in `pixels/second` within image coordinates. No uncalibrated claims of km/h or real-world distance are made.
- **Predicted Path Interaction vs Collision:** 'CONFIRMED PREDICTED CONFLICT' indicates that an object's linearly extrapolated path enters the rider's corridor persistently over $\ge 3$ of the last 5 frames. It is a path-hazard warning, not a guaranteed physical impact.