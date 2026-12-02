# Context-Aware Road Hazard Prioritization for Two-Wheeler Safety

[![Python](https://img.shields.io/badge/Python-3.11.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv11n](https://img.shields.io/badge/Detection-YOLOv11n-00FFFF)](https://docs.ultralytics.com/)
[![Tracking](https://img.shields.io/badge/Tracking-ByteTrack-2E8B57)](https://docs.ultralytics.com/modes/track/)
[![OpenCV](https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)

A multi-view computer vision pipeline built for two-wheeler **Advanced Rider Assistance Systems (ARAS)** in dense, unstructured traffic. Using **YOLOv11n**, **ByteTrack**, and **OpenCV**, the system isolates genuine ego-path intrusions from harmless parallel traffic while compensating for handlebar vibration and rider head motion across front, helmet, and rear camera mounts.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [System Architecture](#system-architecture)
- [Pipeline Stages](#pipeline-stages)
- [Experimental Results](#experimental-results)
- [Visual Frame Inspection](#visual-frame-inspection)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [CLI Reference](#cli-reference)
- [Output Telemetry Schema](#output-telemetry-schema)
- [Scope & Methodological Notes](#scope--methodological-notes)

---

## Problem Statement

Conventional forward-collision warning prototypes often treat the entire visible road surface as a single danger zone. On two-wheelers navigating dense, multi-lane, or unstructured traffic, this causes two major failure modes:

1. **Adjacent-Lane False Alarms:** Vehicles travelling safely in parallel lanes trigger persistent high-severity alerts.
2. **Ego-Motion Distortion:** Handlebar vibrations and rider head turns induce apparent motion in static background and parallel road users, corrupting trajectory forecasts.

This pipeline addresses both issues by combining **upper-frame camera-motion stabilization**, **motion-compensated linear trajectory forecasting**, **perspective-calibrated ego-corridor zoning**, and **temporal conflict confirmation**.

---

## System Architecture

```mermaid
flowchart TD
    A["Input Video Stream<br/>(Front / Helmet / Rear)"] --> B["YOLOv11n Object Detection<br/>6 Road-User Classes"]
    B --> C["ByteTrack Multi-Object Tracking<br/>Persistent Track IDs"]
    A --> D["Camera-Motion Stabilization<br/>Upper-Frame Shi-Tomasi + Lucas-Kanade + RANSAC<br/>with Identity Fallback"]
    C --> E["Motion-Compensated Trajectory Forecasting<br/>1.0s Linear Extrapolation"]
    D --> E
    E --> F["Perspective-Calibrated Spatial Zoning<br/>Ego-Lane Corridor / Lateral Buffer / Adjacent Lanes"]
    F --> G["Context-Aware Risk Scoring (0–100)<br/>+ Adjacent-Lane Severity Capping"]
    G --> H["3-of-5 Temporal Confirmation Filter"]
    H --> I["Prioritized Video Overlay + Frame CSV + Run JSON"]
```

---

## Pipeline Stages

1. **Detection & Multi-Object Tracking (`run_pipeline.py`, `config.py`)**
   Detects six road-user classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`) using **YOLOv11n** (`yolo11n.pt`, default confidence threshold `0.35`) and maintains persistent track identities across frames via **ByteTrack**.

2. **Camera-Motion Compensation (`camera_motion.py`)**
   Extracts Shi-Tomasi corner features strictly from the upper background region (`46%–55%` mask height depending on camera preset) to avoid foreground traffic bias, tracks point displacement with Lucas-Kanade optical flow, and estimates a partial affine matrix via RANSAC. If feature count or inlier ratio falls below threshold, a non-destructive identity fallback preserves track history without wiping motion buffers.

3. **Motion-Compensated Trajectory Forecasting (`trajectory_predictor.py`)**
   Applies the inverse camera-motion transformation to historical track centroids over a 15-frame sliding window and extrapolates a **1.0-second** future path (`20` sampled steps) in stabilized image coordinates, filtering implausible velocity outliers (`> 1400 px/s`).

4. **Perspective-Calibrated Spatial Zoning (`lane_geometry.py`)**
   Evaluates current bottom-center footprints and predicted trajectories against resolution-independent normalized polygons—**Ego-Lane Corridor**, **Lateral Buffer**, and **Left/Right Adjacent Lanes**—calibrated for `front`, `helmet`, and `rear` mounts.

5. **Context-Aware Risk Scoring & Temporal Filtering (`risk_engine.py`, `visualizer.py`)**
   Computes a **0–100** hazard priority score combining class vulnerability weights, bounding-box area ratio, vertical proximity, spatial zone overlap, and predicted path intrusion:
   - **Risk Tiers:** `HIGH` (`70–100`), `MEDIUM` (`45–69`), `LOW` (`20–44`), `NO WARNING` (`0–19`).
   - **Adjacent-Lane Attenuation:** Road users travelling parallel in `ADJACENT LANE` are capped at a score of `40` (`LOW`) to suppress parallel-traffic false alarms.
   - **Temporal Confirmation:** Requires **3 of the last 5 frames** (`MIN_CONFLICT_OBSERVATIONS = 3` in `CONFIRMATION_WINDOW = 5`) before confirming a predicted path conflict.

---

## Experimental Results

Evaluated in `outputs/evaluation_report.md` against the legacy broad-road ROI baseline (`final_road_risk.py`) across **775** object observations (`120` frames) on `test_videos/front.mp4`:

| Metric | Legacy Broad-Road Baseline | Context-Aware Pipeline | Impact |
| :--- | :---: | :---: | :--- |
| **Road / Ego Corridor Filter** | Broad Road Polygon (94% bottom width) | Calibrated Ego Corridor (37% bottom width) | Isolates rider path from flanking lanes |
| **High-Severity Alarms (`HIGH`)** | `321` | `15` | **-95.3%** false high-severity alerts |
| **Adjacent-Lane Identifications** | `0` (no lane separation) | `349` (Left/Right lanes) | Explicit flanking-traffic classification |
| **Camera-Motion Stability** | 95.0% (`6` track-history resets) | **100.0%** (`0` resets) | Unbroken trajectory continuity via identity fallback |
| **Supported Camera Views** | Single-view | `front`, `helmet`, `rear` | Resolution-independent normalized polygons |

### Case Study: Track 30 (Right-Lane Parallel Vehicle in `front.mp4`)
- **Ground Truth Context:** A car travelling forward in the right adjacent lane without intersecting the rider's path.
- **Legacy Baseline:** Triggered **3 `HIGH` risk frames** and **34 broad-ROI frames** due to missing lane boundaries.
- **Context-Aware Pipeline:** Classified in **Right Adjacent Lane (73 frames)** with **0 frames** in the ego corridor and **0 `HIGH` risk frames**.

### Multi-Camera Perspective Summary

| Metric | Front Mount (`front.mp4`) | Helmet Mount (`helmet.mp4`) | Rear Mount (`rear.mp4`) |
| :--- | :---: | :---: | :---: |
| **Resolution & FPS** | 1920x1080 @ 30.0 fps | 1920x1080 @ 30.0 fps | 1920x1080 @ 30.0 fps |
| **Frames Processed** | 120 | 150 | 150 |
| **Camera-Motion Success** | 100.0% | 100.0% | 100.0% |
| **Total Detections / Unique Tracks** | 775 / 34 | 592 / 16 | 448 / 22 |
| **Confirmed Conflicts / Lane Intrusions** | 75 / 6 | 32 / 4 | 39 / 5 |

---

## Visual Frame Inspection

Qualitative multi-frame inspection grids showing spatial corridor overlays, stabilized trajectories, and prioritized risk labels are available under `inspect_frames/`:

- **Front-Facing Mount:** [`inspect_frames/front_grid.jpg`](inspect_frames/front_grid.jpg)
- **Helmet-Mounted Action Cam:** [`inspect_frames/helmet_grid.jpg`](inspect_frames/helmet_grid.jpg)
- **Rear-Facing Monitor:** [`inspect_frames/rear_grid.jpg`](inspect_frames/rear_grid.jpg)

---

## Repository Structure

```text
road_hazard_prioritization/
├── run_pipeline.py             # Main end-to-end CLI entrypoint
├── config.py                   # Camera presets, thresholds, weights, and model parameters
├── camera_motion.py            # Upper-frame Shi-Tomasi + Lucas-Kanade + RANSAC estimator
├── lane_geometry.py            # Perspective-calibrated ego-corridor & buffer polygons
├── trajectory_predictor.py     # Motion-compensated 1.0s linear trajectory extrapolation
├── risk_engine.py              # Context-aware 0–100 risk scorer & adjacent-lane capping
├── visualizer.py               # Bounding box, trajectory, zone polygon, and HUD renderer
├── evaluate.py                 # Quantitative comparison & evaluation report generator
├── yolo11n.pt                  # YOLOv11n pretrained weights
├── test_videos/                # Input video feeds (front, helmet, rear)
├── inspect_frames/             # Multi-view qualitative inspection frames and grids
└── outputs/                    # Prioritized MP4 videos, frame CSVs, and JSON summaries
```

---

## Quick Start

### 1. Environment Setup

Tested on **Python 3.11.9**, **OpenCV**, and **Ultralytics** (Windows 10, Intel Core i5-12450H, 16 GB RAM).

```bash
pip install ultralytics opencv-python numpy pandas
```

### 2. Run the Pipeline

Place input videos in `test_videos/` and run `run_pipeline.py` with the corresponding `--camera` preset (`front`, `helmet`, `rear`, or `auto` to infer from filename):

```bash
# Front-mounted camera feed (headless)
python run_pipeline.py --video test_videos/front.mp4 --camera front --no-display

# Helmet-mounted camera feed
python run_pipeline.py --video test_videos/helmet.mp4 --camera helmet --no-display

# Rear-facing camera feed
python run_pipeline.py --video test_videos/rear.mp4 --camera rear --no-display
```

### 3. Run Baseline Comparison Evaluation

```bash
python evaluate.py
```

This generates `outputs/evaluation_report.md` and `outputs/evaluation_comparison.json`.

---

## CLI Reference

`run_pipeline.py` supports the following arguments:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--video` | `test_videos/front.mp4` | Path to the input video file |
| `--camera` | `auto` | Camera perspective preset (`auto`, `front`, `helmet`, `rear`) |
| `--output_video` | `outputs/<name>_<camera>_prioritized.mp4` | Output path for the annotated video |
| `--output_csv` | `outputs/<name>_<camera>_records.csv` | Output path for per-frame track telemetry |
| `--no-display` | `False` | Run headlessly without opening an OpenCV preview window |
| `--conf` | `0.35` | YOLO detection confidence threshold |
| `--horizon` | `1.0` | Trajectory prediction horizon in seconds |
| `--max-frames` | `None` | Limit the number of processed frames (useful for quick checks) |

---

## Output Telemetry Schema

Each run writes three artifacts into `outputs/`:

1. **Prioritized Video (`outputs/<name>_<camera>_prioritized.mp4`):** Renders ego-lane/adjacent-lane polygons, camera-motion status, 1.0s predicted trajectories, track IDs, and color-coded risk tiers (`NO WARNING`, `LOW`, `MEDIUM`, `HIGH`).
2. **Frame-Level Records (`outputs/<name>_<camera>_records.csv`):** Per-frame, per-track telemetry with the following columns:
   - `frame`, `timestamp_seconds`, `track_id`, `class`, `confidence`
   - `spatial_priority_score`, `risk_category`, `ego_lane_status`, `camera_motion_status`
   - `estimated_image_velocity_x`, `estimated_image_velocity_y`, `estimated_image_speed`
   - `predicted_future_x`, `predicted_future_y`, `trajectory_state`, `conflict_confirmed`
3. **Run Summary (`outputs/<name>_<camera>_summary.json`):** Aggregate frame count, resolution, processing time and FPS, risk category counts, trajectory state counts, and camera-motion success/fallback statistics.

---

## Scope & Methodological Notes

- **Calibrated Geometric Corridors:** The ego-lane, buffer, and adjacent-lane regions are perspective-calibrated normalized polygons defined per camera mount in `config.py`, not deep-learning semantic lane segmentation models.
- **Image-Space Kinematics:** Velocities and speeds are computed and logged strictly in `pixels/second` in stabilized image coordinates; no uncalibrated claims of physical distance (meters) or real-world speed (km/h) are made.
- **Path-Hazard Warning:** `CONFIRMED PREDICTED CONFLICT` indicates that an object's linearly extrapolated path enters the rider's corridor for at least 3 of the last 5 frames—it is an early path-intrusion warning rather than a guaranteed physical collision.
