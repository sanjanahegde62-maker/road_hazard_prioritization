# Context-Aware Road Hazard Prioritization for Two-Wheeler Safety

A multi-view computer vision pipeline designed for two-wheeler Advanced Rider Assistance Systems (ARAS) in dense, unstructured traffic. Built with **YOLOv11n**, **ByteTrack**, and **OpenCV**, the system isolates genuine path intrusions from harmless parallel traffic while compensating for handlebar vibration and rider head motion.

## Key Features
- **Detection & Multi-Object Tracking:** Detects six road-user classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`) with YOLOv11n and maintains consistent IDs via ByteTrack.
- **Camera-Motion Compensation:** Extracts Shi-Tomasi corners from the upper background region, tracks displacement with Lucas-Kanade optical flow, and estimates partial affine transformations via RANSAC with a non-destructive identity fallback.
- **Perspective-Calibrated Spatial Zoning:** Evaluates objects across an ego-lane corridor, lateral buffer, and flanking adjacent lanes using resolution-independent normalized coordinates across `front`, `helmet`, and `rear` camera presets.
- **Trajectory Forecasting & Temporal Confirmation:** Predicts 1.0-second motion-compensated linear trajectories and applies a 3-of-5 frame confirmation rule to suppress transient noise and false alerts.
- **Telemetry & Visualization:** Exports annotated output video alongside frame-level CSV logs and structured JSON run summaries.

## Quick Start
```bash
pip install -r requirements.txt
python run_pipeline.py --video test_videos/front.mp4 --camera front
