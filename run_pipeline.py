

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import config
from camera_motion import CameraMotionEstimator
from lane_geometry import LaneCorridorManager
from risk_engine import RiskEngine
from trajectory_predictor import TrajectoryPredictor
from visualizer import Visualizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Context-Aware Road Hazard Prioritization for Two-Wheeler Safety"
    )
    parser.add_argument(
        "--video",
        type=str,
        default="test_videos/front.mp4",
        help="Path to input video file (e.g. test_videos/front.mp4)"
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="auto",
        choices=["auto", "front", "helmet", "rear"],
        help="Camera perspective preset (default: auto-detected from video name)"
    )
    parser.add_argument(
        "--output_video",
        type=str,
        default=None,
        help="Path for output annotated video (default: outputs/<name>_prioritized.mp4)"
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Path for output structured CSV (default: outputs/<name>_records.csv)"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headlessly without opening an OpenCV GUI window"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=config.CONFIDENCE_THRESHOLD,
        help="YOLO detection confidence threshold"
    )
    parser.add_argument(
        "--horizon",
        type=float,
        default=config.PREDICTION_HORIZON,
        help="Trajectory prediction horizon in seconds"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to process (useful for quick verification)"
    )
    parser.add_argument(
        "--use-ipm",
        action="store_true",
        help="Enable Inverse Perspective Mapping (Bird's-Eye View) trajectory forecasting"
    )
    return parser.parse_args()


def process_video(
    video_path,
    camera_type="auto",
    output_video_path=None,
    output_csv_path=None,
    display=False,
    conf_threshold=0.35,
    horizon_seconds=1.0,
    max_frames=None,
    use_ipm=False
):
    start_time = time.time()

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Input video not found: {video_path}")

    # Determine camera preset
    preset_key = camera_type
    if preset_key == "auto":
        lower = video_path.lower()
        if "helmet" in lower:
            preset_key = "helmet"
        elif "rear" in lower:
            preset_key = "rear"
        else:
            preset_key = "front"

    preset = config.CAMERA_PRESETS[preset_key]
    print(f"\n=======================================================")
    print(f"ROAD HAZARD PRIORITIZATION PIPELINE")
    print(f"=======================================================")
    print(f"Input Video:        {video_path}")
    print(f"Camera Preset:      {preset['name']} ({preset_key})")
    print(f"Camera Description: {preset['description']}")
    print(f"Prediction Horizon: {horizon_seconds:.1f}s")
    print(f"Confidence Thresh:  {conf_threshold:.2f}")
    print(f"IPM (BEV) Mode:     {'ENABLED' if use_ipm else 'DISABLED (2D Image-Space)'}")

    # Open video capture
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames and max_frames < total_frames:
        total_frames = max_frames

    # Prepare output paths
    os.makedirs("outputs", exist_ok=True)
    video_base = Path(video_path).stem
    if output_video_path is None:
        output_video_path = f"outputs/{video_base}_{preset_key}_prioritized.mp4"
    if output_csv_path is None:
        output_csv_path = f"outputs/{video_base}_{preset_key}_records.csv"
    summary_path = f"outputs/{video_base}_{preset_key}_summary.json"

    out_writer = cv2.VideoWriter(
        output_video_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )
    if not out_writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video writer for {output_video_path}")

    # Initialize modules
    print("Loading YOLO model...")
    model = YOLO(config.MODEL_PATH)

    ego_poly = config.scale_polygon(preset["ego_lane"], width, height)
    left_poly = config.scale_polygon(preset["left_lane"], width, height)
    right_poly = config.scale_polygon(preset["right_lane"], width, height)
    buffer_margin = int(preset.get("buffer_margin_pixels", 60) * (width / 1920.0))

    lane_manager = LaneCorridorManager(
        ego_poly, left_poly, right_poly,
        buffer_margin=buffer_margin, width=width, height=height
    )
    motion_estimator = CameraMotionEstimator(
        width, height, mask_height_ratio=preset["feature_mask_height_ratio"]
    )
    predictor = TrajectoryPredictor(
        horizon_seconds=horizon_seconds,
        prediction_steps=config.PREDICTION_STEPS,
        use_ipm=use_ipm
    )
    risk_engine = RiskEngine()
    visualizer = Visualizer(camera_preset_name=preset_key)

    # Setup CSV Writer
    csv_file = open(output_csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_headers = [
        "frame",
        "timestamp_seconds",
        "track_id",
        "class",
        "confidence",
        "spatial_priority_score",
        "risk_category",
        "ego_lane_status",
        "camera_motion_status",
        "estimated_image_velocity_x",
        "estimated_image_velocity_y",
        "estimated_image_speed",
        "predicted_future_x",
        "predicted_future_y",
        "trajectory_state",
        "conflict_confirmed"
    ]
    csv_writer.writerow(csv_headers)

    # Statistics accumulators
    frame_count = 0
    total_detections = 0
    unique_tracks = set()
    risk_category_counts = defaultdict(int)
    trajectory_state_counts = defaultdict(int)
    camera_success_count = 0
    camera_fallback_count = 0
    confirmed_conflicts_total = 0

    print("Processing video frames...")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if max_frames and frame_count > max_frames:
                break

            timestamp = (frame_count - 1) / fps
            current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # 1. Camera Motion Estimation
            (
                affine_matrix,
                cam_dx,
                cam_dy,
                inlier_cnt,
                inlier_rat,
                med_err,
                cam_success
            ) = motion_estimator.estimate(current_gray)

            if cam_success:
                camera_success_count += 1
                cam_status_str = "ESTIMATED"
            else:
                camera_fallback_count += 1
                cam_status_str = "FALLBACK_IDENTITY"

            # Record inter-frame transform for coordinate alignment
            predictor.record_step_transform(frame_count, affine_matrix)

            # 2. Object Detection & ByteTrack Tracking
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=conf_threshold,
                verbose=False
            )
            result = results[0]

            active_frame_tracks = []
            frame_risk_counts = defaultdict(int)
            frame_conflict_count = 0

            # Draw static corridors first
            visualizer.draw_corridors(frame, lane_manager)

            if result.boxes is not None:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id not in config.ROAD_USER_CLASSES:
                        continue

                    class_name = config.ROAD_USER_CLASSES[cls_id]
                    confidence = float(box.conf[0])
                    track_id = int(box.id[0]) if box.id is not None else -1

                    total_detections += 1
                    if track_id >= 0:
                        unique_tracks.add(track_id)
                        active_frame_tracks.append(track_id)

                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    center_x = int((x1 + x2) / 2)
                    bottom_x, bottom_y = center_x, y2
                    bottom_anchor = (bottom_x, bottom_y)

                    # 3. Lane Geometry Spatial Assessment
                    ego_zone, signed_dist = lane_manager.classify_anchor_location(bottom_anchor)
                    bbox_overlap = lane_manager.compute_bbox_overlap((x1, y1, x2, y2))

                    # 4. Trajectory Prediction & Conflict Confirmation
                    pred_pt = None
                    vx = vy = speed = 0.0
                    is_pred_valid = False
                    pred_x_str = pred_y_str = ""
                    trajectory_state = "INSUFFICIENT HISTORY"
                    conflict_confirmed = False
                    conflict_count = 0
                    conflict_pt = None

                    if track_id >= 0:
                        predictor.add_observation(track_id, frame_count, timestamp, bottom_anchor)
                        (
                            pred_pt,
                            vx,
                            vy,
                            speed,
                            is_pred_valid,
                            reject_reason
                        ) = predictor.estimate_velocity_and_predict(
                            track_id, frame_count, bottom_anchor, width, height,
                            lane_manager=lane_manager
                        )

                        (
                            trajectory_state,
                            conflict_confirmed,
                            conflict_count,
                            conflict_pt
                        ) = predictor.evaluate_trajectory_state(
                            track_id,
                            bottom_anchor,
                            pred_pt,
                            ego_zone,
                            lane_manager,
                            is_pred_valid
                        )

                        if pred_pt is not None:
                            pred_x_str = round(pred_pt[0], 2)
                            pred_y_str = round(pred_pt[1], 2)

                    else:
                        trajectory_state = "UNTRACKED"

                    # 5. Risk Scoring & Category Classification
                    (
                        risk_score,
                        risk_category,
                        risk_color
                    ) = risk_engine.evaluate(
                        class_name=class_name,
                        confidence=confidence,
                        bbox_xyxy=(x1, y1, x2, y2),
                        bottom_anchor=bottom_anchor,
                        ego_zone=ego_zone,
                        ego_overlap=bbox_overlap,
                        signed_dist_to_ego=signed_dist,
                        trajectory_state=trajectory_state,
                        conflict_confirmed=conflict_confirmed,
                        frame_width=width,
                        frame_height=height
                    )

                    # Accumulate counts
                    risk_category_counts[risk_category] += 1
                    trajectory_state_counts[trajectory_state] += 1
                    frame_risk_counts[risk_category] += 1
                    if conflict_confirmed:
                        confirmed_conflicts_total += 1
                        frame_conflict_count += 1

                    # 6. Structured CSV Logging
                    csv_writer.writerow([
                        frame_count,
                        round(timestamp, 3),
                        track_id,
                        class_name,
                        round(confidence, 3),
                        risk_score,
                        risk_category,
                        ego_zone,
                        cam_status_str,
                        round(vx, 2),
                        round(vy, 2),
                        round(speed, 2),
                        pred_x_str,
                        pred_y_str,
                        trajectory_state,
                        conflict_confirmed
                    ])

                    # 7. Draw Visual Annotations
                    visualizer.draw_object(
                        frame=frame,
                        track_id=track_id,
                        class_name=class_name,
                        confidence=confidence,
                        bbox_xyxy=(x1, y1, x2, y2),
                        bottom_anchor=bottom_anchor,
                        risk_score=risk_score,
                        risk_category=risk_category,
                        risk_color=risk_color,
                        trajectory_state=trajectory_state,
                        conflict_confirmed=conflict_confirmed,
                        conflict_count=conflict_count,
                        predicted_point=pred_pt,
                        conflict_point=conflict_pt,
                        speed_px_sec=speed
                    )

            # Cleanup expired tracks
            predictor.prune_lost_tracks(active_frame_tracks, frame_count)

            # 8. Draw Top Telemetry HUD
            visualizer.draw_hud(
                frame=frame,
                frame_idx=frame_count,
                total_frames=total_frames,
                fps=fps,
                camera_status=cam_status_str,
                camera_dx=cam_dx,
                camera_dy=cam_dy,
                active_tracks_count=len(active_frame_tracks),
                risk_counts=frame_risk_counts,
                conflict_count=frame_conflict_count
            )

            # Write output video frame
            out_writer.write(frame)

            if display:
                cv2.imshow("Two-Wheeler Hazard Prioritization", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Processing interrupted by user.")
                    break

            if frame_count % 30 == 0 or frame_count == total_frames:
                elapsed = time.time() - start_time
                fps_proc = frame_count / elapsed if elapsed > 0 else 0
                print(f"Processed {frame_count}/{total_frames} frames ({fps_proc:.1f} FPS)")

    finally:
        cap.release()
        out_writer.release()
        csv_file.close()
        if display:
            cv2.destroyAllWindows()

    total_time = time.time() - start_time
    avg_fps = frame_count / total_time if total_time > 0 else 0
    cam_success_rate = (
        (camera_success_count / max(1, camera_success_count + camera_fallback_count)) * 100.0
    )

    summary = {
        "video": video_path,
        "camera_preset": preset_key,
        "use_ipm": use_ipm,
        "total_frames_processed": frame_count,
        "resolution": f"{width}x{height}",
        "video_fps": fps,
        "processing_time_seconds": round(total_time, 2),
        "average_processing_fps": round(avg_fps, 2),
        "total_detections": total_detections,
        "unique_track_ids": len(unique_tracks),
        "risk_category_counts": dict(risk_category_counts),
        "trajectory_state_counts": dict(trajectory_state_counts),
        "confirmed_conflict_frames": confirmed_conflicts_total,
        "camera_motion_estimation": {
            "success_frames": camera_success_count,
            "fallback_frames": camera_fallback_count,
            "success_rate_percent": round(cam_success_rate, 2),
            "camera_resets": motion_estimator.reset_count
        },
        "output_video": output_video_path,
        "output_csv": output_csv_path
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    # Print summary report
    print("\n" + "=" * 55)
    print("PROCESSING SUMMARY REPORT")
    print("=" * 55)
    print(f"Video:                   {video_path}")
    print(f"Camera Preset:           {preset_key.upper()}")
    print(f"Total Frames Processed:  {frame_count}")
    print(f"Processing Time:         {total_time:.2f}s ({avg_fps:.1f} FPS)")
    print(f"Total Detections:        {total_detections}")
    print(f"Unique Track IDs:        {len(unique_tracks)}")
    print(f"Camera Motion Success:   {cam_success_rate:.1f}% ({camera_success_count}/{camera_success_count + camera_fallback_count})")
    print("-" * 55)
    print("Risk Category Breakdown:")
    for cat in ["HIGH", "MEDIUM", "LOW", "NO WARNING"]:
        print(f"  {cat:12s}: {risk_category_counts.get(cat, 0):4d}")
    print("-" * 55)
    print("Trajectory State Breakdown:")
    for st, count in sorted(trajectory_state_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {st:28s}: {count:4d}")
    print("=" * 55)
    print(f"Output Video:  {output_video_path}")
    print(f"Output CSV:    {output_csv_path}")
    print(f"Summary JSON:  {summary_path}")
    print("=" * 55 + "\n")

    return summary


def main():
    args = parse_args()
    process_video(
        video_path=args.video,
        camera_type=args.camera,
        output_video_path=args.output_video,
        output_csv_path=args.output_csv,
        display=not args.no_display,
        conf_threshold=args.conf,
        horizon_seconds=args.horizon,
        max_frames=args.max_frames,
        use_ipm=args.use_ipm
    )


if __name__ == "__main__":
    main()
