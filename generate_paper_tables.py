"""
Standalone Paper Benchmark & Table Generator (Section V).

Reads existing CSV and JSON telemetry logs (without modifying any existing outputs)
and prints publication-ready Markdown and LaTeX tables for:
1. Progressive Ablation Study (HIGH, MEDIUM, LOW, NO WARNING counts)
2. Challenging Scenarios & Edge-Case Summary (frames, observations, risk breakdown,
   and camera-motion estimation success rate)
"""

import csv
import json
import os
from collections import Counter


RISK_TIERS = ("HIGH", "MEDIUM", "LOW", "NO WARNING")


def count_risk_tiers_from_csv(csv_path):
    """Count risk categories from a telemetry CSV using either 'priority' or 'risk_category'."""
    if not os.path.exists(csv_path):
        return None

    counts = Counter()
    total = 0
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return None
        col = "risk_category" if "risk_category" in reader.fieldnames else "priority"
        for row in reader:
            tier = row.get(col, "").strip()
            if tier:
                counts[tier] += 1
                total += 1

    return {
        "HIGH": counts.get("HIGH", 0),
        "MEDIUM": counts.get("MEDIUM", 0),
        "LOW": counts.get("LOW", 0),
        "NO WARNING": counts.get("NO WARNING", 0),
        "TOTAL": total,
    }


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_ablation_rows():
    """Collect progressive ablation metrics from existing CSV logs."""
    stages = [
        ("Broad-ROI Baseline (Legacy)", "final_risk_data.csv"),
        ("Camera-Motion Compensated", "camera_compensated_risk_data.csv"),
        ("Context-Aware Spatial Zoning", "context_aware_risk_data.csv"),
        ("Trajectory Forecasting", "trajectory_risk_data.csv"),
        ("3-of-5 Temporal Confirmation", "temporal_risk_data.csv"),
        ("Ego-Corridor Context-Aware Pipeline", "outputs/front_front_records.csv"),
    ]

    rows = []
    for label, path in stages:
        stats = count_risk_tiers_from_csv(path)
        if stats is not None:
            rows.append((label, path, stats))
    return rows


def build_edge_case_rows():
    """Collect challenging scenario and edge-case metrics from summary JSON files."""
    scenarios = [
        ("Edge Case 1 (Front)", "outputs/edge_case1_front_summary.json"),
        ("Edge Case 2 (Front)", "outputs/edge_case2_front_summary.json"),
        ("Helmet Edge Case (720p)", "outputs/helmet_edge1_720p_helmet_summary.json"),
        ("Helmet Night (720p)", "outputs/helmet_night_720p_helmet_summary.json"),
    ]

    rows = []
    for label, path in scenarios:
        data = load_json(path)
        if data is None:
            continue
        risk = data.get("risk_category_counts", {})
        cam = data.get("camera_motion_estimation", {})
        rows.append({
            "label": label,
            "preset": data.get("camera_preset", "—"),
            "resolution": data.get("resolution", "—"),
            "frames": int(data.get("total_frames_processed", 0)),
            "observations": int(data.get("total_detections", 0)),
            "HIGH": int(risk.get("HIGH", 0)),
            "MEDIUM": int(risk.get("MEDIUM", 0)),
            "LOW": int(risk.get("LOW", 0)),
            "NO WARNING": int(risk.get("NO WARNING", 0)),
            "cam_success_frames": int(cam.get("success_frames", 0)),
            "cam_total_frames": int(cam.get("success_frames", 0)) + int(cam.get("fallback_frames", 0)),
            "cam_success_rate": float(cam.get("success_rate_percent", 0.0)),
        })
    return rows


def print_ablation_tables(rows):
    print("\n" + "=" * 78)
    print("TABLE 1: PROGRESSIVE ABLATION STUDY (MARKDOWN)")
    print("=" * 78)
    print("| Pipeline Stage | Source Log | HIGH | MEDIUM | LOW | NO WARNING | Total |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for label, path, s in rows:
        print(
            f"| {label} | `{path}` | {s['HIGH']} | {s['MEDIUM']} | "
            f"{s['LOW']} | {s['NO WARNING']} | {s['TOTAL']} |"
        )

    print("\n" + "=" * 78)
    print("TABLE 1: PROGRESSIVE ABLATION STUDY (LATEX)")
    print("=" * 78)
    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\caption{Progressive Ablation Study of Risk Category Distributions on \texttt{front.mp4}}")
    print(r"\label{tab:ablation_study}")
    print(r"\begin{tabular}{lccccc}")
    print(r"\toprule")
    print(r"Pipeline Stage & HIGH & MEDIUM & LOW & NO WARNING & Total \\")
    print(r"\midrule")
    for label, _, s in rows:
        safe_label = label.replace("_", r"\_")
        print(
            f"{safe_label} & {s['HIGH']} & {s['MEDIUM']} & "
            f"{s['LOW']} & {s['NO WARNING']} & {s['TOTAL']} \\\\"
        )
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


def print_edge_case_tables(rows):
    if not rows:
        print("\n[WARN] No edge-case summary JSON files found.")
        return

    tot_frames = sum(r["frames"] for r in rows)
    tot_obs = sum(r["observations"] for r in rows)
    tot_high = sum(r["HIGH"] for r in rows)
    tot_med = sum(r["MEDIUM"] for r in rows)
    tot_low = sum(r["LOW"] for r in rows)
    tot_nw = sum(r["NO WARNING"] for r in rows)
    tot_cam_ok = sum(r["cam_success_frames"] for r in rows)
    tot_cam_all = sum(r["cam_total_frames"] for r in rows)
    agg_cam_rate = (tot_cam_ok / tot_cam_all * 100.0) if tot_cam_all > 0 else 0.0

    print("\n" + "=" * 78)
    print("TABLE 2: CHALLENGING SCENARIOS & EDGE-CASE SUMMARY (MARKDOWN)")
    print("=" * 78)
    print(
        "| Scenario | Resolution | Frames | Observations | HIGH | MEDIUM | LOW | NO WARNING | Cam. Success (%) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| {r['label']} | {r['resolution']} | {r['frames']} | {r['observations']} | "
            f"{r['HIGH']} | {r['MEDIUM']} | {r['LOW']} | {r['NO WARNING']} | {r['cam_success_rate']:.2f}% |"
        )
    print(
        f"| **Aggregate / Total** | — | **{tot_frames}** | **{tot_obs}** | "
        f"**{tot_high}** | **{tot_med}** | **{tot_low}** | **{tot_nw}** | **{agg_cam_rate:.2f}%** |"
    )

    print("\n" + "=" * 78)
    print("TABLE 2: CHALLENGING SCENARIOS & EDGE-CASE SUMMARY (LATEX)")
    print("=" * 78)
    print(r"\begin{table*}[htbp]")
    print(r"\centering")
    print(r"\caption{Challenging Scenarios and Edge-Case Benchmark Summary}")
    print(r"\label{tab:edge_case_summary}")
    print(r"\begin{tabular}{lcccccccc}")
    print(r"\toprule")
    print(
        r"Scenario & Resolution & Frames & Observations & HIGH & MEDIUM & LOW & NO WARNING & Cam. Success (\%) \\"
    )
    print(r"\midrule")
    for r in rows:
        safe_label = r["label"].replace("_", r"\_")
        print(
            f"{safe_label} & {r['resolution']} & {r['frames']} & {r['observations']} & "
            f"{r['HIGH']} & {r['MEDIUM']} & {r['LOW']} & {r['NO WARNING']} & {r['cam_success_rate']:.2f}\% \\\\"
        )
    print(r"\midrule")
    print(
        f"\\textbf{{Aggregate / Total}} & --- & \\textbf{{{tot_frames}}} & \\textbf{{{tot_obs}}} & "
        f"\\textbf{{{tot_high}}} & \\textbf{{{tot_med}}} & \\textbf{{{tot_low}}} & "
        f"\\textbf{{{tot_nw}}} & \\textbf{{{agg_cam_rate:.2f}\\%}} \\\\"
    )
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table*}")


def main():
    ablation_rows = build_ablation_rows()
    edge_case_rows = build_edge_case_rows()

    print_ablation_tables(ablation_rows)
    print_edge_case_tables(edge_case_rows)


if __name__ == "__main__":
    main()
