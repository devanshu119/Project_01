# file: scripts/temporal_analysis.py
"""
Temporal Analysis Module for Oil Spill Evolution Tracking.

Analyzes multiple SAR images to track spill evolution over time:
    - Area growth/shrinkage rate
    - Centroid movement (drift trajectory)
    - Timeline data for visualization

This module can work with actual sequential images or simulate
temporal progression from a single image for demonstration purposes.
"""
import numpy as np
import cv2
import os
import time
from datetime import datetime, timedelta


def analyze_temporal_sequence(mask_paths, timestamps=None):
    """
    Analyze a sequence of segmentation masks for temporal spill evolution.

    Args:
        mask_paths: List of paths to binary mask images (chronological order).
        timestamps: Optional list of datetime strings. If None, assumes 12h intervals.

    Returns:
        dict with timeline data, growth rates, and trajectory.
    """
    if timestamps is None:
        base = datetime(2025, 3, 15, 6, 0, 0)
        timestamps = [(base + timedelta(hours=12 * i)).isoformat() for i in range(len(mask_paths))]

    timeline = []
    centroids = []

    for i, path in enumerate(mask_paths):
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue

        binary = (mask > 127).astype(np.uint8)
        oil_pixels = int(np.sum(binary))
        total_pixels = mask.shape[0] * mask.shape[1]
        coverage = oil_pixels / total_pixels if total_pixels > 0 else 0

        # Approximate area (assume 10m pixel resolution)
        area_km2 = oil_pixels * 100 / 1_000_000

        # Find centroid of oil region
        ys, xs = np.where(binary > 0)
        if len(xs) > 0:
            cx, cy = float(np.mean(xs)), float(np.mean(ys))
        else:
            cx, cy = mask.shape[1] / 2, mask.shape[0] / 2

        # Count distinct spill regions
        num_labels, _, _, _ = cv2.connectedComponentsWithStats(binary * 255, 4, cv2.CV_32S)
        num_spills = max(0, num_labels - 1)

        # Compute perimeter (boundary length)
        contours, _ = cv2.findContours(binary * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter_px = sum(cv2.arcLength(c, True) for c in contours)

        entry = {
            "timestamp": timestamps[i],
            "frame_index": i,
            "area_km2": round(area_km2, 4),
            "oil_pixels": oil_pixels,
            "coverage_ratio": round(coverage, 4),
            "centroid": [round(cx, 1), round(cy, 1)],
            "num_spills": num_spills,
            "perimeter_px": round(perimeter_px, 1),
        }

        # Growth rate (compared to previous frame)
        if i > 0 and len(timeline) > 0:
            prev_area = timeline[-1]["area_km2"]
            if prev_area > 0:
                growth_rate = (area_km2 - prev_area) / prev_area * 100
            else:
                growth_rate = 100.0 if area_km2 > 0 else 0.0
            entry["growth_rate_pct"] = round(growth_rate, 2)

            # Drift (centroid movement in pixels)
            prev_cx, prev_cy = timeline[-1]["centroid"]
            drift = np.sqrt((cx - prev_cx)**2 + (cy - prev_cy)**2)
            entry["drift_px"] = round(drift, 1)
        else:
            entry["growth_rate_pct"] = 0.0
            entry["drift_px"] = 0.0

        timeline.append(entry)
        centroids.append([cx, cy])

    # Compute summary statistics
    areas = [t["area_km2"] for t in timeline]
    summary = {
        "num_frames": len(timeline),
        "total_duration": timestamps[-1] if timestamps else None,
        "initial_area_km2": areas[0] if areas else 0,
        "final_area_km2": areas[-1] if areas else 0,
        "peak_area_km2": max(areas) if areas else 0,
        "avg_growth_rate_pct": round(np.mean([t["growth_rate_pct"] for t in timeline[1:]]), 2) if len(timeline) > 1 else 0,
        "total_drift_px": round(sum(t["drift_px"] for t in timeline), 1),
        "trajectory": centroids,
    }

    return {"timeline": timeline, "summary": summary}


def simulate_temporal_from_single(mask_path, num_frames=6):
    """
    Generate a simulated temporal sequence from a single mask.
    Useful for demonstration when only one image is available.

    Simulates natural spill evolution: initial growth, peak, then dispersion.
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None

    binary = (mask > 127).astype(np.uint8) * 255
    h, w = binary.shape

    frames = []
    base = datetime(2025, 3, 15, 6, 0, 0)
    timestamps = []

    for i in range(num_frames):
        timestamps.append((base + timedelta(hours=12 * i)).isoformat())

        if i == 0:
            # Start with smaller spill (eroded version)
            kernel = np.ones((7, 7), np.uint8)
            frame = cv2.erode(binary, kernel, iterations=3)
        elif i < num_frames // 2:
            # Growth phase: dilate progressively
            kernel = np.ones((5, 5), np.uint8)
            frame = cv2.dilate(binary, kernel, iterations=i)
            # Add slight drift (translate)
            M = np.float32([[1, 0, i * 3], [0, 1, i * 2]])
            frame = cv2.warpAffine(frame, M, (w, h))
        elif i == num_frames // 2:
            # Peak: use original mask
            frame = binary.copy()
        else:
            # Dispersion phase: erode + add noise patches
            kernel = np.ones((3, 3), np.uint8)
            erosion_iter = i - num_frames // 2
            frame = cv2.erode(binary, kernel, iterations=erosion_iter)
            # Add small scattered patches (dispersion)
            noise = np.random.random((h, w)) > 0.998
            noise_kernel = np.ones((3, 3), np.uint8)
            noise = cv2.dilate(noise.astype(np.uint8) * 255, noise_kernel, iterations=1)
            frame = cv2.bitwise_or(frame, noise)

        frames.append(frame)

    # Save frames to temp files and analyze
    import tempfile
    temp_dir = tempfile.mkdtemp()
    paths = []
    for i, frame in enumerate(frames):
        path = os.path.join(temp_dir, f"frame_{i:03d}.png")
        cv2.imwrite(path, frame)
        paths.append(path)

    result = analyze_temporal_sequence(paths, timestamps)

    # Cleanup
    for p in paths:
        try:
            os.remove(p)
        except Exception:
            pass
    try:
        os.rmdir(temp_dir)
    except Exception:
        pass

    return result


if __name__ == "__main__":
    import json
    # Demo with simulated temporal analysis
    demo_mask = os.path.join(os.path.dirname(__file__), '..', 'webapp', 'static', 'results', 'test_uuid_refined_mask.png')
    if os.path.exists(demo_mask):
        result = simulate_temporal_from_single(demo_mask, num_frames=6)
        if result:
            print(json.dumps(result, indent=2))
    else:
        print("No demo mask available. Run test_pipeline.py first.")
