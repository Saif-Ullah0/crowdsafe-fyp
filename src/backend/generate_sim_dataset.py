#!/usr/bin/env python3
"""
CrowdSafe Realistic Crowd Simulation Dataset Generator (Design 4 — Screen 2 Ready)
Generates a realistic multi-goal, interactive, zero-overlap dataset at DataSet/<name>/
pre-calibrated directly onto Window 2 (design_4_clean_base.png / design_4_tactical_gamemap.png).
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Tuple
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import REPO_ROOT
from core.crowd_sim import (
    TransitCrowdSimulator,
    VENUE_WIDTH_M,
    VENUE_DEPTH_M,
    FLOOR_CANVAS_SHAPE,
    meters_to_floor_px,
    FOUNTAIN_CENTER_M,
    FOUNTAIN_RADIUS_M,
)
from core.projection import PlanarProjector


CAM_PX_PER_M = 20.0
CAM_W = int(round(VENUE_WIDTH_M * CAM_PX_PER_M))   # 760
CAM_H = int(round(VENUE_DEPTH_M * CAM_PX_PER_M))   # 760


def meters_to_cam_px(x_m: float, y_m: float) -> Tuple[float, float]:
    """Converts venue meter coordinates (0..38, 0..38) to top-down camera image pixels."""
    u = x_m * CAM_PX_PER_M
    v = (VENUE_DEPTH_M - y_m) * CAM_PX_PER_M
    return float(u), float(v)


def _draw_static_overhead_concourse(sim: TransitCrowdSimulator) -> np.ndarray:
    """Renders clean dark-slate top-down architectural floor image matching Design 4 geometry."""
    canvas = np.full((CAM_H, CAM_W, 3), (24, 18, 12), dtype=np.uint8)

    # Corner rooms subtle tint
    p_14 = int(round(14.0 * CAM_PX_PER_M))
    p_24 = int(round(24.0 * CAM_PX_PER_M))
    for (x1, y1, x2, y2) in [
        (0, 0, p_14, p_14),
        (p_24, 0, CAM_W, p_14),
        (0, p_24, p_14, CAM_H),
        (p_24, p_24, CAM_W, CAM_H),
    ]:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (16, 12, 8), -1)

    # Subtle 2m floor tiles in walkway cross
    for m in range(2, 38, 2):
        px = int(round(m * CAM_PX_PER_M))
        cv2.line(canvas, (p_14, px), (p_24, px), (34, 26, 20), 1)
        cv2.line(canvas, (px, p_14), (px, p_24), (34, 26, 20), 1)

    # Solid walls with doorway openings
    for p1, p2 in sim.walls:
        u1, v1 = meters_to_cam_px(float(p1[0]), float(p1[1]))
        u2, v2 = meters_to_cam_px(float(p2[0]), float(p2[1]))
        cv2.line(canvas, (int(round(u1)), int(round(v1))), (int(round(u2)), int(round(v2))), (190, 145, 50), 2, cv2.LINE_AA)

    # Central clock fountain roundabout
    fu, fv = meters_to_cam_px(FOUNTAIN_CENTER_M[0], FOUNTAIN_CENTER_M[1])
    fr = int(round(FOUNTAIN_RADIUS_M * CAM_PX_PER_M))
    cv2.circle(canvas, (int(round(fu)), int(round(fv))), fr, (75, 48, 12), -1, cv2.LINE_AA)
    cv2.circle(canvas, (int(round(fu)), int(round(fv))), fr, (235, 195, 50), 2, cv2.LINE_AA)
    cv2.circle(canvas, (int(round(fu)), int(round(fv))), int(round(0.6 * CAM_PX_PER_M)), (200, 130, 15), -1, cv2.LINE_AA)

    return canvas


def _render_frame_with_agents(base_bg: np.ndarray, sim: TransitCrowdSimulator) -> np.ndarray:
    """Draws realistic oriented top-down pedestrian markers onto overhead frame."""
    frame = base_bg.copy()
    palette = [
        (220, 175, 65),
        (110, 210, 140),
        (95, 170, 240),
        (185, 130, 235),
        (135, 225, 235),
        (235, 140, 130),
    ]
    for agent in sim.agents:
        ux, vy = meters_to_cam_px(float(agent.pos[0]), float(agent.pos[1]))
        cx, cy = int(round(ux)), int(round(vy))
        col = palette[agent.color_idx % len(palette)]
        # Shoulders ellipse oriented along movement direction (wait: image Y is flipped vs meters Y!)
        angle_deg = -math.degrees(agent.yaw)
        cv2.ellipse(frame, (cx + 1, cy + 2), (6, 4), angle_deg, 0, 360, (10, 10, 12), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy), (6, 4), angle_deg, 0, 360, col, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 3, (240, 240, 245), -1, cv2.LINE_AA)
        # Short subtle heading tick
        hx = int(round(ux + math.cos(agent.yaw) * 8.0))
        hy = int(round(vy - math.sin(agent.yaw) * 8.0))
        cv2.line(frame, (cx, cy), (hx, hy), (0, 235, 255), 1, cv2.LINE_AA)
    return frame


def generate_simulation_dataset(
    output_dir: Path,
    num_frames: int = 600,
    num_agents: int = 32,
    fps: float = 15.0,
    min_separation_m: float = 1.48,
    warmup_frames: int = 900,
    seed: int = 42,
    scenario: str = "normal",
) -> dict:
    """
    Generates simulated images, VIA annotations, exact floor calibration JSON, and summary metrics.
    Supports scenario='normal' (well-spaced daily concourse flow) and scenario='surge'
    (high-density turnstile bottleneck surge triggering MODERATE/HIGH/CRITICAL risk clusters).
    """
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous frame files so stale counts don't mix
    for old in list(output_dir.glob("*.jpg")) + list(output_dir.glob("*.json")):
        old.unlink()

    sim = TransitCrowdSimulator(
        target_occupancy=num_agents,
        min_separation_m=min_separation_m,
        seed=seed,
        continuous_arrivals=True,
        scenario=scenario,
    )
    dt = 1.0 / float(fps)

    sim.warmup_population(dt=dt, steps=warmup_frames)
    sim.completed_trips = 0
    sim.uturns_performed = 0
    sim.pauses_performed = 0
    sim.gossip_groups_completed = 0

    base_bg = _draw_static_overhead_concourse(sim)

    # Calibrate top-down (0,0)-(CAM_W, CAM_H) directly onto Window 2 Design 4 floor bounds
    floor_h, floor_w = FLOOR_CANVAS_SHAPE
    tl = meters_to_floor_px(0.0, VENUE_DEPTH_M)
    tr = meters_to_floor_px(VENUE_WIDTH_M, VENUE_DEPTH_M)
    br = meters_to_floor_px(VENUE_WIDTH_M, 0.0)
    bl = meters_to_floor_px(0.0, 0.0)

    projector = PlanarProjector(
        camera_shape=(CAM_H, CAM_W),
        floor_shape=(floor_h, floor_w),
        metadata={
            "series_name": output_dir.name,
            "calibration_mode": "DIRECT_FLOOR_SIMULATION",
            "venue": "design_4_transit_interchange",
            "venue_size_m": [VENUE_WIDTH_M, VENUE_DEPTH_M],
        },
    )
    ok = projector.compute_from_points(
        [(0.0, 0.0), (float(CAM_W), 0.0), (float(CAM_W), float(CAM_H)), (0.0, float(CAM_H))],
        [tl, tr, br, bl],
    )
    assert ok, "Failed to compute direct simulation calibration homography."
    projector.save_calibration(output_dir / "calibration.json")

    global_min_pair = float("inf")
    global_min_fountain = float("inf")
    strictly_plus_pathway = True
    agent_counts = []
    box_w, box_h = 16, 16

    for frame_idx in range(1, num_frames + 1):
        sim.step(dt=dt, substeps=4)
        global_min_pair = min(global_min_pair, sim.min_pairwise_distance())
        global_min_fountain = min(global_min_fountain, sim.min_fountain_distance())
        if not sim.all_inside_plus_pathway():
            strictly_plus_pathway = False
        agent_counts.append(len(sim.agents))

        frame_img = _render_frame_with_agents(base_bg, sim)
        img_name = f"{frame_idx:03d}.jpg"
        cv2.imwrite(str(output_dir / img_name), frame_img, [cv2.IMWRITE_JPEG_QUALITY, 88])

        regions = []
        for agent in sim.agents:
            ux, vy = meters_to_cam_px(float(agent.pos[0]), float(agent.pos[1]))
            # AnnotationDetectionSource computes feet = (x + w/2, y + h); set y = vy - box_h
            rx = round(ux - (box_w / 2.0), 2)
            ry = round(vy - box_h, 2)
            regions.append({
                "shape_attributes": {
                    "name": "rect",
                    "x": rx,
                    "y": ry,
                    "width": box_w,
                    "height": box_h,
                },
                "region_attributes": {
                    "agent_id": agent.agent_id,
                    "behavior": agent.behavior,
                    "entry_exit": agent.entry_exit,
                    "target_exit": agent.target_exit,
                    "goal": f"{agent.entry_exit}->{agent.target_exit}",
                    "in_gossip": bool(agent.in_gossip),
                    "did_uturn": bool(agent.did_uturn),
                    "is_waiting": bool(agent.pause_remaining_s > 0.0),
                    "speed_mps": round(float(np.linalg.norm(agent.vel)), 3),
                },
            })

        via_payload = {
            img_name: {
                "filename": img_name,
                "size": int(CAM_W * CAM_H),
                "regions": regions,
            }
        }
        with open(output_dir / f"{frame_idx:03d}.json", "w", encoding="utf-8") as f:
            json.dump(via_payload, f)

    summary = {
        "dataset_name": output_dir.name,
        "scenario": scenario,
        "num_frames": num_frames,
        "target_occupancy": num_agents,
        "avg_active_agents": round(float(np.mean(agent_counts)), 2) if agent_counts else 0.0,
        "completed_entry_exit_trips": sim.completed_trips,
        "uturns_performed": sim.uturns_performed,
        "pauses_performed": sim.pauses_performed,
        "gossip_groups_completed": sim.gossip_groups_completed,
        "strictly_inside_plus_pathway": strictly_plus_pathway,
        "fps": fps,
        "min_separation_target_m": min_separation_m,
        "observed_min_pairwise_dist_m": round(global_min_pair, 4),
        "observed_min_fountain_dist_m": round(global_min_fountain, 4),
        "seed": seed,
    }
    with open(output_dir / "scenario_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Generate realistic crowd simulation datasets for Screen 2 & Analytics")
    parser.add_argument("--scenario", type=str, default="normal", choices=["normal", "surge"], help="Simulation scenario ('normal' or bottleneck 'surge')")
    parser.add_argument("--output", type=str, default=None, help="Output dataset directory")
    parser.add_argument("--frames", type=int, default=600, help="Number of frames to generate (default: 600)")
    parser.add_argument("--agents", type=int, default=None, help="Target simultaneous pedestrians (default: 32 normal / 68 surge)")
    parser.add_argument("--fps", type=float, default=15.0, help="Simulation frame rate (default: 15.0)")
    parser.add_argument("--min-sep", type=float, default=None, help="Minimum separation between pedestrians in meters (default: 1.48 normal / 0.52 surge)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    out_dir = Path(args.output) if args.output else (
        REPO_ROOT / "DataSet" / ("sim_bottleneck_surge" if args.scenario == "surge" else "sim_transit_flow")
    )
    agents = args.agents if args.agents is not None else (68 if args.scenario == "surge" else 32)
    min_sep = args.min_sep if args.min_sep is not None else (0.50 if args.scenario == "surge" else 1.48)

    print(f"Generating realistic crowd flow dataset ({args.scenario}) at: {out_dir} ...")
    summary = generate_simulation_dataset(
        output_dir=out_dir,
        num_frames=args.frames,
        num_agents=agents,
        fps=args.fps,
        min_separation_m=min_sep,
        seed=args.seed,
        scenario=args.scenario,
    )
    print(f"Done! Summary: {json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
