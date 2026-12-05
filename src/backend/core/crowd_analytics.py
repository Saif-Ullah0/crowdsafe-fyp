"""
CrowdSafe Ground-Plane Spatial Clustering & Fruin LoS Risk Analytics Engine
Operates strictly in calibrated world meters (0..38m, 0..38m) after multi-camera fusion:
  1. Projects multi-camera pedestrian feet detections onto shared world meters (X_m, Y_m)
  2. Performs 1-to-1 cross-camera deduplication (~0.55m radius) in overlapping FOV regions
     while preserving genuinely tight same-camera crowds
  3. Runs exact Euclidean DBSCAN in meters (eps_m ~ 2.0m, min_samples = 3)
  4. Scores each cluster using tight spacing (mean_nn_dist_m, min_pair_dist_m) + padded
     convex-hull local density (local_density_pm2) mapped to Fruin Level-of-Service risk
  5. Exports structured cluster summaries ready for Adaptive Evacuation Routing (Dijkstra)
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from core.crowd_sim import (
    VENUE_WIDTH_M,
    VENUE_DEPTH_M,
    FLOOR_CANVAS_SHAPE,
    FLOOR_BOUNDS_PX,
    meters_to_floor_px,
)


RISK_ORDER = ("SAFE", "MODERATE", "HIGH", "CRITICAL")

# High-contrast OpenCV BGR colors per Fruin Level-of-Service risk tier
RISK_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "SAFE": (75, 210, 65),       # Green
    "MODERATE": (0, 215, 255),   # Yellow / Amber
    "HIGH": (0, 130, 255),       # Orange
    "CRITICAL": (35, 35, 245),   # Red
}


def floor_px_to_meters(
    xf: float,
    yf: float,
    calib_floor_w: Optional[float] = None,
    calib_floor_h: Optional[float] = None,
) -> Tuple[float, float]:
    """Converts calibration-space floor pixel coordinates to Design 4 world meters (0..38, 0..38)."""
    canon_h, canon_w = float(FLOOR_CANVAS_SHAPE[0]), float(FLOOR_CANVAS_SHAPE[1])
    fw = float(calib_floor_w) if calib_floor_w and calib_floor_w > 0 else canon_w
    fh = float(calib_floor_h) if calib_floor_h and calib_floor_h > 0 else canon_h

    # Normalize onto canonical Design 4 floor canvas bounds
    canon_x = (float(xf) / fw) * canon_w
    canon_y = (float(yf) / fh) * canon_h

    x_span = FLOOR_BOUNDS_PX["x_max"] - FLOOR_BOUNDS_PX["x_min"]
    y_span = FLOOR_BOUNDS_PX["y_bottom"] - FLOOR_BOUNDS_PX["y_top"]
    x_m = ((canon_x - FLOOR_BOUNDS_PX["x_min"]) / x_span) * VENUE_WIDTH_M
    y_m = ((FLOOR_BOUNDS_PX["y_bottom"] - canon_y) / y_span) * VENUE_DEPTH_M
    return float(x_m), float(y_m)


def disp_px_to_meters(dx: float, dy: float, disp_w: int, disp_h: int) -> Tuple[float, float]:
    """Converts display-canvas pixel coordinates to Design 4 world meters."""
    return floor_px_to_meters(dx, dy, calib_floor_w=float(disp_w), calib_floor_h=float(disp_h))


def meters_to_disp_px(x_m: float, y_m: float, disp_w: int, disp_h: int) -> Tuple[int, int]:
    """Converts Design 4 world meters (X_m, Y_m) to display-canvas pixels."""
    fx, fy = meters_to_floor_px(float(x_m), float(y_m))
    canon_h, canon_w = float(FLOOR_CANVAS_SHAPE[0]), float(FLOOR_CANVAS_SHAPE[1])
    dx = int(round((fx / canon_w) * float(disp_w)))
    dy = int(round((fy / canon_h) * float(disp_h)))
    return dx, dy


@dataclass
class FusedPersonPoint:
    """Represents one physical pedestrian in world meters after cross-camera fusion."""
    x_m: float
    y_m: float
    source_streams: Tuple[int, ...] = (0,)

    @property
    def pos_m(self) -> Tuple[float, float]:
        return (self.x_m, self.y_m)


@dataclass
class CrowdCluster:
    """Quantified crowd cluster in world meters for Window 4 overlay and adaptive routing."""
    cluster_id: int
    centroid_m: Tuple[float, float]
    count: int
    mean_nn_dist_m: float
    min_pair_dist_m: float
    convex_hull_area_m2: float
    effective_area_m2: float
    local_density_pm2: float
    risk_level: str
    points_m: List[Tuple[float, float]] = field(default_factory=list)
    hull_pts_m: List[Tuple[float, float]] = field(default_factory=list)

    def to_routing_dict(self) -> Dict[str, Any]:
        """Structured payload matching the Part 2 Adaptive Evacuation Routing interface."""
        return {
            "cluster_id": int(self.cluster_id),
            "centroid_m": [round(self.centroid_m[0], 3), round(self.centroid_m[1], 3)],
            "count": int(self.count),
            "mean_nn_dist_m": round(self.mean_nn_dist_m, 3),
            "min_pair_dist_m": round(self.min_pair_dist_m, 3),
            "convex_hull_area_m2": round(self.convex_hull_area_m2, 3),
            "local_density_pm2": round(self.local_density_pm2, 3),
            "risk_level": self.risk_level,
        }


@dataclass
class CrowdFrameAnalytics:
    """Complete multi-camera ground-plane crowd analytics output for one synchronized frame."""
    raw_count: int
    fused_count: int
    dedup_merged_count: int
    fused_points: List[FusedPersonPoint]
    point_cluster_ids: List[int]
    clusters: List[CrowdCluster]
    noise_points_m: List[Tuple[float, float]]
    overall_risk: str = "SAFE"
    peak_density_pm2: float = 0.0

    def to_routing_clusters(self) -> List[Dict[str, Any]]:
        """Exports all detected clusters in the exact schema expected by navigation_graph routing."""
        return [c.to_routing_dict() for c in self.clusters]


def fuse_and_deduplicate_points_m(
    observations: Sequence[Tuple[int, float, float]],
    merge_radius_m: float = 0.55,
) -> List[FusedPersonPoint]:
    """
    Merges duplicate detections of the same pedestrian seen across overlapping cameras
    within `merge_radius_m`, while never collapsing two real close pedestrians coming
    from the same camera stream.
    """
    n = len(observations)
    if n == 0:
        return []
    if n == 1:
        sid, xm, ym = observations[0]
        return [FusedPersonPoint(x_m=float(xm), y_m=float(ym), source_streams=(int(sid),))]

    coords = np.array([[float(xm), float(ym)] for _, xm, ym in observations], dtype=np.float64)
    stream_ids = [int(sid) for sid, _, _ in observations]

    # Single-camera fast path: cannot have cross-camera duplicates
    if len(set(stream_ids)) <= 1:
        return [
            FusedPersonPoint(x_m=float(coords[i, 0]), y_m=float(coords[i, 1]), source_streams=(stream_ids[i],))
            for i in range(n)
        ]

    # Build clusters initialized one per raw detection, then greedily merge closest
    # cross-camera pairs within merge_radius_m (enforcing disjoint camera sets)
    diff = coords[:, None, :] - coords[None, :, :]
    dists = np.hypot(diff[..., 0], diff[..., 1])
    iu, ju = np.triu_indices(n, k=1)
    pair_d = dists[iu, ju]
    cand_mask = pair_d <= float(merge_radius_m)

    if not np.any(cand_mask):
        return [
            FusedPersonPoint(x_m=float(coords[i, 0]), y_m=float(coords[i, 1]), source_streams=(stream_ids[i],))
            for i in range(n)
        ]

    cand_i = iu[cand_mask]
    cand_j = ju[cand_mask]
    cand_d = pair_d[cand_mask]
    order = np.argsort(cand_d)

    parent = list(range(n))
    sum_xy = [[float(coords[i, 0]), float(coords[i, 1])] for i in range(n)]
    counts = [1] * n
    streams_per_group = [{stream_ids[i]} for i in range(n)]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    r_sq = float(merge_radius_m) ** 2
    for idx in order:
        ra = find(int(cand_i[idx]))
        rb = find(int(cand_j[idx]))
        if ra == rb:
            continue
        # Only fuse detections from DIFFERENT cameras (never erase genuine same-cam crush)
        if not streams_per_group[ra].isdisjoint(streams_per_group[rb]):
            continue
        cax = sum_xy[ra][0] / counts[ra]
        cay = sum_xy[ra][1] / counts[ra]
        cbx = sum_xy[rb][0] / counts[rb]
        cby = sum_xy[rb][1] / counts[rb]
        if ((cax - cbx) ** 2 + (cay - cby) ** 2) > r_sq:
            continue
        # Union rb into ra
        parent[rb] = ra
        sum_xy[ra][0] += sum_xy[rb][0]
        sum_xy[ra][1] += sum_xy[rb][1]
        counts[ra] += counts[rb]
        streams_per_group[ra].update(streams_per_group[rb])

    fused: List[FusedPersonPoint] = []
    for i in range(n):
        if parent[i] == i:
            cnt = counts[i]
            fused.append(
                FusedPersonPoint(
                    x_m=sum_xy[i][0] / cnt,
                    y_m=sum_xy[i][1] / cnt,
                    source_streams=tuple(sorted(streams_per_group[i])),
                )
            )
    return fused


def dbscan_points_m(
    points_m: np.ndarray,
    eps_m: float = 2.0,
    min_samples: int = 3,
) -> np.ndarray:
    """Pure-NumPy exact Euclidean DBSCAN in meters; returns cluster labels (-1 = noise)."""
    n = len(points_m)
    if n == 0:
        return np.empty((0,), dtype=np.int64)

    diff = points_m[:, None, :] - points_m[None, :, :]
    d2 = diff[..., 0] ** 2 + diff[..., 1] ** 2
    eps_sq = float(eps_m) ** 2
    neighbors = [np.flatnonzero(d2[i] <= eps_sq) for i in range(n)]

    labels = np.full(n, -1, dtype=np.int64)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        nbrs = neighbors[i]
        if len(nbrs) < min_samples:
            continue

        labels[i] = cluster_id
        queue = list(int(x) for x in nbrs if int(x) != i)
        in_queue = set(queue)
        head = 0
        while head < len(queue):
            q = queue[head]
            head += 1
            if not visited[q]:
                visited[q] = True
                q_nbrs = neighbors[q]
                if len(q_nbrs) >= min_samples:
                    for nb in q_nbrs:
                        nb_i = int(nb)
                        if nb_i not in in_queue:
                            queue.append(nb_i)
                            in_queue.add(nb_i)
            if labels[q] == -1:
                labels[q] = cluster_id
        cluster_id += 1

    return labels


def classify_cluster_risk(
    count: int,
    mean_nn_dist_m: float,
    min_pair_dist_m: float,
    local_density_pm2: float,
    min_risk_count: int = 4,
) -> str:
    """
    Maps cluster count + tightness (nearest-neighbor spacing) + local density (p/m^2)
    to Fruin Level-of-Service risk tiers with a count guard (`< min_risk_count` stays SAFE).
    """
    if count < min_risk_count:
        return "SAFE"

    # Both spacing collapse and high density indicate genuine crush danger
    if local_density_pm2 >= 4.0 or mean_nn_dist_m < 0.60 or min_pair_dist_m < 0.45:
        return "CRITICAL"
    if local_density_pm2 >= 2.5 or mean_nn_dist_m < 0.90:
        return "HIGH"
    if local_density_pm2 >= 1.0 or mean_nn_dist_m < 1.50:
        return "MODERATE"
    return "SAFE"


def _compute_cluster_geometry(pts_m: np.ndarray) -> Tuple[float, float, float, float, List[Tuple[float, float]]]:
    """
    Computes (mean_nn_dist_m, min_pair_dist_m, raw_hull_area_m2, effective_area_m2, hull_pts_m)
    using Steiner's convex hull Minkowski padding so linear queues do not divide by zero.
    """
    diff = pts_m[:, None, :] - pts_m[None, :, :]
    dists = np.hypot(diff[..., 0], diff[..., 1])
    np.fill_diagonal(dists, float("inf"))

    nn_dists = np.min(dists, axis=1)
    mean_nn_dist_m = float(np.mean(nn_dists))
    min_pair_dist_m = float(np.min(nn_dists))

    # Scale to millimeters in int32/float32 for exact numerical stability in OpenCV contour math
    pts_mm = np.round(pts_m * 1000.0).astype(np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(pts_mm)
    raw_hull_area_m2 = float(cv2.contourArea(hull)) / 1_000_000.0
    hull_perim_m = float(cv2.arcLength(hull, True)) / 1000.0

    # Steiner padded body-footprint buffer (r_pad = 0.30m) prevents 1D/thin hulls from blowing up density
    r_pad = 0.30
    padded_area_m2 = raw_hull_area_m2 + hull_perim_m * r_pad + math.pi * (r_pad ** 2)
    effective_area_m2 = max(padded_area_m2, 0.85)

    hull_pts_m = [(float(p[0][0]) / 1000.0, float(p[0][1]) / 1000.0) for p in hull]
    return mean_nn_dist_m, min_pair_dist_m, raw_hull_area_m2, effective_area_m2, hull_pts_m


def analyze_crowd_clusters(
    observations_m: Sequence[Tuple[int, float, float]],
    merge_radius_m: float = 0.55,
    eps_m: float = 2.0,
    min_samples: int = 3,
    min_risk_count: int = 4,
) -> CrowdFrameAnalytics:
    """
    Full ground-plane crowd fusion + DBSCAN clustering + Fruin LoS risk assessment pipeline.

    Args:
        observations_m: Sequence of (stream_idx, x_m, y_m) projected detections in Design 4 meters.
        merge_radius_m: Cross-camera overlap deduplication radius (meters).
        eps_m: DBSCAN neighborhood radius (meters).
        min_samples: Minimum fused pedestrians required to form a cluster.
        min_risk_count: Minimum cluster size to escalate beyond SAFE.
    """
    raw_count = len(observations_m)
    fused_pts = fuse_and_deduplicate_points_m(observations_m, merge_radius_m=merge_radius_m)
    fused_count = len(fused_pts)
    dedup_merged = raw_count - fused_count

    if fused_count == 0:
        return CrowdFrameAnalytics(
            raw_count=0,
            fused_count=0,
            dedup_merged_count=0,
            fused_points=[],
            point_cluster_ids=[],
            clusters=[],
            noise_points_m=[],
            overall_risk="SAFE",
            peak_density_pm2=0.0,
        )

    pts_arr = np.array([[fp.x_m, fp.y_m] for fp in fused_pts], dtype=np.float64)
    labels = dbscan_points_m(pts_arr, eps_m=eps_m, min_samples=min_samples)

    clusters: List[CrowdCluster] = []
    overall_idx = 0
    peak_density = 0.0

    unique_cids = sorted(int(c) for c in set(labels.tolist()) if c >= 0)
    for cid in unique_cids:
        member_idx = np.flatnonzero(labels == cid)
        c_pts = pts_arr[member_idx]
        count = int(len(member_idx))
        cx = float(np.mean(c_pts[:, 0]))
        cy = float(np.mean(c_pts[:, 1]))

        mean_nn, min_pair, raw_hull_a, eff_a, hull_pts = _compute_cluster_geometry(c_pts)
        local_density = float(count) / eff_a
        peak_density = max(peak_density, local_density)

        risk_level = classify_cluster_risk(
            count=count,
            mean_nn_dist_m=mean_nn,
            min_pair_dist_m=min_pair,
            local_density_pm2=local_density,
            min_risk_count=min_risk_count,
        )
        r_idx = RISK_ORDER.index(risk_level)
        if r_idx > overall_idx:
            overall_idx = r_idx

        clusters.append(
            CrowdCluster(
                cluster_id=cid,
                centroid_m=(cx, cy),
                count=count,
                mean_nn_dist_m=mean_nn,
                min_pair_dist_m=min_pair,
                convex_hull_area_m2=raw_hull_a,
                effective_area_m2=eff_a,
                local_density_pm2=local_density,
                risk_level=risk_level,
                points_m=[(float(p[0]), float(p[1])) for p in c_pts],
                hull_pts_m=hull_pts,
            )
        )

    noise_points = [(float(pts_arr[i, 0]), float(pts_arr[i, 1])) for i in range(fused_count) if labels[i] == -1]

    return CrowdFrameAnalytics(
        raw_count=raw_count,
        fused_count=fused_count,
        dedup_merged_count=dedup_merged,
        fused_points=fused_pts,
        point_cluster_ids=[int(x) for x in labels.tolist()],
        clusters=clusters,
        noise_points_m=noise_points,
        overall_risk=RISK_ORDER[overall_idx],
        peak_density_pm2=peak_density,
    )


class TemporalRiskSmoother:
    """
    Smooths frame-to-frame crowd cluster colors and Fruin risk transitions via centroid matching,
    EMA score filtering, and BGR color blending so Window 4 never flashes abruptly.
    """

    def __init__(
        self,
        match_radius_m: float = 2.4,
        score_alpha: float = 0.28,
        color_alpha: float = 0.24,
        max_stale_frames: int = 6,
    ):
        self.match_radius_m = float(match_radius_m)
        self.score_alpha = float(score_alpha)
        self.color_alpha = float(color_alpha)
        self.max_stale_frames = int(max_stale_frames)
        self._tracks: List[Dict[str, Any]] = []

    def reset(self):
        """Clears tracked cluster histories (e.g., when switching camera datasets)."""
        self._tracks.clear()

    @staticmethod
    def _score_to_level(score: float, prev_level: str) -> str:
        prev_idx = RISK_ORDER.index(prev_level) if prev_level in RISK_ORDER else 0
        # Gentle hysteresis deadband around tier midpoints (0.5, 1.5, 2.5)
        thresholds_up = (0.55, 1.55, 2.55)
        thresholds_dn = (0.42, 1.42, 2.42)
        idx = prev_idx
        while idx < 3 and score >= thresholds_up[idx]:
            idx += 1
        while idx > 0 and score < thresholds_dn[idx - 1]:
            idx -= 1
        return RISK_ORDER[idx]

    def smooth(self, analytics: CrowdFrameAnalytics) -> Dict[int, Tuple[int, int, int]]:
        """
        Smooths cluster risk levels and returns {cluster_id: smoothed_bgr} while updating
        analytics.overall_risk cleanly.
        """
        clusters = analytics.clusters
        if not clusters:
            for tr in self._tracks:
                tr["stale"] += 1
            self._tracks = [tr for tr in self._tracks if tr["stale"] <= self.max_stale_frames]
            return {}

        # Greedy closest-centroid matching between current clusters and active tracks
        matches: Dict[int, int] = {}
        if self._tracks:
            pairs: List[Tuple[float, int, int]] = []
            for ci, c in enumerate(clusters):
                for ti, tr in enumerate(self._tracks):
                    d = math.hypot(c.centroid_m[0] - tr["cx"], c.centroid_m[1] - tr["cy"])
                    if d <= self.match_radius_m:
                        pairs.append((d, ci, ti))
            pairs.sort(key=lambda item: item[0])
            used_c, used_t = set(), set()
            for _, ci, ti in pairs:
                if ci not in used_c and ti not in used_t:
                    matches[ci] = ti
                    used_c.add(ci)
                    used_t.add(ti)

        for tr in self._tracks:
            tr["stale"] += 1

        colors_by_id: Dict[int, Tuple[int, int, int]] = {}
        overall_idx = 0

        for ci, c in enumerate(clusters):
            raw_idx = float(RISK_ORDER.index(c.risk_level))
            if ci in matches:
                tr = self._tracks[matches[ci]]
                tr["stale"] = 0
                tr["cx"] = 0.65 * c.centroid_m[0] + 0.35 * tr["cx"]
                tr["cy"] = 0.65 * c.centroid_m[1] + 0.35 * tr["cy"]
                tr["score"] = (1.0 - self.score_alpha) * tr["score"] + self.score_alpha * raw_idx
                smoothed_level = self._score_to_level(tr["score"], tr["level"])
                tr["level"] = smoothed_level
                target_bgr = RISK_COLORS_BGR[smoothed_level]
                blended = tuple(
                    int(round((1.0 - self.color_alpha) * prev + self.color_alpha * tgt))
                    for prev, tgt in zip(tr["color_bgr"], target_bgr)
                )
                tr["color_bgr"] = blended
            else:
                smoothed_level = c.risk_level
                blended = RISK_COLORS_BGR[smoothed_level]
                self._tracks.append({
                    "cx": c.centroid_m[0],
                    "cy": c.centroid_m[1],
                    "score": raw_idx,
                    "level": smoothed_level,
                    "color_bgr": blended,
                    "stale": 0,
                })

            c.risk_level = smoothed_level
            colors_by_id[c.cluster_id] = blended
            overall_idx = max(overall_idx, RISK_ORDER.index(smoothed_level))

        self._tracks = [tr for tr in self._tracks if tr["stale"] <= self.max_stale_frames]
        analytics.overall_risk = RISK_ORDER[overall_idx]
        return colors_by_id
