"""
CrowdSafe Realistic Crowd Simulation Engine (Design 4 — Plus-Shaped Transit Interchange)
Simulates organic human concourse behavior strictly inside the Plus-Shaped Walkway:
  - Entrance-to-exit journeys (entering at N/S/W/E, leaving via N/S/W/E)
  - Diverse speed profiles (hurried fast commuters, normal walkers, slow strollers)
  - Organic lateral meandering (non-robotic paths, avoiding ruler-straight lines)
  - Mid-journey pauses / delays (checking phones, resting, glancing at clock fountain)
  - Natural U-turns (mid-walk hesitation followed by curved turn-back toward an exit)
  - Micro-group uniting & gossiping at plazas in non-overlapping conversation circles
  - Anticipatory TTC collision avoidance + strict hard separation (>= min_separation_m)
"""
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Set, Tuple
import numpy as np


VENUE_WIDTH_M = 38.0
VENUE_DEPTH_M = 38.0
CORRIDOR_MIN_M = 14.0
CORRIDOR_MAX_M = 24.0
WALL_MARGIN_M = 0.65

FOUNTAIN_CENTER_M = (19.0, 19.0)
FOUNTAIN_RADIUS_M = 2.55
FOUNTAIN_CLEAR_RADIUS_M = 3.05

# Exact calibrated pixel bounds for [0..38m, 0..38m] inside design_4_clean_base / tactical_gamemap (3912 x 4170)
FLOOR_CANVAS_SHAPE = (4170, 3912)
FLOOR_BOUNDS_PX = {
    "x_min": 458.0,
    "x_max": 3594.0,
    "y_bottom": 3682.0,  # y_m = 0.0 (South gateway)
    "y_top": 547.0,      # y_m = 38.0 (North gateway)
}

GATEWAY_IDS = ("N", "S", "W", "E")

# Safe social gathering plazas well inside Plus-Shaped Walkway and clear of walls & fountain
GOSSIP_PLAZA_SPOTS: Tuple[Tuple[float, float], ...] = (
    (16.4, 9.2),    # South-West side of South arm
    (21.6, 28.8),   # North-East side of North arm
    (9.2, 21.6),    # West-North side of West arm
    (28.8, 16.4),   # East-South side of East arm
    (16.2, 15.8),   # SW plaza near rotary
    (21.8, 22.2),   # NE plaza near rotary
)


def meters_to_floor_px(x_m: float, y_m: float) -> Tuple[float, float]:
    """Converts venue meter coordinates (0..38, 0..38) to Window 2 floor PNG pixels."""
    fx = FLOOR_BOUNDS_PX["x_min"] + (x_m / VENUE_WIDTH_M) * (
        FLOOR_BOUNDS_PX["x_max"] - FLOOR_BOUNDS_PX["x_min"]
    )
    fy = FLOOR_BOUNDS_PX["y_bottom"] - (y_m / VENUE_DEPTH_M) * (
        FLOOR_BOUNDS_PX["y_bottom"] - FLOOR_BOUNDS_PX["y_top"]
    )
    return float(fx), float(fy)


def is_in_plus_pathway(x: float, y: float, margin: float = 0.0) -> bool:
    """
    Returns True iff (x, y) is strictly inside the Plus-Shaped Public Walkway
    (excluding all 4 corner room enclosures) and outside the central fountain.
    """
    if not (margin <= x <= VENUE_WIDTH_M - margin and margin <= y <= VENUE_DEPTH_M - margin):
        return False
    in_ns_arm = (CORRIDOR_MIN_M + margin) <= x <= (CORRIDOR_MAX_M - margin)
    in_ew_arm = (CORRIDOR_MIN_M + margin) <= y <= (CORRIDOR_MAX_M - margin)
    if not (in_ns_arm or in_ew_arm):
        return False
    if math.hypot(x - FOUNTAIN_CENTER_M[0], y - FOUNTAIN_CENTER_M[1]) < FOUNTAIN_RADIUS_M:
        return False
    return True


def build_design4_walls() -> List[Tuple[np.ndarray, np.ndarray]]:
    """Constructs the closed structural walls framing the Plus-Shaped Walkway."""
    raw_segments = [
        ((14.0, 0.0), (14.0, 14.0)),
        ((0.0, 14.0), (14.0, 14.0)),
        ((24.0, 0.0), (24.0, 14.0)),
        ((24.0, 14.0), (38.0, 14.0)),
        ((0.0, 24.0), (14.0, 24.0)),
        ((14.0, 24.0), (14.0, 38.0)),
        ((24.0, 24.0), (38.0, 24.0)),
        ((24.0, 24.0), (24.0, 38.0)),
        ((14.0, 0.0), (24.0, 0.0)),
        ((14.0, 38.0), (24.0, 38.0)),
        ((0.0, 14.0), (0.0, 24.0)),
        ((38.0, 14.0), (38.0, 24.0)),
    ]
    return [
        (np.array(p1, dtype=np.float64), np.array(p2, dtype=np.float64))
        for p1, p2 in raw_segments
    ]


def _corner_room_aabbs(wall_margin: float) -> List[Tuple[float, float, float, float]]:
    """Returns forbidden (xmin, xmax, ymin, ymax) corner room regions inflated by wall_margin."""
    low = CORRIDOR_MIN_M + wall_margin
    high = CORRIDOR_MAX_M - wall_margin
    return [
        (0.0, low, 0.0, low),                      # ROOM_SW
        (high, VENUE_WIDTH_M, 0.0, low),           # ROOM_SE
        (0.0, low, high, VENUE_DEPTH_M),           # ROOM_NW
        (high, VENUE_WIDTH_M, high, VENUE_DEPTH_M),  # ROOM_NE
    ]


@dataclass
class GossipGroup:
    """Tracks a small social cluster of 2–3 humans uniting at a plaza spot to chat before dispersing."""
    group_id: int
    spot: np.ndarray
    slots: List[np.ndarray]
    member_ids: List[int] = field(default_factory=list)
    arrived_ids: Set[int] = field(default_factory=set)
    chat_duration_s: float = 5.0
    chat_elapsed_s: float = 0.0
    max_gather_wait_s: float = 34.0
    total_age_s: float = 0.0
    dispersed: bool = False


@dataclass
class SimulatedPerson:
    """Represents a human commuter with persona, meandering, pauses, U-turns, or group gossiping."""
    agent_id: int
    pos: np.ndarray
    vel: np.ndarray
    entry_exit: str
    target_exit: str
    waypoints: List[np.ndarray] = field(default_factory=list)
    wp_idx: int = 0
    desired_speed: float = 1.25
    behavior: str = "normal"   # fast | normal | slow | waiter | uturn | gossip
    radius: float = 0.28
    mass: float = 72.0
    color_idx: int = 0
    yaw: float = 0.0
    age_s: float = 0.0
    # Meander parameters (breaks unnatural straight lines)
    sway_phase: float = 0.0
    sway_freq: float = 0.85
    sway_amp: float = 0.25
    # Pause / wait behavior
    pause_remaining_s: float = 0.0
    pause_at_wp: Optional[int] = None
    pause_duration_s: float = 0.0
    did_pause: bool = False
    # U-turn behavior
    uturn_at_wp: Optional[int] = None
    did_uturn: bool = False
    # Social gossip group state
    group_id: Optional[int] = None
    group_slot: Optional[np.ndarray] = None
    in_gossip: bool = False
    has_gossiped: bool = False
    # Natural stochastic human locomotion (OU wander, pace changes, bipedal gait, stance fidget)
    ou_lat: float = 0.0
    ou_spd: float = 1.0
    pace_target: float = 1.0
    regime_timer_s: float = 1.4
    gait_phase: float = 0.0
    fidget_offset: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    fidget_target: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    fidget_timer_s: float = 1.0
    pause_anchor: Optional[np.ndarray] = None
    last_pause_age_s: float = -10.0
    allow_spontaneous_stops: bool = False


class TransitCrowdSimulator:
    """
    Simulates lifelike human concourse movement strictly inside the Design 4 Plus Walkway:
      - Origin -> different exit trips (plus mid-walk U-turns returning smoothly to an exit)
      - Speed diversity (fast commuters ~1.7m/s, normal ~1.25m/s, slow strollers ~0.75m/s)
      - Subtle lateral meandering so walkers follow natural curved trajectories
      - Mid-path brief waits/delays and small gossip groups uniting cleanly without overlap
      - Predictive TTC avoidance + Helbing social force + strict hard separation (>= min_separation_m)
    """

    def __init__(
        self,
        target_occupancy: int = 32,
        min_separation_m: float = 1.48,
        seed: int = 42,
        continuous_arrivals: bool = True,
        arrival_interval_s: Optional[float] = None,
        scenario: str = "normal",
    ):
        self.rng = np.random.default_rng(seed)
        self.scenario = str(scenario).lower()
        self.target_occupancy = int(target_occupancy)
        self.min_separation_m = float(min_separation_m)
        self.continuous_arrivals = continuous_arrivals
        default_arr = 0.14 if self.scenario == "surge" else 0.42
        self.arrival_interval_s = float(arrival_interval_s if arrival_interval_s is not None else default_arr)
        self._arrival_accum_s = self.arrival_interval_s

        self.walls = build_design4_walls()
        self._room_aabbs = _corner_room_aabbs(WALL_MARGIN_M)
        self.inner_corners = [
            np.array([14.0, 14.0], dtype=np.float64),
            np.array([24.0, 14.0], dtype=np.float64),
            np.array([14.0, 24.0], dtype=np.float64),
            np.array([24.0, 24.0], dtype=np.float64),
        ]
        # Precomputed NumPy geometry arrays for fast vectorized physics & constraints
        self._wall_p1 = np.array([w[0] for w in self.walls], dtype=np.float64)
        self._wall_p2 = np.array([w[1] for w in self.walls], dtype=np.float64)
        self._wall_seg = self._wall_p2 - self._wall_p1
        self._wall_len_sq = np.maximum(np.sum(self._wall_seg * self._wall_seg, axis=1), 1e-8)
        self._corners_arr = np.array(self.inner_corners, dtype=np.float64)
        self._fountain_arr = np.array(FOUNTAIN_CENTER_M, dtype=np.float64)
        self._triu_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        self.agents: List[SimulatedPerson] = []
        self.groups: Dict[int, GossipGroup] = {}
        self._next_agent_id = 1
        self._next_group_id = 1
        self._gate_cycle_idx = 0

        # Telemetry metrics for testing & summary reporting
        self.completed_trips = 0
        self.uturns_performed = 0
        self.pauses_performed = 0
        self.gossip_groups_completed = 0

    def _gateway_portal_point(self, gate: str, lane_offset: float) -> np.ndarray:
        """Returns physical entry/exit coordinate along a specific gateway's turnstile span."""
        cx = float(np.clip(19.0 + lane_offset, 15.1, 22.9))
        cy = float(np.clip(19.0 + lane_offset, 15.1, 22.9))
        if gate == "S":
            return np.array([cx, 1.15], dtype=np.float64)
        if gate == "N":
            return np.array([cx, 36.85], dtype=np.float64)
        if gate == "W":
            return np.array([1.15, cy], dtype=np.float64)
        return np.array([36.85, cy], dtype=np.float64)

    def _nearest_arm(self, pos: np.ndarray) -> str:
        """Identifies which Plus-Pathway arm ('N','S','W','E') is closest to pos."""
        px, py = float(pos[0]), float(pos[1])
        dx, dy = px - 19.0, py - 19.0
        if abs(dx) > abs(dy):
            return "E" if dx >= 0 else "W"
        return "N" if dy >= 0 else "S"

    def _safe_pathway_pt(self, x: float, y: float, wall_pad: float = 1.25) -> np.ndarray:
        """Projects any candidate waypoint cleanly inside the Plus-Pathway & clear of fountain/corners."""
        x = float(np.clip(x, wall_pad, VENUE_WIDTH_M - wall_pad))
        y = float(np.clip(y, wall_pad, VENUE_DEPTH_M - wall_pad))
        low = CORRIDOR_MIN_M + wall_pad
        high = CORRIDOR_MAX_M - wall_pad
        if (x < low or x > high) and (y < low or y > high):
            dx = (low - x) if x < low else (x - high)
            dy = (low - y) if y < low else (y - high)
            if dx <= dy:
                x = low if x < low else high
            else:
                y = low if y < low else high
        fx, fy = FOUNTAIN_CENTER_M
        vx, vy = x - fx, y - fy
        df = math.hypot(vx, vy)
        min_f = FOUNTAIN_CLEAR_RADIUS_M + 0.45
        if df < min_f:
            nx, ny = (vx / df, vy / df) if df > 1e-4 else (1.0, 0.0)
            x = float(np.clip(fx + nx * min_f, low if (y < low or y > high) else wall_pad, high if (y < low or y > high) else VENUE_WIDTH_M - wall_pad))
            y = float(np.clip(fy + ny * min_f, low if (x < low or x > high) else wall_pad, high if (x < low or x > high) else VENUE_DEPTH_M - wall_pad))
        return np.array([x, y], dtype=np.float64)

    def _build_route_between_points(
        self,
        start_pt: np.ndarray,
        end_pt: np.ndarray,
        start_arm: str,
        end_arm: str,
        r_ring: Optional[float] = None,
    ) -> List[np.ndarray]:
        """Generates asymmetric, organically wandering Plus-Pathway waypoints between two points."""
        def wing_wp(g: str, ref_pt: np.ndarray, depth_m: float, lateral_jitter: float) -> np.ndarray:
            if g in ("N", "S"):
                base_off = float(ref_pt[0] - 19.0) + lateral_jitter
                off = float(np.clip(base_off, -3.5, 3.5))
                y_val = (14.0 - depth_m) if g == "S" else (24.0 + depth_m)
                return self._safe_pathway_pt(19.0 + off, y_val)
            base_off = float(ref_pt[1] - 19.0) + lateral_jitter
            off = float(np.clip(base_off, -3.5, 3.5))
            x_val = (14.0 - depth_m) if g == "W" else (24.0 + depth_m)
            return self._safe_pathway_pt(x_val, 19.0 + off)

        if start_arm == end_arm:
            mid = 0.5 * (start_pt + end_pt) + np.array(
                [float(self.rng.uniform(-1.6, 1.6)), float(self.rng.uniform(-1.6, 1.6))],
                dtype=np.float64,
            )
            return [self._safe_pathway_pt(float(mid[0]), float(mid[1])), end_pt]

        # Break long straight corridor runs into multi-step slightly wandering waypoints
        s_mid = wing_wp(start_arm, start_pt, float(self.rng.uniform(5.2, 8.6)), float(self.rng.uniform(-2.1, 2.1)))
        s_near = wing_wp(start_arm, s_mid, float(self.rng.uniform(1.6, 3.4)), float(self.rng.uniform(-1.9, 1.9)))
        e_near = wing_wp(end_arm, end_pt, float(self.rng.uniform(1.6, 3.4)), float(self.rng.uniform(-1.9, 1.9)))
        e_mid = wing_wp(end_arm, e_near, float(self.rng.uniform(5.2, 8.6)), float(self.rng.uniform(-2.1, 2.1)))

        ring = r_ring if r_ring is not None else float(self.rng.uniform(3.55, 5.55))
        gate_angles = {"E": 0.0, "N": math.pi / 2.0, "W": math.pi, "S": -math.pi / 2.0}
        a0, a1 = gate_angles[start_arm], gate_angles[end_arm]
        da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
        if abs(abs(da) - math.pi) < 1e-3:
            off0 = (start_pt[0] - 19.0) if start_arm in ("N", "S") else (start_pt[1] - 19.0)
            da = math.pi if (off0 >= 0.0 and start_arm in ("S", "W")) or (off0 < 0.0 and start_arm in ("N", "E")) else -math.pi
            if abs(off0) < 1.2 and self.rng.random() < 0.5:
                da = -da

        arc_pts = []
        n_arc = 3 if abs(da) > 2.2 else 2
        for k in range(1, n_arc + 1):
            frac = k / float(n_arc + 1) + float(self.rng.uniform(-0.08, 0.08))
            theta = a0 + da * float(np.clip(frac, 0.12, 0.88))
            rk = ring + float(self.rng.uniform(-0.55, 0.75))
            wx = FOUNTAIN_CENTER_M[0] + rk * math.cos(theta)
            wy = FOUNTAIN_CENTER_M[1] + rk * math.sin(theta)
            arc_pts.append(self._safe_pathway_pt(wx, wy, wall_pad=1.2))

        route = []
        for cand in (s_mid, s_near):
            if float(np.linalg.norm(cand - start_pt)) > 2.0 and (
                not route or float(np.linalg.norm(cand - route[-1])) > 1.8
            ):
                route.append(cand)
        route.extend(arc_pts)
        for cand in (e_near, e_mid):
            if float(np.linalg.norm(end_pt - cand)) > 2.0 and (
                not route or float(np.linalg.norm(cand - route[-1])) > 1.8
            ):
                route.append(cand)
        route.append(end_pt)
        return route

    def _build_realistic_human_route(
        self,
        entry_gate: str,
        target_gate: str,
        entry_pt: np.ndarray,
    ) -> List[np.ndarray]:
        out_side = {"N": +1.6, "S": -1.6, "W": +1.6, "E": -1.6}[target_gate]
        exit_lane = float(out_side + self.rng.uniform(-1.5, 1.5))
        exit_pt = self._gateway_portal_point(target_gate, exit_lane)
        return self._build_route_between_points(entry_pt, exit_pt, entry_gate, target_gate)

    def _maybe_get_or_create_gossip_group(self) -> Optional[Tuple[GossipGroup, np.ndarray]]:
        """Finds an open gathering group (< 3 members, not yet dispersed) or spawns a new plaza group."""
        for grp in self.groups.values():
            if not grp.dispersed and len(grp.member_ids) < len(grp.slots) and grp.chat_elapsed_s < 1.0:
                slot = grp.slots[len(grp.member_ids)]
                return grp, slot

        # Limit simultaneous active groups to 2 so corridors stay spacious
        active_groups = [g for g in self.groups.values() if not g.dispersed]
        if len(active_groups) >= 2:
            return None

        used_spots = [g.spot for g in active_groups]
        candidates = list(GOSSIP_PLAZA_SPOTS)
        self.rng.shuffle(candidates)
        for sp_tuple in candidates:
            sp = np.array(sp_tuple, dtype=np.float64)
            if any(float(np.linalg.norm(sp - us)) < 5.0 for us in used_spots):
                continue

            # Create 3 triangle slots of circumradius ~1.22m (chord distance ~2.11m >> 1.48m min_separation)
            r_chat = max(1.20, self.min_separation_m * 0.82)
            base_ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            slots = []
            for k in range(3):
                ang = base_ang + k * (2.0 * math.pi / 3.0)
                sx = float(sp[0] + r_chat * math.cos(ang))
                sy = float(sp[1] + r_chat * math.sin(ang))
                if not is_in_plus_pathway(sx, sy, margin=WALL_MARGIN_M):
                    slots = []
                    break
                slots.append(np.array([sx, sy], dtype=np.float64))

            if len(slots) == 3:
                gid = self._next_group_id
                self._next_group_id += 1
                grp = GossipGroup(
                    group_id=gid,
                    spot=sp,
                    slots=slots,
                    chat_duration_s=float(self.rng.uniform(4.2, 7.0)),
                    max_gather_wait_s=30.0,
                )
                self.groups[gid] = grp
                return grp, slots[0]
        return None

    def _trigger_uturn(self, agent: SimulatedPerson):
        """Executes a natural human hesitation + curved pivot back toward an exit."""
        agent.did_uturn = True
        agent.pause_remaining_s = float(self.rng.uniform(0.45, 1.05))
        agent.pause_anchor = agent.pos.copy()
        agent.last_pause_age_s = agent.age_s
        agent.desired_speed = min(2.05, agent.desired_speed * float(self.rng.uniform(1.05, 1.22)))
        self.uturns_performed += 1

        # Swing sideways into corridor space then walk back out
        cur_arm = self._nearest_arm(agent.pos)
        new_exit = agent.entry_exit
        if new_exit == cur_arm:
            perp = np.array([-(agent.vel[1]), agent.vel[0]], dtype=np.float64)
            pn = float(np.linalg.norm(perp))
            perp = (perp / pn) * float(self.rng.uniform(1.1, 1.8)) if pn > 1e-3 else np.array([1.2, 0.0])
            turn_pt = agent.pos + perp
            if not is_in_plus_pathway(float(turn_pt[0]), float(turn_pt[1]), margin=1.15):
                turn_pt = agent.pos - perp
            turn_pt = self._safe_pathway_pt(float(turn_pt[0]), float(turn_pt[1]))
            out_side = {"N": +1.6, "S": -1.6, "W": +1.6, "E": -1.6}[new_exit]
            exit_pt = self._gateway_portal_point(new_exit, float(out_side + self.rng.uniform(-1.3, 1.3)))
            wps = [turn_pt, exit_pt]
        else:
            out_side = {"N": +1.6, "S": -1.6, "W": +1.6, "E": -1.6}[new_exit]
            exit_pt = self._gateway_portal_point(new_exit, float(out_side + self.rng.uniform(-1.3, 1.3)))
            wps = self._build_route_between_points(agent.pos, exit_pt, cur_arm, new_exit)

        agent.target_exit = new_exit
        agent.waypoints = wps
        agent.wp_idx = 0

    def _spawn_single_entrant(self) -> Optional[SimulatedPerson]:
        """Spawns a diverse pedestrian (fast/normal/slow/waiter/uturn/gossip) at an entrance gate."""
        start_idx = self._gate_cycle_idx % len(GATEWAY_IDS)
        self._gate_cycle_idx += 1
        gates = list(GATEWAY_IDS[start_idx:]) + list(GATEWAY_IDS[:start_idx])

        for entry_gate in gates:
            in_side = {"S": +1.6, "N": -1.6, "W": -1.6, "E": +1.6}[entry_gate]
            lane_off = float(in_side + self.rng.uniform(-1.3, 1.3))
            spawn_pt = self._gateway_portal_point(entry_gate, lane_off)

            if any(float(np.linalg.norm(a.pos - spawn_pt)) < (self.min_separation_m + 0.35) for a in self.agents):
                continue

            # If an open gossip group is actively waiting for friends, recruit quickly so members unite together
            has_waiting_group = any(
                (not g.dispersed and len(g.member_ids) < len(g.slots))
                for g in self.groups.values()
            )
            roll = float(self.rng.random())
            other_gates = [g for g in GATEWAY_IDS if g != entry_gate]
            if self.scenario == "surge" and self.rng.random() < 0.72:
                hot_targets = [g for g in ("N", "E") if g != entry_gate]
                target_gate = str(self.rng.choice(hot_targets))
            else:
                target_gate = str(self.rng.choice(other_gates))

            # Assign human archetype & tailored journey
            group_id: Optional[int] = None
            group_slot: Optional[np.ndarray] = None
            pause_at_wp: Optional[int] = None
            pause_dur = 0.0
            uturn_at_wp: Optional[int] = None
            sway_amp = float(self.rng.uniform(0.18, 0.38))

            gossip_cutoff = 0.70 if has_waiting_group else 0.18
            if roll < gossip_cutoff:
                behavior = "gossip"
                res = self._maybe_get_or_create_gossip_group()
                if res is not None:
                    grp, slot = res
                    group_id = grp.group_id
                    group_slot = slot
                    spot_arm = self._nearest_arm(slot)
                    waypoints = self._build_route_between_points(spawn_pt, slot, entry_gate, spot_arm)
                    speed = float(self.rng.uniform(1.12, 1.45))
                else:
                    behavior = "normal"
                    waypoints = self._build_realistic_human_route(entry_gate, target_gate, spawn_pt)
                    speed = float(self.rng.uniform(1.10, 1.45))
            else:
                sub_r = (roll - gossip_cutoff) / max(1e-6, 1.0 - gossip_cutoff)
                waypoints = self._build_realistic_human_route(entry_gate, target_gate, spawn_pt)
                if sub_r < 0.24:
                    behavior = "fast"
                    speed = float(self.rng.uniform(1.62, 2.02))
                    sway_amp = float(self.rng.uniform(0.10, 0.22))
                elif sub_r < 0.48:
                    behavior = "slow"
                    speed = float(self.rng.uniform(0.65, 0.92))
                    sway_amp = float(self.rng.uniform(0.26, 0.46))
                elif sub_r < 0.70:
                    behavior = "waiter"
                    speed = float(self.rng.uniform(1.00, 1.35))
                    if len(waypoints) >= 3:
                        pause_at_wp = int(self.rng.integers(1, len(waypoints) - 1))
                        pause_dur = float(self.rng.uniform(1.8, 4.2))
                elif sub_r < 0.86:
                    behavior = "uturn"
                    speed = float(self.rng.uniform(1.10, 1.42))
                    if len(waypoints) >= 3:
                        uturn_at_wp = int(self.rng.integers(1, len(waypoints) - 1))
                else:
                    behavior = "normal"
                    speed = float(self.rng.uniform(1.12, 1.48))

            dir_vec = waypoints[0] - spawn_pt
            norm = max(float(np.linalg.norm(dir_vec)), 1e-4)
            init_vel = (dir_vec / norm) * (speed * 0.75)

            person = SimulatedPerson(
                agent_id=self._next_agent_id,
                pos=spawn_pt,
                vel=init_vel,
                entry_exit=entry_gate,
                target_exit=target_gate,
                waypoints=waypoints,
                wp_idx=0,
                desired_speed=speed,
                behavior=behavior,
                color_idx=(self._next_agent_id - 1) % 6,
                yaw=math.atan2(float(init_vel[1]), float(init_vel[0])),
                sway_phase=float(self.rng.uniform(0.0, 2.0 * math.pi)),
                sway_freq=float(self.rng.uniform(0.75, 1.55)),
                sway_amp=sway_amp,
                pause_at_wp=pause_at_wp,
                pause_duration_s=pause_dur,
                uturn_at_wp=uturn_at_wp,
                group_id=group_id,
                group_slot=group_slot,
                ou_lat=float(self.rng.uniform(-0.22, 0.22)),
                ou_spd=float(self.rng.uniform(0.85, 1.15)),
                pace_target=float(self.rng.uniform(0.85, 1.18)),
                regime_timer_s=float(self.rng.uniform(0.7, 2.2)),
                gait_phase=float(self.rng.uniform(0.0, 2.0 * math.pi)),
                fidget_timer_s=float(self.rng.uniform(0.6, 1.6)),
                allow_spontaneous_stops=True,
            )
            if group_id is not None and group_id in self.groups:
                self.groups[group_id].member_ids.append(person.agent_id)

            self._next_agent_id += 1
            self.agents.append(person)
            return person
        return None

    def warmup_population(self, dt: float = 1.0 / 15.0, steps: int = 900):
        """Simulates warmup steps so pauses, U-turns, and gossip clusters are active by Frame 1."""
        for _ in range(steps):
            self.step(dt=dt, substeps=4)

    def _update_gossip_groups(self, dt: float):
        """Manages uniting timers and coordinated dispersal back to exit gateways."""
        active_ids = {a.agent_id for a in self.agents}
        for grp in list(self.groups.values()):
            if grp.dispersed:
                continue
            grp.total_age_s += dt
            if len(grp.arrived_ids) >= 2:
                grp.chat_elapsed_s += dt

            should_disperse = (
                (grp.chat_elapsed_s >= grp.chat_duration_s)
                or (grp.total_age_s >= grp.max_gather_wait_s and len(grp.arrived_ids) >= 1)
                or (grp.total_age_s >= 34.0)
            )
            if should_disperse:
                grp.dispersed = True
                if len(grp.arrived_ids) >= 2:
                    self.gossip_groups_completed += 1
                # Assign members their exit walks (some sharing an exit like walking pairs!)
                spot_arm = self._nearest_arm(grp.spot)
                shared_exit = str(self.rng.choice([g for g in GATEWAY_IDS if g != spot_arm]))
                for ag in self.agents:
                    if ag.group_id == grp.group_id:
                        ag.in_gossip = False
                        ag.has_gossiped = True
                        ag.group_id = None
                        exit_gate = shared_exit if self.rng.random() < 0.65 else str(self.rng.choice(GATEWAY_IDS))
                        out_side = {"N": +1.6, "S": -1.6, "W": +1.6, "E": -1.6}[exit_gate]
                        exit_pt = self._gateway_portal_point(exit_gate, float(out_side + self.rng.uniform(-1.3, 1.3)))
                        ag.target_exit = exit_gate
                        ag.waypoints = self._build_route_between_points(ag.pos, exit_pt, spot_arm, exit_gate)
                        ag.wp_idx = 0

            # Prune empty orphaned groups cleanly
            if not any(mid in active_ids for mid in grp.member_ids) and grp.total_age_s > 2.0:
                del self.groups[grp.group_id]

    def _pairwise_triu(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        pair = self._triu_cache.get(n)
        if pair is None:
            pair = np.triu_indices(n, k=1)
            self._triu_cache[n] = pair
        return pair

    def _resolve_hard_constraints(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        relax_iters: int = 8,
    ):
        """Enforces zero overlap (>= min_separation_m), fountain exclusion, and Plus-Pathway bounds."""
        n_agents = len(positions)
        if n_agents == 0:
            return
        min_sep = self.min_separation_m
        min_sep_sq = min_sep * min_sep
        low = CORRIDOR_MIN_M + WALL_MARGIN_M
        high = CORRIDOR_MAX_M - WALL_MARGIN_M
        ti, tj = self._pairwise_triu(n_agents) if n_agents > 1 else (None, None)

        for _ in range(relax_iters):
            any_adjusted = False
            if n_agents > 1:
                dp_all = positions[ti] - positions[tj]
                d2_all = dp_all[:, 0] ** 2 + dp_all[:, 1] ** 2
                ov_idx = np.flatnonzero(d2_all < min_sep_sq)
                if len(ov_idx) > 0:
                    any_adjusted = True
                    for k in ov_idx:
                        i = int(ti[k])
                        j = int(tj[k])
                        dx = float(positions[i, 0] - positions[j, 0])
                        dy = float(positions[i, 1] - positions[j, 1])
                        d = math.hypot(dx, dy)
                        if d < min_sep:
                            nx, ny = (dx / d, dy / d) if d > 1e-5 else (1.0, 0.0)
                            half = 0.5 * (min_sep - d + 1e-4)
                            positions[i, 0] += half * nx
                            positions[i, 1] += half * ny
                            positions[j, 0] -= half * nx
                            positions[j, 1] -= half * ny
                            rel_vn = float(
                                (velocities[i, 0] - velocities[j, 0]) * nx
                                + (velocities[i, 1] - velocities[j, 1]) * ny
                            )
                            if rel_vn < 0.0:
                                imp_x = 0.5 * rel_vn * nx
                                imp_y = 0.5 * rel_vn * ny
                                velocities[i, 0] -= imp_x
                                velocities[i, 1] -= imp_y
                                velocities[j, 0] += imp_x
                                velocities[j, 1] += imp_y

            df_vec = positions - self._fountain_arr[None, :]
            df = np.hypot(df_vec[:, 0], df_vec[:, 1])
            f_idx = np.flatnonzero(df < FOUNTAIN_CLEAR_RADIUS_M)
            if len(f_idx) > 0:
                any_adjusted = True
                for i in f_idx:
                    d = float(df[i])
                    nx, ny = (float(df_vec[i, 0]) / d, float(df_vec[i, 1]) / d) if d > 1e-5 else (1.0, 0.0)
                    positions[i, 0] = FOUNTAIN_CENTER_M[0] + nx * FOUNTAIN_CLEAR_RADIUS_M
                    positions[i, 1] = FOUNTAIN_CENTER_M[1] + ny * FOUNTAIN_CLEAR_RADIUS_M
                    vn = float(velocities[i, 0] * nx + velocities[i, 1] * ny)
                    if vn < 0.0:
                        velocities[i, 0] -= vn * nx
                        velocities[i, 1] -= vn * ny

            positions[:, 0] = np.clip(positions[:, 0], WALL_MARGIN_M, VENUE_WIDTH_M - WALL_MARGIN_M)
            positions[:, 1] = np.clip(positions[:, 1], WALL_MARGIN_M, VENUE_DEPTH_M - WALL_MARGIN_M)

            px = positions[:, 0]
            py = positions[:, 1]
            in_corner_idx = np.flatnonzero(((px < low) | (px > high)) & ((py < low) | (py > high)))
            if len(in_corner_idx) > 0:
                any_adjusted = True
                for i in in_corner_idx:
                    x_i = float(positions[i, 0])
                    y_i = float(positions[i, 1])
                    if x_i < low:
                        dx_out = low - x_i
                        nx_pos, nx_dir = low, 1.0
                    else:
                        dx_out = x_i - high
                        nx_pos, nx_dir = high, -1.0
                    if y_i < low:
                        dy_out = low - y_i
                        ny_pos, ny_dir = low, 1.0
                    else:
                        dy_out = y_i - high
                        ny_pos, ny_dir = high, -1.0
                    if dx_out <= dy_out:
                        positions[i, 0] = nx_pos
                        if velocities[i, 0] * nx_dir < 0.0:
                            velocities[i, 0] = 0.0
                    else:
                        positions[i, 1] = ny_pos
                        if velocities[i, 1] * ny_dir < 0.0:
                            velocities[i, 1] = 0.0

            if not any_adjusted:
                break

    def step(self, dt: float = 1.0 / 15.0, substeps: int = 4):
        """Advances human behaviors, physics interactions, and arrival/departure cycles by dt seconds."""
        if self.continuous_arrivals and len(self.agents) < self.target_occupancy:
            self._arrival_accum_s += dt
            while self._arrival_accum_s >= self.arrival_interval_s and len(self.agents) < self.target_occupancy:
                if self._spawn_single_entrant() is None:
                    break
                self._arrival_accum_s -= self.arrival_interval_s

        self._update_gossip_groups(dt)

        n = len(self.agents)
        if n == 0:
            return

        sub_dt = dt / float(max(1, substeps))

        # Per-frame stochastic human locomotion updates (pace shifts, OU wander, gait cadence, stance fidget)
        for agent in self.agents:
            spd_now = math.hypot(float(agent.vel[0]), float(agent.vel[1]))
            agent.gait_phase += (1.35 + 2.1 * spd_now) * math.pi * dt

            if agent.pause_remaining_s > 0.0 or agent.in_gossip:
                agent.fidget_timer_s -= dt
                if agent.fidget_timer_s <= 0.0:
                    agent.fidget_timer_s = float(self.rng.uniform(1.1, 2.4))
                    ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
                    rad = float(self.rng.uniform(0.06, 0.22) if agent.in_gossip else self.rng.uniform(0.04, 0.12))
                    agent.fidget_target = np.array([rad * math.cos(ang), rad * math.sin(ang)], dtype=np.float64)
                agent.fidget_offset += (agent.fidget_target - agent.fidget_offset) * min(1.0, 2.2 * dt)
            elif agent.allow_spontaneous_stops:
                agent.pause_anchor = None
                agent.fidget_target = np.zeros(2, dtype=np.float64)
                agent.fidget_offset = np.zeros(2, dtype=np.float64)
                agent.regime_timer_s -= dt
                if agent.regime_timer_s <= 0.0:
                    agent.regime_timer_s = float(self.rng.uniform(1.6, 3.6))
                    df_fountain = math.hypot(float(agent.pos[0]) - FOUNTAIN_CENTER_M[0], float(agent.pos[1]) - FOUNTAIN_CENTER_M[1])
                    dist_final = (
                        math.hypot(float(agent.pos[0] - agent.waypoints[-1][0]), float(agent.pos[1] - agent.waypoints[-1][1]))
                        if agent.waypoints
                        else 0.0
                    )
                    pause_prob = 0.065 if df_fountain < 7.2 else 0.035
                    can_spontaneous_pause = (
                        (agent.age_s - agent.last_pause_age_s) >= 11.0
                        and agent.behavior != "fast"
                        and dist_final > 4.5
                        and agent.group_id is None
                    )
                    if can_spontaneous_pause and self.rng.random() < pause_prob:
                        agent.pause_remaining_s = float(self.rng.uniform(0.95, 2.30))
                        agent.pause_anchor = agent.pos.copy()
                        agent.last_pause_age_s = agent.age_s
                        self.pauses_performed += 1
                    elif agent.desired_speed < 0.90:
                        agent.pace_target = float(self.rng.uniform(0.88, 1.18))
                    elif self.scenario == "surge" and (
                        (14.5 <= agent.pos[0] <= 23.5 and 27.5 <= agent.pos[1] <= 34.5 and agent.target_exit == "N")
                        or (26.5 <= agent.pos[0] <= 33.5 and 14.5 <= agent.pos[1] <= 23.5 and agent.target_exit == "E")
                    ):
                        # Simulated turnstile bottleneck queue drag creating localized HIGH/CRITICAL clusters
                        agent.pace_target = float(self.rng.uniform(0.28, 0.55))
                        if can_spontaneous_pause and self.rng.random() < 0.30:
                            agent.pause_remaining_s = float(self.rng.uniform(1.2, 2.8))
                            agent.pause_anchor = agent.pos.copy()
                            agent.last_pause_age_s = agent.age_s
                            self.pauses_performed += 1
                    else:
                        p_roll = float(self.rng.random())
                        if p_roll < 0.22:
                            agent.pace_target = float(self.rng.uniform(0.65, 0.84))
                        elif p_roll < 0.74:
                            agent.pace_target = float(self.rng.uniform(0.90, 1.12))
                        else:
                            agent.pace_target = float(self.rng.uniform(1.14, 1.28))

                agent.ou_spd += (agent.pace_target - agent.ou_spd) * min(1.0, 1.35 * dt) + float(
                    self.rng.normal(0.0, 0.045 * math.sqrt(dt))
                )
                agent.ou_spd = float(np.clip(agent.ou_spd, 0.55, 1.32))
                agent.ou_lat += (-0.95 * agent.ou_lat) * dt + float(self.rng.normal(0.0, 0.28 * math.sqrt(dt)))
                agent.ou_lat = float(np.clip(agent.ou_lat, -0.36, 0.36))

        for _ in range(substeps):
            positions = np.array([a.pos for a in self.agents], dtype=np.float64)
            velocities = np.array([a.vel for a in self.agents], dtype=np.float64)
            f_total = np.zeros_like(positions)

            # 1. Human behavioral steering (waits, U-turns, gossiping, gait & OU wandering walks)
            for i, agent in enumerate(self.agents):
                agent.age_s += sub_dt
                agent.sway_phase += agent.sway_freq * sub_dt

                # Handle active gossip chatting state with subtle weight shifts & glances
                if agent.in_gossip and agent.group_id in self.groups:
                    grp = self.groups[agent.group_id]
                    slot = (agent.group_slot if agent.group_slot is not None else grp.spot) + agent.fidget_offset
                    to_center = grp.spot - positions[i]
                    if math.hypot(float(to_center[0]), float(to_center[1])) > 1e-3:
                        agent.yaw = math.atan2(float(to_center[1]), float(to_center[0])) + 0.25 * math.sin(agent.sway_phase)
                    slot_pull = (slot - positions[i]) * 1.9
                    f_total[i] += agent.mass * (slot_pull - velocities[i]) / 0.36
                    continue

                # Handle mid-journey wait/delay with slight standing weight shift
                if agent.pause_remaining_s > 0.0:
                    agent.pause_remaining_s = max(0.0, agent.pause_remaining_s - sub_dt)
                    agent.yaw += 0.25 * math.sin(agent.sway_phase * 0.7) * sub_dt
                    if agent.pause_anchor is not None:
                        anchor = agent.pause_anchor + agent.fidget_offset
                        hold_pull = (anchor - positions[i]) * 1.8
                        f_total[i] += agent.mass * (hold_pull - velocities[i]) / 0.35
                    else:
                        f_total[i] += agent.mass * (-velocities[i]) / 0.35
                    continue

                if agent.wp_idx >= len(agent.waypoints):
                    continue

                target = agent.waypoints[agent.wp_idx]
                diff = target - positions[i]
                dist = math.hypot(float(diff[0]), float(diff[1]))
                is_final_wp = (agent.wp_idx == len(agent.waypoints) - 1)
                if is_final_wp and agent.group_id is not None and not agent.has_gossiped:
                    reach_r = 1.25
                else:
                    reach_r = 0.85 if is_final_wp else 1.45

                if dist < reach_r:
                    # Trigger planned mid-walk delay or U-turn
                    if not agent.did_pause and agent.pause_at_wp == agent.wp_idx:
                        agent.did_pause = True
                        agent.pause_remaining_s = agent.pause_duration_s
                        agent.pause_anchor = positions[i].copy()
                        agent.last_pause_age_s = agent.age_s
                        self.pauses_performed += 1
                    elif not agent.did_uturn and agent.uturn_at_wp == agent.wp_idx:
                        self._trigger_uturn(agent)
                        continue
                    elif is_final_wp and agent.group_id in self.groups and not agent.has_gossiped:
                        agent.in_gossip = True
                        self.groups[agent.group_id].arrived_ids.add(agent.agent_id)
                        continue

                    agent.wp_idx += 1
                    if agent.wp_idx < len(agent.waypoints):
                        target = agent.waypoints[agent.wp_idx]
                        diff = target - positions[i]
                        dist = math.hypot(float(diff[0]), float(diff[1]))
                    else:
                        continue

                if dist > 1e-4:
                    e_dir = diff / dist
                    perp = np.array([-e_dir[1], e_dir[0]], dtype=np.float64)
                    sway_scale = min(1.0, dist / 2.2) if is_final_wp else 1.0
                    wander_lat = (
                        agent.ou_lat * 0.38
                        + math.sin(agent.sway_phase) * (agent.sway_amp * 0.55)
                        + math.sin(agent.gait_phase) * (0.025 if agent.allow_spontaneous_stops else 0.0)
                    ) * sway_scale
                    steered_dir = e_dir + wander_lat * perp
                    sd_norm = max(math.hypot(float(steered_dir[0]), float(steered_dir[1])), 1e-4)
                    steered_dir /= sd_norm

                    gait_surge = 1.0 + (0.035 * math.cos(agent.gait_phase) if agent.allow_spontaneous_stops else 0.0)
                    speed_mod = agent.ou_spd * gait_surge * (1.0 + 0.07 * math.sin(0.6 * agent.sway_phase + agent.agent_id))
                    v_des = steered_dir * (agent.desired_speed * speed_mod)
                    f_total[i] += agent.mass * (v_des - velocities[i]) / 0.34

            # 2. Collision avoidance physics: vectorized TTC anticipatory evasion + personal-space repulsion
            if n > 1:
                ti, tj = self._pairwise_triu(n)
                dp_all = positions[ti] - positions[tj]
                d2_all = dp_all[:, 0] ** 2 + dp_all[:, 1] ** 2
                active_mask = d2_all < (4.2 * 4.2)
                if np.any(active_mask):
                    iu = ti[active_mask]
                    ju = tj[active_mask]
                    dp = dp_all[active_mask]
                    d = np.sqrt(d2_all[active_mask])
                    n_ij = dp / np.maximum(d, 1e-4)[:, None]

                    rep_pad = 0.20 if self.scenario == "surge" else 0.55
                    rep_gain = 150.0 if self.scenario == "surge" else 420.0
                    rep_mask = d < (self.min_separation_m + rep_pad)
                    if np.any(rep_mask):
                        pen = self.min_separation_m - d[rep_mask]
                        rep_mag = rep_gain * np.exp(np.clip(pen / 0.22, -10.0, 3.8))
                        f_rep = rep_mag[:, None] * n_ij[rep_mask]
                        np.add.at(f_total, iu[rep_mask], f_rep)
                        np.add.at(f_total, ju[rep_mask], -f_rep)

                    dv = velocities[iu] - velocities[ju]
                    rel_v_sq = dv[:, 0] ** 2 + dv[:, 1] ** 2
                    group_ids = np.array(
                        [a.group_id if a.group_id is not None else -1 for a in self.agents],
                        dtype=np.int64,
                    )
                    same_grp = (group_ids[iu] >= 0) & (group_ids[iu] == group_ids[ju])
                    ttc_cand = (rel_v_sq > 0.08) & (~same_grp)
                    if np.any(ttc_cand):
                        iu_c = iu[ttc_cand]
                        ju_c = ju[ttc_cand]
                        dp_c = dp[ttc_cand]
                        dv_c = dv[ttc_cand]
                        ttc = -np.sum(dp_c * dv_c, axis=1) / rel_v_sq[ttc_cand]
                        t_ok = (ttc > 0.0) & (ttc < 3.4)
                        if np.any(t_ok):
                            iu_t = iu_c[t_ok]
                            ju_t = ju_c[t_ok]
                            future_dp = dp_c[t_ok] + dv_c[t_ok] * ttc[t_ok, None]
                            miss_d = np.hypot(future_dp[:, 0], future_dp[:, 1])
                            avoid_thresh = self.min_separation_m + 0.45
                            m_ok = miss_d < avoid_thresh
                            if np.any(m_ok):
                                iu_m = iu_t[m_ok]
                                ju_m = ju_t[m_ok]
                                fdp_m = future_dp[m_ok]
                                miss_m = miss_d[m_ok]
                                ttc_m = ttc[t_ok][m_ok]
                                vi = velocities[iu_m]
                                vi_norm = np.maximum(np.hypot(vi[:, 0], vi[:, 1]), 1e-3)
                                e_i = vi / vi_norm[:, None]
                                right_perp = np.column_stack([e_i[:, 1], -e_i[:, 0]])
                                lat_proj = np.sum(fdp_m * right_perp, axis=1)
                                sign = np.where(
                                    (miss_m > 0.15) & (np.abs(lat_proj) > 0.20) & (lat_proj < 0.0),
                                    -1.0,
                                    1.0,
                                )
                                urg = (1.0 - ttc_m / 3.4) * (1.0 - miss_m / avoid_thresh + 0.45)
                                f_dodge = (560.0 * urg * sign)[:, None] * right_perp
                                np.add.at(f_total, iu_m, f_dodge)
                                np.add.at(f_total, ju_m, -f_dodge)

            # 3. Vectorized wall, inner corner, and fountain steering repulsion
            df_vec = positions - self._fountain_arr[None, :]
            df = np.hypot(df_vec[:, 0], df_vec[:, 1])
            f_mask = df < (FOUNTAIN_CLEAR_RADIUS_M + 1.1)
            if np.any(f_mask):
                nf = df_vec[f_mask] / np.maximum(df[f_mask], 1e-4)[:, None]
                pen_f = (FOUNTAIN_CLEAR_RADIUS_M + 0.15) - df[f_mask]
                f_total[f_mask] += (700.0 * np.exp(np.clip(pen_f / 0.30, -10.0, 3.5)))[:, None] * nf

            dc_vec = positions[:, None, :] - self._corners_arr[None, :, :]
            dc = np.hypot(dc_vec[:, :, 0], dc_vec[:, :, 1])
            c_mask = dc < 1.1
            if np.any(c_mask):
                nc = dc_vec / np.maximum(dc, 1e-4)[:, :, None]
                cf = np.where(c_mask, 450.0 * np.exp(np.clip((0.75 - dc) / 0.22, -10.0, 3.0)), 0.0)
                f_total += np.sum(cf[:, :, None] * nc, axis=1)

            rel_p = positions[:, None, :] - self._wall_p1[None, :, :]
            t_seg = np.clip(
                np.sum(rel_p * self._wall_seg[None, :, :], axis=2) / self._wall_len_sq[None, :],
                0.0,
                1.0,
            )
            closest = self._wall_p1[None, :, :] + t_seg[:, :, None] * self._wall_seg[None, :, :]
            dw_vec = positions[:, None, :] - closest
            dw = np.hypot(dw_vec[:, :, 0], dw_vec[:, :, 1])
            w_mask = dw < 0.85
            if np.any(w_mask):
                nw = dw_vec / np.maximum(dw, 1e-4)[:, :, None]
                wf = np.where(w_mask, 420.0 * np.exp(np.clip((WALL_MARGIN_M - dw) / 0.20, -10.0, 3.5)), 0.0)
                f_total += np.sum(wf[:, :, None] * nw, axis=1)

            # 4. Integrate & enforce hard non-overlap + Plus-Pathway containment
            masses = np.array([a.mass for a in self.agents], dtype=np.float64)[:, None]
            new_velocities = velocities + (f_total / masses) * sub_dt
            for i, agent in enumerate(self.agents):
                spd = float(np.linalg.norm(new_velocities[i]))
                max_spd = max(agent.desired_speed * 1.48, 0.5)
                if spd > max_spd:
                    new_velocities[i] *= max_spd / spd

            new_positions = positions + new_velocities * sub_dt
            self._resolve_hard_constraints(new_positions, new_velocities)

            for i, agent in enumerate(self.agents):
                agent.pos = new_positions[i]
                agent.vel = new_velocities[i]
                if not agent.in_gossip and float(np.linalg.norm(agent.vel)) > 0.08:
                    agent.yaw = math.atan2(float(agent.vel[1]), float(agent.vel[0]))

        # Despawn commuters who exited cleanly through destination gateway
        remaining: List[SimulatedPerson] = []
        for agent in self.agents:
            reached_exit = (not agent.in_gossip) and (agent.wp_idx >= len(agent.waypoints))
            if not reached_exit and not agent.in_gossip and agent.waypoints and agent.group_id is None:
                dist_goal = float(np.linalg.norm(agent.pos - agent.waypoints[-1]))
                if agent.wp_idx == len(agent.waypoints) - 1 and dist_goal < 1.1:
                    reached_exit = True
            if reached_exit:
                self.completed_trips += 1
                continue
            if agent.age_s > 85.0:
                continue
            remaining.append(agent)
        self.agents = remaining

    def min_pairwise_distance(self) -> float:
        """Returns minimum Euclidean meter distance between any two simulated agents."""
        if len(self.agents) < 2:
            return float("inf")
        pts = np.array([a.pos for a in self.agents], dtype=np.float64)
        diff = pts[:, None, :] - pts[None, :, :]
        dists = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dists, np.inf)
        return float(np.min(dists))

    def min_fountain_distance(self) -> float:
        """Returns minimum distance from any agent to the central clock fountain center."""
        if not self.agents:
            return float("inf")
        fountain = np.array(FOUNTAIN_CENTER_M, dtype=np.float64)
        return float(min(np.linalg.norm(a.pos - fountain) for a in self.agents))

    def all_inside_plus_pathway(self) -> bool:
        """Returns True iff every active agent sits strictly inside the Plus-Shaped Walkway."""
        return all(is_in_plus_pathway(float(a.pos[0]), float(a.pos[1]), margin=0.0) for a in self.agents)
