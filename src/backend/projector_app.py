#!/usr/bin/env python3
"""
CrowdSafe MVP — Triple-Window Real-Time Projector & Floor Plan Sentinel
High-Performance Display-Scale Architecture (Supports 10, 15, 25, 30, 60+ FPS)

Simultaneously renders 3 distinct synchronized windows:
  1. Window 1: 2D Floor Plan WITHOUT camera projection (pure blueprint with camera FOV boundary & sightline)
  2. Window 2: 2D Floor Plan WITH camera projection AND human location dots
  3. Window 3: Original Camera Video feed with bounding boxes and ground-contact points

Optimized with display-resolution pre-scaled canvases and direct display homography,
reducing per-frame overhead from ~102ms down to ~2.5ms to achieve smooth 60+ FPS playback.
"""
import sys
import os
import argparse
import math
import time
import glob
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Sequence, Union
import cv2
import numpy as np

# Ensure cv2/qt/fonts directory exists to suppress Qt font database warning on Linux
try:
    _qt_font_dir = Path(cv2.__file__).resolve().parent / "qt" / "fonts"
    _qt_font_dir.mkdir(parents=True, exist_ok=True)
except Exception:
    pass

# Ensure mvp/ is on sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import DEFAULT_FLOOR_PLAN, FLOOR_PLAN_LIGHT, FLOOR_PLAN_DARK
from core.projection import PlanarProjector
from core.detection_source import (
    BaseDetectionSource,
    AnnotationDetectionSource,
    ModelDetectionSource,
    PersonDetection
)
from core.crowd_analytics import (
    CrowdFrameAnalytics,
    RISK_COLORS_BGR,
    TemporalRiskSmoother,
    analyze_crowd_clusters,
    floor_px_to_meters,
    meters_to_disp_px,
)
from calibrate import (
    CalibrationGUI,
    resolve_series_path,
    resolve_universal_targets,
    resolve_multi_targets,
    find_images_in_dir,
    find_existing_calibration_file,
)


def draw_uniform_person_dot(canvas: np.ndarray, dx: int, dy: int):
    """Draws the uniform 4-tier high-contrast pedestrian marker onto a floor plan canvas."""
    cv2.circle(canvas, (dx, dy), 9, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(canvas, (dx, dy), 7, (0, 140, 255), 2, cv2.LINE_AA)
    cv2.circle(canvas, (dx, dy), 5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(canvas, (dx, dy), 3, (0, 0, 255), -1, cv2.LINE_AA)


def draw_risk_person_dot(canvas: np.ndarray, dx: int, dy: int, color_bgr: Tuple[int, int, int], radius: int = 5):
    """Draws a compact risk-colored pedestrian dot cleanly suited for dense crowd clusters."""
    cv2.circle(canvas, (dx, dy), radius + 1, (15, 15, 20), 1, cv2.LINE_AA)
    cv2.circle(canvas, (dx, dy), radius, color_bgr, -1, cv2.LINE_AA)
    cv2.circle(canvas, (dx, dy), max(1, radius - 3), (255, 255, 255), -1, cv2.LINE_AA)


@dataclass
class CameraStream:
    """Encapsulates frame state, calibration homography, and detection source for a single camera folder."""
    source_dir: Path
    image_files: List[str]
    projector: PlanarProjector
    detector: BaseDetectionSource
    calib_path: Path
    is_calibrated_file: bool = True
    frame_ptr: int = 0
    H_disp: Optional[np.ndarray] = None
    disp_quad: Optional[np.ndarray] = None
    last_frame: Optional[np.ndarray] = None
    last_detections: List[PersonDetection] = field(default_factory=list)
    last_frame_idx: int = 1

    @property
    def name(self) -> str:
        return self.source_dir.name


def parse_args():
    parser = argparse.ArgumentParser(description="CrowdSafe Triple-Window Floor Plan Projector")
    parser.add_argument(
        "--series",
        nargs="+",
        type=str,
        default=None,
        help="One or more camera series numbers in DataSet/ (e.g. --series 40 70 73 79)"
    )
    parser.add_argument(
        "--source",
        "--sources",
        dest="sources",
        nargs="+",
        type=str,
        default=None,
        help="One or more camera series directories or image paths (e.g. --sources DataSet/40 DataSet/70 DataSet/73 DataSet/79)"
    )
    parser.add_argument("--floor-plan", type=str, default=None, help="Path to custom 2D floor plan image")
    parser.add_argument("--theme", type=str, default="dark", choices=["dark", "light"], help="Active floor plan theme (dark: Tactical Game Map, light: Clean CAD Base)")
    parser.add_argument("--overlay", action="store_true", default=False, help="Show camera boundary outline and sightline arrow overlay (default: False/Clear)")
    parser.add_argument("--show-video", action="store_true", default=False, help="Blend warped camera video feed over Window 2 floor plan (default: False - clean floor plan with dots only)")
    parser.add_argument("--calibration", type=str, default=None, help="Path to calibration.json (single-source override; defaults to <source>/calibration.json per folder)")
    parser.add_argument("--fps", type=float, default=10.0, help="Playback speed in FPS (e.g. 10.0, 15.0, 30.0, 60.0)")
    parser.add_argument("--alpha", type=float, default=0.45, help="Camera projection transparency alpha on floor plan (default: 0.45)")
    parser.add_argument("--mode", type=str, default="annotation", choices=["annotation", "model"], help="Detection engine mode")
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI windows")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    parser.add_argument("--no-analytics", action="store_true", help="Disable Window 4 (Window 2 Crowd Analytics copy)")
    parser.add_argument("--show-badges", action="store_true", default=False, help="Show floating per-cluster numeric badges on Window 4 (default: False)")
    parser.add_argument("--eps-m", type=float, default=2.0, help="DBSCAN clustering radius in meters (default: 2.0)")
    parser.add_argument("--min-samples", type=int, default=3, help="DBSCAN min_samples per cluster (default: 3)")
    parser.add_argument("--merge-radius-m", type=float, default=0.55, help="Cross-camera deduplication radius in meters (default: 0.55)")
    parser.add_argument("--min-risk-count", type=int, default=4, help="Minimum cluster headcount before risk escalates past SAFE (default: 4)")
    parser.add_argument("--list", action="store_true", help="List all available camera series")
    return parser.parse_args()


class ProjectorApp:
    """Manages synchronized multi-window playback, 2D floor projection, and crowd density analytics."""

    def __init__(
        self,
        source_dir: Optional[Union[Path, str, Sequence[Union[Path, str]]]] = None,
        floor_plan_path: Optional[Path] = None,
        calibration_path: Optional[Union[Path, str, Sequence[Optional[Union[Path, str]]]]] = None,
        target_fps: float = 10.0,
        alpha: float = 0.45,
        mode: str = "annotation",
        headless: bool = False,
        theme: str = "dark",
        overlay: bool = False,
        show_video: bool = False,
        source_dirs: Optional[Sequence[Union[Path, str]]] = None,
        show_analytics: bool = True,
        show_cluster_badges: bool = False,
        cluster_eps_m: float = 2.0,
        cluster_min_samples: int = 3,
        cluster_merge_radius_m: float = 0.55,
        cluster_min_risk_count: int = 4,
    ):
        self.target_fps = max(float(target_fps), 0.1)
        self.interval = 1.0 / self.target_fps
        self.alpha = float(np.clip(alpha, 0.05, 0.95))
        self.mode = mode
        self.headless = headless
        self.is_paused = False
        self.show_hud = True
        self.win1_show_dots = False  # Toggleable with 'd' key
        self.theme = theme.lower() if theme in ["dark", "light"] else "dark"
        self.show_overlay = bool(overlay)  # Toggleable with 'o' key (default: False/Clear)
        self.show_video = bool(show_video)  # Toggleable with 'v' key (default: False/Clean Map + Dots)
        self.show_analytics = bool(show_analytics)
        self.show_cluster_badges = bool(show_cluster_badges)
        self.cluster_eps_m = float(cluster_eps_m)
        self.cluster_min_samples = int(cluster_min_samples)
        self.cluster_merge_radius_m = float(cluster_merge_radius_m)
        self.cluster_min_risk_count = int(cluster_min_risk_count)
        self.last_analytics: Optional[CrowdFrameAnalytics] = None
        self._analytics_smoother = TemporalRiskSmoother()

        # Shared model inference engine (initialized once on demand when mode == 'model')
        self._shared_density_engine = None
        self._shared_spatial_analyzer = None

        # Display window default dimensions
        self.disp_cam_size = (720, 480)
        self.disp_floor_size = (680, 680)
        self.disp_floor_w, self.disp_floor_h = self.disp_floor_size

        # Theme clickable button area on Window 2 HUD: (x1, y1, x2, y2)
        self.theme_btn_rect = (self.disp_floor_w - 180, 8, self.disp_floor_w - 15, 36)

        # ---------------------------------------------------------
        # Window 1 Floor Plan (Architectural Blueprint - Permanent)
        # ---------------------------------------------------------
        self.win1_floor_path = Path(floor_plan_path).resolve() if floor_plan_path else Path(DEFAULT_FLOOR_PLAN).resolve()
        if not self.win1_floor_path.is_file():
            self.win1_floor_path = Path(DEFAULT_FLOOR_PLAN).resolve()

        self.win1_floor_orig = cv2.imread(str(self.win1_floor_path))
        if self.win1_floor_orig is None:
            fallback = Path(FLOOR_PLAN_DARK).resolve()
            self.win1_floor_orig = cv2.imread(str(fallback))
            self.win1_floor_path = fallback

        self.win1_floor_disp = cv2.resize(
            self.win1_floor_orig, (self.disp_floor_w, self.disp_floor_h), interpolation=cv2.INTER_AREA
        )

        # ---------------------------------------------------------
        # Window 2 Floor Plan Themes (Dynamic Toggle: Light CAD vs Dark Tactical)
        # ---------------------------------------------------------
        self.floor_light_path = Path(FLOOR_PLAN_LIGHT).resolve()
        self.floor_dark_path = Path(FLOOR_PLAN_DARK).resolve()

        # Load Light CAD Theme (design_4_clean_base.png)
        self.floor_light_orig = cv2.imread(str(self.floor_light_path)) if self.floor_light_path.is_file() else None
        # Load Dark Tactical Theme (design_4_tactical_gamemap.png)
        self.floor_dark_orig = cv2.imread(str(self.floor_dark_path)) if self.floor_dark_path.is_file() else None

        # Robust fallbacks if any image is missing
        if self.floor_light_orig is None and self.floor_dark_orig is not None:
            self.floor_light_orig = self.floor_dark_orig.copy()
        elif self.floor_dark_orig is None and self.floor_light_orig is not None:
            self.floor_dark_orig = self.floor_light_orig.copy()
        elif self.floor_light_orig is None and self.floor_dark_orig is None:
            self.floor_light_orig = self.win1_floor_orig.copy()
            self.floor_dark_orig = self.win1_floor_orig.copy()

        # Active floor image orig defaults to active theme
        self.floor_img_orig = self.floor_dark_orig if self.theme == "dark" else self.floor_light_orig
        self.floor_h, self.floor_w = self.floor_img_orig.shape[:2]
        self.floor_plan_path = self.floor_dark_path if self.theme == "dark" else self.floor_light_path

        # Pre-scale BOTH floor plan canvases for ultra-low latency rendering (0.5ms vs 30ms)
        self.scale_x = float(self.disp_floor_w) / float(self.floor_w)
        self.scale_y = float(self.disp_floor_h) / float(self.floor_h)
        self.floor_light_disp = cv2.resize(
            self.floor_light_orig, (self.disp_floor_w, self.disp_floor_h), interpolation=cv2.INTER_AREA
        )
        self.floor_dark_disp = cv2.resize(
            self.floor_dark_orig, (self.disp_floor_w, self.disp_floor_h), interpolation=cv2.INTER_AREA
        )

        # Notifications & Status Toast
        self.status_toast: str = ""
        self.toast_time: float = 0.0
        self.has_unsaved_projection: bool = False

        # Resolve 1 or more input folder/file streams
        resolved_dirs = self._resolve_input_directories(source_dir, source_dirs)
        if isinstance(calibration_path, (list, tuple)):
            calib_overrides = [Path(c).resolve() if c else None for c in calibration_path]
        elif calibration_path and len(resolved_dirs) == 1:
            calib_overrides = [Path(calibration_path).resolve()]
        else:
            calib_overrides = [None] * len(resolved_dirs)

        self.streams: List[CameraStream] = [
            self._create_camera_stream(d, calib_overrides[i] if i < len(calib_overrides) else None)
            for i, d in enumerate(resolved_dirs)
        ]
        self.active_stream_idx: int = 0
        self.multi_cam_mode: bool = len(self.streams) > 1
        self.win3_grid_mode: bool = True
        self.win3_tile_rects: List[Tuple[int, int, int, int, int]] = []

        # Sibling discovery metadata for single-folder 'n'/'p' switching
        self.series_list: List[Path] = self._discover_series()
        self.active_series_idx: int = self._find_active_series_idx()

        # Adjust Window 3 default dimensions for multi-camera grid when N > 1
        if self.multi_cam_mode:
            _, _, _, _, _, gw, gh = self._compute_grid_layout(len(self.streams))
            self.disp_cam_size = (gw, gh)

        # 4 Distinct Window Names (Window 4 is the Analytics copy of Window 2)
        self.win_floor_proj = "1. Floor Plan (No Camera Projection)"
        self.win_floor_dots = "2. Floor Plan + Projection + Human Dots"
        self.win_cam_video = self._build_win3_title()
        self.win_floor_analytics = "4. Crowd Analytics (Density & Risk Clusters)"

        # Initialize GUI windows
        if not self.headless:
            self._init_gui_windows()

    @property
    def active_stream(self) -> CameraStream:
        """Returns the currently focused CameraStream."""
        return self.streams[self.active_stream_idx]

    @property
    def source_dir(self) -> Path:
        return self.active_stream.source_dir

    @property
    def custom_calib_path(self) -> Optional[Path]:
        return self.active_stream.calib_path if self.active_stream.is_calibrated_file else None

    @property
    def projector(self) -> PlanarProjector:
        return self.active_stream.projector

    @projector.setter
    def projector(self, value: PlanarProjector):
        self.active_stream.projector = value

    @property
    def H_disp(self) -> Optional[np.ndarray]:
        return self.active_stream.H_disp

    @property
    def disp_quad(self) -> Optional[np.ndarray]:
        return self.active_stream.disp_quad

    @property
    def image_files(self) -> List[str]:
        return self.active_stream.image_files

    @property
    def detector(self) -> BaseDetectionSource:
        return self.active_stream.detector

    @property
    def floor_img_disp(self) -> np.ndarray:
        """Returns the pre-scaled display canvas for the active theme."""
        return self.floor_dark_disp if self.theme == "dark" else self.floor_light_disp

    def _build_win3_title(self) -> str:
        if self.multi_cam_mode:
            return f"3. Multi-Camera Feeds ({len(self.streams)} Active) [Focus: {self.active_stream.name}]"
        return f"3. Camera Video Feed [{self.active_stream.name}]"

    def _init_gui_windows(self):
        """Creates and positions all active OpenCV windows cleanly."""
        try:
            cv2.namedWindow(self.win_floor_proj, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.win_floor_proj, self.disp_floor_w, self.disp_floor_h)
            cv2.moveWindow(self.win_floor_proj, 30, 50)

            cv2.namedWindow(self.win_floor_dots, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.win_floor_dots, self.disp_floor_w, self.disp_floor_h)
            cv2.moveWindow(self.win_floor_dots, 730, 50)

            cv2.namedWindow(self.win_cam_video, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.win_cam_video, self.disp_cam_size[0], self.disp_cam_size[1])
            cv2.moveWindow(self.win_cam_video, 30, 760)

            if self.show_analytics:
                cv2.namedWindow(self.win_floor_analytics, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.win_floor_analytics, self.disp_floor_w, self.disp_floor_h)
                cv2.moveWindow(self.win_floor_analytics, 730, 760)
        except Exception as e:
            print(f"[Projector] Warning: GUI window creation failed ({e}). Running in headless mode.")
            self.headless = True

    def _resolve_input_directories(
        self,
        source_dir: Optional[Union[Path, str, Sequence[Union[Path, str]]]],
        source_dirs: Optional[Sequence[Union[Path, str]]]
    ) -> List[Path]:
        """Normalizes single or multi-source constructor parameters into deduplicated resolved Paths."""
        if source_dirs is not None:
            raw_list = list(source_dirs)
        elif isinstance(source_dir, (list, tuple)):
            raw_list = list(source_dir)
        elif source_dir is not None:
            raw_list = [source_dir]
        else:
            raw_list = ["DataSet/40"]

        resolved: List[Path] = []
        seen = set()
        for item in raw_list:
            p = resolve_series_path(str(item)) if isinstance(item, str) else Path(item).resolve()
            if not p.exists():
                p = resolve_series_path(str(item))

            if p.is_dir() and not find_images_in_dir(p):
                sub_dirs = [d for d in sorted(p.iterdir()) if d.is_dir() and find_images_in_dir(d)]
                if len(raw_list) == 1 and sub_dirs:
                    # Single parent dataset directory passed: keep traditional sibling default behavior
                    targets, idx = resolve_universal_targets(str(p))
                    expanded = [targets[idx].path]
                else:
                    expanded = sub_dirs if sub_dirs else [p]
            else:
                expanded = [p]

            for ep in expanded:
                ep_res = ep.resolve()
                if ep_res not in seen:
                    seen.add(ep_res)
                    resolved.append(ep_res)

        if not resolved:
            raise ValueError("No valid camera source directories or image files were provided.")
        return resolved

    def _create_detector(self, src_path: Path) -> BaseDetectionSource:
        """Creates detection adapter for a camera folder, sharing model weights across streams."""
        if self.mode == "annotation":
            return AnnotationDetectionSource(src_path)

        if self._shared_density_engine is None:
            from core.density_engine import get_density_engine
            from core.spatial_analyzer import SpatialAnalyzer
            self._shared_density_engine = get_density_engine("fast_sim")
            self._shared_spatial_analyzer = SpatialAnalyzer()
        return ModelDetectionSource(self._shared_density_engine, self._shared_spatial_analyzer)

    def _create_camera_stream(self, src_path: Path, custom_calib: Optional[Path] = None) -> CameraStream:
        """Initializes image index, calibration homography, and detection source for a single stream."""
        if src_path.is_file():
            image_files = [str(src_path)]
            default_calib = custom_calib or (src_path.parent / f"{src_path.stem}_calibration.json")
        else:
            image_files = sorted(
                glob.glob(str(src_path / "*.jpg")) + glob.glob(str(src_path / "*.png")) +
                glob.glob(str(src_path / "*.jpeg")) + glob.glob(str(src_path / "*.webp"))
            )
            if not image_files:
                raise ValueError(f"No image files found in: {src_path}")
            default_calib = custom_calib or (src_path / "calibration.json")

        discovered_calib = find_existing_calibration_file(src_path, custom_calib)
        calib_file = discovered_calib if discovered_calib is not None else default_calib
        is_cal_file = discovered_calib is not None
        if is_cal_file:
            print(f"[Projector] Loading calibration for [{src_path.name}] from: {calib_file}")
            projector = PlanarProjector.load_calibration(calib_file)
        else:
            print(f"[Projector] ⚠️ No calibration found at {calib_file} for [{src_path.name}]!")
            print(f"            Using default centered projection. Press 'c' while focused to calibrate.")
            first_frame = cv2.imread(image_files[0])
            if first_frame is None:
                raise ValueError(f"Failed to read initial frame: {image_files[0]}")
            cam_h, cam_w = first_frame.shape[:2]
            projector = PlanarProjector(
                camera_shape=(cam_h, cam_w),
                floor_shape=(self.floor_h, self.floor_w)
            )
            cx, cy = self.floor_w / 2.0, self.floor_h / 2.0
            bw, bh = self.floor_w * 0.16, self.floor_h * 0.16
            projector.compute_from_points(
                [(0.0, 0.0), (float(cam_w), 0.0), (float(cam_w), float(cam_h)), (0.0, float(cam_h))],
                [(cx - bw, cy - bh), (cx + bw, cy - bh), (cx + bw, cy + bh), (cx - bw, cy + bh)]
            )

        detector = self._create_detector(src_path)
        stream = CameraStream(
            source_dir=src_path,
            image_files=image_files,
            projector=projector,
            detector=detector,
            calib_path=calib_file,
            is_calibrated_file=is_cal_file,
        )
        self._update_stream_disp_homography(stream)
        return stream

    def toggle_theme(self):
        """Toggles active theme between 'dark' (Tactical Game Map) and 'light' (Clean CAD Base)."""
        self.theme = "light" if self.theme == "dark" else "dark"
        self.floor_img_orig = self.floor_dark_orig if self.theme == "dark" else self.floor_light_orig
        self.floor_plan_path = self.floor_dark_path if self.theme == "dark" else self.floor_light_path
        label = "Tactical Dark" if self.theme == "dark" else "Clean Light CAD"
        self.set_toast(f"Theme: {label}")
        print(f"🎨 [Projector] Floor Plan Theme: {label}")

    def toggle_overlay(self):
        """Toggles camera FOV boundary outline and sightline arrow overlay ON/OFF."""
        self.show_overlay = not self.show_overlay
        status = "ON" if self.show_overlay else "Clear (Hidden)"
        self.set_toast(f"Overlay: {status}")
        print(f"📐 [Projector] Boundary Outline & Arrow: {status}")

    def toggle_video_overlay(self):
        """Toggles warped camera video projection over Window 2 / Window 4 floor plan ON/OFF."""
        self.show_video = not self.show_video
        status = "ON (Warped Feed)" if self.show_video else "OFF (Clean Map + Dots)"
        self.set_toast(f"Video Overlay: {status}")
        print(f"📹 [Projector] Floor Video Overlay: {status}")

    def toggle_analytics(self):
        """Toggles Window 4 (Crowd Density & Risk Analytics copy of Window 2) ON/OFF."""
        self.show_analytics = not self.show_analytics
        status = "ON" if self.show_analytics else "OFF"
        self.set_toast(f"Window 4 Analytics: {status}")
        print(f"📊 [Projector] Window 4 Crowd Analytics: {status}")
        if not self.headless:
            try:
                if self.show_analytics:
                    cv2.namedWindow(self.win_floor_analytics, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(self.win_floor_analytics, self.disp_floor_w, self.disp_floor_h)
                    cv2.moveWindow(self.win_floor_analytics, 730, 760)
                else:
                    cv2.destroyWindow(self.win_floor_analytics)
            except Exception:
                pass

    def toggle_win3_grid(self):
        """Toggles Window 3 between multi-camera grid mosaic and single focused camera view."""
        if not self.multi_cam_mode:
            return
        self.win3_grid_mode = not self.win3_grid_mode
        mode_lbl = "Grid Mosaic" if self.win3_grid_mode else f"Single Focus [{self.active_stream.name}]"
        self.set_toast(f"Window 3: {mode_lbl}")
        print(f"🔲 [Projector] Window 3 Layout: {mode_lbl}")

    def focus_stream(self, idx: int):
        """Sets the focused camera stream in multi-camera mode without interrupting playback."""
        if not (0 <= idx < len(self.streams)):
            return
        self.active_stream_idx = idx
        self.set_toast(f"Focused Cam [{self.active_stream.name}] ('c' Calibrate)")
        if not self.headless:
            try:
                cv2.setWindowTitle(self.win_cam_video, self._build_win3_title())
            except Exception:
                pass

    def _discover_series(self) -> List[Path]:
        """Scans folder or dataset for all camera targets using universal resolution."""
        try:
            targets, _ = resolve_universal_targets(str(self.source_dir))
            return [t.path for t in targets]
        except Exception:
            return [self.source_dir]

    def _find_active_series_idx(self) -> int:
        for i, s in enumerate(self.series_list):
            if s.resolve() == self.source_dir.resolve():
                return i
        return 0

    def _update_stream_disp_homography(self, stream: CameraStream):
        """Computes display-scale homography H_disp mapping a stream's camera frame to the 680x680 floor canvas."""
        proj = stream.projector
        if proj.is_calibrated and proj.dst_points and proj.camera_shape:
            calib_fw = float(proj.floor_shape[1]) if proj.floor_shape else float(self.floor_w)
            calib_fh = float(proj.floor_shape[0]) if proj.floor_shape else float(self.floor_h)
            sx = float(self.disp_floor_w) / max(calib_fw, 1.0)
            sy = float(self.disp_floor_h) / max(calib_fh, 1.0)

            cam_corners = np.array([
                [0.0, 0.0],
                [float(proj.camera_shape[1]), 0.0],
                [float(proj.camera_shape[1]), float(proj.camera_shape[0])],
                [0.0, float(proj.camera_shape[0])]
            ], dtype=np.float32)
            disp_corners = np.array([
                [p[0] * sx, p[1] * sy] for p in proj.dst_points
            ], dtype=np.float32)
            stream.H_disp, _ = cv2.findHomography(cam_corners, disp_corners)
            stream.disp_quad = disp_corners.astype(np.int32)
        else:
            stream.H_disp = None
            stream.disp_quad = None

    def _update_disp_homography(self):
        """Updates display-scale homography for all active streams (and active_stream)."""
        for stream in self.streams:
            self._update_stream_disp_homography(stream)

    def switch_camera_series(self, direction: int):
        """Cycles focus in multi-camera mode, or switches camera series in single-camera mode."""
        if self.multi_cam_mode:
            next_idx = (self.active_stream_idx + direction) % len(self.streams)
            self.focus_stream(next_idx)
            print(f"\n🔄 [Projector] Focused Camera Feed: [{self.active_stream.name}] ({next_idx + 1}/{len(self.streams)})")
            return

        if len(self.series_list) <= 1:
            print("[Projector] Only 1 camera series available.")
            return

        self.active_series_idx = (self.active_series_idx + direction) % len(self.series_list)
        next_dir = self.series_list[self.active_series_idx]
        self.streams[0] = self._create_camera_stream(next_dir, custom_calib=None)
        self._analytics_smoother.reset()

        if not self.headless:
            cv2.setWindowTitle(self.win_cam_video, self._build_win3_title())

        print(f"\n🔄 [Projector] Switched to Camera Feed: [{self.source_dir.name}] ({len(self.image_files)} frames)")

    def reload_stream_calibration(self, stream_idx: Optional[int] = None) -> bool:
        """Reloads calibration from disk for the target stream (defaults to active stream)."""
        idx = self.active_stream_idx if stream_idx is None else stream_idx
        if not (0 <= idx < len(self.streams)):
            return False
        stream = self.streams[idx]
        if not stream.calib_path.is_file():
            return False
        stream.projector = PlanarProjector.load_calibration(stream.calib_path)
        stream.is_calibrated_file = True
        self._update_stream_disp_homography(stream)
        return True

    def calibrate_active_camera(self):
        """Pauses stream and launches interactive Calibration GUI for the focused camera stream."""
        stream = self.active_stream
        print(f"\n🛠️ [Projector] Launching Interactive Calibration for [{stream.name}]...")

        gui = CalibrationGUI(
            floor_image=self.win1_floor_orig,
            source_dir=stream.source_dir,
            initial_series_name=stream.name,
            calibration_path=stream.calib_path if stream.is_calibrated_file else None
        )
        gui.run()

        if self.reload_stream_calibration(self.active_stream_idx):
            self.has_unsaved_projection = False
            self.set_toast(f"Updated [{stream.name}] from {stream.calib_path.name}")
            print(f"✅ [Projector] Live projection updated for [{stream.name}] from {stream.calib_path}!")

    def save_active_calibration(self):
        """Saves currently focused projection position to its calibration.json."""
        stream = self.active_stream
        if not stream.projector.is_calibrated:
            return
        stream.projector.save_calibration(stream.calib_path)
        stream.is_calibrated_file = True
        self.has_unsaved_projection = False
        self.set_toast(f"✅ Saved [{stream.name}] to {stream.calib_path.name}")
        print(f"✅ [Projector] Calibration saved to: {stream.calib_path}")

    def set_toast(self, msg: str):
        self.status_toast = msg
        self.toast_time = time.time()

    def _on_floor_mouse_event(self, event, x, y, flags, param):
        """
        Handles interactive mouse events on Floor Plan windows.
        Calibration is strictly locked in application mode (managed via calibrate.py).
        Only UI button interactions (e.g. Theme Toggle Button in Window 2) are processed.
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            if param in ("win2", "win4"):
                bx1, by1, bx2, by2 = self.theme_btn_rect
                if bx1 <= x <= bx2 and by1 <= y <= by2:
                    self.toggle_theme()
                    return

    def _on_cam_mouse_event(self, event, x, y, flags, param):
        """Handles click-to-focus and double-click-to-expand interactions inside the Window 3 camera grid."""
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONDBLCLK):
            return
        for idx, x1, y1, x2, y2 in self.win3_tile_rects:
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.focus_stream(idx)
                if event == cv2.EVENT_LBUTTONDBLCLK and self.multi_cam_mode:
                    self.toggle_win3_grid()
                return

    def _draw_hud_bar(
        self,
        canvas: np.ndarray,
        title: str,
        subtitle: str,
        subtitle_color: Tuple[int, int, int],
        hud_h: int = 44
    ):
        """Renders a translucent dark header bar on a display canvas."""
        w = canvas.shape[1]
        hud_bar = canvas[:hud_h, :].copy()
        cv2.rectangle(hud_bar, (0, 0), (w, hud_h), (14, 14, 18), -1)
        canvas[:hud_h, :] = cv2.addWeighted(canvas[:hud_h, :], 0.16, hud_bar, 0.84, 0)
        cv2.putText(canvas, title, (14, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, subtitle, (14, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.41, subtitle_color, 1, cv2.LINE_AA)

    def _draw_fov_overlay(
        self,
        canvas: np.ndarray,
        stream: CameraStream,
        draw_arrow: bool = True,
        draw_tint: bool = False,
        is_focused: bool = False,
        show_label: bool = False
    ):
        """Draws a stream's calibrated FOV boundary polygon, optional sightline arrow, and optional tag."""
        if stream.disp_quad is None:
            return
        try:
            quad_pts = stream.disp_quad.reshape(-1, 1, 2)
            if draw_tint:
                fov_overlay = canvas.copy()
                tint_col = (255, 240, 60) if is_focused else (255, 210, 0)
                cv2.fillConvexPoly(fov_overlay, quad_pts, tint_col)
                cv2.addWeighted(fov_overlay, 0.08, canvas, 0.92, 0, canvas)

            border_col = (0, 255, 255) if (is_focused and show_label) else (0, 220, 255)
            cv2.polylines(canvas, [quad_pts], isClosed=True, color=(0, 0, 0), thickness=4, lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [quad_pts], isClosed=True, color=border_col, thickness=2, lineType=cv2.LINE_AA)

            if draw_arrow:
                m_bottom = (stream.disp_quad[2] + stream.disp_quad[3]) / 2.0
                m_top = (stream.disp_quad[0] + stream.disp_quad[1]) / 2.0
                p_from = (int(m_bottom[0]), int(m_bottom[1]))
                p_to = (int(m_top[0]), int(m_top[1]))
                cv2.arrowedLine(canvas, p_from, p_to, (0, 0, 0), 4, line_type=cv2.LINE_AA, tipLength=0.18)
                cv2.arrowedLine(canvas, p_from, p_to, (0, 255, 120), 2, line_type=cv2.LINE_AA, tipLength=0.18)

            if show_label:
                center = np.mean(stream.disp_quad, axis=0)
                lx, ly = int(center[0]) - 20, int(center[1])
                cv2.putText(canvas, f"[{stream.name}]", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(canvas, f"[{stream.name}]", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, border_col, 1, cv2.LINE_AA)
        except Exception:
            pass

    def _project_and_draw_stream_dots(
        self,
        canvas: np.ndarray,
        stream: CameraStream,
        detections: Sequence[PersonDetection]
    ) -> int:
        """Projects detections from one CameraStream onto the floor canvas with uniform styling."""
        if not detections or not stream.projector.is_calibrated:
            return 0

        proj = stream.projector
        calib_fw = float(proj.floor_shape[1]) if proj.floor_shape else float(self.floor_w)
        calib_fh = float(proj.floor_shape[0]) if proj.floor_shape else float(self.floor_h)
        sx = float(self.disp_floor_w) / max(calib_fw, 1.0)
        sy = float(self.disp_floor_h) / max(calib_fh, 1.0)

        feet_points = [det.feet_point for det in detections]
        mapped = proj.project_points(feet_points)
        count = 0
        for (Xf, Yf) in mapped:
            dx = int(Xf * sx)
            dy = int(Yf * sy)
            if 0 <= dx < self.disp_floor_w and 0 <= dy < self.disp_floor_h:
                draw_uniform_person_dot(canvas, dx, dy)
                count += 1
        return count

    def render_floor_no_projection(
        self,
        frame_idx: int,
        detections: Optional[List[PersonDetection]] = None,
        streams_data: Optional[Sequence[Tuple[CameraStream, Optional[np.ndarray], List[PersonDetection], int]]] = None
    ) -> np.ndarray:
        """
        WINDOW 1: 2D Floor Plan WITHOUT camera projection.
        Supports single-stream calls as well as simultaneous multi-camera FOV & dot overlays.
        Does NOT change when Window 2 theme is toggled.
        """
        canvas = self.win1_floor_disp.copy()

        if streams_data is not None:
            entries = [(st, dets) for st, _, dets, _ in streams_data]
        elif detections is not None:
            entries = [(self.active_stream, detections)]
        else:
            entries = [(st, st.last_detections) for st in self.streams]

        is_multi = len(entries) > 1

        if self.show_overlay:
            for st, _ in entries:
                self._draw_fov_overlay(
                    canvas, st, draw_arrow=True, draw_tint=True,
                    is_focused=(st is self.active_stream), show_label=is_multi
                )

        if self.win1_show_dots:
            for st, dets in entries:
                self._project_and_draw_stream_dots(canvas, st, dets)

        if self.show_hud:
            dots_status = "ON" if self.win1_show_dots else "OFF"
            overlay_status = "ON" if self.show_overlay else "Clear"
            if is_multi:
                title = f"1. FLOOR PLAN (NO PROJECTION) | {len(entries)} CAMERAS"
                sub = f"Focus: [{self.active_stream.name}] (F:{frame_idx:03d}) | Dots: {dots_status} ('d') | Overlay: {overlay_status} ('o')"
            else:
                title = f"1. FLOOR PLAN (NO PROJECTION) | [{self.source_dir.name}]"
                sub = f"Frame: {frame_idx:03d} | Dots: {dots_status} ('d') | Overlay: {overlay_status} ('o') | 'c': Calibrate"
            self._draw_hud_bar(canvas, title, sub, (0, 220, 255))

        if self.status_toast and (time.time() - self.toast_time < 2.5):
            cv2.putText(canvas, self.status_toast, (16, self.disp_floor_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 1, cv2.LINE_AA)

        return canvas

    def _normalize_floor_entries(
        self,
        frame_bgr: Optional[np.ndarray],
        detections: Optional[List[PersonDetection]],
        frame_idx: int,
        streams_data: Optional[Sequence[Tuple[CameraStream, Optional[np.ndarray], List[PersonDetection], int]]],
    ) -> List[Tuple[CameraStream, Optional[np.ndarray], List[PersonDetection], int]]:
        if streams_data is not None:
            return list(streams_data)
        if frame_bgr is not None or detections is not None:
            return [(self.active_stream, frame_bgr, detections or [], frame_idx)]
        return [(st, st.last_frame, st.last_detections, st.last_frame_idx) for st in self.streams]

    def _render_themed_floor_base(
        self,
        entries: Sequence[Tuple[CameraStream, Optional[np.ndarray], List[PersonDetection], int]],
    ) -> np.ndarray:
        """Builds themed Window 2/4 base canvas with optional warped camera video and FOV outlines."""
        canvas = self.floor_img_disp.copy()
        is_multi = len(entries) > 1

        if self.show_video:
            if len(entries) == 1:
                st, cam_f, _, _ = entries[0]
                if cam_f is not None and st.H_disp is not None and st.disp_quad is not None:
                    try:
                        warped_cam = cv2.warpPerspective(
                            cam_f, st.H_disp, (self.disp_floor_w, self.disp_floor_h), flags=cv2.INTER_LINEAR
                        )
                        mask = np.zeros((self.disp_floor_h, self.disp_floor_w), dtype=np.uint8)
                        cv2.fillConvexPoly(mask, st.disp_quad.reshape(-1, 1, 2), 255)
                        mask_bool = mask > 0
                        canvas[mask_bool] = cv2.addWeighted(
                            canvas, 1.0 - self.alpha, warped_cam, self.alpha, 0
                        )[mask_bool]
                    except Exception:
                        pass
            else:
                warped_sum = np.zeros((self.disp_floor_h, self.disp_floor_w, 3), dtype=np.float32)
                overlap_cnt = np.zeros((self.disp_floor_h, self.disp_floor_w), dtype=np.float32)
                for st, cam_f, _, _ in entries:
                    if cam_f is None or st.H_disp is None or st.disp_quad is None:
                        continue
                    try:
                        warped_cam = cv2.warpPerspective(
                            cam_f, st.H_disp, (self.disp_floor_w, self.disp_floor_h), flags=cv2.INTER_LINEAR
                        )
                        mask = np.zeros((self.disp_floor_h, self.disp_floor_w), dtype=np.uint8)
                        cv2.fillConvexPoly(mask, st.disp_quad.reshape(-1, 1, 2), 1)
                        m_bool = mask > 0
                        warped_sum[m_bool] += warped_cam[m_bool]
                        overlap_cnt[m_bool] += 1.0
                    except Exception:
                        pass

                union_mask = overlap_cnt > 0
                if np.any(union_mask):
                    avg_warped = np.zeros_like(canvas, dtype=np.uint8)
                    avg_warped[union_mask] = np.clip(
                        warped_sum[union_mask] / overlap_cnt[union_mask, None], 0, 255
                    ).astype(np.uint8)
                    canvas[union_mask] = cv2.addWeighted(
                        canvas, 1.0 - self.alpha, avg_warped, self.alpha, 0
                    )[union_mask]

        if self.show_overlay:
            for st, _, _, _ in entries:
                self._draw_fov_overlay(
                    canvas, st, draw_arrow=False, draw_tint=False,
                    is_focused=(st is self.active_stream), show_label=is_multi
                )
        return canvas

    def _draw_theme_toggle_btn(self, canvas: np.ndarray):
        """Draws the interactive [ Light | Dark ] theme toggle pill in the top-right HUD."""
        bx1, by1, bx2, by2 = self.theme_btn_rect
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (40, 40, 40), -1)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (90, 90, 90), 1, cv2.LINE_AA)
        mid_x = (bx1 + bx2) // 2

        if self.theme == "light":
            cv2.rectangle(canvas, (bx1 + 1, by1 + 1), (mid_x, by2 - 1), (230, 230, 230), -1)
            cv2.putText(canvas, "Light", (bx1 + 12, by1 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (15, 15, 15), 1, cv2.LINE_AA)
            cv2.putText(canvas, "Dark", (mid_x + 14, by1 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(canvas, (mid_x, by1 + 1), (bx2 - 1, by2 - 1), (0, 165, 255), -1)
            cv2.putText(canvas, "Light", (bx1 + 12, by1 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1, cv2.LINE_AA)
            cv2.putText(canvas, "Dark", (mid_x + 14, by1 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (15, 15, 15), 1, cv2.LINE_AA)

    def _collect_world_observations_m(
        self,
        entries: Sequence[Tuple[CameraStream, Optional[np.ndarray], List[PersonDetection], int]],
    ) -> List[Tuple[int, float, float]]:
        """Projects detections from all active streams into shared Design 4 world meters."""
        obs: List[Tuple[int, float, float]] = []
        for s_idx, (st, _, cam_dets, _) in enumerate(entries):
            if not cam_dets or not st.projector.is_calibrated:
                continue
            proj = st.projector
            calib_fw = float(proj.floor_shape[1]) if proj.floor_shape else float(self.floor_w)
            calib_fh = float(proj.floor_shape[0]) if proj.floor_shape else float(self.floor_h)
            mapped = proj.project_points([det.feet_point for det in cam_dets])
            for (xf, yf) in mapped:
                xm, ym = floor_px_to_meters(xf, yf, calib_floor_w=calib_fw, calib_floor_h=calib_fh)
                obs.append((s_idx, xm, ym))
        return obs

    def _draw_cluster_overlay(
        self,
        canvas: np.ndarray,
        analytics: CrowdFrameAnalytics,
        cluster_colors: Optional[Dict[int, Tuple[int, int, int]]] = None,
    ):
        """Draws translucent convex-hull / zone rings and compact risk dots (optional stats badges)."""
        placed_badges: List[Tuple[int, int, int, int]] = []
        severity_rank = {"SAFE": 0, "MODERATE": 1, "HIGH": 2, "CRITICAL": 3}
        ordered_clusters = sorted(
            analytics.clusters, key=lambda c: (severity_rank.get(c.risk_level, 0), c.count)
        )

        # 1. Translucent cluster hull / zone overlays underneath dots (higher risk drawn last)
        for cluster in ordered_clusters:
            color = (cluster_colors or {}).get(
                cluster.cluster_id, RISK_COLORS_BGR.get(cluster.risk_level, RISK_COLORS_BGR["SAFE"])
            )
            cx_px, cy_px = meters_to_disp_px(
                cluster.centroid_m[0], cluster.centroid_m[1], self.disp_floor_w, self.disp_floor_h
            )

            pts_disp = np.array(
                [meters_to_disp_px(xm, ym, self.disp_floor_w, self.disp_floor_h) for xm, ym in cluster.points_m],
                dtype=np.int32,
            )
            hull_disp = np.array(
                [meters_to_disp_px(xm, ym, self.disp_floor_w, self.disp_floor_h) for xm, ym in cluster.hull_pts_m],
                dtype=np.float32,
            )

            drew_hull = False
            if len(hull_disp) >= 3:
                hull_area = float(cv2.contourArea(hull_disp))
                if hull_area >= 90.0:
                    center = np.mean(hull_disp, axis=0)
                    vecs = hull_disp - center
                    norms = np.maximum(np.hypot(vecs[:, 0], vecs[:, 1]), 1e-3)
                    expanded = np.round(hull_disp + (vecs / norms[:, None]) * 14.0).astype(np.int32)
                    overlay = canvas.copy()
                    cv2.fillPoly(overlay, [expanded], color)
                    cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
                    cv2.polylines(canvas, [expanded], True, (15, 15, 20), 4, cv2.LINE_AA)
                    cv2.polylines(canvas, [expanded], True, color, 2, cv2.LINE_AA)
                    drew_hull = True

            if not drew_hull:
                rad = int(max(18.0, float(np.max(np.hypot(pts_disp[:, 0] - cx_px, pts_disp[:, 1] - cy_px))) + 14.0))
                overlay = canvas.copy()
                cv2.circle(overlay, (cx_px, cy_px), rad, color, -1, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
                cv2.circle(canvas, (cx_px, cy_px), rad, (15, 15, 20), 3, cv2.LINE_AA)
                cv2.circle(canvas, (cx_px, cy_px), rad, color, 2, cv2.LINE_AA)

        # 2. Render isolated unclustered points calmly + clustered points in their cluster risk tier
        for xm, ym in analytics.noise_points_m:
            dx, dy = meters_to_disp_px(xm, ym, self.disp_floor_w, self.disp_floor_h)
            if 0 <= dx < self.disp_floor_w and 0 <= dy < self.disp_floor_h:
                draw_risk_person_dot(canvas, dx, dy, RISK_COLORS_BGR["SAFE"], radius=4)

        for cluster in ordered_clusters:
            color = (cluster_colors or {}).get(
                cluster.cluster_id, RISK_COLORS_BGR.get(cluster.risk_level, RISK_COLORS_BGR["SAFE"])
            )
            for xm, ym in cluster.points_m:
                dx, dy = meters_to_disp_px(xm, ym, self.disp_floor_w, self.disp_floor_h)
                if 0 <= dx < self.disp_floor_w and 0 <= dy < self.disp_floor_h:
                    draw_risk_person_dot(canvas, dx, dy, color, radius=5)

        if not self.show_cluster_badges:
            return

        # 3. Optional floating stats badges anchored near each cluster without overlap
        for cluster in ordered_clusters:
            color = (cluster_colors or {}).get(
                cluster.cluster_id, RISK_COLORS_BGR.get(cluster.risk_level, RISK_COLORS_BGR["SAFE"])
            )
            cx_px, cy_px = meters_to_disp_px(
                cluster.centroid_m[0], cluster.centroid_m[1], self.disp_floor_w, self.disp_floor_h
            )
            pts_disp = [
                meters_to_disp_px(xm, ym, self.disp_floor_w, self.disp_floor_h) for xm, ym in cluster.points_m
            ]
            top_y = min(p[1] for p in pts_disp) if pts_disp else cy_px

            tag = f" [{cluster.risk_level}]" if cluster.risk_level != "SAFE" else ""
            txt = f"{cluster.count} pax | {cluster.local_density_pm2:.1f} p/m2 | {cluster.mean_nn_dist_m:.2f}m{tag}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.37, 1)
            bw, bh = tw + 10, th + 8
            bx1 = int(np.clip(cx_px - bw // 2, 6, self.disp_floor_w - bw - 6))
            by1 = int(np.clip(top_y - bh - 16, 48, self.disp_floor_h - bh - 28))

            # Stagger vertically if badge collides with an existing cluster badge
            for (px1, py1, px2, py2) in placed_badges:
                if not (bx1 + bw < px1 or bx1 > px2 or by1 + bh < py1 or by1 > py2):
                    alt_y = py2 + 4
                    if alt_y + bh <= self.disp_floor_h - 28:
                        by1 = alt_y
                    else:
                        by1 = max(48, py1 - bh - 4)

            placed_badges.append((bx1, by1, bx1 + bw, by1 + bh))
            cv2.rectangle(canvas, (bx1, by1), (bx1 + bw, by1 + bh), (18, 18, 24), -1)
            cv2.rectangle(canvas, (bx1, by1), (bx1 + bw, by1 + bh), color, 1, cv2.LINE_AA)
            cv2.putText(canvas, txt, (bx1 + 5, by1 + bh - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (240, 240, 245), 1, cv2.LINE_AA)

    def render_floor_projection_with_dots(
        self,
        frame_bgr: Optional[np.ndarray] = None,
        detections: Optional[List[PersonDetection]] = None,
        frame_idx: int = 1,
        streams_data: Optional[Sequence[Tuple[CameraStream, Optional[np.ndarray], List[PersonDetection], int]]] = None
    ) -> np.ndarray:
        """
        WINDOW 2: 2D Floor Plan WITH uniform human location dots across all active folders,
        and OPTIONALLY warped camera video projection blended across all calibrated camera quads.
        """
        entries = self._normalize_floor_entries(frame_bgr, detections, frame_idx, streams_data)
        is_multi = len(entries) > 1
        canvas = self._render_themed_floor_base(entries)

        # Project and render uniform high-contrast person dots across ALL running cameras
        projected_count = 0
        for st, _, cam_dets, _ in entries:
            projected_count += self._project_and_draw_stream_dots(canvas, st, cam_dets)

        # Top HUD Banner with Theme Toggle Button
        if self.show_hud:
            theme_name = "Tactical Dark" if self.theme == "dark" else "Light CAD"
            vid_str = "ON" if self.show_video else "OFF"
            if is_multi:
                title = f"2. PROJECTION + DOTS | MULTI-CAM ({len(entries)} ACTIVE)"
                sub = f"Focus: [{self.active_stream.name}] | Persons: {projected_count} | {theme_name} ('t') | Vid: {vid_str} ('v')"
            else:
                title = f"2. PROJECTION + DOTS | [{entries[0][0].name}]"
                sub = f"Frame: {frame_idx:03d} | Persons: {projected_count} | Theme: {theme_name} ('t') | Video: {vid_str} ('v')"
            self._draw_hud_bar(canvas, title, sub, (0, 255, 120))
            self._draw_theme_toggle_btn(canvas)

        if self.status_toast and (time.time() - self.toast_time < 2.5):
            cv2.putText(canvas, self.status_toast, (16, self.disp_floor_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 1, cv2.LINE_AA)

        return canvas

    def render_floor_analytics(
        self,
        frame_bgr: Optional[np.ndarray] = None,
        detections: Optional[List[PersonDetection]] = None,
        frame_idx: int = 1,
        streams_data: Optional[Sequence[Tuple[CameraStream, Optional[np.ndarray], List[PersonDetection], int]]] = None,
    ) -> np.ndarray:
        """
        WINDOW 4 (Copy of Window 2): Ground-plane multi-camera fusion, meter-space DBSCAN
        clustering, Fruin LoS risk coloring, convex-hull zone overlays, and metrics badges.
        """
        entries = self._normalize_floor_entries(frame_bgr, detections, frame_idx, streams_data)
        is_multi = len(entries) > 1
        canvas = self._render_themed_floor_base(entries)

        observations_m = self._collect_world_observations_m(entries)
        analytics = analyze_crowd_clusters(
            observations_m,
            merge_radius_m=self.cluster_merge_radius_m,
            eps_m=self.cluster_eps_m,
            min_samples=self.cluster_min_samples,
            min_risk_count=self.cluster_min_risk_count,
        )
        cluster_colors = self._analytics_smoother.smooth(analytics)
        self.last_analytics = analytics

        self._draw_cluster_overlay(canvas, analytics, cluster_colors=cluster_colors)

        if self.show_hud:
            hud_risk_colors = {
                "SAFE": (110, 235, 100),
                "MODERATE": (0, 225, 255),
                "HIGH": (40, 165, 255),
                "CRITICAL": (95, 105, 255),
            }
            risk_col = hud_risk_colors.get(analytics.overall_risk, (0, 255, 120))
            cam_tag = f"MULTI-CAM ({len(entries)})" if is_multi else f"[{entries[0][0].name}]"
            title = f"4. CROWD ANALYTICS (WIN2 COPY) | {cam_tag}"
            dedup_note = f" (-{analytics.dedup_merged_count} dup)" if analytics.dedup_merged_count > 0 else ""
            sub = (
                f"Fused: {analytics.fused_count}{dedup_note} | Clusters: {len(analytics.clusters)} | "
                f"Risk: {analytics.overall_risk} | Peak: {analytics.peak_density_pm2:.2f} p/m2"
            )
            self._draw_hud_bar(canvas, title, sub, risk_col)
            self._draw_theme_toggle_btn(canvas)

            # Bottom compact Fruin Level-of-Service legend
            ly = self.disp_floor_h - 24
            cv2.rectangle(canvas, (8, ly), (402, self.disp_floor_h - 4), (18, 18, 22), -1)
            cv2.rectangle(canvas, (8, ly), (402, self.disp_floor_h - 4), (65, 65, 80), 1, cv2.LINE_AA)
            legend_items = [
                ("SAFE <1.0", RISK_COLORS_BGR["SAFE"], 18),
                ("MOD >=1.0", RISK_COLORS_BGR["MODERATE"], 110),
                ("HIGH >=2.5", RISK_COLORS_BGR["HIGH"], 204),
                ("CRIT >=4.0", RISK_COLORS_BGR["CRITICAL"], 302),
            ]
            for label, col, lx in legend_items:
                cv2.circle(canvas, (lx, ly + 10), 4, col, -1, cv2.LINE_AA)
                cv2.putText(canvas, label, (lx + 8, ly + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (230, 230, 235), 1, cv2.LINE_AA)

        return canvas

    def _annotate_camera_frame(self, frame: np.ndarray, detections: Sequence[PersonDetection]) -> np.ndarray:
        """Draws person bounding boxes and ground-contact points onto a camera frame."""
        canvas = frame.copy()
        for det in detections:
            rx, ry, rw, rh = [int(v) for v in det.bbox]
            fx, fy = int(det.feet_point[0]), int(det.feet_point[1])
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (255, 190, 0), 2, cv2.LINE_AA)
            cv2.circle(canvas, (fx, fy), 5, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, (fx, fy), 7, (0, 0, 0), 1, cv2.LINE_AA)
        return canvas

    def render_camera_video(
        self,
        frame: np.ndarray,
        detections: List[PersonDetection],
        frame_idx: int,
        fps: float
    ) -> np.ndarray:
        """
        WINDOW 3 (Single Camera View): Camera video stream with bounding boxes and feet points.
        """
        canvas = self._annotate_camera_frame(frame, detections)
        hud_suffix = " | [g] Grid | [1-9/n/p] Focus" if self.multi_cam_mode else " | [n/p] Cam"
        title = f"3. CAMERA VIDEO: [{self.source_dir.name}]  |  Frame: {frame_idx:03d}/{len(self.image_files):03d}"
        stats = f"Persons: {len(detections)}  |  Target: {self.target_fps:.0f} FPS (Actual: {fps:.1f})  |  [c] Calibrate{hud_suffix}"
        self._draw_hud_bar(canvas, title, stats, (0, 255, 200), hud_h=45)
        return canvas

    @staticmethod
    def _compute_grid_layout(num_streams: int) -> Tuple[int, int, int, int, int, int, int]:
        """Returns (cols, rows, tile_w, tile_h, hud_h, total_w, total_h) for Window 3 mosaic."""
        cols = max(1, math.ceil(math.sqrt(num_streams)))
        rows = max(1, math.ceil(num_streams / cols))
        hud_h = 42
        max_total_w = 1120 if cols >= 3 else 920
        tile_w = max_total_w // cols
        tile_h = int(tile_w * 9 / 16)
        total_w = cols * tile_w
        total_h = hud_h + rows * tile_h
        return cols, rows, tile_w, tile_h, hud_h, total_w, total_h

    def render_camera_grid(
        self,
        streams_data: Sequence[Tuple[CameraStream, Optional[np.ndarray], List[PersonDetection], int]],
        fps: float
    ) -> np.ndarray:
        """
        WINDOW 3: Renders either all N active camera feeds in a clickable tiled mosaic grid,
        or the single focused feed when toggled via 'g' (or when N == 1).
        """
        if len(streams_data) == 1 or not self.win3_grid_mode:
            self.win3_tile_rects = []
            st, cam_f, cam_d, fidx = streams_data[self.active_stream_idx]
            if cam_f is None:
                cam_f = np.zeros((480, 720, 3), dtype=np.uint8)
            return self.render_camera_video(cam_f, cam_d, fidx, fps)

        cols, rows, tile_w, tile_h, hud_h, total_w, total_h = self._compute_grid_layout(len(streams_data))
        canvas = np.full((total_h, total_w, 3), 24, dtype=np.uint8)
        self.win3_tile_rects = []

        title = f"3. MULTI-CAMERA GRID ({len(streams_data)} Running) | Focused: [{self.active_stream.name}]"
        sub = f"Rate: {fps:.1f}/{self.target_fps:.0f} FPS | Click tile or '1-9': Focus | 'c': Calibrate Focused | 'g': Expand"
        self._draw_hud_bar(canvas, title, sub, (0, 255, 200), hud_h=hud_h)

        for idx, (st, cam_f, cam_d, fidx) in enumerate(streams_data):
            r = idx // cols
            c = idx % cols
            x1 = c * tile_w
            y1 = hud_h + r * tile_h
            x2 = x1 + tile_w
            y2 = y1 + tile_h
            self.win3_tile_rects.append((idx, x1, y1, x2, y2))

            if cam_f is not None:
                ann = self._annotate_camera_frame(cam_f, cam_d)
                tile_img = cv2.resize(ann, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            else:
                tile_img = np.full((tile_h, tile_w, 3), 35, dtype=np.uint8)

            # Translucent tile header bar
            strip_h = 24
            strip = tile_img[:strip_h, :].copy()
            cv2.rectangle(strip, (0, 0), (tile_w, strip_h), (15, 15, 20), -1)
            tile_img[:strip_h, :] = cv2.addWeighted(tile_img[:strip_h, :], 0.3, strip, 0.7, 0)

            is_focused = (idx == self.active_stream_idx)
            cal_badge = "CAL" if st.is_calibrated_file else "UNCL"
            cal_col = (0, 255, 140) if st.is_calibrated_file else (0, 180, 255)
            label = f"[{idx + 1}] {st.name} | F:{fidx:03d}/{len(st.image_files):03d} | P:{len(cam_d)}"
            cv2.putText(tile_img, label, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(tile_img, cal_badge, (tile_w - 44, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, cal_col, 1, cv2.LINE_AA)

            canvas[y1:y2, x1:x2] = tile_img

            if is_focused:
                cv2.rectangle(canvas, (x1 + 1, y1 + 1), (x2 - 2, y2 - 2), (0, 255, 255), 3, cv2.LINE_AA)
            else:
                cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (55, 55, 65), 1, cv2.LINE_AA)

        # Render clean empty placeholder for unused cells
        for empty_idx in range(len(streams_data), cols * rows):
            r = empty_idx // cols
            c = empty_idx % cols
            x1 = c * tile_w
            y1 = hud_h + r * tile_h
            x2 = x1 + tile_w
            y2 = y1 + tile_h
            cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (45, 45, 52), 1)
            cv2.putText(canvas, "NO SIGNAL", (x1 + tile_w // 2 - 42, y1 + tile_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 90, 105), 1, cv2.LINE_AA)

        return canvas

    def _step_streams(self) -> List[Tuple[CameraStream, Optional[np.ndarray], List[PersonDetection], int]]:
        """Reads the next frame and runs detection independently for every active CameraStream."""
        streams_data = []
        for st in self.streams:
            total = len(st.image_files)
            frame_idx = st.frame_ptr + 1
            frame_bgr = cv2.imread(st.image_files[st.frame_ptr])
            if frame_bgr is None:
                frame_bgr = st.last_frame
            if frame_bgr is not None:
                detections = st.detector.get_detections(frame_idx, frame_bgr)
                st.last_frame = frame_bgr
                st.last_detections = detections
                st.last_frame_idx = frame_idx
            else:
                detections = st.last_detections
            st.frame_ptr = (st.frame_ptr + 1) % total
            streams_data.append((st, frame_bgr, detections, frame_idx))
        return streams_data

    def run(self, max_frames: Optional[int] = None):
        """Runs continuous synchronized playback across all active folders and 3 display windows."""
        print("\n" + "=" * 68)
        if self.multi_cam_mode:
            print(f" CrowdSafe Multi-Folder Floor Plan Projector Active ({len(self.streams)} Folders)")
        else:
            print(f" CrowdSafe Triple-Window Projector Active (High-Speed Engine)")
        print("=" * 68)
        for i, st in enumerate(self.streams, start=1):
            cal_state = "Calibrated" if st.is_calibrated_file else "Uncalibrated (Fallback)"
            print(f"   Stream [{i}] : {st.name:<16s} | {len(st.image_files):3d} frames | {cal_state}")
        print(f" 2D Floor Plan Map  : {self.floor_plan_path.name} ({self.floor_w}x{self.floor_h})")
        print(f" Target Stream Rate : {self.target_fps:.1f} FPS (Paced)")
        print(" Windows:")
        print("   Window 1 : 2D Floor Plan (Base CAD + Optional FOV Overlay/Dots)")
        print("   Window 2 : 2D Floor Plan + Combined Projection + Uniform Human Dots")
        print("   Window 3 : Camera Video Feed(s) + Detections" + (" (Tiled Grid)" if self.multi_cam_mode else ""))
        print("   Window 4 : Crowd Analytics (Window 2 Copy: DBSCAN Clusters & Fruin Risk)")
        print(" Controls:")
        print("   't'       : Toggle Window 2 & 4 Theme (Light CAD vs Tactical Dark)")
        print("   'v'       : Toggle Window 2 & 4 Video Overlay (Warped Camera Feed ON/OFF)")
        print("   'o'       : Toggle Camera Boundary Outline & Arrow (Clean / Clear view)")
        print("   'a'       : Toggle Window 4 Crowd Density & Risk Analytics")
        print("   'c'       : Calibrate focused camera in Calibration Studio")
        if self.multi_cam_mode:
            print("   Click/'1-9': Focus a camera tile in Window 3")
            print("   'g'       : Toggle Window 3 Grid Mosaic vs Single Focused View")
            print("   'n' / 'p' : Cycle focused camera (all folders keep running)")
        else:
            print("   'n' / 'p' : Switch to Next / Previous camera feed")
        print("   'd'       : Toggle Human Dots on Window 1")
        print("   '+' / '-' : Increase / Decrease camera projection opacity (when Video is ON)")
        print("   'z'       : Toggle HUD banner on 2D floor plan")
        print("   'Space'   : Pause / Resume playback")
        print("   'q' / Esc : Exit all windows")
        print("=" * 68 + "\n")

        target_interval = 1.0 / self.target_fps
        next_frame_time = time.perf_counter()
        last_frame_perf = time.perf_counter()
        processed_count = 0
        callbacks_registered = False

        try:
            while True:
                streams_data = self._step_streams()
                _, _, active_dets, active_fidx = streams_data[self.active_stream_idx]

                now_perf = time.perf_counter()
                fps_actual = round(1.0 / max(now_perf - last_frame_perf, 0.001), 1)
                last_frame_perf = now_perf

                floor_no_proj_canvas = self.render_floor_no_projection(active_fidx, streams_data=streams_data)
                floor_dots_canvas = self.render_floor_projection_with_dots(frame_idx=active_fidx, streams_data=streams_data)
                cam_window_canvas = self.render_camera_grid(streams_data, fps_actual)
                floor_analytics_canvas = (
                    self.render_floor_analytics(frame_idx=active_fidx, streams_data=streams_data)
                    if self.show_analytics
                    else None
                )

                if not self.headless:
                    try:
                        cv2.imshow(self.win_floor_proj, floor_no_proj_canvas)
                        cv2.imshow(self.win_floor_dots, floor_dots_canvas)
                        cv2.imshow(self.win_cam_video, cam_window_canvas)
                        if self.show_analytics and floor_analytics_canvas is not None:
                            cv2.imshow(self.win_floor_analytics, floor_analytics_canvas)
                    except cv2.error:
                        print("\n[Projector] Window closed by operator.")
                        break

                    if not callbacks_registered:
                        cv2.waitKey(1)
                        try:
                            cv2.setMouseCallback(self.win_floor_proj, self._on_floor_mouse_event, "win1")
                            cv2.setMouseCallback(self.win_floor_dots, self._on_floor_mouse_event, "win2")
                            cv2.setMouseCallback(self.win_cam_video, self._on_cam_mouse_event, "win3")
                            if self.show_analytics:
                                cv2.setMouseCallback(self.win_floor_analytics, self._on_floor_mouse_event, "win4")
                            callbacks_registered = True
                        except Exception:
                            pass

                    next_frame_time += target_interval
                    remaining = next_frame_time - time.perf_counter()
                    wait_ms = max(int(remaining * 1000), 1) if remaining > 0.001 else 1
                    key = cv2.waitKey(wait_ms) & 0xFF

                    if remaining < -2.0 * target_interval:
                        next_frame_time = time.perf_counter()

                    if key in [ord('q'), 27]:
                        print("\n[Projector] User requested shutdown.")
                        break
                    elif key == ord(' '):
                        self.is_paused = not self.is_paused
                        print(f"[Projector] {'PAUSED' if self.is_paused else 'RESUMED'}")
                        while self.is_paused:
                            pk = cv2.waitKey(100) & 0xFF
                            if pk == ord(' '):
                                self.is_paused = False
                            elif pk in [ord('q'), 27]:
                                return
                        next_frame_time = time.perf_counter()
                    elif key == ord('c'):
                        self.calibrate_active_camera()
                        if not self.headless:
                            self._init_gui_windows()
                            callbacks_registered = False
                        next_frame_time = time.perf_counter()
                    elif key == ord('d'):
                        self.win1_show_dots = not self.win1_show_dots
                        self.set_toast(f"Window 1 Dots: {'ON' if self.win1_show_dots else 'OFF'}")
                    elif key == ord('t'):
                        self.toggle_theme()
                    elif key == ord('v'):
                        self.toggle_video_overlay()
                    elif key == ord('o'):
                        self.toggle_overlay()
                    elif key == ord('a'):
                        self.toggle_analytics()
                        if self.show_analytics and not self.headless:
                            callbacks_registered = False
                    elif key == ord('g'):
                        self.toggle_win3_grid()
                    elif key == ord('s'):
                        self.save_active_calibration()
                    elif ord('1') <= key <= ord('9'):
                        self.focus_stream(key - ord('1'))
                    elif key in [ord('n'), ord(']')]:
                        self.switch_camera_series(1)
                        if not self.multi_cam_mode:
                            self.streams[0].frame_ptr = 0
                        continue
                    elif key in [ord('p'), ord('[')]:
                        self.switch_camera_series(-1)
                        if not self.multi_cam_mode:
                            self.streams[0].frame_ptr = 0
                        continue
                    elif key in [ord('+'), ord('=')]:
                        self.alpha = min(0.95, self.alpha + 0.05)
                        print(f"[Projector] Projection Alpha: {self.alpha:.2f}")
                    elif key in [ord('-'), ord('_')]:
                        self.alpha = max(0.05, self.alpha - 0.05)
                        print(f"[Projector] Projection Alpha: {self.alpha:.2f}")
                    elif key == ord('z'):
                        self.show_hud = not self.show_hud
                        print(f"[Projector] Floor HUD: {'ON' if self.show_hud else 'OFF'}")
                else:
                    next_frame_time += target_interval
                    sleep_time = next_frame_time - time.perf_counter()
                    if sleep_time > 0:
                        time.sleep(sleep_time)

                processed_count += 1
                if processed_count % 30 == 0 or processed_count == 1:
                    total_persons = sum(len(d) for _, _, d, _ in streams_data)
                    if self.multi_cam_mode:
                        print(f"[MULTI-CAM ({len(streams_data)})] Focus: [{self.active_stream.name} F:{active_fidx:03d}] | Total Persons: {total_persons:2d} | Rate: {fps_actual:4.1f} FPS")
                    else:
                        print(f"[{self.source_dir.name}] Frame [{active_fidx:03d}/{len(self.image_files):03d}] | Persons: {len(active_dets):2d} | Rate: {fps_actual:4.1f} FPS (Target: {self.target_fps:.0f})")

                if max_frames and processed_count >= max_frames:
                    print(f"\n[Projector] Completed max frames ({max_frames}).")
                    break

        except KeyboardInterrupt:
            print("\n[Projector] Interrupted by operator.")

        finally:
            if not self.headless:
                cv2.destroyAllWindows()


def main():
    args = parse_args()

    if args.list:
        from calibrate import list_available_series
        list_available_series()
        return

    resolved_sources = resolve_multi_targets(series_args=args.series, source_args=args.sources)
    floor_plan = Path(args.floor_plan) if args.floor_plan else None
    calib = Path(args.calibration) if args.calibration else None

    app = ProjectorApp(
        source_dirs=resolved_sources,
        floor_plan_path=floor_plan,
        calibration_path=calib,
        target_fps=args.fps,
        alpha=args.alpha,
        mode=args.mode,
        headless=args.headless,
        theme=args.theme,
        overlay=args.overlay,
        show_video=args.show_video,
        show_analytics=not args.no_analytics,
        show_cluster_badges=args.show_badges,
        cluster_eps_m=args.eps_m,
        cluster_min_samples=args.min_samples,
        cluster_merge_radius_m=args.merge_radius_m,
        cluster_min_risk_count=args.min_risk_count,
    )
    app.run(max_frames=args.max_frames)


if __name__ == "__main__":
    main()
