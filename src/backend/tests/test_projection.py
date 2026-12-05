"""
Unit Tests for Camera-to-Floor-Plan Projection & Modular Detection Pipeline
"""
import sys
import os
import json
import tempfile
from pathlib import Path
import numpy as np
import pytest

# Ensure mvp/ is on sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
from config import REPO_ROOT
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.projection import PlanarProjector
from core.detection_source import (
    PersonDetection,
    AnnotationDetectionSource,
    ModelDetectionSource
)
from core.density_engine import FastSimModel


def test_homography_projection_accuracy():
    """Verify forward and inverse perspective projective transformation accuracy."""
    # Define known synthetic camera coordinates
    src_pts = [(0.0, 0.0), (1920.0, 0.0), (1920.0, 1080.0), (0.0, 1080.0)]
    # Define mapped floor coordinates (e.g. tilted trapezoid on floor plan)
    dst_pts = [(500.0, 300.0), (1200.0, 350.0), (1500.0, 900.0), (200.0, 850.0)]

    proj = PlanarProjector(camera_shape=(1080, 1920), floor_shape=(1200, 1600))
    ok = proj.compute_from_points(src_pts, dst_pts)
    assert ok is True
    assert proj.is_calibrated is True

    # Test projection of each of the 4 calibration points
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        proj_pt = proj.project_point(sx, sy)
        assert proj_pt is not None
        px, py = proj_pt
        assert pytest.approx(px, abs=1e-3) == dx
        assert pytest.approx(py, abs=1e-3) == dy

    # Test vectorized batch projection
    batch_res = proj.project_points(src_pts)
    assert batch_res.shape == (4, 2)
    for i, (dx, dy) in enumerate(dst_pts):
        assert pytest.approx(batch_res[i][0], abs=1e-3) == dx
        assert pytest.approx(batch_res[i][1], abs=1e-3) == dy


def test_calibration_save_and_load_roundtrip():
    """Verify serialization and deserialization of homography calibration JSON."""
    src_pts = [(10.0, 20.0), (1900.0, 25.0), (1910.0, 1070.0), (15.0, 1060.0)]
    dst_pts = [(100.0, 150.0), (800.0, 160.0), (950.0, 600.0), (50.0, 580.0)]

    proj = PlanarProjector(
        camera_shape=(1080, 1920),
        floor_shape=(2000, 3000),
        metadata={"camera_id": "CAM_40"}
    )
    proj.compute_from_points(src_pts, dst_pts)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        proj.save_calibration(tmp_path)
        assert tmp_path.is_file()

        loaded_proj = PlanarProjector.load_calibration(tmp_path)
        assert loaded_proj.is_calibrated is True
        assert loaded_proj.camera_shape == (1080, 1920)
        assert loaded_proj.floor_shape == (2000, 3000)
        assert loaded_proj.metadata.get("camera_id") == "CAM_40"

        # Verify H matrices match
        np.testing.assert_allclose(proj.H, loaded_proj.H, atol=1e-6)

        # Verify test point projection matches
        p1 = proj.project_point(960.0, 540.0)
        p2 = loaded_proj.project_point(960.0, 540.0)
        assert pytest.approx(p1[0], abs=1e-4) == p2[0]
        assert pytest.approx(p1[1], abs=1e-4) == p2[1]
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_annotation_detection_source_parsing():
    """Verify parsing VIA JSON format and computing ground-contact feet points."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        dir_path = Path(tmp_dir)
        # Create a mock 001.json in VIA format
        sample_data = {
            "001.jpg123": {
                "filename": "001.jpg",
                "regions": [
                    {
                        "shape_attributes": {
                            "name": "rect",
                            "x": 100,
                            "y": 200,
                            "width": 40,
                            "height": 80
                        }
                    },
                    {
                        "shape_attributes": {
                            "name": "point",
                            "cx": 350,
                            "cy": 500
                        }
                    }
                ]
            }
        }
        with open(dir_path / "001.json", "w") as f:
            json.dump(sample_data, f)

        source = AnnotationDetectionSource(dir_path)
        dets = source.get_detections(frame_idx=1)

        assert len(dets) == 2

        # First detection: rect (100, 200, 40, 80)
        d1 = dets[0]
        assert d1.bbox == (100.0, 200.0, 40.0, 80.0)
        # feet point: x + w/2 = 120, y + h = 280
        assert d1.feet_point == (120.0, 280.0)

        # Second detection: point (cx=350, cy=500)
        d2 = dets[1]
        assert d2.feet_point == (350.0, 500.0)


def test_dataset_40_live_annotation_read():
    """Verify live read of actual DataSet/40 if present in workspace."""
    dataset_40 = REPO_ROOT / "DataSet" / "40"
    if dataset_40.is_dir():
        source = AnnotationDetectionSource(dataset_40)
        dets = source.get_detections(frame_idx=1)
        assert len(dets) > 0
        for d in dets:
            assert len(d.bbox) == 4
            assert len(d.feet_point) == 2


def test_camera_quad_generation():
    """Verify get_projected_camera_quad returns 4 valid vertices on floor."""
    src_pts = [(0.0, 0.0), (640.0, 0.0), (640.0, 480.0), (0.0, 480.0)]
    dst_pts = [(100.0, 100.0), (500.0, 100.0), (600.0, 400.0), (50.0, 400.0)]

    proj = PlanarProjector(camera_shape=(480, 640), floor_shape=(1000, 1000))
    proj.compute_from_points(src_pts, dst_pts)

    quad = proj.get_projected_camera_quad()
    assert quad is not None
    assert quad.shape == (4, 2)
    # Check bounds
    assert np.all(quad >= 0)


def test_model_detection_source_adapter():
    """Verify ModelDetectionSource wraps density engine smoothly."""
    engine = FastSimModel()
    dummy_frame = np.full((480, 640, 3), 40, dtype=np.uint8)
    dummy_frame[100:140, 100:140] = 230  # bright patch

    source = ModelDetectionSource(density_engine=engine)
    dets = source.get_detections(frame_idx=1, frame_bgr=dummy_frame)
    assert isinstance(dets, list)


def test_display_scale_homography_and_throughput():
    """Verify display-scale homography (H_disp = S @ H) preserves geometry and runs at >= 30 FPS."""
    import time
    import cv2

    src_pts = [(0.0, 0.0), (1920.0, 0.0), (1920.0, 1080.0), (0.0, 1080.0)]
    dst_pts = [(1000.0, 800.0), (3000.0, 800.0), (3800.0, 3500.0), (200.0, 3500.0)]

    orig_floor_w, orig_floor_h = 5336, 5488
    disp_w, disp_h = 680, 680
    scale_x = disp_w / orig_floor_w
    scale_y = disp_h / orig_floor_h

    proj = PlanarProjector(camera_shape=(1080, 1920), floor_shape=(orig_floor_h, orig_floor_w))
    proj.compute_from_points(src_pts, dst_pts)

    S = np.array([
        [scale_x, 0.0, 0.0],
        [0.0, scale_y, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    H_disp = S @ proj.H

    # Test that projecting (sx, sy) through H and then scaling matches projecting through H_disp
    test_cam_pts = np.array([
        [0.0, 0.0],
        [960.0, 540.0],
        [1920.0, 1080.0]
    ], dtype=np.float32).reshape(-1, 1, 2)

    # Via original H then scale
    pts_orig = cv2.perspectiveTransform(test_cam_pts, proj.H).reshape(-1, 2)
    pts_orig_scaled = pts_orig * np.array([scale_x, scale_y])

    # Via H_disp directly
    pts_disp = cv2.perspectiveTransform(test_cam_pts, H_disp).reshape(-1, 2)

    np.testing.assert_allclose(pts_disp, pts_orig_scaled, rtol=1e-5, atol=1e-4)

    # Benchmark display-scale warp throughput (must comfortably exceed 30 FPS, target >= 60 FPS)
    dummy_frame = np.full((1080, 1920, 3), 128, dtype=np.uint8)
    # Warmup
    for _ in range(5):
        _ = cv2.warpPerspective(dummy_frame, H_disp, (disp_w, disp_h))

    iters = 50
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = cv2.warpPerspective(dummy_frame, H_disp, (disp_w, disp_h))
    dt = time.perf_counter() - t0
    fps = iters / dt

    # Must achieve at least 30 FPS
    assert fps >= 30.0, f"Expected warp throughput >= 30 FPS, got {fps:.1f} FPS"


def test_transform_state_to_and_from_pins():
    """Verify TransformState mathematical roundtrip between parametric state and 4 corner pins."""
    from calibrate import TransformState

    w0, h0 = 500.0, 300.0
    floor_w, floor_h = 5000.0, 5000.0

    # Test varying rotations, scales, and keystone flare factors
    for deg in [0.0, 45.0, 90.0, 180.0, 270.0, 315.0]:
        for scale in [0.5, 1.0, 1.8]:
            for keystone in [0.8, 1.0, 1.25]:
                state = TransformState(
                    cx=2500.0,
                    cy=2500.0,
                    rotation_deg=deg,
                    scale=scale,
                    aspect=1.0,
                    keystone=keystone,
                    w0=w0,
                    h0=h0
                )
                pins = state.to_corner_pins(floor_w, floor_h)
                assert len(pins) == 4

                reconstructed = TransformState.from_corner_pins(pins, w0, h0)
                assert pytest.approx(reconstructed.rotation_deg, abs=1e-2) == deg
                assert pytest.approx(reconstructed.scale, abs=1e-2) == scale
                assert pytest.approx(reconstructed.keystone, abs=1e-2) == keystone
                assert pytest.approx(reconstructed.cx, abs=1.0) == 2500.0
                assert pytest.approx(reconstructed.cy, abs=1.0) == 2500.0


def test_ui_button_hit_testing():
    """Verify UIButton bounds check and hit testing for dedicated Window 2."""
    from calibrate import UIButton

    btn = UIButton(rect=(100, 200, 80, 40), text="Test", action="TEST_ACT")
    assert btn.contains(120, 220) is True
    assert btn.contains(100, 200) is True
    assert btn.contains(180, 240) is True
    assert btn.contains(99, 220) is False
    assert btn.contains(181, 220) is False
    assert btn.contains(120, 199) is False
    assert btn.contains(120, 241) is False


def test_canva_figma_studio_hit_testing_and_rendering():
    """Verify Figma/Canva bounding box handle hit testing and dynamic pointer icon rendering."""
    from calibrate import CanvaFigmaCalibrationStudio, DynamicPointerIcon

    floor_dummy = np.full((1200, 1600, 3), 200, dtype=np.uint8)
    studio = CanvaFigmaCalibrationStudio(
        floor_image=floor_dummy,
        source_dir=REPO_ROOT / "DataSet" / "40"
    )

    # 1. Render test
    frame = studio.render()
    assert frame is not None
    assert frame.shape == (studio.disp_h, studio.disp_w, 3)

    geo = studio._get_canvas_geometry()
    handles = studio._compute_screen_handles(geo)

    rot_knob = handles["rot_knob"]
    disp_pins = handles["disp_pins"]
    center = handles["center"]

    # 2. Hit-test rotation lollipop
    hit_type, _, p_type = studio._hit_test(rot_knob[0], rot_knob[1], geo)
    assert hit_type == "ROT_HANDLE"
    assert p_type == "ROTATE"

    # 3. Hit-test corner scale handle (TL corner)
    tl = disp_pins[0]
    hit_type, h_idx, p_type = studio._hit_test(tl[0], tl[1], geo)
    assert hit_type == "CORNER_SCALE"
    assert h_idx == 0
    assert p_type == "RESIZE_DIAG_1"

    # 4. Hit-test body move (at center)
    hit_type, _, p_type = studio._hit_test(center[0], center[1], geo)
    assert hit_type == "BODY"
    assert p_type == "MOVE"

    # 5. Hit-test ribbon button
    btn_rect = studio.ribbon_buttons[0].rect
    hit_type, _, _ = studio._hit_test(btn_rect[0] + 5, btn_rect[1] + 5, geo)
    assert hit_type == "RIBBON_BTN"

    # 6. Test all dynamic pointer types render without exceptions
    test_canvas = np.zeros((200, 200, 3), dtype=np.uint8)
    for p in ["MOVE", "ROTATE", "RESIZE_DIAG_1", "RESIZE_DIAG_2", "DISTORT_PIN", "POINTER"]:
        DynamicPointerIcon.draw(test_canvas, 100, 100, p, tooltip="Test 45°")


def test_universal_target_resolution_and_custom_folders():
    """Verify universal target resolver handles single image files, custom folders, and datasets."""
    from calibrate import resolve_universal_targets, CalibrationTarget

    # 1. Test dataset series string (e.g. '40')
    targets_40, idx_40 = resolve_universal_targets("40")
    assert len(targets_40) >= 1
    assert targets_40[idx_40].name == "40"
    assert targets_40[idx_40].image_path.is_file()

    # 2. Test single image file input
    sample_img = REPO_ROOT / "DataSet" / "40" / "001.jpg"
    if sample_img.is_file():
        targets_file, idx_file = resolve_universal_targets(str(sample_img))
        assert len(targets_file) >= 1
        assert targets_file[idx_file].is_file is True
        assert targets_file[idx_file].name == "001.jpg"
        assert targets_file[idx_file].calib_path.name == "001_calibration.json"

    # 3. Test arbitrary custom directory with temporary images
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_cam = Path(tmp_dir) / "custom_hallway_cam"
        tmp_cam.mkdir()
        # Create a dummy image
        import cv2
        dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_cam / "cam_frame.png"), dummy_img)

        targets_custom, idx_custom = resolve_universal_targets(str(tmp_cam))
        assert len(targets_custom) == 1
        assert targets_custom[idx_custom].name == "custom_hallway_cam"
        assert targets_custom[idx_custom].image_path == (tmp_cam / "cam_frame.png")


def test_floor_plan_theme_assets_and_config():
    """Verify Light CAD and Dark Tactical floor plan assets exist and match architectural scale."""
    from config import FLOOR_PLAN_LIGHT, FLOOR_PLAN_DARK
    import cv2

    assert Path(FLOOR_PLAN_LIGHT).is_file(), f"Light floor plan missing: {FLOOR_PLAN_LIGHT}"
    assert Path(FLOOR_PLAN_DARK).is_file(), f"Dark floor plan missing: {FLOOR_PLAN_DARK}"

    img_light = cv2.imread(str(FLOOR_PLAN_LIGHT))
    img_dark = cv2.imread(str(FLOOR_PLAN_DARK))

    assert img_light is not None, "Failed to decode FLOOR_PLAN_LIGHT"
    assert img_dark is not None, "Failed to decode FLOOR_PLAN_DARK"
    assert img_light.shape == img_dark.shape, f"Theme dimension mismatch: {img_light.shape} vs {img_dark.shape}"
    assert img_light.shape[:2] == (4170, 3912), f"Unexpected dimensions: {img_light.shape}"


def test_projector_dual_canvas_pre_scaling_and_toggle():
    """Verify ProjectorApp pre-scales dual canvases and handles instant runtime theme switching."""
    from projector_app import ProjectorApp
    import cv2

    series_40 = REPO_ROOT / "DataSet" / "40"
    if not series_40.exists():
        pytest.skip("DataSet/40 not present for integration test")

    app = ProjectorApp(source_dir=series_40, headless=True, theme="dark")
    assert app.theme == "dark"
    assert app.floor_dark_disp.shape == (680, 680, 3)
    assert app.floor_light_disp.shape == (680, 680, 3)

    # Active canvas should point to floor_dark_disp
    assert np.array_equal(app.floor_img_disp, app.floor_dark_disp)

    # Verify Window 1 remains unchanged before and after theme toggle
    win1_canvas_before = app.render_floor_no_projection(1)
    win1_base_copy = app.win1_floor_disp.copy()

    # Toggle to Light CAD theme
    app.toggle_theme()
    assert app.theme == "light"
    assert np.array_equal(app.floor_img_disp, app.floor_light_disp)
    # Window 1 must not change when Window 2 theme is toggled
    assert np.array_equal(app.win1_floor_disp, win1_base_copy)

    # Toggle back to Dark Tactical theme
    app.toggle_theme()
    assert app.theme == "dark"
    assert np.array_equal(app.floor_img_disp, app.floor_dark_disp)
    assert np.array_equal(app.win1_floor_disp, win1_base_copy)

    # Simulate mouse click on the theme button in HUD from Window 1 -> Should NOT toggle
    bx1, by1, bx2, by2 = app.theme_btn_rect
    click_x = (bx1 + bx2) // 2
    click_y = (by1 + by2) // 2
    app._on_floor_mouse_event(cv2.EVENT_LBUTTONDOWN, click_x, click_y, 0, "win1")
    assert app.theme == "dark"

    # Simulate mouse click on the theme button in HUD from Window 2 -> Should toggle to light
    app._on_floor_mouse_event(cv2.EVENT_LBUTTONDOWN, click_x, click_y, 0, "win2")
    assert app.theme == "light"

    # Render Window 2 (Projection + Dots) under Light theme
    frame = cv2.imread(app.image_files[0])
    canvas_light = app.render_floor_projection_with_dots(frame, [], 1)
    assert canvas_light.shape == (680, 680, 3)

    # Switch to Dark and render again
    app.toggle_theme()
    canvas_dark = app.render_floor_projection_with_dots(frame, [], 1)
    assert canvas_dark.shape == (680, 680, 3)


def test_projector_gui_window_initialization():
    """Verify ProjectorApp GUI window names and attributes are properly initialized."""
    from projector_app import ProjectorApp
    import cv2

    series_40 = REPO_ROOT / "DataSet" / "40"
    if not series_40.exists():
        pytest.skip("DataSet/40 not present for integration test")

    app = ProjectorApp(source_dir=series_40, headless=False, theme="dark")
    assert app.headless is False
    assert hasattr(app, "win_floor_proj")
    assert hasattr(app, "win_floor_dots")
    assert hasattr(app, "win_cam_video")
    cv2.destroyAllWindows()


def test_projector_boundary_overlay_toggle_and_clear():
    """Verify camera boundary outline and sightline arrow overlay is clear by default and toggleable."""
    from projector_app import ProjectorApp

    series_40 = REPO_ROOT / "DataSet" / "40"
    if not series_40.exists():
        pytest.skip("DataSet/40 not present for integration test")

    app = ProjectorApp(source_dir=series_40, headless=True)
    # Default is clean / clear screen without outline and arrow
    assert app.show_overlay is False

    # Render clean floor view (without outline/arrow)
    canvas_clear = app.render_floor_no_projection(1)

    # Toggle overlay ON
    app.toggle_overlay()
    assert app.show_overlay is True

    # Render with overlay ON
    canvas_with_overlay = app.render_floor_no_projection(1)

    # The canvas with overlay must differ from the clear canvas
    assert not np.array_equal(canvas_clear, canvas_with_overlay)

    # Toggle back to Clear / OFF
    app.toggle_overlay()
    assert app.show_overlay is False
    # Clear temporary toast text so floor map pixels match identically
    app.status_toast = ""
    canvas_clear_again = app.render_floor_no_projection(1)
    assert np.array_equal(canvas_clear, canvas_clear_again)


def test_projector_locked_calibration_no_drag():
    """Verify application mode strictly locks calibration coordinates against mouse drag events."""
    from projector_app import ProjectorApp
    import cv2

    series_40 = REPO_ROOT / "DataSet" / "40"
    if not series_40.exists():
        pytest.skip("DataSet/40 not present for integration test")

    app = ProjectorApp(source_dir=series_40, headless=True)
    initial_dst_pts = [tuple(p) for p in app.projector.dst_points]
    initial_H = app.H_disp.copy()

    # Simulate mouse drag attempt across floor window
    app._on_floor_mouse_event(cv2.EVENT_LBUTTONDOWN, 200, 200, 0, "win2")
    app._on_floor_mouse_event(cv2.EVENT_MOUSEMOVE, 450, 450, 0, "win2")
    app._on_floor_mouse_event(cv2.EVENT_LBUTTONUP, 450, 450, 0, "win2")

    # Calibration points and homography must remain strictly identical
    assert [tuple(p) for p in app.projector.dst_points] == initial_dst_pts
    assert np.array_equal(app.H_disp, initial_H)


def test_projector_show_video_cli_and_toggle():
    """Verify transparent video projection on Window 2 is OFF by default and toggleable via --show-video / 'v'."""
    from projector_app import ProjectorApp
    import cv2

    series_40 = REPO_ROOT / "DataSet" / "40"
    if not series_40.exists():
        pytest.skip("DataSet/40 not present for integration test")

    frame = cv2.imread(str(series_40 / "001.jpg"))

    # 1. Default: show_video is False
    app_default = ProjectorApp(source_dir=series_40, headless=True)
    assert app_default.show_video is False

    # Render clean floor view (dots only, no warped video)
    canvas_clean = app_default.render_floor_projection_with_dots(frame, [], 1)

    # 2. Toggle video overlay ON via 'v'
    app_default.toggle_video_overlay()
    assert app_default.show_video is True
    canvas_with_video = app_default.render_floor_projection_with_dots(frame, [], 1)

    # Canvas with warped video must differ from clean floor canvas
    assert not np.array_equal(canvas_clean, canvas_with_video)

    # 3. Explicit CLI flag: show_video=True
    app_video_cli = ProjectorApp(source_dir=series_40, headless=True, show_video=True)
    assert app_video_cli.show_video is True


def _make_synthetic_camera_folder(
    root: Path,
    name: str,
    cam_size: tuple,
    floor_dst_pts: list,
    bgr_color: tuple,
    person_boxes: list,
    num_frames: int = 1
) -> Path:
    """Helper creating a synthetic calibrated camera folder with frames and VIA annotations."""
    import cv2

    cam_dir = root / name
    cam_dir.mkdir(parents=True, exist_ok=True)
    cam_h, cam_w = cam_size

    proj = PlanarProjector(
        camera_shape=(cam_h, cam_w),
        floor_shape=(1000, 1000),
        metadata={"series_name": name}
    )
    src_pts = [(0.0, 0.0), (float(cam_w), 0.0), (float(cam_w), float(cam_h)), (0.0, float(cam_h))]
    assert proj.compute_from_points(src_pts, floor_dst_pts)
    proj.save_calibration(cam_dir / "calibration.json")

    for i in range(1, num_frames + 1):
        img = np.full((cam_h, cam_w, 3), bgr_color, dtype=np.uint8)
        cv2.imwrite(str(cam_dir / f"{i:03d}.png"), img)
        regions = [
            {
                "shape_attributes": {
                    "name": "rect",
                    "x": bx,
                    "y": by,
                    "width": bw,
                    "height": bh,
                }
            }
            for (bx, by, bw, bh) in person_boxes
        ]
        ann = {f"{i:03d}.png": {"filename": f"{i:03d}.png", "regions": regions}}
        with open(cam_dir / f"{i:03d}.json", "w", encoding="utf-8") as f:
            json.dump(ann, f)

    return cam_dir


def test_multi_source_cli_parsing_and_resolution():
    """Verify multi-folder CLI arguments parse cleanly in both calibrate.py and projector_app.py."""
    from unittest.mock import patch
    import calibrate
    import projector_app

    # 1. Token splitting (space + comma + deduplication)
    assert calibrate.split_multi_arg_tokens(["40", "70,73", "79", "70"]) == ["40", "70", "73", "79", "70"]
    paths = calibrate.resolve_multi_targets(series_args=["40,70", "73", "79", "40"])
    names = [p.name for p in paths]
    assert names == ["40", "70", "73", "79"]

    # 2. ProjectorApp CLI parser supports --series 40 70 73 79 and --sources dir1 dir2 ...
    with patch.object(sys, "argv", ["projector_app.py", "--series", "40", "70", "73", "79"]):
        args_series = projector_app.parse_args()
        assert args_series.series == ["40", "70", "73", "79"]

    with patch.object(sys, "argv", ["projector_app.py", "--sources", "DataSet/40", "DataSet/70", "DataSet/73", "DataSet/79"]):
        args_sources = projector_app.parse_args()
        assert args_sources.sources == ["DataSet/40", "DataSet/70", "DataSet/73", "DataSet/79"]

    # 3. Calibrate CLI parser supports multiple folders & single-folder backward compatibility
    with patch.object(sys, "argv", ["calibrate.py", "--sources", "40", "70", "73", "79"]):
        cal_args = calibrate.parse_args()
        assert cal_args.sources == ["40", "70", "73", "79"]

    # 4. CanvaFigmaCalibrationStudio accepts explicit multi-folder source_dirs list
    floor_dummy = np.full((1000, 1000, 3), 200, dtype=np.uint8)
    s40 = REPO_ROOT / "DataSet" / "40"
    s70 = REPO_ROOT / "DataSet" / "70"
    s79 = REPO_ROOT / "DataSet" / "79"
    if s40.is_dir() and s70.is_dir() and s79.is_dir():
        studio = calibrate.CanvaFigmaCalibrationStudio(floor_image=floor_dummy, source_dirs=[s40, s70, s79])
        assert [t.name for t in studio.targets] == ["40", "70", "79"]


def test_multi_folder_projector_initialization_and_heterogeneous_calibrations():
    """Verify ProjectorApp loads 4 dataset folders simultaneously with independent calibrations."""
    from projector_app import ProjectorApp

    series_dirs = [REPO_ROOT / "DataSet" / name for name in ["40", "43_44_45", "70", "79"]]
    if not all(p.is_dir() for p in series_dirs):
        pytest.skip("Required calibrated dataset folders not present")

    app = ProjectorApp(source_dirs=series_dirs, headless=True, theme="dark")
    assert app.multi_cam_mode is True
    assert len(app.streams) == 4
    assert [st.name for st in app.streams] == ["40", "43_44_45", "70", "79"]
    for st in app.streams:
        assert st.is_calibrated_file is True
        assert st.H_disp is not None
        assert st.disp_quad is not None and st.disp_quad.shape == (4, 2)


def test_multi_folder_simultaneous_dot_and_video_projection():
    """Verify 4 calibrated folders project uniform dots and warped videos simultaneously onto Window 1 & Window 2."""
    from projector_app import ProjectorApp
    import cv2

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        # 4 distinct quadrants on a 1000x1000 floor plan, each camera 200x200 with a person centered at feet=(100, 100)
        configs = [
            ("cam_nw", [(100, 100), (350, 100), (350, 350), (100, 350)], (200, 40, 40)),   # centroid floor=(225, 225)
            ("cam_ne", [(650, 100), (900, 100), (900, 350), (650, 350)], (40, 200, 40)),   # centroid floor=(775, 225)
            ("cam_sw", [(100, 650), (350, 650), (350, 900), (100, 900)], (40, 40, 200)),   # centroid floor=(225, 775)
            ("cam_se", [(650, 650), (900, 650), (900, 900), (650, 900)], (200, 200, 40)),  # centroid floor=(775, 775)
        ]
        cam_dirs = [
            _make_synthetic_camera_folder(
                tmp_path, name, (200, 200), dst, color, person_boxes=[(90, 60, 20, 40)]
            )
            for name, dst, color in configs
        ]

        app = ProjectorApp(source_dirs=cam_dirs, headless=True, theme="dark", show_video=False)
        assert app.multi_cam_mode is True
        streams_data = app._step_streams()
        canvas_dots = app.render_floor_projection_with_dots(frame_idx=1, streams_data=streams_data)

        # Verify all 4 calibrated dot centers appear simultaneously on the 680x680 floor canvas (red core [0, 0, 255])
        expected_disp_centers = [
            (int(225 * 0.68), int(225 * 0.68)),
            (int(775 * 0.68), int(225 * 0.68)),
            (int(225 * 0.68), int(775 * 0.68)),
            (int(775 * 0.68), int(775 * 0.68)),
        ]
        for (cx, cy) in expected_disp_centers:
            patch = canvas_dots[cy - 3:cy + 4, cx - 3:cx + 4]
            # Uniform bright red dot core (BGR: R >= 220, B <= 40)
            has_red_core = np.any((patch[:, :, 2] >= 220) & (patch[:, :, 0] <= 40))
            assert has_red_core, f"Missing projected dot around ({cx}, {cy}) for multi-folder stream"

        # Enable show_video and ensure all 4 camera quads blend simultaneously while center map remains untouched
        canvas_no_vid = canvas_dots.copy()
        app.toggle_video_overlay()
        canvas_with_vid = app.render_floor_projection_with_dots(frame_idx=1, streams_data=streams_data)
        assert not np.array_equal(canvas_no_vid, canvas_with_vid)
        # Center gap between all 4 quads (~340, 340) is outside every FOV quad so must match base map
        assert np.array_equal(canvas_no_vid[340:345, 340:345], canvas_with_vid[340:345, 340:345])

        # Verify Window 1 overlay ('o') + dots ('d') across all 4 streams
        w1_clear = app.render_floor_no_projection(1, streams_data=streams_data)
        app.toggle_overlay()
        app.win1_show_dots = True
        w1_multi = app.render_floor_no_projection(1, streams_data=streams_data)
        assert not np.array_equal(w1_clear, w1_multi)


def test_multi_camera_window3_grid_click_and_recalibration():
    """Verify Window 3 renders a clickable 2x2 grid for 4 folders, supports focus & per-stream calibration reload."""
    from projector_app import ProjectorApp
    import cv2

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cam_dirs = [
            _make_synthetic_camera_folder(
                tmp_path, f"folder_{i}", (240, 320),
                [(100, 100), (400, 100), (400, 400), (100, 400)],
                (50 * i, 100, 150), [(50, 50, 20, 40)]
            )
            for i in range(4)
        ]

        app = ProjectorApp(source_dirs=cam_dirs, headless=True)
        streams_data = app._step_streams()
        grid_img = app.render_camera_grid(streams_data, fps=20.0)

        assert grid_img.ndim == 3
        assert len(app.win3_tile_rects) == 4
        assert app.active_stream_idx == 0

        # Simulate mouse click inside tile #3 (index 2: folder_2)
        idx2, x1, y1, x2, y2 = app.win3_tile_rects[2]
        assert idx2 == 2
        app._on_cam_mouse_event(cv2.EVENT_LBUTTONDOWN, (x1 + x2) // 2, (y1 + y2) // 2, 0, "win3")
        assert app.active_stream_idx == 2
        assert app.source_dir.name == "folder_2"

        # Cycle focus via switch_camera_series without unloading any of the 4 streams
        app.switch_camera_series(1)
        assert len(app.streams) == 4
        assert app.active_stream_idx == 3

        # Toggle Window 3 layout from grid to expanded single camera and back
        app.toggle_win3_grid()
        assert app.win3_grid_mode is False
        single_img = app.render_camera_grid(streams_data, fps=20.0)
        assert app.win3_tile_rects == []
        assert single_img.shape[:2] == (240, 320)

        app.toggle_win3_grid()
        assert app.win3_grid_mode is True

        # Modify calibration.json for stream 1 only and reload without affecting streams 0, 2, 3
        h0_before = app.streams[0].H_disp.copy()
        h1_before = app.streams[1].H_disp.copy()
        new_proj = PlanarProjector(camera_shape=(240, 320), floor_shape=(1000, 1000))
        new_proj.compute_from_points(
            [(0.0, 0.0), (320.0, 0.0), (320.0, 240.0), (0.0, 240.0)],
            [(500.0, 500.0), (900.0, 500.0), (900.0, 900.0), (500.0, 900.0)]
        )
        new_proj.save_calibration(app.streams[1].calib_path)
        assert app.reload_stream_calibration(1) is True
        assert not np.array_equal(app.streams[1].H_disp, h1_before)
        assert np.array_equal(app.streams[0].H_disp, h0_before)


def test_multi_folder_mismatched_frame_counts_loop_independently():
    """Verify multi-folder streams with different frame lengths loop independently without IndexError."""
    from projector_app import ProjectorApp

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        d_short = _make_synthetic_camera_folder(
            tmp_path, "short_cam", (120, 160),
            [(100, 100), (300, 100), (300, 300), (100, 300)],
            (80, 80, 80), [(40, 40, 10, 20)], num_frames=2
        )
        d_long = _make_synthetic_camera_folder(
            tmp_path, "long_cam", (120, 160),
            [(500, 500), (700, 500), (700, 700), (500, 700)],
            (120, 120, 120), [(60, 40, 10, 20)], num_frames=5
        )

        app = ProjectorApp(source_dirs=[d_short, d_long], headless=True)
        short_indices = []
        long_indices = []
        for _ in range(7):
            data = app._step_streams()
            short_indices.append(data[0][3])
            long_indices.append(data[1][3])

        assert short_indices == [1, 2, 1, 2, 1, 2, 1]
        assert long_indices == [1, 2, 3, 4, 5, 1, 2]


def test_calibrate_preloads_any_existing_calibration_and_rescales_floor():
    """Verify Calibration Studio discovers and loads any prior calibration file on open and rescales across floor sizes."""
    from calibrate import CanvaFigmaCalibrationStudio, find_existing_calibration_file
    import cv2

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cam_dir = tmp_path / "custom_cam"
        cam_dir.mkdir()
        cv2.imwrite(str(cam_dir / "001.jpg"), np.full((240, 320, 3), 100, dtype=np.uint8))
        # Numeric VIA annotation file must never be mistaken for a calibration file
        with open(cam_dir / "001.json", "w", encoding="utf-8") as f:
            json.dump({"001.jpg": {"regions": []}}, f)

        # 1. Save calibration under non-default filename using older floor_shape (500, 500)
        alt_calib = cam_dir / "custom_cam_calibration.json"
        prior = PlanarProjector(camera_shape=(240, 320), floor_shape=(500, 500))
        prior.compute_from_points(
            [(0.0, 0.0), (320.0, 0.0), (320.0, 240.0), (0.0, 240.0)],
            [(50.0, 100.0), (200.0, 100.0), (220.0, 300.0), (40.0, 300.0)],
        )
        prior.save_calibration(alt_calib)

        assert find_existing_calibration_file(cam_dir) == alt_calib.resolve()

        # Studio opens on (1000, 1000) floor plan -> pins should rescale accurately by 2x
        floor_img = np.full((1000, 1000, 3), 220, dtype=np.uint8)
        studio = CanvaFigmaCalibrationStudio(floor_image=floor_img, source_dir=cam_dir)
        assert studio.loaded_calib_file == alt_calib.resolve()
        expected_scaled = [(100.0, 200.0), (400.0, 200.0), (440.0, 600.0), (80.0, 600.0)]
        for actual_pt, exp_pt in zip(studio.corner_pins, expected_scaled):
            assert pytest.approx(actual_pt[0], abs=1.0) == exp_pt[0]
            assert pytest.approx(actual_pt[1], abs=1.0) == exp_pt[1]
        assert studio.projector.floor_shape == (1000, 1000)

        # 2. Verify studio render displays Loaded status cleanly
        rendered = studio.render()
        assert rendered.shape == (studio.disp_h, studio.disp_w, 3)

        # 3. Verify rigid BODY drag preserves asymmetric corner pin shape instead of snapping to symmetric box
        studio.drag_mode = "BODY"
        studio.drag_start_floor = (250.0, 400.0)
        studio.start_pins = [list(p) for p in studio.corner_pins]
        geo = studio._get_canvas_geometry()
        dx_disp, dy_disp = studio.floor_to_disp(300.0, 450.0, geo)
        studio._mouse_callback(cv2.EVENT_MOUSEMOVE, dx_disp, dy_disp, 0, None)
        # Asymmetric skew between bottom pins (440 vs 80) and top pins (400 vs 100) must remain intact
        top_w = studio.corner_pins[1][0] - studio.corner_pins[0][0]
        bot_w = studio.corner_pins[2][0] - studio.corner_pins[3][0]
        assert pytest.approx(top_w, abs=1.0) == 300.0
        assert pytest.approx(bot_w, abs=1.0) == 360.0

        # 4. Explicit custom calibration_path override
        override_calib = tmp_path / "override.json"
        p_over = PlanarProjector(camera_shape=(240, 320), floor_shape=(1000, 1000))
        p_over.compute_from_points(
            [(0.0, 0.0), (320.0, 0.0), (320.0, 240.0), (0.0, 240.0)],
            [(600.0, 600.0), (850.0, 600.0), (850.0, 850.0), (600.0, 850.0)],
        )
        p_over.save_calibration(override_calib)
        studio_over = CanvaFigmaCalibrationStudio(
            floor_image=floor_img, source_dir=cam_dir, calibration_path=override_calib
        )
        assert studio_over.loaded_calib_file == override_calib.resolve()
        assert pytest.approx(studio_over.corner_pins[0][0], abs=1.0) == 600.0

        # 5. Interior correspondence src_points recover full projected camera corners
        interior_calib = cam_dir / "calibration.json"
        p_int = PlanarProjector(camera_shape=(240, 320), floor_shape=(1000, 1000))
        p_int.compute_from_points(
            [(80.0, 60.0), (240.0, 60.0), (240.0, 180.0), (80.0, 180.0)],
            [(300.0, 300.0), (460.0, 300.0), (460.0, 420.0), (300.0, 420.0)],
        )
        p_int.save_calibration(interior_calib)
        studio_int = CanvaFigmaCalibrationStudio(floor_image=floor_img, source_dir=cam_dir)
        assert studio_int.loaded_calib_file == interior_calib.resolve()
        # Extrapolated camera outer corners span [220, 240] to [540, 480]
        assert pytest.approx(studio_int.corner_pins[0][0], abs=1.0) == 220.0
        assert pytest.approx(studio_int.corner_pins[0][1], abs=1.0) == 240.0
        assert pytest.approx(studio_int.corner_pins[2][0], abs=1.0) == 540.0
        assert pytest.approx(studio_int.corner_pins[2][1], abs=1.0) == 480.0


def test_crowd_sim_plus_pathway_exit_to_exit_and_collision_physics():
    """Verify Plus-Pathway containment, diverse human behaviors (waits, U-turns, gossip, speeds), and TTC evasion."""
    from core.crowd_sim import TransitCrowdSimulator, SimulatedPerson

    sim = TransitCrowdSimulator(target_occupancy=32, min_separation_m=1.48, seed=42)
    sim.warmup_population(dt=1.0 / 15.0, steps=450)
    sim.completed_trips = 0
    sim.uturns_performed = 0
    sim.pauses_performed = 0
    sim.gossip_groups_completed = 0

    observed_behaviors = set()
    observed_desired_speeds = []
    for _ in range(450):
        sim.step(dt=1.0 / 15.0, substeps=4)
        assert sim.all_inside_plus_pathway() is True
        assert sim.min_pairwise_distance() >= 1.46
        assert sim.min_fountain_distance() >= 2.95
        for ag in sim.agents:
            observed_behaviors.add(ag.behavior)
            observed_desired_speeds.append(ag.desired_speed)
            if not ag.did_uturn and not ag.has_gossiped and ag.behavior != "gossip":
                assert ag.entry_exit != ag.target_exit

    assert sim.completed_trips > 0, "Expected commuters to finish entrance->exit trips"
    assert sim.pauses_performed > 0, "Expected humans to briefly pause/delay"
    assert sim.uturns_performed > 0, "Expected humans to perform curved U-turns"
    assert sim.gossip_groups_completed > 0, "Expected micro-groups to unite, gossip cleanly, and disperse"
    assert {"fast", "slow", "gossip", "waiter", "uturn"}.issubset(observed_behaviors)
    assert max(observed_desired_speeds) - min(observed_desired_speeds) >= 0.70

    # Explicit head-on collision physics test inside South Plus arm
    headon_sim = TransitCrowdSimulator(target_occupancy=0, min_separation_m=1.48, continuous_arrivals=False)
    p1 = SimulatedPerson(
        agent_id=1,
        pos=np.array([18.0, 3.0], dtype=np.float64),
        vel=np.array([0.0, 1.3], dtype=np.float64),
        entry_exit="S",
        target_exit="N",
        waypoints=[np.array([18.0, 12.0], dtype=np.float64)],
        desired_speed=1.35,
    )
    p2 = SimulatedPerson(
        agent_id=2,
        pos=np.array([18.0, 12.0], dtype=np.float64),
        vel=np.array([0.0, -1.3], dtype=np.float64),
        entry_exit="N",
        target_exit="S",
        waypoints=[np.array([18.0, 3.0], dtype=np.float64)],
        desired_speed=1.35,
    )
    headon_sim.agents = [p1, p2]

    max_lat_sep = 0.0
    for _ in range(120):
        headon_sim.step(dt=1.0 / 15.0, substeps=4)
        if len(headon_sim.agents) == 2:
            assert headon_sim.min_pairwise_distance() >= 1.46
            max_lat_sep = max(max_lat_sep, abs(float(p1.pos[0] - p2.pos[0])))
        if len(headon_sim.agents) == 0:
            break

    assert max_lat_sep >= 0.4, f"Expected predictive lateral evasion, got {max_lat_sep:.2f}m"
    assert headon_sim.completed_trips == 2


def test_generate_sim_dataset_and_window2_projection():
    """Verify generated Screen 2 simulation dataset loads in ProjectorApp and renders cleanly with zero errors."""
    from generate_sim_dataset import generate_simulation_dataset
    from projector_app import ProjectorApp

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir) / "sim_test"
        summary = generate_simulation_dataset(
            output_dir=out_dir,
            num_frames=12,
            num_agents=18,
            fps=15.0,
            min_separation_m=1.48,
            warmup_frames=450,
            seed=99,
        )
        assert summary["num_frames"] == 12
        assert summary["strictly_inside_plus_pathway"] is True
        assert summary["avg_active_agents"] > 5.0
        assert summary["observed_min_pairwise_dist_m"] >= 1.46
        assert (out_dir / "calibration.json").is_file()
        assert (out_dir / "scenario_summary.json").is_file()

        app = ProjectorApp(source_dir=out_dir, headless=True, theme="dark")
        assert app.active_stream.is_calibrated_file is True
        streams_data = app._step_streams()
        assert len(streams_data[0][2]) > 0

        w2_dark = app.render_floor_projection_with_dots(frame_idx=1, streams_data=streams_data)
        assert w2_dark.shape == (680, 680, 3)

        app.toggle_theme()
        app.toggle_video_overlay()
        w2_light_vid = app.render_floor_projection_with_dots(frame_idx=1, streams_data=streams_data)
        assert w2_light_vid.shape == (680, 680, 3)
        assert not np.array_equal(w2_dark, w2_light_vid)


def test_ground_plane_fusion_dedup_and_dbscan_fruin_risk():
    """Verify world-meter coordinate roundtrip, cross-camera deduplication, DBSCAN clustering, and Fruin LoS risk tiers."""
    from core.crowd_analytics import (
        analyze_crowd_clusters,
        disp_px_to_meters,
        meters_to_disp_px,
    )

    # 1. Coordinate roundtrip (meters -> 680x680 display -> meters)
    dx, dy = meters_to_disp_px(19.0, 28.0, 680, 680)
    xm, ym = disp_px_to_meters(dx, dy, 680, 680)
    assert pytest.approx(xm, abs=0.12) == 19.0
    assert pytest.approx(ym, abs=0.12) == 28.0

    # 2. Cross-camera dedup merges overlapping cameras (<= 0.55m) while preserving dense same-camera crowds
    obs = []
    # Cluster A (West arm, 3 tight friends < 4 count guard -> must stay SAFE)
    for pt in [(6.0, 18.0), (6.5, 18.0), (6.25, 18.45)]:
        obs.append((0, pt[0], pt[1]))

    # Cluster B (Center rotary, 4 people seen twice by Cam 0 & Cam 1 within 0.25m -> fuses to 4 well-spaced)
    safe_quad = [(15.2, 22.8), (16.8, 22.8), (15.2, 21.2), (16.8, 21.2)]
    for x, y in safe_quad:
        obs.append((0, x, y))
        obs.append((1, x + 0.15, y - 0.10))

    # Cluster C (South arm, 6 people at ~1.05m spacing -> MODERATE)
    mod_pts = [(17.5, 7.0), (18.6, 7.0), (19.7, 7.0), (17.5, 8.1), (18.6, 8.1), (19.7, 8.1)]
    for x, y in mod_pts:
        obs.append((2, x, y))

    # Cluster D (East arm, 6 people at ~0.72m spacing -> HIGH)
    high_pts = [(29.0, 18.0), (29.72, 18.0), (30.44, 18.0), (29.0, 18.72), (29.72, 18.72), (30.44, 18.72)]
    for x, y in high_pts:
        obs.append((3, x, y))

    # Cluster E (North turnstile bottleneck, 9 people from SAME camera packed ~0.48m apart -> CRITICAL, zero collapse!)
    crit_pts = [
        (18.0 + col * 0.48, 32.0 + row * 0.48)
        for row in range(3)
        for col in range(3)
    ]
    for x, y in crit_pts:
        obs.append((1, x, y))

    res = analyze_crowd_clusters(obs, merge_radius_m=0.55, eps_m=2.0, min_samples=3, min_risk_count=4)
    assert res.raw_count == len(obs)
    assert res.dedup_merged_count == 4
    assert res.fused_count == len(obs) - 4
    assert res.overall_risk == "CRITICAL"

    risks = sorted(c.risk_level for c in res.clusters)
    assert risks.count("SAFE") >= 2
    assert "MODERATE" in risks
    assert "HIGH" in risks
    assert "CRITICAL" in risks

    # Check Part 2 routing export schema
    routing = res.to_routing_clusters()
    assert len(routing) == len(res.clusters)
    for item in routing:
        assert set(item.keys()) == {
            "cluster_id",
            "centroid_m",
            "count",
            "mean_nn_dist_m",
            "min_pair_dist_m",
            "convex_hull_area_m2",
            "local_density_pm2",
            "risk_level",
        }


def test_window4_analytics_copy_and_bottleneck_surge():
    """Verify Window 4 (Window 2 copy) renders clusters & elevated risk levels on bottleneck surge datasets."""
    from generate_sim_dataset import generate_simulation_dataset
    from projector_app import ProjectorApp
    import cv2

    with tempfile.TemporaryDirectory() as tmp_dir:
        surge_dir = Path(tmp_dir) / "sim_surge"
        summary = generate_simulation_dataset(
            output_dir=surge_dir,
            num_frames=8,
            num_agents=68,
            fps=15.0,
            min_separation_m=0.52,
            warmup_frames=360,
            seed=77,
            scenario="surge",
        )
        assert summary["scenario"] == "surge"
        assert summary["strictly_inside_plus_pathway"] is True
        assert summary["observed_min_pairwise_dist_m"] < 0.95

        app = ProjectorApp(source_dir=surge_dir, headless=True, theme="dark")
        assert app.show_analytics is True
        assert app.show_cluster_badges is False
        streams_data = app._step_streams()

        # Window 2 remains clean uniform dots; Window 4 renders color-only crowd analytics copy
        win2 = app.render_floor_projection_with_dots(frame_idx=1, streams_data=streams_data)
        win4_dark = app.render_floor_analytics(frame_idx=1, streams_data=streams_data)
        assert win2.shape == (680, 680, 3)
        assert win4_dark.shape == (680, 680, 3)
        assert not np.array_equal(win2, win4_dark)
        assert app.last_analytics is not None
        assert len(app.last_analytics.clusters) >= 1
        assert app.last_analytics.overall_risk in ("MODERATE", "HIGH", "CRITICAL")

        # Clicking Theme button on Window 4 ("win4") switches theme identically to Window 2
        bx = (app.theme_btn_rect[0] + app.theme_btn_rect[2]) // 2
        by = (app.theme_btn_rect[1] + app.theme_btn_rect[3]) // 2
        app._on_floor_mouse_event(cv2.EVENT_LBUTTONDOWN, bx, by, 0, "win4")
        assert app.theme == "light"
        win4_light = app.render_floor_analytics(frame_idx=1, streams_data=streams_data)
        assert not np.array_equal(win4_dark, win4_light)

        # Toggle Window 4 analytics cleanly via 'a' handler
        app.toggle_analytics()
        assert app.show_analytics is False


def test_temporal_risk_smoother_prevents_abrupt_flashes():
    """Verify TemporalRiskSmoother damps 1-frame risk/color spikes smoothly instead of flashing abruptly."""
    from core.crowd_analytics import RISK_COLORS_BGR, TemporalRiskSmoother, analyze_crowd_clusters

    smoother = TemporalRiskSmoother(score_alpha=0.28, color_alpha=0.25)

    # Frame 1..3: SAFE loose cluster (6 people ~1.75m apart)
    safe_obs = [
        (0, 18.0 + col * 1.75, 10.0 + row * 1.75)
        for row in range(2)
        for col in range(3)
    ]
    for _ in range(3):
        a_safe = analyze_crowd_clusters(safe_obs, eps_m=2.2, min_samples=3, min_risk_count=4)
        cols_safe = smoother.smooth(a_safe)
        assert a_safe.overall_risk == "SAFE"
        assert cols_safe[0] == RISK_COLORS_BGR["SAFE"]

    # Frame 4: Sudden 1-frame CRITICAL compression at same centroid -> must smooth rather than jump straight to CRITICAL
    crit_obs = [
        (0, 19.2 + col * 0.48, 10.6 + row * 0.48)
        for row in range(3)
        for col in range(3)
    ]
    a_spike = analyze_crowd_clusters(crit_obs, eps_m=2.2, min_samples=3, min_risk_count=4)
    cols_spike = smoother.smooth(a_spike)
    assert a_spike.overall_risk != "CRITICAL"
    assert cols_spike[0] != RISK_COLORS_BGR["CRITICAL"]

    # Sustained CRITICAL across several frames gradually converges smoothly to CRITICAL red
    for _ in range(12):
        a_sust = analyze_crowd_clusters(crit_obs, eps_m=2.2, min_samples=3, min_risk_count=4)
        smoother.smooth(a_sust)
    assert a_sust.overall_risk == "CRITICAL"









