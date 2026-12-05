import math

import numpy as np
import pytest

from pothole_detection.distance import (
    CameraIntrinsics,
    DepthGeometryDetector,
    DistanceEstimator,
    RigidTransform,
    merge_yolo_and_depth_detections,
    normalize_depth_image,
)


def _render_synthetic_depth(
    width: int,
    height: int,
    intrinsics: CameraIntrinsics,
    base_to_optical: RigidTransform,
    ground_slope_x: float = 0.0,
    ground_z0: float = -0.14,
    pothole_center_rover=None,
    pothole_radius_m: float = 0.40,
    pothole_depth_m: float = 0.16,
) -> np.ndarray:
    """Ray-cast a synthetic tilted ground plane + optional circular depression/bump.

    Positive pothole_depth_m carves a depression below the ground plane;
    negative pothole_depth_m creates a raised bump above the ground plane.
    """
    R = base_to_optical.matrix[:3, :3]
    t = base_to_optical.matrix[:3, 3]

    u_grid, v_grid = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    dx_opt = (u_grid - intrinsics.cx) / intrinsics.fx
    dy_opt = (v_grid - intrinsics.cy) / intrinsics.fy
    dz_opt = np.ones_like(dx_opt)

    dirs_opt = np.stack([dx_opt, dy_opt, dz_opt], axis=-1)  # (H, W, 3)
    # Ray in base_link: P(s) = t + s * (R @ d_opt), where s == Z_opt!
    dirs_base = np.einsum('ij,hwj->hwi', R, dirs_opt)

    # Plane equation in base_link: z = ground_z0 + ground_slope_x * x
    # (t_z + s*d_z) = ground_z0 + ground_slope_x * (t_x + s*d_x)
    denom = dirs_base[..., 2] - ground_slope_x * dirs_base[..., 0]
    numer = (ground_z0 + ground_slope_x * t[0]) - t[2]
    with np.errstate(divide='ignore', invalid='ignore'):
        s_plane = numer / denom

    depth = np.where((s_plane > 0.15) & (s_plane < 25.0), s_plane, np.inf)

    if pothole_center_rover is not None and pothole_depth_m != 0.0:
        px, py = pothole_center_rover
        # Compute intersection on plane and carve bowl vertically in base_link
        pts_plane = t[None, None, :] + depth[..., None] * dirs_base
        dist2 = (pts_plane[..., 0] - px) ** 2 + (pts_plane[..., 1] - py) ** 2
        inside = np.isfinite(depth) & (dist2 < pothole_radius_m ** 2)
        if np.any(inside):
            r_norm = np.sqrt(dist2[inside]) / pothole_radius_m
            # Smooth bowl profile: deepest at center, 0 at rim
            local_drop = pothole_depth_m * (1.0 - r_norm ** 2)
            # Re-solve ray intersection with lowered plane z_new = z_plane - local_drop
            numer_hole = (ground_z0 - local_drop + ground_slope_x * t[0]) - t[2]
            depth_hole = numer_hole / denom[inside]
            depth[inside] = depth_hole

    return depth.astype(np.float32)


def _project_rover_point_to_pixel(point_rover, intrinsics, base_to_optical):
    optical_to_base = np.linalg.inv(base_to_optical.matrix)
    pt_opt = optical_to_base[:3, :3] @ np.asarray(point_rover, dtype=np.float64) + optical_to_base[:3, 3]
    u = intrinsics.fx * (pt_opt[0] / pt_opt[2]) + intrinsics.cx
    v = intrinsics.fy * (pt_opt[1] / pt_opt[2]) + intrinsics.cy
    return u, v, pt_opt[2]


def _default_rover_camera():
    w, h = 640, 480
    intr = CameraIntrinsics.from_hfov(w, h, hfov_rad=1.2217)
    mount = RigidTransform.from_xyz_rpy(0.32, 0.0, 0.44, 0.0, 0.32, 0.0)
    base_to_opt = mount.compose(RigidTransform.camera_link_to_optical())
    return w, h, intr, base_to_opt


def test_uncalibrated_estimator_is_explicit_placeholder():
    estimate = DistanceEstimator().estimate([1, 2, 30, 40], (480, 640))
    assert estimate.camera_m is None
    assert estimate.rover_m is None
    assert estimate.calibrated is False
    assert estimate.method == 'placeholder'


def test_rgb_only_fallback_with_none_depth():
    est = DistanceEstimator().estimate_from_depth([100, 150, 220, 260], (480, 640), None)
    assert est.camera_m is None
    assert est.rover_m is None
    assert est.calibrated is False
    assert est.method == 'rgb_only_no_depth'


def test_optical_frame_transform_conventions():
    tf = RigidTransform.camera_link_to_optical()
    # Optical +Z (1m forward) -> camera_link +X
    np.testing.assert_allclose(tf.transform_point([0, 0, 1]), [1, 0, 0], atol=1e-9)
    # Optical +X (1m right) -> camera_link -Y
    np.testing.assert_allclose(tf.transform_point([1, 0, 0]), [0, -1, 0], atol=1e-9)
    # Optical +Y (1m down) -> camera_link -Z
    np.testing.assert_allclose(tf.transform_point([0, 1, 0]), [0, 0, -1], atol=1e-9)


def test_rgbd_true_pothole_distance_and_depression_verification():
    w, h, intr, base_to_opt = _default_rover_camera()
    hole_x, hole_y, hole_r, hole_depth = 2.6, 0.35, 0.40, 0.18
    depth = _render_synthetic_depth(
        w, h, intr, base_to_opt,
        ground_z0=-0.14,
        pothole_center_rover=(hole_x, hole_y),
        pothole_radius_m=hole_r,
        pothole_depth_m=hole_depth,
    )

    # Project the 4 rim extremes into pixels to get tight bbox
    rim_pts = [
        [hole_x - hole_r, hole_y, -0.14],
        [hole_x + hole_r, hole_y, -0.14],
        [hole_x, hole_y - hole_r, -0.14],
        [hole_x, hole_y + hole_r, -0.14],
    ]
    uvs = [_project_rover_point_to_pixel(p, intr, base_to_opt) for p in rim_pts]
    x1 = min(p[0] for p in uvs)
    x2 = max(p[0] for p in uvs)
    y1 = min(p[1] for p in uvs)
    y2 = max(p[1] for p in uvs)

    # Inject NaNs and Infs into parts of the depth map to verify robustness
    depth[int(y1):int(y1) + 5, int(x1):int(x1) + 5] = np.nan
    depth[int(y2) - 2:int(y2), int(x2) - 4:int(x2)] = np.inf

    est = DistanceEstimator().estimate_from_depth(
        [x1, y1, x2, y2], (h, w), depth, intrinsics=intr, base_to_optical=base_to_opt, tf_source='tf2'
    )
    assert est.calibrated is True
    assert est.method.startswith('rgbd_') and est.method.endswith('_tf2')
    assert est.camera_m is not None and est.rover_m is not None

    # Front rim is at x ≈ hole_x - hole_r = 2.2m, y ≈ 0.35m -> rover distance ≈ hypot(2.2, 0.35) ≈ 2.23m
    expected_front_rover_dist = math.hypot(hole_x - hole_r, hole_y)
    assert est.rover_m == pytest.approx(expected_front_rover_dist, abs=0.20)
    assert est.position_rover_m['x'] == pytest.approx(hole_x, abs=0.20)
    assert est.position_rover_m['y'] == pytest.approx(hole_y, abs=0.15)
    assert est.estimated_radius_m == pytest.approx(hole_r, abs=0.12)

    assert est.hole_verification is not None
    assert est.hole_verification.is_depression is True
    assert est.hole_verification.depression_depth_m > 0.08
    assert est.hole_verification.depth_delta_m > 0.05


def test_flat_stain_is_not_verified_as_depression():
    w, h, intr, base_to_opt = _default_rover_camera()
    depth = _render_synthetic_depth(w, h, intr, base_to_opt, ground_z0=-0.14, pothole_center_rover=None)

    # Bounding box around a flat patch at (2.4, 0.0)
    pts = [[2.1, 0.0, -0.14], [2.7, 0.0, -0.14], [2.4, -0.3, -0.14], [2.4, 0.3, -0.14]]
    uvs = [_project_rover_point_to_pixel(p, intr, base_to_opt) for p in pts]
    bbox = [min(p[0] for p in uvs), min(p[1] for p in uvs), max(p[0] for p in uvs), max(p[1] for p in uvs)]

    est = DistanceEstimator().estimate_from_depth(
        bbox, (h, w), depth, intrinsics=intr, base_to_optical=base_to_opt
    )
    assert est.calibrated is True
    assert est.hole_verification is not None
    assert est.hole_verification.is_depression is False
    assert abs(est.hole_verification.depression_depth_m) < 0.02


def test_pothole_on_sloped_terrain_still_verifies_depression():
    w, h, intr, base_to_opt = _default_rover_camera()
    slope = 0.15  # ~8.5 deg uphill slope
    hole_x, hole_y, hole_r = 2.5, -0.2, 0.38
    z_rim = -0.14 + slope * hole_x
    depth = _render_synthetic_depth(
        w, h, intr, base_to_opt,
        ground_slope_x=slope,
        ground_z0=-0.14,
        pothole_center_rover=(hole_x, hole_y),
        pothole_radius_m=hole_r,
        pothole_depth_m=0.16,
    )
    pts = [
        [hole_x - hole_r, hole_y, -0.14 + slope * (hole_x - hole_r)],
        [hole_x + hole_r, hole_y, -0.14 + slope * (hole_x + hole_r)],
        [hole_x, hole_y - hole_r, z_rim],
        [hole_x, hole_y + hole_r, z_rim],
    ]
    uvs = [_project_rover_point_to_pixel(p, intr, base_to_opt) for p in pts]
    bbox = [min(p[0] for p in uvs), min(p[1] for p in uvs), max(p[0] for p in uvs), max(p[1] for p in uvs)]

    est = DistanceEstimator().estimate_from_depth(
        bbox, (h, w), depth, intrinsics=intr, base_to_optical=base_to_opt
    )
    assert est.hole_verification is not None
    assert est.hole_verification.is_depression is True
    assert est.hole_verification.depression_depth_m > 0.08


def test_all_nan_depth_fails_gracefully():
    depth = np.full((480, 640), np.nan, dtype=np.float32)
    est = DistanceEstimator().estimate_from_depth([100, 100, 200, 200], (480, 640), depth)
    assert est.camera_m is None
    assert est.rover_m is None
    assert est.calibrated is False
    assert est.method == 'no_valid_depth_samples'


def test_normalize_16uc1_depth():
    raw = np.array([[0, 1500, 2250]], dtype=np.uint16)
    norm = normalize_depth_image(raw, '16UC1')
    assert np.isnan(norm[0, 0])
    assert norm[0, 1] == pytest.approx(1.5)
    assert norm[0, 2] == pytest.approx(2.25)


def test_depth_geometry_detects_smooth_crater_on_sloped_terrain():
    w, h, intr, base_to_opt = _default_rover_camera()
    slope = 0.14  # ~8 deg uphill slope
    hole_x, hole_y, hole_r, hole_depth = 2.7, -0.25, 0.55, 0.22
    depth = _render_synthetic_depth(
        w, h, intr, base_to_opt,
        ground_slope_x=slope,
        ground_z0=-0.14,
        pothole_center_rover=(hole_x, hole_y),
        pothole_radius_m=hole_r,
        pothole_depth_m=hole_depth,
    )

    detector = DepthGeometryDetector(min_drop_m=0.06, min_radius_m=0.15)
    dets, cliff = detector.detect(
        depth, (h, w), intrinsics=intr, base_to_optical=base_to_opt, tf_source='tf2'
    )
    assert cliff is False
    assert len(dets) == 1
    d = dets[0]
    assert d['class_name'] == 'depth_hole'
    assert d['source'] == 'depth_geometry'
    assert d['hole_verification']['is_depression'] is True
    assert d['hole_verification']['depression_depth_m'] >= 0.12
    assert d['position_rover_m']['x'] == pytest.approx(hole_x, abs=0.25)
    assert d['position_rover_m']['y'] == pytest.approx(hole_y, abs=0.20)
    assert d['estimated_radius_m'] == pytest.approx(hole_r, abs=0.20)
    assert d['distance_camera_m'] is not None and d['distance_rover_m'] is not None
    x1, y1, x2, y2 = d['bbox_xyxy_px']
    assert 0 <= x1 < x2 < w and 0 <= y1 < y2 < h


def test_depth_geometry_ignores_clean_sloped_ground():
    w, h, intr, base_to_opt = _default_rover_camera()
    depth = _render_synthetic_depth(
        w, h, intr, base_to_opt, ground_slope_x=-0.12, ground_z0=-0.14, pothole_center_rover=None
    )
    dets, cliff = DepthGeometryDetector().detect(
        depth, (h, w), intrinsics=intr, base_to_optical=base_to_opt
    )
    assert dets == []
    assert cliff is False


def test_depth_geometry_detects_cliff_void_ahead():
    w, h, intr, base_to_opt = _default_rover_camera()
    depth = _render_synthetic_depth(w, h, intr, base_to_opt, ground_z0=-0.14)
    # Simulate terrain mesh ending ahead: lower forward ground turns into Inf void
    depth[int(h * 0.50):, :] = np.inf
    _dets, cliff = DepthGeometryDetector().detect(
        depth, (h, w), intrinsics=intr, base_to_optical=base_to_opt
    )
    assert cliff is True


def test_merge_yolo_and_depth_deduplicates_and_keeps_missed_craters():
    yolo = [{
        'class_id': 0,
        'class_name': 'pothole',
        'source': 'yolo',
        'confidence': 0.85,
        'bbox_xyxy_px': [100.0, 200.0, 200.0, 280.0],
        'center_px': [150.0, 240.0],
        'position_rover_m': {'x': 2.5, 'y': 0.5, 'z': -0.14},
        'estimated_radius_m': 0.35,
    }]
    depth_dets = [
        {
            # Overlaps with YOLO box -> should be deduplicated
            'class_id': -1,
            'class_name': 'depth_hole',
            'source': 'depth_geometry',
            'confidence': 0.88,
            'bbox_xyxy_px': [110.0, 205.0, 210.0, 285.0],
            'center_px': [160.0, 245.0],
            'position_rover_m': {'x': 2.55, 'y': 0.48, 'z': -0.28},
            'estimated_radius_m': 0.38,
        },
        {
            # Separate smooth crater missed by YOLO -> should be preserved
            'class_id': -1,
            'class_name': 'depth_hole',
            'source': 'depth_geometry',
            'confidence': 0.91,
            'bbox_xyxy_px': [380.0, 220.0, 500.0, 320.0],
            'center_px': [440.0, 270.0],
            'position_rover_m': {'x': 3.1, 'y': -0.9, 'z': -0.32},
            'estimated_radius_m': 0.55,
        },
    ]
    merged = merge_yolo_and_depth_detections(yolo, depth_dets)
    assert len(merged) == 2
    assert merged[0]['source'] == 'yolo'
    assert merged[1]['source'] == 'depth_geometry'
    assert merged[1]['class_name'] == 'depth_hole'

