"""RGB + Depth pothole distance estimation, 3D localization, depression verification,
and parallel deterministic 3D Depth Crater Detection.

When a synchronized depth image (32FC1 in meters, or converted from 16UC1) is
supplied, this module provides two complementary capabilities:
  1. DistanceEstimator:
     * Samples valid (finite, in-range) depth values along the front (bottom in
       image) and outer rim of each YOLO bounding box to obtain accurate metric
       distance to the hole's approaching edge.
     * Compares center depth against a slope-invariant local rim plane in
       base_link to verify true depressions vs flat stains or raised bumps.
     * Back-projects and transforms 3D coordinates into base_link via tf2 or a
       configured static mount transform.
  2. DepthGeometryDetector:
     * Runs in parallel with YOLO whenever depth frames are active.
     * Back-projects depth pixels (0.5 m to 5.0 m) into base_link 3D space,
       fits a robust RANSAC ground plane z = ax + by + c to account for
       uphill/downhill terrain slopes, and finds connected clusters dropping
       below the plane by >= depth_hole_min_drop_m with radius >=
       depth_hole_min_radius_m.
     * Performs a local rim verification check so gentle rolling hills do not
       false-trigger while large smooth-rimmed craters missed by YOLO are
       reliably detected and emitted as class_name="depth_hole",
       source="depth_geometry".
     * Also checks for terrain edge / cliff voids ahead of the rover.

When no depth image is available (e.g., RGB-only testing with
test_image_publisher), the estimator gracefully returns explicit null distances
with calibrated=False so downstream consumers stay safe.
"""
from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # Allow pure-numpy unit testing without OpenCV
    cv2 = None


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics in pixels."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_rad: float = 1.2217) -> 'CameraIntrinsics':
        """Construct symmetric pinhole intrinsics from horizontal field of view."""
        if width <= 0 or height <= 0:
            raise ValueError('Image dimensions must be positive')
        fx = (width / 2.0) / math.tan(hfov_rad / 2.0)
        fy = fx
        return cls(
            fx=fx,
            fy=fy,
            cx=(width - 1) / 2.0,
            cy=(height - 1) / 2.0,
            width=int(width),
            height=int(height),
        )

    @classmethod
    def from_k_matrix(cls, k_matrix: Sequence[float], width: int, height: int) -> 'CameraIntrinsics':
        """Construct intrinsics from a ROS CameraInfo 3x3 row-major K matrix."""
        if len(k_matrix) != 9:
            raise ValueError('K matrix must contain 9 elements')
        fx = float(k_matrix[0])
        fy = float(k_matrix[4])
        cx = float(k_matrix[2])
        cy = float(k_matrix[5])
        if fx <= 0.0 or fy <= 0.0:
            raise ValueError('Focal lengths fx and fy must be positive')
        return cls(fx=fx, fy=fy, cx=cx, cy=cy, width=int(width), height=int(height))

    def scaled_to(self, target_width: int, target_height: int) -> 'CameraIntrinsics':
        """Scale intrinsics when depth resolution differs from CameraInfo resolution."""
        if target_width == self.width and target_height == self.height:
            return self
        sx = float(target_width) / float(self.width)
        sy = float(target_height) / float(self.height)
        return CameraIntrinsics(
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            width=int(target_width),
            height=int(target_height),
        )

    def backproject(self, u: float, v: float, depth_z: float) -> np.ndarray:
        """Back-project pixel (u, v) and planar depth Z to 3D point in optical frame."""
        x = (float(u) - self.cx) * float(depth_z) / self.fx
        y = (float(v) - self.cy) * float(depth_z) / self.fy
        return np.array([x, y, float(depth_z)], dtype=np.float64)


@dataclass
class RigidTransform:
    """4x4 rigid-body transform mapping points from source_frame -> target_frame."""

    matrix: np.ndarray  # shape (4, 4), float64

    @classmethod
    def identity(cls) -> 'RigidTransform':
        return cls(matrix=np.eye(4, dtype=np.float64))

    @classmethod
    def from_xyz_rpy(
        cls,
        x: float,
        y: float,
        z: float,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
    ) -> 'RigidTransform':
        """Create transform using ROS extrinsic XYZ / intrinsic ZYX (roll, pitch, yaw)."""
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)

        rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
        ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rz @ ry @ rx
        mat[:3, 3] = [x, y, z]
        return cls(matrix=mat)

    @classmethod
    def from_translation_quaternion(
        cls,
        tx: float,
        ty: float,
        tz: float,
        qx: float,
        qy: float,
        qz: float,
        qw: float,
    ) -> 'RigidTransform':
        """Create transform from ROS geometry_msgs translation + (x, y, z, w) quaternion."""
        norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if norm == 0.0:
            raise ValueError('Quaternion norm must be non-zero')
        x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm

        rot = np.array([
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ], dtype=np.float64)
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rot
        mat[:3, 3] = [tx, ty, tz]
        return cls(matrix=mat)

    @classmethod
    def camera_link_to_optical(cls) -> 'RigidTransform':
        """Standard REP-103 transform mapping optical points into camera_link frame.

        camera_link:          +X forward, +Y left,  +Z up
        camera_optical_frame: +X right,   +Y down,  +Z forward
        """
        return cls.from_xyz_rpy(0.0, 0.0, 0.0, -math.pi / 2.0, 0.0, -math.pi / 2.0)

    def compose(self, other: 'RigidTransform') -> 'RigidTransform':
        """Return self @ other (applies other first, then self)."""
        return RigidTransform(matrix=self.matrix @ other.matrix)

    def transform_point(self, point_xyz: Sequence[float]) -> np.ndarray:
        """Transform a 3D point (x, y, z) into the target frame."""
        p = np.asarray(point_xyz, dtype=np.float64).reshape(3)
        return self.matrix[:3, :3] @ p + self.matrix[:3, 3]

    def transform_points(self, points_xyz: np.ndarray) -> np.ndarray:
        """Transform an (N, 3) array of 3D points into the target frame."""
        pts = np.asarray(points_xyz, dtype=np.float64)
        return pts @ self.matrix[:3, :3].T + self.matrix[:3, 3]


@dataclass
class HoleVerification:
    """Depression verification telemetry comparing center vs surrounding rim."""

    is_depression: Optional[bool]
    rim_depth_m: Optional[float]
    center_depth_m: Optional[float]
    depth_delta_m: Optional[float]
    depression_depth_m: Optional[float]
    valid_rim_samples: int = 0
    valid_center_samples: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            'is_depression': self.is_depression,
            'rim_depth_m': self.rim_depth_m,
            'center_depth_m': self.center_depth_m,
            'depth_delta_m': self.depth_delta_m,
            'depression_depth_m': self.depression_depth_m,
            'valid_rim_samples': int(self.valid_rim_samples),
            'valid_center_samples': int(self.valid_center_samples),
        }


@dataclass
class DistanceEstimate:
    """Metric distance & 3D localization result for one detected pothole."""

    camera_m: Optional[float]
    rover_m: Optional[float]
    calibrated: bool = False
    method: str = 'placeholder'
    position_camera_m: Optional[Dict[str, float]] = None
    position_rover_m: Optional[Dict[str, float]] = None
    estimated_radius_m: Optional[float] = None
    hole_verification: Optional[HoleVerification] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            'camera_m': self.camera_m,
            'rover_m': self.rover_m,
            'calibrated': self.calibrated,
            'method': self.method,
        }


def _round_opt(value: Optional[float], digits: int = 3) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _xyz_dict(vec: np.ndarray) -> Dict[str, float]:
    return {
        'x': round(float(vec[0]), 3),
        'y': round(float(vec[1]), 3),
        'z': round(float(vec[2]), 3),
    }


def normalize_depth_image(depth_array: np.ndarray, encoding: str = '32FC1') -> np.ndarray:
    """Convert a ROS depth image array to float32 in meters (invalid -> NaN)."""
    enc = (encoding or '').upper()
    if enc == '16UC1' or depth_array.dtype == np.uint16:
        out = depth_array.astype(np.float32) / 1000.0
        out[depth_array == 0] = np.nan
        return out
    return np.asarray(depth_array, dtype=np.float32)


def _fit_plane_ransac(
    points_xyz: np.ndarray,
    inlier_threshold_m: float = 0.035,
    iterations: int = 48,
    max_slope: float = 0.85,
) -> Optional[Tuple[float, float, float]]:
    """Deterministically fit z = a*x + b*y + c to 3D points using RANSAC + LS refit."""
    n = points_xyz.shape[0]
    if n < 6:
        return None

    x = points_xyz[:, 0]
    y = points_xyz[:, 1]
    z = points_xyz[:, 2]

    rng = np.random.default_rng(0)
    best_inliers = None
    best_count = 0

    for _ in range(iterations):
        idx = rng.choice(n, size=3, replace=False)
        p0, p1, p2 = points_xyz[idx[0]], points_xyz[idx[1]], points_xyz[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        nz = float(normal[2])
        if abs(nz) < 1e-5:
            continue
        a = -float(normal[0]) / nz
        b = -float(normal[1]) / nz
        if math.hypot(a, b) > max_slope:
            continue
        c = float(p0[2] - a * p0[0] - b * p0[1])

        residuals = np.abs(z - (a * x + b * y + c))
        inliers = residuals <= inlier_threshold_m
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 6:
        # Fallback to plain least-squares on all valid points
        design = np.column_stack([x, y, np.ones(n, dtype=np.float64)])
        try:
            coeffs, _, _, _ = np.linalg.lstsq(design, z, rcond=None)
            return float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
        except np.linalg.LinAlgError:
            return None

    xi = x[best_inliers]
    yi = y[best_inliers]
    zi = z[best_inliers]
    design = np.column_stack([xi, yi, np.ones(xi.shape[0], dtype=np.float64)])
    try:
        coeffs, _, _, _ = np.linalg.lstsq(design, zi, rcond=None)
        return float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    except np.linalg.LinAlgError:
        return None


def _connected_components_8(mask: np.ndarray) -> Tuple[int, np.ndarray]:
    """Label 8-connected True regions in a 2D boolean mask (OpenCV or pure Python)."""
    if cv2 is not None:
        num_labels, labels = cv2.connectedComponents(
            mask.astype(np.uint8), connectivity=8
        )
        return int(num_labels), labels

    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current = 0
    ys, xs = np.nonzero(mask)
    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if labels[start_y, start_x] != 0:
            continue
        current += 1
        labels[start_y, start_x] = current
        q = deque([(start_y, start_x)])
        while q:
            cy, cx = q.popleft()
            y0, y1 = max(0, cy - 1), min(h - 1, cy + 1)
            x0, x1 = max(0, cx - 1), min(w - 1, cx + 1)
            for ny in range(y0, y1 + 1):
                for nx in range(x0, x1 + 1):
                    if mask[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = current
                        q.append((ny, nx))
    return current + 1, labels


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute 2D Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _point_in_bbox(px: float, py: float, bbox: Sequence[float]) -> bool:
    return float(bbox[0]) <= px <= float(bbox[2]) and float(bbox[1]) <= py <= float(bbox[3])


def merge_yolo_and_depth_detections(
    yolo_detections: List[Dict[str, Any]],
    depth_detections: List[Dict[str, Any]],
    iou_threshold: float = 0.18,
) -> List[Dict[str, Any]]:
    """Deduplicate geometric 3D depth craters against YOLO boxes and return merged list.

    Any depth crater overlapping an existing YOLO box (in 2D pixel space or 3D
    rover coordinates) is deduplicated so each physical pothole is emitted once.
    Remaining geometric craters missed by YOLO are appended with
    class_name="depth_hole" and source="depth_geometry".
    """
    merged: List[Dict[str, Any]] = []
    for det in yolo_detections:
        item = dict(det)
        item.setdefault('source', 'yolo')
        merged.append(item)

    for d_det in depth_detections:
        d_box = d_det['bbox_xyxy_px']
        d_ctr = d_det['center_px']
        d_pos = d_det.get('position_rover_m')
        d_rad = float(d_det.get('estimated_radius_m') or 0.25)

        overlaps_yolo = False
        for y_det in merged:
            if y_det.get('source') != 'yolo':
                continue
            y_box = y_det['bbox_xyxy_px']
            y_ctr = y_det['center_px']

            if (
                bbox_iou(d_box, y_box) >= iou_threshold
                or _point_in_bbox(d_ctr[0], d_ctr[1], y_box)
                or _point_in_bbox(y_ctr[0], y_ctr[1], d_box)
            ):
                overlaps_yolo = True
                break

            y_pos = y_det.get('position_rover_m')
            if isinstance(d_pos, dict) and isinstance(y_pos, dict):
                y_rad = float(y_det.get('estimated_radius_m') or 0.25)
                dist_xy = math.hypot(
                    float(d_pos['x']) - float(y_pos['x']),
                    float(d_pos['y']) - float(y_pos['y']),
                )
                if dist_xy <= max(0.45, 0.85 * (d_rad + y_rad)):
                    overlaps_yolo = True
                    break

        if not overlaps_yolo:
            merged.append(d_det)

    return merged


class DepthGeometryDetector:
    """Deterministic 3D depth depression & cliff detector running alongside YOLO."""

    def __init__(
        self,
        min_range_m: float = 0.5,
        max_range_m: float = 5.0,
        min_drop_m: float = 0.06,
        min_radius_m: float = 0.15,
        max_radius_m: float = 2.5,
        stride: int = 4,
        ransac_iterations: int = 48,
        ransac_inlier_threshold_m: float = 0.035,
        min_cluster_pixels: int = 6,
        cliff_void_ratio: float = 0.55,
        cliff_drop_m: float = 0.45,
    ):
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.min_drop_m = float(min_drop_m)
        self.min_radius_m = float(min_radius_m)
        self.max_radius_m = float(max_radius_m)
        self.stride = max(1, int(stride))
        self.ransac_iterations = max(8, int(ransac_iterations))
        self.ransac_inlier_threshold_m = float(ransac_inlier_threshold_m)
        self.min_cluster_pixels = max(3, int(min_cluster_pixels))
        self.cliff_void_ratio = float(cliff_void_ratio)
        self.cliff_drop_m = float(cliff_drop_m)

    def detect(
        self,
        depth_image: Optional[np.ndarray],
        rgb_shape: Tuple[int, int],
        intrinsics: Optional[CameraIntrinsics] = None,
        base_to_optical: Optional[RigidTransform] = None,
        tf_source: str = 'static_params',
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """Detect 3D craters below the local RANSAC ground plane and check for cliffs.

        Returns (detections_list, cliff_detected).
        """
        if depth_image is None or base_to_optical is None:
            return [], False

        depth_img = np.asarray(depth_image, dtype=np.float32)
        if depth_img.ndim != 2 or depth_img.size == 0:
            return [], False

        dh, dw = depth_img.shape
        rgb_h, rgb_w = int(rgb_shape[0]), int(rgb_shape[1])
        if rgb_h <= 0 or rgb_w <= 0:
            rgb_h, rgb_w = dh, dw

        cam_k = (
            CameraIntrinsics.from_hfov(dw, dh)
            if intrinsics is None
            else intrinsics.scaled_to(dw, dh)
        )

        s = self.stride
        d_sub = depth_img[::s, ::s]
        sh, sw = d_sub.shape
        if sh < 4 or sw < 4:
            return [], False

        # 1. Check lower-forward ground band for a cliff / terrain-edge void
        lower_start = int(sh * 0.58)
        lower_band = d_sub[lower_start:, :]
        void_mask = (~np.isfinite(lower_band)) | (lower_band > (self.max_range_m + 3.0))
        cliff_detected = bool(
            lower_band.size > 0
            and (float(np.count_nonzero(void_mask)) / float(lower_band.size)) >= self.cliff_void_ratio
        )

        # 2. Back-project valid pixels within [min_range_m, max_range_m] into base_link
        valid = (
            np.isfinite(d_sub)
            & (d_sub >= self.min_range_m)
            & (d_sub <= self.max_range_m)
        )
        vy, vx = np.nonzero(valid)
        if vy.size < 30:
            return [], cliff_detected

        u_vals = (vx * s).astype(np.float64)
        v_vals = (vy * s).astype(np.float64)
        z_vals = d_sub[vy, vx].astype(np.float64)

        x_cam = (u_vals - cam_k.cx) * z_vals / cam_k.fx
        y_cam = (v_vals - cam_k.cy) * z_vals / cam_k.fy
        pts_cam = np.column_stack((x_cam, y_cam, z_vals))
        pts_rover = base_to_optical.transform_points(pts_cam)

        # Restrict to ground-plausible elevations in base_link
        ground_band = (pts_rover[:, 2] >= -1.8) & (pts_rover[:, 2] <= 0.75) & (pts_rover[:, 0] >= 0.15)
        if int(np.count_nonzero(ground_band)) < 30:
            return [], cliff_detected

        vy = vy[ground_band]
        vx = vx[ground_band]
        pts_cam = pts_cam[ground_band]
        pts_rover = pts_rover[ground_band]

        # 3. Fit robust global ground plane z = a*x + b*y + c via RANSAC
        plane = _fit_plane_ransac(
            pts_rover,
            inlier_threshold_m=self.ransac_inlier_threshold_m,
            iterations=self.ransac_iterations,
        )
        if plane is None:
            return [], cliff_detected

        pa, pb, pc = plane
        z_expected = pa * pts_rover[:, 0] + pb * pts_rover[:, 1] + pc
        drops = z_expected - pts_rover[:, 2]

        # Check for a wide steep drop across the lower band (cliff ahead)
        lower_pts = vy >= lower_start
        if np.any(lower_pts):
            steep_cols = np.unique(vx[lower_pts & (drops >= self.cliff_drop_m)])
            if steep_cols.size >= int(0.45 * sw):
                cliff_detected = True

        # 4. Build subsampled depression mask and find 8-connected clusters
        dep_mask = np.zeros((sh, sw), dtype=bool)
        is_dep = drops >= self.min_drop_m
        if not np.any(is_dep):
            return [], cliff_detected

        dep_mask[vy[is_dep], vx[is_dep]] = True

        # Store grids of base_link & camera coords for fast cluster + local-rim queries
        valid_grid = np.zeros((sh, sw), dtype=bool)
        valid_grid[vy, vx] = True
        rover_grid = np.full((sh, sw, 3), np.nan, dtype=np.float64)
        cam_grid = np.full((sh, sw, 3), np.nan, dtype=np.float64)
        drop_grid = np.zeros((sh, sw), dtype=np.float64)
        rover_grid[vy, vx] = pts_rover
        cam_grid[vy, vx] = pts_cam
        drop_grid[vy, vx] = drops

        num_labels, labels = _connected_components_8(dep_mask)
        if num_labels <= 1:
            return [], cliff_detected

        sx_rgb = float(rgb_w) / float(dw)
        sy_rgb = float(rgb_h) / float(dh)
        detections: List[Dict[str, Any]] = []

        for label_id in range(1, num_labels):
            cy_s, cx_s = np.nonzero(labels == label_id)
            if cy_s.size < self.min_cluster_pixels:
                continue

            c_rover = rover_grid[cy_s, cx_s]
            c_cam = cam_grid[cy_s, cx_s]
            c_drops = drop_grid[cy_s, cx_s]

            # Physical crater footprint in base_link XY
            if cy_s.size >= 16:
                span_x = float(np.percentile(c_rover[:, 0], 96) - np.percentile(c_rover[:, 0], 4))
                span_y = float(np.percentile(c_rover[:, 1], 96) - np.percentile(c_rover[:, 1], 4))
            else:
                span_x = float(np.ptp(c_rover[:, 0]))
                span_y = float(np.ptp(c_rover[:, 1]))

            # Account for crater wall above the min_drop threshold (~15% wider rim)
            radius_m = max(0.5 * span_y, 0.25 * (span_x + span_y)) * 1.12
            if radius_m < self.min_radius_m or radius_m > self.max_radius_m:
                continue

            # Project crater center & front rim rays onto the fitted ground plane
            # so oblique camera grazing angles do not overshoot the true hole opening.
            cam_origin_r = base_to_optical.matrix[:3, 3]
            rot_r = base_to_optical.matrix[:3, :3]

            def _ray_plane_hit(u_px: float, v_px: float, pl_a: float, pl_b: float, pl_c: float):
                d_opt = np.array(
                    [(u_px - cam_k.cx) / cam_k.fx, (v_px - cam_k.cy) / cam_k.fy, 1.0],
                    dtype=np.float64,
                )
                d_base = rot_r @ d_opt
                denom = d_base[2] - pl_a * d_base[0] - pl_b * d_base[1]
                if abs(denom) < 1e-6:
                    return None, None
                s_hit = (pl_a * cam_origin_r[0] + pl_b * cam_origin_r[1] + pl_c - cam_origin_r[2]) / denom
                if not (self.min_range_m * 0.5 <= s_hit <= self.max_range_m * 1.5):
                    return None, None
                pt_cam_hit = d_opt * s_hit
                pt_r_hit = cam_origin_r + s_hit * d_base
                return pt_r_hit, pt_cam_hit

            # Local rim verification around the cluster to reject broad curved hills
            sy0, sy1 = int(cy_s.min()), int(cy_s.max())
            sx0, sx1 = int(cx_s.min()), int(cx_s.max())
            pad = max(3, int(round(0.40 * max(sx1 - sx0 + 1, sy1 - sy0 + 1))))
            ry0, ry1 = max(0, sy0 - pad), min(sh, sy1 + pad + 1)
            rx0, rx1 = max(0, sx0 - pad), min(sw, sx1 + pad + 1)

            ring_valid = valid_grid[ry0:ry1, rx0:rx1] & (~dep_mask[ry0:ry1, rx0:rx1])
            rim_pts_r = rover_grid[ry0:ry1, rx0:rx1][ring_valid]
            rim_pts_c = cam_grid[ry0:ry1, rx0:rx1][ring_valid]

            local_a, local_b, local_c = pa, pb, pc
            deep_floor_z = float(np.percentile(c_rover[:, 2], 25))
            global_drop = float(np.percentile(c_drops, 80))

            local_drop = global_drop
            rim_depth_val = float(np.median(c_cam[:, 2]))
            if rim_pts_r.shape[0] >= 8:
                rim_depth_val = float(np.median(rim_pts_c[:, 2]))
                design = np.column_stack([
                    rim_pts_r[:, 0],
                    rim_pts_r[:, 1],
                    np.ones(rim_pts_r.shape[0], dtype=np.float64),
                ])
                try:
                    rc, _, _, _ = np.linalg.lstsq(design, rim_pts_r[:, 2], rcond=None)
                    local_a, local_b, local_c = float(rc[0]), float(rc[1]), float(rc[2])
                    c_floor_med = np.median(c_rover, axis=0)
                    expected_local_z = float(
                        local_a * c_floor_med[0] + local_b * c_floor_med[1] + local_c
                    )
                except np.linalg.LinAlgError:
                    expected_local_z = float(np.median(rim_pts_r[:, 2]))
                local_drop = expected_local_z - deep_floor_z
                if local_drop < 0.70 * self.min_drop_m:
                    continue

            # Back-project crater opening center & front edge onto the ground plane
            u_center = 0.5 * (sx0 + sx1) * s
            v_center = 0.5 * (sy0 + sy1) * s
            center_r_hit, center_c_hit = _ray_plane_hit(u_center, v_center, local_a, local_b, local_c)
            if center_r_hit is not None and center_c_hit is not None:
                center_r = center_r_hit
                center_c = center_c_hit
            else:
                center_r = np.median(c_rover, axis=0)
                center_c = np.median(c_cam, axis=0)

            front_r_hit, front_c_hit = _ray_plane_hit(u_center, float(sy1 * s), local_a, local_b, local_c)
            if front_r_hit is not None and front_c_hit is not None:
                distance_rover_m = float(math.hypot(front_r_hit[0], front_r_hit[1]))
                distance_camera_m = float(np.linalg.norm(front_c_hit))
            else:
                front_rover_x = max(0.10, float(np.percentile(c_rover[:, 0], 10)))
                distance_rover_m = float(math.hypot(front_rover_x, float(center_r[1])))
                distance_camera_m = float(np.percentile(np.linalg.norm(c_cam, axis=1), 10))

            # Estimate physical opening radius on the ground plane
            left_r, _ = _ray_plane_hit(float(sx0 * s), v_center, local_a, local_b, local_c)
            right_r, _ = _ray_plane_hit(float(sx1 * s), v_center, local_a, local_b, local_c)
            top_r, _ = _ray_plane_hit(u_center, float(sy0 * s), local_a, local_b, local_c)
            if left_r is not None and right_r is not None and top_r is not None and front_r_hit is not None:
                opening_w = float(np.linalg.norm(right_r[:2] - left_r[:2]))
                opening_l = float(np.linalg.norm(top_r[:2] - front_r_hit[:2]))
                radius_m = max(0.5 * opening_w, 0.25 * (opening_w + opening_l)) * 1.08
                if radius_m < self.min_radius_m or radius_m > self.max_radius_m:
                    continue

            center_depth_val = float(np.median(c_cam[:, 2]))
            depth_delta_val = center_depth_val - rim_depth_val
            depression_depth_val = max(local_drop, global_drop)

            # Projected bounding box in RGB image pixels
            bx1 = max(0.0, float(sx0 * s - s) * sx_rgb)
            by1 = max(0.0, float(sy0 * s - s) * sy_rgb)
            bx2 = min(float(rgb_w - 1), float(sx1 * s + s) * sx_rgb)
            by2 = min(float(rgb_h - 1), float(sy1 * s + s) * sy_rgb)
            bbox = [round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)]

            conf = min(
                0.98,
                max(0.65, 0.55 + 0.40 * (depression_depth_val / max(2.2 * self.min_drop_m, 0.05))),
            )

            ver = HoleVerification(
                is_depression=True,
                rim_depth_m=_round_opt(rim_depth_val),
                center_depth_m=_round_opt(center_depth_val),
                depth_delta_m=_round_opt(depth_delta_val),
                depression_depth_m=_round_opt(depression_depth_val),
                valid_rim_samples=int(rim_pts_r.shape[0]),
                valid_center_samples=int(cy_s.size),
            )
            est = DistanceEstimate(
                camera_m=_round_opt(distance_camera_m),
                rover_m=_round_opt(distance_rover_m),
                calibrated=True,
                method=f'depth_geometry_ransac_{tf_source}',
                position_camera_m=_xyz_dict(center_c),
                position_rover_m=_xyz_dict(center_r),
                estimated_radius_m=_round_opt(radius_m),
                hole_verification=ver,
            )

            detections.append({
                'class_id': -1,
                'class_name': 'depth_hole',
                'source': 'depth_geometry',
                'confidence': round(conf, 4),
                'bbox_xyxy_px': bbox,
                'center_px': [
                    round((bbox[0] + bbox[2]) / 2.0, 2),
                    round((bbox[1] + bbox[3]) / 2.0, 2),
                ],
                'distance_camera_m': est.camera_m,
                'distance_rover_m': est.rover_m,
                'position_camera_m': est.position_camera_m,
                'position_rover_m': est.position_rover_m,
                'estimated_radius_m': est.estimated_radius_m,
                'hole_verification': ver.as_dict(),
                'distance': est.as_dict(),
            })

        return detections, cliff_detected


class DistanceEstimator:
    """RGB + Depth pothole distance estimator with RGB-only graceful fallback."""

    def __init__(
        self,
        min_depth_m: float = 0.15,
        max_depth_m: float = 25.0,
        min_depression_m: float = 0.03,
        min_rim_samples: int = 5,
    ):
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.min_depression_m = float(min_depression_m)
        self.min_rim_samples = int(min_rim_samples)

    def estimate(self, bbox_xyxy, image_shape) -> DistanceEstimate:
        """Fallback RGB-only estimate when no depth image is active."""
        return DistanceEstimate(
            camera_m=None,
            rover_m=None,
            calibrated=False,
            method='placeholder',
        )

    def _valid_mask(self, patch: np.ndarray) -> np.ndarray:
        return np.isfinite(patch) & (patch >= self.min_depth_m) & (patch <= self.max_depth_m)

    def _sample_region_points(
        self,
        depth_img: np.ndarray,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (u_coords, v_coords, depth_values) of valid pixels in [y0:y1, x0:x1]."""
        h, w = depth_img.shape[:2]
        y0c, y1c = max(0, min(h, y0)), max(0, min(h, y1))
        x0c, x1c = max(0, min(w, x0)), max(0, min(w, x1))
        if y1c <= y0c or x1c <= x0c:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty
        patch = depth_img[y0c:y1c, x0c:x1c]
        mask = self._valid_mask(patch)
        if not np.any(mask):
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty
        rel_v, rel_u = np.nonzero(mask)
        u_vals = (rel_u + x0c).astype(np.float64)
        v_vals = (rel_v + y0c).astype(np.float64)
        z_vals = patch[rel_v, rel_u].astype(np.float64)
        return u_vals, v_vals, z_vals

    def _backproject_batch(
        self,
        u_vals: np.ndarray,
        v_vals: np.ndarray,
        z_vals: np.ndarray,
        intrinsics: CameraIntrinsics,
    ) -> np.ndarray:
        """Back-project arrays of (u, v, Z) to an (N, 3) array in optical frame."""
        x = (u_vals - intrinsics.cx) * z_vals / intrinsics.fx
        y = (v_vals - intrinsics.cy) * z_vals / intrinsics.fy
        return np.column_stack((x, y, z_vals))

    def estimate_from_depth(
        self,
        bbox_xyxy: Sequence[float],
        rgb_shape: Tuple[int, int],
        depth_image: Optional[np.ndarray],
        intrinsics: Optional[CameraIntrinsics] = None,
        base_to_optical: Optional[RigidTransform] = None,
        tf_source: str = 'static_params',
    ) -> DistanceEstimate:
        """Fuse a 2D bounding box with a synchronized 32FC1 depth image."""
        if depth_image is None:
            return DistanceEstimate(
                camera_m=None,
                rover_m=None,
                calibrated=False,
                method='rgb_only_no_depth',
            )

        depth_img = np.asarray(depth_image, dtype=np.float32)
        if depth_img.ndim != 2 or depth_img.size == 0:
            return DistanceEstimate(
                camera_m=None,
                rover_m=None,
                calibrated=False,
                method='invalid_depth_image',
            )

        dh, dw = depth_img.shape
        rgb_h, rgb_w = int(rgb_shape[0]), int(rgb_shape[1])
        if rgb_h <= 0 or rgb_w <= 0:
            rgb_h, rgb_w = dh, dw

        sx = float(dw) / float(rgb_w)
        sy = float(dh) / float(rgb_h)
        x1 = max(0.0, min(float(dw - 1), float(bbox_xyxy[0]) * sx))
        y1 = max(0.0, min(float(dh - 1), float(bbox_xyxy[1]) * sy))
        x2 = max(0.0, min(float(dw - 1), float(bbox_xyxy[2]) * sx))
        y2 = max(0.0, min(float(dh - 1), float(bbox_xyxy[3]) * sy))

        if x2 <= x1 or y2 <= y1:
            return DistanceEstimate(
                camera_m=None,
                rover_m=None,
                calibrated=False,
                method='degenerate_bbox',
            )

        if intrinsics is None:
            cam_k = CameraIntrinsics.from_hfov(dw, dh)
        else:
            cam_k = intrinsics.scaled_to(dw, dh)

        bw = x2 - x1
        bh = y2 - y1
        outer_pad = max(3, int(round(0.14 * min(bw, bh))))
        inner_band = max(2, int(round(0.12 * min(bw, bh))))

        ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))

        front_u, front_v, front_z = self._sample_region_points(
            depth_img, iy2 - inner_band, iy2 + outer_pad + 1, ix1, ix2 + 1
        )
        top_u, top_v, top_z = self._sample_region_points(
            depth_img, iy1 - outer_pad, iy1 + inner_band + 1, ix1, ix2 + 1
        )
        left_u, left_v, left_z = self._sample_region_points(
            depth_img, iy1, iy2 + 1, ix1 - outer_pad, ix1 + inner_band + 1
        )
        right_u, right_v, right_z = self._sample_region_points(
            depth_img, iy1, iy2 + 1, ix2 - inner_band, ix2 + outer_pad + 1
        )

        outer_u = np.concatenate([front_u, top_u, left_u, right_u])
        outer_v = np.concatenate([front_v, top_v, left_v, right_v])
        outer_z = np.concatenate([front_z, top_z, left_z, right_z])

        cx_pad = int(round(0.28 * bw))
        cy_pad = int(round(0.28 * bh))
        c_x0 = min(ix2, ix1 + cx_pad)
        c_x1 = max(c_x0 + 1, ix2 - cx_pad)
        c_y0 = min(iy2, iy1 + cy_pad)
        c_y1 = max(c_y0 + 1, iy2 - cy_pad)
        center_u, center_v, center_z = self._sample_region_points(
            depth_img, c_y0, c_y1 + 1, c_x0, c_x1 + 1
        )

        if outer_z.size < self.min_rim_samples:
            fb_u, fb_v, fb_z = self._sample_region_points(
                depth_img, iy1, iy2 + 1, ix1, ix2 + 1
            )
            if fb_z.size == 0:
                return DistanceEstimate(
                    camera_m=None,
                    rover_m=None,
                    calibrated=False,
                    method='no_valid_depth_samples',
                    hole_verification=HoleVerification(
                        is_depression=None,
                        rim_depth_m=None,
                        center_depth_m=None,
                        depth_delta_m=None,
                        depression_depth_m=None,
                        valid_rim_samples=int(outer_z.size),
                        valid_center_samples=int(center_z.size),
                    ),
                )
            outer_u, outer_v, outer_z = fb_u, fb_v, fb_z

        if front_z.size >= self.min_rim_samples:
            front_rim_z = float(np.percentile(front_z, 35))
            front_u_ref = float(np.median(front_u))
            front_v_ref = float(np.median(front_v))
            rim_method_tag = 'front_rim'
        else:
            front_rim_z = float(np.median(outer_z))
            front_u_ref = float((x1 + x2) / 2.0)
            front_v_ref = float(y2)
            rim_method_tag = 'outer_rim'

        expected_estimates = []
        if left_z.size >= 3 and right_z.size >= 3:
            expected_estimates.append(0.5 * (float(np.median(left_z)) + float(np.median(right_z))))
        if top_z.size >= 3 and front_z.size >= 3:
            zt = float(np.median(top_z))
            zb = float(np.median(front_z))
            expected_estimates.append(2.0 * zt * zb / (zt + zb))
        if expected_estimates:
            expected_surface_z = float(np.mean(expected_estimates))
        else:
            expected_surface_z = float(np.median(outer_z))

        front_pt_cam = cam_k.backproject(front_u_ref, front_v_ref, front_rim_z)
        center_u_px = (x1 + x2) / 2.0
        center_v_px = (y1 + y2) / 2.0
        hole_center_cam = cam_k.backproject(center_u_px, center_v_px, expected_surface_z)

        distance_camera_m = float(np.linalg.norm(front_pt_cam))
        width_m = (bw * expected_surface_z) / cam_k.fx
        estimated_radius_m = max(0.05, 0.5 * width_m)

        position_rover_dict = None
        distance_rover_m = None
        depression_depth_m = None

        center_depth_val = float(np.median(center_z)) if center_z.size >= 3 else None
        depth_delta_m = (
            (center_depth_val - expected_surface_z)
            if center_depth_val is not None
            else None
        )

        if base_to_optical is not None:
            front_pt_rover = base_to_optical.transform_point(front_pt_cam)
            center_pt_rover = base_to_optical.transform_point(hole_center_cam)
            position_rover_dict = _xyz_dict(center_pt_rover)
            distance_rover_m = float(math.hypot(front_pt_rover[0], front_pt_rover[1]))

            if center_z.size >= 3:
                rim_pts_cam = self._backproject_batch(outer_u, outer_v, outer_z, cam_k)
                rim_pts_rover = base_to_optical.transform_points(rim_pts_cam)

                center_pts_cam = self._backproject_batch(center_u, center_v, center_z, cam_k)
                center_pts_rover = base_to_optical.transform_points(center_pts_cam)
                center_med_rover = np.median(center_pts_rover, axis=0)

                if rim_pts_rover.shape[0] >= 6:
                    design = np.column_stack([
                        rim_pts_rover[:, 0],
                        rim_pts_rover[:, 1],
                        np.ones(rim_pts_rover.shape[0], dtype=np.float64),
                    ])
                    try:
                        coeffs, _, _, _ = np.linalg.lstsq(design, rim_pts_rover[:, 2], rcond=None)
                        expected_center_z_rover = float(
                            coeffs[0] * center_med_rover[0]
                            + coeffs[1] * center_med_rover[1]
                            + coeffs[2]
                        )
                    except np.linalg.LinAlgError:
                        expected_center_z_rover = float(np.median(rim_pts_rover[:, 2]))
                else:
                    expected_center_z_rover = float(np.median(rim_pts_rover[:, 2]))

                depression_depth_m = expected_center_z_rover - float(center_med_rover[2])

        if depression_depth_m is not None:
            is_depression: Optional[bool] = bool(depression_depth_m >= self.min_depression_m)
        elif depth_delta_m is not None:
            is_depression = bool(depth_delta_m >= self.min_depression_m)
        else:
            is_depression = None

        verification = HoleVerification(
            is_depression=is_depression,
            rim_depth_m=_round_opt(expected_surface_z),
            center_depth_m=_round_opt(center_depth_val),
            depth_delta_m=_round_opt(depth_delta_m),
            depression_depth_m=_round_opt(depression_depth_m),
            valid_rim_samples=int(outer_z.size),
            valid_center_samples=int(center_z.size),
        )

        return DistanceEstimate(
            camera_m=_round_opt(distance_camera_m),
            rover_m=_round_opt(distance_rover_m),
            calibrated=True,
            method=f'rgbd_{rim_method_tag}_{tf_source}',
            position_camera_m=_xyz_dict(hole_center_cam),
            position_rover_m=position_rover_dict,
            estimated_radius_m=_round_opt(estimated_radius_m),
            hole_verification=verification,
        )
