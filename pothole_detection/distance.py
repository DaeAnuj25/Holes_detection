"""RGB + Depth pothole distance estimation, 3D localization, and depression verification.

When a synchronized depth image (32FC1 in meters, or converted from 16UC1) is
supplied, this module:
  1. Samples valid (finite, in-range) depth values along the front (bottom in
     image) and outer rim of each detected pothole bounding box to obtain the
     accurate metric distance to the hole's approaching edge.
  2. Samples valid depth values inside the center core of the bounding box and
     compares them against the local rim ground plane (both in optical depth Z
     and in rover base_link vertical height Z) to verify that the detection is
     a true ground depression rather than a flat stain or raised bump.
  3. Back-projects the rim 3D point into camera_optical_frame using camera
     intrinsics and transforms it into the rover base_link frame via ROS 2 tf2
     or a configured static mount transform.

When no depth image is available (e.g., RGB-only testing with
test_image_publisher), the estimator gracefully returns explicit null distances
with calibrated=False so downstream consumers stay safe.
"""
from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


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
        """Fuse a 2D bounding box with a synchronized 32FC1 depth image.

        Parameters
        ----------
        bbox_xyxy : sequence of 4 floats
            [x1, y1, x2, y2] in RGB image pixel coordinates.
        rgb_shape : (height, width)
            Shape of the RGB/grayscale image used for inference.
        depth_image : np.ndarray or None
            2D float32 depth image in meters (NaN/Inf for invalid pixels).
        intrinsics : CameraIntrinsics or None
            Pinhole camera parameters. Defaults to 70 deg HFOV if omitted.
        base_to_optical : RigidTransform or None
            Transform mapping 3D points from camera_optical_frame to base_link.
        tf_source : str
            Label describing transform source ('tf2' or 'static_params').
        """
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

        # Scale bounding box into depth image pixel coordinates if resolutions differ.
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

        # 1. Sample the 4 rim strips around the bounding box perimeter.
        #    Bottom strip = front rim (closest edge to the rover).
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

        # 2. Sample the interior core (central ~45% of bounding box) to inspect depression.
        cx_pad = int(round(0.28 * bw))
        cy_pad = int(round(0.28 * bh))
        c_x0 = min(ix2, ix1 + cx_pad)
        c_x1 = max(c_x0 + 1, ix2 - cx_pad)
        c_y0 = min(iy2, iy1 + cy_pad)
        c_y1 = max(c_y0 + 1, iy2 - cy_pad)
        center_u, center_v, center_z = self._sample_region_points(
            depth_img, c_y0, c_y1 + 1, c_x0, c_x1 + 1
        )

        # Fallback to full box valid pixels if rim is sparse.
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

        # 3. Determine accurate front-rim depth (closest road edge to the rover)
        #    and center-of-hole rim reference depth.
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

        # Expected surface depth at the bbox center (cancels camera pitch tilt).
        # Left & right rims lie at the same image row as center; top & bottom
        # straddle it symmetrically (harmonic mean matches a tilted plane exactly!).
        expected_estimates = []
        if left_z.size >= 3 and right_z.size >= 3:
            expected_estimates.append(0.5 * (float(np.median(left_z)) + float(np.median(right_z))))
        if top_z.size >= 3 and front_z.size >= 3:
            zt = float(np.median(top_z))
            zb = float(np.median(front_z))
            # On a planar ground surface, 1/Z is linear in pixel row v, so the
            # harmonic mean 2*zt*zb/(zt+zb) is the exact planar depth at midpoint!
            expected_estimates.append(2.0 * zt * zb / (zt + zb))
        if expected_estimates:
            expected_surface_z = float(np.mean(expected_estimates))
        else:
            expected_surface_z = float(np.median(outer_z))

        # Back-project front rim reference point (for camera_m) and hole center
        # projected onto the rim surface (for 3D rover navigation coordinates).
        front_pt_cam = cam_k.backproject(front_u_ref, front_v_ref, front_rim_z)
        center_u_px = (x1 + x2) / 2.0
        center_v_px = (y1 + y2) / 2.0
        hole_center_cam = cam_k.backproject(center_u_px, center_v_px, expected_surface_z)

        # Euclidean distance from camera optical center to front/outer rim of hole.
        distance_camera_m = float(np.linalg.norm(front_pt_cam))

        # Estimate physical pothole radius from apparent angular width at rim depth.
        width_m = (bw * expected_surface_z) / cam_k.fx
        estimated_radius_m = max(0.05, 0.5 * width_m)

        # 4. Transform to rover base_link frame if transform is available.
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
            # Distance from rover base_link origin to nearest (front) rim edge on ground plane.
            distance_rover_m = float(math.hypot(front_pt_rover[0], front_pt_rover[1]))

            # Compute true 3D vertical depression in rover frame (z_rim_base - z_center_base).
            # Comparing mean 3D height of opposite rim sides cancels terrain slope cleanly.
            if center_z.size >= 3:
                rim_pts_cam = self._backproject_batch(outer_u, outer_v, outer_z, cam_k)
                rim_pts_rover = base_to_optical.transform_points(rim_pts_cam)

                # Fit a local plane z = a*x + b*y + c to rim points when enough spread exists,
                # so sloped uneven terrain does not fool depression verification.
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

                # Positive depression_depth_m means the hole center is BELOW the surrounding rim.
                depression_depth_m = expected_center_z_rover - float(center_med_rover[2])

        # Verify depression: prefer rover-frame 3D vertical drop when available,
        # otherwise use optical depth delta (center farther than expected rim plane).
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
