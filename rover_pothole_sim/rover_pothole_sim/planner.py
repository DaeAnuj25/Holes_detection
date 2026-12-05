"""Autonomous pothole hazard tracker, terrain boundary/cliff guard, and
multi-heading safe path planner.

Pure-Python module (no ROS dependency) so the planning math can be thoroughly
unit-tested in closed-loop simulations independently of ROS 2 / Gazebo.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """Extract yaw angle (radians) around +Z from a quaternion."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


@dataclass
class RoverPose:
    """2D rover pose in odom frame."""

    x: float
    y: float
    yaw: float


@dataclass
class TrackedPothole:
    """Pothole tracked in odom frame so the rover remembers it while passing."""

    x: float
    y: float
    radius_m: float
    last_seen_s: float
    confidence: float = 0.0
    hits: int = 1


@dataclass
class PlannerConfig:
    """Tunable parameters for autonomous pothole avoidance & boundary safety."""

    waypoints: List[Tuple[float, float]] = field(default_factory=lambda: [(18.0, 0.0)])
    goal_tolerance_m: float = 0.65

    # Rover geometry & clearance margins
    rover_half_width_m: float = 0.31
    rover_half_length_m: float = 0.34
    safety_margin_m: float = 0.30
    min_pothole_radius_m: float = 0.28
    max_pothole_radius_m: float = 1.40

    # Detection filtering & odom-frame hazard memory
    min_confidence: float = 0.25
    require_depression_verification: bool = True
    max_detection_range_m: float = 8.0
    merge_distance_m: float = 0.75
    hazard_ttl_s: float = 30.0
    forget_distance_m: float = 12.0

    # Terrain boundary & cliff protection
    enable_boundary_protection: bool = True
    min_x: float = -20.0
    max_x: float = 20.0
    min_y: float = -20.0
    max_y: float = 20.0
    boundary_margin_m: float = 1.5
    boundary_hard_margin_m: float = 0.50
    cliff_hold_s: float = 0.8

    # Multi-heading path evaluation
    lookahead_m: float = 4.8
    clearance_buffer_m: float = 0.90
    goal_weight: float = 1.6
    hysteresis_weight: float = 0.50

    # Velocity & slew-rate limits
    max_linear_speed: float = 0.70
    min_linear_speed: float = 0.22
    max_angular_speed: float = 0.95
    angular_gain: float = 1.35
    slowdown_distance_m: float = 3.5
    pivot_angle_rad: float = 1.05
    max_linear_accel: float = 1.0
    max_angular_accel: float = 2.0


@dataclass
class PlannerCommand:
    """Velocity command and diagnostic state emitted each control tick."""

    linear_x: float
    angular_z: float
    state: str
    goal_distance_m: float
    active_waypoint_index: int
    tracked_potholes: int
    nearest_pothole_m: Optional[float]
    chosen_heading_deg: float
    boundary_clearance_m: Optional[float] = None
    cliff_active: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            'linear_x': round(self.linear_x, 3),
            'angular_z': round(self.angular_z, 3),
            'state': self.state,
            'goal_distance_m': round(self.goal_distance_m, 3),
            'active_waypoint_index': self.active_waypoint_index,
            'tracked_potholes': self.tracked_potholes,
            'nearest_pothole_m': (
                round(self.nearest_pothole_m, 3)
                if self.nearest_pothole_m is not None
                else None
            ),
            'chosen_heading_deg': round(self.chosen_heading_deg, 1),
            'boundary_clearance_m': (
                round(self.boundary_clearance_m, 3)
                if self.boundary_clearance_m is not None
                else None
            ),
            'cliff_active': bool(self.cliff_active),
        }


class PotholeAvoidancePlanner:
    """Maintains an odom-frame pothole map and plans safe steering commands."""

    def __init__(self, config: Optional[PlannerConfig] = None):
        self.cfg = config or PlannerConfig()
        if not self.cfg.waypoints:
            self.cfg.waypoints = [(18.0, 0.0)]
        self.hazards: List[TrackedPothole] = []
        self.waypoint_index: int = 0
        self.prev_steer_rad: float = 0.0
        self.prev_linear: float = 0.0
        self.prev_angular: float = 0.0
        self.goal_reached: bool = False
        self.last_cliff_time_s: Optional[float] = None

    def reset_waypoints(self, waypoints: Sequence[Tuple[float, float]]) -> None:
        self.cfg.waypoints = [(float(x), float(y)) for x, y in waypoints]
        self.waypoint_index = 0
        self.goal_reached = False

    def update_cliff_status(self, cliff_detected: bool, now_s: float) -> None:
        """Record whether the depth sensor detected a cliff/terrain-edge void ahead."""
        if cliff_detected:
            self.last_cliff_time_s = float(now_s)

    def _boundary_clearance(self, wx: float, wy: float) -> float:
        """Signed inward distance to nearest map edge (negative if outside bounds)."""
        return min(
            wx - self.cfg.min_x,
            self.cfg.max_x - wx,
            wy - self.cfg.min_y,
            self.cfg.max_y - wy,
        )

    def _inward_heading_error(self, pose: RoverPose) -> float:
        """Relative angle in rover frame pointing back toward the safe arena interior."""
        cx = 0.5 * (self.cfg.min_x + self.cfg.max_x)
        cy = 0.5 * (self.cfg.min_y + self.cfg.max_y)
        return wrap_angle(math.atan2(cy - pose.y, cx - pose.x) - pose.yaw)

    def update_detections(
        self,
        detections: Sequence[Dict[str, Any]],
        pose: RoverPose,
        now_s: float,
        cliff_detected: bool = False,
    ) -> int:
        """Ingest detections from /pothole/detections JSON and merge into odom memory.

        Accepts both YOLO detections and geometric 3D depth_hole detections.
        Returns the number of accepted detections in this batch.
        """
        self.update_cliff_status(cliff_detected, now_s)

        accepted = 0
        c = math.cos(pose.yaw)
        s = math.sin(pose.yaw)

        for det in detections:
            conf = float(det.get('confidence', 0.0) or 0.0)
            if conf < self.cfg.min_confidence:
                continue

            ver = det.get('hole_verification')
            if self.cfg.require_depression_verification and isinstance(ver, dict):
                if ver.get('is_depression') is False:
                    continue

            pos = det.get('position_rover_m')
            if not isinstance(pos, dict):
                continue
            xr = pos.get('x')
            yr = pos.get('y')
            if xr is None or yr is None:
                continue
            xr = float(xr)
            yr = float(yr)
            if not (math.isfinite(xr) and math.isfinite(yr)):
                continue

            dist_r = math.hypot(xr, yr)
            if xr < 0.05 or dist_r > self.cfg.max_detection_range_m:
                continue

            raw_rad = det.get('estimated_radius_m')
            radius = (
                float(raw_rad)
                if raw_rad is not None and math.isfinite(float(raw_rad))
                else self.cfg.min_pothole_radius_m
            )
            radius = max(
                self.cfg.min_pothole_radius_m,
                min(self.cfg.max_pothole_radius_m, radius),
            )

            # Transform rover-frame (xr, yr) into odom frame
            wx = pose.x + xr * c - yr * s
            wy = pose.y + xr * s + yr * c

            self._merge_hazard(wx, wy, radius, conf, now_s)
            accepted += 1

        self._prune_hazards(pose, now_s)
        return accepted

    def _merge_hazard(
        self, wx: float, wy: float, radius: float, confidence: float, now_s: float
    ) -> None:
        best_idx = None
        best_dist = float('inf')
        for idx, h in enumerate(self.hazards):
            d = math.hypot(wx - h.x, wy - h.y)
            thresh = max(self.cfg.merge_distance_m, 0.7 * (h.radius_m + radius))
            if d <= thresh and d < best_dist:
                best_dist = d
                best_idx = idx

        if best_idx is not None:
            h = self.hazards[best_idx]
            alpha = 0.35
            h.x = (1.0 - alpha) * h.x + alpha * wx
            h.y = (1.0 - alpha) * h.y + alpha * wy
            h.radius_m = max(h.radius_m * 0.92, radius)
            h.confidence = max(h.confidence, confidence)
            h.last_seen_s = now_s
            h.hits += 1
        else:
            self.hazards.append(
                TrackedPothole(
                    x=wx,
                    y=wy,
                    radius_m=radius,
                    last_seen_s=now_s,
                    confidence=confidence,
                    hits=1,
                )
            )

    def _prune_hazards(self, pose: RoverPose, now_s: float) -> None:
        kept = []
        for h in self.hazards:
            dist = math.hypot(h.x - pose.x, h.y - pose.y)
            age = now_s - h.last_seen_s
            if dist > self.cfg.forget_distance_m:
                continue
            if age > self.cfg.hazard_ttl_s and dist > 3.5:
                continue
            kept.append(h)
        self.hazards = kept

    def compute_command(
        self, pose: RoverPose, now_s: float, dt_s: float = 0.05
    ) -> PlannerCommand:
        """Compute smooth, pothole-safe and boundary-safe (linear_x, angular_z) command."""
        self._prune_hazards(pose, now_s)
        dt = max(0.005, min(0.5, float(dt_s)))

        curr_bound_clear = (
            self._boundary_clearance(pose.x, pose.y)
            if self.cfg.enable_boundary_protection
            else None
        )
        cliff_active = bool(
            self.last_cliff_time_s is not None
            and (now_s - self.last_cliff_time_s) <= self.cfg.cliff_hold_s
        )

        if self.goal_reached or self.waypoint_index >= len(self.cfg.waypoints):
            return self._emit_stop('GOAL_REACHED', 0.0, None, curr_bound_clear, cliff_active)

        gx, gy = self.cfg.waypoints[self.waypoint_index]
        d_goal = math.hypot(gx - pose.x, gy - pose.y)

        while d_goal <= self.cfg.goal_tolerance_m:
            self.waypoint_index += 1
            if self.waypoint_index >= len(self.cfg.waypoints):
                self.goal_reached = True
                return self._emit_stop('GOAL_REACHED', 0.0, None, curr_bound_clear, cliff_active)
            gx, gy = self.cfg.waypoints[self.waypoint_index]
            d_goal = math.hypot(gx - pose.x, gy - pose.y)

        # 1. Immediate cliff/void safeguard: stop forward motion and turn inward.
        if cliff_active:
            inward_err = self._inward_heading_error(pose) if self.cfg.enable_boundary_protection else math.radians(60.0)
            turn_dir = 1.0 if inward_err >= 0.0 else -1.0
            target_ang = turn_dir * min(self.cfg.max_angular_speed, 0.75)
            return self._apply_slew_and_return(
                target_lin=0.0,
                target_ang=target_ang,
                dt=dt,
                state='CLIFF_AVOID',
                d_goal=d_goal,
                nearest_dist=None,
                chosen_delta=inward_err,
                bound_clear=curr_bound_clear,
                cliff_active=True,
            )

        # 2. Hard terrain boundary protection: if at or beyond the hard safety
        #    margin and not pointing inward, stop forward travel and pivot inward.
        if (
            self.cfg.enable_boundary_protection
            and curr_bound_clear is not None
            and curr_bound_clear <= self.cfg.boundary_hard_margin_m
        ):
            inward_err = self._inward_heading_error(pose)
            if abs(inward_err) > math.radians(38.0):
                target_ang = max(
                    -self.cfg.max_angular_speed,
                    min(self.cfg.max_angular_speed, self.cfg.angular_gain * inward_err),
                )
                return self._apply_slew_and_return(
                    target_lin=0.0,
                    target_ang=target_ang,
                    dt=dt,
                    state='BOUNDARY_TURN',
                    d_goal=d_goal,
                    nearest_dist=None,
                    chosen_delta=inward_err,
                    bound_clear=curr_bound_clear,
                    cliff_active=False,
                )

        theta_goal = math.atan2(gy - pose.y, gx - pose.x)
        alpha_goal = wrap_angle(theta_goal - pose.yaw)

        # Transform tracked potholes into rover body frame
        c = math.cos(pose.yaw)
        s = math.sin(pose.yaw)
        local_hazards: List[Tuple[float, float, float]] = []
        nearest_dist: Optional[float] = None
        nearest_forward_dist: Optional[float] = None

        for h in self.hazards:
            dx = h.x - pose.x
            dy = h.y - pose.y
            bx = dx * c + dy * s
            by = -dx * s + dy * c
            r_safe = (
                h.radius_m + self.cfg.rover_half_width_m + self.cfg.safety_margin_m
            )
            dist = math.hypot(bx, by)
            if nearest_dist is None or dist < nearest_dist:
                nearest_dist = dist

            if bx >= -(self.cfg.rover_half_length_m + h.radius_m + 0.15):
                local_hazards.append((bx, by, r_safe))
                if bx > -0.15 and abs(by) < (r_safe + 0.75):
                    edge_dist = max(0.0, dist - h.radius_m)
                    if nearest_forward_dist is None or edge_dist < nearest_forward_dist:
                        nearest_forward_dist = edge_dist

        # Evaluate candidate relative steering headings in [-84 deg, +84 deg]
        candidates = [math.radians(deg) for deg in range(-84, 85, 4)]
        clamped_goal = max(-math.radians(84), min(math.radians(84), alpha_goal))
        candidates.append(clamped_goal)

        lookahead = min(max(d_goal, 1.5), self.cfg.lookahead_m)
        best_delta = clamped_goal
        best_cost = float('inf')
        best_clear = True
        best_bound_violation = False

        for delta in candidates:
            ux = math.cos(delta)
            uy = math.sin(delta)
            cost = (
                self.cfg.goal_weight * abs(wrap_angle(delta - alpha_goal))
                + self.cfg.hysteresis_weight * abs(wrap_angle(delta - self.prev_steer_rad))
            )
            if delta < 0.0:
                cost += 0.015

            path_clear = True
            for bx, by, r_safe in local_hazards:
                proj = max(0.0, min(lookahead, bx * ux + by * uy))
                d_ray = math.hypot(bx - proj * ux, by - proj * uy)
                clearance = d_ray - r_safe
                if clearance < 0.0:
                    path_clear = False
                    cost += 120.0 + 95.0 * (-clearance) + 35.0 / (proj + 0.4)
                elif clearance < self.cfg.clearance_buffer_m:
                    ratio = (self.cfg.clearance_buffer_m - clearance) / self.cfg.clearance_buffer_m
                    cost += 4.5 * (ratio * ratio)

            # Evaluate terrain boundary clearance along the candidate lookahead ray
            bound_viol = False
            if self.cfg.enable_boundary_protection:
                world_heading = pose.yaw + delta
                wx_dir = math.cos(world_heading)
                wy_dir = math.sin(world_heading)
                min_ray_bound = float('inf')
                for frac in (0.25, 0.5, 0.75, 1.0):
                    ray_len = lookahead * frac
                    wx = pose.x + ray_len * wx_dir
                    wy = pose.y + ray_len * wy_dir
                    min_ray_bound = min(min_ray_bound, self._boundary_clearance(wx, wy))
                if min_ray_bound < self.cfg.boundary_hard_margin_m:
                    path_clear = False
                    bound_viol = True
                    cost += 180.0 + 140.0 * (self.cfg.boundary_hard_margin_m - min_ray_bound)
                elif min_ray_bound < self.cfg.boundary_margin_m:
                    span = max(0.1, self.cfg.boundary_margin_m - self.cfg.boundary_hard_margin_m)
                    ratio = (self.cfg.boundary_margin_m - min_ray_bound) / span
                    cost += 14.0 * (ratio * ratio)

            if cost < best_cost:
                best_cost = cost
                best_delta = delta
                best_clear = path_clear
                best_bound_violation = bound_viol

        goal_ray_hits_boundary = False
        if self.cfg.enable_boundary_protection:
            gh = pose.yaw + clamped_goal
            for frac in (0.25, 0.5, 0.75, 1.0):
                rl = lookahead * frac
                if self._boundary_clearance(
                    pose.x + rl * math.cos(gh), pose.y + rl * math.sin(gh)
                ) < self.cfg.boundary_margin_m:
                    goal_ray_hits_boundary = True
                    break

        target_ang = max(
            -self.cfg.max_angular_speed,
            min(self.cfg.max_angular_speed, self.cfg.angular_gain * best_delta),
        )

        # Check if goal lies outside safe bounds and rover is already at the soft edge
        goal_outside_bounds = (
            self.cfg.enable_boundary_protection
            and self._boundary_clearance(gx, gy) < self.cfg.boundary_hard_margin_m
        )
        if (
            goal_outside_bounds
            and curr_bound_clear is not None
            and curr_bound_clear <= self.cfg.boundary_margin_m
            and best_bound_violation
        ):
            return self._emit_stop('BOUNDARY_STOP', d_goal, nearest_dist, curr_bound_clear, False)

        # Modulate forward speed: slow down near potholes, boundaries, sharp turns, and goal
        if not best_clear and nearest_forward_dist is not None and nearest_forward_dist < 0.65:
            target_lin = 0.0
            state = 'PIVOT_AVOID'
        elif abs(best_delta) >= self.cfg.pivot_angle_rad:
            target_lin = 0.0
            state = 'PIVOT_AVOID'
        else:
            turn_factor = max(0.25, math.cos(best_delta))
            prox_factor = 1.0
            if nearest_forward_dist is not None and nearest_forward_dist < self.cfg.slowdown_distance_m:
                t = max(
                    0.0,
                    min(
                        1.0,
                        (nearest_forward_dist - 0.6)
                        / max(0.5, self.cfg.slowdown_distance_m - 0.6),
                    ),
                )
                min_ratio = self.cfg.min_linear_speed / max(self.cfg.max_linear_speed, 1e-3)
                prox_factor = min_ratio + (1.0 - min_ratio) * t

            # Boundary proximity slowdown when approaching edge buffer
            bound_factor = 1.0
            if (
                curr_bound_clear is not None
                and curr_bound_clear < self.cfg.boundary_margin_m
            ):
                span = max(0.2, self.cfg.boundary_margin_m - self.cfg.boundary_hard_margin_m)
                bt = max(0.0, min(1.0, (curr_bound_clear - self.cfg.boundary_hard_margin_m) / span))
                min_ratio = self.cfg.min_linear_speed / max(self.cfg.max_linear_speed, 1e-3)
                bound_factor = min_ratio + (1.0 - min_ratio) * bt

            goal_factor = (
                min(1.0, max(0.30, d_goal / 1.2))
                if self.waypoint_index == len(self.cfg.waypoints) - 1
                else 1.0
            )
            target_lin = (
                self.cfg.max_linear_speed
                * turn_factor
                * min(prox_factor, bound_factor)
                * goal_factor
            )
            target_lin = max(
                self.cfg.min_linear_speed * 0.6,
                min(self.cfg.max_linear_speed, target_lin),
            )

            avoidance_diff = wrap_angle(best_delta - alpha_goal)
            if (
                (
                    (curr_bound_clear is not None and curr_bound_clear < self.cfg.boundary_margin_m)
                    or (goal_ray_hits_boundary and not local_hazards)
                )
                and abs(avoidance_diff) > math.radians(10.0)
            ):
                state = 'BOUNDARY_AVOID'
            elif abs(avoidance_diff) > math.radians(10.0):
                state = 'AVOIDING_LEFT' if avoidance_diff > 0.0 else 'AVOIDING_RIGHT'
            else:
                state = 'CRUISING'

        return self._apply_slew_and_return(
            target_lin=target_lin,
            target_ang=target_ang,
            dt=dt,
            state=state,
            d_goal=d_goal,
            nearest_dist=nearest_dist,
            chosen_delta=best_delta,
            bound_clear=curr_bound_clear,
            cliff_active=False,
        )

    def _apply_slew_and_return(
        self,
        target_lin: float,
        target_ang: float,
        dt: float,
        state: str,
        d_goal: float,
        nearest_dist: Optional[float],
        chosen_delta: float,
        bound_clear: Optional[float],
        cliff_active: bool,
    ) -> PlannerCommand:
        max_dv = self.cfg.max_linear_accel * dt
        max_dw = self.cfg.max_angular_accel * dt
        if target_lin == 0.0 and state in ('CLIFF_AVOID', 'BOUNDARY_TURN'):
            # Faster braking when protecting against terrain edge / cliff
            cmd_lin = max(0.0, self.prev_linear - 2.5 * max_dv)
        else:
            cmd_lin = self.prev_linear + max(-max_dv, min(max_dv, target_lin - self.prev_linear))
        cmd_ang = self.prev_angular + max(-max_dw, min(max_dw, target_ang - self.prev_angular))

        self.prev_steer_rad = chosen_delta
        self.prev_linear = cmd_lin
        self.prev_angular = cmd_ang

        return PlannerCommand(
            linear_x=cmd_lin,
            angular_z=cmd_ang,
            state=state,
            goal_distance_m=d_goal,
            active_waypoint_index=self.waypoint_index,
            tracked_potholes=len(self.hazards),
            nearest_pothole_m=nearest_dist,
            chosen_heading_deg=math.degrees(chosen_delta),
            boundary_clearance_m=bound_clear,
            cliff_active=cliff_active,
        )

    def _emit_stop(
        self,
        state: str,
        goal_distance_m: float,
        nearest_pothole_m: Optional[float],
        boundary_clearance_m: Optional[float] = None,
        cliff_active: bool = False,
    ) -> PlannerCommand:
        self.prev_linear = 0.0
        self.prev_angular = 0.0
        return PlannerCommand(
            linear_x=0.0,
            angular_z=0.0,
            state=state,
            goal_distance_m=goal_distance_m,
            active_waypoint_index=self.waypoint_index,
            tracked_potholes=len(self.hazards),
            nearest_pothole_m=nearest_pothole_m,
            chosen_heading_deg=0.0,
            boundary_clearance_m=boundary_clearance_m,
            cliff_active=cliff_active,
        )
