import json
import math
from pathlib import Path

from rover_pothole_sim.planner import (
    PlannerConfig,
    PotholeAvoidancePlanner,
    RoverPose,
    wrap_angle,
)


def _simulate_rover_through_potholes(potholes, goal=(24.0, 0.0), max_steps=1600):
    """Run a closed-loop kinematic rover simulation with a 70 deg front camera."""
    cfg = PlannerConfig(waypoints=[goal])
    planner = PotholeAvoidancePlanner(cfg)
    pose = RoverPose(x=0.0, y=0.0, yaw=0.0)
    dt = 0.05
    min_clearance = float('inf')
    saw_avoidance = False
    slowed_down = False

    for step in range(max_steps):
        now_s = step * dt
        # Simulate camera detections at 5 Hz (every 4th control step)
        if step % 4 == 0:
            c = math.cos(pose.yaw)
            s = math.sin(pose.yaw)
            dets = []
            for px, py, pr in potholes:
                dx = px - pose.x
                dy = py - pose.y
                bx = dx * c + dy * s
                by = -dx * s + dy * c
                dist = math.hypot(bx, by)
                bearing = abs(math.atan2(by, bx)) if bx > 0 else math.pi
                # Front-mounted camera sees 0.8 m to 6.5 m within +-35 deg HFOV
                if 0.8 <= dist <= 6.5 and bearing <= math.radians(35.0):
                    dets.append({
                        'confidence': 0.90,
                        'position_rover_m': {'x': bx, 'y': by, 'z': -0.14},
                        'distance_rover_m': max(0.2, dist - pr),
                        'estimated_radius_m': pr,
                        'hole_verification': {'is_depression': True, 'depression_depth_m': 0.16},
                    })
            planner.update_detections(dets, pose, now_s)

        cmd = planner.compute_command(pose, now_s, dt_s=dt)
        if cmd.state in ('AVOIDING_LEFT', 'AVOIDING_RIGHT', 'PIVOT_AVOID'):
            saw_avoidance = True
            if cmd.linear_x < cfg.max_linear_speed * 0.9:
                slowed_down = True

        # Integrate differential-drive kinematics
        pose = RoverPose(
            x=pose.x + cmd.linear_x * math.cos(pose.yaw) * dt,
            y=pose.y + cmd.linear_x * math.sin(pose.yaw) * dt,
            yaw=wrap_angle(pose.yaw + cmd.angular_z * dt),
        )

        # Measure physical clearance from rover wheel footprint to every pothole
        for px, py, pr in potholes:
            clearance = math.hypot(pose.x - px, pose.y - py) - (pr + cfg.rover_half_width_m)
            min_clearance = min(min_clearance, clearance)

        if cmd.state == 'GOAL_REACHED':
            return True, pose, min_clearance, saw_avoidance, slowed_down

    return False, pose, min_clearance, saw_avoidance, slowed_down


def test_single_centered_pothole_avoidance_and_resume():
    reached, pose, min_clear, saw_avoid, slowed = _simulate_rover_through_potholes(
        [(5.0, 0.0, 0.50)], goal=(12.0, 0.0)
    )
    assert reached is True
    assert min_clear > 0.05, f'Rover clipped pothole! min_clearance={min_clear:.3f}m'
    assert saw_avoid is True
    assert slowed is True
    assert math.hypot(pose.x - 12.0, pose.y) < 0.75


def test_full_generated_terrain_pothole_field_navigation():
    gt_path = Path(__file__).resolve().parents[1] / 'worlds' / 'pothole_ground_truth.json'
    gt = json.loads(gt_path.read_text(encoding='utf-8'))
    potholes = [
        (p['x'], p['y'], max(p['radius_x'], p['radius_y']))
        for p in gt['potholes']
    ]
    reached, pose, min_clear, saw_avoid, slowed = _simulate_rover_through_potholes(
        potholes, goal=(18.0, 0.0), max_steps=1600
    )
    assert reached is True, f'Did not reach goal; final pose={pose}'
    assert min_clear > 0.0, f'Rover entered a pothole! min_clearance={min_clear:.3f}m'
    assert saw_avoid is True
    assert slowed is True


def test_boundary_protection_prevents_driving_off_terrain_edge():
    cfg = PlannerConfig(
        waypoints=[(25.0, 0.0)],  # Goal intentionally beyond max_x=10.0
        min_x=-10.0,
        max_x=10.0,
        min_y=-8.0,
        max_y=8.0,
        boundary_margin_m=1.5,
        boundary_hard_margin_m=0.5,
    )
    planner = PotholeAvoidancePlanner(cfg)
    pose = RoverPose(x=6.0, y=0.0, yaw=0.0)
    dt = 0.05
    max_x_reached = pose.x
    saw_boundary_state = False

    for step in range(400):
        cmd = planner.compute_command(pose, now_s=step * dt, dt_s=dt)
        if cmd.state in ('BOUNDARY_AVOID', 'BOUNDARY_TURN', 'BOUNDARY_STOP'):
            saw_boundary_state = True
        pose = RoverPose(
            x=pose.x + cmd.linear_x * math.cos(pose.yaw) * dt,
            y=pose.y + cmd.linear_x * math.sin(pose.yaw) * dt,
            yaw=wrap_angle(pose.yaw + cmd.angular_z * dt),
        )
        max_x_reached = max(max_x_reached, pose.x)

    assert saw_boundary_state is True
    assert max_x_reached < cfg.max_x - 0.15, f'Rover crossed terrain edge: x={max_x_reached:.2f}'


def test_cliff_detection_stops_forward_motion_and_pivots():
    planner = PotholeAvoidancePlanner(PlannerConfig(waypoints=[(15.0, 0.0)]))
    pose = RoverPose(x=5.0, y=0.0, yaw=0.0)
    planner.prev_linear = 0.6
    planner.update_detections([], pose, now_s=1.0, cliff_detected=True)
    cmd = planner.compute_command(pose, now_s=1.05, dt_s=0.05)
    assert cmd.state == 'CLIFF_AVOID'
    assert cmd.cliff_active is True
    assert cmd.linear_x < 0.6
    assert abs(cmd.angular_z) > 0.0


def test_depth_geometry_detections_avoided_identically_to_yolo():
    planner = PotholeAvoidancePlanner(PlannerConfig(waypoints=[(12.0, 0.0)]))
    pose = RoverPose(x=0.0, y=0.0, yaw=0.0)
    accepted = planner.update_detections([
        {
            'class_id': -1,
            'class_name': 'depth_hole',
            'source': 'depth_geometry',
            'confidence': 0.88,
            'position_rover_m': {'x': 2.8, 'y': 0.0, 'z': -0.32},
            'distance_rover_m': 2.25,
            'estimated_radius_m': 0.55,
            'hole_verification': {'is_depression': True, 'depression_depth_m': 0.19},
        }
    ], pose, now_s=1.0)
    assert accepted == 1
    cmd = planner.compute_command(pose, now_s=1.05, dt_s=0.05)
    assert cmd.state in ('AVOIDING_LEFT', 'AVOIDING_RIGHT')
    assert abs(cmd.angular_z) > 0.05


def test_flat_false_positives_ignored_when_depression_verification_required():
    planner = PotholeAvoidancePlanner(PlannerConfig(require_depression_verification=True))
    pose = RoverPose(0.0, 0.0, 0.0)
    accepted = planner.update_detections([
        {
            'confidence': 0.95,
            'position_rover_m': {'x': 2.5, 'y': 0.0, 'z': -0.14},
            'estimated_radius_m': 0.4,
            'hole_verification': {'is_depression': False, 'depression_depth_m': 0.0},
        }
    ], pose, now_s=1.0)
    assert accepted == 0
    assert len(planner.hazards) == 0


def test_multi_waypoint_progression():
    cfg = PlannerConfig(waypoints=[(3.0, 0.0), (6.0, 2.0)])
    planner = PotholeAvoidancePlanner(cfg)
    cmd1 = planner.compute_command(RoverPose(2.9, 0.0, 0.0), now_s=1.0)
    assert cmd1.active_waypoint_index == 1
    assert cmd1.state != 'GOAL_REACHED'
    cmd2 = planner.compute_command(RoverPose(5.9, 2.0, 0.0), now_s=2.0)
    assert cmd2.state == 'GOAL_REACHED'
    assert cmd2.linear_x == 0.0 and cmd2.angular_z == 0.0
