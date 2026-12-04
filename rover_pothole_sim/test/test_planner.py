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
        potholes, goal=(24.0, 0.0), max_steps=1800
    )
    assert reached is True, f'Did not reach goal; final pose={pose}'
    assert min_clear > 0.0, f'Rover entered a pothole! min_clearance={min_clear:.3f}m'
    assert saw_avoid is True
    assert slowed is True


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
