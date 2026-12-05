"""ROS 2 autonomous pothole avoidance & waypoint navigation node with
terrain boundary and cliff protection.

Subscribes to:
  * /pothole/detections (std_msgs/msg/String JSON from pothole_detection)
  * /odom               (nav_msgs/msg/Odometry from Gazebo DiffDrive bridge)

Publishes:
  * /cmd_vel                  (geometry_msgs/msg/Twist)
  * /pothole_avoider/status   (std_msgs/msg/String JSON diagnostics)
"""
import json
import math
from typing import List, Tuple

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from .planner import (
    PlannerConfig,
    PotholeAvoidancePlanner,
    RoverPose,
    yaw_from_quaternion,
)


def parse_waypoints_string(raw: str, fallback_x: float, fallback_y: float) -> List[Tuple[float, float]]:
    """Parse semicolon-separated 'x,y;x,y' waypoint string, with single-goal fallback."""
    text = (raw or '').strip()
    if not text:
        return [(float(fallback_x), float(fallback_y))]
    pts: List[Tuple[float, float]] = []
    for token in text.split(';'):
        token = token.strip()
        if not token:
            continue
        parts = [p.strip() for p in token.split(',')]
        if len(parts) != 2:
            raise ValueError('Invalid waypoint "%s"; expected "x,y;x,y"' % token)
        pts.append((float(parts[0]), float(parts[1])))
    return pts or [(float(fallback_x), float(fallback_y))]


class PotholeAvoiderNode(Node):
    def __init__(self):
        super().__init__('pothole_avoider')

        self.declare_parameter('detections_topic', '/pothole/detections')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('status_topic', '/pothole_avoider/status')

        self.declare_parameter('goal_x', 18.0)
        self.declare_parameter('goal_y', 0.0)
        self.declare_parameter('waypoints', '')
        self.declare_parameter('goal_tolerance_m', 0.65)
        self.declare_parameter('control_rate_hz', 20.0)

        self.declare_parameter('max_linear_speed', 0.70)
        self.declare_parameter('min_linear_speed', 0.22)
        self.declare_parameter('max_angular_speed', 0.95)
        self.declare_parameter('safety_margin_m', 0.30)
        self.declare_parameter('lookahead_m', 4.8)
        self.declare_parameter('min_confidence', 0.25)
        self.declare_parameter('require_depression_verification', True)

        # Terrain boundary & cliff protection parameters (defaults: -20.0 to 20.0 m)
        self.declare_parameter('enable_boundary_protection', True)
        self.declare_parameter('min_x', -20.0)
        self.declare_parameter('max_x', 20.0)
        self.declare_parameter('min_y', -20.0)
        self.declare_parameter('max_y', 20.0)
        self.declare_parameter('boundary_margin_m', 1.5)
        self.declare_parameter('boundary_hard_margin_m', 0.50)

        waypoints = parse_waypoints_string(
            str(self.get_parameter('waypoints').value),
            float(self.get_parameter('goal_x').value),
            float(self.get_parameter('goal_y').value),
        )
        cfg = PlannerConfig(
            waypoints=waypoints,
            goal_tolerance_m=float(self.get_parameter('goal_tolerance_m').value),
            max_linear_speed=float(self.get_parameter('max_linear_speed').value),
            min_linear_speed=float(self.get_parameter('min_linear_speed').value),
            max_angular_speed=float(self.get_parameter('max_angular_speed').value),
            safety_margin_m=float(self.get_parameter('safety_margin_m').value),
            lookahead_m=float(self.get_parameter('lookahead_m').value),
            min_confidence=float(self.get_parameter('min_confidence').value),
            require_depression_verification=bool(
                self.get_parameter('require_depression_verification').value
            ),
            enable_boundary_protection=bool(
                self.get_parameter('enable_boundary_protection').value
            ),
            min_x=float(self.get_parameter('min_x').value),
            max_x=float(self.get_parameter('max_x').value),
            min_y=float(self.get_parameter('min_y').value),
            max_y=float(self.get_parameter('max_y').value),
            boundary_margin_m=float(self.get_parameter('boundary_margin_m').value),
            boundary_hard_margin_m=float(
                self.get_parameter('boundary_hard_margin_m').value
            ),
        )
        self.planner = PotholeAvoidancePlanner(cfg)
        self.pose = None
        self.last_odom_time = None
        self.last_tick_time = None
        self.last_logged_state = None
        self.tick_count = 0

        det_topic = str(self.get_parameter('detections_topic').value)
        odom_topic = str(self.get_parameter('odom_topic').value)
        cmd_topic = str(self.get_parameter('cmd_vel_topic').value)
        status_topic = str(self.get_parameter('status_topic').value)

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)
        self.status_pub = self.create_publisher(String, status_topic, 10)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self._odom_callback, 20)
        self.det_sub = self.create_subscription(String, det_topic, self._detections_callback, 10)

        rate_hz = max(1.0, float(self.get_parameter('control_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate_hz, self._control_loop)
        self.get_logger().info(
            'Pothole avoider started. Goal(s)=%s, Bounds=[%.1f..%.1f, %.1f..%.1f], '
            'Detections=%s, Odom=%s -> %s'
            % (
                waypoints,
                cfg.min_x,
                cfg.max_x,
                cfg.min_y,
                cfg.max_y,
                det_topic,
                odom_topic,
                cmd_topic,
            )
        )

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom_callback(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.pose = RoverPose(
            x=float(p.x),
            y=float(p.y),
            yaw=yaw_from_quaternion(q.x, q.y, q.z, q.w),
        )
        self.last_odom_time = self._now_s()

    def _detections_callback(self, msg: String):
        if self.pose is None:
            return
        try:
            payload = json.loads(msg.data)
            detections = payload.get('detections', [])
            cliff_detected = bool(payload.get('cliff_detected', False))
            if isinstance(detections, list):
                self.planner.update_detections(
                    detections,
                    self.pose,
                    self._now_s(),
                    cliff_detected=cliff_detected,
                )
        except (ValueError, json.JSONDecodeError) as exc:
            self.get_logger().warning('Malformed /pothole/detections JSON: %s' % exc)

    def _control_loop(self):
        if self.pose is None:
            return
        now_s = self._now_s()
        dt_s = 0.05 if self.last_tick_time is None else max(0.01, now_s - self.last_tick_time)
        self.last_tick_time = now_s

        cmd = self.planner.compute_command(self.pose, now_s, dt_s=dt_s)
        twist = Twist()
        twist.linear.x = float(cmd.linear_x)
        twist.angular.z = float(cmd.angular_z)
        self.cmd_pub.publish(twist)

        self.tick_count += 1
        if cmd.state != self.last_logged_state or self.tick_count % 40 == 0:
            self.last_logged_state = cmd.state
            b_str = (
                '%.2fm' % cmd.boundary_clearance_m
                if cmd.boundary_clearance_m is not None
                else 'off'
            )
            self.get_logger().info(
                '[%s] pos=(%.2f, %.2f, %.0f deg) goal=%.2fm edge=%s hazards=%d cmd=(v=%.2f, w=%.2f)'
                % (
                    cmd.state,
                    self.pose.x,
                    self.pose.y,
                    math.degrees(self.pose.yaw),
                    cmd.goal_distance_m,
                    b_str,
                    cmd.tracked_potholes,
                    cmd.linear_x,
                    cmd.angular_z,
                )
            )

        status_msg = String()
        status_payload = cmd.as_dict()
        status_payload['pose'] = {
            'x': round(self.pose.x, 3),
            'y': round(self.pose.y, 3),
            'yaw_deg': round(math.degrees(self.pose.yaw), 1),
        }
        status_msg.data = json.dumps(status_payload, separators=(',', ':'))
        self.status_pub.publish(status_msg)

    def destroy_node(self):
        try:
            self.cmd_pub.publish(Twist())
        except Exception:
            pass
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PotholeAvoiderNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
