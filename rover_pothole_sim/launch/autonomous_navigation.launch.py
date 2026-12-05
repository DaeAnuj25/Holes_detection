"""Launch the autonomous pothole avoidance / path planner node."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('detections_topic', default_value='/pothole/detections'),
        DeclareLaunchArgument('odom_topic', default_value='/odom'),
        DeclareLaunchArgument('cmd_vel_topic', default_value='/cmd_vel'),
        DeclareLaunchArgument('goal_x', default_value='18.0'),
        DeclareLaunchArgument('goal_y', default_value='0.0'),
        DeclareLaunchArgument(
            'waypoints',
            default_value='',
            description='Optional semicolon-separated "x,y;x,y" list overriding goal_x/goal_y',
        ),
        DeclareLaunchArgument('goal_tolerance_m', default_value='0.65'),
        DeclareLaunchArgument('max_linear_speed', default_value='0.70'),
        DeclareLaunchArgument('min_linear_speed', default_value='0.22'),
        DeclareLaunchArgument('max_angular_speed', default_value='0.95'),
        DeclareLaunchArgument('safety_margin_m', default_value='0.30'),
        DeclareLaunchArgument('lookahead_m', default_value='4.8'),
        DeclareLaunchArgument('min_confidence', default_value='0.25'),
        DeclareLaunchArgument('require_depression_verification', default_value='true'),
        DeclareLaunchArgument('enable_boundary_protection', default_value='true'),
        DeclareLaunchArgument('min_x', default_value='-20.0'),
        DeclareLaunchArgument('max_x', default_value='20.0'),
        DeclareLaunchArgument('min_y', default_value='-20.0'),
        DeclareLaunchArgument('max_y', default_value='20.0'),
        DeclareLaunchArgument('boundary_margin_m', default_value='1.5'),
        DeclareLaunchArgument('boundary_hard_margin_m', default_value='0.50'),
        Node(
            package='rover_pothole_sim',
            executable='pothole_avoider',
            name='pothole_avoider',
            output='screen',
            parameters=[{
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool
                ),
                'detections_topic': LaunchConfiguration('detections_topic'),
                'odom_topic': LaunchConfiguration('odom_topic'),
                'cmd_vel_topic': LaunchConfiguration('cmd_vel_topic'),
                'goal_x': ParameterValue(
                    LaunchConfiguration('goal_x'), value_type=float
                ),
                'goal_y': ParameterValue(
                    LaunchConfiguration('goal_y'), value_type=float
                ),
                'waypoints': LaunchConfiguration('waypoints'),
                'goal_tolerance_m': ParameterValue(
                    LaunchConfiguration('goal_tolerance_m'), value_type=float
                ),
                'max_linear_speed': ParameterValue(
                    LaunchConfiguration('max_linear_speed'), value_type=float
                ),
                'min_linear_speed': ParameterValue(
                    LaunchConfiguration('min_linear_speed'), value_type=float
                ),
                'max_angular_speed': ParameterValue(
                    LaunchConfiguration('max_angular_speed'), value_type=float
                ),
                'safety_margin_m': ParameterValue(
                    LaunchConfiguration('safety_margin_m'), value_type=float
                ),
                'lookahead_m': ParameterValue(
                    LaunchConfiguration('lookahead_m'), value_type=float
                ),
                'min_confidence': ParameterValue(
                    LaunchConfiguration('min_confidence'), value_type=float
                ),
                'require_depression_verification': ParameterValue(
                    LaunchConfiguration('require_depression_verification'),
                    value_type=bool,
                ),
                'enable_boundary_protection': ParameterValue(
                    LaunchConfiguration('enable_boundary_protection'), value_type=bool
                ),
                'min_x': ParameterValue(
                    LaunchConfiguration('min_x'), value_type=float
                ),
                'max_x': ParameterValue(
                    LaunchConfiguration('max_x'), value_type=float
                ),
                'min_y': ParameterValue(
                    LaunchConfiguration('min_y'), value_type=float
                ),
                'max_y': ParameterValue(
                    LaunchConfiguration('max_y'), value_type=float
                ),
                'boundary_margin_m': ParameterValue(
                    LaunchConfiguration('boundary_margin_m'), value_type=float
                ),
                'boundary_hard_margin_m': ParameterValue(
                    LaunchConfiguration('boundary_hard_margin_m'), value_type=float
                ),
            }],
        ),
    ])
