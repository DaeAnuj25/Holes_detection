from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('image_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('depth_topic', default_value='/camera/depth/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/camera_info'),
        DeclareLaunchArgument('detections_topic', default_value='/pothole/detections'),
        DeclareLaunchArgument('model_path', default_value=''),
        DeclareLaunchArgument('confidence_threshold', default_value='0.25'),
        DeclareLaunchArgument('dashboard_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('dashboard_port', default_value='8080'),
        DeclareLaunchArgument('sync_slop_s', default_value='0.15'),
        DeclareLaunchArgument('depth_timeout_s', default_value='1.5'),
        DeclareLaunchArgument('min_depression_m', default_value='0.03'),
        DeclareLaunchArgument('enable_depth_geometry_detector', default_value='true'),
        DeclareLaunchArgument('depth_hole_min_drop_m', default_value='0.12'),
        DeclareLaunchArgument('depth_hole_min_radius_m', default_value='0.15'),
        DeclareLaunchArgument('depth_hole_max_radius_m', default_value='2.5'),
        DeclareLaunchArgument('depth_hole_min_range_m', default_value='0.5'),
        DeclareLaunchArgument('depth_hole_max_range_m', default_value='5.0'),
        DeclareLaunchArgument('depth_hole_stride', default_value='4'),
        DeclareLaunchArgument('base_frame', default_value='base_link'),
        DeclareLaunchArgument('camera_frame', default_value='camera_link'),
        DeclareLaunchArgument('camera_optical_frame', default_value='camera_optical_frame'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(
            package='pothole_detection',
            executable='pothole_detector',
            name='pothole_detector',
            output='screen',
            parameters=[{
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool
                ),
                'image_topic': LaunchConfiguration('image_topic'),
                'depth_topic': LaunchConfiguration('depth_topic'),
                'camera_info_topic': LaunchConfiguration('camera_info_topic'),
                'detections_topic': LaunchConfiguration('detections_topic'),
                'model_path': LaunchConfiguration('model_path'),
                'confidence_threshold': ParameterValue(
                    LaunchConfiguration('confidence_threshold'), value_type=float
                ),
                'dashboard_host': LaunchConfiguration('dashboard_host'),
                'dashboard_port': ParameterValue(
                    LaunchConfiguration('dashboard_port'), value_type=int
                ),
                'sync_slop_s': ParameterValue(
                    LaunchConfiguration('sync_slop_s'), value_type=float
                ),
                'depth_timeout_s': ParameterValue(
                    LaunchConfiguration('depth_timeout_s'), value_type=float
                ),
                'min_depression_m': ParameterValue(
                    LaunchConfiguration('min_depression_m'), value_type=float
                ),
                'enable_depth_geometry_detector': ParameterValue(
                    LaunchConfiguration('enable_depth_geometry_detector'), value_type=bool
                ),
                'depth_hole_min_drop_m': ParameterValue(
                    LaunchConfiguration('depth_hole_min_drop_m'), value_type=float
                ),
                'depth_hole_min_radius_m': ParameterValue(
                    LaunchConfiguration('depth_hole_min_radius_m'), value_type=float
                ),
                'depth_hole_max_radius_m': ParameterValue(
                    LaunchConfiguration('depth_hole_max_radius_m'), value_type=float
                ),
                'depth_hole_min_range_m': ParameterValue(
                    LaunchConfiguration('depth_hole_min_range_m'), value_type=float
                ),
                'depth_hole_max_range_m': ParameterValue(
                    LaunchConfiguration('depth_hole_max_range_m'), value_type=float
                ),
                'depth_hole_stride': ParameterValue(
                    LaunchConfiguration('depth_hole_stride'), value_type=int
                ),
                'base_frame': LaunchConfiguration('base_frame'),
                'camera_frame': LaunchConfiguration('camera_frame'),
                'camera_optical_frame': LaunchConfiguration('camera_optical_frame'),
            }],
        ),
    ])
