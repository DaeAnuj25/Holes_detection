"""Launch Gazebo Harmonic uneven pothole terrain simulation + 4-wheel RGB-D rover."""
import json
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _default_spawn_z(pkg_share: str) -> str:
    gt_path = Path(pkg_share) / 'worlds' / 'pothole_ground_truth.json'
    if gt_path.is_file():
        try:
            data = json.loads(gt_path.read_text(encoding='utf-8'))
            return f'{float(data.get("spawn_ground_z", 0.0)) + 0.08:.3f}'
        except Exception:
            pass
    return '0.08'


def _launch_setup(context, *args, **kwargs):
    pkg_share = get_package_share_directory('rover_pothole_sim')
    ros_gz_sim_share = get_package_share_directory('ros_gz_sim')

    world_path = LaunchConfiguration('world').perform(context)
    headless = LaunchConfiguration('headless').perform(context).lower() in ('1', 'true', 'yes')
    spawn_x = LaunchConfiguration('spawn_x').perform(context)
    spawn_y = LaunchConfiguration('spawn_y').perform(context)
    spawn_z = LaunchConfiguration('spawn_z').perform(context)
    spawn_yaw = LaunchConfiguration('spawn_yaw').perform(context)

    models_dir = os.path.join(pkg_share, 'models')
    existing_gz_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    combined_gz_path = (
        f'{models_dir}:{existing_gz_path}' if existing_gz_path else models_dir
    )

    xacro_path = os.path.join(pkg_share, 'urdf', 'rover.urdf.xacro')
    bridge_yaml = os.path.join(pkg_share, 'config', 'bridge.yaml')
    robot_description = ParameterValue(Command(['xacro ', xacro_path]), value_type=str)

    gz_flags = f'-r -s {world_path}' if headless else f'-r {world_path}'

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim_share, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': gz_flags}.items(),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'robot_description': robot_description,
        }],
    )

    spawn_rover = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_pothole_rover',
        output='screen',
        arguments=[
            '-name', 'pothole_rover',
            '-topic', 'robot_description',
            '-x', spawn_x,
            '-y', spawn_y,
            '-z', spawn_z,
            '-Y', spawn_yaw,
        ],
    )

    ros_gz_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='ros_gz_bridge',
        output='screen',
        parameters=[{
            'config_file': bridge_yaml,
            'use_sim_time': True,
        }],
    )

    return [
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', combined_gz_path),
        gz_sim,
        robot_state_publisher,
        spawn_rover,
        ros_gz_bridge,
    ]


def generate_launch_description():
    pkg_share = get_package_share_directory('rover_pothole_sim')
    default_world = os.path.join(pkg_share, 'worlds', 'pothole_terrain.sdf')

    return LaunchDescription([
        DeclareLaunchArgument(
            'world',
            default_value=default_world,
            description='Path to Gazebo Harmonic .sdf world file',
        ),
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Run Gazebo server-only without GUI (-s)',
        ),
        DeclareLaunchArgument('spawn_x', default_value='0.0'),
        DeclareLaunchArgument('spawn_y', default_value='0.0'),
        DeclareLaunchArgument('spawn_z', default_value=_default_spawn_z(pkg_share)),
        DeclareLaunchArgument('spawn_yaw', default_value='0.0'),
        OpaqueFunction(function=_launch_setup),
    ])
