from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'rover_pothole_sim'


def collect_files(source_dir, install_base):
    entries = []
    for root, _dirs, files in os.walk(source_dir):
        if not files:
            continue
        rel = os.path.relpath(root, source_dir)
        dest = install_base if rel == '.' else os.path.join(install_base, rel)
        file_paths = [os.path.join(root, f) for f in sorted(files)]
        entries.append((dest, file_paths))
    return entries


data_files = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ('share/' + package_name + '/urdf', glob('urdf/*')),
    ('share/' + package_name + '/config', glob('config/*')),
    ('share/' + package_name + '/worlds', glob('worlds/*')),
]
data_files.extend(collect_files('models', 'share/' + package_name + '/models'))

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Pothole Detection Maintainers',
    maintainer_email='maintainer@example.com',
    description='Gazebo Harmonic uneven terrain pothole simulation and autonomous avoidance for ROS 2 Jazzy',
    license='MIT',
    entry_points={
        'console_scripts': [
            'generate_terrain = rover_pothole_sim.terrain_generator:main',
            'pothole_avoider = rover_pothole_sim.pothole_avoider:main',
        ],
    },
)
