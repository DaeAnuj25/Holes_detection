# Pothole Detection & Gazebo Harmonic Rover Simulation (ROS 2 Jazzy)

ROS 2 Jazzy pothole detection and autonomous avoidance workspace featuring:

* **`pothole_detection`** (repository root) — Grayscale-first YOLO (`new_model.pt`) inference capped at 5 FPS, upgraded with synchronized **RGB + Depth fusion** (`message_filters.ApproximateTimeSynchronizer`), front/outer rim distance sampling, 3D depression verification, ROS 2 `tf2` rover-frame localization, graceful RGB-only fallback (`null` distances), and a live web dashboard at `http://127.0.0.1:8080`.
* **`rover_pothole_sim`** (`rover_pothole_sim/`) — Procedural Gazebo Harmonic uneven-terrain world generator with varied potholes (no other obstacles), a 4-wheel skid-steer rover URDF/Xacro with a downward-tilted RGB-D camera bridged via `ros_gz_bridge`, and the `pothole_avoider` autonomous pothole-avoidance path planner.

## Documentation

* **Full RGB + Depth, Gazebo Harmonic Simulation & Autonomous Navigation Guide:** [`SIMULATION_TUTORIAL.md`](SIMULATION_TUTORIAL.md)
* **Fresh-Ubuntu Setup & Camera-Free RGB-Only Operator Guide:** [`tutorial.txt`](tutorial.txt)

## Quick Start (Camera-Free RGB-Only Test)

```bash
ros2 run pothole_detection test_image_publisher --ros-args -p source:=/path/to/clip.mp4
ros2 launch pothole_detection pothole_detector.launch.py
```

When no depth stream is active, `pothole_detector` automatically falls back to RGB-only mode with `null` distances. For full Gazebo Harmonic RGB + Depth simulation and autonomous pothole avoidance, follow [`SIMULATION_TUTORIAL.md`](SIMULATION_TUTORIAL.md).
