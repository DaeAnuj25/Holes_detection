# RGB + Depth Pothole Detection & Gazebo Harmonic Rover Simulation Guide

Complete technical overview and step-by-step operating guide for **Ubuntu 24.04 LTS (Noble)** with **ROS 2 Jazzy Jalisco** and **Gazebo Harmonic (`gz-sim8`)**.

This repository contains two ROS 2 packages:
1. **`pothole_detection`** (repository root) — Grayscale YOLO (`new_model.pt`) pothole detector upgraded with synchronized **RGB + Depth fusion**, front/outer rim distance measurement, 3D depression verification, ROS 2 `tf2` rover-frame localization, graceful RGB-only fallback, and the live web dashboard (`http://127.0.0.1:8080`).
2. **`rover_pothole_sim`** (`rover_pothole_sim/`) — Procedural Gazebo Harmonic uneven-terrain world generator (rolling hills, slopes, bumps, and varied potholes with no other obstacles), a 4-wheel skid-steer rover URDF/Xacro with a downward-tilted RGB-D camera bridged via `ros_gz_bridge`, and the `pothole_avoider` autonomous pothole-avoidance path planner.

---

## 1. System Architecture & Data Flow

```text
+-----------------------------------------------------------------------------+
|                         Gazebo Harmonic (gz-sim8)                           |
|  Procedural Uneven Terrain + Varied Potholes (no walls/boxes/obstacles)     |
|  4-Wheel Rover: DiffDrive (/cmd_vel -> /odom, /tf), JointStatePublisher,    |
|                 Front Downward-Tilted RGB-D Camera (640x480 @ 15 Hz)        |
+--------------------------------------+--------------------------------------+
                                       | ros_gz_bridge (config/bridge.yaml)
                                       v
   /clock    /tf    /odom    /camera/image_raw    /camera/depth/image_raw    /camera/camera_info
      |       |       |              |                       |                        |
      |       |       |              +-----------+-----------+------------------------+
      |       |       |                          |
      |       |       |                          v
      |       |       |       +----------------------------------------------+
      |       |       |       |  pothole_detector (pothole_detection pkg)    |
      |       |       |       |  * ApproximateTimeSynchronizer (max 5 FPS)   |
      |       |       |       |  * RGB -> mono8 grayscale -> new_model.pt    |
      |       |       |       |  * Rim depth + center depression check       |
      |       |       |       |  * tf2 (base_link <- camera_optical_frame)   |
      |       |       |       |  * Local Web Dashboard http://127.0.0.1:8080 |
      |       |       |       +----------------------+-----------------------+
      |       |       |                              | /pothole/detections (JSON)
      |       |       |                              v
      |       |       +-------------->+--------------------------------------+
      |       |                       | pothole_avoider (rover_pothole_sim)  |
      |       |                       | * Odom-frame pothole hazard memory   |
      |       |                       | * Multi-heading safe path scoring    |
      |       |                       | * Speed slowdown + smooth steering   |
      |       |                       +------------------+-------------------+
      |       |                                          | /cmd_vel (Twist)
      +-------+------------------------------------------+-----> back to Rover
```

### Core ROS 2 Topics

| Topic | Message Type | Producer | Consumer |
|---|---|---|---|
| `/camera/image_raw` | `sensor_msgs/msg/Image` (`rgb8`) | `ros_gz_bridge` (or `test_image_publisher`) | `pothole_detector` |
| `/camera/depth/image_raw` | `sensor_msgs/msg/Image` (`32FC1`, meters) | `ros_gz_bridge` | `pothole_detector` |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | `ros_gz_bridge` | `pothole_detector` |
| `/pothole/detections` | `std_msgs/msg/String` (JSON) | `pothole_detector` | `pothole_avoider`, operators |
| `/odom` | `nav_msgs/msg/Odometry` | `ros_gz_bridge` (DiffDrive) | `pothole_avoider` |
| `/tf`, `/tf_static` | `tf2_msgs/msg/TFMessage` | `ros_gz_bridge` + `robot_state_publisher` | `pothole_detector` (`tf2_ros`) |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | `pothole_avoider` | `ros_gz_bridge` (DiffDrive) |
| `/pothole_avoider/status` | `std_msgs/msg/String` (JSON) | `pothole_avoider` | Diagnostics / monitoring |

---

## 2. TF Tree & Coordinate Frames

The rover follows ROS **REP-103** (`+X` forward, `+Y` left, `+Z` up) and **REP-105** (`odom -> base_footprint -> base_link`):

```text
odom                           (world-fixed odometry frame, published by DiffDrive -> /tf)
 └── base_footprint            (ground projection under rover center, z = 0.0 m)
      └── base_link            (chassis axle-height frame, z = +0.14 m)
           ├── front_left_wheel_link   (continuous joint, x=+0.22, y=+0.26)
           ├── front_right_wheel_link  (continuous joint, x=+0.22, y=-0.26)
           ├── rear_left_wheel_link    (continuous joint, x=-0.22, y=+0.26)
           ├── rear_right_wheel_link   (continuous joint, x=-0.22, y=-0.26)
           └── camera_link             (fixed mount: x=+0.32, y=0.0, z=+0.44, pitch=+0.32 rad ≈ 18.3° down)
                └── camera_optical_frame (fixed REP-103 optical: rpy=(-pi/2, 0, -pi/2))
                                         (+X right in image, +Y down in image, +Z forward along lens)
```

* Because `camera_link` is pitched downward by `+0.32 rad` (~18.3°) at a total height of `0.58 m` above ground with a `70°` horizontal FOV, the camera views ground potholes cleanly from roughly **0.6 m to 6.5+ m ahead** of the front bumper.
* `pothole_detector` queries `tf2_ros.Buffer` for `base_link <- <frame_id>` (defaulting to `camera_optical_frame`). If TF is unavailable (for example, on a standalone bench test without `robot_state_publisher`), it automatically falls back to the configurable static mount parameters (`camera_mount_x/y/z/roll/pitch/yaw`).

---

## 3. How RGB + Depth Fusion Calculates Distance & Verifies Potholes

Implemented in `pothole_detection/node.py` and `pothole_detection/distance.py`:

1. **Synchronized Input & Rate Limiting (5 FPS)**:
   * `message_filters.ApproximateTimeSynchronizer` pairs RGB (`sensor_msgs/msg/Image`) and Depth (`sensor_msgs/msg/Image`, `32FC1` in meters or `16UC1` in mm) messages within `sync_slop_s` (default `0.15 s`).
   * Inference is throttled to at most **5 FPS** (`>= 0.2 s` between processed frames); intermediate frames are skipped without stalling the ROS graph.
   * **Graceful RGB-only fallback**: If `depth_topic` is left empty or no depth frames arrive within `depth_timeout_s` (default `1.5 s`) — such as when running `test_image_publisher` — the node automatically runs RGB-only grayscale inference and publishes `null` distances without crashing. The moment synchronized depth messages resume, fusion re-engages automatically.

2. **Grayscale-First Inference**:
   * Each synchronized RGB frame is converted directly to `mono8` grayscale via `cv_bridge`, replicated to 3 identical channels, and passed to `new_model.pt` (Ultralytics YOLO) without distorting the image.

3. **Front & Outer Rim Depth Sampling (`distance_camera_m`)**:
   * All non-finite (`NaN`, `±Inf`) and out-of-range (`< 0.15 m` or `> 25.0 m`) depth pixels are masked out.
   * Because the interior of a deep pothole is further away (or shadowed), `DistanceEstimator` samples four perimeter strips around each bounding box `[x1, y1, x2, y2]`, specifically isolating the **front rim** (bottom edge of the box in image coordinates — the edge the rover wheels reach first) and the **full outer rim**.
   * Taking the 35th percentile of valid front-rim depths (or outer-rim median if front rim is sparse) yields a robust rim depth $Z_{\text{front}}$.
   * Using camera intrinsics $(f_x, f_y, c_x, c_y)$ from `/camera/camera_info` (or `camera_hfov_rad` fallback), the front-rim pixel $(u, v)$ is back-projected into `camera_optical_frame`:
     $$X_{\text{opt}} = \frac{(u - c_x)\, Z}{f_x}, \quad Y_{\text{opt}} = \frac{(v - c_y)\, Z}{f_y}, \quad Z_{\text{opt}} = Z$$
     $$\text{distance\_camera\_m} = \sqrt{X_{\text{opt}}^2 + Y_{\text{opt}}^2 + Z_{\text{opt}}^2}$$

4. **Slope-Invariant Depression Verification (`hole_verification`)**:
   * Valid depth samples inside the central core of the bounding box are compared against the surrounding rim in two complementary ways:
     * **Optical depth delta**: Compare median center depth $Z_{\text{center}}$ against the expected ground-plane depth at the box center (computed from the left/right rim average and the harmonic mean $\frac{2 Z_{\text{top}} Z_{\text{bottom}}}{Z_{\text{top}} + Z_{\text{bottom}}}$, which exactly models a tilted plane under perspective projection).
     * **3D rover-frame vertical depression**: Back-project all valid outer-rim pixels and center pixels into `base_link`, fit a local ground plane $z = a x + b y + c$ to the rim points via least squares, and evaluate $\text{depression\_depth\_m} = z_{\text{plane}}(x_c, y_c) - z_{\text{center}}$.
   * Fitting the local rim plane cancels terrain slope cleanly, so a pothole on an uphill or cross-slope is still verified as a true depression (`is_depression: true` when $\text{depression\_depth\_m} \ge 0.03\text{ m}$), whereas a flat dark stain yields $\approx 0\text{ m}$ (`is_depression: false`).

5. **Rover-Frame Distance & 3D Coordinates (`distance_rover_m`, `position_rover_m`)**:
   * Both the front rim and hole center 3D points are transformed into `base_link` using the resolved `tf2` (or static mount) rigid transform.
   * `distance_rover_m` reports the planar ground distance $\sqrt{x_{\text{front}}^2 + y_{\text{front}}^2}$ from `base_link` to the pothole's approaching rim, while `position_rover_m` provides the hole center `{x, y, z}` and `estimated_radius_m` estimates its physical radius from angular width.

6. **Parallel Deterministic 3D Depth Crater Detector (`DepthGeometryDetector`)**:
   * Visual-only YOLO (`new_model.pt`) can occasionally miss smooth-rimmed, low-contrast craters. Whenever `depth_active == true` (and `enable_depth_geometry_detector:=true`, on by default), `pothole_detector` runs a fast deterministic 3D geometric detector in parallel with YOLO:
     1. Subsamples and back-projects valid depth pixels in `[depth_hole_min_range_m (0.5 m), depth_hole_max_range_m (5.0 m)]` into `base_link` `(X, Y, Z)` via `tf2` (or static mount fallback).
     2. Fits a robust local ground plane $z = ax + by + c$ using **deterministic RANSAC + least-squares inlier refit**, fully compensating for uphill/downhill/cross-sloped terrain.
     3. Finds 8-connected clusters dropping below the ground plane by at least `depth_hole_min_drop_m` (default `0.06 m`) with physical radius in `[depth_hole_min_radius_m (0.15 m), depth_hole_max_radius_m (2.5 m)]`.
     4. Verifies each candidate against its immediate surrounding rim plane (rejecting wide gentle rolling-hill valleys) and projects the opening ray onto the ground plane so oblique grazing angles do not overshoot the true crater position.
     5. **Merges & deduplicates** against YOLO detections (2D IoU / containment and 3D rover-frame distance). Any remaining craters missed by YOLO are emitted as valid detections with `class_name: "depth_hole"` and `source: "depth_geometry"` (drawn in distinct **orange** on the live dashboard and preview).
   * In the same pass, `DepthGeometryDetector` monitors the lower-forward ground band for sudden terrain-edge voids (`Inf`) or steep cliff drops (`> 0.45 m`), publishing `"cliff_detected": true` in `/pothole/detections`.

#### Key `pothole_detector` Depth Geometry Parameters

| Parameter | Default | Description |
|---|---|---|
| `enable_depth_geometry_detector` | `true` | Enable parallel 3D RANSAC crater detection alongside YOLO |
| `depth_hole_min_drop_m` | `0.06` | Minimum vertical drop below the local ground plane (m) |
| `depth_hole_min_radius_m` | `0.15` | Minimum physical crater radius (m; diameter $\ge 0.30\text{ m}$) |
| `depth_hole_max_radius_m` | `2.5` | Maximum physical crater radius (m) |
| `depth_hole_min_range_m` | `0.5` | Minimum depth sensing range considered (m) |
| `depth_hole_max_range_m` | `5.0` | Maximum depth sensing range considered (m) |
| `depth_hole_stride` | `4` | Depth image subsampling stride for fast 5 FPS CPU operation |

Example `/pothole/detections` JSON message when RGB + Depth fusion is active:

```json
{
  "stamp": "2026-12-04T12:00:00+00:00",
  "frame_id": "camera_optical_frame",
  "base_frame": "base_link",
  "depth_active": true,
  "depth_topic": "/camera/depth/image_raw",
  "cliff_detected": false,
  "tf_source": "tf2",
  "image": {"width": 640, "height": 480, "encoding_used_for_inference": "grayscale replicated to 3 channels"},
  "processing_ms": 29.4,
  "distance_note": "RGB+Depth fusion + 3D depth geometry active (tf2, frame base_link).",
  "detections": [{
    "class_id": 0,
    "class_name": "pothole",
    "source": "yolo",
    "confidence": 0.89,
    "bbox_xyxy_px": [240.0, 210.0, 355.0, 290.0],
    "center_px": [297.5, 250.0],
    "distance_camera_m": 2.314,
    "distance_rover_m": 2.541,
    "position_camera_m": {"x": -0.088, "y": 0.042, "z": 2.582},
    "position_rover_m": {"x": 2.812, "y": 0.088, "z": -0.145},
    "estimated_radius_m": 0.425,
    "hole_verification": {
      "is_depression": true,
      "rim_depth_m": 2.582,
      "center_depth_m": 2.749,
      "depth_delta_m": 0.167,
      "depression_depth_m": 0.142,
      "valid_rim_samples": 184,
      "valid_center_samples": 412
    },
    "distance": {"camera_m": 2.314, "rover_m": 2.541, "calibrated": true, "method": "rgbd_front_rim_tf2"}
  }]
}
```

---

## 4. How the Uneven Terrain & Varied Potholes Are Generated

Implemented in `rover_pothole_sim/rover_pothole_sim/terrain_generator.py`:

* **Multi-Octave Undulating Terrain**: Sums 4 frequency octaves of randomly oriented sinusoids (broad rolling slopes of 14–24 m wavelength, medium undulations of 5–10 m, rough bumps of 1.8–3.8 m, and fine micro-roughness of 0.8–1.5 m), smoothly leveled in a small spawn pad around `(0, 0)` so the rover spawns stably without tipping. There are **no walls, boxes, barriers, or other obstacles**.
* **Organic, Varied Potholes**: Places a configurable number of potholes (default 22) across small, medium, and large tiers (`radius` 0.24–0.88 m, `depth` 0.09–0.29 m, randomized aspect ratio and orientation). Each pothole's contour is perturbed with 2nd/3rd/4th angular harmonics to create realistic ragged shapes, carved with a steep rim profile $(1 - r^p)^{1.15}$ plus a subtle raised rubble lip outside the edge.
* **1:1 Synchronized Visual Mesh, Collision Mesh & Albedo Texture**:
  * `models/pothole_terrain/meshes/terrain_visual.obj` (`181 × 121` vertices with UVs and smooth vertex normals)
  * `models/pothole_terrain/meshes/terrain_collision.obj` (`151 × 101` vertices with matching `vn` vertex normals on every vertex and face for Gazebo Harmonic DART/ODE collision compatibility)
  * `models/pothole_terrain/meshes/terrain_albedo.png` (`1024 × 768` procedural weathered asphalt/gravel texture with high-contrast darkened ragged pothole bowls aligned 1:1 with the 3D depressions so grayscale YOLO sees realistic potholes while the depth sensor measures their exact 3D depth)
  * `models/pothole_terrain/terrain_heightmap.png` (exported DEM reference image)
  * `worlds/pothole_terrain.sdf` (Gazebo Harmonic SDF 1.9 world)
  * `worlds/pothole_ground_truth.json` (exact coordinates, radii, and depths of every generated pothole)

---

## 5. How the Autonomous Pothole Avoidance Algorithm Works

Implemented in `rover_pothole_sim/rover_pothole_sim/planner.py` and `pothole_avoider.py`:

1. **Odom-Frame Pothole Memory (Why Single-Frame Avoidance Isn't Enough)**:
   * As the rover steers around a pothole, the hole exits the front camera's field of view *before* the rover's rear wheels clear it.
   * Every accepted detection (passing `min_confidence` and optional `is_depression` check) is transformed from `base_link` into the `odom` frame using the rover's current `/odom` pose `(x, y, yaw)` and merged with nearby tracked potholes via exponential moving average.
   * Each tracked pothole retains an effective safety radius:
     $$R_{\text{safe}} = r_{\text{pothole}} + R_{\text{rover\_half\_width}}\,(0.31\text{ m}) + R_{\text{safety\_margin}}\,(0.30\text{ m})$$
   * Potholes remain in memory until the rear axle clears them and they fall far behind the rover (`forget_distance_m = 12 m`) or expire (`hazard_ttl_s = 30 s`).

2. **Multi-Heading Safe Trajectory Evaluation (20 Hz)**:
   * At each control tick, all active potholes ahead or beside the rover are projected into the rover body frame.
   * The planner scores 42 candidate steering headings $\Delta\psi \in [-84^\circ, +84^\circ]$ (plus the direct goal heading $\alpha_{\text{goal}}$) over a lookahead ray $L = \min(d_{\text{goal}}, 4.8\text{ m})$:
     * **Collision penalty**: Large barrier cost if the ray passes inside $R_{\text{safe}}$ of any pothole.
     * **Clearance buffer cost**: Smooth quadratic repulsion inside an outer buffer (`0.90 m`).
     * **Goal alignment cost**: Pulls the rover smoothly back toward the waypoint once clear.
     * **Steering hysteresis cost**: Penalizes abrupt changes from the previous steering heading so the rover commits decisively left or right around a centered pothole instead of oscillating.

3. **Adaptive Speed Modulation, Terrain Boundary Guard & Cliff Protection**:
   * Cruises at `max_linear_speed` (`0.70 m/s`) on open terrain and slows down toward `min_linear_speed` (`0.22 m/s`) when approaching a pothole within `3.5 m`, approaching a terrain boundary, or making tighter turns (`cos(delta)` scaling).
   * **Map-Bound Safety Limits** (`enable_boundary_protection:=true`, defaulting to `min_x=-20.0`, `max_x=20.0`, `min_y=-20.0`, `max_y=20.0`): Candidate lookahead rays approaching within `boundary_margin_m` (`1.5 m`) of any map edge incur a strong inward-steering cost (`BOUNDARY_AVOID`), and if the rover reaches `boundary_hard_margin_m` (`0.50 m`) facing outward it brakes and pivots back inward (`BOUNDARY_TURN`) or stops (`BOUNDARY_STOP`) so it never drives off the edge of the terrain mesh.
   * **Depth Cliff / Void Safeguard**: If `/pothole/detections` reports `cliff_detected: true`, the planner immediately halts forward velocity and executes a protective turn away from the drop-off (`CLIFF_AVOID`).
   * Applies linear and angular acceleration slew limits so the 4-wheel rover moves smoothly across slopes and bumps without pitching violently.

#### Key `pothole_avoider` Boundary & Avoidance Parameters

| Parameter | Default | Description |
|---|---|---|
| `goal_x`, `goal_y` | `18.0`, `0.0` | Target goal coordinates in `odom` frame (m) |
| `enable_boundary_protection` | `true` | Enforce map-bound slowdown / inward turning / stop |
| `min_x`, `max_x` | `-20.0`, `20.0` | Allowed X arena bounds in `odom` frame (m) |
| `min_y`, `max_y` | `-20.0`, `20.0` | Allowed Y arena bounds in `odom` frame (m) |
| `boundary_margin_m` | `1.5` | Soft edge buffer where rover slows down and curves inward (m) |
| `boundary_hard_margin_m` | `0.50` | Hard edge safety margin triggering in-place inward pivot/stop (m) |

---

## 6. Step-by-Step Setup & Operating Commands (Ubuntu 24.04 + ROS 2 Jazzy)

### Step 6.1 — Install ROS 2 Jazzy, Gazebo Harmonic, TF2 & Bridge Packages

If ROS 2 Jazzy is already installed (see `tutorial.txt`), install the additional Gazebo Harmonic, bridge, TF2, `message_filters`, and robot description packages:

```bash
sudo apt update
sudo apt install -y \
  ros-jazzy-desktop \
  ros-jazzy-ros-gz \
  ros-jazzy-ros-gz-sim \
  ros-jazzy-ros-gz-bridge \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-xacro \
  ros-jazzy-tf2-ros \
  ros-jazzy-tf2-tools \
  ros-jazzy-message-filters \
  ros-jazzy-cv-bridge \
  python3-colcon-common-extensions \
  python3-pip \
  python3-venv \
  python3-pil \
  python3-opencv
```

Verify Gazebo Harmonic (`gz sim`) is installed:

```bash
gz sim --version
```

### Step 6.2 — Set Up the Workspace & Python Environment

```bash
mkdir -p ~/rover_ws/src
cd ~/rover_ws/src

# Clone the repository (or use your existing checkout under ~/rover_ws/src/pothole_detection)
git clone https://github.com/DaeAnuj25/Holes_detection.git pothole_detection

# Link the nested rover_pothole_sim package into src/ so colcon discovers BOTH packages
ln -sfn ~/rover_ws/src/pothole_detection/rover_pothole_sim ~/rover_ws/src/rover_pothole_sim
```

Create (or activate) the ROS-aware Python 3.12 virtual environment for PyTorch/Ultralytics (`--system-site-packages` is required so `rclpy`, `cv_bridge`, `message_filters`, and `tf2_ros` stay visible):

```bash
source /opt/ros/jazzy/setup.bash
cd ~/rover_ws
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r src/pothole_detection/requirements.txt
```

Quick import check:

```bash
python -c "import rclpy, cv_bridge, message_filters, tf2_ros, ultralytics, PIL; print('All ROS + RGB-D + YOLO imports OK')"
```

### Step 6.3 — Build Both Packages with `colcon`

```bash
source /opt/ros/jazzy/setup.bash
source ~/rover_ws/.venv/bin/activate
cd ~/rover_ws
colcon build --symlink-install --packages-select pothole_detection rover_pothole_sim
source ~/rover_ws/install/local_setup.bash
```

> **Tip for every new terminal:** Run these three lines (or add them to `~/.bashrc`):
> ```bash
> source /opt/ros/jazzy/setup.bash
> source ~/rover_ws/.venv/bin/activate
> source ~/rover_ws/install/local_setup.bash
> ```

### Step 6.4 — (Optional) Regenerate or Randomize the Terrain World

A ready-to-run default terrain (`seed=42`, `22` varied potholes) is already included. To generate a fresh randomized uneven terrain with a different seed, pothole count, or roughness:

```bash
ros2 run rover_pothole_sim generate_terrain \
  --seed 108 \
  --num-potholes 28 \
  --roughness 1.15 \
  --output-dir ~/rover_ws/src/pothole_detection/rover_pothole_sim
```

Because the workspace was built with `--symlink-install`, newly generated worlds and meshes in `rover_pothole_sim/` are picked up immediately on the next launch (if you did not use `--symlink-install`, re-run `colcon build --packages-select rover_pothole_sim`).

### Step 6.5 — Launch the Gazebo Harmonic Simulation (Terminal 1)

```bash
source /opt/ros/jazzy/setup.bash
source ~/rover_ws/.venv/bin/activate
source ~/rover_ws/install/local_setup.bash

ros2 launch rover_pothole_sim simulation.launch.py
```

Optional headless mode (no Gazebo GUI window, useful over SSH):

```bash
ros2 launch rover_pothole_sim simulation.launch.py headless:=true
```

Verify topics and camera streams in another sourced terminal:

```bash
ros2 topic list -t
ros2 topic hz /camera/image_raw /camera/depth/image_raw /odom
```

### Step 6.6 — Start the RGB + Depth Pothole Detector & Web Dashboard (Terminal 2)

```bash
source /opt/ros/jazzy/setup.bash
source ~/rover_ws/.venv/bin/activate
source ~/rover_ws/install/local_setup.bash

ros2 launch pothole_detection pothole_detector.launch.py \
  use_sim_time:=true \
  image_topic:=/camera/image_raw \
  depth_topic:=/camera/depth/image_raw \
  camera_info_topic:=/camera/camera_info \
  detections_topic:=/pothole/detections \
  confidence_threshold:=0.25 \
  enable_depth_geometry_detector:=true \
  depth_hole_min_drop_m:=0.06 \
  depth_hole_min_radius_m:=0.15
```

Open your browser to the live dashboard:

```text
http://127.0.0.1:8080
```

In the dashboard you can:
* Select or edit the **RGB input topic**, **Depth input topic**, and **Detection output topic** at runtime (or click **RGB-only mode** to clear the depth topic).
* Verify the top status badges show **`RGB+Depth Synced`** and **`TF: tf2 (base_link)`**.
* Inspect live camera distances (`distance_camera_m`), rover distances (`distance_rover_m`), rover-frame 3D coordinates `(x, y, z)`, estimated radii, and depression verification badges (`Hole ✓ -0.14m` vs `Flat/Bump`).

Inspect raw JSON detections in a terminal:

```bash
ros2 topic echo /pothole/detections
```

### Step 6.7 — Start Autonomous Pothole Avoidance Navigation (Terminal 3)

Drive the 4-wheel rover autonomously from `(0, 0)` toward forward goal `(18.0, 0.0)` while steering safely around both YOLO (`pothole`) and 3D depth geometry (`depth_hole`) detections and respecting terrain boundaries:

```bash
source /opt/ros/jazzy/setup.bash
source ~/rover_ws/.venv/bin/activate
source ~/rover_ws/install/local_setup.bash

ros2 launch rover_pothole_sim autonomous_navigation.launch.py \
  goal_x:=18.0 \
  goal_y:=0.0 \
  max_linear_speed:=0.70 \
  safety_margin_m:=0.30 \
  min_x:=-5.0 \
  max_x:=28.5 \
  min_y:=-10.5 \
  max_y:=10.5
```

*(Note: `min_x`, `max_x`, `min_y`, `max_y` default to `-20.0` .. `20.0` m; the example above tightens them to match the default `[-6..30, -12..12]` terrain mesh with extra edge margin.)*

Or follow a custom multi-waypoint route across the terrain:

```bash
ros2 launch rover_pothole_sim autonomous_navigation.launch.py \
  waypoints:="10.0,2.0;18.0,-2.0;25.0,0.0" \
  max_linear_speed:=0.65
```

Watch the planner's live state, tracked hazards, and commands:

```bash
ros2 topic echo /pothole_avoider/status
```

---

## 7. Backward Compatibility: Testing RGB-Only with `test_image_publisher`

All existing camera-free workflows still work out of the box without any depth camera:

```bash
# Terminal A — publish a local video/image to /camera/image_raw (no depth topic)
ros2 run pothole_detection test_image_publisher --ros-args \
  -p source:=/absolute/path/to/road.mp4 \
  -p topic:=/camera/image_raw \
  -p publish_rate:=15.0

# Terminal B — run the detector (automatically falls back to RGB-only null distances)
ros2 launch pothole_detection pothole_detector.launch.py
```

Even with the default `depth_topic:=/camera/depth/image_raw`, when no depth frames arrive within `depth_timeout_s` (1.5 s), `pothole_detector` seamlessly falls back to RGB-only mode with `depth_active: false` and `null` distances. You can also pass `depth_topic:=''` explicitly or click **RGB-only mode** in the dashboard.

---

## 8. Running Automated Unit Tests & Troubleshooting

### Run Unit Tests

```bash
cd ~/rover_ws/src/pothole_detection
PYTHONPATH=.:rover_pothole_sim pytest -v test/ rover_pothole_sim/test/
```

### Verify the Live TF Tree

```bash
ros2 run tf2_tools view_frames
ros2 run tf2_ros tf2_echo base_link camera_optical_frame
```

### Common Troubleshooting

* **`colcon build` does not find `rover_pothole_sim`**: Confirm the symlink exists at `~/rover_ws/src/rover_pothole_sim` pointing to `~/rover_ws/src/pothole_detection/rover_pothole_sim`. (`colcon` stops recursing once it sees a `package.xml` in a parent folder, so the sibling symlink lets `colcon` discover both packages cleanly.)
* **Terrain mesh appears blank/missing in Gazebo**: Make sure you launched via `ros2 launch rover_pothole_sim simulation.launch.py`, which sets `GZ_SIM_RESOURCE_PATH` to include `rover_pothole_sim/models`.
* **Dashboard stays in `RGB-Only Fallback` while Gazebo is running**:
  1. Check `ros2 topic hz /camera/depth/image_raw` to verify `ros_gz_bridge` is publishing depth frames.
  2. Confirm `use_sim_time:=true` is passed to `pothole_detector.launch.py`.
  3. Confirm RGB and Depth topic names in the dashboard match `/camera/image_raw` and `/camera/depth/image_raw`.
* **Rover does not react to detections**:
  1. Verify `/pothole/detections` shows `depth_active: true` and non-null `position_rover_m`.
  2. If testing with low-depth or synthetic flat markings, you can relax depression filtering with `require_depression_verification:=false` when launching `autonomous_navigation.launch.py`.
  3. Check `ros2 topic echo /pothole_avoider/status` and `ros2 topic echo /cmd_vel`.
