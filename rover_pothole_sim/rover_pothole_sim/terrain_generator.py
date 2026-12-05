"""Procedural uneven terrain & varied pothole generator for Gazebo Harmonic.

Generates a complete, self-contained Gazebo Harmonic terrain model and world:
  * Undulating uneven ground (rolling hills, cross-slopes, rough bumps, micro
    roughness — with ZERO walls, boxes, or non-pothole obstacles).
  * Multiple varied potholes with randomized sizes, depths, aspect ratios,
    orientations, and organic irregular rim contours.
  * Synchronized visual OBJ mesh + collision OBJ mesh + high-contrast UV-mapped
    procedural albedo texture (terrain_albedo.png) aligned 1:1 with the 3D holes
    so grayscale YOLO pothole detection sees realistic potholes while the depth
    camera measures the exact 3D depression.
  * Exported DEM heightmap PNG and ground-truth JSON manifest.

Usage:
  ros2 run rover_pothole_sim generate_terrain --seed 42 --num-potholes 22
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image


@dataclass
class PotholeSpec:
    """Geometric specification of one procedural pothole."""

    id: int
    x: float
    y: float
    z_rim: float
    radius_x: float
    radius_y: float
    depth_m: float
    angle_rad: float
    profile_power: float
    lobe_amp2: float
    lobe_phase2: float
    lobe_amp3: float
    lobe_phase3: float
    lobe_amp4: float
    lobe_phase4: float
    rim_lip_m: float


@dataclass
class TerrainConfig:
    """Parameters governing procedural terrain and pothole generation."""

    seed: int = 42
    x_min: float = -6.0
    x_max: float = 30.0
    y_min: float = -12.0
    y_max: float = 12.0
    visual_nx: int = 181
    visual_ny: int = 121
    collision_nx: int = 151
    collision_ny: int = 101
    texture_width: int = 1024
    texture_height: int = 768
    num_potholes: int = 22
    roughness: float = 1.0
    spawn_clear_radius: float = 3.0


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _base_undulation(
    x: np.ndarray,
    y: np.ndarray,
    wave_params: List[Tuple[float, float, float, float]],
    roughness: float,
) -> np.ndarray:
    """Evaluate smooth multi-octave undulating terrain height (no obstacles)."""
    z = np.zeros_like(x, dtype=np.float64)
    for amp, kx, ky, phase in wave_params:
        z += (amp * roughness) * np.sin(kx * x + ky * y + phase)

    # Gently level a small spawn pad around (0, 0) so the rover spawns stably
    # while keeping realistic uneven terrain everywhere around it.
    r_spawn = np.hypot(x, y)
    pad_blend = _smoothstep(0.8, 3.0, r_spawn)
    z_origin = float(
        sum((amp * roughness) * math.sin(phase) for amp, _kx, _ky, phase in wave_params)
    )
    z = z_origin + (z - z_origin) * pad_blend
    return z - z_origin  # Keep spawn height anchored cleanly near z = 0.0 m


def _build_wave_params(rng: np.random.Generator) -> List[Tuple[float, float, float, float]]:
    """Build deterministic multi-octave directional waves for realistic terrain."""
    octaves = [
        # (count, amp_range, wavelength_range)
        (4, (0.09, 0.16), (14.0, 24.0)),  # Broad rolling hills & slopes
        (5, (0.03, 0.06), (5.0, 10.0)),   # Medium undulations / dips
        (6, (0.010, 0.022), (1.8, 3.8)),  # Rough uneven bumps
        (5, (0.004, 0.009), (0.8, 1.5)),  # Fine ground micro-roughness
    ]
    params = []
    for count, (a_lo, a_hi), (w_lo, w_hi) in octaves:
        for _ in range(count):
            amp = float(rng.uniform(a_lo, a_hi))
            wavelength = float(rng.uniform(w_lo, w_hi))
            angle = float(rng.uniform(0.0, 2.0 * math.pi))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            k = 2.0 * math.pi / wavelength
            params.append((amp, k * math.cos(angle), k * math.sin(angle), phase))
    return params


def _sample_potholes(
    cfg: TerrainConfig,
    rng: np.random.Generator,
    wave_params: List[Tuple[float, float, float, float]],
) -> List[PotholeSpec]:
    """Generate a varied, realistic layout of potholes across the terrain."""
    potholes: List[PotholeSpec] = []

    def try_place(cx: float, cy: float, rx: float, ry: float, depth_m: float) -> bool:
        if math.hypot(cx, cy) < cfg.spawn_clear_radius + max(rx, ry):
            return False
        margin = max(rx, ry) + 1.0
        if not (cfg.x_min + margin <= cx <= cfg.x_max - margin):
            return False
        if not (cfg.y_min + margin <= cy <= cfg.y_max - margin):
            return False
        for existing in potholes:
            min_sep = max(rx, ry) + max(existing.radius_x, existing.radius_y) + 0.85
            if math.hypot(cx - existing.x, cy - existing.y) < min_sep:
                return False

        z_rim = float(
            _base_undulation(
                np.array([cx]), np.array([cy]), wave_params, cfg.roughness
            )[0]
        )
        potholes.append(
            PotholeSpec(
                id=len(potholes) + 1,
                x=round(cx, 3),
                y=round(cy, 3),
                z_rim=round(z_rim, 3),
                radius_x=round(rx, 3),
                radius_y=round(ry, 3),
                depth_m=round(depth_m, 3),
                angle_rad=round(float(rng.uniform(0.0, math.pi)), 3),
                profile_power=round(float(rng.uniform(1.6, 3.0)), 3),
                lobe_amp2=round(float(rng.uniform(0.05, 0.16)), 3),
                lobe_phase2=round(float(rng.uniform(0.0, 2.0 * math.pi)), 3),
                lobe_amp3=round(float(rng.uniform(0.03, 0.12)), 3),
                lobe_phase3=round(float(rng.uniform(0.0, 2.0 * math.pi)), 3),
                lobe_amp4=round(float(rng.uniform(0.02, 0.08)), 3),
                lobe_phase4=round(float(rng.uniform(0.0, 2.0 * math.pi)), 3),
                rim_lip_m=round(float(rng.uniform(0.006, 0.018)), 4),
            )
        )
        return True

    # 1. Seed key corridor potholes directly along the forward path so the rover
    #    immediately encounters varied holes to detect and steer around.
    corridor_targets = [
        (4.8, 0.15, (0.42, 0.55), (0.35, 0.48), (0.14, 0.21)),
        (8.8, -0.75, (0.55, 0.72), (0.42, 0.58), (0.18, 0.26)),
        (12.8, 0.85, (0.35, 0.50), (0.30, 0.45), (0.12, 0.19)),
        (16.8, -0.10, (0.60, 0.82), (0.48, 0.65), (0.20, 0.28)),
        (21.0, 0.45, (0.40, 0.58), (0.32, 0.46), (0.13, 0.22)),
    ]
    for tx, ty, rx_r, ry_r, d_r in corridor_targets:
        if len(potholes) >= cfg.num_potholes:
            break
        for _ in range(40):
            cx = tx + float(rng.uniform(-0.8, 0.8))
            cy = ty + float(rng.uniform(-0.5, 0.5))
            rx = float(rng.uniform(*rx_r))
            ry = float(rng.uniform(*ry_r))
            depth = float(rng.uniform(*d_r))
            if try_place(cx, cy, rx, ry, depth):
                break

    # 2. Populate the remaining terrain with a rich variety of small, medium,
    #    and large irregular potholes across the uneven field.
    attempts = 0
    while len(potholes) < cfg.num_potholes and attempts < cfg.num_potholes * 80:
        attempts += 1
        cx = float(rng.uniform(cfg.x_min + 2.0, cfg.x_max - 2.0))
        cy = float(rng.uniform(cfg.y_min + 2.0, cfg.y_max - 2.0))
        size_tier = rng.choice(['small', 'medium', 'large'], p=[0.35, 0.45, 0.20])
        if size_tier == 'small':
            rx = float(rng.uniform(0.28, 0.42))
            ry = float(rng.uniform(0.24, 0.38))
            depth = float(rng.uniform(0.09, 0.15))
        elif size_tier == 'medium':
            rx = float(rng.uniform(0.42, 0.65))
            ry = float(rng.uniform(0.35, 0.56))
            depth = float(rng.uniform(0.14, 0.22))
        else:
            rx = float(rng.uniform(0.65, 0.88))
            ry = float(rng.uniform(0.50, 0.72))
            depth = float(rng.uniform(0.19, 0.29))
        try_place(cx, cy, rx, ry, depth)

    return potholes


def evaluate_terrain(
    x: np.ndarray,
    y: np.ndarray,
    wave_params: List[Tuple[float, float, float, float]],
    potholes: List[PotholeSpec],
    roughness: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate height Z, pothole depth mask [0..1], and rim mask [0..1] on grid."""
    z = _base_undulation(x, y, wave_params, roughness)
    hole_mask = np.zeros_like(z, dtype=np.float64)
    rim_mask = np.zeros_like(z, dtype=np.float64)

    for ph in potholes:
        dx = x - ph.x
        dy = y - ph.y
        c = math.cos(ph.angle_rad)
        s = math.sin(ph.angle_rad)
        lx = (dx * c + dy * s) / ph.radius_x
        ly = (-dx * s + dy * c) / ph.radius_y
        r = np.hypot(lx, ly)

        # Quick bounding-circle skip for distant grid points
        near = r < 1.55
        if not np.any(near):
            continue

        theta = np.arctan2(ly[near], lx[near])
        contour_scale = (
            1.0
            + ph.lobe_amp2 * np.cos(2.0 * theta + ph.lobe_phase2)
            + ph.lobe_amp3 * np.cos(3.0 * theta + ph.lobe_phase3)
            + ph.lobe_amp4 * np.cos(4.0 * theta + ph.lobe_phase4)
        )
        rn = r[near] / np.maximum(0.55, contour_scale)

        # Interior depression bowl: steepest at rim, gently textured floor
        inside = rn < 1.0
        drop = np.zeros_like(rn)
        if np.any(inside):
            rn_in = rn[inside]
            # (1 - rn^p)^1.15 gives a realistic sharp pothole rim & wide depressed floor
            bowl = np.power(np.maximum(0.0, 1.0 - np.power(rn_in, ph.profile_power)), 1.15)
            drop[inside] = ph.depth_m * bowl

        # Subtle raised broken-pavement lip just outside the rim (rn in [0.95, 1.32])
        lip = ph.rim_lip_m * np.exp(-((rn - 1.08) / 0.14) ** 2)

        # Update height and masks
        z_near = z[near]
        z_near = z_near - drop + lip
        z[near] = z_near

        h_strength = np.clip(drop / max(ph.depth_m, 1e-6), 0.0, 1.0)
        hole_mask[near] = np.maximum(hole_mask[near], h_strength)

        r_ring = np.exp(-((rn - 1.00) / 0.13) ** 2)
        rim_mask[near] = np.maximum(rim_mask[near], r_ring)

    return z, hole_mask, rim_mask


def _compute_vertex_normals(
    x_grid: np.ndarray, y_grid: np.ndarray, z_grid: np.ndarray
) -> np.ndarray:
    """Compute smooth unit vertex normals (ny, nx, 3) on a regular height grid."""
    dx = float(x_grid[0, 1] - x_grid[0, 0])
    dy = float(y_grid[1, 0] - y_grid[0, 0])
    dz_dy, dz_dx = np.gradient(z_grid, dy, dx)
    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(z_grid)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.stack([nx / norm, ny / norm, nz / norm], axis=-1)


def _write_obj_mesh(
    obj_path: Path,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    cfg: TerrainConfig,
    mtl_name: str = '',
    include_uv: bool = True,
    include_normals: bool = True,
) -> None:
    """Write a regular heightfield grid as an indexed Wavefront OBJ triangle mesh.

    Vertex normals (vn) are exported by default for both visual and collision
    meshes because Gazebo Harmonic's DART/ODE mesh loader requires normals
    matching the vertex count.
    """
    ny, nx = z_grid.shape
    size_x = cfg.x_max - cfg.x_min
    size_y = cfg.y_max - cfg.y_min

    lines: List[str] = ['# Procedurally generated uneven pothole terrain']
    if mtl_name:
        lines.append(f'mtllib {mtl_name}')
        lines.append('usemtl terrain_mat')

    # Vertices
    for j in range(ny):
        for i in range(nx):
            lines.append(
                f'v {x_grid[j, i]:.4f} {y_grid[j, i]:.4f} {z_grid[j, i]:.4f}'
            )

    if include_uv:
        # Texture UVs: u along +X, v along +Y (matches flipped PNG top-down row)
        for j in range(ny):
            v = (y_grid[j, 0] - cfg.y_min) / size_y
            for i in range(nx):
                u = (x_grid[0, i] - cfg.x_min) / size_x
                lines.append(f'vt {u:.5f} {v:.5f}')

    if include_normals:
        normals = _compute_vertex_normals(x_grid, y_grid, z_grid)
        for j in range(ny):
            for i in range(nx):
                n = normals[j, i]
                lines.append(f'vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}')

    # Counter-clockwise triangles (+Z upward normal)
    for j in range(ny - 1):
        row0 = j * nx + 1
        row1 = (j + 1) * nx + 1
        for i in range(nx - 1):
            v00 = row0 + i
            v10 = row0 + i + 1
            v01 = row1 + i
            v11 = row1 + i + 1
            if include_uv and include_normals:
                lines.append(
                    f'f {v00}/{v00}/{v00} {v10}/{v10}/{v10} {v11}/{v11}/{v11}'
                )
                lines.append(
                    f'f {v00}/{v00}/{v00} {v11}/{v11}/{v11} {v01}/{v01}/{v01}'
                )
            elif include_normals:
                lines.append(
                    f'f {v00}//{v00} {v10}//{v10} {v11}//{v11}'
                )
                lines.append(
                    f'f {v00}//{v00} {v11}//{v11} {v01}//{v01}'
                )
            elif include_uv:
                lines.append(f'f {v00}/{v00} {v10}/{v10} {v11}/{v11}')
                lines.append(f'f {v00}/{v00} {v11}/{v11} {v01}/{v01}')
            else:
                lines.append(f'f {v00} {v10} {v11}')
                lines.append(f'f {v00} {v11} {v01}')

    obj_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _generate_albedo_texture(
    tex_path: Path,
    cfg: TerrainConfig,
    wave_params: List[Tuple[float, float, float, float]],
    potholes: List[PotholeSpec],
    rng: np.random.Generator,
) -> None:
    """Generate a high-contrast weathered asphalt/gravel texture aligned with potholes."""
    w, h = cfg.texture_width, cfg.texture_height
    xs = np.linspace(cfg.x_min, cfg.x_max, w)
    # Row 0 of PNG corresponds to OBJ v=1.0 -> y = y_max; row H-1 -> v=0.0 -> y = y_min
    ys = np.linspace(cfg.y_max, cfg.y_min, h)
    xg, yg = np.meshgrid(xs, ys)

    z, hole_mask, rim_mask = evaluate_terrain(xg, yg, wave_params, potholes, cfg.roughness)

    # Multi-scale road/gravel grain noise
    coarse_noise = rng.normal(0.0, 1.0, (h // 8, w // 8))
    coarse_img = Image.fromarray(
        np.clip((coarse_noise * 35.0 + 128.0), 0, 255).astype(np.uint8)
    ).resize((w, h), resample=Image.BILINEAR)
    coarse = (np.asarray(coarse_img, dtype=np.float32) - 128.0) / 128.0

    med_noise = rng.normal(0.0, 1.0, (h // 2, w // 2))
    med_img = Image.fromarray(
        np.clip((med_noise * 35.0 + 128.0), 0, 255).astype(np.uint8)
    ).resize((w, h), resample=Image.BILINEAR)
    med = (np.asarray(med_img, dtype=np.float32) - 128.0) / 128.0

    fine = rng.normal(0.0, 0.08, (h, w)).astype(np.float32)

    # Subtle weathered road/dirt base color (warm medium gray asphalt/gravel)
    z_norm = (z - z.mean()) / (z.std() + 1e-6)
    base_lum = (
        134.0
        + 16.0 * coarse
        + 11.0 * med
        + 18.0 * fine
        + 6.0 * np.clip(z_norm, -2.0, 2.0)
    )

    # Subtle natural dirt/tire wear variation across the ground
    wear = np.exp(-((yg - 0.85) / 0.55) ** 2) + np.exp(-((yg + 0.85) / 0.55) ** 2)
    base_lum -= 8.0 * wear

    r_ch = base_lum * 1.03
    g_ch = base_lum * 1.00
    b_ch = base_lum * 0.94

    # High-contrast broken rim & dark shadowed pothole interior for realistic
    # visual cues (aids grayscale YOLO detection while matching 3D geometry 1:1)
    cracked_rim = np.clip(rim_mask * (0.75 + 0.45 * np.abs(med)), 0.0, 1.0)
    r_ch = r_ch * (1.0 - 0.35 * cracked_rim) + 168.0 * 0.22 * cracked_rim
    g_ch = g_ch * (1.0 - 0.36 * cracked_rim) + 158.0 * 0.22 * cracked_rim
    b_ch = b_ch * (1.0 - 0.38 * cracked_rim) + 142.0 * 0.22 * cracked_rim

    # Dark gravelly/muddy pit interior with rough aggregate texture
    pit_strength = np.power(np.clip(hole_mask, 0.0, 1.0), 0.72)
    pit_grain = 26.0 + 18.0 * (0.5 + med) + 16.0 * fine
    r_ch = r_ch * (1.0 - 0.80 * pit_strength) + (pit_grain * 1.10) * pit_strength
    g_ch = g_ch * (1.0 - 0.82 * pit_strength) + (pit_grain * 1.00) * pit_strength
    b_ch = b_ch * (1.0 - 0.84 * pit_strength) + (pit_grain * 0.88) * pit_strength

    rgb = np.stack(
        [np.clip(r_ch, 10, 245), np.clip(g_ch, 10, 245), np.clip(b_ch, 10, 245)],
        axis=-1,
    ).astype(np.uint8)
    Image.fromarray(rgb, mode='RGB').save(tex_path, optimize=True)


def _write_heightmap_preview(hm_path: Path, z_grid: np.ndarray) -> None:
    """Save a normalized grayscale DEM heightmap PNG for visualization/reference."""
    z_min = float(z_grid.min())
    z_max = float(z_grid.max())
    span = max(z_max - z_min, 1e-6)
    norm = np.clip((z_grid - z_min) / span * 255.0, 0, 255).astype(np.uint8)
    # Flip vertically so north (+Y) is at the top of the image
    Image.fromarray(np.flipud(norm), mode='L').save(hm_path, optimize=True)


def _write_gazebo_assets(
    package_root: Path,
    cfg: TerrainConfig,
    potholes: List[PotholeSpec],
    spawn_z: float,
) -> None:
    """Write model.config, model.sdf, terrain.mtl, world SDF, and ground-truth JSON."""
    model_dir = package_root / 'models' / 'pothole_terrain'
    meshes_dir = model_dir / 'meshes'
    worlds_dir = package_root / 'worlds'

    (meshes_dir / 'terrain.mtl').write_text(
        'newmtl terrain_mat\n'
        'Ka 0.25 0.25 0.25\n'
        'Kd 0.90 0.90 0.90\n'
        'Ks 0.05 0.05 0.05\n'
        'Ns 8.0\n'
        'd 1.0\n'
        'map_Kd terrain_albedo.png\n',
        encoding='utf-8',
    )

    (model_dir / 'model.config').write_text(
        '<?xml version="1.0"?>\n'
        '<model>\n'
        '  <name>pothole_terrain</name>\n'
        '  <version>1.0</version>\n'
        '  <sdf version="1.9">model.sdf</sdf>\n'
        '  <author>\n'
        '    <name>Pothole Detection Maintainers</name>\n'
        '    <email>maintainer@example.com</email>\n'
        '  </author>\n'
        '  <description>Procedurally generated uneven terrain with varied potholes (no other obstacles).</description>\n'
        '</model>\n',
        encoding='utf-8',
    )

    (model_dir / 'model.sdf').write_text(
        '<?xml version="1.0"?>\n'
        '<sdf version="1.9">\n'
        '  <model name="pothole_terrain">\n'
        '    <static>true</static>\n'
        '    <pose>0 0 0 0 0 0</pose>\n'
        '    <link name="terrain_link">\n'
        '      <collision name="terrain_collision">\n'
        '        <geometry>\n'
        '          <mesh>\n'
        '            <uri>model://pothole_terrain/meshes/terrain_collision.obj</uri>\n'
        '          </mesh>\n'
        '        </geometry>\n'
        '        <surface>\n'
        '          <friction>\n'
        '            <ode>\n'
        '              <mu>1.05</mu>\n'
        '              <mu2>1.05</mu2>\n'
        '            </ode>\n'
        '          </friction>\n'
        '        </surface>\n'
        '      </collision>\n'
        '      <visual name="terrain_visual">\n'
        '        <cast_shadows>true</cast_shadows>\n'
        '        <geometry>\n'
        '          <mesh>\n'
        '            <uri>model://pothole_terrain/meshes/terrain_visual.obj</uri>\n'
        '          </mesh>\n'
        '        </geometry>\n'
        '        <material>\n'
        '          <ambient>0.75 0.75 0.75 1</ambient>\n'
        '          <diffuse>1.0 1.0 1.0 1</diffuse>\n'
        '          <specular>0.06 0.06 0.06 1</specular>\n'
        '          <pbr>\n'
        '            <metal>\n'
        '              <albedo_map>model://pothole_terrain/meshes/terrain_albedo.png</albedo_map>\n'
        '              <roughness>0.92</roughness>\n'
        '              <metalness>0.02</metalness>\n'
        '            </metal>\n'
        '          </pbr>\n'
        '        </material>\n'
        '      </visual>\n'
        '    </link>\n'
        '  </model>\n'
        '</sdf>\n',
        encoding='utf-8',
    )

    (worlds_dir / 'pothole_terrain.sdf').write_text(
        '<?xml version="1.0"?>\n'
        '<sdf version="1.9">\n'
        '  <world name="pothole_terrain_world">\n'
        '    <physics name="4ms" type="ignored">\n'
        '      <max_step_size>0.004</max_step_size>\n'
        '      <real_time_factor>1.0</real_time_factor>\n'
        '      <real_time_update_rate>250</real_time_update_rate>\n'
        '    </physics>\n'
        '\n'
        '    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>\n'
        '    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>\n'
        '    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>\n'
        '    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">\n'
        '      <render_engine>ogre2</render_engine>\n'
        '    </plugin>\n'
        '\n'
        '    <scene>\n'
        '      <ambient>0.48 0.50 0.54 1.0</ambient>\n'
        '      <background>0.68 0.78 0.88 1.0</background>\n'
        '      <shadows>true</shadows>\n'
        '    </scene>\n'
        '\n'
        '    <light type="directional" name="sun">\n'
        '      <cast_shadows>true</cast_shadows>\n'
        '      <pose>0 0 25 0 0 0</pose>\n'
        '      <diffuse>0.95 0.93 0.88 1</diffuse>\n'
        '      <specular>0.18 0.18 0.18 1</specular>\n'
        '      <attenuation>\n'
        '        <range>1000</range>\n'
        '        <constant>0.9</constant>\n'
        '        <linear>0.01</linear>\n'
        '        <quadratic>0.001</quadratic>\n'
        '      </attenuation>\n'
        '      <direction>-0.45 0.25 -0.85</direction>\n'
        '    </light>\n'
        '\n'
        '    <!-- Procedural uneven terrain with varied potholes (no other obstacles) -->\n'
        '    <include>\n'
        '      <uri>model://pothole_terrain</uri>\n'
        '      <pose>0 0 0 0 0 0</pose>\n'
        '    </include>\n'
        '  </world>\n'
        '</sdf>\n',
        encoding='utf-8',
    )

    manifest = {
        'seed': cfg.seed,
        'bounds': {
            'x_min': cfg.x_min,
            'x_max': cfg.x_max,
            'y_min': cfg.y_min,
            'y_max': cfg.y_max,
        },
        'roughness': cfg.roughness,
        'spawn_ground_z': round(spawn_z, 4),
        'num_potholes': len(potholes),
        'potholes': [asdict(p) for p in potholes],
    }
    (worlds_dir / 'pothole_ground_truth.json').write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8'
    )


def generate_world(output_dir: Path, cfg: TerrainConfig) -> dict:
    """Generate all terrain meshes, textures, SDF world, and ground truth."""
    output_dir = Path(output_dir).resolve()
    meshes_dir = output_dir / 'models' / 'pothole_terrain' / 'meshes'
    worlds_dir = output_dir / 'worlds'
    meshes_dir.mkdir(parents=True, exist_ok=True)
    worlds_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.seed)
    wave_params = _build_wave_params(rng)
    potholes = _sample_potholes(cfg, rng, wave_params)

    # Visual mesh (with UVs and vertex normals)
    vx = np.linspace(cfg.x_min, cfg.x_max, cfg.visual_nx)
    vy = np.linspace(cfg.y_min, cfg.y_max, cfg.visual_ny)
    vxg, vyg = np.meshgrid(vx, vy)
    vz, _, _ = evaluate_terrain(vxg, vyg, wave_params, potholes, cfg.roughness)
    _write_obj_mesh(
        meshes_dir / 'terrain_visual.obj',
        vxg, vyg, vz, cfg,
        mtl_name='terrain.mtl',
        include_uv=True,
        include_normals=True,
    )

    # Collision mesh (always exports vertex normals matching vertex count for DART/ODE)
    cx = np.linspace(cfg.x_min, cfg.x_max, cfg.collision_nx)
    cy = np.linspace(cfg.y_min, cfg.y_max, cfg.collision_ny)
    cxg, cyg = np.meshgrid(cx, cy)
    cz, _, _ = evaluate_terrain(cxg, cyg, wave_params, potholes, cfg.roughness)
    _write_obj_mesh(
        meshes_dir / 'terrain_collision.obj',
        cxg, cyg, cz, cfg,
        mtl_name='',
        include_uv=False,
        include_normals=True,
    )

    # Procedural UV-aligned albedo texture & DEM preview
    _generate_albedo_texture(
        meshes_dir / 'terrain_albedo.png', cfg, wave_params, potholes, rng
    )
    _write_heightmap_preview(
        output_dir / 'models' / 'pothole_terrain' / 'terrain_heightmap.png', vz
    )

    spawn_z = float(
        evaluate_terrain(
            np.array([0.0]), np.array([0.0]), wave_params, potholes, cfg.roughness
        )[0][0]
    )
    _write_gazebo_assets(output_dir, cfg, potholes, spawn_z)

    return {
        'output_dir': str(output_dir),
        'seed': cfg.seed,
        'num_potholes': len(potholes),
        'spawn_z': spawn_z,
        'z_min': float(vz.min()),
        'z_max': float(vz.max()),
    }


def _default_output_dir() -> Path:
    """Resolve package root (preferring source tree when editable/local)."""
    here = Path(__file__).resolve()
    candidate = here.parents[1]
    if (candidate / 'package.xml').is_file():
        return candidate
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory('rover_pothole_sim'))
    except Exception:
        return candidate


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Generate a procedural Gazebo Harmonic uneven terrain world with varied potholes.'
    )
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--num-potholes', type=int, default=22, help='Number of potholes (default: 22)')
    parser.add_argument('--roughness', type=float, default=1.0, help='Terrain undulation scale (default: 1.0)')
    parser.add_argument('--x-min', type=float, default=-6.0, help='Terrain min X in meters')
    parser.add_argument('--x-max', type=float, default=30.0, help='Terrain max X in meters')
    parser.add_argument('--y-min', type=float, default=-12.0, help='Terrain min Y in meters')
    parser.add_argument('--y-max', type=float, default=12.0, help='Terrain max Y in meters')
    parser.add_argument(
        '--output-dir',
        type=str,
        default='',
        help='Target rover_pothole_sim directory (defaults to package root)',
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir) if args.output_dir else _default_output_dir()
    cfg = TerrainConfig(
        seed=args.seed,
        num_potholes=args.num_potholes,
        roughness=args.roughness,
        x_min=args.x_min,
        x_max=args.x_max,
        y_min=args.y_min,
        y_max=args.y_max,
    )
    summary = generate_world(out_dir, cfg)
    print(
        'Generated pothole terrain world in %s (seed=%d, potholes=%d, z=[%.2f, %.2f] m)'
        % (
            summary['output_dir'],
            summary['seed'],
            summary['num_potholes'],
            summary['z_min'],
            summary['z_max'],
        )
    )


if __name__ == '__main__':
    main()
