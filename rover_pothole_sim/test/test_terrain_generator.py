import json
from pathlib import Path
import xml.etree.ElementTree as ET

from rover_pothole_sim.terrain_generator import TerrainConfig, generate_world


def test_terrain_generator_creates_complete_valid_world(tmp_path):
    cfg = TerrainConfig(
        seed=123,
        visual_nx=41,
        visual_ny=31,
        collision_nx=31,
        collision_ny=21,
        texture_width=256,
        texture_height=192,
        num_potholes=12,
    )
    summary = generate_world(tmp_path, cfg)
    assert summary['num_potholes'] >= 10
    assert summary['z_max'] > summary['z_min']

    # Check all required files exist
    expected = [
        tmp_path / 'models' / 'pothole_terrain' / 'model.config',
        tmp_path / 'models' / 'pothole_terrain' / 'model.sdf',
        tmp_path / 'models' / 'pothole_terrain' / 'terrain_heightmap.png',
        tmp_path / 'models' / 'pothole_terrain' / 'meshes' / 'terrain_visual.obj',
        tmp_path / 'models' / 'pothole_terrain' / 'meshes' / 'terrain_collision.obj',
        tmp_path / 'models' / 'pothole_terrain' / 'meshes' / 'terrain.mtl',
        tmp_path / 'models' / 'pothole_terrain' / 'meshes' / 'terrain_albedo.png',
        tmp_path / 'worlds' / 'pothole_terrain.sdf',
        tmp_path / 'worlds' / 'pothole_ground_truth.json',
    ]
    for path in expected:
        assert path.is_file() and path.stat().st_size > 0, f'Missing or empty: {path}'

    # Validate XML well-formedness of SDF and model.config, and single <physics> tag
    for xml_file in [
        tmp_path / 'models' / 'pothole_terrain' / 'model.config',
        tmp_path / 'models' / 'pothole_terrain' / 'model.sdf',
        tmp_path / 'worlds' / 'pothole_terrain.sdf',
    ]:
        ET.parse(xml_file)

    world_root = ET.parse(tmp_path / 'worlds' / 'pothole_terrain.sdf').getroot()
    world_elem = world_root.find('world')
    assert world_elem is not None
    assert len(world_elem.findall('physics')) == 1

    # Verify terrain_collision.obj ALWAYS exports vertex normals matching vertex count
    col_lines = (
        tmp_path / 'models' / 'pothole_terrain' / 'meshes' / 'terrain_collision.obj'
    ).read_text().splitlines()
    v_count = sum(1 for line in col_lines if line.startswith('v '))
    vn_count = sum(1 for line in col_lines if line.startswith('vn '))
    f_count = sum(1 for line in col_lines if line.startswith('f '))
    f_vn_count = sum(1 for line in col_lines if line.startswith('f ') and '//' in line)
    assert v_count > 0 and v_count == vn_count
    assert f_count > 0 and f_count == f_vn_count

    # Verify spawn zone (0, 0) is free of potholes and potholes vary in size & depth
    gt = json.loads((tmp_path / 'worlds' / 'pothole_ground_truth.json').read_text())
    potholes = gt['potholes']
    assert len(potholes) == summary['num_potholes']
    depths = [p['depth_m'] for p in potholes]
    radii = [p['radius_x'] for p in potholes]
    assert max(depths) - min(depths) > 0.05
    assert max(radii) - min(radii) > 0.15
    for p in potholes:
        dist_origin = (p['x'] ** 2 + p['y'] ** 2) ** 0.5
        assert dist_origin >= cfg.spawn_clear_radius + max(p['radius_x'], p['radius_y']) - 1e-3


def test_committed_default_world_and_urdf_xml_valid():
    pkg_root = Path(__file__).resolve().parents[1]
    for xml_path in [
        pkg_root / 'worlds' / 'pothole_terrain.sdf',
        pkg_root / 'models' / 'pothole_terrain' / 'model.sdf',
        pkg_root / 'models' / 'pothole_terrain' / 'model.config',
        pkg_root / 'urdf' / 'rover.urdf.xacro',
        pkg_root / 'package.xml',
    ]:
        assert xml_path.is_file(), f'Expected file missing: {xml_path}'
        ET.parse(xml_path)

    world_root = ET.parse(pkg_root / 'worlds' / 'pothole_terrain.sdf').getroot()
    assert len(world_root.find('world').findall('physics')) == 1

    col_lines = (
        pkg_root / 'models' / 'pothole_terrain' / 'meshes' / 'terrain_collision.obj'
    ).read_text().splitlines()
    v_count = sum(1 for line in col_lines if line.startswith('v '))
    vn_count = sum(1 for line in col_lines if line.startswith('vn '))
    assert v_count > 0 and v_count == vn_count
