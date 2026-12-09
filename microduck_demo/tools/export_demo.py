#!/usr/bin/env -S uv run --no-project --script
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "mujoco==3.7.0",
#     "numpy",
#     "torch>=2.5",
# ]
# ///

from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
DEMO_DIR = HERE.parent
REPO_DIR = DEMO_DIR.parent
sys.path.insert(0, str(DEMO_DIR))

from serve import NUM_JOINTS, VX_MAX, W_MAX, exists, pack_policies_bytes

# physics & maze constants (matching train_microduck_umaze.py)

CONTROL_HZ = 50
N_SUBSTEPS = 5
PHYSICS_DT = 1.0 / (CONTROL_HZ * N_SUBSTEPS)
ACTION_SCALE = 0.5
KP_MULT = 3.0
KV = 0.1
TRUNK_BODY = 1

CELL_SIZE = 0.54
WALL_HEIGHT = 0.24
GOAL_RADIUS = 0.17
WP_ADVANCE_RATIO = 0.26
LOW_STEPS_PER_HIGH = 25
MAX_MOCAP_WALLS = 128

UMAZE_LAYOUT = (
    (1, 1, 1, 1, 1),
    (1, 'S', 0, 0, 1),
    (1, 1, 1, 0, 1),
    (1, 'D', 0, 0, 1),
    (1, 1, 1, 1, 1),
)

SERPENTINE_LAYOUT = (
    (1, 1, 1, 1, 1, 1, 1),
    (1, 'S', 0, 0, 0, 0, 1),
    (1, 1, 1, 1, 1, 0, 1),
    (1, 0, 0, 0, 0, 0, 1),
    (1, 0, 1, 1, 1, 1, 1),
    (1, 0, 0, 0, 0, 'D', 1),
    (1, 1, 1, 1, 1, 1, 1),
)

LABYRINTH_LAYOUT = (
    (1, 1, 1, 1, 1, 1, 1, 1, 1),
    (1, 'S', 0, 0, 1, 0, 0, 0, 1),
    (1, 1, 1, 0, 1, 0, 1, 0, 1),
    (1, 0, 0, 0, 0, 0, 1, 0, 1),
    (1, 0, 1, 1, 1, 1, 1, 0, 1),
    (1, 0, 0, 0, 1, 0, 0, 0, 1),
    (1, 1, 1, 0, 1, 0, 1, 1, 1),
    (1, 'D', 0, 0, 0, 0, 0, 0, 1),
    (1, 1, 1, 1, 1, 1, 1, 1, 1),
)

GRAND_LAYOUT = (
    (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    (1, 'S', 0, 0, 1, 0, 0, 0, 1, 0, 1),
    (1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1),
    (1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1),
    (1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1),
    (1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1),
    (1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1),
    (1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1),
    (1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1),
    (1, 0, 1, 0, 0, 0, 0, 0, 1, 'D', 1),
    (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
)

MAZE_PRESETS = (
    ('umaze', 'U-Maze (5×5)', UMAZE_LAYOUT, math.pi * 0.5),
    ('serpentine', 'Serpentine (7×7)', SERPENTINE_LAYOUT, math.pi * 0.5),
    ('labyrinth', 'Labyrinth (9×9)', LABYRINTH_LAYOUT, math.pi * 0.5),
    ('grand', 'Grand Maze (11×11)', GRAND_LAYOUT, math.pi * 0.5),
)

# helpers

def microduck_dir() -> Path:
    rel = Path('microduck_rl/src/mjlab_microduck/robot/microduck')
    for root in (Path.home() / 'dl', REPO_DIR.parent, REPO_DIR):
        if (root / rel).exists():
            return root / rel
    raise FileNotFoundError('microduck mjcf directory not found')

def load_xml_model(root: ET.Element) -> mujoco.MjModel:
    with tempfile.NamedTemporaryFile(mode = 'w', suffix = '.xml') as f:
        f.write(ET.tostring(root, encoding = 'unicode'))
        f.flush()
        return mujoco.MjModel.from_xml_path(f.name)

def mesh_name(el: ET.Element) -> str:
    return el.get('name') or Path(el.get('file', '')).stem

def configure_actuators(model: mujoco.MjModel) -> mujoco.MjModel:
    model.opt.timestep = PHYSICS_DT
    model.actuator_gainprm[:, 0] *= KP_MULT
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    model.actuator_biasprm[:, 2] = -KV
    return model

# xml assembly & hull extraction

def build_base_xml(duck_dir: Path, include_maze_walls: bool) -> ET.Element:
    root = ET.parse(str(duck_dir / 'robot_walk.xml')).getroot()
    compiler = root.find('compiler')
    if exists(compiler):
        compiler.set('meshdir', str((duck_dir / 'assets').resolve()))

    trunk = root.find(".//body[@name='trunk_base']")
    worldbody = root.find('worldbody')
    assert exists(trunk) and exists(worldbody)

    if include_maze_walls:
        ET.SubElement(
            trunk, 'geom',
            name = 'trunk_wall_collider', type = 'cylinder', size = '0.085 0.018',
            pos = '0 0 -0.055', contype = '4', conaffinity = '4',
            friction = '0.01 0.001 0.001', group = '3',
        )

    ET.SubElement(
        worldbody, 'geom',
        name = 'floor', type = 'plane', pos = '0 0 0',
        size = '0 0 0.05', contype = '1', conaffinity = '1',
    )

    if include_maze_walls:
        half, half_h = 0.5 * CELL_SIZE, 0.5 * WALL_HEIGHT
        for i in range(MAX_MOCAP_WALLS):
            body = ET.SubElement(worldbody, 'body', name = f'mwall_{i}', mocap = 'true', pos = '0 0 -5')
            ET.SubElement(
                body, 'geom',
                name = f'mwall_g_{i}', type = 'box',
                size = f'{half:.4f} {half:.4f} {half_h:.4f}',
                contype = '4', conaffinity = '4', friction = '0.01 0.001 0.001',
            )

    kf = ET.parse(str(duck_dir / 'scene_walk.xml')).find('keyframe')
    if exists(kf):
        root.append(kf)

    return root

def strip_visuals_and_extract_hulls(root: ET.Element, maxhullvert: int = 256) -> ET.Element:
    for parent in root.iter():
        for child in list(parent):
            if child.tag == 'geom' and (child.get('class') == 'visual' or child.get('group') == '2'):
                parent.remove(child)

    used_meshes = {g.get('mesh') for g in root.iter('geom') if g.get('mesh')}
    asset = root.find('asset')
    assert exists(asset)

    for child in list(asset):
        if child.tag == 'mesh':
            if mesh_name(child) not in used_meshes:
                asset.remove(child)
            else:
                child.set('maxhullvert', str(maxhullvert))
        elif child.tag == 'material':
            asset.remove(child)

    for g in root.iter('geom'):
        g.attrib.pop('material', None)

    m0 = load_xml_model(root)

    # extract exact convex hull vertices for each collision mesh

    hull_verts = {}
    for mid in range(m0.nmesh):
        name = mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_MESH, mid)
        vadr, gadr = int(m0.mesh_vertadr[mid]), int(m0.mesh_graphadr[mid])
        hnv = int(m0.mesh_graph[gadr])
        gids = m0.mesh_graph[gadr + 2 + hnv : gadr + 2 + 2 * hnv]

        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, m0.mesh_quat[mid])
        hull_verts[name] = m0.mesh_vert[vadr + gids] @ mat.reshape(3, 3).T + m0.mesh_pos[mid]

    # bake trunk inertial frame sensors matching mj_objectVelocity(mjOBJ_BODY, TRUNK_BODY)

    trunk = root.find(".//body[@name='trunk_base']")
    assert exists(trunk)
    ET.SubElement(
        trunk, 'site', name = 'trunk_inertial',
        pos = ' '.join(f'{v:.17g}' for v in m0.body_ipos[TRUNK_BODY]),
        quat = ' '.join(f'{v:.17g}' for v in m0.body_iquat[TRUNK_BODY]),
    )
    ET.SubElement(trunk, 'site', name = 'trunk_origin', pos = '0 0 0', quat = '1 0 0 0')

    sens = root.find('sensor')
    if not exists(sens):
        sens = ET.SubElement(root, 'sensor')

    ET.SubElement(sens, 'gyro', name = 'trunk_in_ang_local', site = 'trunk_inertial')
    ET.SubElement(sens, 'framelinvel', name = 'trunk_in_lin_world', objtype = 'site', objname = 'trunk_inertial')

    for child in list(asset):
        if child.tag != 'mesh':
            continue
        name = mesh_name(child)
        child.set('name', name)
        child.attrib.pop('file', None)
        child.attrib.pop('maxhullvert', None)
        child.set('vertex', ' '.join(f'{v:.7g}' for v in hull_verts[name].reshape(-1)))

    return root

# exporters

def export_sim(duck_dir: Path, out_dir: Path, maxhullvert: int = 256):
    assert mujoco.__version__ == '3.7.0', f'expected mujoco==3.7.0, got {mujoco.__version__}'
    out_dir.mkdir(parents = True, exist_ok = True)

    meta = {
        'timestep': PHYSICS_DT,
        'substeps': N_SUBSTEPS,
        'control_dt': 1.0 / CONTROL_HZ,
        'low_steps_per_high': LOW_STEPS_PER_HIGH,
        'action_scale': ACTION_SCALE,
        'vx_max': VX_MAX,
        'w_max': W_MAX,
        'num_joints': NUM_JOINTS,
        'trunk_body': TRUNK_BODY,
        'models': {},
    }

    sensor_ids = {}
    for name, include_maze in (('open_floor', False), ('maze', True)):
        root = strip_visuals_and_extract_hulls(build_base_xml(duck_dir, include_maze), maxhullvert = maxhullvert)
        m = configure_actuators(load_xml_model(root))

        raw_mjb = out_dir / f'{name}.mjb'
        mujoco.mj_saveModel(m, str(raw_mjb))
        raw_bytes = raw_mjb.read_bytes()
        raw_mjb.unlink()

        gz_bytes = gzip.compress(raw_bytes, compresslevel = 9, mtime = 0)
        (out_dir / f'{name}.mjb.gz').write_bytes(gz_bytes)

        sensor_ids[name] = {
            'trunk_origin_site': int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'trunk_origin')),
            'ang_adr': int(m.sensor_adr[m.sensor('trunk_in_ang_local').id]),
            'lin_adr': int(m.sensor_adr[m.sensor('trunk_in_lin_world').id]),
        }
        meta['models'][name] = {'file': f'{name}.mjb.gz', 'nmocap': int(m.nmocap)}

        if name == 'open_floor':
            stand = m.key('STAND')
            meta.update(
                home_qpos = stand.qpos.tolist(),
                home_ctrl = stand.ctrl.tolist(),
                nq = int(m.nq),
                nv = int(m.nv),
                nu = int(m.nu),
            )

        print(f'{name}.mjb.gz: {len(raw_bytes) / 1024:.1f} KB -> {len(gz_bytes) / 1024:.1f} KB gz')

    assert sensor_ids['open_floor'] == sensor_ids['maze']
    meta.update(sensor_ids['open_floor'])
    meta['maze'] = {
        'cell_size': CELL_SIZE,
        'wall_height': WALL_HEIGHT,
        'goal_radius': GOAL_RADIUS,
        'wp_advance_ratio': WP_ADVANCE_RATIO,
        'max_walls': MAX_MOCAP_WALLS,
        'presets': [
            {'id': pid, 'label': label, 'layout': [list(r) for r in layout], 'start_yaw': round(yaw, 6)}
            for pid, label, layout, yaw in MAZE_PRESETS
        ],
    }

    (out_dir / 'sim.json').write_text(json.dumps(meta, indent = 2))

def export_visual_meshes(duck_dir: Path, meshopt_dir: Path, out_dir: Path):
    m = load_xml_model(build_base_xml(duck_dir, include_maze_walls = False))

    bodies = []
    for b in range(1, m.nbody):
        j = int(m.body_jntadr[b])
        bodies.append({
            'name': mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f'body_{b}',
            'parent': int(m.body_parentid[b]) - 1,
            'pos': np.round(m.body_pos[b], 6).tolist(),
            'quat': np.round(m.body_quat[b], 6).tolist(),
            'joint': None if j < 0 else {
                'type': int(m.jnt_type[j]),
                'axis': np.round(m.jnt_axis[j], 6).tolist(),
                'qadr': int(m.jnt_qposadr[j]),
            },
        })

    geoms, mesh_remap = [], {}
    for g in range(m.ngeom):
        if m.geom_group[g] != 2 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = int(m.geom_dataid[g])
        mesh_remap.setdefault(mid, len(mesh_remap))
        mat = int(m.geom_matid[g])
        rgba = (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).tolist()
        geoms.append({
            'body': int(m.geom_bodyid[g]) - 1,
            'mesh': mesh_remap[mid],
            'pos': np.round(m.geom_pos[g], 7).tolist(),
            'quat': np.round(m.geom_quat[g], 7).tolist(),
            'rgba': [round(c, 4) for c in rgba],
        })

    vert = np.asarray(m.mesh_vert, np.float32)
    norm = np.asarray(m.mesh_normal, np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        raw_path, spec_path = Path(tmp) / 'raw.bin', Path(tmp) / 'model.json'
        meshes, offset = [], 0

        with open(raw_path, 'wb') as raw:
            for mid in mesh_remap:
                v0, f0, n0, nf = int(m.mesh_vertadr[mid]), int(m.mesh_faceadr[mid]), int(m.mesh_normaladr[mid]), int(m.mesh_facenum[mid])
                face = np.asarray(m.mesh_face[f0 : f0 + nf], np.int64) + v0
                f_nrm = np.asarray(m.mesh_facenormal[f0 : f0 + nf], np.int64) + n0

                corners = np.concatenate([vert[face.reshape(-1)], norm[f_nrm.reshape(-1)]], axis = 1)
                unique, inverse = np.unique(corners, axis = 0, return_inverse = True)

                idx = inverse.reshape(-1).astype(np.uint32)
                pos = np.ascontiguousarray(unique[:, :3], np.float32)
                nrm = np.ascontiguousarray(unique[:, 3:], np.float32)
                nrm /= np.maximum(np.linalg.norm(nrm, axis = 1, keepdims = True), 1e-12)

                for arr in (pos, nrm, idx):
                    raw.write(arr.tobytes())

                meshes.append({'nv': int(len(pos)), 'nf': nf, 'raw': offset})
                offset += pos.nbytes + nrm.nbytes + idx.nbytes

        spec_path.write_text(json.dumps({'bodies': bodies, 'meshes': meshes, 'geoms': geoms}))
        subprocess.run(
            ['node', str(HERE / 'pack_meshes.mjs'), str(spec_path), str(raw_path), str(meshopt_dir), str(out_dir)],
            check = True,
        )

def export_policies(walker_ckpt: Path, nav_ckpt: Path, out_path: Path):
    gz = pack_policies_bytes(walker_ckpt, nav_ckpt)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    out_path.write_bytes(gz)
    print(f'{out_path.name}: {len(gz) / 1024:.1f} KB gz')

# cli

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--walker', default = str(REPO_DIR / 'videos/microduck_umaze_e2e/supermimic_cmd_walker.pt'))
    ap.add_argument('--nav', default = str(REPO_DIR / 'videos/microduck_umaze_e2e/microduck_umaze_e2e.pt'))
    ap.add_argument('--meshopt', required = True, help = 'Path to meshoptimizer npm package folder')
    ap.add_argument('--maxhullvert', type = int, default = 256)
    args = ap.parse_args()

    duck_dir = microduck_dir()
    export_sim(duck_dir, DEMO_DIR / 'assets/microduck', maxhullvert = args.maxhullvert)
    export_visual_meshes(duck_dir, Path(args.meshopt).resolve(), DEMO_DIR / 'assets/microduck')
    export_policies(Path(args.walker), Path(args.nav), DEMO_DIR / 'assets/policies/microduck_policies.bin.gz')

if __name__ == '__main__':
    main()
