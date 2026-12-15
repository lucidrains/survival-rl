#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "einops>=0.8.2",
#     "einx",
#     "ema-pytorch>=0.8.3",
#     "fire",
#     "imageio",
#     "imageio-ffmpeg",
#     "matplotlib",
#     "memmap-replay-buffer>=0.3.0",
#     "mujoco>=3.2.0",
#     "numpy",
#     "supermimic-pytorch>=0.2.0",
#     "survival-rl",
#     "torch>=2.5",
#     "torch-einops-utils>=0.2.10",
#     "tqdm",
#     "x-mlps-pytorch>=0.7.2",
# ]
# ///

"""
Interactive MuJoCo WASM + Three.js + Stereo VisionSimba browser server for the
6-room cluttered MicroDuck apartment trained with train_microduck_apartment.py.

Usage:
  uv run microduck_apartment_demo/serve.py --train
  uv run microduck_apartment_demo/serve.py
  uv run microduck_apartment_demo/serve.py videos/microduck_apartment/microduck_apartment.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

DEMO_DIR = Path(__file__).resolve().parent
REPO_DIR = DEMO_DIR.parent
UMAZE_DEMO_DIR = REPO_DIR / 'microduck_demo'

for p in (str(REPO_DIR), str(UMAZE_DEMO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from server_common import (
    BinaryPacker,
    VX_MAX,
    W_MAX,
    default,
    exists,
    make_demo_handler,
    pack_walker,
    resolve_walker_and_nav,
    run_train_script,
    serve_http,
)

from train_microduck_apartment import (
    APT_H,
    APT_W,
    CAM_ELEV_DEG,
    CAM_FOVY,
    CAM_FWD_OFFSET,
    CAM_HEIGHT,
    GOAL_RADIUS,
    GOAL_SCALE,
    POS_SCALE_X,
    POS_SCALE_Y,
    ROBOT_RADIUS,
    STEREO_BASELINE,
    VISION_C,
    VISION_H,
    VISION_W,
    WALL_HEIGHT,
    WALL_THICK,
    generate_apartment,
)

TRAIN_SCRIPT = REPO_DIR / 'train_microduck_apartment.py'
DEFAULT_TRAIN_DIR = REPO_DIR / 'videos/microduck_apartment'
DEFAULT_WALKER = REPO_DIR / 'videos/microduck_umaze_e2e/supermimic_cmd_walker.pt'
DEFAULT_NAV = DEFAULT_TRAIN_DIR / 'microduck_apartment.pt'
DEFAULT_BUNDLE = DEMO_DIR / 'assets/policies/apartment_policies.bin.gz'
POLICY_ROUTE = '/assets/policies/apartment_policies.bin.gz'

# pack SuperMimic walker + StereoVisionApartmentActor (VisionSimba + MLP/ResidualNormedMLP)

def pack_apartment_policies_bytes(
    walker_ckpt: Path,
    nav_ckpt: Path | None = None,
    *,
    source_label: str | None = None,
) -> bytes:
    packer = BinaryPacker()
    walker_cfg, nets, _ = pack_walker(walker_ckpt, packer, var_eps = 1e-8)

    nav_cfg = None
    vision_cfg = None

    if exists(nav_ckpt):
        n_saved = torch.load(nav_ckpt, map_location = 'cpu', weights_only = False)
        n_sd = n_saved['actor']

        # VisionSimba stereo encoder tensors (supports arbitrary depth & view count)
        stem_w = n_sd['vision.stem.1.weight'].detach().cpu().float().numpy()
        stem_b = n_sd['vision.stem.1.bias'].detach().cpu().float().numpy()
        view_emb = n_sd['vision.view_embed'].detach().cpu().float().numpy()

        raw_sp_w = n_sd['vision.pool.to_spatial.weight'].detach().cpu().float().numpy()
        norms = np.linalg.norm(raw_sp_w, axis = 1, keepdims = True)
        sp_w = raw_sp_w / np.maximum(norms, 1e-8)
        pool_scale = n_sd['vision.pool.scale'].detach().cpu().float().numpy()
        pool_bias = n_sd['vision.pool.bias'].detach().cpu().float().numpy()
        sp_w_scaled = sp_w * pool_scale[:, None]

        blocks = []
        bi = 0
        while f'vision.blocks.{bi}.1.weight' in n_sd:
            blocks.append({
                'norm': packer.ln(n_sd, f'vision.blocks.{bi}.0'),
                'fc1': packer.dense(n_sd, f'vision.blocks.{bi}.1'),
                'fc2': packer.dense(n_sd, f'vision.blocks.{bi}.3'),
            })
            bi += 1

        vision_cfg = {
            'views': int(view_emb.shape[0]),
            'vision_hist': int(n_saved.get('vision_hist', 1 if view_emb.shape[0] <= 2 else 2)),
            'channels': int(VISION_C),
            'height': int(VISION_H),
            'width': int(VISION_W),
            'dim': int(stem_w.shape[0]),
            'in_ch': int(stem_w.shape[1]),
            'k': int(stem_w.shape[2]),
            'stem_w': packer.add_f32(stem_w),
            'stem_b': packer.add_f32(stem_b),
            'stem_norm': packer.ln(n_sd, 'vision.stem_norm'),
            'view_embed': packer.add_f32(view_emb),
            'blocks': blocks,
            'proj_norm0': packer.ln(n_sd, 'vision.proj.0'),
            'proj_fc': packer.dense(n_sd, 'vision.proj.1'),
            'proj_norm1': packer.ln(n_sd, 'vision.proj.2'),
            'pool_w': packer.add_f32(sp_w_scaled),
            'pool_b': packer.add_f32(pool_bias),
            'pool_in': int(sp_w_scaled.shape[1]),
            'pool_out': int(sp_w_scaled.shape[0]),
            'vis_norm': packer.rmsn(n_sd, 'vis_norm'),
            'stereo_baseline': float(n_saved.get('stereo_baseline', STEREO_BASELINE)),
            'cam_fwd_offset': float(n_saved.get('cam_fwd_offset', CAM_FWD_OFFSET)),
            'cam_height': float(n_saved.get('cam_height', CAM_HEIGHT)),
            'cam_fovy': float(n_saved.get('cam_fovy', CAM_FOVY)),
            'cam_elev_deg': float(n_saved.get('cam_elev_deg', CAM_ELEV_DEG)),
        }

        nets['nav_state_enc'] = [
            packer.dense(n_sd, 'state_enc.0'),
            {'op': 'silu'},
            packer.rmsn(n_sd, 'state_enc.2'),
        ]

        # Support both deep ResidualNormedMLP (net.proj_in) and legacy plain MLP (net.layers.0.0)
        if 'net.proj_in.weight' in n_sd:
            nets['nav_head'] = packer.residual_normed_mlp(n_sd, 'net', final_tanh = False)
        else:
            nets['nav_head'] = [
                packer.dense(n_sd, 'net.layers.0.0'),
                {'op': 'silu'},
                packer.dense(n_sd, 'net.layers.1.0'),
                {'op': 'silu'},
                packer.dense(n_sd, 'net.layers.2'),
            ]

        nav_cfg = {
            'actor_type': str(n_saved.get('actor_type', 'det_tanh_v2')),
            'layout_seed': int(n_saved.get('layout_seed', 10000)),
            'goal_scale': float(n_saved.get('goal_scale', GOAL_SCALE)),
            'pos_scale_x': float(n_saved.get('pos_scale_x', POS_SCALE_X)),
            'pos_scale_y': float(n_saved.get('pos_scale_y', POS_SCALE_Y)),
            'init_conc': 4.0,
            'eps': 1e-5,
            'max_unimodal_floor': 50.0,
            'vx_max': VX_MAX,
            'w_max': W_MAX,
        }

    header = {
        'format': 'microduck_apartment_v1',
        'source': default(source_label, nav_ckpt.name if exists(nav_ckpt) else walker_ckpt.name),
        'walker': walker_cfg,
        'vision': vision_cfg,
        'nav': nav_cfg,
        'nets': nets,
    }
    return packer.finalize(b'SRLA', header)

# serialize procedural apartment layout to JSON for Three.js + browser collision/routing

def serialize_apartment(seed: int, clutter_min: int = 10, clutter_max: int = 16, clutter_seed: int | None = None) -> dict:
    lay = generate_apartment(seed, num_clutter_range = (clutter_min, clutter_max), clutter_seed = clutter_seed)

    def _box(b):
        return dict(cx = float(b.cx), cy = float(b.cy), cz = float(b.cz), sx = float(b.sx), sy = float(b.sy), sz = float(b.sz), yaw = float(b.yaw), rgba = [float(v) for v in b.rgba], kind = b.kind)

    def _cyl(c):
        return dict(cx = float(c.cx), cy = float(c.cy), cz = float(c.cz), r = float(c.r), half_h = float(c.half_h), rgba = [float(v) for v in c.rgba], kind = c.kind)

    def _sph(s):
        return dict(cx = float(s.cx), cy = float(s.cy), cz = float(s.cz), r = float(s.r), rgba = [float(v) for v in s.rgba], kind = s.kind)

    def _obs(o):
        return dict(shape = o.shape, cx = float(o.cx), cy = float(o.cy), sx = float(o.sx), sy = float(o.sy), yaw = float(o.yaw), kind = o.kind, label = o.label)

    outer_walls = [_box(w) for w in lay.outer_walls]
    interior_caps = [
        dict(cx = float(w.cx), cy = float(w.cy), cz = WALL_HEIGHT + 0.006, sx = float(w.sx) + 0.002, sy = float(w.sy) + 0.002, sz = 0.006, yaw = float(w.yaw), rgba = [0.36, 0.28, 0.21, 1.], kind = 'cap')
        for w in lay.interior_walls
    ]
    outer_caps = [
        dict(cx = w['cx'], cy = w['cy'], cz = WALL_HEIGHT + 0.006, sx = w['sx'] + 0.003, sy = w['sy'] + 0.003, sz = 0.006, yaw = w['yaw'], rgba = [0.28, 0.21, 0.15, 1.], kind = 'cap')
        for w in outer_walls
    ]

    return dict(
        seed = int(seed),
        clutter_seed = int(clutter_seed) if exists(clutter_seed) else int(seed),
        apt_w = APT_W,
        apt_h = APT_H,
        wall_thick = WALL_THICK,
        wall_height = WALL_HEIGHT,
        robot_radius = ROBOT_RADIUS,
        goal_radius = GOAL_RADIUS,
        rooms = {
            k: dict(name = v.name, x0 = float(v.x0), x1 = float(v.x1), y0 = float(v.y0), y1 = float(v.y1), center = [float(v.center[0]), float(v.center[1])])
            for k, v in lay.rooms.items()
        },
        doorways = [[float(d[0]), float(d[1])] for d in lay.doorways],
        outer_walls = outer_walls,
        outer_caps = outer_caps,
        interior_walls = [_box(w) for w in lay.interior_walls],
        interior_caps = interior_caps,
        floor_patches = [_box(p) for p in lay.floor_patches],
        vis_boxes = [_box(b) for b in lay.vis_boxes],
        vis_cyls = [_cyl(c) for c in lay.vis_cyls],
        clutter_boxes = [_box(b) for b in lay.clutter_boxes],
        clutter_cyls = [_cyl(c) for c in lay.clutter_cyls],
        clutter_spheres = [_sph(s) for s in lay.clutter_spheres],
        obstacles_2d = [_obs(o) for o in lay.obstacles_2d],
        tour_start_xy = [float(lay.tour_start_xy[0]), float(lay.tour_start_xy[1])],
        tour_start_yaw = float(lay.tour_start_yaw),
        tour_waypoints = [[float(p[0]), float(p[1])] for p in lay.tour_waypoints],
    )

def apartment_api(qs: dict[str, list[str]]) -> tuple[bytes, str]:
    seed = int(qs.get('seed', ['10000'])[0])
    cmin = max(0, min(24, int(qs.get('clutter_min', ['12'])[0])))
    cmax = max(cmin, min(24, int(qs.get('clutter_max', ['16'])[0])))
    cseed = int(qs['clutter_seed'][0]) if 'clutter_seed' in qs else None
    payload = json.dumps(serialize_apartment(seed, cmin, cmax, cseed), separators = (',', ':')).encode('utf-8')
    return payload, 'application/json; charset=utf-8'

# training from scratch

def train_from_scratch(
    out_dir: Path,
    *,
    phase1_iters: int = 240,
    phase2_iters: int = 105,
    walker_ckpt: Path | None = None,
    seed: int = 0,
    device: str | None = None,
    render_video: bool = True,
) -> tuple[Path, Path]:
    out_dir = out_dir.expanduser().resolve()
    train_args = [
        f'--video_dir={out_dir}',
        f'--phase1_iters={phase1_iters}',
        f'--phase2_iters={phase2_iters}',
        f'--seed={seed}',
        f'--render_video={render_video}',
    ]
    resolved_walker = walker_ckpt if exists(walker_ckpt) else (DEFAULT_WALKER if DEFAULT_WALKER.exists() else None)
    if exists(resolved_walker):
        resolved_walker = resolved_walker.expanduser().resolve()
        if not resolved_walker.exists():
            raise FileNotFoundError(f'walker checkpoint not found: {resolved_walker}')
        train_args.append(f'--phase1_ckpt={resolved_walker}')
    if exists(device):
        train_args.append(f'--device={device}')

    mode = f'Phase 2 stereo apartment (reusing {resolved_walker.name})' if exists(resolved_walker) else 'Phase 1 gait + Phase 2 stereo apartment from scratch'
    run_train_script(TRAIN_SCRIPT, out_dir, train_args, mode_desc = mode)

    trained_walker = default(resolved_walker, out_dir / 'supermimic_cmd_walker.pt').resolve()
    trained_nav = (out_dir / 'microduck_apartment.pt').resolve()
    if not trained_walker.exists() or not trained_nav.exists():
        raise FileNotFoundError(f'training completed without expected checkpoints in {out_dir}')
    return trained_walker, trained_nav

# cli

def main():
    ap = argparse.ArgumentParser(description = 'Interactive 3D MuJoCo WASM frontend for MicroDuck Stereo VisionSimba Apartment')
    ap.add_argument('policy_pos', nargs = '?', default = None, help = 'Path to microduck_apartment.pt or run directory (or output dir with --train)')
    ap.add_argument('--policy', '--nav', dest = 'policy_opt', default = None, help = 'Path to microduck_apartment.pt or run directory')
    ap.add_argument('--walker', default = None, help = 'Path to Phase 1 supermimic_cmd_walker.pt')
    ap.add_argument('--train', action = 'store_true', help = 'Train MicroDuck apartment policy from scratch before launching')
    ap.add_argument('--train-dir', default = None, help = 'Output directory for --train checkpoints and videos (default: videos/microduck_apartment)')
    ap.add_argument('--phase1-iters', type = int, default = 240, help = 'Phase 1 SuperMimic gait iterations (with --train)')
    ap.add_argument('--phase2-iters', type = int, default = 105, help = 'Phase 2 Survival-RL apartment iterations (with --train)')
    ap.add_argument('--seed', type = int, default = 0, help = 'Random seed (with --train)')
    ap.add_argument('--device', default = None, help = 'Torch device for training: cuda, mps, or cpu (with --train)')
    ap.add_argument('--no-video', action = 'store_true', help = 'Skip rendering offline training videos (with --train)')
    ap.add_argument('--save', action = 'store_true', help = 'Save packed policy bundle to assets/policies/')
    ap.add_argument('--host', default = '127.0.0.1')
    ap.add_argument('--port', type = int, default = 8001)
    ap.add_argument('--no-browser', action = 'store_true')
    args = ap.parse_args()

    if args.train:
        if exists(args.policy_opt):
            ap.error('--train cannot be combined with --policy/--nav; use --train-dir to choose the output directory')
        if exists(args.policy_pos) and exists(args.train_dir):
            ap.error('pass either a positional output directory or --train-dir, not both')
        if exists(args.policy_pos) and Path(args.policy_pos).suffix == '.pt':
            ap.error('with --train, pass an output directory rather than a .pt checkpoint path')

        out_dir = Path(args.train_dir or args.policy_pos) if exists(args.train_dir or args.policy_pos) else DEFAULT_TRAIN_DIR
        walker_arg = Path(args.walker) if exists(args.walker) else None
        walker_ckpt, nav_ckpt = train_from_scratch(
            out_dir,
            phase1_iters = args.phase1_iters,
            phase2_iters = args.phase2_iters,
            walker_ckpt = walker_arg,
            seed = args.seed,
            device = args.device,
            render_video = not args.no_video,
        )
    else:
        walker_ckpt, nav_ckpt = resolve_walker_and_nav(
            args.policy_opt or args.policy_pos,
            args.walker,
            repo_dir = REPO_DIR,
            nav_filename = 'microduck_apartment.pt',
            default_walker_paths = (DEFAULT_WALKER, DEFAULT_TRAIN_DIR / 'supermimic_cmd_walker.pt'),
            default_nav_path = DEFAULT_NAV,
            allow_none = DEFAULT_BUNDLE.exists(),
        )

    policy_bytes = None
    if exists(walker_ckpt):
        label = nav_ckpt.name if exists(nav_ckpt) else f'{walker_ckpt.name} (velocity)'
        policy_bytes = pack_apartment_policies_bytes(walker_ckpt, nav_ckpt, source_label = label)
        print(f'walker : {walker_ckpt}', flush = True)
        print(f'nav    : {default(nav_ckpt, "none (velocity only)")}', flush = True)
        print(f'bundle : {len(policy_bytes) / 1024:.1f} KB gzipped', flush = True)

        if args.save:
            DEFAULT_BUNDLE.parent.mkdir(parents = True, exist_ok = True)
            DEFAULT_BUNDLE.write_bytes(policy_bytes)
            print(f'saved  : {DEFAULT_BUNDLE}', flush = True)
    elif DEFAULT_BUNDLE.exists():
        print(f'bundle : {DEFAULT_BUNDLE}', flush = True)
    else:
        raise FileNotFoundError(f'no policy checkpoint given and {DEFAULT_BUNDLE} missing')

    handler = make_demo_handler(
        DEMO_DIR,
        policy_route = POLICY_ROUTE,
        policy_bytes = policy_bytes,
        shared_root = UMAZE_DEMO_DIR,
        shared_prefixes = ('/vendor/', '/assets/microduck/', '/js/shared/'),
        shared_file_map = {'/css/base.css': 'css/app.css'},
        api_routes = {'/api/apartment': apartment_api},
    )
    serve_http(args.host, args.port, handler, open_browser = not args.no_browser, fallback = True)

if __name__ == '__main__':
    main()
