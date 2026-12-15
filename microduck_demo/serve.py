#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "numpy",
#     "torch>=2.5",
# ]
# ///

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

DEMO_DIR = Path(__file__).resolve().parent
REPO_DIR = DEMO_DIR.parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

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

TRAIN_SCRIPT = REPO_DIR / 'train_microduck_umaze.py'
DEFAULT_TRAIN_DIR = REPO_DIR / 'videos/microduck_umaze_e2e'
DEFAULT_BUNDLE = DEMO_DIR / 'assets/policies/microduck_policies.bin.gz'
POLICY_ROUTE = '/assets/policies/microduck_policies.bin.gz'

# policy packing

def pack_policies_bytes(
    walker_ckpt: Path,
    nav_ckpt: Path | None = None,
    *,
    source_label: str | None = None,
) -> bytes:
    packer = BinaryPacker()
    walker_cfg, nets, _ = pack_walker(walker_ckpt, packer, var_eps = 1e-5)

    nav_cfg = None
    if exists(nav_ckpt):
        n_sd = torch.load(nav_ckpt, map_location = 'cpu', weights_only = False)['actor']
        nets['nav_actor'] = [
            packer.dense(n_sd, 'net.layers.0.0'),
            {'op': 'silu'},
            packer.dense(n_sd, 'net.layers.1.0'),
            {'op': 'silu'},
            packer.dense(n_sd, 'net.layers.2'),
        ]
        nav_cfg = {
            'pos_scale': 2.2,
            'init_conc': 4.0,
            'eps': 1e-5,
            'max_unimodal_floor': 50.0,
            'vx_max': VX_MAX,
            'w_max': W_MAX,
            'open_floor_anchor': [1.08, 1.62],
            'open_floor_max_r': 0.65,
        }

    header = {
        'format': 'microduck_srl_v1',
        'source': default(source_label, nav_ckpt.name if exists(nav_ckpt) else walker_ckpt.name),
        'walker': walker_cfg,
        'nav': nav_cfg,
        'nets': nets,
    }
    return packer.finalize(b'SRLP', header)

# training from scratch

def train_from_scratch(
    out_dir: Path,
    *,
    phase1_iters: int = 240,
    phase2_iters: int = 100,
    walker_ckpt: Path | None = None,
    waypoints: str | None = None,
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

    if exists(walker_ckpt):
        walker_ckpt = walker_ckpt.expanduser().resolve()
        if not walker_ckpt.exists():
            raise FileNotFoundError(f'walker checkpoint not found: {walker_ckpt}')
        train_args.append(f'--phase1_ckpt={walker_ckpt}')

    if exists(waypoints):
        train_args.append(f'--waypoints={waypoints}')

    if exists(device):
        train_args.append(f'--device={device}')

    mode = f'Phase 2 waypoint (reusing {walker_ckpt.name})' if exists(walker_ckpt) else 'Phase 1 gait + Phase 2 waypoint from scratch'
    run_train_script(TRAIN_SCRIPT, out_dir, train_args, mode_desc = mode)

    trained_walker = default(walker_ckpt, out_dir / 'supermimic_cmd_walker.pt').resolve()
    trained_nav = (out_dir / 'microduck_umaze_e2e.pt').resolve()
    if not trained_walker.exists() or not trained_nav.exists():
        raise FileNotFoundError(f'training completed without expected checkpoints in {out_dir}')
    return trained_walker, trained_nav

# cli

def main():
    ap = argparse.ArgumentParser(description = 'Interactive 3D MuJoCo WASM frontend for MicroDuck U-Maze policies')
    ap.add_argument('policy_pos', nargs = '?', default = None, help = 'Path to policy .pt or run directory (or output dir with --train)')
    ap.add_argument('--policy', '--nav', dest = 'policy_opt', default = None, help = 'Path to policy .pt or run directory')
    ap.add_argument('--walker', default = None, help = 'Explicit path to supermimic_cmd_walker.pt (reused for Phase 1 with --train)')
    ap.add_argument('--train', action = 'store_true', help = 'Train MicroDuck gait + waypoint navigator from scratch before launching')
    ap.add_argument('--train-dir', default = None, help = 'Output directory for --train checkpoints and videos (default: videos/microduck_umaze_e2e)')
    ap.add_argument('--phase1-iters', type = int, default = 240, help = 'Phase 1 SuperMimic gait iterations (with --train)')
    ap.add_argument('--phase2-iters', type = int, default = 100, help = 'Phase 2 Survival-RL waypoint iterations (with --train)')
    ap.add_argument('--waypoints', default = None, help = 'Custom eval waypoints "x1,y1;x2,y2;..." (with --train)')
    ap.add_argument('--seed', type = int, default = 0, help = 'Random seed (with --train)')
    ap.add_argument('--device', default = None, help = 'Torch device for training: cuda, mps, or cpu (with --train)')
    ap.add_argument('--no-video', action = 'store_true', help = 'Skip rendering offline training videos (with --train)')
    ap.add_argument('--save', action = 'store_true', help = 'Save packed policy bundle to assets/policies/')
    ap.add_argument('--host', default = '127.0.0.1')
    ap.add_argument('--port', type = int, default = 8000)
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
            waypoints = args.waypoints,
            seed = args.seed,
            device = args.device,
            render_video = not args.no_video,
        )
    else:
        walker_ckpt, nav_ckpt = resolve_walker_and_nav(
            args.policy_opt or args.policy_pos,
            args.walker,
            repo_dir = REPO_DIR,
            nav_filename = 'microduck_umaze_e2e.pt',
            allow_none = True,
        )

    policy_bytes = None
    if exists(walker_ckpt):
        label = nav_ckpt.name if exists(nav_ckpt) else f'{walker_ckpt.name} (velocity)'
        policy_bytes = pack_policies_bytes(walker_ckpt, nav_ckpt, source_label = label)

        print(f'walker : {walker_ckpt}', flush = True)
        print(f'nav    : {default(nav_ckpt, "none (velocity only)")}', flush = True)
        print(f'bundle : {len(policy_bytes) / 1024:.1f} KB', flush = True)

        if args.save:
            DEFAULT_BUNDLE.parent.mkdir(parents = True, exist_ok = True)
            DEFAULT_BUNDLE.write_bytes(policy_bytes)
            print(f'saved  : {DEFAULT_BUNDLE}', flush = True)
    elif DEFAULT_BUNDLE.exists():
        print(f'bundle : {DEFAULT_BUNDLE}', flush = True)
    else:
        raise FileNotFoundError(f'no policy checkpoint given and {DEFAULT_BUNDLE} missing')

    handler = make_demo_handler(DEMO_DIR, policy_route = POLICY_ROUTE, policy_bytes = policy_bytes)
    serve_http(args.host, args.port, handler, open_browser = not args.no_browser, fallback = args.train)

if __name__ == '__main__':
    main()
