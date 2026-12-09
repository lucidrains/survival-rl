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
import gzip
import http.server
import json
import socketserver
import struct
import webbrowser
from pathlib import Path

import numpy as np
import torch

# constants

DEMO_DIR = Path(__file__).resolve().parent
REPO_DIR = DEMO_DIR.parent
DEFAULT_BUNDLE = DEMO_DIR / 'assets/policies/microduck_policies.bin.gz'
POLICY_ROUTE = '/assets/policies/microduck_policies.bin.gz'

DIM_PROPRIO = 34
NUM_JOINTS = 14
DIM_CMD = 2
VX_MAX = 0.16
W_MAX = 0.85

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def first_existing(paths):
    return next((p for p in paths if p.exists()), None)

# policy packing

def pack_policies_bytes(
    walker_ckpt: Path,
    nav_ckpt: Path | None = None,
    *,
    source_label: str | None = None,
) -> bytes:
    w_saved = torch.load(walker_ckpt, map_location = 'cpu', weights_only = False)
    w_sd = w_saved['actor']
    obs_norm = w_saved['obs_normalizer']

    count = float(obs_norm['count'].item())
    mean = obs_norm['mean'].float().numpy()
    m2 = obs_norm['m2'].float().numpy()
    min_std = float(obs_norm['min_std'].item()) if 'min_std' in obs_norm else 0.0

    std = np.sqrt(m2 / max(count, 1.0) + 1e-5)
    if min_std > 0.0:
        std = np.maximum(std, min_std)

    if count < 2:
        mean = np.zeros_like(mean)
        std = np.ones_like(std)

    chunks, offset = [], 0

    def add_f32(arr) -> int:
        nonlocal offset
        data = np.ascontiguousarray(arr, dtype = np.float32).tobytes()
        at = offset
        chunks.append(data)
        offset += len(data)
        return at

    def dense(sd, prefix):
        w = sd[f'{prefix}.weight'].detach().cpu().float().numpy()
        b = sd[f'{prefix}.bias'].detach().cpu().float().numpy()
        out_dim, in_dim = w.shape
        return {'op': 'dense', 'in': int(in_dim), 'out': int(out_dim), 'w': add_f32(w), 'b': add_f32(b)}

    def ln(sd, prefix):
        g = sd[f'{prefix}.gamma'].detach().cpu().float().numpy() + 1.0
        return {'op': 'ln', 'n': int(g.size), 'g': add_f32(g), 'eps': 1e-5}

    nets = {
        'walker_proprio_enc': [
            dense(w_sd, 'proprio_enc.layers.0.0'),
            ln(w_sd, 'proprio_enc.layers.0.1'),
            {'op': 'silu'},
            dense(w_sd, 'proprio_enc.layers.1.0'),
        ],
        'walker_cmd_enc': [
            dense(w_sd, 'cmd_enc.layers.0.0'),
            {'op': 'silu'},
            dense(w_sd, 'cmd_enc.layers.1'),
        ],
        'walker_head': [
            dense(w_sd, 'head.layers.0.0'),
            ln(w_sd, 'head.layers.0.1'),
            {'op': 'silu'},
            dense(w_sd, 'head.layers.1.0'),
            ln(w_sd, 'head.layers.1.1'),
            {'op': 'silu'},
            dense(w_sd, 'head.layers.2.0'),
            {'op': 'tanh'},
        ],
    }

    nav_cfg = None
    if exists(nav_ckpt):
        n_sd = torch.load(nav_ckpt, map_location = 'cpu', weights_only = False)['actor']
        nets['nav_actor'] = [
            dense(n_sd, 'net.layers.0.0'),
            {'op': 'silu'},
            dense(n_sd, 'net.layers.1.0'),
            {'op': 'silu'},
            dense(n_sd, 'net.layers.2'),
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
        'walker': {
            'obs_window': int(w_saved.get('obs_window', 6)),
            'action_window': int(w_saved.get('action_window', 3)),
            'dim_proprio': DIM_PROPRIO,
            'dim_action': NUM_JOINTS,
            'dim_cmd': DIM_CMD,
            'vx_max': VX_MAX,
            'w_max': W_MAX,
            'obs_mean': add_f32(mean),
            'obs_std': add_f32(std),
            'eval': w_saved.get('eval'),
        },
        'nav': nav_cfg,
        'nets': nets,
    }

    header_bytes = json.dumps(header, separators = (',', ':')).encode('utf-8')
    header_bytes += b' ' * ((4 - (12 + len(header_bytes)) % 4) % 4)

    raw = b'SRLP' + struct.pack('<II', 1, len(header_bytes)) + header_bytes + b''.join(chunks)
    return gzip.compress(raw, compresslevel = 6, mtime = 0)

# checkpoint resolution

def resolve_checkpoints(policy_arg: str | None, walker_arg: str | None) -> tuple[Path | None, Path | None]:
    if not exists(policy_arg) and not exists(walker_arg):
        return None, None

    walker_path = Path(walker_arg).expanduser() if exists(walker_arg) else None
    nav_path = None

    if exists(policy_arg):
        p = Path(policy_arg).expanduser()
        if not p.exists():
            raise FileNotFoundError(f'policy not found: {p}')

        if p.is_dir():
            nav_path = first_existing([p / 'microduck_umaze_e2e.pt'])
            walker_path = default(walker_path, first_existing([p / 'supermimic_cmd_walker.pt']))
            if not exists(nav_path) and not exists(walker_path):
                raise FileNotFoundError(f'no microduck checkpoints found in {p}')
        else:
            ckpt = torch.load(p, map_location = 'cpu', weights_only = False)
            if not isinstance(ckpt, dict) or 'actor' not in ckpt:
                raise ValueError(f'unrecognized checkpoint format: {p}')

            if 'obs_normalizer' in ckpt:
                walker_path = p
                nav_path = first_existing([p.parent / 'microduck_umaze_e2e.pt'])
            else:
                nav_path = p
                if not exists(walker_path):
                    hint = ckpt.get('walker_ckpt')
                    candidates = [p.parent / 'supermimic_cmd_walker.pt']
                    if exists(hint):
                        hp = Path(hint)
                        candidates = [hp, REPO_DIR / hp, p.parent / hp.name, *candidates]
                    walker_path = first_existing(candidates)

    if not exists(walker_path) or not walker_path.exists():
        raise FileNotFoundError('walker checkpoint not found; pass --walker <path/to/supermimic_cmd_walker.pt>')

    return walker_path.resolve(), nav_path.resolve() if exists(nav_path) else None

# http server

def make_handler(policy_bytes: bytes | None):
    class Handler(http.server.SimpleHTTPRequestHandler):
        extensions_map = {
            **http.server.SimpleHTTPRequestHandler.extensions_map,
            '.js': 'application/javascript; charset=utf-8',
            '.mjs': 'application/javascript; charset=utf-8',
            '.wasm': 'application/wasm',
            '.json': 'application/json; charset=utf-8',
            '.gz': 'application/octet-stream',
        }

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory = str(DEMO_DIR), **kwargs)

        def end_headers(self):
            self.send_header('Cache-Control', 'no-cache')
            super().end_headers()

        def do_GET(self):
            if exists(policy_bytes) and self.path.split('?', 1)[0] == POLICY_ROUTE:
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(len(policy_bytes)))
                self.end_headers()
                self.wfile.write(policy_bytes)
                return
            super().do_GET()

        def log_message(self, format, *args):
            pass

    return Handler

class ReusableTCPServer(socketserver.TCPServer):
    allow_reuse_address = True

# cli

def main():
    ap = argparse.ArgumentParser(description = 'Interactive 3D MuJoCo WASM frontend for MicroDuck policies')
    ap.add_argument('policy_pos', nargs = '?', default = None, help = 'Path to policy .pt or run directory')
    ap.add_argument('--policy', '--nav', dest = 'policy_opt', default = None, help = 'Path to policy .pt or run directory')
    ap.add_argument('--walker', default = None, help = 'Explicit path to supermimic_cmd_walker.pt')
    ap.add_argument('--save', action = 'store_true', help = 'Save packed policy bundle to assets/policies/')
    ap.add_argument('--host', default = '127.0.0.1')
    ap.add_argument('--port', type = int, default = 8000)
    ap.add_argument('--no-browser', action = 'store_true')
    args = ap.parse_args()

    walker_ckpt, nav_ckpt = resolve_checkpoints(args.policy_opt or args.policy_pos, args.walker)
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

    url = f'http://{args.host}:{args.port}/'
    with ReusableTCPServer((args.host, args.port), make_handler(policy_bytes)) as httpd:
        print(f'serving -> {url} (Ctrl+C to stop)', flush = True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print('\nstopped.')

if __name__ == '__main__':
    main()
