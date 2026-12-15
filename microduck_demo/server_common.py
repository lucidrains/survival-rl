"""Shared policy packing, checkpoint resolution, training launcher, and HTTP server utilities
used by both microduck_demo (U-Maze) and microduck_apartment_demo (6-Room Apartment)."""

from __future__ import annotations

import errno
import gzip
import http.server
import json
import os
import shutil
import socketserver
import struct
import subprocess
import sys
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Callable

import numpy as np
import torch

DIM_PROPRIO = 34
NUM_JOINTS = 14
DIM_CMD = 2
VX_MAX = 0.16
W_MAX = 0.85

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def first_existing(paths):
    return next((p for p in paths if exists(p) and Path(p).exists()), None)

# compact float32 binary packer for browser JS NetRunner

class BinaryPacker:
    def __init__(self):
        self.chunks: list[bytes] = []
        self.offset = 0

    def add_f32(self, arr) -> int:
        data = np.ascontiguousarray(arr, dtype = np.float32).tobytes()
        at = self.offset
        self.chunks.append(data)
        self.offset += len(data)
        return at

    def dense(self, sd: dict, prefix: str) -> dict:
        w = sd[f'{prefix}.weight'].detach().cpu().float().numpy()
        b = sd[f'{prefix}.bias'].detach().cpu().float().numpy()
        out_dim, in_dim = w.shape
        return {'op': 'dense', 'in': int(in_dim), 'out': int(out_dim), 'w': self.add_f32(w), 'b': self.add_f32(b)}

    def ln(self, sd: dict, prefix: str, eps: float = 1e-5) -> dict:
        g = sd[f'{prefix}.gamma'].detach().cpu().float().numpy() + 1.0
        return {'op': 'ln', 'n': int(g.size), 'g': self.add_f32(g), 'eps': eps}

    def rmsn(self, sd: dict, prefix: str, eps: float = 1.1920929e-7) -> dict:
        g = sd[f'{prefix}.weight'].detach().cpu().float().numpy()
        return {'op': 'rmsnorm', 'n': int(g.size), 'g': self.add_f32(g), 'eps': eps}

    def residual_normed_mlp(self, sd: dict, prefix: str, *, final_tanh: bool = False) -> list[dict]:
        """Serialize x_mlps_pytorch.ResidualNormedMLP of any depth/residual_every."""
        ops: list[dict] = []
        if f'{prefix}.proj_in.weight' in sd:
            ops.append(self.dense(sd, f'{prefix}.proj_in'))

        bi = 0
        while f'{prefix}.layers.{bi}.layers.0.0.weight' in sd:
            ops.append({'op': 'res_push'})
            si = 0
            while f'{prefix}.layers.{bi}.layers.{si}.0.weight' in sd:
                ops.append(self.dense(sd, f'{prefix}.layers.{bi}.layers.{si}.0'))
                norm_key = f'{prefix}.layers.{bi}.layers.{si}.1'
                if f'{norm_key}.gamma' in sd:
                    ops.append(self.ln(sd, norm_key))
                elif f'{norm_key}.weight' in sd:
                    ops.append(self.rmsn(sd, norm_key))
                ops.append({'op': 'silu'})
                si += 1
            ops.append({'op': 'res_add'})
            bi += 1

        if f'{prefix}.final_norm.gamma' in sd:
            ops.append(self.ln(sd, f'{prefix}.final_norm'))
        elif f'{prefix}.final_norm.weight' in sd:
            ops.append(self.rmsn(sd, f'{prefix}.final_norm'))

        if f'{prefix}.proj_out.weight' in sd:
            ops.append(self.dense(sd, f'{prefix}.proj_out'))

        if final_tanh:
            ops.append({'op': 'tanh'})
        return ops

    def finalize(self, magic: bytes, header: dict) -> bytes:
        assert len(magic) == 4
        header_bytes = json.dumps(header, separators = (',', ':')).encode('utf-8')
        header_bytes += b' ' * ((4 - (12 + len(header_bytes)) % 4) % 4)
        raw = magic + struct.pack('<II', 1, len(header_bytes)) + header_bytes + b''.join(self.chunks)
        return gzip.compress(raw, compresslevel = 6, mtime = 0)

def pack_walker(walker_ckpt: Path, packer: BinaryPacker, *, var_eps: float = 1e-5) -> tuple[dict, dict, dict]:
    """Pack the shared 50 Hz SuperMimic CommandWalkerActor into packer."""
    w_saved = torch.load(walker_ckpt, map_location = 'cpu', weights_only = False)
    w_sd = w_saved['actor']
    obs_norm = w_saved['obs_normalizer']

    count = float(obs_norm['count'].item())
    mean = obs_norm['mean'].float().numpy()
    m2 = obs_norm['m2'].float().numpy()
    min_std = float(obs_norm['min_std'].item()) if 'min_std' in obs_norm else 0.0

    std = np.sqrt(m2 / max(count, 1.0) + var_eps)
    if min_std > 0.0:
        std = np.maximum(std, min_std)
    if count < 2:
        mean = np.zeros_like(mean)
        std = np.ones_like(std)

    nets = {
        'walker_proprio_enc': [
            packer.dense(w_sd, 'proprio_enc.layers.0.0'),
            packer.ln(w_sd, 'proprio_enc.layers.0.1'),
            {'op': 'silu'},
            packer.dense(w_sd, 'proprio_enc.layers.1.0'),
        ],
        'walker_cmd_enc': [
            packer.dense(w_sd, 'cmd_enc.layers.0.0'),
            {'op': 'silu'},
            packer.dense(w_sd, 'cmd_enc.layers.1'),
        ],
        'walker_head': [
            packer.dense(w_sd, 'head.layers.0.0'),
            packer.ln(w_sd, 'head.layers.0.1'),
            {'op': 'silu'},
            packer.dense(w_sd, 'head.layers.1.0'),
            packer.ln(w_sd, 'head.layers.1.1'),
            {'op': 'silu'},
            packer.dense(w_sd, 'head.layers.2.0'),
            {'op': 'tanh'},
        ],
    }

    walker_cfg = {
        'obs_window': int(w_saved.get('obs_window', 6)),
        'action_window': int(w_saved.get('action_window', 3)),
        'dim_proprio': DIM_PROPRIO,
        'dim_action': NUM_JOINTS,
        'dim_cmd': DIM_CMD,
        'vx_max': VX_MAX,
        'w_max': W_MAX,
        'obs_mean': packer.add_f32(mean),
        'obs_std': packer.add_f32(std),
        'eval': w_saved.get('eval'),
    }
    return walker_cfg, nets, w_saved

# checkpoint resolution & training runner

def resolve_walker_and_nav(
    policy_arg: str | None,
    walker_arg: str | None,
    *,
    repo_dir: Path,
    nav_filename: str,
    default_walker_paths: tuple[Path, ...] = (),
    default_nav_path: Path | None = None,
    allow_none: bool = True,
) -> tuple[Path | None, Path | None]:
    if not exists(policy_arg) and not exists(walker_arg):
        if allow_none and not (exists(default_nav_path) and default_nav_path.exists()):
            return None, None
        walker_path = first_existing(default_walker_paths)
        nav_path = default_nav_path if (exists(default_nav_path) and default_nav_path.exists()) else None
        if not exists(walker_path):
            if allow_none:
                return None, None
            raise FileNotFoundError(f'walker checkpoint not found; pass --walker <path/to/supermimic_cmd_walker.pt>')
        return walker_path.resolve(), nav_path.resolve() if exists(nav_path) else None

    walker_path = Path(walker_arg).expanduser() if exists(walker_arg) else None
    nav_path = None

    if exists(policy_arg):
        p = Path(policy_arg).expanduser()
        if not p.exists():
            raise FileNotFoundError(f'policy not found: {p}')

        if p.is_dir():
            nav_path = first_existing([p / nav_filename])
            walker_path = default(walker_path, first_existing([p / 'supermimic_cmd_walker.pt', *default_walker_paths]))
            if not exists(nav_path) and not exists(walker_path):
                raise FileNotFoundError(f'no microduck checkpoints found in {p}')
        else:
            ckpt = torch.load(p, map_location = 'cpu', weights_only = False)
            if not isinstance(ckpt, dict) or 'actor' not in ckpt:
                raise ValueError(f'unrecognized checkpoint format: {p}')

            if 'obs_normalizer' in ckpt:
                walker_path = p
                nav_path = first_existing([p.parent / nav_filename])
            else:
                nav_path = p
                if not exists(walker_path):
                    hint = ckpt.get('walker_ckpt')
                    cands = [p.parent / 'supermimic_cmd_walker.pt', *default_walker_paths]
                    if exists(hint):
                        hp = Path(hint)
                        cands = [hp, repo_dir / hp, p.parent / hp.name, *cands]
                    walker_path = first_existing(cands)

    if not exists(walker_path) or not walker_path.exists():
        raise FileNotFoundError('walker checkpoint not found; pass --walker <path/to/supermimic_cmd_walker.pt>')

    return walker_path.resolve(), nav_path.resolve() if exists(nav_path) and nav_path.exists() else None

def run_train_script(
    train_script: Path,
    out_dir: Path,
    train_args: list[str],
    *,
    mode_desc: str,
) -> None:
    if not train_script.exists():
        raise FileNotFoundError(f'training script not found: {train_script}')

    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents = True, exist_ok = True)

    uv = shutil.which('uv')
    cmd = [uv, 'run', '--script', str(train_script), *train_args] if exists(uv) else [sys.executable, str(train_script), *train_args]
    env = {k: v for k, v in os.environ.items() if k != 'VIRTUAL_ENV'} if exists(uv) else dict(os.environ)
    env['PYTHONUNBUFFERED'] = '1'

    print(f'train  : {mode_desc}', flush = True)
    print(f'output : {out_dir}', flush = True)

    try:
        subprocess.run(cmd, check = True, env = env)
    except KeyboardInterrupt:
        print('\ntraining interrupted.', flush = True)
        raise SystemExit(130)
    except subprocess.CalledProcessError as err:
        raise SystemExit(err.returncode)

# shared HTTP server

class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True

def make_demo_handler(
    demo_dir: Path,
    *,
    policy_route: str,
    policy_bytes: bytes | None = None,
    shared_root: Path | None = None,
    shared_prefixes: tuple[str, ...] = ('/vendor/', '/assets/microduck/', '/js/shared/'),
    shared_file_map: dict[str, str] | None = None,
    api_routes: dict[str, Callable[[dict[str, list[str]]], tuple[bytes, str]]] | None = None,
    quiet: bool = True,
):
    shared_resolved = shared_root.resolve() if exists(shared_root) else None
    file_map = shared_file_map or {}
    apis = api_routes or {}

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
            super().__init__(*args, directory = str(demo_dir), **kwargs)

        def end_headers(self):
            self.send_header('Cache-Control', 'no-cache')
            super().end_headers()

        def translate_path(self, path: str) -> str:
            clean = urllib.parse.urlsplit(path).path
            if exists(shared_resolved):
                if clean in file_map:
                    candidate = (shared_resolved / file_map[clean]).resolve()
                    if str(candidate).startswith(str(shared_resolved)):
                        return str(candidate)
                if any(clean.startswith(pfx) for pfx in shared_prefixes):
                    candidate = (shared_resolved / clean.lstrip('/')).resolve()
                    if str(candidate).startswith(str(shared_resolved)):
                        return str(candidate)
            return super().translate_path(path)

        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            if exists(policy_bytes) and parsed.path == policy_route:
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(len(policy_bytes)))
                self.end_headers()
                self.wfile.write(policy_bytes)
                return

            if parsed.path in apis:
                qs = urllib.parse.parse_qs(parsed.query)
                payload, content_type = apis[parsed.path](qs)
                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            super().do_GET()

        def log_message(self, fmt, *args):
            if not quiet or (args and str(args[1]) not in ('200', '304')):
                super().log_message(fmt, *args)

    return Handler

def bind_server(host: str, port: int, handler, *, fallback: bool = True) -> ThreadedHTTPServer:
    try:
        return ThreadedHTTPServer((host, port), handler)
    except OSError as err:
        if not fallback or err.errno != errno.EADDRINUSE:
            raise
    for candidate in range(port + 1, port + 21):
        try:
            srv = ThreadedHTTPServer((host, candidate), handler)
            print(f'note   : port {port} in use; serving on port {candidate} instead', flush = True)
            return srv
        except OSError as err:
            if err.errno != errno.EADDRINUSE:
                raise
    srv = ThreadedHTTPServer((host, 0), handler)
    print(f'note   : port {port} in use; serving on port {srv.server_address[1]} instead', flush = True)
    return srv

def serve_http(host: str, port: int, handler, *, open_browser: bool = True, fallback: bool = True) -> None:
    with bind_server(host, port, handler, fallback = fallback) as httpd:
        url = f'http://{host}:{httpd.server_address[1]}/'
        print(f'serving -> {url} (Ctrl-C to stop)', flush = True)
        if open_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print('\nstopped.')
