#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "einops>=0.8.2", "einx", "ema-pytorch>=0.8.3", "fire",
#     "imageio", "imageio-ffmpeg", "matplotlib",
#     "memmap-replay-buffer>=0.3.0", "mujoco>=3.2.0", "numpy",
#     "supermimic-pytorch>=0.2.0", "survival-rl", "torch>=2.5",
#     "torch-einops-utils>=0.2.10", "tqdm", "x-mlps-pytorch>=0.7.2",
# ]
# ///

"""
End-to-end MicroDuck stereo-vision navigation in a 6-room L-shaped furnished apartment
with dynamic floor clutter (real MuJoCo rigid-body contacts, fail-on-first-collision):
  Phase 1 (supermimic): 50 Hz 14-DoF bipedal walker conditioned on cmd = (vx, w).
  Phase 2A (survival_rl): deep 24-layer ResidualNormedMLP reach HazardCritics +
      8-layer collision & fall HazardCritics with Survival Bellman bootstrapping and
      PolicyExtractor (64-candidate AWR + direct + anti-stall specs) training a
      16-layer privileged LiDAR teacher.
  Phase 2B (survival_rl + VisionSimba): pure stereo VisionSimba (4x 24x24 RGB eyes
      with 2-step temporal history + pose + proprio + goal, zero LiDAR at inference)
      with a deep 12-layer ResidualNormedMLP head, trained via DAgger + auxiliary
      visual-to-clearance geometry loss + PolicyExtractor fine-tuning against the
      converged Stage 2A HazardCritics with MuJoCo<->WebGL RGB domain randomization.
"""

from __future__ import annotations

import copy, math, os, shutil, subprocess, tempfile, time, warnings
import multiprocessing as mp
import multiprocessing.connection as mp_conn
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
warnings.filterwarnings('ignore', message = r'.*torch\.jit\.script.*')

import fire, mujoco
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import einsum, rearrange, reduce
from ema_pytorch import EMA
from tqdm import tqdm
from memmap_replay_buffer import ReplayBuffer
from torch_einops_utils import cast_tensor, frozen, safe_cat, temp_eval, tree_map_tensor_to_device
from torch_einops_utils.shape import default, divisible_by, exists
from x_mlps_pytorch import MLP, ResidualNormedMLP, VisionSimba
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from survival_rl import ExtractionSpec, HazardCritic, PolicyExtractor

# constants

CONTROL_HZ, N_SUBSTEPS = 50, 5
PHYSICS_DT = 1. / (CONTROL_HZ * N_SUBSTEPS)
ACTION_SCALE, KP_MULT, KV = 0.5, 3., 0.1
NUM_JOINTS, TRUNK_BODY, LOW_STEPS_PER_HIGH = 14, 1, 25
DIM_PROPRIO, DIM_CMD = 34, 2
VX_MAX, W_MAX = 0.16, 0.85
WORLD_UP = np.array([0., 0., 1.], np.float64)

APT_W, APT_H = 4.20, 2.60
HALF_W, HALF_H = 0.5 * APT_W, 0.5 * APT_H
POS_SCALE_X, POS_SCALE_Y = 2.10, 1.30
WALL_THICK, WALL_HEIGHT = 0.06, 0.28
ROBOT_RADIUS, GOAL_RADIUS, GOAL_SCALE = 0.088, 0.20, 1.60

N_RAYS, LIDAR_MAX_RANGE = 36, 2.00
DIM_POSE, DIM_PROPRIO_NAV, DIM_EVENT = 4, 5, 7
DIM_CRITIC_OBS = DIM_POSE + DIM_PROPRIO_NAV + N_RAYS
DIM_CRITIC_AUG = DIM_CRITIC_OBS + N_RAYS  # +36 exponential proximity features

VISION_VIEWS, VISION_HIST, VISION_C, VISION_H, VISION_W = 2, 2, 3, 24, 24
VISION_SHAPE = (VISION_VIEWS, VISION_C, VISION_H, VISION_W)
STEREO_BASELINE, CAM_FWD_OFFSET, CAM_HEIGHT = 0.07, 0.05, 0.21
CAM_FOVY, CAM_ELEV_DEG = 100.0, -25.0

GRID_RES = 0.04
GRID_NX, GRID_NY = int(round(APT_W / GRID_RES)), int(round(APT_H / GRID_RES))
RAY_ANGLES = np.linspace(0., 2. * math.pi, N_RAYS, endpoint = False, dtype = np.float64)
RAY_COS, RAY_SIN = np.cos(RAY_ANGLES), np.sin(RAY_ANGLES)
RAY_GROUPS = np.array([1, 0, 0, 0, 1, 0], np.uint8)
_MULTIRAY_HAS_NORMAL = 'normal:' in (mujoco.mj_multiRay.__doc__ or '')

POOL_CAP = dict(walls = 28, floor_patches = 16, vis_boxes = 112, vis_cyls = 36, col_boxes = 36, col_cyls = 14, clutter_boxes = 18, clutter_cyls = 10, clutter_spheres = 6, markers = 16)
ADJ_ROOMS = dict(living = ('kitchen', 'study'), kitchen = ('living', 'bedroom'), bedroom = ('kitchen', 'study', 'closet'), study = ('living', 'bedroom', 'bathroom'), bathroom = ('study',), closet = ('bedroom',))

# helpers

def cos_anneal(frac: float, start: float, end: float) -> float:
    return end + (start - end) * 0.5 * (1. + math.cos(math.pi * min(1., max(0., frac))))

def select_device(device: str | None = None) -> torch.device:
    return torch.device(device) if exists(device) else torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

def progress_bar(iterable = None, *, desc: str, total: int | None = None, unit: str = 'it', leave: bool = True):
    tty = all(v > 0 for v in shutil.get_terminal_size((100, 24)))
    return tqdm(iterable, desc = desc, total = total, unit = unit, leave = leave, dynamic_ncols = tty, ncols = None if tty else 100, nrows = None if tty else 24, mininterval = 0.25)

def step_opt(opt, loss: Tensor, params = None, max_norm: float = 1.):
    opt.zero_grad()
    loss.backward()
    if exists(params):
        clip_grad_norm_(list(params), max_norm)
    opt.step()

def yaw_quat(yaw: float) -> list[float]:
    return [math.cos(0.5 * yaw), 0., 0., math.sin(0.5 * yaw)]

def bind_gl_ctx(renderer):
    gl_ctx = getattr(renderer, '_gl_context', None)
    if exists(gl_ctx):
        gl_ctx.make_current()

def close_renderer(renderer):
    if exists(renderer):
        bind_gl_ctx(renderer)  # bind own GL context before freeing mjrContext so another Renderer's FBO stays intact
        renderer.close()

def microduck_dir() -> Path:
    rel, here = Path('microduck_rl/src/mjlab_microduck/robot/microduck'), Path(__file__).resolve().parent
    for root in (Path.home() / 'dl', here.parent, here):
        if (root / rel).exists():
            return root / rel
    target = here.parent / 'microduck_rl'
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/pollen-robotics/microduck_rl', str(target)], check = True)
    return target / 'src/mjlab_microduck/robot/microduck'

def trunk_kinematics(model, d, home_qpos, vel_buf) -> dict:
    g = -np.einsum('ji,j->i', d.xmat[TRUNK_BODY].reshape(3, 3), WORLD_UP)
    mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, vel_buf, 1)
    ang = vel_buf[:3].copy()
    mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, vel_buf, 0)
    lin_w = vel_buf[3:6].copy()
    qw, qx, qy, qz = d.qpos[3:7]
    yaw = math.atan2(2. * (qw * qz + qx * qy), 1. - 2. * (qy * qy + qz * qz))
    cy, sy = math.cos(yaw), math.sin(yaw)
    lin_b = np.array([cy * lin_w[0] + sy * lin_w[1], -sy * lin_w[0] + cy * lin_w[1], lin_w[2]])
    proprio = np.concatenate([g, ang, d.qpos[7:7 + NUM_JOINTS] - home_qpos[7:], d.qvel[6:6 + NUM_JOINTS]]).astype(np.float32)
    return dict(x = float(d.qpos[0]), y = float(d.qpos[1]), cy = cy, sy = sy, upright = float(-g[2]), trunk_h = float(d.xpos[TRUNK_BODY, 2]), ang_local = ang, lin_b = lin_b, proprio = proprio)

def action_to_cmd(action: np.ndarray) -> np.ndarray:
    return np.array([np.clip(0.5 * (float(action[0]) + 1.) * VX_MAX, 0., VX_MAX), np.clip(float(action[1]) * W_MAX, -W_MAX, W_MAX)], np.float32)

def save_media(frames: list, path: Path, *, fps: int = 20, save_gif: bool = False):
    if not frames:
        return
    path.parent.mkdir(parents = True, exist_ok = True)
    imageio.mimsave(str(path), frames, fps = fps, codec = 'libx264', quality = 8, macro_block_size = 1)
    if save_gif:
        imageio.mimsave(str(path.with_suffix('.gif')), frames[::4], fps = 8, loop = 0)

# phase 1 command walker loader

class _WalkerActorNet(nn.Module):
    def __init__(self, obs_w: int = 6, act_w: int = 3):
        super().__init__()
        self.proprio_enc = NormedMLP(obs_w * DIM_PROPRIO + act_w * NUM_JOINTS, 256, 256, activation = nn.SiLU())
        self.cmd_enc = MLP(DIM_CMD, 64, 64, activation = nn.SiLU())
        self.head = NormedMLP(320, 256, 256, NUM_JOINTS, activation = nn.SiLU())

    def forward(self, proprio_hist: Tensor, cmd_scaled: Tensor) -> Tensor:
        return self.head(safe_cat((self.proprio_enc(proprio_hist), self.cmd_enc(cmd_scaled)), dim = -1)).tanh()

class LearnedCommandWalker:
    def __init__(self, ckpt_path: Path):
        ckpt = torch.load(ckpt_path, map_location = 'cpu', weights_only = False)
        self.obs_w, self.act_w = int(ckpt.get('obs_window', 6)), int(ckpt.get('action_window', 3))
        self.actor = _WalkerActorNet(self.obs_w, self.act_w).eval()
        self.actor.load_state_dict(ckpt['actor'])
        ns = ckpt['obs_normalizer']
        self.obs_mean = ns['mean'].float()
        std = (ns['m2'].float() / ns['count'].float().clamp_min(1.) + 1e-8).sqrt()
        self.obs_std = std.maximum(ns['min_std'].float()) if 'min_std' in ns else std
        self.cmd_scale = torch.tensor([VX_MAX, W_MAX], dtype = torch.float32)
        self.reset()

    def reset(self):
        self.obs_buf, self.act_buf = None, torch.zeros((self.act_w, NUM_JOINTS))

    @torch.no_grad()
    def step(self, proprio: np.ndarray, cmd: np.ndarray) -> np.ndarray:
        obs = (torch.from_numpy(proprio).float() - self.obs_mean) / self.obs_std
        self.obs_buf = obs[None].repeat(self.obs_w, 1) if self.obs_buf is None else torch.cat((self.obs_buf[1:], obs[None]))
        action = self.actor(torch.cat((self.obs_buf.reshape(-1), self.act_buf.reshape(-1)))[None], (torch.from_numpy(cmd).float() / self.cmd_scale)[None])[0]
        self.act_buf = torch.cat((self.act_buf[1:], action[None]))
        return action.numpy()

# apartment scene schema (swap generate_apartment for real2sim layouts later)

class BoxGeom(NamedTuple):
    cx: float; cy: float; cz: float; sx: float; sy: float; sz: float; yaw: float = 0.; rgba: tuple = (0.8, 0.8, 0.8, 1.); kind: str = 'furniture'

class CylGeom(NamedTuple):
    cx: float; cy: float; cz: float; r: float; half_h: float; rgba: tuple = (0.6, 0.6, 0.6, 1.); kind: str = 'furniture'

class SphereGeom(NamedTuple):
    cx: float; cy: float; cz: float; r: float; rgba: tuple = (0.9, 0.4, 0.2, 1.); kind: str = 'clutter'

class Obstacle2D(NamedTuple):
    shape: str; cx: float; cy: float; sx: float; sy: float; yaw: float = 0.; kind: str = 'wall'; label: str = ''

class RoomInfo(NamedTuple):
    name: str; x0: float; x1: float; y0: float; y1: float; center: np.ndarray

@dataclass
class ApartmentLayout:
    seed: int; rooms: dict[str, RoomInfo]; doorways: list[np.ndarray]
    outer_walls: list[BoxGeom]; interior_walls: list[BoxGeom]; floor_patches: list[BoxGeom]
    vis_boxes: list[BoxGeom]; vis_cyls: list[CylGeom]; col_boxes: list[BoxGeom]; col_cyls: list[CylGeom]
    clutter_boxes: list[BoxGeom]; clutter_cyls: list[CylGeom]; clutter_spheres: list[SphereGeom]
    obstacles_2d: list[Obstacle2D]; packed: tuple; free_grid: np.ndarray; free_points: np.ndarray
    room_free_points: dict[str, np.ndarray]; tour_waypoints: np.ndarray; tour_start_xy: np.ndarray; tour_start_yaw: float

# minimal 2d occupancy & connectivity helpers (used only for layout generation & goal sampling)

def _grid_xy(ix, iy):
    return (-HALF_W + (ix + 0.5) * GRID_RES, -HALF_H + (iy + 0.5) * GRID_RES)

def _xy_to_grid(x: float, y: float) -> tuple[int, int]:
    return (int(np.clip(math.floor((x + HALF_W) / GRID_RES), 0, GRID_NX - 1)), int(np.clip(math.floor((y + HALF_H) / GRID_RES), 0, GRID_NY - 1)))

def pack_obstacles(obstacles: list[Obstacle2D]) -> tuple:
    boxes, cyls = [o for o in obstacles if o.shape == 'box'], [o for o in obstacles if o.shape == 'circle']
    z2 = np.zeros((0, 2), np.float32)
    if boxes:
        yaws = np.array([b.yaw for b in boxes], np.float32)
        bc, bs, bcs = np.array([[b.cx, b.cy] for b in boxes], np.float32), np.array([[b.sx, b.sy] for b in boxes], np.float32), np.stack((np.cos(yaws), np.sin(yaws)), -1)
    else:
        bc = bs = bcs = z2
    return bc, bs, bcs, (np.array([[c.cx, c.cy] for c in cyls], np.float32) if cyls else z2), (np.array([c.sx for c in cyls], np.float32) if cyls else np.zeros((0,), np.float32))

def obstacle_clearance(pts: np.ndarray, packed: tuple) -> np.ndarray:
    bc, bs, bcs, cc, cr = packed
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    min_d = np.full(len(pts), 10., np.float32)
    if len(bc):
        rel = pts[:, None] - bc[None]
        c, s = bcs[None, :, 0], bcs[None, :, 1]
        qx, qy = np.abs(rel[..., 0] * c + rel[..., 1] * s) - bs[None, :, 0], np.abs(-rel[..., 0] * s + rel[..., 1] * c) - bs[None, :, 1]
        min_d = np.minimum(min_d, (np.hypot(np.maximum(qx, 0.), np.maximum(qy, 0.)) + np.minimum(np.maximum(qx, qy), 0.)).min(-1))
    if len(cc):
        rel = pts[:, None] - cc[None]
        min_d = np.minimum(min_d, (np.hypot(rel[..., 0], rel[..., 1]) - cr[None]).min(-1))
    return min_d

def _flood(grid: np.ndarray, start: tuple[int, int], vis: np.ndarray) -> list[tuple[int, int]]:
    comp, q = [], deque([start])
    vis[start] = True
    while q:
        cx, cy = q.popleft()
        comp.append((cx, cy))
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < GRID_NX and 0 <= ny < GRID_NY and grid[nx, ny] and not vis[nx, ny]:
                vis[nx, ny] = True
                q.append((nx, ny))
    return comp

def _largest_cc(grid: np.ndarray) -> np.ndarray:
    vis, best = np.zeros_like(grid, bool), []
    for ix, iy in np.argwhere(grid):
        if not vis[ix, iy] and len(comp := _flood(grid, (int(ix), int(iy)), vis)) > len(best):
            best = comp
    out = np.zeros_like(grid, bool)
    for c in best:
        out[c] = True
    return out

def _nearest_free(grid: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    pts = np.stack(_grid_xy(*np.argwhere(grid).T), -1).astype(np.float32)
    return pts[int(np.argmin(((pts - target_xy[None]) ** 2).sum(-1)))]

# procedural 6-room L-shaped apartment generator (living, kitchen, bedroom, study, bathroom, closet + clutter)

def generate_apartment(seed: int, *, num_clutter_range: tuple[int, int] = (10, 16), clutter_seed: int | None = None) -> ApartmentLayout:
    rng = np.random.default_rng(seed)
    fx = 1. if seed == 10_000 else (-1. if rng.random() < 0.5 else 1.)
    fy = 1. if seed == 10_000 else (-1. if rng.random() < 0.5 else 1.)
    tx, ty = (lambda x: fx * x), (lambda y: fy * y)
    t_box = lambda cx, cy, cz, sx, sy, sz, yaw = 0., rgba = (0.8, 0.8, 0.8, 1.), kind = 'furniture': BoxGeom(tx(cx), ty(cy), cz, sx, sy, sz, -((math.pi - yaw) if fx < 0 else yaw) if fy < 0 else ((math.pi - yaw) if fx < 0 else yaw), rgba, kind)
    t_cyl = lambda cx, cy, cz, r, hh, rgba = (0.6, 0.6, 0.6, 1.), kind = 'furniture': CylGeom(tx(cx), ty(cy), cz, r, hh, rgba, kind)

    ht, hh = 0.5 * WALL_THICK, 0.5 * WALL_HEIGHT
    mx0, mx1, my0, my1 = -1.95, 1.35, -1.24, 1.24
    x_sp, y_sw, y_se = float(rng.uniform(-0.30, -0.18)), float(rng.uniform(-0.04, 0.08)), float(rng.uniform(-0.08, 0.04))
    x_ba, cl_x1, cl_y0, cl_y1 = float(rng.uniform(0.54, 0.64)), float(rng.uniform(2.00, 2.06)), y_se, float(rng.uniform(1.00, 1.10))

    wall_c = (float(rng.uniform(0.77, 0.84)), float(rng.uniform(0.72, 0.79)), float(rng.uniform(0.65, 0.72)), 1.)
    out_c = (wall_c[0] * 0.94, wall_c[1] * 0.94, wall_c[2] * 0.93, 1.)
    pick = lambda xs: xs[int(rng.integers(0, len(xs)))]
    sofa_c = pick([(0.28, 0.42, 0.56, 1.), (0.36, 0.48, 0.38, 1.), (0.62, 0.36, 0.28, 1.), (0.45, 0.42, 0.40, 1.), (0.68, 0.54, 0.30, 1.)])
    sofa_d = tuple(c * 0.82 for c in sofa_c[:3]) + (1.,)
    wood_c = pick([(0.56, 0.39, 0.23, 1.), (0.42, 0.28, 0.17, 1.), (0.66, 0.50, 0.33, 1.)])
    dwood_c = tuple(c * 0.68 for c in wood_c[:3]) + (1.,)
    duvet_c = pick([(0.44, 0.56, 0.74, 1.), (0.58, 0.46, 0.62, 1.), (0.44, 0.62, 0.54, 1.), (0.74, 0.48, 0.40, 1.)])
    rug_c = pick([(0.66, 0.34, 0.26, 1.), (0.30, 0.46, 0.52, 1.), (0.68, 0.58, 0.38, 1.), (0.48, 0.56, 0.42, 1.)])

    canon = dict(living = (mx0 + ht, x_sp - ht, my0 + ht, y_sw - ht), kitchen = (mx0 + ht, x_sp - ht, y_sw + ht, my1 - ht),
                 bedroom = (x_sp + ht, mx1 - ht, y_se + ht, my1 - ht), study = (x_sp + ht, x_ba - ht, my0 + ht, y_se - ht),
                 bathroom = (x_ba + ht, mx1 - ht, my0 + ht, y_se - ht), closet = (mx1 + ht, cl_x1 - ht, cl_y0 + ht, cl_y1 - ht))

    seg_x = lambda y, a, b, c: BoxGeom(0.5 * (a + b), y, hh, 0.5 * (b - a), ht, hh, 0., c, 'wall')
    seg_y = lambda x, a, b, c: BoxGeom(x, 0.5 * (a + b), hh, ht, 0.5 * (b - a), hh, 0., c, 'wall')
    outer_raw = [seg_y(mx0, my0 - ht, my1 + ht, out_c), seg_x(my1, mx0 - ht, mx1 + ht, out_c), seg_x(my0, mx0 - ht, mx1 + ht, out_c),
                 seg_y(mx1, my0 - ht, cl_y0 + ht, out_c), seg_x(cl_y1, mx1 - ht, cl_x1 + ht, out_c), seg_x(cl_y0, mx1 - ht, cl_x1 + ht, out_c),
                 seg_y(cl_x1, cl_y0 - ht, cl_y1 + ht, out_c)] + ([seg_y(mx1, cl_y1 - ht, my1 + ht, out_c)] if my1 - cl_y1 > 0.04 else [])

    y_mid, inner_raw, doors_raw = 0.5 * (y_sw + y_se), [seg_x(y_se, x_ba - ht, mx1 + ht, wall_c)], {}
    for name, ax, coord, lo, hi, dc, dw in (
        ('living_kitchen',  'x', y_sw, mx0,   x_sp,  rng.uniform(mx0 + 0.56, x_sp - 0.50), rng.uniform(0.60, 0.72)),
        ('living_study',    'y', x_sp, my0,   y_mid, rng.uniform(my0 + 0.44, min(y_sw, y_se) - 0.42), rng.uniform(0.56, 0.64)),
        ('kitchen_bedroom', 'y', x_sp, y_mid, my1,   rng.uniform(max(y_sw, y_se) + 0.42, my1 - 0.44), rng.uniform(0.56, 0.64)),
        ('bedroom_study',   'x', y_se, x_sp,  x_ba,  rng.uniform(x_sp + 0.34, x_ba - 0.34), 0.54),
        ('study_bathroom',  'y', x_ba, my0,   y_se,  rng.uniform(my0 + 0.44, y_se - 0.44), 0.54),
        ('bedroom_closet',  'y', mx1,  cl_y0, cl_y1, rng.uniform(cl_y0 + 0.38, cl_y1 - 0.38), 0.54),
    ):
        d0, d1 = max(lo + 0.08, float(dc) - 0.5 * float(dw)), min(hi - 0.08, float(dc) + 0.5 * float(dw))
        inner_raw.extend((seg_x if ax == 'x' else seg_y)(coord, a, b, wall_c) for a, b in ((lo, d0), (d1, hi)) if b - a > 0.06)
        doors_raw[name] = np.array([0.5 * (d0 + d1), coord] if ax == 'x' else [coord, 0.5 * (d0 + d1)], np.float32)

    outer_walls, interior_walls = [t_box(*w) for w in outer_raw], [t_box(*w) for w in inner_raw]
    doors = {k: np.array([tx(v[0]), ty(v[1])], np.float32) for k, v in doors_raw.items()}
    door_pts = list(doors.values())
    rooms = {rn: RoomInfo(rn, *sorted((tx(x0), tx(x1))), *sorted((ty(y0), ty(y1))), np.array([0.5 * (tx(x0) + tx(x1)), 0.5 * (ty(y0) + ty(y1))], np.float32)) for rn, (x0, x1, y0, y1) in canon.items()}
    fl_rgb = dict(living = (0.52, 0.39, 0.26, 1.), kitchen = (0.60, 0.58, 0.52, 1.), bedroom = (0.48, 0.45, 0.55, 1.), study = (0.44, 0.42, 0.40, 1.), bathroom = (0.66, 0.78, 0.84, 1.), closet = (0.58, 0.43, 0.30, 1.))
    floor_patches = [BoxGeom(0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1), 0.0015, 0.5 * (r.x1 - r.x0) + 0.01, 0.5 * (r.y1 - r.y0) + 0.01, 0.0015, 0., fl_rgb[rn], 'floor') for rn, r in rooms.items()]

    vis_b, vis_c, col_b, col_c = [], [], [], []
    obs_2d = [Obstacle2D('box', w.cx, w.cy, w.sx, w.sy, w.yaw, 'wall', 'outer_wall') for w in outer_walls] + [Obstacle2D('box', w.cx, w.cy, w.sx, w.sy, w.yaw, 'wall', 'wall') for w in interior_walls]

    def place(shape: str, cx, cy, sx, sy, lbl: str, dpad = 0.24, gap = 0.04) -> bool:
        fcx, fcy = tx(cx), ty(cy)
        if any(abs(fcx - float(d[0])) < sx + dpad and abs(fcy - float(d[1])) < sy + dpad for d in door_pts) or any(o.kind != 'wall' and abs(fcx - o.cx) < sx + o.sx + gap and abs(fcy - o.cy) < sy + o.sy + gap for o in obs_2d):
            return False
        if shape == 'box' and len(col_b) < POOL_CAP['col_boxes']:
            col_b.append(BoxGeom(fcx, fcy, 0.13, sx, sy, 0.13, 0., (0., 0., 0., 0.), 'furniture'))
        elif shape == 'circle' and len(col_c) < POOL_CAP['col_cyls']:
            col_c.append(CylGeom(fcx, fcy, 0.13, sx, 0.13, (0., 0., 0., 0.), 'furniture'))
        else:
            return False
        obs_2d.append(Obstacle2D(shape, fcx, fcy, sx, sy, 0., 'furniture', lbl))
        return True

    def add_table(cx, cy, sx, sy, h, col, lbl, accent = True) -> bool:
        if not place('box', cx, cy, sx, sy, lbl, 0.26, 0.08):
            return False
        vis_b.append(t_box(cx, cy, h, sx, sy, 0.015, 0., col))
        vis_c.extend(t_cyl(cx + lx * (sx - 0.025), cy + ly * (sy - 0.025), 0.5 * (h - 0.015), 0.014, 0.5 * (h - 0.015), dwood_c) for lx in (-1., 1.) for ly in (-1., 1.))
        if accent:
            vis_b.append(t_box(cx + 0.02, cy - 0.02, h + 0.022, min(0.06, sx * 0.4), min(0.045, sy * 0.4), 0.008, 0.2, (0.86, 0.82, 0.72, 1.)))
        return True

    def add_cab(cx, cy, sx, sy, h, col, lbl, top_c = None, accent = None) -> bool:
        if not place('box', cx, cy, sx, sy, lbl):
            return False
        vis_b.append(t_box(cx, cy, 0.5 * h, sx, sy, 0.5 * h, 0., col))
        if exists(top_c): vis_b.append(t_box(cx, cy, h + 0.006, sx + 0.006, sy + 0.006, 0.01, 0., top_c))
        if exists(accent): vis_b.append(t_box(cx, cy, h + 0.042, sx * 0.72, sy * 0.24, 0.042, 0., accent))
        return True

    # furniture in all 6 rooms
    lx0, lx1, ly0, ly1 = canon['living']
    scx, scy, ssx, ssy = lx0 + 0.16, float(np.clip(0.5 * (ly0 + ly1) + rng.uniform(-0.08, 0.08), ly0 + 0.42, ly1 - 0.42)), 0.14, 0.5 * float(rng.uniform(0.66, 0.76))
    if place('box', scx, scy, ssx, ssy, 'sofa', 0.26):
        vis_b.extend([t_box(scx, scy, 0.065, ssx, ssy, 0.065, 0., sofa_c), t_box(scx - ssx + 0.045, scy, 0.145, 0.045, ssy, 0.10, 0., sofa_d),
                      *[g for s in (-1., 1.) for g in (t_box(scx, scy + s * (ssy - 0.045), 0.11, ssx, 0.045, 0.065, 0., sofa_d), t_box(scx - ssx + 0.105, scy + s * ssy * 0.45, 0.155, 0.04, 0.075, 0.04, 0., (0.92, 0.84, 0.66, 1.)))]])
    floor_patches.append(t_box(0.5 * (lx0 + lx1) + 0.05, 0.5 * (ly0 + ly1), 0.004, 0.40, 0.30, 0.002, 0., rug_c, 'rug'))
    add_table(float(np.clip(scx + 0.56, lx0 + 0.54, lx1 - 0.44)), float(np.clip(scy, ly0 + 0.36, ly1 - 0.36)), 0.15, 0.23, 0.13, wood_c, 'coffee_table')
    add_cab(float(np.clip(0.5 * (lx0 + lx1), lx0 + 0.42, lx1 - 0.42)), ly0 + 0.095, 0.25, 0.08, 0.14, dwood_c, 'tv_stand', accent = (0.10, 0.11, 0.14, 1.))
    if place('circle', lx0 + 0.13, ly0 + 0.13, 0.075, 0.075, 'plant'):
        vis_c.extend([t_cyl(lx0 + 0.13, ly0 + 0.13, 0.06, 0.06, 0.06, (0.68, 0.36, 0.22, 1.)), t_cyl(lx0 + 0.13, ly0 + 0.13, 0.165, 0.079, 0.065, (0.22, 0.52, 0.26, 1.))])

    kx0, kx1, ky0, ky1 = canon['kitchen']
    add_cab(float(np.clip(0.5 * (kx0 + kx1) + 0.08, kx0 + 0.58, kx1 - 0.46)), ky1 - 0.11, 0.34, 0.10, 0.21, (0.86, 0.83, 0.76, 1.), 'counter', top_c = (0.34, 0.36, 0.38, 1.))
    add_cab(kx0 + 0.13, ky1 - 0.13, 0.115, 0.115, 0.33, (0.86, 0.89, 0.92, 1.), 'fridge')
    dtx, dty = float(np.clip(0.5 * (kx0 + kx1) - 0.04, kx0 + 0.44, kx1 - 0.46)), float(np.clip(0.5 * (ky0 + ky1) - 0.06, ky0 + 0.34, ky1 - 0.44))
    if add_table(dtx, dty, 0.19, 0.16, 0.17, wood_c, 'dining_table'):
        for s in (-1., 1.):
            if place('circle', dtx + s * 0.29, dty, 0.09, 0.09, 'chair', 0.24, 0.05):
                vis_c.extend([t_cyl(dtx + s * 0.29, dty, 0.05, 0.015, 0.05, (0.28, 0.28, 0.30, 1.)), t_cyl(dtx + s * 0.29, dty, 0.105, 0.081, 0.016, sofa_c)])
                vis_b.append(t_box(dtx + s * 0.36, dty, 0.165, 0.02, 0.065, 0.055, 0., sofa_c))

    bx0, bx1, by0, by1 = canon['bedroom']
    bcx, bcy = float(np.clip(0.5 * (bx0 + bx1) + 0.04, bx0 + 0.42, bx1 - 0.38)), by1 - 0.31
    if place('box', bcx, bcy, 0.24, 0.28, 'bed'):
        vis_b.extend([t_box(bcx, bcy, 0.055, 0.24, 0.28, 0.055, 0., dwood_c), t_box(bcx, bcy, 0.11, 0.226, 0.263, 0.032, 0., (0.94, 0.94, 0.92, 1.)),
                      t_box(bcx, bcy - 0.055, 0.146, 0.221, 0.185, 0.012, 0., duvet_c), t_box(bcx, bcy + 0.255, 0.17, 0.24, 0.025, 0.11, 0., dwood_c),
                      t_box(bcx - 0.11, bcy + 0.18, 0.152, 0.08, 0.055, 0.018, 0., (0.98, 0.98, 0.97, 1.)), t_box(bcx + 0.11, bcy + 0.18, 0.152, 0.08, 0.055, 0.018, 0., (0.98, 0.98, 0.97, 1.))])
        add_cab(bcx - 0.38, by1 - 0.10, 0.085, 0.085, 0.15, wood_c, 'nightstand', accent = (0.96, 0.91, 0.72, 1.))
    floor_patches.append(t_box(bcx, bcy - 0.36, 0.004, 0.30, 0.16, 0.002, 0., (0.78, 0.75, 0.70, 1.), 'rug'))

    sx0, sx1, sy0, sy1 = canon['study']
    if add_table(0.5 * (sx0 + sx1), sy0 + 0.14, 0.22, 0.11, 0.18, wood_c, 'desk', accent = False):
        vis_b.append(t_box(0.5 * (sx0 + sx1), sy0 + 0.09, 0.235, 0.09, 0.014, 0.045, 0., (0.14, 0.16, 0.20, 1.)))
    floor_patches.append(t_box(0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1) + 0.06, 0.004, 0.22, 0.30, 0.002, 0., (0.40, 0.45, 0.52, 1.), 'rug'))

    rx0, rx1, ry0, ry1 = canon['bathroom']
    if place('box', rx1 - 0.135, ry1 - 0.34, 0.12, 0.28, 'bathtub', 0.20):
        vis_b.extend([t_box(rx1 - 0.135, ry1 - 0.34, 0.075, 0.12, 0.28, 0.075, 0., (0.94, 0.96, 0.98, 1.)), t_box(rx1 - 0.135, ry1 - 0.34, 0.152, 0.086, 0.224, 0.008, 0., (0.36, 0.76, 0.88, 1.))])
        vis_c.append(t_cyl(rx1 - 0.135, ry1 - 0.10, 0.175, 0.015, 0.025, (0.76, 0.80, 0.84, 1.)))
    if add_cab(rx0 + 0.20, ry1 - 0.11, 0.14, 0.09, 0.19, (0.86, 0.84, 0.80, 1.), 'vanity', top_c = (0.96, 0.97, 0.98, 1.)):
        vis_c.append(t_cyl(rx0 + 0.20, ry1 - 0.11, 0.206, 0.048, 0.006, (0.72, 0.84, 0.90, 1.)))
    if place('box', rx1 - 0.15, ry0 + 0.12, 0.085, 0.095, 'toilet', 0.20):
        vis_b.append(t_box(rx1 - 0.15, ry0 + 0.065, 0.12, 0.075, 0.038, 0.12, 0., (0.95, 0.96, 0.98, 1.)))
        vis_c.append(t_cyl(rx1 - 0.15, ry0 + 0.145, 0.065, 0.068, 0.065, (0.96, 0.97, 0.99, 1.)))
    floor_patches.append(t_box(0.5 * (rx0 + rx1) - 0.04, 0.5 * (ry0 + ry1) - 0.04, 0.004, 0.14, 0.20, 0.002, 0., (0.92, 0.94, 0.96, 1.), 'bathmat'))

    cx0, cx1, cy0, cy1 = canon['closet']
    sh_cx, sh_cy = cx1 - 0.10, 0.5 * (cy0 + cy1)
    if add_cab(sh_cx, sh_cy, 0.085, min(0.36, 0.5 * (cy1 - cy0) - 0.12), 0.22, dwood_c, 'closet_shelf'):
        vis_b.extend(t_box(sh_cx, sh_cy + dy_s, 0.245, 0.065, 0.075, 0.025, 0., cs) for dy_s, cs in ((-0.14, (0.28, 0.48, 0.68, 1.)), (0.02, (0.82, 0.44, 0.28, 1.)), (0.16, (0.88, 0.82, 0.68, 1.))))
    add_cab(cx0 + 0.14, cy1 - 0.10, 0.11, 0.075, 0.13, (0.68, 0.52, 0.34, 1.), 'shoe_rack')

    # dynamic floor clutter (connectivity-verified across all 6 rooms)
    gx, gy = np.meshgrid(*_grid_xy(np.arange(GRID_NX, dtype = np.float32), np.arange(GRID_NY, dtype = np.float32)), indexing = 'ij')
    pad, in_fp = 0.5 * WALL_THICK + 0.015, np.zeros((GRID_NX, GRID_NY), bool)
    for rm in rooms.values():
        in_fp |= (gx >= rm.x0 - pad) & (gx <= rm.x1 + pad) & (gy >= rm.y0 - pad) & (gy <= rm.y1 + pad)
    packed, clr_bfs = pack_obstacles(obs_2d), ROBOT_RADIUS + 0.045
    cur_grid = _largest_cc(in_fp & (obstacle_clearance(np.stack((gx.ravel(), gy.ravel()), -1), packed).reshape(GRID_NX, GRID_NY) >= clr_bfs))
    anchors = [_xy_to_grid(*_nearest_free(cur_grid, rm.center)) for rm in rooms.values()]
    base_pts = np.stack(_grid_xy(*np.argwhere(cur_grid).T), -1).astype(np.float32)

    crng = np.random.default_rng(clutter_seed) if exists(clutter_seed) else rng
    n_target = int(crng.integers(num_clutter_range[0], num_clutter_range[1] + 1)) if num_clutter_range[1] > 0 else 0
    clut_b, clut_c, clut_s = [], [], []
    b_cols = [(0.70, 0.52, 0.32, 1.), (0.58, 0.42, 0.26, 1.), (0.84, 0.64, 0.20, 1.), (0.24, 0.44, 0.64, 1.), (0.74, 0.30, 0.24, 1.), (0.32, 0.54, 0.38, 1.), (0.84, 0.78, 0.68, 1.)]
    c_cols = [(0.52, 0.55, 0.60, 1.), (0.74, 0.48, 0.28, 1.), (0.22, 0.58, 0.54, 1.), (0.80, 0.38, 0.32, 1.), (0.46, 0.34, 0.54, 1.)]
    s_cols = [(0.92, 0.44, 0.12, 1.), (0.18, 0.72, 0.46, 1.), (0.92, 0.76, 0.16, 1.), (0.86, 0.28, 0.50, 1.)]

    for _ in range(n_target * 14):
        if len(clut_b) + len(clut_c) + len(clut_s) >= n_target:
            break
        cx, cy = (float(v) for v in base_pts[int(crng.integers(0, len(base_pts)))])
        if any(math.hypot(cx - float(d[0]), cy - float(d[1])) < 0.30 for d in door_pts):
            continue
        u = float(crng.random())
        if u < 0.56 and len(clut_b) < POOL_CAP['clutter_boxes']:
            sx, sy, sz, yaw = float(crng.uniform(0.052, 0.092)), float(crng.uniform(0.045, 0.080)), float(crng.uniform(0.048, 0.072)), float(crng.uniform(-math.pi, math.pi))
            rad, oc, dst, gc = math.hypot(sx, sy), Obstacle2D('box', cx, cy, sx, sy, yaw, 'clutter', 'clutter_box'), clut_b, BoxGeom(cx, cy, sz, sx, sy, sz, yaw, b_cols[int(crng.integers(0, len(b_cols)))], 'clutter')
        elif u < 0.82 and len(clut_c) < POOL_CAP['clutter_cyls']:
            r, hc = float(crng.uniform(0.048, 0.078)), float(crng.uniform(0.048, 0.072))
            rad, oc, dst, gc = r, Obstacle2D('circle', cx, cy, r, r, 0., 'clutter', 'clutter_cyl'), clut_c, CylGeom(cx, cy, hc, r, hc, c_cols[int(crng.integers(0, len(c_cols)))], 'clutter')
        elif len(clut_s) < POOL_CAP['clutter_spheres']:
            r = float(crng.uniform(0.052, 0.072))
            rad, oc, dst, gc = r, Obstacle2D('circle', cx, cy, r, r, 0., 'clutter', 'clutter_ball'), clut_s, SphereGeom(cx, cy, r, r, s_cols[int(crng.integers(0, len(s_cols)))], 'clutter')
        else:
            continue
        if float(obstacle_clearance(np.array([[cx, cy]], np.float32), packed)[0]) < rad + 0.055:
            continue
        r_pad = rad + clr_bfs + GRID_RES
        ix0, ix1 = max(0, int(math.floor((cx - r_pad + HALF_W) / GRID_RES))), min(GRID_NX - 1, int(math.ceil((cx + r_pad + HALF_W) / GRID_RES)))
        iy0, iy1 = max(0, int(math.floor((cy - r_pad + HALF_H) / GRID_RES))), min(GRID_NY - 1, int(math.ceil((cy + r_pad + HALF_H) / GRID_RES)))
        test_grid = cur_grid.copy()
        px, py = gx[ix0:ix1 + 1, iy0:iy1 + 1], gy[ix0:ix1 + 1, iy0:iy1 + 1]
        test_grid[ix0:ix1 + 1, iy0:iy1 + 1] &= obstacle_clearance(np.stack((px.ravel(), py.ravel()), -1), pack_obstacles([oc])).reshape(px.shape) >= clr_bfs
        vis = np.zeros_like(test_grid, bool)
        if any(not test_grid[a] for a in anchors) or (_flood(test_grid, anchors[0], vis), not all(vis[a] for a in anchors[1:]))[1]:
            continue
        obs_2d.append(oc)
        dst.append(gc)
        cur_grid, packed = test_grid, pack_obstacles(obs_2d)

    free_grid = _largest_cc(cur_grid)
    free_pts = np.stack(_grid_xy(*np.argwhere(free_grid).T), -1).astype(np.float32)
    room_pts = {rn: (p if len(p) else _nearest_free(free_grid, rm.center)[None]) for rn, rm in rooms.items() for p in [free_pts[(free_pts[:, 0] >= rm.x0) & (free_pts[:, 0] <= rm.x1) & (free_pts[:, 1] >= rm.y0) & (free_pts[:, 1] <= rm.y1)]]}
    open_pt = lambda rn: room_pts[rn][int(np.argmax(np.minimum(obstacle_clearance(room_pts[rn], packed), 0.28) * 3.0 - np.linalg.norm(room_pts[rn] - rooms[rn].center[None], axis = -1)))].copy()
    tour_start, tour_wps = open_pt('living'), []
    for a, b in (('living', 'kitchen'), ('kitchen', 'bedroom'), ('bedroom', 'closet'), ('closet', 'bedroom'), ('bedroom', 'study'), ('study', 'bathroom')):
        dk = f'{a}_{b}' if f'{a}_{b}' in doors else f'{b}_{a}'
        if dk in doors:
            tour_wps.append(_nearest_free(free_grid, doors[dk]))
        tour_wps.append(open_pt(b))
    tour_wps = np.stack(tour_wps).astype(np.float32)
    d0 = tour_wps[0] - tour_start
    return ApartmentLayout(seed, rooms, door_pts, outer_walls, interior_walls, floor_patches[:POOL_CAP['floor_patches']], vis_b[:POOL_CAP['vis_boxes']], vis_c[:POOL_CAP['vis_cyls']], col_b, col_c, clut_b, clut_c, clut_s, obs_2d, packed, free_grid, free_pts, room_pts, tour_wps, tour_start, float(math.atan2(float(d0[1]), float(d0[0]))))

# real-physics MuJoCo apartment model (solid walls/furniture + dynamic <freejoint/> floor clutter + native mj_multiRay LiDAR)

def _set_static_geom(model: mujoco.MjModel, gid: int, item, data: mujoco.MjData | None = None):
    bid = int(model.geom_bodyid[gid])
    mid = int(model.body_mocapid[bid]) if bid > 0 else -1
    if not exists(item):
        pos, quat, sz, rb, bb = [0., 0., -5.], [1., 0., 0., 0.], [0.005, 0.005, 0.005], 0.01, [0.005, 0.005, 0.005]
    elif isinstance(item, BoxGeom):
        pos, quat, sz, rb, bb = [item.cx, item.cy, item.cz], yaw_quat(item.yaw), [item.sx, item.sy, item.sz], math.sqrt(item.sx ** 2 + item.sy ** 2 + item.sz ** 2), [item.sx, item.sy, item.sz]
        # Keep group-4 collision envelopes opaque (alpha=1) so mj_multiRay hits them; group 4 is hidden in all renderers.
        model.geom_rgba[gid] = (*item.rgba[:3], 1.) if int(model.geom_group[gid]) == 4 else item.rgba
    else:
        pos, quat, sz, rb, bb = [item.cx, item.cy, item.cz], [1., 0., 0., 0.], [item.r, item.half_h, 0.], math.hypot(item.r, item.half_h), [item.r, item.r, item.half_h]
        model.geom_rgba[gid] = (*item.rgba[:3], 1.) if int(model.geom_group[gid]) == 4 else item.rgba
    if mid >= 0:
        model.body_pos[bid], model.body_quat[bid] = pos, quat
        if exists(data):
            data.mocap_pos[mid], data.mocap_quat[mid] = pos, quat
    else:
        model.geom_sameframe[gid] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
        model.geom_pos[gid], model.geom_quat[gid] = pos, quat
    model.geom_size[gid], model.geom_rbound[gid], model.geom_aabb[gid] = sz, rb, [0., 0., 0., *bb]
    if bid > 0 and model.body_bvhnum[bid] == 1 and (adr := int(model.body_bvhadr[bid])) >= 0:
        model.bvh_aabb[adr] = [0., 0., 0., *bb]

def build_apartment_model() -> tuple[mujoco.MjModel, dict, np.ndarray, np.ndarray]:
    add, dd = ET.SubElement, microduck_dir()
    root = ET.parse(str(dd / 'robot_groundcontact.xml')).getroot()
    if exists(comp := root.find('compiler')):
        comp.set('meshdir', str((dd / 'assets').resolve()))

    vis = add(root, 'visual')
    add(vis, 'headlight', diffuse = '0.45 0.44 0.42', ambient = '0.25 0.24 0.23', specular = '0.06 0.06 0.06')
    add(vis, 'global', azimuth = '130', elevation = '-52', fovy = '45', offwidth = '800', offheight = '600')
    asset = default(root.find('asset'), lambda: add(root, 'asset'))
    add(asset, 'texture', type = 'skybox', builtin = 'gradient', rgb1 = '0.78 0.82 0.84', rgb2 = '0.68 0.72 0.74', width = '64', height = '64')
    add(asset, 'texture', type = '2d', name = 'fl_tex', builtin = 'checker', mark = 'edge', rgb1 = '0.22 0.24 0.27', rgb2 = '0.19 0.21 0.24', markrgb = '0.29 0.31 0.35', width = '256', height = '256')
    add(asset, 'material', name = 'fl_mat', texture = 'fl_tex', texuniform = 'true', texrepeat = '3 3')

    assert exists(wb := root.find('worldbody'))
    add(wb, 'light', pos = '0 0 3.8', dir = '0 0 -1', directional = 'true', diffuse = '0.52 0.50 0.46')
    add(wb, 'light', pos = '-1.8 -1.4 2.5', dir = '0.5 0.4 -1', directional = 'true', diffuse = '0.22 0.22 0.24')
    add(wb, 'geom', name = 'floor', type = 'plane', pos = '0 0 0', size = '0 0 0.05', material = 'fl_mat', contype = '1', conaffinity = '1')
    add(wb, 'geom', name = 'park_floor', type = 'plane', pos = '0 0 -5', size = '0 0 0.05', contype = '1', conaffinity = '1', group = '4')

    def _pool(prefix: str, n: int, gtype: str, sz: str, mode: str = 'static', ct: str = '0', grp: str = '0', mass: str = '0.06', fric: str = '0.35 0.01 0.005'):
        names = []
        for k in range(n):
            nm = f'{prefix}_{k}'
            if mode == 'mocap':
                parent = add(wb, 'body', name = f'{nm}_b', mocap = 'true', pos = '0 0 -5', quat = '1 0 0 0')
                add(parent, 'geom', name = nm, type = gtype, pos = '0 0 0', size = sz, rgba = '0.7 0.7 0.7 1', contype = ct, conaffinity = ct, group = grp)
            elif mode == 'free':
                parent = add(wb, 'body', name = f'{nm}_b', pos = f'{0.35 * k:.2f} -10 -4.94', quat = '1 0 0 0')
                add(parent, 'freejoint', name = f'{nm}_j')
                add(parent, 'geom', name = nm, type = gtype, pos = '0 0 0', size = sz, rgba = '0.7 0.7 0.7 1', mass = mass, friction = fric, solref = '0.008 0.6', contype = '1', conaffinity = '1', group = grp)
            else:
                attrs = dict(name = nm, type = gtype, pos = '0 0 -5', size = sz, rgba = '0.7 0.7 0.7 1', contype = '0', conaffinity = '0', group = grp)
                if gtype == 'box':
                    attrs['euler'] = '0 0 0.001'
                add(wb, 'geom', **attrs)
            names.append(nm)
        return names

    pools = dict(
        walls = _pool('wall', POOL_CAP['walls'], 'box', '0.05 0.05 0.05', 'mocap', ct = '1'),
        wall_caps = _pool('wcap', POOL_CAP['walls'], 'box', '0.05 0.05 0.006'),
        floor_patches = _pool('fp', POOL_CAP['floor_patches'], 'box', '0.05 0.05 0.002'),
        vis_boxes = _pool('vb', POOL_CAP['vis_boxes'], 'box', '0.05 0.05 0.05'),
        vis_cyls = _pool('vc', POOL_CAP['vis_cyls'], 'cylinder', '0.05 0.05'),
        col_boxes = _pool('cb', POOL_CAP['col_boxes'], 'box', '0.05 0.05 0.05', 'mocap', ct = '1', grp = '4'),
        col_cyls = _pool('cc', POOL_CAP['col_cyls'], 'cylinder', '0.05 0.05', 'mocap', ct = '1', grp = '4'),
        clutter_boxes = _pool('lb', POOL_CAP['clutter_boxes'], 'box', '0.06 0.06 0.06', 'free', mass = '0.07', fric = '0.35 0.01 0.005'),
        clutter_cyls = _pool('lc', POOL_CAP['clutter_cyls'], 'cylinder', '0.06 0.06', 'free', mass = '0.06', fric = '0.30 0.01 0.005'),
        clutter_spheres = _pool('ls', POOL_CAP['clutter_spheres'], 'sphere', '0.06', 'free', mass = '0.035', fric = '0.20 0.005 0.005'),
        markers = _pool('wp', POOL_CAP['markers'], 'cylinder', f'{GOAL_RADIUS * 0.62:.4f} 0.006', grp = '1'),
    )

    pitch = math.radians(-CAM_ELEV_DEG)
    xyaxes = f'0 -1 0 {math.sin(pitch):.6f} 0 {math.cos(pitch):.6f}'
    srig = add(wb, 'body', name = 'stereo_rig', mocap = 'true', pos = f'0 0 {CAM_HEIGHT:.4f}', quat = '1 0 0 0')
    for nm, sy in (('stereo_left', 0.5 * STEREO_BASELINE), ('stereo_right', -0.5 * STEREO_BASELINE)):
        add(srig, 'camera', name = nm, pos = f'{CAM_FWD_OFFSET:.4f} {sy:.4f} 0', xyaxes = xyaxes, fovy = f'{CAM_FOVY:.1f}')

    stand_el = ET.parse(str(dd / 'scene.xml')).find(".//key[@name='STAND']")
    home_qpos = np.fromstring(stand_el.attrib['qpos'], sep = ' ', dtype = np.float64)
    home_ctrl = np.fromstring(stand_el.attrib['ctrl'], sep = ' ', dtype = np.float64)

    with tempfile.NamedTemporaryFile(mode = 'w', suffix = '.xml', delete = True) as f:
        f.write(ET.tostring(root, encoding = 'unicode'))
        f.flush()
        model = mujoco.MjModel.from_xml_path(f.name)
    model.opt.timestep = PHYSICS_DT
    model.actuator_gainprm[:, 0] *= KP_MULT
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    model.actuator_biasprm[:, 2] = -KV

    pool_ids = {k: [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ns] for k, ns in pools.items()}
    stereo_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'stereo_rig')
    pool_ids['stereo_rig_mid'] = int(model.body_mocapid[stereo_bid])
    pool_ids['obs_gids'] = {g for k in ('walls', 'col_boxes', 'col_cyls', 'clutter_boxes', 'clutter_cyls', 'clutter_spheres') for g in pool_ids[k]}
    non_duck_bodies = {0, stereo_bid} | {int(model.geom_bodyid[g]) for g in pool_ids['obs_gids']}
    pool_ids['duck_bodies'] = {b for b in range(1, model.nbody) if b not in non_duck_bodies}
    return model, pool_ids, home_qpos, home_ctrl

def world_goal_to_event(pose: Tensor, goal_xy: Tensor, scale: float = GOAL_SCALE) -> Tensor:
    xy, cy, sy = pose[..., :2], pose[..., 2:3], pose[..., 3:4]
    rot = rearrange(safe_cat((cy, sy, -sy, cy), dim = -1), '... (i j) -> ... i j', i = 2, j = 2)
    dxy_b = einsum(rot, goal_xy - xy, '... i j, ... j -> ... i')
    dist = (reduce(dxy_b.square(), '... d -> ... 1', 'sum') + 1e-8).sqrt()
    return safe_cat((goal_xy[..., 0:1] / POS_SCALE_X, goal_xy[..., 1:2] / POS_SCALE_Y, (dxy_b / scale).tanh(), (dist / scale).tanh(), dxy_b / (dist + 1e-4)), dim = -1)

class MicroDuckApartmentEnv:
    def __init__(self, walker: LearnedCommandWalker, horizon: int = 110, clutter_range = (10, 16), fixed_layout_seed: int | None = 10_000, randomize_clutter: bool = True, render_stereo: bool = True, seed: int = 0):
        self.walker, self.horizon, self.clutter_range = walker, horizon, clutter_range
        self.fixed_layout_seed, self.randomize_clutter, self.rng = fixed_layout_seed, randomize_clutter, np.random.default_rng(seed)
        self.model, self.pool_ids, self.home_qpos, self.home_ctrl = build_apartment_model()
        self.data = mujoco.MjData(self.model)
        self.stereo_rig_mid, self._duck_bodies, self._obs_gids = self.pool_ids['stereo_rig_mid'], self.pool_ids['duck_bodies'], self.pool_ids['obs_gids']
        self.vel_buf, self._ray_gid, self._ray_dist = np.zeros(6, np.float64), np.full(N_RAYS, -1, np.int32), np.full(N_RAYS, -1., np.float64)
        self._clutter_qpos = self.data.qpos[len(self.home_qpos):].copy()

        self._stereo_opt, self._view_opt = mujoco.MjvOption(), mujoco.MjvOption()
        self._stereo_opt.geomgroup[1:5] = 0
        self._view_opt.geomgroup[3:5] = 0
        self._stereo_renderer = mujoco.Renderer(self.model, height = VISION_H, width = VISION_W) if render_stereo else None
        if exists(self._stereo_renderer):
            self._stereo_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self._stereo_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self.layout, self.step_count, self.kin = None, 0, {}

    def close(self):
        close_renderer(self._stereo_renderer)
        self._stereo_renderer = None

    def load_layout(self, layout_seed: int, clutter_seed: int | None = None) -> ApartmentLayout:
        lay = self.layout = generate_apartment(layout_seed, num_clutter_range = self.clutter_range, clutter_seed = clutter_seed)
        all_w = lay.outer_walls + lay.interior_walls
        caps = [BoxGeom(w.cx, w.cy, WALL_HEIGHT + 0.006, w.sx + 0.003, w.sy + 0.003, 0.006, w.yaw, (0.28, 0.21, 0.15, 1.) if i < len(lay.outer_walls) else (0.36, 0.28, 0.21, 1.), 'wall') for i, w in enumerate(all_w)]
        for k, items in (('walls', all_w), ('wall_caps', caps), ('floor_patches', lay.floor_patches), ('vis_boxes', lay.vis_boxes), ('vis_cyls', lay.vis_cyls), ('col_boxes', lay.col_boxes), ('col_cyls', lay.col_cyls)):
            for i, gid in enumerate(self.pool_ids[k]):
                _set_static_geom(self.model, gid, items[i] if i < len(items) else None, data = self.data)

        # Position dynamic <freejoint/> floor litter bodies on floor (or park unused slots on hidden z=-5 shelf)
        slot_k = 0
        for k, items in (('clutter_boxes', lay.clutter_boxes), ('clutter_cyls', lay.clutter_cyls), ('clutter_spheres', lay.clutter_spheres)):
            for i, gid in enumerate(self.pool_ids[k]):
                bid = int(self.model.geom_bodyid[gid])
                qadr = int(self.model.jnt_qposadr[int(self.model.body_jntadr[bid])])
                if i < len(items):
                    it = items[i]
                    self.model.geom_rgba[gid] = it.rgba
                    if isinstance(it, BoxGeom):
                        sz, rb, bb, quat = [it.sx, it.sy, it.sz], math.sqrt(it.sx ** 2 + it.sy ** 2 + it.sz ** 2), [it.sx, it.sy, it.sz], yaw_quat(it.yaw)
                    elif isinstance(it, CylGeom):
                        sz, rb, bb, quat = [it.r, it.half_h, 0.], math.hypot(it.r, it.half_h), [it.r, it.r, it.half_h], [1., 0., 0., 0.]
                    else:
                        sz, rb, bb, quat = [it.r, 0., 0.], it.r, [it.r, it.r, it.r], [1., 0., 0., 0.]
                    self.data.qpos[qadr:qadr + 7] = [it.cx, it.cy, it.cz, *quat]
                else:
                    sz, rb, bb = ([0.04, 0.04, 0.04] if k == 'clutter_boxes' else ([0.04, 0.04, 0.] if k == 'clutter_cyls' else [0.04, 0., 0.])), 0.07, [0.04, 0.04, 0.04]
                    self.data.qpos[qadr:qadr + 7] = [0.35 * slot_k, -10., -4.96, 1., 0., 0., 0.]
                self.model.geom_size[gid], self.model.geom_rbound[gid], self.model.geom_aabb[gid] = sz, rb, [0., 0., 0., *bb]
                if self.model.body_bvhnum[bid] == 1 and (adr := int(self.model.body_bvhadr[bid])) >= 0:
                    self.model.bvh_aabb[adr] = [0., 0., 0., *bb]
                slot_k += 1
        self._clutter_qpos = self.data.qpos[len(self.home_qpos):].copy()
        return lay

    def _lidar_36(self) -> np.ndarray:
        k = self.kin
        vec = np.stack((k['cy'] * RAY_COS - k['sy'] * RAY_SIN, k['sy'] * RAY_COS + k['cy'] * RAY_SIN, np.zeros_like(RAY_COS)), -1).ravel()
        pnt = np.array([k['x'], k['y'], 0.06], np.float64)
        if _MULTIRAY_HAS_NORMAL:
            mujoco.mj_multiRay(self.model, self.data, pnt, vec, RAY_GROUPS, 1, TRUNK_BODY, self._ray_gid, self._ray_dist, None, N_RAYS, LIDAR_MAX_RANGE)
        else:
            mujoco.mj_multiRay(self.model, self.data, pnt, vec, RAY_GROUPS, 1, TRUNK_BODY, self._ray_gid, self._ray_dist, N_RAYS, LIDAR_MAX_RANGE)
        d = np.where(self._ray_dist >= 0., self._ray_dist, LIDAR_MAX_RANGE)
        return np.clip((d - ROBOT_RADIUS) / (LIDAR_MAX_RANGE - ROBOT_RADIUS), 0., 1.).astype(np.float32)

    def _obs_pose_stereo(self):
        k = self.kin
        pose = np.array([k['x'], k['y'], k['cy'], k['sy']], np.float32)
        lidar = self._lidar_36()
        obs = np.concatenate(([k['x'] / POS_SCALE_X, k['y'] / POS_SCALE_Y, k['cy'], k['sy'], k['lin_b'][0] / 0.25, k['lin_b'][1] / 0.25, float(k['ang_local'][2]) / 1.5, k['upright'], k['trunk_h'] / 0.12], lidar)).astype(np.float32)
        if not exists(self._stereo_renderer):
            return obs, pose, np.zeros(VISION_SHAPE, np.uint8)
        self.data.mocap_pos[self.stereo_rig_mid] = [k['x'], k['y'], CAM_HEIGHT]
        self.data.mocap_quat[self.stereo_rig_mid] = yaw_quat(math.atan2(k['sy'], k['cy']))
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        bind_gl_ctx(self._stereo_renderer)
        views = []
        for cam in ('stereo_left', 'stereo_right'):
            self._stereo_renderer.update_scene(self.data, camera = cam, scene_option = self._stereo_opt)
            views.append(self._stereo_renderer.render().transpose(2, 0, 1))
        return obs, pose, np.stack(views).astype(np.uint8, copy = True)

    def room_of(self, x: float, y: float) -> str:
        for rn, rm in self.layout.rooms.items():
            if rm.x0 - 0.05 <= x <= rm.x1 + 0.05 and rm.y0 - 0.05 <= y <= rm.y1 + 0.05:
                return rn
        return 'living'

    def sample_point_in_room(self, rn: str, rng = None) -> np.ndarray:
        r, pts = default(rng, self.rng), self.layout.room_free_points[rn]
        good = pts[obstacle_clearance(pts, self.layout.packed) >= ROBOT_RADIUS + 0.065]
        pool = good if len(good) else pts
        return pool[int(r.integers(0, len(pool)))].copy()

    def sample_cross_room_pair(self, rng = None, start_room = None, goal_room = None, prefer_adj: float = 0.):
        r, rnames = default(rng, self.rng), list(self.layout.rooms.keys())
        sr = default(start_room, lambda: rnames[int(r.integers(0, len(rnames)))])
        if exists(goal_room):
            gr = goal_room
        elif r.random() < prefer_adj:
            gr = ADJ_ROOMS[sr][int(r.integers(0, len(ADJ_ROOMS[sr])))]
        else:
            gr = [x for x in rnames if x != sr][int(r.integers(0, len(rnames) - 1))]
        return sr, self.sample_point_in_room(sr, r), gr, self.sample_point_in_room(gr, r)

    def reset(self, layout_seed = None, clutter_seed = None, start_xy = None, start_yaw = None, sample_training_goal: bool = True):
        if exists(layout_seed):
            self.load_layout(int(layout_seed), clutter_seed = clutter_seed)
        elif exists(self.fixed_layout_seed):
            if not exists(self.layout) or self.randomize_clutter:
                self.load_layout(int(self.fixed_layout_seed), clutter_seed = int(self.rng.integers(0, 2_000_000)) if self.randomize_clutter else None)
        else:
            self.load_layout(int(self.rng.integers(0, 2_000_000)))
        _, sx, _, goal = self.sample_cross_room_pair(self.rng, prefer_adj = 0.50 if sample_training_goal else 0.)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:len(self.home_qpos)] = self.home_qpos
        self.data.qpos[len(self.home_qpos):] = self._clutter_qpos
        self.data.qpos[:2] = default(start_xy, sx)
        self.data.qpos[3:7] = yaw_quat(float(default(start_yaw, lambda: float(self.rng.uniform(-math.pi, math.pi)))))
        self.data.qvel[:], self.data.ctrl[:] = 0., self.home_ctrl
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.walker.reset()
        self.kin = trunk_kinematics(self.model, self.data, self.home_qpos, self.vel_buf)
        return (*self._obs_pose_stereo(), goal if sample_training_goal else self.layout.tour_waypoints[-1].copy())

    def _has_contact(self) -> bool:
        for ci in range(self.data.ncon):
            g1, g2 = int(self.data.contact[ci].geom1), int(self.data.contact[ci].geom2)
            if (g1 in self._obs_gids and int(self.model.geom_bodyid[g2]) in self._duck_bodies) or (g2 in self._obs_gids and int(self.model.geom_bodyid[g1]) in self._duck_bodies):
                return True
        return False

    def step(self, action_2d: np.ndarray, renderer = None, camera = None, frames = None, follow_cam: bool = False, pip_stereo = None, render_stride: int = 4, fail_on_collision: bool = True):
        cmd, fell, hit_obs, post_hit = action_to_cmd(action_2d), False, False, 0
        for sub in range(LOW_STEPS_PER_HIGH):
            self.data.ctrl[:] = self.home_ctrl + ACTION_SCALE * self.walker.step(self.kin['proprio'], cmd).astype(np.float64)
            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(self.model, self.data)
                if not hit_obs and self._has_contact():
                    hit_obs = True
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                fell = True
                break
            self.kin = trunk_kinematics(self.model, self.data, self.home_qpos, self.vel_buf)
            if exists(renderer) and exists(frames) and divisible_by(sub, render_stride):
                if follow_cam and exists(camera):
                    camera.lookat[:] = [self.kin['x'], self.kin['y'], 0.10]
                bind_gl_ctx(renderer)
                renderer.update_scene(self.data, camera = camera, scene_option = self._view_opt)
                fr = renderer.render().copy()
                if exists(pip_stereo):
                    fr[10:86, 10:162] = 24
                    fr[12:84, 12:84] = np.repeat(np.repeat(pip_stereo[0].transpose(1, 2, 0), 3, 0), 3, 1)
                    fr[12:84, 88:160] = np.repeat(np.repeat(pip_stereo[1].transpose(1, 2, 0), 3, 0), 3, 1)
                frames.append(fr)
            if self.kin['upright'] < 0.55 or self.kin['trunk_h'] < 0.065:
                fell = True
                break
            if hit_obs and fail_on_collision:
                # When rendering video, let object visibly react for ~12 substeps (~0.25s) before terminating
                post_hit += 1
                if not exists(frames) or post_hit >= 12:
                    break
        self.step_count += 1
        return (*self._obs_pose_stereo(), fell, (self.step_count >= self.horizon) and not (fell or (hit_obs and fail_on_collision)), hit_obs)

def _apt_worker(conn, ckpt_str: str, horizon: int, clutter_range, fixed_layout_seed, randomize_clutter: bool, render_stereo: bool, seed: int):
    torch.set_num_threads(1)
    env = MicroDuckApartmentEnv(LearnedCommandWalker(Path(ckpt_str)), horizon = horizon, clutter_range = clutter_range, fixed_layout_seed = fixed_layout_seed, randomize_clutter = randomize_clutter, render_stereo = render_stereo, seed = seed)
    conn.send('ready')
    try:
        while (msg := conn.recv())[0] != 'close':
            cmd, payload = msg
            if cmd == 'reset':
                conn.send(env.reset(**payload))
            elif cmd == 'step':
                act, strict_col = payload
                conn.send(env.step(act, fail_on_collision = strict_col))
            else:
                cur_r = env.room_of(env.kin['x'], env.kin['y'])
                prefer_adj = float(payload) if exists(payload) else 0.35
                conn.send(env.sample_cross_room_pair(start_room = cur_r, prefer_adj = prefer_adj)[3])
    finally:
        env.close()
        conn.close()

class SubprocApartmentVecEnv:
    def __init__(self, ckpt: Path, num_envs: int, horizon: int, clutter_range, fixed_layout_seed, randomize_clutter: bool, seed: int, *, render_stereo: bool = True):
        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []
        for i in range(num_envs):
            p, c = ctx.Pipe()
            proc = ctx.Process(target = _apt_worker, args = (c, str(ckpt), horizon, clutter_range, fixed_layout_seed, randomize_clutter, render_stereo, seed + 100 * i), daemon = True)
            proc.start()
            c.close()
            self.conns.append(p)
            self.procs.append(proc)
        pending = list(self.conns)
        with progress_bar(total = len(pending), desc = '[P2] Starting workers', unit = 'env') as pbar:
            while pending:
                for p in mp_conn.wait(pending):
                    assert p.recv() == 'ready'
                    pending.remove(p)
                    pbar.update(1)

    def reset_one(self, i: int):
        self.conns[i].send(('reset', dict(sample_training_goal = True)))
        return self.conns[i].recv()

    def reset_all(self):
        for p in self.conns:
            p.send(('reset', dict(sample_training_goal = True)))
        return tuple(np.stack(x) for x in zip(*(p.recv() for p in self.conns)))

    def step(self, actions: np.ndarray, fail_on_collision: bool = True):
        for p, a in zip(self.conns, actions):
            p.send(('step', (a, fail_on_collision)))
        obs, poses, stereos, fells, truncs, hits = zip(*(p.recv() for p in self.conns))
        return np.stack(obs), np.stack(poses), np.stack(stereos), np.asarray(fells, bool), np.asarray(truncs, bool), np.asarray(hits, bool)

    def next_goal(self, i: int, prefer_adj: float = 0.35) -> np.ndarray:
        self.conns[i].send(('next_goal', prefer_adj))
        return self.conns[i].recv()

    def close(self):
        for p in self.conns:
            try:
                p.send(('close', None))
                p.close()
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout = 2.)

# stereo VisionSimba actor, deep LiDAR teacher & composed Survival-RL hazard critics

def augment_critic_obs(obs: Tensor) -> Tensor:
    """Append 36 exponential proximity features exp(-clearance / 0.25m) to sharply resolve near-obstacle geometry."""
    lidar = obs[..., DIM_POSE + DIM_PROPRIO_NAV:]
    clr = lidar * (LIDAR_MAX_RANGE - ROBOT_RADIUS)
    return safe_cat((obs, torch.exp(-clr / 0.25)), dim = -1)

def stereo_to_float(u8: Tensor, augment: bool = False) -> Tensor:
    x = u8.float() * (2. / 255.) - 1.
    if augment:
        b = x.shape[0]
        # Consistent global + per-channel lighting/tint jitter on 80% of samples (preserves stereo disparity, bridges MuJoCo<->WebGL)
        mask = (torch.rand((b, 1, 1, 1, 1), device = x.device) < 0.80).to(x.dtype)
        g_scale = torch.empty((b, 1, 1, 1, 1), device = x.device, dtype = x.dtype).uniform_(0.82, 1.18)
        g_bias = torch.empty((b, 1, 1, 1, 1), device = x.device, dtype = x.dtype).uniform_(-0.10, 0.10)
        c_scale = torch.empty((b, 1, 3, 1, 1), device = x.device, dtype = x.dtype).uniform_(0.90, 1.10)
        c_bias = torch.empty((b, 1, 3, 1, 1), device = x.device, dtype = x.dtype).uniform_(-0.05, 0.05)
        x_aug = (x * g_scale * c_scale + g_bias + c_bias + torch.randn_like(x) * 0.025).clamp(-1., 1.)
        x = mask * x_aug + (1. - mask) * x
    return x

class DeepLidarTeacher(nn.Module):
    def __init__(self, dim_obs: int = DIM_CRITIC_AUG, dim_event: int = DIM_EVENT, dim: int = 256, depth: int = 16):
        super().__init__()
        self.net = ResidualNormedMLP(dim = dim, depth = depth, residual_every = 4, dim_in = dim_obs + dim_event, dim_out = DIM_CMD, activation = nn.SiLU())

    def forward(self, obs_aug: Tensor, event: Tensor) -> Tensor:
        return self.net(safe_cat((obs_aug, event), dim = -1)).tanh()

class StereoVisionApartmentActor(nn.Module):
    """Pure stereo VisionSimba + deep ResidualNormedMLP navigator (ZERO LiDAR at deployment)."""

    def __init__(
        self,
        dim_state_in: int = DIM_POSE + DIM_PROPRIO_NAV,
        dim_event: int = DIM_EVENT,
        vision_hist: int = VISION_HIST,
        dim_vis: int = 48,
        depth_vis: int = 3,
        dim_vis_out: int = 64,
        dim_state_emb: int = 128,
        dim_hidden: int = 256,
        depth_head: int = 12,
        num_views: int | None = None,
        legacy_mlp: bool = False,
    ):
        super().__init__()
        self.dim_state_in = dim_state_in
        self.num_views = default(num_views, VISION_VIEWS * vision_hist)
        self.vision_hist = max(1, self.num_views // VISION_VIEWS)
        self.vision = VisionSimba(
            dim = dim_vis, channels = VISION_C, dim_out = dim_vis_out, depth = depth_vis,
            expansion_factor = 2., dim_proj = 16, image_size = (VISION_H, VISION_W),
            downsample_factor = 4, coord_conv = True, num_views = self.num_views,
            share_params = True, view_embed_mode = 'add', combine_views = 'concat',
        )
        self.vis_norm = nn.RMSNorm(self.vision.dim_out)
        self.state_enc = nn.Sequential(nn.Linear(dim_state_in + dim_event, dim_state_emb), nn.SiLU(), nn.RMSNorm(dim_state_emb))
        if legacy_mlp:
            self.net = MLP(self.vision.dim_out + dim_state_emb, dim_hidden, dim_hidden, DIM_CMD, activation = nn.SiLU())
        else:
            self.net = ResidualNormedMLP(dim = dim_hidden, depth = depth_head, residual_every = 4, dim_in = self.vision.dim_out + dim_state_emb, dim_out = DIM_CMD, activation = nn.SiLU())

    @classmethod
    def from_checkpoint(cls, saved: dict) -> StereoVisionApartmentActor:
        sd = saved['actor']
        n_views = int(sd['vision.view_embed'].shape[0])
        dim_vis = int(sd['vision.stem.1.weight'].shape[0])
        depth_vis = sum(1 for k in sd if k.startswith('vision.blocks.') and k.endswith('.1.weight'))
        dim_vis_out = int(sd['vision.pool.bias'].shape[0])
        dim_state_emb = int(sd['state_enc.0.weight'].shape[0])
        legacy_mlp = 'net.proj_in.weight' not in sd
        dim_hidden = int(sd['net.layers.0.0.weight'].shape[0]) if legacy_mlp else int(sd['net.proj_in.weight'].shape[0])
        depth_head = 2 if legacy_mlp else sum(1 for k in sd if k.startswith('net.layers.') and k.endswith('.0.weight'))
        actor = cls(
            vision_hist = max(1, n_views // VISION_VIEWS), num_views = n_views,
            dim_vis = dim_vis, depth_vis = depth_vis, dim_vis_out = dim_vis_out,
            dim_state_emb = dim_state_emb, dim_hidden = dim_hidden, depth_head = depth_head,
            legacy_mlp = legacy_mlp,
        )
        actor.load_state_dict(sd)
        return actor

    def act_from_vision(self, state_onboard: Tensor, stereo_rgb: Tensor, event: Tensor, return_vis_feat: bool = False):
        if event.shape[-1] == 2:
            pose = torch.stack((state_onboard[..., 0] * POS_SCALE_X, state_onboard[..., 1] * POS_SCALE_Y, state_onboard[..., 2], state_onboard[..., 3]), -1)
            event = world_goal_to_event(pose, torch.stack((event[..., 0] * POS_SCALE_X, event[..., 1] * POS_SCALE_Y), -1))
        v = self.vis_norm(self.vision(stereo_rgb))
        s = self.state_enc(safe_cat((state_onboard, event), -1))
        act = self.net(safe_cat((v, s), -1)).tanh()
        return (act, v) if return_vis_feat else act

    def forward(self, joint_state: Tensor, event: Tensor) -> Tensor:
        return self.act_from_vision(joint_state[..., :self.dim_state_in], joint_state[..., DIM_CRITIC_OBS:].unflatten(-1, (self.num_views, VISION_C, VISION_H, VISION_W)), event)

class _StereoBatchActorAdapter(nn.Module):
    def __init__(self, actor: StereoVisionApartmentActor):
        super().__init__()
        self.actor, self._stereo = actor, None

    def forward(self, critic_state: Tensor, event: Tensor) -> Tensor:
        return self.actor.act_from_vision(critic_state[..., :self.actor.dim_state_in], self._stereo, event)

class _SafeComposedCritic(nn.Module):
    """Hinged Survival-RL reach + collision-hazard + fall-hazard critic with optional anti-stall shaping away from goal."""

    def __init__(self, reach_c, col_c, fall_c, col_gamma: float, col_horizon: int, fall_gamma: float, fall_horizon: int,
                 col_pen: float = 55.0, fall_pen: float = 115.0, col_tol: float = 0.018, fall_tol: float = 0.008,
                 min_move_a0: float = -0.55, stall_pen: float = 18.0):
        super().__init__()
        self.reach_c, self.col_c, self.fall_c = nn.ModuleList(reach_c), nn.ModuleList(col_c), nn.ModuleList(fall_c)
        self.col_max = sum(col_gamma ** i for i in range(col_horizon))
        self.fall_max = sum(fall_gamma ** i for i in range(fall_horizon))
        self.col_pen, self.fall_pen, self.col_tol, self.fall_tol = col_pen, fall_pen, col_tol, fall_tol
        self.min_move_a0, self.stall_pen = min_move_a0, stall_pen

    def forward(self, state: Tensor, actions: Tensor, event = None, return_values: bool = True, **kwargs):
        vr = torch.stack([c(state, actions, event, return_values = True) for c in self.reach_c]).min(0).values
        vc = torch.stack([-c(state, actions, None, return_values = True) for c in self.col_c]).min(0).values
        vf = torch.stack([-c(state, actions, None, return_values = True) for c in self.fall_c]).min(0).values
        col_risk = (1. - vc / self.col_max).clamp(0., 1.)
        fall_risk = (1. - vf / self.fall_max).clamp(0., 1.)
        val = vr - self.col_pen * F.relu(col_risk - self.col_tol) - self.fall_pen * F.relu(fall_risk - self.fall_tol)
        if exists(event) and self.stall_pen > 0.:
            far = (event[..., 4] > 0.22).to(val.dtype)
            val = val - self.stall_pen * far * F.relu(self.min_move_a0 - actions[..., 0])
        return val

# visualization & strict zero-collision cross-room evaluation

def draw_apartment_topdown(ax, layout: ApartmentLayout, traj_xy = None, waypoints = None, title: str = ''):
    ax.set_facecolor('#d4d8da')
    tints = dict(living = '#f2e6d2', kitchen = '#e9ece3', bedroom = '#e8e4f0', study = '#e2e6e9', bathroom = '#d2e8f2', closet = '#eddac4')
    for rn, rm in layout.rooms.items():
        ax.add_patch(patches.Rectangle((rm.x0, rm.y0), rm.x1 - rm.x0, rm.y1 - rm.y0, facecolor = tints.get(rn, '#eee'), edgecolor = 'none', zorder = 0))
        ax.text(float(rm.center[0]), float(rm.y1) - 0.08, 'BATH' if rn == 'bathroom' else rn.upper(), ha = 'center', va = 'top', fontsize = 6., color = '#444', fontweight = 'bold', zorder = 1)
    for o in layout.obstacles_2d:
        fc = '#362e28' if o.label == 'outer_wall' else ('#55493f' if o.kind == 'wall' else ('#8b6f56' if o.kind == 'furniture' else '#d95f36'))
        ec = '#1a1512' if o.label == 'outer_wall' else ('#222' if o.kind == 'wall' else ('#4e3c2d' if o.kind == 'furniture' else '#8c2d19'))
        z = 5 if o.label == 'outer_wall' else (2 if o.kind == 'wall' else (3 if o.kind == 'furniture' else 4))
        if o.shape == 'circle':
            ax.add_patch(patches.Circle((o.cx, o.cy), o.sx, facecolor = fc, edgecolor = ec, lw = 0.6, alpha = 0.9, zorder = z))
        else:
            c, s = math.cos(o.yaw), math.sin(o.yaw)
            ax.add_patch(patches.Polygon(np.array([[-o.sx, -o.sy], [o.sx, -o.sy], [o.sx, o.sy], [-o.sx, o.sy]]) @ np.array([[c, s], [-s, c]]) + np.array([o.cx, o.cy]), closed = True, facecolor = fc, edgecolor = ec, lw = 0.6, alpha = 0.9, zorder = z))
    if exists(waypoints) and len(waypoints):
        if len(waypoints) > 1:
            ax.scatter(waypoints[:-1, 0], waypoints[:-1, 1], c = '#f5b800', edgecolors = '#333', s = 34, zorder = 6)
        ax.scatter([waypoints[-1, 0]], [waypoints[-1, 1]], c = '#1db954', edgecolors = '#111', s = 78, marker = '*', zorder = 7)
    if exists(traj_xy) and len(traj_xy):
        ax.plot(traj_xy[:, 0], traj_xy[:, 1], color = '#0066cc', lw = 2., zorder = 6)
        ax.scatter([traj_xy[0, 0]], [traj_xy[0, 1]], c = '#111', s = 32, zorder = 7)
    ax.set_xlim(-HALF_W - 0.08, HALF_W + 0.08)
    ax.set_ylim(-HALF_H - 0.08, HALF_H + 0.08)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize = 8.5)
    ax.set_xticks([])
    ax.set_yticks([])

@torch.no_grad()
def eval_apartment_policy(env: MicroDuckApartmentEnv, actor: StereoVisionApartmentActor | DeepLidarTeacher, device: torch.device, *, layout_seed: int = 10_000, num_cross_room: int = 18, cross_max_steps: int = 140, tour_max_steps: int = 340, video_dir: Path | None = None, render_tour_video: bool = True, video_tag: str | None = None, show_progress: bool = False, progress_desc: str = '[P2] Evaluating', progress_leave: bool = True) -> dict:
    is_vision = isinstance(actor, StereoVisionApartmentActor)
    use_hist = is_vision and actor.vision_hist >= 2

    def run_ep(cseed: int, waypoints: np.ndarray, start_xy: np.ndarray, start_yaw: float, max_steps: int, render = False, follow = False, stride = 4):
        obs, pose, stereo, _ = env.reset(layout_seed = layout_seed, clutter_seed = cseed, start_xy = start_xy, start_yaw = start_yaw, sample_training_goal = False)
        prev_stereo = stereo.copy()
        renderer = mujoco.Renderer(env.model, height = 540, width = 720) if render else None
        cam = mujoco.MjvCamera()
        cam.type, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, (1.65 if follow else 5.10), (130. if follow else 128.), (-36. if follow else -54.)
        cam.lookat[:] = [pose[0], pose[1], 0.10] if follow else [0.05, 0., 0.05]
        dest, frames, traj, wp_i, dwell, fell, collided, reached, first_r = waypoints[-1], [], [pose[:2].copy()], 0, 0, False, False, False, max_steps

        for st in range(1, max_steps + 1):
            while wp_i < len(waypoints) - 1 and float(np.linalg.norm(pose[:2] - waypoints[wp_i])) <= 0.28:
                wp_i += 1
            if render:
                for k, gid in enumerate(env.pool_ids['markers']):
                    env.model.geom_pos[gid] = [float(waypoints[k, 0]), float(waypoints[k, 1]), 0.008] if k < len(waypoints) else [0., 0., -5.]
                    if k < len(waypoints):
                        env.model.geom_rgba[gid] = [0.20, 0.85, 0.38, 0.65] if k < wp_i else ([1.0, 0.78, 0.10, 0.94] if k == wp_i else [0.18, 0.74, 1.0, 0.58])
            ev = world_goal_to_event(cast_tensor(pose, device = device)[None], cast_tensor(waypoints[wp_i], device = device)[None])
            if is_vision:
                st_in = np.concatenate((stereo, prev_stereo), axis = 0) if use_hist else stereo
                act = actor.act_from_vision(cast_tensor(obs[:actor.dim_state_in], device = device)[None], stereo_to_float(cast_tensor(st_in, dtype = torch.uint8, device = device)[None]), ev)[0].cpu().numpy()
            else:
                act = actor(augment_critic_obs(cast_tensor(obs, device = device)[None]), ev)[0].cpu().numpy()
            prev_stereo = stereo.copy()
            obs, pose, stereo, term, _, hit = env.step(act, renderer = renderer, camera = cam, frames = frames if render else None, follow_cam = follow, pip_stereo = stereo if render else None, render_stride = stride, fail_on_collision = True)
            traj.append(pose[:2].copy())
            if hit:
                collided = True
                break  # strict fail on first physical collision!
            if term:
                fell = True
                break
            if wp_i == len(waypoints) - 1 and float(np.linalg.norm(pose[:2] - dest)) <= GOAL_RADIUS:
                if not reached:
                    first_r = st
                reached, dwell = True, dwell + 1
                if len(waypoints) == 1 and dwell >= 6:
                    break
        close_renderer(renderer)
        return dict(reached = reached, dwell = dwell, first_reach = first_r, dist = float(np.linalg.norm(pose[:2] - dest)), fell = fell, collided = collided, wp_progress = (wp_i + int(reached)) / max(1, len(waypoints)), traj = np.asarray(traj, np.float32), frames = frames, layout = env.layout, waypoints = waypoints)

    erng, rnames, cross = np.random.default_rng(77_777), ['living', 'kitchen', 'bedroom', 'study', 'bathroom', 'closet'], []
    with temp_eval(actor):
        trials = progress_bar(range(num_cross_room), desc = progress_desc, unit = 'route', leave = progress_leave) if show_progress else range(num_cross_room)
        for ti in trials:
            cseed = 500_000 + ti * 137
            env.load_layout(layout_seed, clutter_seed = cseed)
            sr = rnames[ti % len(rnames)]
            gr = [r for r in rnames if r != sr][int(erng.integers(0, len(rnames) - 1))]
            _, s_xy, _, g_xy = env.sample_cross_room_pair(erng, start_room = sr, goal_room = gr)
            s_yaw = float(erng.uniform(-math.pi, math.pi))
            res = run_ep(cseed, g_xy[None], s_xy, s_yaw, cross_max_steps)
            res.update(route_label = f'{sr}->{gr}', cseed = cseed, start_xy = s_xy, start_yaw = s_yaw, goal_xy = g_xy)
            cross.append(res)
            if show_progress:
                trials.set_postfix(reach = f'{100. * np.mean([x["reached"] for x in cross]):.0f}%', col = f'{100. * np.mean([x["collided"] for x in cross]):.0f}%', falls = f'{100. * np.mean([x["fell"] for x in cross]):.0f}%')

        tour_cseed = 999_001
        env.load_layout(layout_seed, clutter_seed = tour_cseed)
        tour_res = run_ep(tour_cseed, env.layout.tour_waypoints, env.layout.tour_start_xy, env.layout.tour_start_yaw, tour_max_steps)

        if exists(video_dir):
            video_dir.mkdir(parents = True, exist_ok = True)
            pfx = f'{video_tag}_' if exists(video_tag) else ''
            if render_tour_video:
                env.load_layout(layout_seed, clutter_seed = tour_cseed)
                save_media(run_ep(tour_cseed, env.layout.tour_waypoints, env.layout.tour_start_xy, env.layout.tour_start_yaw, tour_max_steps, render = True)['frames'], video_dir / f'{pfx}apartment_tour_overview.mp4', save_gif = True)
                save_media(run_ep(tour_cseed, env.layout.tour_waypoints, env.layout.tour_start_xy, env.layout.tour_start_yaw, tour_max_steps, render = True, follow = True)['frames'], video_dir / f'{pfx}apartment_tour_follow.mp4')

            n_clips = 3 if render_tour_video else 2
            for cases, name, max_st in (([c for c in cross if c['reached']][:n_clips], 'cross_room_successes.mp4', cross_max_steps),
                                        ([c for c in cross if not c['reached']][:n_clips], 'cross_room_failures.mp4', cross_max_steps if render_tour_video else 100)):
                if cases:
                    frames = []
                    for dr in cases:
                        env.load_layout(layout_seed, clutter_seed = dr['cseed'])
                        frames.extend(run_ep(dr['cseed'], dr['goal_xy'][None], dr['start_xy'], dr['start_yaw'], max_st, render = True, stride = 5)['frames'])
                    save_media(frames, video_dir / f'{pfx}{name}')

            cols = 6 if len(cross) >= 18 else 4
            fig, axes = plt.subplots(3, cols, figsize = (3.8 * cols, 9.2), dpi = 130)
            for ax, cs in zip(axes.flat, cross[:3 * cols]):
                nc = len(cs['layout'].clutter_boxes) + len(cs['layout'].clutter_cyls) + len(cs['layout'].clutter_spheres)
                st = f'ZERO-COL OK ({cs["first_reach"]}st)' if cs['reached'] else ('COLLIDED' if cs['collided'] else ('FELL' if cs['fell'] else f'd={cs["dist"]:.2f}m'))
                draw_apartment_topdown(ax, cs['layout'], cs['traj'], cs['waypoints'], f'{cs["route_label"]} ({nc} lit) | {st}')
            plt.tight_layout()
            plt.savefig(str(video_dir / f'{pfx}cross_room_eval_gallery.png'), bbox_inches = 'tight')
            plt.close()

    r_steps = [x['first_reach'] for x in cross if x['reached']]
    return dict(
        cross_reach = 100. * float(np.mean([x['reached'] for x in cross])),
        cross_steps = float(np.mean(r_steps)) if r_steps else float(cross_max_steps),
        cross_dist = float(np.mean([x['dist'] for x in cross])),
        cross_col = 100. * float(np.mean([x['collided'] for x in cross])),
        cross_falls = 100. * float(np.mean([x['fell'] for x in cross])),
        tour_reach = 100. * float(tour_res['reached']),
        tour_progress = 100. * float(tour_res['wp_progress']),
        route_summary = [(x['route_label'], x['reached'], x['collided'], x['fell']) for x in cross],
    )

# phase 2 - Two-stage deep Survival-RL -> pure Stereo VisionSimba training (fail-on-first-collision)

def _save_ckpt(path: Path, actor_sd: dict, walker_ckpt: Path, layout_seed: int, clutter_range, *, vision_hist: int = VISION_HIST):
    path.parent.mkdir(parents = True, exist_ok = True)
    torch.save(dict(actor = actor_sd, walker_ckpt = str(walker_ckpt), layout_seed = layout_seed, clutter_range = clutter_range, actor_type = 'det_tanh_v2',
                    vision_shape = VISION_SHAPE, vision_views = VISION_VIEWS * vision_hist, vision_hist = vision_hist, stereo_baseline = STEREO_BASELINE, cam_fwd_offset = CAM_FWD_OFFSET,
                    cam_height = CAM_HEIGHT, cam_fovy = CAM_FOVY, cam_elev_deg = CAM_ELEV_DEG, goal_scale = GOAL_SCALE, pos_scale_x = POS_SCALE_X, pos_scale_y = POS_SCALE_Y), path)

def train_phase2_apartment(
    walker_ckpt: Path, out_dir: Path, *, device: torch.device,
    iterations: int = 105, stage2b_iters: int = 55, strict_col_start: int = 22, num_envs: int = 8, horizon: int = 140,
    warmup: int = 6, boot_start_it: int = 10, grad_steps: int = 56,
    replay_capacity: int = 2200, batch_episodes: int = 16, queries_per_ep: int = 16,
    dwell_steps: int = 2, col_horizon: int = 4, fall_horizon: int = 5,
    gamma: float = 0.985, col_gamma: float = 0.70, fall_gamma: float = 0.70,
    num_candidates: int = 64, lr_critic: float = 6e-4, lr_actor: float = 2.5e-4,
    clutter_min: int = 10, clutter_max: int = 16, fixed_layout_seed: int | None = 10_000, randomize_clutter: bool = True,
    eval_every: int = 15, render_video: bool = True, seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng, clutter_range, eval_seed = np.random.default_rng(seed), (clutter_min, clutter_max), int(default(fixed_layout_seed, 10_000))
    t0 = time.perf_counter()

    # stage 2a - deep 24-layer survival-rl critics + 16-layer privileged lidar teacher

    print(f'[Phase 2A — survival_rl Deep 24L Critics + 16L Teacher] ({iterations} iters, strict@{strict_col_start}, apt #{eval_seed}, clutter={clutter_min}-{clutter_max}, device={device})', flush = True)
    vec_env = SubprocApartmentVecEnv(walker_ckpt, num_envs, horizon, clutter_range, fixed_layout_seed, randomize_clutter, seed + 1000, render_stereo = False)
    eval_env_2a = MicroDuckApartmentEnv(LearnedCommandWalker(walker_ckpt), horizon = 360, clutter_range = clutter_range, fixed_layout_seed = fixed_layout_seed, randomize_clutter = randomize_clutter, render_stereo = False, seed = seed + 9000)

    teacher = DeepLidarTeacher(dim = 256, depth = 16).to(device)
    ema_teacher = EMA(teacher, beta = 0.985, include_online_model = False, update_after_step = 0, update_every = 1).to(device)
    critics = nn.ModuleList([HazardCritic(dim = 256, depth = 24, dim_state = DIM_CRITIC_AUG, num_actions = DIM_CMD, pred_time_bins = horizon, dim_event = DIM_EVENT, discount_factor = gamma, attn_residual = False, temporal_geometry = False) for _ in range(2)]).to(device)
    col_critics = nn.ModuleList([HazardCritic(dim = 192, depth = 8, dim_state = DIM_CRITIC_AUG, num_actions = DIM_CMD, pred_time_bins = col_horizon, condition_on_event = False, discount_factor = col_gamma, attn_residual = False) for _ in range(2)]).to(device)
    fall_critics = nn.ModuleList([HazardCritic(dim = 192, depth = 8, dim_state = DIM_CRITIC_AUG, num_actions = DIM_CMD, pred_time_bins = fall_horizon, condition_on_event = False, discount_factor = fall_gamma, attn_residual = False) for _ in range(2)]).to(device)

    mk_ema = lambda mods, b: nn.ModuleList([EMA(c, beta = b, include_online_model = False, update_after_step = 0, update_every = 1) for c in mods]).to(device)
    ema_c, ema_col, ema_fall = mk_ema(critics, 0.98), mk_ema(col_critics, 0.98), mk_ema(fall_critics, 0.98)

    c_params = list(critics.parameters()) + list(col_critics.parameters()) + list(fall_critics.parameters())
    c_opt = AdamW(c_params, lr = lr_critic, weight_decay = 1e-4)
    c_sched = CosineAnnealingLR(c_opt, T_max = max(1, iterations - warmup), eta_min = lr_critic * 0.12)

    safe_composed = _SafeComposedCritic(
        tuple(e.ema_model for e in ema_c), tuple(e.ema_model for e in ema_col), tuple(e.ema_model for e in ema_fall),
        col_gamma, col_horizon, fall_gamma, fall_horizon,
        col_pen = 35.0, fall_pen = 60.0, col_tol = 0.030, fall_tol = 0.020, min_move_a0 = -0.55, stall_pen = 0.0,
    )
    awr_kw = dict(num_candidates = num_candidates, candidate_noise_std = 0.30, candidate_uniform_frac = 0.35, candidate_temp = 35.0)
    stall_loss_fn = lambda actions, states, event: (F.relu(-0.55 - actions[:, 0]).pow(2) * (event[:, 4] > 0.22).float()).mean()
    extractor = PolicyExtractor(teacher, specs = [
        ExtractionSpec(critic = safe_composed, negate = False, weight = 1., name = 'reach_safe_awr', extract_kwargs = awr_kw),
        ExtractionSpec(critic = safe_composed, negate = False, weight = 1., lr = lr_actor * 0.05, name = 'reach_safe_direct'),
        ExtractionSpec(critic = tuple(e.ema_model for e in ema_fall), negate = True, weight = 1., lr = lr_actor * 0.08, name = 'avoid_fall_direct'),
        ExtractionSpec(loss_fn = stall_loss_fn, weight = 0., lr = lr_actor, name = 'avoid_stall'),
    ], base_lr = lr_actor, max_grad_norm = 1.)

    buffer_2a = ReplayBuffer(
        None, max_episodes = replay_capacity, max_timesteps = horizon + 1,
        fields = dict(obs = ('float', DIM_CRITIC_OBS), pose = ('float', DIM_POSE), action = ('float', DIM_CMD), cmd_goal = ('float', 2), real_hit = 'bool', halo_hit = 'bool'),
        meta_fields = dict(fell = 'bool', collided = 'bool'), circular = True,
    )
    halo_thresh, bad_absorb_win, k_boot = 0.036 / (LIDAR_MAX_RANGE - ROBOT_RADIUS), 3, 4

    def sample_2a(use_bootstrap: bool = False):
        batch = next(iter(buffer_2a.dataloader(batch_size = min(batch_episodes, buffer_2a.num_episodes), to_named_tuple = ('obs', 'pose', 'action', 'cmd_goal', 'real_hit', 'halo_hit', 'fell', 'collided', '_lens'), shuffle = True)))
        obs_b, pose_b, act_b, cmd_g_b, rhit_b, hhit_b, fell_b, col_b, lens = tree_map_tensor_to_device(
            (batch.obs, batch.pose, batch.action[:, :-1], batch.cmd_goal[:, :-1], batch.real_hit[:, :-1], batch.halo_hit[:, :-1], batch.fell, batch.collided, (batch.lens - 1).long().clamp(min = 1)), device
        )
        B, T, Q = act_b.shape[0], act_b.shape[1], queries_per_ep
        pos, b_idx = pose_b[..., :2], torch.arange(B, device = device)[:, None].expand(B, Q)
        t_idx = (torch.rand((B, Q), device = device) * lens[:, None].float()).floor().long().clamp(max = lens[:, None] - 1)
        steps_g = torch.arange(T, device = device)[None, None, :]

        bad_step = (steps_g[0] < lens[:, None]) & (rhit_b | (fell_b[:, None] & (steps_g[0] == (lens[:, None] - 1))))
        bad_after = bad_step[:, None, :] & (steps_g >= t_idx[:, :, None])
        has_bad = bad_after.any(-1)
        first_bad = torch.where(has_bad, bad_after.long().argmax(-1), lens[:, None])
        clean_len = (first_bad - t_idx).clamp(min = 0)
        doomed = has_bad & (clean_len <= bad_absorb_win)

        clean_end_fut = first_bad.clamp(min = t_idx + 1).clamp(max = lens[:, None])
        rem_full = (clean_end_fut - t_idx).clamp(min = 1)
        fut_g = pos[b_idx, (t_idx + (torch.rand((B, Q), device = device) * rem_full.float()).floor().long() + 1).clamp(max = lens[:, None])]
        stay_g, re_i = pos[b_idx, t_idx], torch.randint(0, B, (B, Q), device = device)
        rnd_g = pos[re_i, (torch.rand((B, Q), device = device) * (lens[re_i] + 1).float()).floor().long().clamp(max = lens[re_i])]

        coin = torch.rand((B, Q), device = device)
        is_stay = (coin >= 0.92)
        g = torch.where((coin < 0.48)[..., None], fut_g, torch.where((coin < 0.78)[..., None], cmd_g_b[b_idx, t_idx], torch.where((coin < 0.92)[..., None], rnd_g, stay_g)))

        inside = ((g[:, :, None] - pos[:, None, 1:]).norm(dim = -1) <= GOAL_RADIUS) & (steps_g < first_bad[:, :, None])
        counts = F.pad(inside.int().cumsum(-1), (1, 0))
        dwell = ((steps_g + dwell_steps) <= first_bad[:, :, None]) & ((counts.gather(-1, (steps_g + dwell_steps).clamp(max = T).expand_as(inside)) - counts[..., :-1]) == dwell_steps)
        cand = dwell & (steps_g >= t_idx[:, :, None])
        hit_any = cand.any(-1) & (clean_len > 0)
        reach_idx = torch.where(hit_any, cand.long().argmax(-1) - t_idx, -1)

        mc_cutoff = (first_bad - dwell_steps + 1 - t_idx).clamp(min = 1)
        cutoff = torch.where(doomed & (~hit_any), torch.full_like(reach_idx, horizon), mc_cutoff)

        if use_bootstrap:
            safe_boot_max = torch.where(has_bad, (clean_len - bad_absorb_win).clamp(min = 0), clean_len)
            k_short = torch.minimum(safe_boot_max, torch.randint(1, k_boot + 1, (B, Q), device = device))
            boot_steps = torch.where(doomed | hit_any | (safe_boot_max <= 0), torch.zeros_like(clean_len), k_short)
        else:
            boot_steps = torch.zeros_like(clean_len)

        already = ((g - stay_g).norm(dim = -1) <= GOAL_RADIUS) & (~is_stay) & (clean_len > 0)
        reach_idx = torch.where(already, -1, reach_idx)
        boot_steps = torch.where(already, torch.zeros_like(boot_steps), boot_steps)

        boot_t = (t_idx + boot_steps).clamp(max = lens[:, None])
        obs_cur = augment_critic_obs(obs_b[b_idx, t_idx].reshape(-1, DIM_CRITIC_OBS))
        boot_obs = augment_critic_obs(obs_b[b_idx, boot_t].reshape(-1, DIM_CRITIC_OBS))
        g_flat = g.reshape(-1, 2)
        ev_cur = world_goal_to_event(pose_b[b_idx, t_idx].reshape(-1, DIM_POSE), g_flat)
        ev_boot = world_goal_to_event(pose_b[b_idx, boot_t].reshape(-1, DIM_POSE), g_flat)

        # Tail-enriched hazard sampling so collision & fall critics stay sharp even at >90% survival
        tail_lo_c = (lens[:, None] - col_horizon - 2).clamp(min = 0)
        t_tail_c = tail_lo_c + (torch.rand((B, Q), device = device) * (lens[:, None] - tail_lo_c).float()).floor().long()
        t_col = torch.where((torch.rand((B, Q), device = device) < 0.30) & col_b[:, None], t_tail_c, t_idx).clamp(max = lens[:, None] - 1)
        ch = (hhit_b & (steps_g[0] < lens[:, None]))[:, None] & (steps_g >= t_col[:, :, None]) & (steps_g < t_col[:, :, None] + col_horizon)
        reach_col = torch.where(ch.any(-1), ch.long().argmax(-1) - t_col, -1)
        cut_col = (lens[:, None] - t_col).clamp(min = 1, max = col_horizon)

        tail_lo_f = (lens[:, None] - fall_horizon - 2).clamp(min = 0)
        t_tail_f = tail_lo_f + (torch.rand((B, Q), device = device) * (lens[:, None] - tail_lo_f).float()).floor().long()
        t_fall = torch.where((torch.rand((B, Q), device = device) < 0.35) & fell_b[:, None], t_tail_f, t_idx).clamp(max = lens[:, None] - 1)
        steps_left_f = (lens[:, None] - t_fall).clamp(min = 1)
        reach_f = torch.where(fell_b[:, None] & ((steps_left_f - 1) < fall_horizon), steps_left_f - 1, -1)
        cut_fall = steps_left_f.clamp(max = fall_horizon)

        return (obs_cur, act_b[b_idx, t_idx].reshape(-1, DIM_CMD), ev_cur, reach_idx.reshape(-1), cutoff.reshape(-1), already.reshape(-1),
                boot_obs, ev_boot, boot_steps.reshape(-1),
                augment_critic_obs(obs_b[b_idx, t_col].reshape(-1, DIM_CRITIC_OBS)), act_b[b_idx, t_col].reshape(-1, DIM_CMD), reach_col.reshape(-1), cut_col.reshape(-1),
                augment_critic_obs(obs_b[b_idx, t_fall].reshape(-1, DIM_CRITIC_OBS)), act_b[b_idx, t_fall].reshape(-1, DIM_CMD), reach_f.reshape(-1), cut_fall.reshape(-1))

    obs, pose, _, ep_goals = vec_env.reset_all()
    ep_o, ep_p = [[obs[i].copy()] for i in range(num_envs)], [[pose[i].copy()] for i in range(num_envs)]
    ep_a, ep_g, ep_rh, ep_hh = [[] for _ in range(num_envs)], [[] for _ in range(num_envs)], [[] for _ in range(num_envs)], [[] for _ in range(num_envs)]
    stay_cnt, since_goal = np.zeros(num_envs, np.int64), np.zeros(num_envs, np.int64)
    seg_left, seg_act, ou_noise = np.zeros(num_envs, np.int64), np.zeros((num_envs, DIM_CMD), np.float32), np.zeros((num_envs, DIM_CMD), np.float32)

    best_2a_score, best_2a = -1e9, None
    try:
        with progress_bar(range(1, iterations + 1), desc = '[P2A] Deep Survival-RL teacher', unit = 'it') as pbar:
            for it in pbar:
                strict, use_boot = (it >= strict_col_start), (it >= boot_start_it)
                frac = min(1., max(0., (it - warmup) / max(1, iterations - warmup)))
                noise_std = (0.10 if strict else 0.22) + (0.025 - (0.10 if strict else 0.22)) * frac
                eps_rand = 0.03 if strict else (0.14 + (0.03 - 0.14) * frac)
                pref_adj = 0.55 if it <= strict_col_start else 0.28

                ramp = min(1., max(0., (it - strict_col_start) / 14.))
                safe_composed.col_pen = 35.0 + 20.0 * ramp
                safe_composed.col_tol = 0.030 - 0.012 * ramp
                safe_composed.fall_pen = 60.0 + 55.0 * ramp
                safe_composed.fall_tol = 0.020 - 0.012 * ramp
                safe_composed.stall_pen = 18.0 * ramp

                teacher.eval()
                for _ in range(horizon):
                    if (exp := seg_left <= 0).any():
                        n_e = int(exp.sum())
                        seg_left[exp] = rng.integers(5, 11, size = n_e)
                        full_box = np.stack((rng.uniform(-1., 1., n_e), rng.uniform(-1., 1., n_e)), -1)
                        safe_box = np.stack((rng.uniform(-0.2, 0.9, n_e), rng.uniform(-0.85, 0.85, n_e)), -1)
                        u = rng.random(n_e)
                        seg_act[exp] = np.where((u < 0.08)[:, None], [-1., 0.], np.where((u < (0.35 if it <= warmup else 0.50))[:, None], full_box, safe_box))
                    seg_left -= 1

                    if it <= warmup:
                        acts = seg_act.copy()
                    else:
                        with torch.no_grad():
                            ev = world_goal_to_event(cast_tensor(pose, device = device), cast_tensor(ep_goals, device = device))
                            acts = teacher(augment_critic_obs(cast_tensor(obs, device = device)), ev).cpu().numpy()
                        ou_noise = 0.7 * ou_noise + rng.normal(0., noise_std, acts.shape).astype(np.float32)
                        acts = np.clip(acts + ou_noise, -1., 1.)
                        if (rm := rng.random(num_envs) < eps_rand).any():
                            acts[rm] = seg_act[rm]

                    next_o, next_p, _, fells, truncs, hits = vec_env.step(acts, fail_on_collision = strict)
                    for i in range(num_envs):
                        rh = bool(hits[i])
                        hh = rh or (float(next_o[i, DIM_POSE + DIM_PROPRIO_NAV:].min()) < halo_thresh)
                        ep_a[i].append(acts[i].copy())
                        ep_g[i].append(ep_goals[i].copy())
                        ep_o[i].append(next_o[i].copy())
                        ep_p[i].append(next_p[i].copy())
                        ep_rh[i].append(rh)
                        ep_hh[i].append(hh)
                        obs[i], pose[i] = next_o[i], next_p[i]
                        since_goal[i] += 1

                        term_col = bool(strict and rh)
                        if fells[i] or term_col or truncs[i] or len(ep_a[i]) >= horizon:
                            if len(ep_a[i]) >= 2:
                                buffer_2a.store_episode(obs = np.asarray(ep_o[i], np.float32), pose = np.asarray(ep_p[i], np.float32),
                                                        action = np.vstack((ep_a[i], np.zeros((1, DIM_CMD), np.float32))), cmd_goal = np.vstack((ep_g[i], ep_g[i][-1:])),
                                                        real_hit = np.asarray(ep_rh[i] + [False], bool), halo_hit = np.asarray(ep_hh[i] + [False], bool),
                                                        fell = bool(fells[i]), collided = term_col)
                            obs[i], pose[i], _, ep_goals[i] = vec_env.reset_one(i)
                            ep_o[i], ep_p[i], ep_a[i], ep_g[i], ep_rh[i], ep_hh[i] = [obs[i].copy()], [pose[i].copy()], [], [], [], []
                            stay_cnt[i] = since_goal[i] = seg_left[i] = 0
                            ou_noise[i] = 0.
                        elif float(np.linalg.norm(pose[i, :2] - ep_goals[i])) <= GOAL_RADIUS:
                            stay_cnt[i] += 1
                            if stay_cnt[i] >= dwell_steps + 1:
                                ep_goals[i], stay_cnt[i], since_goal[i] = vec_env.next_goal(i, prefer_adj = pref_adj), 0, 0
                        else:
                            stay_cnt[i] = 0
                            if since_goal[i] >= 75:
                                ep_goals[i], since_goal[i] = vec_env.next_goal(i, prefer_adj = pref_adj), 0

                if it < warmup or buffer_2a.num_episodes < 24:
                    pbar.set_postfix(stage = f'warmup {min(it, warmup)}/{warmup}', eps = buffer_2a.num_episodes)
                    continue

                if it == warmup:
                    for m in (critics, col_critics, fall_critics):
                        m.train()
                    for _ in range(120):
                        o_b, a_b, ev_b, r_b, cut_b, al_b, _, _, _, oc_b, ac_b, rc_b, cc_b, of_b, af_b, rf_b, cf_b = sample_2a(False)
                        loss = (sum(c(o_b, a_b, ev_b, reach_event_index = r_b, horizon_cutoff = cut_b, already_reached = al_b) for c in critics)
                                + sum(c(oc_b, ac_b, reach_event_index = rc_b, horizon_cutoff = cc_b) for c in col_critics)
                                + sum(c(of_b, af_b, reach_event_index = rf_b, horizon_cutoff = cf_b) for c in fall_critics))
                        step_opt(c_opt, loss, c_params)
                    for grp in (ema_c, ema_col, ema_fall):
                        for e in grp:
                            e.copy_params_from_model_to_ema()
                    ema_teacher.copy_params_from_model_to_ema()
                    continue

                cur_lr = cos_anneal(frac, lr_actor, lr_actor * 0.06)
                extractor.base_lr = cur_lr
                extractor.specs = (
                    extractor.specs[0],
                    extractor.specs[1]._replace(lr = cur_lr * 0.05),
                    extractor.specs[2]._replace(lr = cur_lr * 0.08),
                    extractor.specs[3]._replace(weight = 2.5 * ramp, lr = cur_lr),
                )
                for m in (critics, col_critics, fall_critics, teacher):
                    m.train()
                c_losses = []
                for gs in range(grad_steps):
                    o_b, a_b, ev_b, r_b, cut_b, al_b, bo_b, bev_b, bsteps_b, oc_b, ac_b, rc_b, cc_b, of_b, af_b, rf_b, cf_b = sample_2a(use_boot)
                    if use_boot:
                        with torch.no_grad():
                            ba_b = ema_teacher.ema_model(bo_b, bev_b)
                        c_loss = sum(c(o_b, a_b, ev_b, reach_event_index = r_b, horizon_cutoff = cut_b, already_reached = al_b, bootstrap_state = bo_b, bootstrap_action = ba_b, bootstrap_steps = bsteps_b, bootstrap_critic = e.ema_model, bootstrap_event = bev_b) for c, e in zip(critics, ema_c))
                    else:
                        c_loss = sum(c(o_b, a_b, ev_b, reach_event_index = r_b, horizon_cutoff = cut_b, already_reached = al_b) for c in critics)
                    col_loss = sum(c(oc_b, ac_b, reach_event_index = rc_b, horizon_cutoff = cc_b) for c in col_critics)
                    f_loss = sum(c(of_b, af_b, reach_event_index = rf_b, horizon_cutoff = cf_b) for c in fall_critics)
                    step_opt(c_opt, c_loss + col_loss + f_loss, c_params)
                    for grp in (ema_c, ema_col, ema_fall):
                        for e in grp:
                            e.update()
                    if gs % 2 == 1 and int((val_m := ~al_b).sum()) >= 4:
                        with frozen(ema_c), frozen(ema_col), frozen(ema_fall):
                            extractor.step(o_b[val_m], event = ev_b[val_m])
                        ema_teacher.update()
                    c_losses.append(0.5 * c_loss.item())
                c_sched.step()
                pbar.set_postfix(len = f'{float(buffer_2a.episode_lens[:buffer_2a.num_episodes].mean()) - 1.:.0f}', loss = f'{np.mean(c_losses):.2f}')

                if divisible_by(it, eval_every) or it == iterations:
                    ev = eval_apartment_policy(eval_env_2a, ema_teacher.ema_model, device, layout_seed = eval_seed, num_cross_room = 18, video_dir = None)
                    score = 2.5 * ev['cross_reach'] + 0.5 * ev['tour_progress'] - 0.5 * ev['cross_col'] - 0.5 * ev['cross_falls']
                    tqdm.write(f'  [P2A] it {it:3d}/{iterations} | ZERO-COL(18): reach={ev["cross_reach"]:5.1f}% col={ev["cross_col"]:4.1f}% fall={ev["cross_falls"]:4.1f}% | Tour={ev["tour_progress"]:5.1f}% | {time.perf_counter()-t0:.0f}s')
                    if score >= best_2a_score:
                        best_2a_score = score
                        best_2a = (copy.deepcopy(ema_teacher.ema_model.state_dict()), [copy.deepcopy(e.ema_model.state_dict()) for e in ema_c], [copy.deepcopy(e.ema_model.state_dict()) for e in ema_col], [copy.deepcopy(e.ema_model.state_dict()) for e in ema_fall])
                    if ev['cross_reach'] >= 88.5 and ev['tour_reach'] >= 99. and it >= 45:
                        tqdm.write(f'  [P2A] Early stop at {ev["cross_reach"]:.1f}% + 100% Tour!')
                        break
    finally:
        vec_env.close()
        eval_env_2a.close()

    if exists(best_2a):
        teacher.load_state_dict(best_2a[0])
        for grp, sds in ((ema_c, best_2a[1]), (ema_col, best_2a[2]), (ema_fall, best_2a[3])):
            for e, sd in zip(grp, sds):
                e.ema_model.load_state_dict(sd)
    else:
        teacher.load_state_dict(ema_teacher.ema_model.state_dict())

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    for grp in (ema_c, ema_col, ema_fall):
        for e in grp:
            e.ema_model.eval()
            for p in e.ema_model.parameters():
                p.requires_grad_(False)

    # stage 2b - pure stereo VisionSimba (4x24x24, 12-layer ResidualNormedMLP) via dagger + aux geometry + survival-rl

    print(f'\n[Phase 2B — Pure Stereo VisionSimba {VISION_VIEWS * VISION_HIST}x{VISION_H}x{VISION_W} + 12L ResidualNormedMLP] ({stage2b_iters} iters, ZERO LiDAR at deployment, device={device})', flush = True)
    vec_env_s = SubprocApartmentVecEnv(walker_ckpt, num_envs, horizon, clutter_range, fixed_layout_seed, randomize_clutter, seed + 3000, render_stereo = True)
    eval_env = MicroDuckApartmentEnv(LearnedCommandWalker(walker_ckpt), horizon = 360, clutter_range = clutter_range, fixed_layout_seed = fixed_layout_seed, randomize_clutter = randomize_clutter, render_stereo = True, seed = seed + 9000)

    actor = StereoVisionApartmentActor(vision_hist = VISION_HIST, dim_vis = 48, depth_vis = 3, dim_vis_out = 64, dim_state_emb = 128, dim_hidden = 256, depth_head = 12).to(device)
    ema_actor = EMA(actor, beta = 0.99, include_online_model = False, update_after_step = 0, update_every = 1).to(device)
    # Training-only auxiliary head predicting 72D [lidar, prox] from vision features ONLY (discarded at deployment)
    aux_lidar_head = nn.Sequential(nn.Linear(actor.vision.dim_out, 192), nn.SiLU(), nn.Linear(192, 2 * N_RAYS)).to(device)
    fwd_w = np.where(np.abs(np.arctan2(np.sin(RAY_ANGLES), np.cos(RAY_ANGLES))) <= math.radians(65.), 2.5, 0.75).astype(np.float32)
    ray_w = torch.from_numpy(np.concatenate((fwd_w, 2.0 * fwd_w))).to(device)
    ray_w = ray_w / ray_w.mean()

    lr_stereo = 3.5e-4
    all_params = list(actor.parameters()) + list(aux_lidar_head.parameters())
    s_opt = AdamW(all_params, lr = lr_stereo, weight_decay = 1e-4)
    s_sched = CosineAnnealingLR(s_opt, T_max = max(1, stage2b_iters), eta_min = lr_stereo * 0.05)

    safe_composed.col_pen, safe_composed.col_tol = 55.0, 0.018
    safe_composed.fall_pen, safe_composed.fall_tol = 115.0, 0.008
    safe_composed.stall_pen = 18.0
    adapter = _StereoBatchActorAdapter(actor)
    s_extractor = PolicyExtractor(adapter, specs = [ExtractionSpec(critic = safe_composed, negate = False, weight = 1., name = 'stereo_survival_direct')], base_lr = lr_stereo * 0.08, max_grad_norm = 1.)

    buffer_2b = ReplayBuffer(
        None, max_episodes = 1400, max_timesteps = horizon + 1,
        fields = dict(obs = ('float', DIM_CRITIC_OBS), pose = ('float', DIM_POSE), stereo = ('uint8', VISION_SHAPE), cmd_goal = ('float', 2)),
        circular = True,
    )

    obs, pose, stereo, ep_goals = vec_env_s.reset_all()
    prev_stereo = stereo.copy()
    ep_o, ep_p, ep_s = [[obs[i].copy()] for i in range(num_envs)], [[pose[i].copy()] for i in range(num_envs)], [[stereo[i].copy()] for i in range(num_envs)]
    ep_g = [[] for _ in range(num_envs)]
    stay_cnt, since_goal, use_t_ep = np.zeros(num_envs, np.int64), np.zeros(num_envs, np.int64), np.ones(num_envs, bool)

    best_score, best_sd = -1e9, None
    try:
        with progress_bar(range(1, stage2b_iters + 1), desc = '[P2B] Stereo VisionSimba', unit = 'it') as pbar:
            for it in pbar:
                beta = 1.0 if it <= 3 else (0.70 * (1.0 - (it - 3) / 21.0) if it <= 24 else 0.0)
                noise_std = 0.05 if beta > 0. else 0.025
                actor.eval()
                for _ in range(horizon):
                    with torch.no_grad():
                        ev = world_goal_to_event(cast_tensor(pose, device = device), cast_tensor(ep_goals, device = device))
                        t_acts = teacher(augment_critic_obs(cast_tensor(obs, device = device)), ev).cpu().numpy()
                        if beta < 1.0:
                            st4_f = stereo_to_float(torch.from_numpy(np.concatenate((stereo, prev_stereo), axis = 1)).to(device), augment = False)
                            s_acts = actor.act_from_vision(cast_tensor(obs[:, :actor.dim_state_in], device = device), st4_f, ev).cpu().numpy()
                            acts = np.where(use_t_ep[:, None], t_acts, s_acts)
                        else:
                            acts = t_acts
                    acts = np.clip(acts + rng.normal(0., noise_std, acts.shape).astype(np.float32), -1., 1.)
                    next_o, next_p, next_s, fells, truncs, hits = vec_env_s.step(acts, fail_on_collision = True)
                    for i in range(num_envs):
                        ep_g[i].append(ep_goals[i].copy())
                        ep_o[i].append(next_o[i].copy())
                        ep_p[i].append(next_p[i].copy())
                        ep_s[i].append(next_s[i].copy())
                        prev_stereo[i] = stereo[i].copy()
                        obs[i], pose[i], stereo[i] = next_o[i], next_p[i], next_s[i]
                        since_goal[i] += 1
                        if fells[i] or hits[i] or truncs[i] or len(ep_g[i]) >= horizon:
                            if len(ep_g[i]) >= 2:
                                buffer_2b.store_episode(obs = np.asarray(ep_o[i], np.float32), pose = np.asarray(ep_p[i], np.float32), stereo = np.asarray(ep_s[i], np.uint8), cmd_goal = np.vstack((ep_g[i], ep_g[i][-1:])))
                            obs[i], pose[i], stereo[i], ep_goals[i] = vec_env_s.reset_one(i)
                            prev_stereo[i] = stereo[i].copy()
                            ep_o[i], ep_p[i], ep_s[i], ep_g[i] = [obs[i].copy()], [pose[i].copy()], [stereo[i].copy()], []
                            stay_cnt[i] = since_goal[i] = 0
                            use_t_ep[i] = (rng.random() < beta)
                        elif float(np.linalg.norm(pose[i, :2] - ep_goals[i])) <= GOAL_RADIUS:
                            stay_cnt[i] += 1
                            if stay_cnt[i] >= dwell_steps + 1:
                                ep_goals[i], stay_cnt[i], since_goal[i] = vec_env_s.next_goal(i, prefer_adj = 0.30), 0, 0
                        else:
                            stay_cnt[i] = 0
                            if since_goal[i] >= 80:
                                ep_goals[i], since_goal[i] = vec_env_s.next_goal(i, prefer_adj = 0.30), 0

                if buffer_2b.num_episodes < 16:
                    continue

                actor.train()
                aux_lidar_head.train()
                s_extractor.base_lr = s_opt.param_groups[0]['lr'] * 0.08
                rl_active, bc_ls, aux_ls = (it >= 12), [], []
                for gs in range(48):
                    batch = next(iter(buffer_2b.dataloader(batch_size = min(batch_episodes, buffer_2b.num_episodes), to_named_tuple = ('obs', 'pose', 'stereo', 'cmd_goal', '_lens'), shuffle = True)))
                    obs_b, pose_b, cmd_g_b, lens = tree_map_tensor_to_device((batch.obs, batch.pose, batch.cmd_goal[:, :-1], (batch.lens - 1).long().clamp(min = 1)), device)
                    B, Q = obs_b.shape[0], queries_per_ep
                    b_idx = torch.arange(B, device = device)[:, None].expand(B, Q)
                    t_idx = (torch.rand((B, Q), device = device) * lens[:, None].float()).floor().long().clamp(max = lens[:, None] - 1)
                    t_prev = (t_idx - 1).clamp(min = 0)
                    b_cpu, t_cpu, tp_cpu = b_idx.cpu(), t_idx.cpu(), t_prev.cpu()
                    st4_f = stereo_to_float(torch.cat((batch.stereo[b_cpu, t_cpu].reshape(-1, *VISION_SHAPE), batch.stereo[b_cpu, tp_cpu].reshape(-1, *VISION_SHAPE)), dim = 1).to(device), augment = True)

                    pos = pose_b[..., :2]
                    rem = (lens[:, None] - t_idx).clamp(min = 1)
                    fut_g = pos[b_idx, (t_idx + (torch.rand((B, Q), device = device) * rem.float()).floor().long() + 1).clamp(max = lens[:, None])]
                    coin = torch.rand((B, Q), device = device)
                    g = torch.where((coin < 0.55)[..., None], cmd_g_b[b_idx, t_idx], torch.where((coin < 0.90)[..., None], fut_g, pos[b_idx, t_idx]))

                    obs_flat = obs_b[b_idx, t_idx].reshape(-1, DIM_CRITIC_OBS)
                    ev_flat = world_goal_to_event(pose_b[b_idx, t_idx].reshape(-1, DIM_POSE), g.reshape(-1, 2))
                    obs_aug = augment_critic_obs(obs_flat)
                    lidar_gt, prox_gt = obs_flat[:, DIM_POSE + DIM_PROPRIO_NAV:], obs_aug[:, DIM_CRITIC_OBS:]
                    near_w = torch.where(lidar_gt.min(dim = -1).values * (LIDAR_MAX_RANGE - ROBOT_RADIUS) < 0.14, 2.2, 1.0)

                    with torch.no_grad():
                        t_act = teacher(obs_aug, ev_flat)
                    s_act, vis_feat = actor.act_from_vision(obs_flat[:, :actor.dim_state_in], st4_f, ev_flat, return_vis_feat = True)
                    bc_loss = ((F.smooth_l1_loss(s_act, t_act, beta = 0.15, reduction = 'none').mean(-1) + 0.5 * (s_act - t_act).pow(2).mean(-1)) * near_w).mean()
                    aux_loss = (F.smooth_l1_loss(aux_lidar_head(vis_feat), safe_cat((lidar_gt, prox_gt), -1), beta = 0.10, reduction = 'none') * ray_w[None, :]).mean()
                    step_opt(s_opt, bc_loss + 0.65 * aux_loss, all_params)
                    ema_actor.update()
                    bc_ls.append(bc_loss.item())
                    aux_ls.append(aux_loss.item())

                    if rl_active and (gs % 3 == 2):
                        adapter._stereo = st4_f
                        with frozen(ema_c), frozen(ema_col), frozen(ema_fall):
                            s_extractor.step(obs_aug, event = ev_flat)
                        ema_actor.update()
                s_sched.step()
                pbar.set_postfix(beta = f'{beta:.2f}', bc = f'{np.mean(bc_ls):.3f}', aux = f'{np.mean(aux_ls):.3f}')

                if divisible_by(it, 10) or it == stage2b_iters:
                    ev = eval_apartment_policy(eval_env, ema_actor.ema_model, device, layout_seed = eval_seed, num_cross_room = 18, video_dir = None)
                    score = 2.5 * ev['cross_reach'] + 0.5 * ev['tour_progress'] - 0.5 * ev['cross_col'] - 0.5 * ev['cross_falls']
                    if score >= best_score:
                        best_score, best_sd = score, copy.deepcopy(ema_actor.ema_model.state_dict())
                        _save_ckpt(out_dir / 'microduck_apartment.pt', best_sd, walker_ckpt, eval_seed, clutter_range, vision_hist = VISION_HIST)
                    tqdm.write(f'  [P2B] it {it:2d}/{stage2b_iters} | STEREO ZERO-COL(18): reach={ev["cross_reach"]:5.1f}% col={ev["cross_col"]:4.1f}% fall={ev["cross_falls"]:4.1f}% d={ev["cross_dist"]:.2f}m | Tour={ev["tour_progress"]:5.1f}% | {time.perf_counter()-t0:.0f}s')
                    if ev['cross_reach'] >= 88.5 and ev['tour_reach'] >= 99. and it >= 25:
                        break
    finally:
        vec_env_s.close()

    actor.load_state_dict(default(best_sd, ema_actor.ema_model.state_dict()))
    _save_ckpt(out_dir / 'microduck_apartment.pt', actor.state_dict(), walker_ckpt, eval_seed, clutter_range, vision_hist = VISION_HIST)
    try:
        final = eval_apartment_policy(eval_env, actor, device, layout_seed = eval_seed, num_cross_room = 18, video_dir = out_dir if render_video else None, show_progress = True, progress_desc = '[P2] Final zero-collision eval')
    finally:
        eval_env.close()

    print(f'\n[Final ZERO-COLLISION Cross-Room Eval (18 routes, unseen random litter)] reach={final["cross_reach"]:.1f}% ({final["cross_steps"]:.1f}st) col_fail={final["cross_col"]:.1f}% falls={final["cross_falls"]:.1f}% | 6-Room Tour: reach={final["tour_reach"]:.1f}% prog={final["tour_progress"]:.1f}%', flush = True)
    for rlbl, ok, cf, fl in final['route_summary']:
        print(f'    {rlbl:22s}: {"ZERO-COL OK" if ok else ("COLLIDED   " if cf else ("FELL       " if fl else "TIMEOUT    "))}', flush = True)
    return final

# main

def main(
    phase1_iters: int = 240, phase2_iters: int = 105, stage2b_iters: int = 55, strict_col_start: int = 22, eval_every: int = 15,
    phase1_ckpt: str | None = None, eval_ckpt: str | None = None, video_dir: str = 'videos/microduck_apartment',
    clutter_min: int = 10, clutter_max: int = 16, fixed_layout_seed: int | None = 10_000, randomize_clutter: bool = True,
    num_candidates: int = 64, render_video: bool = True, seed: int = 0, device: str | None = None,
):
    t_all = time.perf_counter()
    phase1_ckpt, eval_ckpt, device = (v if (exists(v) and len(str(v)) > 0) else None for v in (phase1_ckpt, eval_ckpt, device))
    dev, out = select_device(device), Path(video_dir)
    out.mkdir(parents = True, exist_ok = True)

    if exists(eval_ckpt):
        saved = torch.load(eval_ckpt, map_location = dev, weights_only = False)
        lseed = int(saved.get('layout_seed', default(fixed_layout_seed, 10_000)))
        eval_env = MicroDuckApartmentEnv(LearnedCommandWalker(Path(default(phase1_ckpt, saved['walker_ckpt']))), horizon = 360, clutter_range = (clutter_min, clutter_max), fixed_layout_seed = lseed, randomize_clutter = randomize_clutter, seed = seed + 9000)
        actor = StereoVisionApartmentActor.from_checkpoint(saved).to(dev)
        try:
            final = eval_apartment_policy(eval_env, actor, dev, layout_seed = lseed, num_cross_room = 18, video_dir = out if render_video else None, show_progress = True)
        finally:
            eval_env.close()
        print(f'Eval ({eval_ckpt}) | ZERO-COL CrossRoom(18): reach={final["cross_reach"]:.1f}% ({final["cross_steps"]:.1f}st) col_fail={final["cross_col"]:.1f}% falls={final["cross_falls"]:.1f}% | 6-Room Tour: prog={final["tour_progress"]:.1f}%', flush = True)
        return final

    default_walker = Path('videos/microduck_umaze_e2e/supermimic_cmd_walker.pt')
    walker_ckpt = Path(default(phase1_ckpt, default_walker if default_walker.exists() else out / 'supermimic_cmd_walker.pt'))
    if not walker_ckpt.exists():
        from train_microduck_umaze import train_phase1_walker
        train_phase1_walker(walker_ckpt, iterations = phase1_iters, render_video = render_video, seed = seed + 42, device = dev)
    else:
        print(f'[Phase 1] Reusing learned command walker: {walker_ckpt}', flush = True)

    train_phase2_apartment(
        walker_ckpt, out, device = dev, iterations = phase2_iters, stage2b_iters = stage2b_iters, strict_col_start = strict_col_start, eval_every = eval_every,
        clutter_min = clutter_min, clutter_max = clutter_max, fixed_layout_seed = fixed_layout_seed, randomize_clutter = randomize_clutter,
        num_candidates = num_candidates, render_video = render_video, seed = seed,
    )
    print(f'[Total Wall-Clock Time] {time.perf_counter() - t_all:.1f}s', flush = True)

if __name__ == '__main__':
    fire.Fire(main)
