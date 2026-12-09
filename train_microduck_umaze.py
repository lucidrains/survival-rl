#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "einops>=0.8.2", "einx", "ema-pytorch>=0.8.3", "fire",
#     "imageio", "imageio-ffmpeg", "matplotlib", "mean-conc-beta",
#     "memmap-replay-buffer>=0.3.0", "mujoco>=3.2.0", "numpy",
#     "supermimic-pytorch>=0.2.0", "survival-rl", "torch>=2.5",
#     "torch-einops-utils>=0.2.10", "tqdm", "x-mlps-pytorch>=0.6.14",
# ]
# ///

"""
End-to-end MicroDuck 3D U-Maze waypoint navigation from scratch (zero CPG, zero control hacks):
  Phase 1 (supermimic): 50 Hz 14-DoF bipedal walker conditioned on continuous cmd = (vx, w).
  Phase 2 (survival_rl): goal-conditioned continuous (vx, w) navigator with reach/dwell +
      short-horizon fall-avoidance HazardCritics via PolicyExtractor.
"""

from __future__ import annotations

import copy, math, os, shutil, subprocess, tempfile, time, warnings
import multiprocessing as mp
import multiprocessing.connection as mp_conn
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
warnings.filterwarnings('ignore', message = r'.*torch\.jit\.script.*')

import einx, fire, mujoco
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import einsum, rearrange, reduce
from ema_pytorch import EMA
from tqdm import tqdm
from mean_conc_beta import Beta
from memmap_replay_buffer import ReplayBuffer, StreamReplayBuffer
from supermimic_pytorch import Critic, HistoryWindow, SuperMimic, WelfordNormalizer, WorldModel, WorldModelTrainer, action_smoothness_penalty
from torch_einops_utils import and_masks, cast_tensor, frozen, lens_to_mask, pad_right_at_dim, safe_cat, temp_eval, tree_map_tensor_to_device, uniform
from torch_einops_utils.shape import default, divisible_by, exists, size
from x_mlps_pytorch import MLP
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from survival_rl import ExtractionSpec, HazardCritic, PolicyExtractor, compute_first_dwell_time

# constants

CONTROL_HZ, N_SUBSTEPS = 50, 5
PHYSICS_DT = 1. / (CONTROL_HZ * N_SUBSTEPS)
ACTION_SCALE, KP_MULT, KV = 0.5, 3., 0.1
NUM_JOINTS, NUM_FEET, TRUNK_BODY = 14, 2, 1
DIM_PROPRIO, DIM_WM_STATE, DIM_CMD = 34, 46, 2
VX_MAX, W_MAX = 0.16, 0.85
FEET = ('left', 'right')
WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)
POSE_STDS = np.array([0.30, 0.05, 0.40, 0.40, 0.25, 0.35, 0.35, 0.35, 0.35, 0.30, 0.05, 0.40, 0.40, 0.25], dtype = np.float32)
LEG_MASK = np.array([True] * 5 + [False] * 4 + [True] * 5, dtype = bool)

UMAZE_LAYOUT = ((1, 1, 1, 1, 1), (1, 'S', 0, 0, 1), (1, 1, 1, 0, 1), (1, 'D', 0, 0, 1), (1, 1, 1, 1, 1))
CELL_SIZE, WALL_HEIGHT, GOAL_RADIUS = 0.54, 0.24, 0.17
LOW_STEPS_PER_HIGH, DIM_NAV_STATE, GOAL_DIM = 25, 9, 2

# helpers

def cos_anneal(frac: float, start: float, end: float) -> float:
    return end + (start - end) * 0.5 * (1. + math.cos(math.pi * min(1., max(0., frac))))

def progress_bar(iterable = None, *, desc: str, total: int | None = None, unit: str = 'it', leave: bool = True):
    term = shutil.get_terminal_size((100, 24))
    has_tty_size = term.columns > 0 and term.lines > 0
    return tqdm(iterable, desc = desc, total = total, unit = unit, leave = leave, dynamic_ncols = has_tty_size, ncols = None if has_tty_size else 100, nrows = None if has_tty_size else 24, mininterval = 0.25)

def select_device(device: str | None = None) -> torch.device:
    if exists(device):
        return torch.device(device)
    return torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

def step_opt(opt, loss: Tensor, params = None, max_norm: float | None = None, max_val: float | None = None):
    opt.zero_grad()
    loss.backward()
    if exists(params):
        params = list(params)
        if exists(max_norm):
            clip_grad_norm_(params, max_norm)
        if exists(max_val):
            clip_grad_value_(params, max_val)
    opt.step()

def microduck_dir() -> Path:
    rel, here = Path('microduck_rl/src/mjlab_microduck/robot/microduck'), Path(__file__).resolve().parent
    for root in (Path.home() / 'dl', here.parent, here):
        if (root / rel).exists():
            return root / rel
    target = here.parent / 'microduck_rl'
    print(f'[MicroDuck] Cloning microduck_rl assets into {target}...', flush = True)
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/pollen-robotics/microduck_rl', str(target)], check = True)
    return target / 'src/mjlab_microduck/robot/microduck'

def configure_actuators(model: mujoco.MjModel, dt: float = PHYSICS_DT, kp_mult: float = KP_MULT, kv: float = KV) -> mujoco.MjModel:
    model.opt.timestep = dt
    model.actuator_gainprm[:, 0] *= kp_mult
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    model.actuator_biasprm[:, 2] = -kv
    return model

def reset_sim(model: mujoco.MjModel, d: mujoco.MjData, home_qpos: np.ndarray, home_ctrl: np.ndarray, xy: np.ndarray | None = None, yaw: float | None = None):
    mujoco.mj_resetData(model, d)
    d.qpos[:], d.qvel[:], d.ctrl[:] = home_qpos, 0., home_ctrl
    if exists(xy):
        d.qpos[:2] = xy
    if exists(yaw):
        d.qpos[3:7] = [math.cos(0.5 * yaw), 0., 0., math.sin(0.5 * yaw)]
    mujoco.mj_forward(model, d)

def make_camera(distance: float, azimuth: float, elevation: float, lookat: list[float] | None = None) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, distance, azimuth, elevation
    if exists(lookat):
        cam.lookat[:] = lookat
    return cam

def trunk_kinematics(model: mujoco.MjModel, d: mujoco.MjData, home_qpos: np.ndarray, vel_buf: np.ndarray) -> dict:
    g = -np.einsum('ji,j->i', d.xmat[TRUNK_BODY].reshape(3, 3), WORLD_UP)
    mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, vel_buf, 1)
    ang_local = vel_buf[:3].copy()
    mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, vel_buf, 0)
    lin_w = vel_buf[3:6].copy()

    qw, qx, qy, qz = d.qpos[3:7]
    yaw = math.atan2(2. * (qw * qz + qx * qy), 1. - 2. * (qy * qy + qz * qz))
    cy, sy = math.cos(yaw), math.sin(yaw)
    rot2d = np.array([[cy, sy], [-sy, cy]], dtype = np.float64)
    lin_b = np.array([*np.einsum('ij,j->i', rot2d, lin_w[:2]), lin_w[2]])
    proprio = np.concatenate([g, ang_local, d.qpos[7:] - home_qpos[7:], d.qvel[6:]]).astype(np.float32)
    return dict(x = float(d.qpos[0]), y = float(d.qpos[1]), cy = cy, sy = sy, rot2d = rot2d, upright = float(-g[2]), trunk_h = float(d.xpos[TRUNK_BODY, 2]), ang_local = ang_local, lin_b = lin_b, proprio = proprio)

def layout_cells(cell_size: float = CELL_SIZE) -> dict[str, np.ndarray]:
    free = [[r * cell_size, c * cell_size] for r, row in enumerate(UMAZE_LAYOUT) for c, cell in enumerate(row) if cell != 1]
    start = [[r * cell_size, c * cell_size] for r, row in enumerate(UMAZE_LAYOUT) for c, cell in enumerate(row) if cell == 'S'][0]
    return dict(start = np.asarray(start, dtype = np.float32), free = np.asarray(free, dtype = np.float32))

def parse_waypoints(spec: str | tuple | list | None = None, cell_size: float = CELL_SIZE) -> np.ndarray:
    if exists(spec):
        if isinstance(spec, (tuple, list)):
            arr = np.asarray(spec, dtype = np.float32)
            return arr.reshape(-1, 2)
        return np.asarray([[float(v) for v in tok.split(',')] for tok in spec.split(';') if tok.strip()], dtype = np.float32)
    c = cell_size
    return np.array([[1*c, 2*c], [1*c, 3*c], [2*c, 3*c], [3*c, 3*c], [3*c, 2*c], [3*c, 1*c]], dtype = np.float32)

def scale_cmd(cmd: Tensor, vx_max: float = VX_MAX, w_max: float = W_MAX) -> Tensor:
    return einx.divide('... d, d -> ... d', cmd, cmd.new_tensor((vx_max, w_max)))

def action_to_cmd(action: np.ndarray, vx_max: float = VX_MAX, w_max: float = W_MAX) -> np.ndarray:
    return np.array([np.clip(0.5 * (float(action[0]) + 1.) * vx_max, 0., vx_max), np.clip(float(action[1]) * w_max, -w_max, w_max)], dtype = np.float32)

def sample_commands(
    n: int, device: torch.device, cmd_mix: float = 1.,
    vx_max: float = VX_MAX, w_max: float = W_MAX, p_stop: float = 0.15, p_straight: float = 0.25,
) -> Tensor:
    if cmd_mix < 0.05:
        return torch.stack((uniform((n,), 0.12, vx_max, device = device), uniform((n,), -0.12, 0.12, device = device)), dim = -1)
    w_lim, stop_p = max(0.12, w_max * cmd_mix), p_stop * cmd_mix
    u = uniform((n,), 0., 1., device = device)
    vx = torch.where(u < stop_p, 0., torch.where(u < stop_p + p_straight, uniform((n,), 0.10, vx_max, device = device), uniform((n,), 0., vx_max, device = device)))
    w = torch.where(u < stop_p, 0., torch.where(u < stop_p + p_straight, uniform((n,), -0.12, 0.12, device = device), uniform((n,), -w_lim, w_lim, device = device)))
    return torch.stack((vx, w), dim = -1)

def save_media(frames: list, video_path: Path, *, fps: int = 25, gif_stride: int = 3, gif_fps: int = 8):
    if not frames:
        return
    video_path.parent.mkdir(parents = True, exist_ok = True)
    imageio.mimsave(str(video_path), frames, fps = fps, codec = 'libx264', quality = 8, macro_block_size = 1)
    imageio.mimsave(str(video_path.with_suffix('.gif')), frames[::gif_stride], fps = gif_fps, loop = 0)

def save_filmstrip(frames: list, out_path: Path, *, rows: int = 2, cols: int = 3, title_fn, extra_ax_fn = None):
    n_slots = rows * cols - int(exists(extra_ax_fn))
    fig, axes = plt.subplots(rows, cols, figsize = (4. * cols, 3.6 * rows), dpi = 120)
    for ax, idx in zip(axes.flat[:n_slots], np.linspace(0, len(frames) - 1, min(n_slots, len(frames)), dtype = int)):
        ax.imshow(frames[int(idx)])
        ax.set_title(title_fn(int(idx)), fontsize = 9)
        ax.axis('off')
    if exists(extra_ax_fn):
        extra_ax_fn(axes.flat[-1])
    plt.tight_layout()
    plt.savefig(str(out_path), bbox_inches = 'tight')
    plt.close()

# phase 1 - command-conditioned microduck walker (supermimic)

def build_open_floor_model() -> mujoco.MjModel:
    return configure_actuators(mujoco.MjModel.from_xml_path(str(microduck_dir() / 'scene_walk.xml')))

class MicroDuckOpenEnvs:
    def __init__(self, model: mujoco.MjModel, num_envs: int = 16, horizon: int = 400, seed: int = 0):
        self.model, self.num_envs, self.horizon = model, num_envs, horizon
        stand = model.key('STAND')
        self.home_qpos, self.home_ctrl = stand.qpos.copy(), stand.ctrl.copy()
        self.foot_geoms = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_foot_collision') for s in FEET], dtype = np.int64)
        self.foot_sizes, self.foot_bodies = model.geom_size[self.foot_geoms].copy(), np.array([model.geom_bodyid[g] for g in self.foot_geoms], dtype = np.int64)
        self.non_foot_bodies = np.array([i for i in range(model.nbody) if i != 0 and i not in self.foot_bodies], dtype = np.int64)
        self.datas, self.rngs = [mujoco.MjData(model) for _ in range(num_envs)], [np.random.default_rng(seed + i) for i in range(num_envs)]
        self.steps = np.zeros(num_envs, dtype = np.int64)
        self.states, self.contacts, self._vel_buf = np.zeros((num_envs, DIM_WM_STATE), dtype = np.float32), np.zeros((num_envs, NUM_FEET), dtype = np.float32), np.zeros(6, dtype = np.float64)
        self.reset_all()

    def _foot_contacts(self, d: mujoco.MjData) -> np.ndarray:
        if d.ncon == 0:
            return np.zeros(NUM_FEET, dtype = np.float32)
        geoms = np.fromiter((g for ci in range(d.ncon) for g in (d.contact[ci].geom1, d.contact[ci].geom2)), dtype = np.int64, count = 2 * d.ncon)
        return np.isin(self.foot_geoms, geoms).astype(np.float32)

    def _extract_state(self, d: mujoco.MjData) -> tuple[np.ndarray, float, float, float]:
        k = trunk_kinematics(self.model, d, self.home_qpos, self._vel_buf)
        rz = d.geom_xmat[self.foot_geoms, 6:9]
        foot_min_z = d.geom_xpos[self.foot_geoms, 2] - np.einsum('fi,fi->f', np.abs(rz), self.foot_sizes)
        fv_w = np.empty((NUM_FEET, 2))
        for fi, bid in enumerate(self.foot_bodies):
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, int(bid), self._vel_buf, 0)
            fv_w[fi] = self._vel_buf[3:5]
        foot_vxy = np.einsum('ij,fj->fi', k['rot2d'], fv_w).reshape(-1)
        floor_clip = max(0., -float(d.xpos[self.non_foot_bodies, 2].min()))
        st = np.concatenate([k['proprio'], k['lin_b'], [k['trunk_h']], foot_min_z, np.abs(rz[:, 0]), foot_vxy]).astype(np.float32)
        return st, k['upright'], k['trunk_h'], floor_clip

    def reset_one(self, i: int, *, clean: bool = False):
        d, rng = self.datas[i], self.rngs[i]
        reset_sim(self.model, d, self.home_qpos, self.home_ctrl)
        if not clean:
            d.qpos[2] += rng.uniform(0., 0.01)
            d.qpos[7:] += rng.uniform(-0.05, 0.05, size = NUM_JOINTS)
            d.qvel[:] = rng.uniform(-0.1, 0.1, size = self.model.nv)
            mujoco.mj_forward(self.model, d)
        self.steps[i] = 0
        self.states[i], _, _, _ = self._extract_state(d)
        self.contacts[i] = self._foot_contacts(d)

    def reset_all(self, *, clean: bool = False):
        for i in range(self.num_envs):
            self.reset_one(i, clean = clean)

    def step(self, actions: np.ndarray, *, auto_reset: bool = True):
        a = np.clip(np.asarray(actions, dtype = np.float64), -1., 1.)
        next_states, next_contacts = np.empty_like(self.states), np.empty_like(self.contacts)
        terms, truncs = np.zeros(self.num_envs, dtype = bool), np.zeros(self.num_envs, dtype = bool)
        for i, d in enumerate(self.datas):
            d.ctrl[:] = self.home_ctrl + ACTION_SCALE * a[i]
            mujoco.mj_step(self.model, d, nstep = N_SUBSTEPS)
            self.steps[i] += 1
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                next_states[i], next_contacts[i], terms[i] = self.states[i], 0., True
            else:
                st, upright, trunk_h, floor_clip = self._extract_state(d)
                next_states[i], next_contacts[i] = st, self._foot_contacts(d)
                terms[i] = (upright < 0.5) or (trunk_h < 0.06) or (floor_clip > 0.02)
                truncs[i] = (self.steps[i] >= self.horizon) and not terms[i]
            if auto_reset and (terms[i] or truncs[i]):
                self.reset_one(i)
            else:
                self.states[i], self.contacts[i] = next_states[i], next_contacts[i]
        return next_states, next_contacts, terms, truncs

def microduck_termination(next_states: Tensor, references = None, upright_thresh: float = 0.60, height_thresh: float = 0.078) -> Tensor:
    p_tilt = torch.sigmoid((upright_thresh - (-next_states[..., 2])) * 18.)
    p_low = torch.sigmoid((height_thresh - next_states[..., 37]) * 80.)
    return (1. - (1. - p_tilt) * (1. - p_low)).clamp(0., 1.)

class MicroDuckCommandReward(nn.Module):
    def __init__(self, leg_std_scale: float = 1.5, reward_scale: float = 0.25):
        super().__init__()
        self.reward_scale = reward_scale
        self.register_buffer('leg_stds', cast_tensor(POSE_STDS[LEG_MASK] * leg_std_scale, dtype = torch.float32))
        self.register_buffer('leg_idx', cast_tensor(np.flatnonzero(LEG_MASK), dtype = torch.long))
        self.register_buffer('head_idx', cast_tensor(np.flatnonzero(~LEG_MASK), dtype = torch.long))

    def forward(self, next_states: Tensor, references: Tensor, *, actions: Tensor | None = None, past_actions: Tensor | None = None, **_) -> Tensor:
        ang, q_rel, dq = next_states[..., 3:6], next_states[..., 6:20], next_states[..., 20:34]
        vx, vy, vz, trunk_h = next_states[..., 34], next_states[..., 35], next_states[..., 36], next_states[..., 37]
        foot_min_z, foot_flat, foot_vxy = next_states[..., 38:40], next_states[..., 40:42].clamp(0., 1.), next_states[..., 42:46]
        upright = (-next_states[..., 2]).clamp(-1., 1.)

        cmd = rearrange(references, 'b d -> b 1 d') if references.ndim == 2 else references
        cmd_vx, cmd_w = cmd[..., 0], cmd[..., 1]
        is_moving, want_fwd = ((cmd_vx.abs() > 0.02) | (cmd_w.abs() > 0.12)).float(), (cmd_vx > 0.03).float()
        stand = torch.sigmoid((upright - 0.82) * 15.) * torch.sigmoid((trunk_h - 0.092) * 60.)

        r_vx_move = 5. * (torch.exp(-(vx - cmd_vx).square() / 0.025) - want_fwd * torch.exp(-cmd_vx.square() / 0.025)) + 2.4 * want_fwd * torch.tanh(torch.minimum(vx, cmd_vx) / 0.4)
        r_vx_stop = 5. * torch.exp(-vx.square() / 0.003) - 10. * vx.square() - 4. * vy.square()
        r_w = 2. * torch.exp(-(ang[..., 2] - cmd_w).square() / 0.15) - 4. * (ang[..., 2] - cmd_w).square()
        r_vel = stand * (is_moving * r_vx_move + (1. - is_moving) * r_vx_stop + r_w)

        r_alive = 0.8 * stand - 5. * (1. - upright).square() - 40. * F.relu(0.105 - trunk_h).square() - 3.5 * microduck_termination(next_states)
        leg_pen = reduce((q_rel.index_select(-1, self.leg_idx) / self.leg_stds).square(), '... j -> ...', 'mean')
        head_pen = reduce((q_rel.index_select(-1, self.head_idx) / 0.30).square(), '... j -> ...', 'mean')
        r_stab = -2. * vy.square() - vz.square() - 0.10 * reduce(ang[..., :2].square(), '... a -> ...', 'sum') - (0.30 + 0.50 * (1. - is_moving)) * leg_pen - 0.60 * head_pen

        clear = (foot_min_z / 0.025).clamp(0., 1.)
        sustained = rearrange(F.avg_pool1d(rearrange(clear * (1. - clear.flip(-1)), 'b t f -> b f t'), 7, stride = 1, padding = 3), 'b f t -> b t f')
        lr_mean = reduce(clear, 'b t f -> b 1 f', 'mean')
        r_stride = stand * is_moving * (5. * reduce(sustained, '... f -> ...', 'sum') + 4. * reduce(lr_mean, '... f -> ...', 'min') - 3. * (lr_mean[..., 0] - lr_mean[..., 1]).square())

        f_speed_sq = reduce(rearrange(foot_vxy, '... (f xy) -> ... f xy', f = NUM_FEET).square(), '... f xy -> ... f', 'sum')
        r_feet = -4.5 * reduce((1. - foot_flat).square(), '... f -> ...', 'sum') - 3. * reduce(clear, '... f -> ...', 'prod') - 0.8 * reduce((1. - clear) * f_speed_sq, '... f -> ...', 'sum') - 2. * (1. - is_moving) * reduce(clear, '... f -> ...', 'sum')

        r_smooth = -0.025 * reduce(dq.square(), '... j -> ...', 'mean')
        if exists(actions):
            r_smooth = r_smooth - (3. / NUM_JOINTS) * action_smoothness_penalty(actions, past_actions, order = 1) - (2. / NUM_JOINTS) * action_smoothness_penalty(actions, past_actions, order = 2) - 0.03 * reduce(actions.square(), '... j -> ...', 'mean')
        return (r_vel + r_alive + r_stab + r_stride + r_feet + r_smooth) * self.reward_scale

class CommandWalkerActor(nn.Module):
    def __init__(self, obs_window: int = 6, action_window: int = 3, dim_hidden: int = 256, dim_cmd_emb: int = 64, init_gain: float = 0.01):
        super().__init__()
        self.dim_action = NUM_JOINTS
        self.obs_history = HistoryWindow(obs_window, DIM_PROPRIO, pad_mode = 'replicate')
        self.action_history = HistoryWindow(action_window, NUM_JOINTS, lag = 1, pad_mode = 'zero')
        self.dim_proprio_in = obs_window * DIM_PROPRIO + action_window * NUM_JOINTS
        self.dim_in = self.dim_proprio_in + DIM_CMD

        self.proprio_enc = NormedMLP(self.dim_proprio_in, dim_hidden, dim_hidden, activation = nn.SiLU())
        self.cmd_enc = MLP(DIM_CMD, dim_cmd_emb, dim_cmd_emb, activation = nn.SiLU())
        self.head = NormedMLP(dim_hidden + dim_cmd_emb, dim_hidden, dim_hidden, NUM_JOINTS, activation = nn.SiLU())
        nn.init.orthogonal_(self.head.layers[-1][0].weight, gain = init_gain)
        nn.init.zeros_(self.head.layers[-1][0].bias)

    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        x = safe_cat(x, dim = -1) if isinstance(x, (list, tuple)) else x
        if (pad := self.dim_in - size(x, '... [d]')) > 0:
            x = pad_right_at_dim(x, pad, dim = -1)
        h = safe_cat((self.proprio_enc(x[..., :self.dim_proprio_in]), self.cmd_enc(x[..., self.dim_proprio_in:self.dim_in])), dim = -1)
        return self.head(h).tanh()

class WalkerDeployer:
    def __init__(self, actor: CommandWalkerActor, obs_normalizer: WelfordNormalizer, batch_size: int, device: torch.device, noise: float = 0.):
        self.actor, self.obs_normalizer, self.noise, self.device = actor, obs_normalizer, noise, device
        self.obs_cache, self.action_cache = None, actor.action_history.init_cache(batch_size, device = device)
        self.ar_noise = torch.zeros((batch_size, NUM_JOINTS), device = device)

    def __call__(self, state_or_proprio: Tensor, cmd_scaled: Tensor, *, random: bool = False) -> Tensor:
        obs = self.obs_normalizer.normalize(state_or_proprio[..., :DIM_PROPRIO])
        obs_w, self.obs_cache = self.actor.obs_history.step(obs, self.obs_cache)
        past_act = self.actor.action_history.read(self.action_cache)
        if random or self.noise > 0.:
            rho = 0.90 if random else 0.85
            self.ar_noise = rho * self.ar_noise + math.sqrt(1. - rho * rho) * torch.randn_like(self.ar_noise)
        if random:
            action = (self.ar_noise * 0.55).clamp(-1., 1.)
        else:
            feat = safe_cat((rearrange(obs_w, 'b w d -> b (w d)'), rearrange(past_act, 'b w d -> b (w d)'), cmd_scaled), dim = -1)
            action = self.actor(feat)
            if self.noise > 0.:
                action = (action + self.ar_noise * self.noise).clamp(-1., 1.)
        self.action_cache = self.actor.action_history.push(action, self.action_cache)
        return action

    def reset(self, done: Tensor | None = None):
        done = default(done, lambda: torch.ones(self.ar_noise.shape[0], dtype = torch.bool, device = self.device))
        if exists(self.obs_cache):
            self.obs_cache = self.actor.obs_history.reset(self.obs_cache, done)
        self.action_cache = self.actor.action_history.reset(self.action_cache, done)
        self.ar_noise[done] = 0.

class LearnedCommandWalker:
    def __init__(self, ckpt_path: Path):
        ckpt = torch.load(ckpt_path, map_location = 'cpu', weights_only = False)
        self.actor = CommandWalkerActor(int(ckpt.get('obs_window', 6)), int(ckpt.get('action_window', 3))).eval()
        self.actor.load_state_dict(ckpt['actor'])
        self.obs_norm = WelfordNormalizer(DIM_PROPRIO)
        self.obs_norm.load_state_dict(ckpt['obs_normalizer'])
        self.deployer = WalkerDeployer(self.actor, self.obs_norm, batch_size = 1, device = torch.device('cpu'))

    def reset(self):
        self.deployer.reset()

    @torch.no_grad()
    def step(self, proprio: np.ndarray, cmd: np.ndarray) -> np.ndarray:
        return self.deployer(cast_tensor(proprio)[None], scale_cmd(cast_tensor(cmd)[None]))[0].numpy()

@torch.no_grad()
def eval_command_walker(
    model: mujoco.MjModel, actor: CommandWalkerActor, obs_normalizer: WelfordNormalizer,
    device: torch.device, horizon: int = 300, stop_switch_step: int = 100, eval_seed: int = 99_000,
) -> dict:
    test_cmds = np.array([[0.15, 0.], [0.15, 0.], [0.13, 0.40], [0.13, -0.40], [0.12, 0.75], [0.12, 0.75], [0.12, -0.75], [0.12, -0.75], [0.14, 0.], [0.14, 0.]], dtype = np.float32)
    n_ev = len(test_cmds)
    envs = MicroDuckOpenEnvs(model, num_envs = n_ev, horizon = horizon, seed = eval_seed)
    envs.reset_all(clean = True)
    deployer = WalkerDeployer(actor, obs_normalizer, n_ev, device)

    alive, surv = np.ones(n_ev, dtype = bool), np.zeros(n_ev, dtype = np.int64)
    air_run, peak_c = np.zeros((2, NUM_FEET), dtype = np.int64), np.zeros((2, NUM_FEET))
    vx_s, w_l, w_r, stop_v, peak_clrs = [], [], [], [], []
    with temp_eval(actor):
        for t in range(horizon):
            if not alive.any():
                break
            cur_cmd = test_cmds.copy()
            if t >= stop_switch_step:
                cur_cmd[8:] = 0.
            acts = deployer(cast_tensor(envs.states, device = device), scale_cmd(cast_tensor(cur_cmd, device = device))).cpu().numpy()
            next_st, next_c, term, trunc = envs.step(acts, auto_reset = False)
            surv += alive
            for i in np.flatnonzero(alive[:2]):
                for fi in range(NUM_FEET):
                    if next_c[i, fi] <= 0.5:
                        air_run[i, fi], peak_c[i, fi] = air_run[i, fi] + 1, max(peak_c[i, fi], float(next_st[i, 38 + fi]))
                    elif air_run[i, fi] > 0:
                        peak_clrs.append(peak_c[i, fi] * 1000.)
                        air_run[i, fi], peak_c[i, fi] = 0, 0.
            if t >= 50:
                vx_s.extend(next_st[:2, 34][alive[:2]].tolist())
                w_l.extend(next_st[4:6, 5][alive[4:6]].tolist())
                w_r.extend(next_st[6:8, 5][alive[6:8]].tolist())
                if t >= stop_switch_step + 40:
                    stop_v.extend(np.hypot(next_st[8:, 34], next_st[8:, 35])[alive[8:]].tolist())
            alive &= ~(term | trunc)

    mean_or = lambda xs, d = 0.: float(np.mean(xs)) if xs else d
    return dict(surv = float(surv.mean() / horizon), surv_str = float(surv[:2].mean() / horizon), vx = mean_or(vx_s), w_l = mean_or(w_l), w_r = mean_or(w_r), stop_v = mean_or(stop_v, 1.), clr_mm = mean_or(peak_clrs))

@torch.no_grad()
def render_phase1_video(ckpt_path: Path, video_path: Path, seg_steps: int = 200, width: int = 640, height: int = 480) -> tuple[int, bool]:
    walker, model = LearnedCommandWalker(ckpt_path), build_open_floor_model()
    model.vis.global_.offwidth, model.vis.global_.offheight = max(width, 720), max(height, 540)
    data, stand = mujoco.MjData(model), model.key('STAND')
    reset_sim(model, data, stand.qpos, stand.ctrl)
    walker.reset()

    renderer, cam = mujoco.Renderer(model, height = height, width = width), make_camera(1.35, 135., -28.)
    schedule = ((0.15, 0., 'Straight', '#1f77b4'), (0.12, 0.80, 'Left Turn', '#2ca02c'), (0.12, -0.80, 'Right Turn', '#d62728'), (0., 0., 'Stop', '#9467bd'))
    vel_buf, frames, traj_xy, traj_phase, fell, step_total = np.zeros(6), [], [], [], False, 0
    with progress_bar(total = len(schedule) * seg_steps, desc = '[P1] Rendering video', unit = 'step') as pbar:
        for vx_c, w_c, name, _ in schedule:
            cmd, label = np.array([vx_c, w_c], dtype = np.float32), f'{name} ({vx_c:.2f}, {w_c:+.2f})'
            pbar.set_postfix(cmd = name, refresh = False)
            for _ in range(seg_steps):
                k = trunk_kinematics(model, data, stand.qpos, vel_buf)
                data.ctrl[:] = stand.ctrl + ACTION_SCALE * walker.step(k['proprio'], cmd).astype(np.float64)
                mujoco.mj_step(model, data, nstep = N_SUBSTEPS)
                traj_xy.append((float(data.qpos[0]), float(data.qpos[1])))
                traj_phase.append(label)
                if divisible_by(step_total, 2):
                    cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), 0.10]
                    renderer.update_scene(data, camera = cam)
                    frames.append(renderer.render().copy())
                step_total += 1
                pbar.update(1)
                if k['upright'] < 0.55 or k['trunk_h'] < 0.065:
                    fell = True
                    break
            if fell:
                break
        renderer.close()

        if frames:
            pbar.set_postfix(cmd = 'saving', refresh = True)
            save_media(frames, video_path, fps = 25, gif_stride = 2, gif_fps = 12)
            xy = np.array(traj_xy)
            def plot_traj(ax):
                for k_i, (_, _, name, col) in enumerate(schedule):
                    sl = slice(k_i * seg_steps, min((k_i + 1) * seg_steps, len(xy)))
                    if sl.start < len(xy):
                        ax.plot(xy[sl, 0], xy[sl, 1], color = col, lw = 2.5, label = name)
                ax.scatter([xy[0, 0]], [xy[0, 1]], c = 'black', s = 40, zorder = 5, label = 'Start')
                ax.set(aspect = 'equal', title = 'Top-down XY trajectory')
                ax.grid(alpha = 0.3)
                ax.legend(fontsize = 7)
            save_filmstrip(frames, video_path.with_name('phase1_filmstrip.png'), rows = 2, cols = 4, title_fn = lambda i: f't={i * 2 / 50.:.1f}s | {traj_phase[min(i * 2, len(traj_phase) - 1)]}', extra_ax_fn = plot_traj)
    return step_total, fell

def train_phase1_walker(
    ckpt_path: Path, *, device: torch.device,
    iterations: int = 240, num_envs: int = 16, horizon: int = 400,
    obs_window: int = 6, action_window: int = 3, wm_horizon: int = 16, imag_horizon: int = 36,
    batch_size: int = 256, replay_capacity: int = 160_000, warmup_steps: int = 300, warmup_wm_updates: int = 350,
    collect_steps: int = 32, wm_updates: int = 16, policy_updates: int = 4, critic_updates: int = 4,
    cmd_switch_min: int = 35, cmd_switch_max: int = 95, unlock_fallback_it: int = 115, cmd_ramp_iters: int = 20, eval_every: int = 15,
    lr_wm: float = 5e-4, lr_wm_end: float = 5e-5, lr_actor: float = 3e-4, lr_actor_end: float = 4e-5, lr_critic: float = 3e-4,
    noise_start: float = 0.22, noise_end: float = 0.06, risk_aversion: float = 0.5, discount: float = 0.99, td_lambda: float = 0.95, ema_beta: float = 0.98,
    render_video: bool = True, seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng, mj_model = np.random.default_rng(seed), build_open_floor_model()
    train_envs = MicroDuckOpenEnvs(mj_model, num_envs = num_envs, horizon = horizon, seed = seed)
    actor = CommandWalkerActor(obs_window = obs_window, action_window = action_window).to(device)
    ema_actor = EMA(actor, beta = ema_beta, include_online_model = False, update_after_step = 0, update_every = 1).to(device)
    world_model = WorldModel(dim_state = DIM_WM_STATE, dim_action = NUM_JOINTS, dim_sim_context = 0, dim_hiddens = (512, 512, 512), activation = nn.SiLU(), normed_mlp = True, pred_residual_state = True, pred_terminal = False, pred_reward = False, num_contacts = NUM_FEET, contact_loss_weight = 0.1, rollout_loss_decay = 0.95, state_noise_scale = 0.01, state_normalizer = True).to(device)
    critic = Critic(dim_state = DIM_WM_STATE, dim_goal = DIM_CMD, dim_sim_context = 0, dim_hiddens = (256, 256), activation = nn.SiLU(), normed_mlp = True, state_normalizer = world_model.state_normalizer).to(device)
    reward_fn = MicroDuckCommandReward().to(device)
    supermimic = SuperMimic(actor = actor, world_model = world_model, critic = critic, use_ema_critic = True, critic_ema_decay = 0.99, state_to_obs = lambda s, _: s[..., :DIM_PROPRIO], obs_history = actor.obs_history, action_history = actor.action_history, obs_normalizer = True, reward_fn = reward_fn, termination_fn = microduck_termination, discount_factor = discount, observation_noise_scale = 0.01, use_median_grad_clip = True, risk_aversion = risk_aversion).to(device)

    wm_trainer = WorldModelTrainer(world_model, lr = lr_wm, weight_decay = 1e-2, lr_end = lr_wm_end, total_steps = warmup_wm_updates + iterations * wm_updates)
    actor_opt = AdamW(actor.parameters(), lr = lr_actor, betas = (0.9, 0.95), weight_decay = 1e-5)
    critic_opt = AdamW(critic.parameters(), lr = lr_critic, weight_decay = 1e-5)
    buffer = StreamReplayBuffer(num_streams = num_envs, capacity = replay_capacity, fields = dict(state = ('float', DIM_WM_STATE), action = ('float', NUM_JOINTS), next_state = ('float', DIM_WM_STATE), contacts = ('float', NUM_FEET), cmd = ('float', DIM_CMD), terminal = 'float', is_real = ('bool', (), False)))
    real_only, recent_mix = dict(is_real = True), [(0.5, dict(max_age = 40_000)), (0.5, dict())]
    deployer = WalkerDeployer(actor, supermimic.obs_normalizer, num_envs, device, noise = noise_start)
    env_cmds, cmd_timers = sample_commands(num_envs, torch.device('cpu'), cmd_mix = 0.).numpy(), rng.integers(cmd_switch_min, cmd_switch_max, size = num_envs)
    total_steps, t0 = 0, time.perf_counter()

    def collect(n_steps: int, *, random: bool = False, noise: float = noise_start, cmd_mix: float = 1., progress_desc: str | None = None):
        nonlocal total_steps
        deployer.noise, zero_act = noise, np.zeros(NUM_JOINTS, dtype = np.float32)
        pbar = progress_bar(range(n_steps), desc = progress_desc, unit = 'step') if exists(progress_desc) else None
        try:
            with temp_eval(actor), torch.no_grad():
                for _ in default(pbar, range(n_steps)):
                    cur_s = train_envs.states.copy()
                    act_np = deployer(cast_tensor(cur_s, device = device), scale_cmd(cast_tensor(env_cmds, device = device)), random = random).cpu().numpy()
                    next_s, next_c, term, trunc = train_envs.step(act_np, auto_reset = True)
                    done = term | trunc
                    for i in range(num_envs):
                        buffer.store_step(i, state = cur_s[i], action = act_np[i], next_state = next_s[i], contacts = next_c[i], cmd = env_cmds[i], terminal = float(term[i]), is_real = True)
                        if term[i]:
                            for _ in range(wm_horizon - 1):
                                buffer.store_step(i, state = next_s[i], action = zero_act, next_state = next_s[i], contacts = next_c[i], cmd = env_cmds[i], terminal = 1., is_real = False)
                        cmd_timers[i] -= 1
                        if done[i] or cmd_timers[i] <= 0:
                            if done[i]:
                                buffer.end_episode(i)
                            env_cmds[i] = sample_commands(1, torch.device('cpu'), cmd_mix = cmd_mix)[0].numpy()
                            cmd_timers[i] = int(rng.integers(cmd_switch_min, cmd_switch_max))
                    total_steps += num_envs
                    if done.any():
                        deployer.reset(cast_tensor(done, device = device))
        finally:
            if exists(pbar):
                pbar.close()

    print(f'[Phase 1 — SuperMimic] Training command-conditioned 14-DoF MicroDuck ({iterations} iters, device={device})', flush = True)
    wm_fit_kwargs = dict(batch_size = batch_size, horizon = wm_horizon, fields = ('state', 'action', 'next_state', 'contacts'), sample_kwargs = dict(mixture = recent_mix))
    collect(warmup_steps, random = True, cmd_mix = 0., progress_desc = '[P1] Warmup collect')
    supermimic.obs_normalizer.update(buffer.sample(min(2048, total_steps), filter_fields = real_only, fields = ('state',), device = device)['state'][:, :DIM_PROPRIO])
    wm_loss = 0.
    with progress_bar(range(warmup_wm_updates), desc = '[P1] Warmup world model', unit = 'upd') as pbar_wm:
        for _ in pbar_wm:
            wm_loss = wm_trainer.fit(buffer, 1, **wm_fit_kwargs)
            pbar_wm.set_postfix(loss = f'{wm_loss:.4f}', refresh = False)

    best_score, gait_unlocked_it, seed_horizon = -float('inf'), None, max(obs_window, action_window + 1)
    ckpt_path.parent.mkdir(parents = True, exist_ok = True)
    last_ev = None

    with progress_bar(range(1, iterations + 1), desc = '[P1] Gait training', unit = 'it') as pbar:
        for it in pbar:
            frac = (it - 1) / max(1, iterations - 1)
            if not exists(gait_unlocked_it) and it >= min(unlock_fallback_it, int(iterations * 0.50)):
                gait_unlocked_it = it
            cmd_mix = 0. if not exists(gait_unlocked_it) else min(1., (it - gait_unlocked_it + 1) / float(cmd_ramp_iters))
            if exists(gait_unlocked_it):
                for pg in actor_opt.param_groups:
                    pg['lr'] = cos_anneal((it - gait_unlocked_it) / max(1, iterations - gait_unlocked_it), lr_actor, lr_actor_end)

            collect(collect_steps, noise = noise_start + (noise_end - noise_start) * frac, cmd_mix = cmd_mix)
            wm_loss = wm_trainer.fit(buffer, wm_updates, **wm_fit_kwargs)
            actor.train()
            cur_risk = cos_anneal(frac, risk_aversion, 0.)

            for _ in range(policy_updates):
                sb = buffer.sample(batch_size, horizon = seed_horizon, filter_fields = real_only, window_filter_mode = 'all', mixture = recent_mix, to_named_tuple = ('state', 'action'), device = device)
                s0, cmd = sb.state[:, -1], sample_commands(batch_size, device, cmd_mix = cmd_mix)
                cmd_sc = scale_cmd(cmd)
                rollout = supermimic(s0, actor_cond = cmd_sc, references = cmd, past_obs = sb.state[:, :-1, :DIM_PROPRIO], past_actions = sb.action[:, -(action_window + 1):-1], num_rollout_timesteps = imag_horizon)
                with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
                    v0 = supermimic.target_critic(s0, cmd_sc)

                actor_loss = supermimic.actor_loss(rollout.rewards, pred_terminal = rollout.terminals, final_state = rollout.states[:, -1], final_goal = cmd_sc, baseline_value = v0, risk_aversion = cur_risk)
                step_opt(actor_opt, actor_loss, actor.parameters(), max_norm = 1., max_val = 0.1)
                ema_actor.update()

                for c_i in range(critic_updates):
                    if divisible_by(c_i, 2):
                        c_loss = supermimic.critic_loss(rollout.states, rollout.rewards, goals = cmd_sc, pred_terminal = rollout.terminals, lam = td_lambda)
                    else:
                        rb = buffer.sample(batch_size, horizon = 24, max_age = 30_000, fallback_on_empty = True, to_named_tuple = ('state', 'action', 'next_state', 'terminal', 'cmd'), device = device)
                        with torch.no_grad():
                            r_rews = reward_fn(rb.next_state, rb.cmd, actions = rb.action)
                        c_loss = supermimic.critic_loss(safe_cat((rb.state, rb.next_state[:, -1:]), dim = 1), r_rews, goals = scale_cmd(safe_cat((rb.cmd, rb.cmd[:, -1:]), dim = 1)), pred_terminal = rb.terminal, lam = td_lambda)
                    step_opt(critic_opt, c_loss, critic.parameters(), max_norm = 1.)
                    supermimic.update_ema()

            postfix = dict(mix = f'{cmd_mix:.2f}', wm = f'{wm_loss:.4f}')
            if exists(last_ev):
                postfix.update(surv = f'{last_ev["surv"] * 100:.0f}%', vx = f'{last_ev["vx"]:+.2f}')

            if divisible_by(it, eval_every) or it == iterations:
                pbar.set_postfix(**postfix, stage = 'eval', refresh = True)
                ev = eval_command_walker(mj_model, ema_actor.ema_model, supermimic.obs_normalizer, device)
                last_ev = ev
                if not exists(gait_unlocked_it) and ev['surv_str'] >= 0.95 and ev['vx'] >= 0.06 and ev['clr_mm'] >= 4.:
                    gait_unlocked_it = it
                    tqdm.write(f'  [P1] Straight gait unlocked at it {it} -> ramping full L/R + stop commands!')
                turn_score = min(1., max(0., ev['w_l']) / 0.60) + min(1., max(0., -ev['w_r']) / 0.60)
                score = 5. * ev['surv'] + min(1., max(0., ev['vx']) / 0.13) + turn_score + 0.8 * max(0., 1. - ev['stop_v'] / 0.06) + 0.3 * min(1., ev['clr_mm'] / 10.)
                if score > best_score and (cmd_mix >= 0.8 or it == iterations):
                    best_score = score
                    torch.save(dict(actor = ema_actor.ema_model.state_dict(), obs_normalizer = supermimic.obs_normalizer.state_dict(), obs_window = obs_window, action_window = action_window, eval = ev), ckpt_path)
                postfix.update(surv = f'{ev["surv"] * 100:.0f}%', vx = f'{ev["vx"]:+.2f}')
                tqdm.write(f'  [P1] it {it:3d}/{iterations} (mix={cmd_mix:.2f}) | wm={wm_loss:.4f} | surv={ev["surv"] * 100:4.0f}% (str={ev["surv_str"] * 100:3.0f}%) | vx={ev["vx"]:+.2f}m/s | wL={ev["w_l"]:+.2f} wR={ev["w_r"]:+.2f} | stop_v={ev["stop_v"]:.3f} | clr={ev["clr_mm"]:4.1f}mm | {time.perf_counter() - t0:5.1f}s')
                if cmd_mix >= 1. and ev['surv'] >= 0.99 and ev['vx'] >= 0.11 and ev['w_l'] >= 0.60 and ev['w_r'] <= -0.60 and ev['stop_v'] <= 0.075 and ev['clr_mm'] >= 8.:
                    tqdm.write(f'  [P1] Early stop at it {it}: all maneuvers mastered!')
                    pbar.set_postfix(**postfix)
                    break
            pbar.set_postfix(**postfix)

    if render_video:
        p1_vid = ckpt_path.with_name('phase1_commands.mp4')
        p1_steps, p1_fell = render_phase1_video(ckpt_path, p1_vid)
        print(f'[Phase 1 Done] {ckpt_path} | 16s switch test: {p1_steps}/800 fell={p1_fell} | video -> {p1_vid} ({time.perf_counter() - t0:.1f}s)\n', flush = True)
    else:
        print(f'[Phase 1 Done] {ckpt_path} ({time.perf_counter() - t0:.1f}s)\n', flush = True)
    return ckpt_path

# phase 2 - goal-conditioned u-maze navigation (survival_rl)

def build_umaze_model(num_markers: int = 10, cell_size: float = CELL_SIZE, wall_height: float = WALL_HEIGHT, goal_radius: float = GOAL_RADIUS) -> tuple[mujoco.MjModel, list[int]]:
    add, duck_dir = ET.SubElement, microduck_dir()
    root = ET.parse(str(duck_dir / 'robot_walk.xml')).getroot()
    if exists(compiler := root.find('compiler')):
        compiler.set('meshdir', str((duck_dir / 'assets').resolve()))
    assert exists(trunk := root.find(".//body[@name='trunk_base']"))
    add(trunk, 'geom', name = 'trunk_wall_collider', type = 'cylinder', size = '0.085 0.018', pos = '0 0 -0.055', contype = '4', conaffinity = '4', friction = '0.01 0.001 0.001', group = '3')

    visual = add(root, 'visual')
    add(visual, 'headlight', diffuse = '0.68 0.68 0.68', ambient = '0.34 0.34 0.34', specular = '0.1 0.1 0.1')
    add(visual, 'global', azimuth = '135', elevation = '-45', offwidth = '720', offheight = '540')

    asset = default(root.find('asset'), lambda: add(root, 'asset'))
    add(asset, 'texture', type = '2d', name = 'floor_tex', builtin = 'checker', mark = 'edge', rgb1 = '0.24 0.29 0.36', rgb2 = '0.19 0.24 0.30', markrgb = '0.45 0.52 0.60', width = '300', height = '300')
    add(asset, 'material', name = 'floor_mat', texture = 'floor_tex', texuniform = 'true', texrepeat = '3 3')
    for m_name, rgba in (('wall_mat', '0.78 0.54 0.34 1.0'), ('inner_wall_mat', '0.82 0.38 0.26 1.0')):
        add(asset, 'material', name = m_name, rgba = rgba)

    assert exists(worldbody := root.find('worldbody'))
    rows, cols = len(UMAZE_LAYOUT), len(UMAZE_LAYOUT[0])
    cx, cy, half, half_h = 0.5 * (rows - 1) * cell_size, 0.5 * (cols - 1) * cell_size, 0.5 * cell_size, 0.5 * wall_height
    add(worldbody, 'light', pos = f'{cx:.3f} {cy:.3f} 3.2', dir = '0 0 -1', directional = 'true')
    add(worldbody, 'geom', name = 'floor', type = 'plane', pos = f'{cx:.3f} {cy:.3f} 0', size = '0 0 0.05', material = 'floor_mat', contype = '1', conaffinity = '1')
    for r, row in enumerate(UMAZE_LAYOUT):
        for c, cell in enumerate(row):
            if cell == 1:
                inner = (0 < r < rows - 1) and (0 < c < cols - 1)
                add(worldbody, 'geom', name = f'wall_{r}_{c}', type = 'box', pos = f'{r * cell_size:.4f} {c * cell_size:.4f} {half_h:.4f}', size = f'{half:.4f} {half:.4f} {half_h:.4f}', material = 'inner_wall_mat' if inner else 'wall_mat', contype = '4', conaffinity = '4', friction = '0.01 0.001 0.001')

    marker_names = [f'wp_{k}' for k in range(num_markers)]
    for mname in marker_names:
        add(worldbody, 'geom', name = mname, type = 'cylinder', pos = '0 0 -5', size = f'{goal_radius * 0.65:.4f} 0.006', rgba = '0.2 0.85 1.0 0.65', contype = '0', conaffinity = '0')
    if exists(kf := ET.parse(str(duck_dir / 'scene_walk.xml')).find('keyframe')):
        root.append(kf)

    with tempfile.NamedTemporaryFile(mode = 'w', suffix = '.xml', delete = True) as f:
        f.write(ET.tostring(root, encoding = 'unicode'))
        f.flush()
        model = configure_actuators(mujoco.MjModel.from_xml_path(f.name))
    return model, [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in marker_names]

class MicroDuckUMazeEnv:
    def __init__(self, walker: LearnedCommandWalker, horizon: int = 65, low_steps_per_high: int = LOW_STEPS_PER_HIGH, seed: int = 0):
        self.walker, self.horizon, self.low_steps_per_high, self.rng = walker, horizon, low_steps_per_high, np.random.default_rng(seed)
        self.model, self.marker_ids = build_umaze_model()
        self.data, stand = mujoco.MjData(self.model), self.model.key('STAND')
        self.home_qpos, self.home_ctrl, self.vel_buf = stand.qpos.copy(), stand.ctrl.copy(), np.zeros(6, dtype = np.float64)
        cells = layout_cells()
        self.start_xy, self.free_cells, self.step_count, self.kin = cells['start'], cells['free'], 0, {}

    def _state(self) -> np.ndarray:
        k = self.kin
        return np.array([k['x'], k['y'], k['cy'], k['sy'], k['lin_b'][0], k['lin_b'][1], float(k['ang_local'][2]), k['upright'], k['trunk_h']], dtype = np.float32)

    def set_markers(self, waypoints: np.ndarray, active_idx: int):
        for k, gid in enumerate(self.marker_ids):
            if k < len(waypoints):
                self.model.geom_pos[gid] = [float(waypoints[k, 0]), float(waypoints[k, 1]), 0.007]
                self.model.geom_rgba[gid] = [0.22, 0.85, 0.35, 0.65] if k < active_idx else ([1., 0.80, 0.10, 0.92] if k == active_idx else [0.20, 0.72, 1., 0.60])
            else:
                self.model.geom_pos[gid] = [0., 0., -5.]

    def reset(self, random_start: bool = False, jitter: float = 0.03, start_yaw: float | None = None) -> np.ndarray:
        if random_start:
            xy = self.free_cells[int(self.rng.integers(0, len(self.free_cells)))] + self.rng.uniform(-0.08, 0.08, size = 2)
            yaw = float(self.rng.uniform(-math.pi, math.pi))
        else:
            xy = self.start_xy + self.rng.uniform(-jitter, jitter, size = 2)
            yaw = float(default(start_yaw, lambda: math.pi * 0.5 + float(self.rng.uniform(-0.20, 0.20))))
        reset_sim(self.model, self.data, self.home_qpos, self.home_ctrl, xy = xy, yaw = yaw)
        self.step_count = 0
        self.walker.reset()
        self.kin = trunk_kinematics(self.model, self.data, self.home_qpos, self.vel_buf)
        return self._state()

    def step(self, action_2d: np.ndarray, renderer = None, camera = None, frames: list | None = None) -> tuple[np.ndarray, bool, bool]:
        cmd, fell = action_to_cmd(action_2d), False
        for sub in range(self.low_steps_per_high):
            self.data.ctrl[:] = self.home_ctrl + ACTION_SCALE * self.walker.step(self.kin['proprio'], cmd).astype(np.float64)
            mujoco.mj_step(self.model, self.data, nstep = N_SUBSTEPS)
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                fell = True
                break
            self.kin = trunk_kinematics(self.model, self.data, self.home_qpos, self.vel_buf)
            if exists(renderer) and exists(frames) and divisible_by(sub, 2):
                renderer.update_scene(self.data, camera = camera)
                frames.append(renderer.render().copy())
            if self.kin['upright'] < 0.55 or self.kin['trunk_h'] < 0.065:
                fell = True
                break
        self.step_count += 1
        return self._state(), fell, (self.step_count >= self.horizon) and not fell

def _umaze_worker(conn, ckpt_str: str, horizon: int, seed: int):
    torch.set_num_threads(1)
    env = MicroDuckUMazeEnv(LearnedCommandWalker(Path(ckpt_str)), horizon = horizon, seed = seed)
    conn.send('ready')
    while True:
        cmd, payload = conn.recv()
        if cmd == 'reset': conn.send(env.reset(**payload))
        elif cmd == 'step': conn.send(env.step(payload))
        else:
            conn.close()
            break

class SubprocUMazeVecEnv:
    def __init__(self, ckpt: Path, num_envs: int, horizon: int, seed: int):
        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []
        for i in range(num_envs):
            p, c = ctx.Pipe()
            proc = ctx.Process(target = _umaze_worker, args = (c, str(ckpt), horizon, seed + 100 * i), daemon = True)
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

    def reset(self, kws: list[dict]) -> np.ndarray:
        for p, kw in zip(self.conns, kws):
            p.send(('reset', kw))
        return np.stack([p.recv() for p in self.conns])

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        for p, a in zip(self.conns, actions):
            p.send(('step', a))
        obs, terms, truncs = zip(*(p.recv() for p in self.conns))
        return np.stack(obs), np.asarray(terms, dtype = bool), np.asarray(truncs, dtype = bool)

    def close(self):
        for p in self.conns:
            try:
                p.send(('close', None))
                p.close()
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout = 2.)

class NavActor(nn.Module):
    def __init__(self, dim_hidden: int = 192, init_conc: float = 4., pos_scale: float = 2.2):
        super().__init__()
        self.pos_scale = pos_scale
        self.net = MLP(14, dim_hidden, dim_hidden, 4, activation = nn.SiLU())
        self.beta = Beta(bounds = (-1., 1.), init_conc = init_conc, detach_entropy_mean = False)

    def dist(self, state: Tensor, event: Tensor):
        xy, cy, sy = state[..., :2], state[..., 2:3], state[..., 3:4]
        dxy = event - xy
        rot = rearrange(safe_cat((cy, sy, -sy, cy), dim = -1), '... (i j) -> ... i j', i = 2, j = 2)
        dxy_b = einsum(rot, dxy, '... i j, ... j -> ... i')
        dist = (reduce(dxy.square(), '... d -> ... 1', 'sum') + 1e-8).sqrt()
        feat = safe_cat((xy / self.pos_scale, cy, sy, state[..., 4:6] / 0.25, state[..., 6:7] / 1.5, state[..., 7:8], state[..., 8:9] / 0.12, event / self.pos_scale, dxy_b / self.pos_scale, dist / self.pos_scale), dim = -1)
        return self.beta(rearrange(self.net(feat), '... (d p) -> ... d p', d = DIM_CMD, p = 2))

    def forward(self, state: Tensor, event: Tensor) -> Tensor:
        return self.dist(state, event).rsample()

    def entropy(self, state: Tensor, event: Tensor) -> Tensor:
        return reduce(self.dist(state, event).entropy(), '... d -> ...', 'sum')

@torch.no_grad()
def eval_waypoints(
    env: MicroDuckUMazeEnv, actor: NavActor, waypoints: np.ndarray, device: torch.device,
    episodes: int = 8, max_steps: int = 95, goal_radius: float = GOAL_RADIUS, wp_advance_ratio: float = 0.45,
    video_path: Path | None = None, show_progress: bool = False, progress_desc: str = '[P2] Evaluating', progress_leave: bool = True,
) -> dict:
    dest, wp_rad = waypoints[-1], wp_advance_ratio * CELL_SIZE

    def run_ep(ep: int, render: bool, step_pbar = None):
        env.rng = np.random.default_rng(700 + ep)
        s = env.reset(random_start = False, jitter = 0.03 if ep > 0 else 0., start_yaw = math.pi * 0.5 if ep == 0 else None)
        renderer = mujoco.Renderer(env.model, height = 540, width = 720) if render else None
        cam = make_camera(2.75, 132., -52., lookat = [2. * CELL_SIZE, 2. * CELL_SIZE, 0.08])
        frames, wp_i, dwell, fell, reached = [], 0, 0, False, False
        for _ in range(max_steps):
            while wp_i < len(waypoints) - 1 and float(np.linalg.norm(s[:2] - waypoints[wp_i])) <= wp_rad:
                wp_i += 1
            if render:
                env.set_markers(waypoints, wp_i)
            act = actor.dist(cast_tensor(s, device = device)[None], cast_tensor(waypoints[wp_i], device = device)[None]).mean[0].cpu().numpy()
            s, term, _ = env.step(act, renderer = renderer, camera = cam, frames = frames if render else None)
            if exists(step_pbar):
                step_pbar.set_postfix(wp = f'{wp_i + 1}/{len(waypoints)}', refresh = False)
                step_pbar.update(1)
            if float(np.linalg.norm(s[:2] - dest)) <= goal_radius:
                reached, dwell = True, dwell + 1
            if term:
                fell = True
                break
        if exists(renderer):
            renderer.close()
        return reached, dwell, float(np.linalg.norm(s[:2] - dest)), fell, frames

    with temp_eval(actor):
        if show_progress:
            stats = []
            with progress_bar(range(episodes), desc = progress_desc, unit = 'ep', leave = progress_leave) as pbar:
                for ep in pbar:
                    res = run_ep(ep, render = False)
                    stats.append(res)
                    pbar.set_postfix(reach = f'{100. * np.mean([x[0] for x in stats]):.0f}%', falls = f'{100. * np.mean([x[3] for x in stats]):.0f}%')
        else:
            stats = [run_ep(ep, render = False) for ep in range(episodes)]
        reaches, dwells, dists, falls = ([x[k] for x in stats] for k in range(4))
        if exists(video_path):
            best_ep = 0 if (reaches[0] or not any(reaches)) else max(range(episodes), key = lambda i: (reaches[i], dwells[i]))
            if show_progress:
                with progress_bar(total = max_steps, desc = '[P2] Rendering video', unit = 'step') as rbar:
                    _, _, _, _, frames = run_ep(best_ep, render = True, step_pbar = rbar)
                    if frames:
                        rbar.set_postfix(wp = 'saving', refresh = True)
                        save_media(frames, video_path)
                        save_filmstrip(frames, video_path.with_name('filmstrip.png'), title_fn = lambda i: f't={i / 25.:.1f}s (frame {i}/{len(frames)})')
            else:
                _, _, _, _, frames = run_ep(best_ep, render = True)
                if frames:
                    save_media(frames, video_path)
                    save_filmstrip(frames, video_path.with_name('filmstrip.png'), title_fn = lambda i: f't={i / 25.:.1f}s (frame {i}/{len(frames)})')
    return dict(reach = 100. * float(np.mean(reaches)), dwell = float(np.mean(dwells)), dist = float(np.mean(dists)), falls = 100. * float(np.mean(falls)))

def train_phase2_umaze(
    walker_ckpt: Path, out_dir: Path, user_wps: np.ndarray, *, device: torch.device,
    iterations: int = 100, num_envs: int = 8, horizon: int = 65, eval_extra_steps: int = 30,
    warmup: int = 6, grad_steps: int = 30, relabel_every: int = 5,
    replay_capacity: int = 600, batch_episodes: int = 48, minibatch_size: int = 256,
    dwell_steps: int = 3, fall_horizon: int = 10, critic_dim: int = 256, fall_critic_dim: int = 192, critic_depth: int = 2,
    gamma: float = 0.96, fall_gamma: float = 0.70, goal_radius: float = GOAL_RADIUS, p_future: float = 0.55, p_stay: float = 0.15,
    lr_critic: float = 1e-3, lr_actor: float = 3e-4, avoid_lr_scale: float = 0.08,
    init_alpha: float = 0.10, max_alpha: float = 0.25, max_grad_norm: float = 1.,
    eval_every: int = 20, eval_episodes: int = 6, final_eval_episodes: int = 10, render_video: bool = True, seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng, free_cells = np.random.default_rng(seed), layout_cells()['free']
    free_t = cast_tensor(free_cells, device = device)

    print(f'[Phase 2 — survival_rl] Continuous (cmd_vx, cmd_w) U-Maze navigation + learned dwell ({iterations} iters, device={device})', flush = True)
    vec_env = SubprocUMazeVecEnv(walker_ckpt, num_envs = num_envs, horizon = horizon, seed = seed + 1000)
    eval_env = MicroDuckUMazeEnv(LearnedCommandWalker(walker_ckpt), horizon = horizon + eval_extra_steps, seed = seed + 9000)
    actor = NavActor().to(device)
    critics = nn.ModuleList([HazardCritic(dim = critic_dim, depth = critic_depth, dim_state = DIM_NAV_STATE, num_actions = DIM_CMD, pred_time_bins = horizon, dim_event = GOAL_DIM, discount_factor = gamma, temporal_geometry = True, time_loss_weight = 0.5, separation_loss_weight = 1., separation_goal_eps = goal_radius, separation_goal_dim = GOAL_DIM) for _ in range(2)]).to(device)
    fall_critics = nn.ModuleList([HazardCritic(dim = fall_critic_dim, depth = critic_depth, dim_state = DIM_NAV_STATE, num_actions = DIM_CMD, pred_time_bins = fall_horizon, condition_on_event = False, discount_factor = fall_gamma) for _ in range(2)]).to(device)

    critic_params = list(critics.parameters()) + list(fall_critics.parameters())
    critic_opt = AdamW(critic_params, lr = lr_critic, weight_decay = 1e-4)
    critic_sched = CosineAnnealingLR(critic_opt, T_max = max(1, iterations - warmup), eta_min = lr_critic * 0.2)
    extractor = PolicyExtractor(actor, specs = [ExtractionSpec(critic = tuple(critics), negate = False, weight = 1., name = 'reach_dwell'), ExtractionSpec(critic = tuple(fall_critics), negate = True, weight = 1., name = 'avoid_fall')], base_lr = lr_actor, avoid_lr_scale = avoid_lr_scale, max_grad_norm = max_grad_norm)
    log_alpha = nn.Parameter(torch.tensor(math.log(init_alpha), device = device))
    alpha_opt = AdamW([log_alpha], lr = lr_actor)

    buffer = ReplayBuffer(None, max_episodes = replay_capacity, max_timesteps = horizon + 1, fields = dict(state = ('float', DIM_NAV_STATE), action = ('float', DIM_CMD)), meta_fields = dict(fell = 'bool'), circular = True)

    def sample_nearby_cell(pos: np.ndarray, prev: np.ndarray | None = None) -> np.ndarray:
        cands = [c for c in free_cells if 0.25 <= float(np.linalg.norm(c - pos)) <= 0.72]
        if exists(prev) and len(cands) > 1:
            non_back = [c for c in cands if float(np.linalg.norm(c - prev)) > 0.35]
            if non_back and rng.random() < 0.85:
                cands = non_back
        c = cands[int(rng.integers(0, len(cands)))] if cands else free_cells[int(rng.integers(0, len(free_cells)))]
        return (c + rng.uniform(-0.06, 0.06, size = 2)).astype(np.float32)

    def relabel():
        batch = next(iter(buffer.dataloader(batch_size = min(batch_episodes, buffer.num_episodes), to_named_tuple = ('state', 'action', 'fell', '_lens'), shuffle = True)))
        states, actions, term, lens = tree_map_tensor_to_device((batch.state, batch.action[:, :-1], batch.fell, (batch.lens - 1).long()), device)
        B, T = actions.shape[:2]
        pos, t_grid, u_grid = states[..., :GOAL_DIM], torch.arange(T, device = device), torch.arange(T + 1, device = device)
        valid = lens_to_mask(lens, max_len = T)

        dist_mat = einx.subtract('b u d, b t d -> b t u d', pos, pos[:, :T]).norm(dim = -1)
        dt_mat = einx.subtract('u, t -> 1 t u', u_grid, t_grid)
        elig = and_masks((dt_mat >= 1, einx.less_equal('u, b -> b 1 u', u_grid, (lens - dwell_steps + 1).clamp(min = 1)), dist_mat > goal_radius))
        has_disp = reduce(elig, 'b t u -> b t', 'any')

        w_mat = (gamma ** dt_mat.clamp(min = 1).float()) * elig.float()
        probs = rearrange(einx.where('b t, b t u, -> b t u', has_disp, w_mat, 1.), 'b t u -> (b t) u')
        fut_u = rearrange(torch.multinomial(probs, 1), '(b t) 1 -> b t', b = B)
        fut_g = einx.get_at('b [u] d, b t -> b t d', pos, fut_u)
        rand_g = free_t[torch.randint(0, len(free_t), (B, T), device = device)] + uniform((B, T, GOAL_DIM), -0.08, 0.08, device = device)

        coin = uniform((B, T), 0., 1., device = device)
        goals = einx.where('b t, b t d, b t d -> b t d', has_disp & (coin < p_future), fut_g, einx.where('b t, b t d, b t d -> b t d', (coin >= p_future) & (coin < p_future + p_stay), pos[:, :T], rand_g))

        reach, cutoff = compute_first_dwell_time(goals, states = pos, eps = goal_radius, dwell_steps = dwell_steps, lens = lens, include_current = False)
        rem_h = einx.subtract('b, t -> b t', torch.full((B,), T, device = device), t_grid)
        cutoff = torch.where(einx.logical_and('b, b t -> b t', term, reach < 0), rem_h, cutoff)
        steps_left = einx.subtract('b, t -> b t', lens, t_grid).clamp(min = 1)
        reach_f = torch.where(einx.logical_and('b, b t -> b t', term, steps_left - 1 < fall_horizon), steps_left - 1, -1)
        cut_f = steps_left.clamp(max = fall_horizon)

        keep = and_masks((valid, cutoff > 0))
        return states[:, :T][keep], actions[keep], goals[keep], reach[keep], cutoff[keep], reach_f[keep], cut_f[keep]

    best_score, best_sd, last_ev, t0 = -1e9, None, None, time.perf_counter()

    try:
        with progress_bar(range(1, iterations + 1), desc = '[P2] Waypoint training', unit = 'it') as pbar:
            for it in pbar:
                obs = vec_env.reset([dict(random_start = (i >= num_envs // 2)) for i in range(num_envs)])
                ep_goals = np.stack([sample_nearby_cell(obs[i, :2]) for i in range(num_envs)]).astype(np.float32)
                prev_pt, stay_cnt = [obs[i, :2].copy() for i in range(num_envs)], np.zeros(num_envs, dtype = np.int64)
                ep_s, ep_a = [[obs[i].copy()] for i in range(num_envs)], [[] for _ in range(num_envs)]
                alive, ep_fell = np.ones(num_envs, dtype = bool), np.zeros(num_envs, dtype = bool)
                seg_left, seg_act = np.zeros(num_envs, dtype = np.int64), np.zeros((num_envs, DIM_CMD), dtype = np.float32)

                actor.eval()
                for _ in range(horizon):
                    if not alive.any():
                        break
                    if it <= warmup:
                        if (exp := seg_left <= 0).any():
                            n_exp = int(exp.sum())
                            seg_left[exp] = rng.integers(4, 10, size = n_exp)
                            rand_a = np.stack((rng.uniform(0.2, 1., n_exp), rng.uniform(-1., 1., n_exp)), axis = -1)
                            seg_act[exp] = np.where((rng.random(n_exp) < 0.15)[:, None], [-1., 0.], rand_a)
                        seg_left -= 1
                        acts = seg_act.copy()
                    else:
                        with torch.no_grad():
                            acts = actor.dist(cast_tensor(obs, device = device), cast_tensor(ep_goals, device = device)).sample().cpu().numpy()

                    next_obs, terms, truncs = vec_env.step(acts)
                    for i in np.flatnonzero(alive):
                        ep_a[i].append(acts[i].copy())
                        ep_s[i].append(next_obs[i].copy())
                        obs[i] = next_obs[i]
                        if float(np.linalg.norm(obs[i, :2] - ep_goals[i])) <= goal_radius:
                            stay_cnt[i] += 1
                            if stay_cnt[i] >= dwell_steps + 2:
                                ep_goals[i], prev_pt[i], stay_cnt[i] = sample_nearby_cell(obs[i, :2], prev_pt[i]), obs[i, :2].copy(), 0
                        else:
                            stay_cnt[i] = 0
                        if terms[i] or truncs[i]:
                            alive[i], ep_fell[i] = False, bool(terms[i])

                for i in range(num_envs):
                    if len(ep_a[i]) <= dwell_steps:
                        continue
                    buffer.store_episode(state = np.asarray(ep_s[i], dtype = np.float32), action = np.vstack((ep_a[i], np.zeros((1, DIM_CMD), dtype = np.float32))), fell = bool(ep_fell[i]))

                if it <= warmup or buffer.num_episodes < 8:
                    pbar.set_postfix(stage = f'warmup {min(it, warmup)}/{warmup}', eps = buffer.num_episodes)
                    continue

                cur_target_ent = max(-0.5, 0.6 - it / float(iterations))
                extractor.base_lr = cos_anneal((it - warmup) / max(1, iterations - warmup), lr_actor, lr_actor * 0.2)
                for m in (critics, fall_critics, actor):
                    m.train()
                c_losses, vals, pool = [], [], None

                for gs in range(grad_steps):
                    if not exists(pool) or divisible_by(gs, relabel_every):
                        pool = relabel()
                    if (n_rows := pool[0].shape[0]) < 16:
                        continue
                    sel = torch.randint(0, n_rows, (min(minibatch_size, n_rows),), device = device)
                    s_b, a_b, g_b, r_b, cut_b, rf_b, cf_b = (x[sel] for x in pool)

                    c_loss = sum(c(s_b, a_b, g_b, reach_event_index = r_b, horizon_cutoff = cut_b) for c in critics)
                    f_loss = sum(c(s_b, a_b, reach_event_index = rf_b, horizon_cutoff = cf_b) for c in fall_critics)
                    step_opt(critic_opt, c_loss + f_loss, critic_params, max_norm = max_grad_norm)

                    alpha = log_alpha.exp().clamp(1e-4, max_alpha)
                    with frozen(critics), frozen(fall_critics):
                        ext = extractor.step(s_b, event = g_b, entropy_coef = float(alpha.item()), entropy_fn = lambda act, st, ev: act.entropy(st, ev))
                    with torch.no_grad():
                        ent = actor.entropy(s_b, g_b).mean()
                    step_opt(alpha_opt, log_alpha.exp() * (ent - cur_target_ent))
                    c_losses.append(0.5 * c_loss.item())
                    vals.append(-ext['reach_dwell'])

                critic_sched.step()
                mean_len = float(buffer.episode_lens[:buffer.num_episodes].mean()) - 1.
                mean_loss = float(np.mean(c_losses)) if c_losses else 0.
                mean_val = float(np.mean(vals)) if vals else 0.
                postfix = dict(len = f'{mean_len:.1f}', loss = f'{mean_loss:.3f}', val = f'{mean_val:+.2f}')
                if exists(last_ev):
                    postfix.update(reach = f'{last_ev["reach"]:.0f}%', falls = f'{last_ev["falls"]:.0f}%')

                if divisible_by(it, eval_every) or it == iterations:
                    pbar.set_postfix(**postfix, stage = 'eval', refresh = True)
                    ev = eval_waypoints(eval_env, actor, user_wps, device, episodes = eval_episodes, max_steps = horizon + eval_extra_steps, show_progress = True, progress_desc = f'[P2] Eval (it {it})', progress_leave = False)
                    last_ev = ev
                    score = 2. * ev['reach'] + 2. * ev['dwell'] - 5. * ev['dist'] - 0.5 * ev['falls']
                    if score >= best_score:
                        best_score, best_sd = score, copy.deepcopy(actor.state_dict())
                    postfix.update(reach = f'{ev["reach"]:.0f}%', falls = f'{ev["falls"]:.0f}%')
                    tqdm.write(f'  [P2] it {it:3d}/{iterations} | len={mean_len:4.1f} | loss={mean_loss:.3f} | val={mean_val:+.2f} | Waypoints: reach={ev["reach"]:5.1f}% dwell={ev["dwell"]:4.1f} dist={ev["dist"]:.2f}m falls={ev["falls"]:4.1f}% | {time.perf_counter() - t0:5.1f}s')
                pbar.set_postfix(**postfix)
    finally:
        vec_env.close()

    if exists(best_sd):
        actor.load_state_dict(best_sd)
    out_dir.mkdir(parents = True, exist_ok = True)
    torch.save(dict(actor = actor.state_dict(), walker_ckpt = str(walker_ckpt), waypoints = user_wps.tolist()), out_dir / 'microduck_umaze_e2e.pt')
    vid = (out_dir / 'microduck_umaze_waypoints.mp4') if render_video else None
    final = eval_waypoints(eval_env, actor, user_wps, device, episodes = final_eval_episodes, max_steps = horizon + eval_extra_steps, video_path = vid, show_progress = True)
    vid_msg = f' | video -> {vid}' if exists(vid) else ''
    print(f'\n[Final E2E ({final_eval_episodes} eps)] reach={final["reach"]:.1f}% | dwell={final["dwell"]:.1f} steps | dist={final["dist"]:.3f}m | falls={final["falls"]:.1f}%{vid_msg}', flush = True)
    return final

# main

def main(
    phase1_iters: int = 240, phase2_iters: int = 100,
    phase1_ckpt: str | None = None, eval_ckpt: str | None = None, waypoints: str | None = None,
    video_dir: str = 'videos/microduck_umaze_e2e',
    eval_episodes: int = 8, eval_max_steps: int = 95, render_video: bool = True, seed: int = 0, device: str | None = None,
):
    t_all = time.perf_counter()
    phase1_ckpt, eval_ckpt, waypoints, device = (v if (exists(v) and len(v) > 0) else None for v in (phase1_ckpt, eval_ckpt, waypoints, device))
    dev, out, user_wps = select_device(device), Path(video_dir), parse_waypoints(waypoints)
    out.mkdir(parents = True, exist_ok = True)

    if exists(eval_ckpt):
        saved = torch.load(eval_ckpt, map_location = dev, weights_only = False)
        eval_env = MicroDuckUMazeEnv(LearnedCommandWalker(Path(default(phase1_ckpt, saved['walker_ckpt']))), horizon = eval_max_steps, seed = seed + 9000)
        actor = NavActor().to(dev)
        actor.load_state_dict(saved['actor'])
        vid = (out / 'microduck_umaze_waypoints.mp4') if render_video else None
        final = eval_waypoints(eval_env, actor, user_wps, dev, episodes = eval_episodes, max_steps = eval_max_steps, video_path = vid, show_progress = True)
        vid_msg = f' | video -> {vid}' if exists(vid) else ''
        print(f'Eval ({eval_ckpt}) | reach={final["reach"]:.1f}% | dwell={final["dwell"]:.1f} | dist={final["dist"]:.3f}m | falls={final["falls"]:.1f}%{vid_msg}', flush = True)
        return

    walker_ckpt = Path(default(phase1_ckpt, out / 'supermimic_cmd_walker.pt'))
    if not (exists(phase1_ckpt) and walker_ckpt.exists()):
        train_phase1_walker(walker_ckpt, iterations = phase1_iters, render_video = render_video, seed = seed + 42, device = dev)
    else:
        print(f'[Phase 1] Reusing learned command walker: {walker_ckpt}', flush = True)

    train_phase2_umaze(walker_ckpt, out, user_wps, iterations = phase2_iters, render_video = render_video, seed = seed, device = dev)
    print(f'[Total E2E Wall-Clock Time] {time.perf_counter() - t_all:.1f}s', flush = True)

if __name__ == '__main__':
    fire.Fire(main)
