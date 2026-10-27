#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">= 3.10"
# dependencies = [
#     "env-ssl-wrapper>=0.5.0",
#     "fire",
#     "gymnasium[box2d]",
#     "imageio",
#     "imageio-ffmpeg",
#     "mean-conc-beta",
#     "memmap-replay-buffer",
#     "numpy",
#     "survival-rl",
# ]
# ///

from __future__ import annotations
from math import log
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
import gymnasium as gym
import einx
from einops import rearrange, repeat

from env_ssl_wrapper import ActionChunkWrapper, evaluate_actor
from lunar_utils import BoundsWrapper
from mean_conc_beta import Beta
from memmap_replay_buffer import ReplayBuffer
from survival_rl import (
    DwellCurriculum,
    HazardCriticCompetitive,
    ExtractionSpec,
    PolicyExtractor,
    compute_first_dwell_time
)
from torch_einops_utils import cast_tensor, lens_to_mask, tree_map_tensor_to_device
from torch_einops_utils.shape import size
from x_mlps_pytorch import MLP

# helpers

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

def schedule_value(schedule, step):
    for until, value in schedule:
        if step <= until:
            return value
    return schedule[-1][1]

def print_stats(iteration, *fields):
    print(' | '.join((f'iteration {iteration:4d}', *fields)), flush = True)

# state pool for visited states

class StatePool:
    def __init__(self, dim, max_size = 4096, device = None):
        self.data = torch.zeros(max_size, dim, device = device)
        self.ptr = self.size = 0

    def add(self, x):
        x = rearrange(cast_tensor(x, device = self.data.device)[..., :size(self.data, '... [d]')], '... d -> (...) d')
        n = min(len(x), len(self.data))
        idx = (self.ptr + torch.arange(n, device = self.data.device)) % len(self.data)
        self.data[idx] = x[-n:]
        self.ptr = (self.ptr + n) % len(self.data)
        self.size = min(self.size + n, len(self.data))

    def sample(self, n):
        if self.size == 0:
            return self.data.new_zeros(n, size(self.data, '... [d]'))
        return self.data[torch.randint(self.size, (n,), device = self.data.device)]

# actor

class Actor(nn.Module):
    def __init__(self, dim_state, dim_goal, dim_action, dim_hidden = 256, chunk_len = 2, init_conc = 4.):
        super().__init__()
        self.dim_goal, self.chunk_len, self.dim_action = dim_goal, chunk_len, dim_action
        self.net = MLP(dim_state + dim_goal, dim_hidden, dim_hidden, 2 * dim_action * chunk_len, activation = nn.SiLU())
        self.beta = Beta(bounds = (-1., 1.), init_conc = init_conc, detach_entropy_mean = True)

    def dist(self, state, goal = None):
        if not exists(goal):
            goal = torch.zeros(self.dim_goal, device = state.device)

        if goal.ndim == 1:
            goal = repeat(goal, 'd -> b d', b = size(state, '[b] ...'))

        x = torch.cat((state, goal[..., :self.dim_goal]), dim = -1)
        logits = rearrange(self.net(x), '... (c d p) -> ... c d p', c = self.chunk_len, d = self.dim_action, p = 2)
        return self.beta(logits)

    def forward(self, state, goal = None):
        dist = self.dist(state, goal)
        actions = dist.rsample() if self.training else dist.mean  # sample for extraction, mean at eval
        return rearrange(actions, 'b ... -> b (...)')

# main

def main(
    seed = 0,
    horizon = 500,
    num_envs = 16,
    batch_episodes = 8,
    replay_buffer_size = 256,
    state_pool_size = 4096,
    dim_state = 8, dim_goal = 6, dim_action = 2,
    chunk_len = 2,
    dim_hidden = 256, depth = 2,
    init_conc = 4.,
    init_alpha = 0.02, min_alpha = 0.001, max_alpha = 0.2,
    max_grad_norm = 1.,
    grad_steps = 16,
    iterations = 3500,
    eval_every = 25, video_every = 50, checkpoint_every = 100,
    warmup = 3,
    target_return = 20., landed_score_threshold = 50.,
    trajectory_dwell = 1, k_max = 16,
    dwell_curriculum = True,
    dwell_std_fraction = 0.5,
    dwell_ema_beta = 0.99,
    dwell_null_prob = 0.,
    eps = 0.35, gamma = 0.99,
    lr_actor = 3e-4, lr_critic = 1e-3,
    p_base = 0.40, p_trajectory = 0.40, p_random = 0.10, collect_base_prob = 0.8,
    mode = 'goal',                # goal | crash | both
    crash_weight = 1.0, crash_lr_scale = 0.1, smoothness_weight = 0.0,
    num_eval_episodes = 10,
    epsilon_schedule = ((100, 0.25), (400, 0.1), (1500, 0.05), (3500, 0.02)),
    entropy_schedule = ((300, -1.0), (800, -1.5), (2000, -2.0), (3500, -2.5)),
    video_dir = 'videos',
    record_video = True,
    resume = False,
    checkpoint_file = 'lunar_checkpoint.pt',
    device = ''
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device(device or ('mps' if torch.backends.mps.is_available() else 'cpu'))

    assert mode in ('goal', 'crash', 'both')
    use_goal, use_crash = mode in ('goal', 'both'), mode in ('crash', 'both')

    assert divisible_by(horizon, chunk_len)
    chunk_horizon = horizon // chunk_len
    gamma_chunk = gamma ** chunk_len

    curriculum = DwellCurriculum(
        scale = k_max,
        beta = dwell_ema_beta,
        std_fraction = dwell_std_fraction,
        null_prob = dwell_null_prob,
        device = device
    )

    event_dim = dim_goal + curriculum.dwell_feature_dim

    actor = Actor(dim_state, dim_goal, dim_action, dim_hidden, chunk_len, init_conc).to(device)

    critic = HazardCriticCompetitive(
        dim = dim_hidden,
        depth = depth,
        dim_state = dim_state,
        num_actions = dim_action * chunk_len,
        pred_time_bins = chunk_horizon,
        dim_event = event_dim,
        discount_factor = gamma_chunk,
        actor_event_kwarg = 'goal'
    ).to(device) if use_goal else None

    # separate state-only hazard critic over crash terminals

    critic_crash = HazardCriticCompetitive(
        dim = dim_hidden,
        depth = depth,
        dim_state = dim_state,
        num_actions = dim_action * chunk_len,
        pred_time_bins = chunk_horizon,
        discount_factor = gamma_chunk,
        condition_on_event = False,
        actor_event_kwarg = 'goal'
    ).to(device) if use_crash else None

    critic_optim = AdamW(critic.parameters(), lr = lr_critic) if exists(critic) else None
    crash_optim = AdamW(critic_crash.parameters(), lr = lr_critic) if exists(critic_crash) else None

    specs = []

    if exists(critic):
        specs.append(ExtractionSpec(critic, negate = False, name = 'goal'))

    if exists(critic_crash):
        crash_lr = lr_actor if mode == 'crash' else None
        specs.append(ExtractionSpec(critic_crash, negate = True, name = 'crash', lr = crash_lr, weight = crash_weight))

    if smoothness_weight > 0.:
        def to_chunk(actions):
            return rearrange(actions, 'b (c d) -> b c d', c = chunk_len, d = dim_action)

        def smoothness_loss(actions, states, event):
            if size(actions, 'b [c] d') < 2:
                return actions.new_zeros(())

            return ((actions[..., 1:, :] - actions[..., :-1, :]) ** 2).mean()

        specs.append(ExtractionSpec(
            loss_fn = smoothness_loss,
            action_adapter = to_chunk,
            weight = smoothness_weight,
            name = 'smooth'
        ))

    extractor = PolicyExtractor(
        actor,
        specs,
        actor_event_kwarg = 'goal',
        base_lr = lr_actor,
        avoid_lr_scale = crash_lr_scale,
        max_grad_norm = max_grad_norm
    )

    log_alpha = nn.Parameter(torch.tensor(log(init_alpha), device = device))
    alpha_optim = AdamW([log_alpha], lr = lr_actor)

    temp_dir = tempfile.TemporaryDirectory()
    buffer = ReplayBuffer(
        temp_dir.name,
        max_episodes = replay_buffer_size,
        max_timesteps = chunk_horizon,
        fields = dict(obs = ('float', dim_state), action = ('float', dim_action * chunk_len), next_obs = ('float', dim_state), crashed = ('float', 1)),
        circular = True,
        overwrite = True
    )

    def make_env(**kwargs):
        env = gym.make('LunarLanderContinuous-v3', **kwargs)

        # bounds are part of the adverse event, so they only apply with a crash critic

        if use_crash:
            env = BoundsWrapper(env)

        return ActionChunkWrapper(env, chunk_len = chunk_len, reward_mode = 'chunk')

    envs = [make_env() for _ in range(num_envs)]
    eval_env = make_env(render_mode = 'rgb_array')

    base_goal = torch.zeros(dim_goal, device = device)
    state_pool = StatePool(dim = dim_goal, max_size = state_pool_size, device = device)
    stats = dict()

    # evaluation

    def evaluate(video_path = None, episodes = num_eval_episodes):
        stats = evaluate_actor(actor, eval_env, episodes = episodes, max_steps = chunk_horizon, seed = seed, goal = base_goal, video_path = video_path)
        return stats.mean, stats.lengths.mean().item()

    # collect episodes

    def collect(epsilon, warmup = False):
        obs = [env.reset()[0] for env in envs]
        state_pool.add(np.stack(obs))

        trajs = [dict(obs = [], action = [], next_obs = [], score = 0., inside = 0, runs = 0, was_inside = False) for _ in range(num_envs)]
        active = list(range(num_envs))
        lengths, scores, landed = [], [], 0

        is_base = rearrange(torch.rand(num_envs, device = device) < collect_base_prob, 'b -> b 1')
        env_goals = torch.where(is_base, base_goal, state_pool.sample(num_envs))

        while active:
            batch = np.stack([obs[i] for i in active])
            states = cast_tensor(batch, device = device)
            state_pool.add(states)

            in_goal = (states[..., :dim_goal] - base_goal).norm(dim = -1) <= eps

            if warmup:
                actions = torch.empty(len(active), chunk_len, dim_action, device = device).uniform_(-1., 1.)
            else:
                with torch.no_grad():
                    actions = actor.dist(states, env_goals[active]).sample()
                    is_random = rearrange(torch.rand(len(active), device = device) < epsilon, 'b -> b 1 1')
                    actions = torch.where(is_random, torch.empty_like(actions).uniform_(-1., 1.), actions)

            in_goal_list = in_goal.tolist()
            actions_np = actions.cpu().numpy()

            for j, i in enumerate(list(active)):
                t, act = trajs[i], actions_np[j]
                is_inside = in_goal_list[j]

                if is_inside:
                    t['inside'] += 1
                    t['runs'] += not t['was_inside']

                t['was_inside'] = is_inside

                next_o, reward, terminated, truncated, info = envs[i].step(act[None])
                chunk_rewards = np.asarray(info.get('chunk_rewards', [reward]))
                chunk_r = float(np.sum(chunk_rewards))

                t['obs'].append(batch[j])
                t['action'].append(rearrange(act, 'c d -> (c d)'))
                t['next_obs'].append(np.asarray(next_o, dtype = np.float32))
                t['score'] += chunk_r
                obs[i] = next_o

                if terminated or truncated or len(t['obs']) >= chunk_horizon:
                    is_crash = bool(terminated and chunk_rewards[-1] < 0.)

                    buffer.store_episode(
                        obs = np.stack(t['obs']),
                        action = np.stack(t['action']),
                        next_obs = np.stack(t['next_obs']),
                        crashed = np.full((len(t['obs']),), float(is_crash), dtype = np.float32)
                    )

                    landed += int(terminated and t['score'] > landed_score_threshold)
                    lengths.append(len(t['obs']))
                    scores.append(t['score'])
                    active.remove(i)

        stats['collect_return'] = float(np.mean(scores))
        stats['collect_len'] = float(np.mean(lengths))
        stats['landed'] = landed
        dwells = np.array([t['inside'] / max(t['runs'], 1) for t in trajs], dtype = np.float32)

        stats['dwells'] = dwells
        stats['achieved'] = float(dwells.mean())

    # relabel

    def relabel(obs, action, next_obs, crashed, lens, dwell):
        batch, timesteps = size(obs, '[b] ...'), size(obs, 'b [t] d')
        lens = lens.long()
        times = torch.arange(timesteps, device = device)
        positions = obs[..., :dim_goal]
        next_positions = next_obs[..., :dim_goal]

        time_delta = rearrange(times, 'i -> 1 i') - rearrange(times, 'j -> j 1')
        weights = (gamma_chunk ** time_delta.clamp(min = 0.)).masked_fill(time_delta < 1, 0.)
        weights = weights + (weights.sum(-1, keepdim = True) <= 0.) / timesteps
        future_idx = torch.multinomial(weights, 1)[:, 0]
        future_idx = repeat(future_idx, 't -> b t', b = batch).clamp(max = (lens - 1).clamp(min = 0)[:, None])

        trajectory_goal = einx.get_at('b [t] d, b q -> b q d', next_positions, future_idx)

        valid = lens_to_mask(lens, timesteps)

        random_idx = torch.randint(timesteps, (batch, timesteps), device = device).clamp(max = (lens - 1).clamp(min = 0)[:, None])
        random_goal = einx.get_at('b [t] d, b q -> b q d', positions, random_idx)

        coin = torch.rand(batch, timesteps, device = device)
        is_base = coin < p_base
        is_trajectory = (coin >= p_base) & (coin < p_base + p_trajectory)
        is_random = (coin >= p_base + p_trajectory) & (coin < p_base + p_trajectory + p_random)

        is_base_mask, is_traj_mask, is_rand_mask = (rearrange(c, 'b t -> b t 1') for c in (is_base, is_trajectory, is_random))

        goal = torch.where(is_base_mask, base_goal,
               torch.where(is_traj_mask, trajectory_goal,
               torch.where(is_rand_mask, random_goal, positions)))

        dwell_steps = torch.where(is_base, dwell, trajectory_dwell)

        reach_index, cutoff = compute_first_dwell_time(goal, next_states = next_positions, eps = eps, dwell_steps = dwell_steps, lens = lens)
        cutoff = torch.where(is_base & (reach_index < 0), chunk_horizon - times, cutoff)

        reached = reach_index >= 0
        stats['event_rate'] = (reached & valid).float().sum().item() / valid.sum().clamp(min = 1).item()
        stats['hit_time'] = reach_index[reached & valid].float().mean().item() if (reached & valid).any() else -1.

        dwell_feature = torch.where(
            is_base_mask,
            torch.full_like(goal[..., :1], float(dwell)),
            torch.full_like(goal[..., :1], float(trajectory_dwell))
        )

        event = curriculum.featurize(goal, dwell_feature)

        # crash critic labels - time to the adverse terminal, censored otherwise

        crashed_ep = rearrange(crashed, 'b t 1 -> b t')[:, 0] > 0.5
        remaining = (lens - 1)[:, None] - times
        crash_reach = torch.where(crashed_ep[:, None], remaining, -torch.ones_like(remaining))
        crash_cutoff = lens[:, None] - times

        return tuple(t[valid] for t in (obs, action, event, reach_index, cutoff, crash_reach, crash_cutoff))

    # update

    def entropy_fn(actor, states, event):
        return actor.dist(states, event).entropy().sum(dim = (-1, -2))

    def update(obs, action, next_obs, crashed, lens, dwell, target_entropy):
        obs, action, next_obs, crashed, lens = tree_map_tensor_to_device((obs, action, next_obs, crashed, lens), device)
        states, actions, events, reach_index, cutoff, crash_reach, crash_cutoff = relabel(obs, action, next_obs, crashed, lens, dwell)

        critic_loss = None

        if exists(critic):
            critic_loss = critic(states, actions, events, reach_event_index = reach_index, horizon_cutoff = cutoff)
            critic_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            critic_optim.step()
            critic_optim.zero_grad()

        crash_loss = None

        if exists(critic_crash):
            crash_loss = critic_crash(states, actions, reach_event_index = crash_reach.long(), horizon_cutoff = crash_cutoff.long())
            crash_loss.backward()
            nn.utils.clip_grad_norm_(critic_crash.parameters(), max_grad_norm)
            crash_optim.step()
            crash_optim.zero_grad()

        # crash-only extraction keeps the actor's goal context fixed, so eval matches train

        actor_event = base_goal if mode == 'crash' else events

        dist = actor.dist(states, actor_event)
        entropy = dist.entropy().sum(dim = (-1, -2))
        alpha = log_alpha.exp()

        mean_chunk = dist.mean
        stats['mean_jerk'] = 0.

        if chunk_len > 1:
            stats['mean_jerk'] = ((mean_chunk[..., 1:, :] - mean_chunk[..., :-1, :]) ** 2).mean().item()

        actor_losses = extractor.step(
            states,
            event = actor_event,
            entropy_coef = alpha.detach(),
            entropy_fn = entropy_fn
        )

        # clear critic grads induced by extraction

        if exists(critic_optim):
            critic_optim.zero_grad()
        if exists(crash_optim):
            crash_optim.zero_grad()

        alpha_loss = (alpha * (entropy.detach() - target_entropy)).mean()
        alpha_loss.backward()
        alpha_optim.step()
        alpha_optim.zero_grad()

        log_alpha.data.clamp_(min = log(min_alpha), max = log(max_alpha))

        stats['alpha'] = alpha.item()
        stats['entropy'] = entropy.mean().item()

        return critic_loss.item() if exists(critic_loss) else 0., crash_loss.item() if exists(crash_loss) else 0., actor_losses

    start_iteration, best_score = 1, -float('inf')
    video_dir, ckpt_path = Path(video_dir), Path(checkpoint_file)
    video_dir.mkdir(parents = True, exist_ok = True)

    def save_checkpoint(path):
        torch.save(dict(
            actor = actor.state_dict(),
            critic = critic.state_dict() if exists(critic) else None,
            critic_crash = critic_crash.state_dict() if exists(critic_crash) else None,
            log_alpha = log_alpha,
            iteration = iteration,
            best_score = best_score
        ), path)

    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location = device)
        actor.load_state_dict(ckpt['actor'])

        if exists(critic) and exists(ckpt.get('critic')):
            critic.load_state_dict(ckpt['critic'])

        if exists(critic_crash) and exists(ckpt.get('critic_crash')):
            critic_crash.load_state_dict(ckpt['critic_crash'])

        log_alpha.data.copy_(ckpt['log_alpha'].data)
        start_iteration, best_score = ckpt.get('iteration', 0) + 1, ckpt.get('best_score', -float('inf'))
        print(f'resumed from {checkpoint_file} at {start_iteration} (best: {best_score:.1f})')

    target_length = horizon * 0.9
    eval_return, eval_length = evaluate()
    score = eval_length if mode == 'crash' else eval_return
    print(f'mode {mode} | initial eval | return {eval_return:.1f} | length {eval_length:.0f}', flush = True)

    for iteration in range(start_iteration, iterations + 1):
        epsilon = schedule_value(epsilon_schedule, iteration)
        target_entropy = schedule_value(entropy_schedule, iteration) * chunk_len

        collect(epsilon, warmup = iteration <= warmup)

        dwell = curriculum.update(stats['dwells']) if dwell_curriculum else 1

        loader = buffer.dataloader(batch_size = batch_episodes, to_named_tuple = ('obs', 'action', 'next_obs', 'crashed', '_lens'), shuffle = True)
        losses = [update(batch.obs, batch.action, batch.next_obs, batch.crashed, batch.lens, dwell, target_entropy) for _, batch in zip(range(grad_steps), loader)]

        if divisible_by(iteration, eval_every) or iteration == iterations:
            save_video = record_video and (divisible_by(iteration, video_every) or iteration == iterations)
            video_path = f'{video_dir}/eval_iter_{iteration:04d}.mp4' if save_video else None
            eval_return, eval_length = evaluate(video_path = video_path)
            score = eval_length if mode == 'crash' else eval_return

            critic_loss = np.mean([loss[0] for loss in losses])
            crash_loss = np.mean([loss[1] for loss in losses])
            goal_actor = np.mean([loss[2].get('goal', 0.) for loss in losses])
            crash_actor = np.mean([loss[2].get('crash', 0.) for loss in losses])
            smooth_actor = np.mean([loss[2].get('smooth', 0.) for loss in losses])

            print_stats(
                iteration,
                f'mode {mode}',
                f'dwell {dwell:2d}',
                f'[achieved {stats["achieved"]:.1f} | mean {curriculum.mean:.1f} | std {curriculum.std:.1f}]',
                f'[critic {critic_loss:.4f} | crash {crash_loss:.4f}]',
                f'[goal actor {goal_actor:7.2f} | crash actor {crash_actor:7.2f} | smooth {smooth_actor:.4f}]',
                f'jerk {stats["mean_jerk"]:.4f}',
                f'[alpha {stats["alpha"]:.3f} | ent {stats["entropy"]:.2f}]',
                f'coll ret {stats["collect_return"]:.1f}',
                f'len {stats["collect_len"]:.0f}',
                f'landed {stats["landed"]:2d}',
                f'[ev {stats["event_rate"]:.3f} | hit {stats["hit_time"]:.1f}]',
                f'[eval return {eval_return:.1f} | eval len {eval_length:.0f}]'
            )

            if score > best_score:
                best_score = score
                save_checkpoint('lunar_best.pt')
                if record_video:
                    evaluate(video_path = f'{video_dir}/best_{mode}.mp4', episodes = 1)

            if divisible_by(iteration, checkpoint_every):
                save_checkpoint(checkpoint_file)

            if score >= (target_length if mode == 'crash' else target_return):
                break

    for env in (*envs, eval_env):
        env.close()
    temp_dir.cleanup()

    if mode == 'crash':
        assert eval_length >= target_length, f'expected long episodes, final eval length: {eval_length:.1f}'
        print(f'crash avoidance survived with survival RL (eval length: {eval_length:.1f})')
    else:
        assert eval_return >= target_return, f'expected lunar lander to land, final eval return: {eval_return:.1f}'
        print(f'lunar lander landed with survival RL (eval return: {eval_return:.1f})')

if __name__ == '__main__':
    import fire
    fire.Fire(main)
