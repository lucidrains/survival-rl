from __future__ import annotations
from math import log
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import (
    logsigmoid,
    binary_cross_entropy_with_logits,
    huber_loss
)
from torch.nn import Module, Linear, SiLU

import einx
from einops import rearrange

from torch_einops_utils import (
    lens_to_mask,
    masked_sum,
    pad_left_at_dim,
    pad_right_ndim_to,
    exclusive_cumsum,
    reverse_cumsum,
    safe_cat
)
from torch_einops_utils.shape import size

from x_mlps_pytorch import (
    MLP,
    ResidualNormedMLP,
    AttnResidualNormedMLP
)

from survival_rl.extraction import (
    DEFAULT_EVENT_KWARGS,
    extract_policy as extract_policy_from
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

# bellman bootstrap on censored transitions

# per bin hazards (b h) -> event pmf (b h + 1), tail bucket holds the mass past the horizon

def hazard_logits_to_event_probs(logits):
    log_hazard, log_survival = logsigmoid(logits), logsigmoid(-logits)
    event_probs = (log_hazard + exclusive_cumsum(log_survival, dim = -1)).exp()
    tail = log_survival.sum(dim = -1, keepdim = True).exp()
    return safe_cat((event_probs, tail), dim = -1)

# nll of the per bin hazards against a soft event pmf, one bin per logit

def soft_target_nll(logits, target_probs):
    event_target = target_probs[..., :-1]
    survival_target = reverse_cumsum(target_probs, dim = -1)[..., 1:]
    return -(event_target * logsigmoid(logits) + survival_target * logsigmoid(-logits)).sum(dim = -1)

# shift event times right by steps, folding the overflow past the horizon into the tail bucket

def shift_event_probs(probs, steps):
    num_bins = size(probs, '... [h]') - 1

    steps = torch.as_tensor(steps, device = probs.device)
    indices = einx.add('h, ... -> ... h', torch.arange(num_bins, device = probs.device), -steps)

    event_probs = probs[..., :num_bins]
    shifted = event_probs.gather(-1, indices.clamp(min = 0)).masked_fill(indices < 0, 0.)

    overflow = (event_probs.sum(dim = -1) - shifted.sum(dim = -1)).clamp(min = 0.)
    return safe_cat((shifted, probs[..., -1:] + overflow[..., None]), dim = -1)

# first time the trajectory dwells at the goal

def compute_first_dwell_time(
    goal,               # (..., num_queries, dim)
    states = None,      # (..., num_steps + 1, dim) - states the actions were taken from
    next_states = None, # (..., num_steps, dim) - post-action states (s_1, s_2, ...)
    eps = 0.25,
    dwell_steps = 1,    # int or tensor of dwell steps
    lens = None,        # int or tensor of trajectory lengths
    include_current = False,
    already_reached_eps = None
):
    """
    computes the first index the trajectory dwells at the goal
    one of states or next_states must be given

    returns the reach index (-1 if never reached) and the cutoff, both (..., num_queries)
    """
    assert exists(states) or exists(next_states), 'either states or next_states must be given'

    if not exists(next_states):
        next_states = states[..., 1:, :]

    device = goal.device
    num_queries, num_steps = size(goal, '... q d -> q'), size(next_states, '... t d -> t')

    # whether each post-action state lies within eps of each goal

    inside = einx.subtract('... q d, ... t d -> ... q t d', goal, next_states).norm(dim = -1) <= eps

    # dwell steps and lengths as tensor padded to match dimensions

    lens = default(lens, num_steps)
    lens = torch.as_tensor(lens, device = device)
    lens = pad_right_ndim_to(lens, inside.ndim - 1)
    padded_lens = pad_right_ndim_to(lens, inside.ndim)

    k = torch.as_tensor(dwell_steps, device = device)
    k = pad_right_ndim_to(k, inside.ndim - 1)
    padded_k = pad_right_ndim_to(k, inside.ndim)

    # mask out post-action states past sequence length

    u = torch.arange(num_steps, device = device)
    times = torch.arange(num_queries, device = device)

    inside = inside & (u < padded_lens)

    # cumulative sum for sliding window count of in-goal states

    counts = pad_left_at_dim(inside.int().cumsum(dim = -1), 1)

    valid_window = (u + padded_k) <= padded_lens
    end_idx = (u + padded_k).clamp(max = num_steps).expand_as(inside)

    sum_window = counts.gather(-1, end_idx) - counts[..., :-1]
    dwell = valid_window & (sum_window == padded_k)

    # first dwell window starting at or after each transition

    candidate = dwell & (u >= rearrange(times, 'q -> q 1'))

    reached = candidate.any(dim = -1)
    first_start = candidate.long().argmax(dim = -1)

    reach_index = torch.where(reached, first_start - times, -1)

    cutoff = lens - k + 1 - times
    cutoff = cutoff.clamp(min = 0).expand_as(reach_index)

    if not include_current:
        return reach_index, cutoff

    already_reached_eps = default(already_reached_eps, eps)

    if exists(states):
        current_states = states[..., :num_queries, :]
        already_reached = (goal - current_states).norm(dim = -1) <= already_reached_eps
    else:
        already_reached = torch.zeros_like(reach_index, dtype = torch.bool)

    reach_index = torch.where(already_reached, -1, reach_index)

    return reach_index, cutoff, already_reached

# temporal geometry

def safe_distance(a, b):
    return (einx.sum('... d -> ...', (a - b) ** 2) + 1e-12).sqrt()

def safe_cdist(a, b):
    diffs = einx.subtract('i d, j d -> i j d', a, b)
    return (einx.sum('i j d -> i j', diffs ** 2) + 1e-12).sqrt()

def euclidean_reached(eps, dim = None):
    def fn(state, goal):
        if exists(dim):
            state, goal = state[..., :dim], goal[..., :dim]
        return safe_distance(state, goal) <= eps
    return fn

class TemporalGeometry(Module):
    def __init__(
        self,
        *,
        dim,
        dim_state,
        dim_action,
        dim_event,
        pred_time_bins,
        depth = 2,
        goal_encoder = None,
        predict_already_reached = False
    ):
        super().__init__()

        hidden = (dim,) * depth

        self.state_action_encoder = MLP(dim_state + dim_action, *hidden, dim, activation = SiLU())
        self.goal_encoder = default(goal_encoder, MLP(dim_event, *hidden, dim, activation = SiLU()))
        self.hazard_head = MLP(dim * 2, *hidden, pred_time_bins, activation = SiLU())
        self.onset_head = Linear(dim * 2, 1) if predict_already_reached else None

    def forward(self, state, encoded_action, goal):
        phi = self.state_action_encoder(torch.cat((state, encoded_action), dim = -1))
        psi = self.goal_encoder(goal)

        features = torch.cat((phi, psi), dim = -1)
        logits = self.hazard_head(features)
        distance = safe_distance(phi, psi)
        logit0 = self.onset_head(features).squeeze(-1) if exists(self.onset_head) else None

        return logits, phi, psi, distance, logit0

def masked_mean(losses, mask):
    return (losses * mask).sum() / mask.sum().clamp(min = 1.)

def temporal_distance_loss(distance, reach_event_index, horizon_cutoff, kappa, delta = 1., already_reached = None):
    # reach indexes next states, so reach 0 is tau = 1

    reached = (reach_event_index >= 0) & (reach_event_index < horizon_cutoff)

    if already_reached is not None:
        reached = reached & ~already_reached

    residual = distance - kappa * (reach_event_index.float() + 1.)
    return masked_mean(huber_loss(residual, torch.zeros_like(residual), delta = delta, reduction = 'none'), reached)

def separation_loss(phi, psi, goal, reach_event_index, horizon_cutoff, kappa, horizon, goal_eps = 0., goal_dim = None, already_reached = None):
    # censored goals and mismatched cross-batch goals are at least kappa * horizon away

    reached = (reach_event_index >= 0) & (reach_event_index < horizon_cutoff)

    if already_reached is None:
        already_reached = torch.zeros_like(reached)

    reached = reached & ~already_reached
    censored = ~reached & ~already_reached
    margin = kappa * horizon

    own = (margin - safe_distance(phi, psi)).clamp(min = 0.)

    batch = size(phi, '[b] ...')
    index = torch.arange(batch, device = phi.device)
    mismatched = index[:, None] != index[None, :]

    if exists(goal_dim):
        goal = goal[..., :goal_dim]

    if goal_eps > 0.:
        mismatched = mismatched & (safe_cdist(goal, goal) > goal_eps)

    cross = (margin - safe_cdist(phi, psi)).clamp(min = 0.)

    numerator = (own * censored).sum() + (cross * mismatched).sum()
    denominator = censored.sum() + mismatched.sum()

    return numerator / denominator.clamp(min = 1.)

# outputs

class CriticOutput(NamedTuple):
    logits: Tensor
    log_survival: Tensor
    logit0: Tensor | None = None

class CriticLosses(NamedTuple):
    total: Tensor
    hazard: Tensor
    time: Tensor
    separation: Tensor

# classes

class HazardCritic(Module):
    def __init__(
        self,
        *,
        dim,
        depth,
        dim_state,
        num_actions,
        pred_time_bins,
        dim_action = None,
        dim_event = None,
        dim_event_encoded = None,
        encode_event = True,
        event_encoder = None,
        actor_event_kwarg = DEFAULT_EVENT_KWARGS,
        actor_signature_fn = None,
        condition_on_event = True,
        attn_residual = True,
        discount_factor = 0.99,
        temporal_geometry = False,
        time_loss_weight = 0.,
        separation_loss_weight = 0.,
        separation_goal_eps = 0.,
        separation_goal_dim = None,
        predict_already_reached = False,
        already_reached_fn = None
    ):
        super().__init__()

        self.actor_event_kwarg = actor_event_kwarg
        self.actor_signature_fn = actor_signature_fn
        self.condition_on_event = condition_on_event

        temporal_geometry = temporal_geometry or time_loss_weight > 0. or separation_loss_weight > 0.

        if not condition_on_event and temporal_geometry:
            raise ValueError('temporal geometry requires an event-conditioned critic')

        if not condition_on_event and exists(event_encoder):
            raise ValueError('event encoder requires an event-conditioned critic')

        if not condition_on_event and predict_already_reached:
            raise ValueError('already-reached prediction requires an event-conditioned critic')

        self.temporal_geometry = temporal_geometry
        self.has_time_loss = time_loss_weight > 0.
        self.has_separation_loss = separation_loss_weight > 0.
        self.time_loss_weight = time_loss_weight
        self.separation_loss_weight = separation_loss_weight
        self.separation_goal_eps = separation_goal_eps
        self.separation_goal_dim = separation_goal_dim
        self.already_reached_fn = already_reached_fn

        mlp_klass = AttnResidualNormedMLP if attn_residual else ResidualNormedMLP

        dim_action = default(dim_action, dim // 2)

        self.action_encoder = MLP(num_actions, dim_action, dim_action)

        # encode event / goal before film, rather than a linear projection

        if condition_on_event:
            dim_event = default(dim_event, dim_state)

            if exists(event_encoder):
                encode_event = True
            elif encode_event or temporal_geometry:
                event_encoder = MLP(dim_event, dim, dim, activation = SiLU())

        if temporal_geometry:
            self.temporal = TemporalGeometry(
                dim = dim,
                dim_state = dim_state,
                dim_action = dim_action,
                dim_event = dim_event,
                pred_time_bins = pred_time_bins,
                depth = depth,
                goal_encoder = event_encoder,
                predict_already_reached = predict_already_reached
            )
        else:
            mlp_kwargs = dict(
                dim_in = dim_state + dim_action,
                dim = dim,
                depth = depth
            )

            if condition_on_event:
                mlp_kwargs.update(
                    film = True,
                    cond_dim = default(dim_event_encoded, dim if encode_event else dim_event),
                    cond_encoder = event_encoder
                )

            if not attn_residual:
                mlp_kwargs['residual_every'] = next(e for e in (4, 3, 2, 1) if depth % e == 0)

            self.mlp = mlp_klass(**mlp_kwargs)

            self.pred_time_bins = Linear(dim, pred_time_bins)
            self.pred_already_reached = Linear(dim, 1) if predict_already_reached else None

        self.num_time_bins = pred_time_bins

        self.register_buffer('times', torch.arange(pred_time_bins))

        # distance is measured in units of the discount horizon

        self.kappa = -log(discount_factor)

        # calculate log discount factors upfront

        self.register_buffer('log_discounts', torch.arange(pred_time_bins) * log(discount_factor))

    def extract_policy(
        self,
        actor,
        state,
        event = None,
        negate = False,
        actor_event_kwarg = None,
        actor_signature_fn = None,
        **kwargs
    ):
        return extract_policy_from(
            self,
            actor,
            state,
            event,
            negate,
            actor_event_kwarg = default(actor_event_kwarg, self.actor_event_kwarg),
            actor_signature_fn = default(actor_signature_fn, self.actor_signature_fn),
            **kwargs
        )

    def goal_reached(self, state, event = None):
        return self.already_reached_fn(state, event) if self.condition_on_event and exists(self.already_reached_fn) else None

    def forward(
        self,
        state,
        actions,
        event = None,
        reach_event_index = None, # -1 or >= horizon_cutoff treated as right-censored
        horizon_cutoff = None,
        already_reached = None,
        return_values = False,
        bootstrap_state = None,   # state at t + steps, for censored transitions
        bootstrap_action = None,  # action taken at t + steps
        bootstrap_steps = None,   # certified failed dwell windows, 0 falls back to the censor tail
        bootstrap_critic = None,  # target critic for the shifted event pmf, defaults to self
        bootstrap_event = None,   # event evaluated at bootstrap_state, defaults to event
        return_losses = False
    ):
        if self.condition_on_event:
            assert exists(event), 'event must be passed to an event-conditioned hazard critic'
        else:
            event = None

        horizon_cutoff = default(horizon_cutoff, self.num_time_bins)

        # encode actions, embed with deep mlp and predict bins

        encoded_action = self.action_encoder(actions)

        phi = psi = distance = None

        logit0 = None

        if self.temporal_geometry:
            time_bin_logits, phi, psi, distance, logit0 = self.temporal(state, encoded_action, event)
        else:
            embed = self.mlp((state, encoded_action), cond = event) if self.condition_on_event else self.mlp((state, encoded_action))
            time_bin_logits = self.pred_time_bins(embed)
            logit0 = self.pred_already_reached(embed).squeeze(-1) if exists(self.pred_already_reached) else None

        # log survival

        log_one_minus_hazard = logsigmoid(-time_bin_logits)

        log_survival = log_one_minus_hazard.cumsum(dim = -1)
        value_conditional = -(log_survival + self.log_discounts).exp().sum(dim = -1)

        if exists(logit0):
            before = torch.cat((torch.zeros_like(log_survival[..., :1]), log_survival[..., :-1]), dim = -1)
            log_survival = logsigmoid(-logit0)[..., None] + before

        if not exists(already_reached):
            already_reached = self.goal_reached(state, event)

        # hard onset for the actor: conditional value away from the goal, zero at the goal

        if return_values:
            value = -(log_survival + self.log_discounts).exp().sum(dim = -1)

            if exists(logit0):
                value = value_conditional

            return torch.where(already_reached, 0., value) if exists(already_reached) else value

        # if no reach event index given, return the raw logits alongside the log survival function

        if not exists(reach_event_index):
            return CriticOutput(time_bin_logits, log_survival, logit0)

        if not exists(already_reached):
            already_reached = self.goal_reached(state, event)

        if not exists(already_reached):
            already_reached = torch.zeros_like(reach_event_index, dtype = torch.bool)

        # bce loss on logits

        reached_event = rearrange(reach_event_index < horizon_cutoff, 'b -> b 1')
        reached_event_bin = einx.equal('b, t -> b t', reach_event_index, self.times) & reached_event

        losses = binary_cross_entropy_with_logits(time_bin_logits, reached_event_bin.to(time_bin_logits.dtype), reduction = 'none')

        # nll loss - time after cutoff is masked out

        lens = torch.where(reach_event_index >= 0, reach_event_index + 1, horizon_cutoff).clamp(max = horizon_cutoff)
        mask = lens_to_mask(lens, self.num_time_bins)

        loss = masked_sum(losses, mask, dim = -1)

        # optional bellman bootstrap on censored transitions

        if exists(bootstrap_steps):
            assert exists(bootstrap_state) and exists(bootstrap_action)

            with torch.no_grad():
                target_critic = default(bootstrap_critic, self)
                target_logits = target_critic(bootstrap_state, bootstrap_action, default(bootstrap_event, event)).logits
                target_event_probs = shift_event_probs(hazard_logits_to_event_probs(target_logits), bootstrap_steps)

            observed = (reach_event_index >= 0) & (reach_event_index < horizon_cutoff)
            use_bootstrap = ~observed & (bootstrap_steps > 0)

            loss = torch.where(use_bootstrap, soft_target_nll(time_bin_logits, target_event_probs), loss)

        if exists(logit0):
            gate = binary_cross_entropy_with_logits(logit0, already_reached.to(logit0.dtype), reduction = 'none')
            loss = torch.where(already_reached, 0., loss) + gate
            hazard_loss = loss.mean()
        else:
            hazard_loss = masked_mean(loss, ~already_reached)

        loss_time = temporal_distance_loss(
            distance, reach_event_index, horizon_cutoff, self.kappa, already_reached = already_reached
        ) if self.has_time_loss else hazard_loss.new_zeros(())

        loss_separation = separation_loss(
            phi, psi, event, reach_event_index, horizon_cutoff,
            self.kappa, self.num_time_bins, self.separation_goal_eps, self.separation_goal_dim,
            already_reached = already_reached
        ) if self.has_separation_loss else hazard_loss.new_zeros(())

        total_loss = hazard_loss + self.time_loss_weight * loss_time + self.separation_loss_weight * loss_separation

        if return_losses:
            return CriticLosses(total_loss, hazard_loss, loss_time, loss_separation)

        return total_loss
