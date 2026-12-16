from __future__ import annotations
from math import log
from typing import Literal

import torch
from torch import Tensor
from torch.nn.functional import log_softmax
from torch.nn import Module, Linear, SiLU

import einx
from einops import rearrange
from torch_einops_utils import pad_right_at_dim, pad_right_ndim_to

from x_mlps_pytorch import (
    MLP,
    ResidualNormedMLP,
    AttnResidualNormedMLP
)

from survival_rl.extraction import (
    DEFAULT_EVENT_KWARGS,
    extract_policy as extract_policy_from
)

from survival_rl.survival_rl import (
    CriticOutput,
    CriticLosses,
    reduce_nll,
    resolve_horizon_cutoff,
    shift_event_probs,
    masked_mean,
    TemporalGeometry,
    temporal_distance_loss,
    separation_loss
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def _with_tail_logit(logits: Tensor, dim: int = -1, zero_tail_logit: bool = False) -> Tensor:
    return pad_right_at_dim(logits, 1, dim = dim) if zero_tail_logit else logits

def competitive_log_survival(
    logits: Tensor,
    *,
    dim: int = -1,
    zero_tail_logit: bool = False
) -> Tensor:
    log_probs = log_softmax(_with_tail_logit(logits, dim = dim, zero_tail_logit = zero_tail_logit), dim = dim)
    log_tail = log_probs.flip(dims = (dim,)).logcumsumexp(dim = dim).flip(dims = (dim,))
    return log_tail.narrow(dim, 1, log_tail.shape[dim] - 1)

def competitive_logits_to_event_probs(
    logits: Tensor,
    *,
    dim: int = -1,
    zero_tail_logit: bool = False
) -> Tensor:
    return _with_tail_logit(logits, dim = dim, zero_tail_logit = zero_tail_logit).softmax(dim = dim)

def competitive_hazard_nll(
    logits: Tensor,
    reach_event_index: Tensor,
    horizon_cutoff: Tensor | int | None = None,
    *,
    dim: int = -1,
    zero_tail_logit: bool = False,
    reduction: Literal['mean', 'sum', 'none'] = 'mean'
) -> Tensor:
    if dim != -1 and dim != logits.ndim - 1:
        logits = logits.movedim(dim, -1)

    full_logits = _with_tail_logit(logits, dim = -1, zero_tail_logit = zero_tail_logit)
    num_time_bins = full_logits.shape[-1] - 1

    log_probs = log_softmax(full_logits, dim = -1)
    log_tail = log_probs.flip(dims = (-1,)).logcumsumexp(dim = -1).flip(dims = (-1,))

    reach = torch.as_tensor(reach_event_index, device = logits.device, dtype = torch.long)
    cutoff = resolve_horizon_cutoff(reach, horizon_cutoff, num_time_bins)

    hit_loss = -einx.get_at('... [h], ... -> ...', log_probs, reach.clamp(min = 0, max = num_time_bins))
    censored_loss = -einx.get_at('... [h], ... -> ...', log_tail, cutoff.clamp(min = 0, max = num_time_bins))

    reached = (reach >= 0) & (reach < cutoff)
    nll = torch.where(reached, hit_loss, censored_loss)

    return reduce_nll(nll, cutoff > 0, reduction)

# classes

class HazardCriticCompetitive(Module):
    def __init__(
        self,
        *,
        dim,
        depth,
        dim_state,
        pred_time_bins,
        num_actions = None,
        num_events = 1,
        zero_tail_logit = False,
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
        already_reached_fn = None
    ):
        super().__init__()

        assert num_events >= 1, 'num_events must be >= 1'

        self.actor_event_kwarg = actor_event_kwarg
        self.actor_signature_fn = actor_signature_fn
        self.condition_on_event = condition_on_event
        self.already_reached_fn = already_reached_fn
        self.num_events = num_events
        self.has_actions = exists(num_actions)
        self.zero_tail_logit = bool(zero_tail_logit)

        temporal_geometry = temporal_geometry or time_loss_weight > 0. or separation_loss_weight > 0.

        if not condition_on_event and temporal_geometry:
            raise ValueError('temporal geometry requires an event-conditioned critic')

        if num_events > 1 and temporal_geometry:
            raise ValueError('temporal geometry requires num_events == 1')

        if not condition_on_event and exists(event_encoder):
            raise ValueError('event encoder requires an event-conditioned critic')

        self.temporal_geometry = temporal_geometry
        self.has_time_loss = time_loss_weight > 0.
        self.has_separation_loss = separation_loss_weight > 0.
        self.time_loss_weight = time_loss_weight
        self.separation_loss_weight = separation_loss_weight
        self.separation_goal_eps = separation_goal_eps
        self.separation_goal_dim = separation_goal_dim

        mlp_klass = AttnResidualNormedMLP if attn_residual else ResidualNormedMLP

        if self.has_actions:
            dim_action = default(dim_action, dim // 2)
            self.action_encoder = MLP(num_actions, dim_action, dim_action)
        else:
            dim_action = 0
            self.action_encoder = None

        num_out_bins = pred_time_bins if self.zero_tail_logit else (pred_time_bins + 1)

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
                pred_time_bins = num_out_bins,
                depth = depth,
                goal_encoder = event_encoder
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

            self.pred_time_bins = Linear(dim, num_events * num_out_bins)

        self.num_time_bins = pred_time_bins

        self.kappa = -log(discount_factor)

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
        actions = None,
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
        return_losses = False,
        reduction: Literal['mean', 'none'] = 'mean'
    ):
        assert reduction in ('mean', 'none')

        if self.condition_on_event:
            assert exists(event), 'event must be passed to an event-conditioned hazard critic'
        else:
            event = None

        # encode actions (if conditioned), embed with deep mlp and predict bins

        if self.has_actions:
            assert exists(actions), 'actions must be passed when num_actions is set'
            encoded_action = self.action_encoder(actions)
            mlp_in = (state, encoded_action)
        else:
            encoded_action = None
            mlp_in = state

        phi = psi = distance = None

        if self.temporal_geometry:
            time_bin_logits, phi, psi, distance, _ = self.temporal(state, encoded_action, event)
        else:
            embed = self.mlp(mlp_in, cond = event) if self.condition_on_event else self.mlp(mlp_in)
            time_bin_logits = self.pred_time_bins(embed)
            if self.num_events > 1:
                time_bin_logits = rearrange(time_bin_logits, '... (e h) -> ... e h', e = self.num_events)

        # competing bins - softmax makes the bins compete for a single unit of mass

        log_survival = competitive_log_survival(time_bin_logits, zero_tail_logit = self.zero_tail_logit)

        if not exists(already_reached):
            already_reached = self.goal_reached(state, event)

        # returning values, as discounted sum of survival probabilities

        if return_values:
            value = -(log_survival + self.log_discounts).exp().sum(dim = -1)
            if exists(already_reached):
                return torch.where(pad_right_ndim_to(already_reached, value.ndim), 0., value)
            return value

        # no target -> return raw logits and log survival

        if not exists(reach_event_index):
            return CriticOutput(time_bin_logits, log_survival)

        reach_event_index = torch.as_tensor(reach_event_index, device = time_bin_logits.device, dtype = torch.long)
        cutoff = resolve_horizon_cutoff(reach_event_index, horizon_cutoff, self.num_time_bins)

        already_reached = (
            pad_right_ndim_to(already_reached, reach_event_index.ndim).expand_as(reach_event_index)
            if exists(already_reached)
            else torch.zeros_like(reach_event_index, dtype = torch.bool)
        )

        nll = competitive_hazard_nll(
            time_bin_logits,
            reach_event_index,
            cutoff,
            zero_tail_logit = self.zero_tail_logit,
            reduction = 'none'
        )

        # optional bellman bootstrap on censored transitions

        if exists(bootstrap_steps):
            assert exists(bootstrap_state) and (not self.has_actions or exists(bootstrap_action))

            with torch.no_grad():
                target_critic = default(bootstrap_critic, self)
                target_logits = target_critic(bootstrap_state, bootstrap_action, default(bootstrap_event, event)).logits
                b_steps = pad_right_ndim_to(torch.as_tensor(bootstrap_steps, device = time_bin_logits.device), reach_event_index.ndim)
                target_event_probs = shift_event_probs(
                    competitive_logits_to_event_probs(target_logits, zero_tail_logit = target_critic.zero_tail_logit),
                    b_steps
                )

            full_logits = _with_tail_logit(time_bin_logits, dim = -1, zero_tail_logit = self.zero_tail_logit)
            boot_loss = -(target_event_probs * log_softmax(full_logits, dim = -1)).sum(dim = -1)

            observed = (reach_event_index >= 0) & (reach_event_index < cutoff)
            nll = torch.where(~observed & (b_steps > 0), boot_loss, nll)

        valid = ~already_reached & (cutoff > 0)

        if reduction == 'none':
            return torch.where(valid, nll, 0.)

        hazard_loss = masked_mean(nll, valid)

        loss_time = temporal_distance_loss(
            distance, reach_event_index, cutoff, self.kappa, already_reached = already_reached
        ) if self.has_time_loss else hazard_loss.new_zeros(())

        loss_separation = separation_loss(
            phi, psi, event, reach_event_index, cutoff,
            self.kappa, self.num_time_bins, self.separation_goal_eps, self.separation_goal_dim,
            already_reached = already_reached
        ) if self.has_separation_loss else hazard_loss.new_zeros(())

        total_loss = hazard_loss + self.time_loss_weight * loss_time + self.separation_loss_weight * loss_separation

        if return_losses:
            return CriticLosses(total_loss, hazard_loss, loss_time, loss_separation)

        return total_loss
