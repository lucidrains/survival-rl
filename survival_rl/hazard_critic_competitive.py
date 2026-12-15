from __future__ import annotations
from math import log

import torch
from torch.nn.functional import log_softmax
from torch.nn import Module, Linear, SiLU

from torch_einops_utils import batched_index_select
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

from survival_rl.survival_rl import (
    CriticOutput,
    CriticLosses,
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

# classes

class HazardCriticCompetitive(Module):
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
        already_reached_fn = None
    ):
        super().__init__()

        self.actor_event_kwarg = actor_event_kwarg
        self.actor_signature_fn = actor_signature_fn
        self.condition_on_event = condition_on_event
        self.already_reached_fn = already_reached_fn

        temporal_geometry = temporal_geometry or time_loss_weight > 0. or separation_loss_weight > 0.

        if not condition_on_event and temporal_geometry:
            raise ValueError('temporal geometry requires an event-conditioned critic')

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
                pred_time_bins = pred_time_bins + 1,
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

            self.pred_time_bins = Linear(dim, pred_time_bins + 1)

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
        batch = size(state, '[b] ...')
        device = state.device

        # encode actions, embed with deep mlp and predict bins

        encoded_action = self.action_encoder(actions)

        phi = psi = distance = None

        if self.temporal_geometry:
            time_bin_logits, phi, psi, distance, _ = self.temporal(state, encoded_action, event)
        else:
            embed = self.mlp((state, encoded_action), cond = event) if self.condition_on_event else self.mlp((state, encoded_action))
            time_bin_logits = self.pred_time_bins(embed)

        # competing bins - softmax makes the bins compete for a single unit of mass

        log_probs = log_softmax(time_bin_logits, dim = -1)

        # log_tail[..., i] = log P(T >= i), the final bucket folded into every earlier tail

        log_tail = log_probs.flip(dims = (-1,)).logcumsumexp(dim = -1).flip(dims = (-1,))
        log_survival = log_tail[..., 1:]

        if not exists(already_reached):
            already_reached = self.goal_reached(state, event)

        # returning values, as discounted sum of survival probabilities

        if return_values:
            value = -(log_survival + self.log_discounts).exp().sum(dim = -1)
            return torch.where(already_reached, 0., value) if exists(already_reached) else value

        # if no reach event index given, return the raw logits alongside the log survival function

        if not exists(reach_event_index):
            return CriticOutput(time_bin_logits, log_survival)

        # uncensored - plain cross entropy on the observed event bin

        hit_bin = reach_event_index.clamp(min = 0, max = self.num_time_bins)
        hit_loss = -batched_index_select(log_probs, hit_bin)

        # right censored - cross entropy against all bins at or past the cutoff, including the final bucket
        # when censoring always happens at the horizon, this reduces to the final bucket cross entropy

        tail_bin = torch.as_tensor(horizon_cutoff, device = device).clamp(min = 0, max = self.num_time_bins)
        tail_bin = tail_bin.expand(batch)
        censored_loss = -batched_index_select(log_tail, tail_bin)

        reached_event = (reach_event_index >= 0) & (reach_event_index < horizon_cutoff)

        if not exists(already_reached):
            already_reached = self.goal_reached(state, event)

        if not exists(already_reached):
            already_reached = torch.zeros_like(reach_event_index, dtype = torch.bool)

        # optional bellman bootstrap on censored transitions

        if exists(bootstrap_steps):
            assert exists(bootstrap_state) and exists(bootstrap_action)

            with torch.no_grad():
                target_critic = default(bootstrap_critic, self)
                target_logits = target_critic(bootstrap_state, bootstrap_action, default(bootstrap_event, event)).logits
                target_event_probs = shift_event_probs(target_logits.softmax(dim = -1), bootstrap_steps)

            boot_loss = -(target_event_probs * log_probs).sum(dim = -1)
            censored_loss = torch.where(bootstrap_steps > 0, boot_loss, censored_loss)

        hazard_loss = torch.where(reached_event, hit_loss, censored_loss)
        hazard_loss = masked_mean(hazard_loss, ~already_reached)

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
