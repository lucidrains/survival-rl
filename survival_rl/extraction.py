from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Callable, NamedTuple, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.optim import AdamW, Optimizer

from einops import einsum, rearrange, reduce, repeat

from torch_einops_utils import safe_cat, z_score
from torch_einops_utils.shape import size

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def cast_tuple(t):
    return tuple(t) if isinstance(t, (list, tuple)) else (t,)

# common names for the conditioning input - the first one present in the actor
# signature wins, so state-only / event / goal / condition actors all work

DEFAULT_EVENT_KWARGS = ('event', 'goal', 'condition', 'cond', 'context', 'target', 'task')

def default_actor_signature(actor):
    fn = actor.forward if isinstance(actor, nn.Module) else actor

    try:
        return inspect.signature(fn)
    except (TypeError, ValueError):
        return None

def normalize_actor_signature(signature):
    if not exists(signature):
        return None

    if isinstance(signature, inspect.Signature):
        signature = signature.parameters

    if isinstance(signature, Mapping):
        return signature

    return {param.name: param for param in signature}

# call an actor with an optional event, using reflection so a state-only actor,
# a goal-conditioned actor, or a custom event kwarg all work with the same code
# actor_signature_fn can replace inspect.signature for wrapped, compiled or opaque actors

def call_actor(
    actor,
    state,
    event = None,
    event_kwarg = DEFAULT_EVENT_KWARGS,
    actor_signature_fn = None
):
    if not exists(event):
        return actor(state)

    actor_signature_fn = default(actor_signature_fn, default_actor_signature)
    params = normalize_actor_signature(actor_signature_fn(actor))

    if not exists(params):
        return actor(state)

    event_kwargs = (event_kwarg,) if isinstance(event_kwarg, str) else tuple(event_kwarg)
    assert len(event_kwargs) > 0, 'at least one event kwarg name is required'

    for name in event_kwargs:
        param = params.get(name)

        if exists(param) and param.kind is not inspect.Parameter.POSITIONAL_ONLY:
            return actor(state, **{name: event})

    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return actor(state, **{event_kwargs[0]: event})

    positional = [
        p for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]

    if len(positional) >= 2:
        return actor(state, event)

    return actor(state)

# sample candidate actions around the actor output: current, local gaussian, and uniform

def sample_action_candidates(
    actions: Tensor,
    num_candidates: int,
    noise_std = 0.35,
    uniform_frac = 0.25,
    bounds: tuple[float, float] | None = (-1., 1.)
) -> Tensor:
    assert num_candidates >= 2
    assert noise_std >= 0.
    assert 0. <= uniform_frac <= 1.

    actions = actions.detach()

    if exists(bounds):
        low, high = bounds
        assert low < high
        actions = actions.clamp(low, high)

    num_samples = num_candidates - 1
    num_uniform = round(num_samples * uniform_frac) if exists(bounds) else 0
    num_noisy = num_samples - num_uniform

    current = rearrange(actions, 'b ... -> b 1 ...')

    noisy = None
    if num_noisy > 0:
        noisy = repeat(actions, 'b ... -> b k ...', k = num_noisy)
        noisy = noisy + torch.randn_like(noisy) * noise_std

        if exists(bounds):
            noisy = noisy.clamp(low, high)

    uniform = None
    if num_uniform > 0:
        batch, *dims = actions.shape
        uniform = actions.new_empty(batch, num_uniform, *dims).uniform_(low, high)

    return safe_cat((current, noisy, uniform), dim = 1)

# evaluate one or more critics, taking the pessimistic min over an ensemble

def score_critics(
    critics,
    state,
    actions,
    event = None,
    negate = False
):
    values = [
        critic(state, actions, event, return_values = True)
        for critic in critics
    ]

    if negate:
        values = [-value for value in values]

    if len(values) == 1:
        return values[0]

    return torch.stack(values).min(dim = 0).values

# one differentiable extraction objective
# negate = False pulls toward the event, negate = True pushes it away
# pass num_candidates > 1 for candidate-based AWR with z-scored advantages

def extract_policy(
    critic,
    actor,
    state,
    event = None,
    negate = False,
    actions = None,
    actor_event_kwarg = DEFAULT_EVENT_KWARGS,
    actor_signature_fn = None,
    actor_event = None,
    num_candidates = 0,
    candidate_noise_std = 0.35,
    candidate_uniform_frac = 0.25,
    candidate_temp = 2.,
    action_bounds = (-1., 1.)
):
    critics = cast_tuple(critic)

    # critic event and actor event may differ - a goal-conditioned actor can be
    # scored by a state-only critic, or by a critic conditioned on another event

    if not exists(actions):
        actions = call_actor(
            actor,
            state,
            default(actor_event, event),
            actor_event_kwarg,
            actor_signature_fn
        )

    if num_candidates <= 1:
        return score_critics(critics, state, actions, event, negate = negate)

    assert candidate_temp > 0.

    # score candidate actions and regress toward their advantage-weighted mean

    with torch.no_grad():
        candidates = sample_action_candidates(
            actions,
            num_candidates,
            noise_std = candidate_noise_std,
            uniform_frac = candidate_uniform_frac,
            bounds = action_bounds
        )

        flat_state = repeat(state, 'b ... -> (b k) ...', k = num_candidates)
        flat_actions = rearrange(candidates, 'b k ... -> (b k) ...')
        flat_event = repeat(event, 'b ... -> (b k) ...', k = num_candidates) if exists(event) else None

        values = score_critics(critics, flat_state, flat_actions, flat_event, negate = negate)
        values = rearrange(values, '(b k) -> b k', k = num_candidates)

        weights = (candidate_temp * z_score(values, dim = -1)).softmax(dim = -1)
        target_action = einsum(weights, candidates, 'b k, b k ... -> b ...')

    mse = F.mse_loss(actions, target_action, reduction = 'none')
    return -reduce(mse, 'b ... -> b', 'mean')

# one entry in a collection of extraction targets
# event conditions the critic, actor_event conditions the actor and defaults to the step event
# action_adapter maps this spec's actor output into its action space
# loss_fn returns a scalar auxiliary loss on that adapted output (e.g. smoothness)

class ExtractionSpec(NamedTuple):
    critic: nn.Module | Sequence[nn.Module] | None = None
    event: Tensor | Callable | None = None
    negate: bool = False
    lr: float | None = None
    weight: float = 1.
    name: str | None = None
    action_adapter: Callable | None = None
    loss_fn: Callable | None = None
    actor_event: Tensor | Callable | None = None
    extract_kwargs: dict | None = None

# manage a collection of critics and auxiliary losses on one actor forward

class PolicyExtractor:
    def __init__(
        self,
        actor: nn.Module,
        specs: Sequence[ExtractionSpec],
        *,
        actor_event_kwarg = DEFAULT_EVENT_KWARGS,
        actor_signature_fn = None,
        base_lr = 3e-4,
        avoid_lr_scale = 0.1,
        max_grad_norm = 1.,
        optimizer_klass: type[Optimizer] = AdamW,
        optimizer_kwargs: dict | None = None
    ):
        assert len(specs) > 0, 'at least one extraction spec is required'
        assert base_lr > 0., 'base_lr must be positive'

        self.actor = actor
        self.specs = tuple(specs)
        self.actor_event_kwarg = actor_event_kwarg
        self.actor_signature_fn = actor_signature_fn
        self.base_lr = base_lr
        self.avoid_lr_scale = avoid_lr_scale
        self.max_grad_norm = max_grad_norm
        self.optimizer = optimizer_klass(actor.parameters(), lr = base_lr, **default(optimizer_kwargs, {}))

        self.names = tuple(
            default(spec.name, f'{i}_{"avoid" if spec.negate else "reach"}')
            for i, spec in enumerate(self.specs)
        )

        assert len(set(self.names)) == len(self.names), 'extraction spec names must be unique'

        for spec in self.specs:
            assert len(self.critics_of(spec)) > 0 or exists(spec.loss_fn), 'spec needs a critic or a loss_fn'

            if not exists(spec.critic):
                assert not spec.negate, 'negate only applies to critic specs'

    @staticmethod
    def critics_of(spec):
        return cast_tuple(spec.critic) if exists(spec.critic) else ()

    def spec_lr(self, spec):
        if exists(spec.lr):
            return spec.lr

        # avoid specs default to a smaller step, so they nudge rather than dominate

        return self.base_lr * (self.avoid_lr_scale if spec.negate else 1.)

    @staticmethod
    def resolve(value, states, event = None):
        value = event if not exists(value) else value

        if callable(value):
            value = value(states)

        if isinstance(value, Tensor) and value.ndim == 1:
            value = repeat(value, 'd -> b d', b = size(states, '[b] ...'))

        return value

    def resolve_event(self, spec, states, event = None):
        return self.resolve(spec.event, states, event)

    def resolve_actor_event(self, spec, states, event = None):
        return self.resolve(spec.actor_event, states, event)

    def spec_loss(self, spec, states, event, actions):
        actions = spec.action_adapter(actions) if exists(spec.action_adapter) else actions

        losses = []

        if exists(spec.critic):
            value = extract_policy(
                self.critics_of(spec),
                self.actor,
                states,
                event,
                spec.negate,
                actions = actions,
                **default(spec.extract_kwargs, {})
            )
            losses.append(-(value * spec.weight).mean())

        if exists(spec.loss_fn):
            losses.append(spec.loss_fn(actions, states, event) * spec.weight)

        return sum(losses)

    def step(
        self,
        states,
        event = None,
        entropy_coef = 0.,
        entropy_fn: Callable | None = None
    ):
        # actors with different event conditioning get their own forward
        # every other spec shares the step-level forward

        default_actions = call_actor(
            self.actor, states, event, self.actor_event_kwarg, self.actor_signature_fn
        ) if any(not exists(spec.actor_event) for spec in self.specs) else None

        overrides = []

        def actions_for(spec):
            if not exists(spec.actor_event):
                return default_actions

            spec_actor_event = self.resolve_actor_event(spec, states, event)

            for known_event, known_actions in overrides:
                if known_event is spec_actor_event:
                    return known_actions

            spec_actions = call_actor(
                self.actor, states, spec_actor_event, self.actor_event_kwarg, self.actor_signature_fn
            )
            overrides.append((spec_actor_event, spec_actions))
            return spec_actions

        total_loss = 0.
        losses = dict()

        for name, spec in zip(self.names, self.specs):
            spec_event = self.resolve_event(spec, states, event)
            spec_loss = self.spec_loss(spec, states, spec_event, actions_for(spec))

            # per-spec lr is a gradient scale in the shared backward

            total_loss = total_loss + spec_loss * (self.spec_lr(spec) / self.base_lr)
            losses[name] = spec_loss.item()

        if exists(entropy_fn):
            entropy = entropy_fn(self.actor, states, event)
            total_loss = total_loss - entropy_coef * entropy.mean()

        for group in self.optimizer.param_groups:
            group['lr'] = self.base_lr

        self.optimizer.zero_grad(set_to_none = True)
        total_loss.backward()

        if exists(self.max_grad_norm):
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)

        self.optimizer.step()
        losses['total'] = total_loss.item()

        return losses
