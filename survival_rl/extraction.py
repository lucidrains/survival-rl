from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Callable, NamedTuple, Sequence

import torch
from torch import Tensor, nn
from torch.optim import AdamW, Optimizer

from einops import repeat

from torch_einops_utils.shape import size

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

# common names for the conditioning input - the first one present in the actor
# signature wins, so state-only / event / goal / condition actors all work

DEFAULT_EVENT_KWARGS = ('event', 'goal', 'condition', 'cond', 'context', 'target', 'task')

def default_actor_signature(actor):
    fn = getattr(actor, 'forward', actor)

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

# one differentiable extraction objective
# negate = False pulls toward the event, negate = True pushes it away

def extract_policy(
    critic,
    actor,
    state,
    event = None,
    negate = False,
    actions = None,
    actor_signature_fn = None,
    actor_event = None
):
    # critic event and actor event may differ - a goal-conditioned actor can be
    # scored by a state-only critic, or by a critic conditioned on another event

    if not exists(actions):
        event_kwarg = getattr(critic, 'actor_event_kwarg', DEFAULT_EVENT_KWARGS)
        actor_signature_fn = default(actor_signature_fn, getattr(critic, 'actor_signature_fn', None))

        actions = call_actor(actor, state, default(actor_event, event), event_kwarg, actor_signature_fn)

    values = critic(state, actions, event, return_values = True)

    return -values if negate else values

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
        if not exists(spec.critic):
            return ()
        return tuple(spec.critic) if isinstance(spec.critic, (list, tuple)) else (spec.critic,)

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
            values = torch.stack([
                extract_policy(critic, self.actor, states, event, spec.negate, actions = actions)
                for critic in self.critics_of(spec)
            ])

            # pessimistic ensemble - lower value is worse, regardless of direction

            value = values.min(dim = 0).values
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
