import pytest
param = pytest.mark.parametrize

import inspect
import torch
from torch import nn
from torch.optim import AdamW
from einops import rearrange, repeat

from torch_einops_utils.shape import size

from survival_rl import (
    HazardCritic,
    HazardCriticCompetitive,
    PolicyExtractor,
    ExtractionSpec,
    extract_policy,
    call_actor
)

# toy actor / critic

class ToyActor(nn.Module):
    def __init__(self, dim_action = 2, init = 0.):
        super().__init__()
        self.action = nn.Parameter(torch.full((dim_action,), init))

    def forward(self, state):
        return repeat(self.action, 'd -> b d', b = size(state, '[b] ...'))

class CountingActor(ToyActor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0

    def forward(self, state):
        self.calls += 1
        return super().forward(state)

class ToyCritic(nn.Module):
    def __init__(self, target, actor_event_kwarg = 'event'):
        super().__init__()
        self.register_buffer('target', torch.as_tensor(target, dtype = torch.float32))
        self.actor_event_kwarg = actor_event_kwarg

    def forward(self, state, actions, event = None, return_values = False):
        return -((actions - self.target) ** 2).sum(dim = -1)

class SmoothnessCritic(nn.Module):
    actor_event_kwarg = 'event'

    def forward(self, state, actions, event = None, return_values = False):
        # actions are contiguous (b, chunk, dim); maximize negative jerk

        return -((actions[:, 1:] - actions[:, :-1]) ** 2).sum(dim = (-1, -2))

class RecordingCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.events = []
        self.actions = []

    def forward(self, state, actions, event = None, return_values = False):
        self.events.append(None if event is None else event.detach().clone())
        self.actions.append(actions.detach().clone())
        return -(actions ** 2).sum(dim = -1)

class EventActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.))
        self.calls = []

    def forward(self, state, event = None):
        self.calls.append(event.detach().clone())
        return event * self.scale

# actor with a goal input - the critic may ignore it but gradients still flow

class GoalActor(nn.Module):
    def __init__(self, dim_state = 2, dim_goal = 2, dim_action = 2):
        super().__init__()
        self.state_proj = nn.Linear(dim_state, dim_action, bias = False)
        self.goal_proj = nn.Linear(dim_goal, dim_action, bias = False)

    def forward(self, state, goal):
        return self.state_proj(state) + self.goal_proj(goal)

# extraction collection

def test_call_actor_reflection():
    state = torch.randn(4, 2)
    event = torch.randn(4, 2)

    class StateActor(nn.Module):
        def forward(self, state):
            return state

    class GoalActor(nn.Module):
        def forward(self, state, cond):
            return state + cond

    assert torch.allclose(call_actor(StateActor(), state, event, 'event'), state)
    assert torch.allclose(call_actor(GoalActor(), state, event, 'cond'), state + event)

def test_call_actor_event_kwarg_aliases():
    state = torch.randn(4, 2)
    event = torch.randn(4, 2)

    class KeywordGoalActor(nn.Module):
        def forward(self, state, *, goal):
            return state + goal

    # goal is detected among the default event kwarg names

    assert torch.allclose(call_actor(KeywordGoalActor(), state, event), state + event)

def test_call_actor_custom_signature_fn():
    state = torch.randn(4, 2)
    event = torch.randn(4, 2)

    class OpaqueActor(nn.Module):
        def forward(self, *args):
            state, event = args
            return state + event

    signature = inspect.Signature([
        inspect.Parameter('state', inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter('latent', inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ])

    # *args hides the real signature from inspect

    actor = OpaqueActor()
    actions = call_actor(actor, state, event, actor_signature_fn = lambda _: signature)

    assert torch.allclose(actions, state + event)

def test_policy_extractor_custom_actor_signature():
    class OpaqueActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.action = nn.Parameter(torch.zeros(1))

        def forward(self, *args):
            state, event = args
            return repeat(self.action, '1 -> b 1', b = size(state, '[b] ...')) + event.mean(dim = -1, keepdim = True)

    signature = inspect.Signature([
        inspect.Parameter('state', inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter('latent', inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ])

    actor = OpaqueActor()
    extractor = PolicyExtractor(
        actor,
        [ExtractionSpec(ToyCritic([0.]))],
        actor_signature_fn = lambda _: signature,
        max_grad_norm = None
    )

    extractor.step(torch.zeros(4, 1), event = torch.randn(4, 1))

    assert actor.action.grad is not None

def test_extract_policy_sign():
    actor = ToyActor(1, init = 0.)
    critic = ToyCritic([1.])
    state = torch.zeros(2, 1)

    pull = extract_policy(critic, actor, state, negate = False)
    push = extract_policy(critic, actor, state, negate = True)

    assert torch.allclose(pull, -push)

def test_policy_extractor_lr_and_names():
    actor = ToyActor(1)
    extractor = PolicyExtractor(
        actor,
        [
            ExtractionSpec(ToyCritic([1.]), negate = False, name = 'goal'),
            ExtractionSpec(ToyCritic([-1.]), negate = True, name = 'crash')
        ],
        base_lr = 1e-3,
        avoid_lr_scale = 0.1
    )

    assert extractor.names == ('goal', 'crash')
    assert extractor.spec_lr(extractor.specs[0]) == 1e-3
    assert extractor.spec_lr(extractor.specs[1]) == pytest.approx(1e-4)

def test_pull_and_push_are_opposite():
    states = torch.zeros(4, 1)

    actor = ToyActor(1, init = 0.)
    extractor = PolicyExtractor(
        actor,
        [ExtractionSpec(ToyCritic([1.]), negate = False)],
        base_lr = 0.1,
        max_grad_norm = None
    )

    for _ in range(20):
        extractor.step(states)

    assert actor.action.item() > 0.5

    actor = ToyActor(1, init = 0.)
    extractor = PolicyExtractor(
        actor,
        [ExtractionSpec(ToyCritic([0.5]), negate = True)],
        base_lr = 0.05,
        max_grad_norm = None
    )

    for _ in range(10):
        extractor.step(states)

    assert actor.action.item() < 0.

def test_two_critics_share_one_actor_forward():
    actor = CountingActor(1)
    extractor = PolicyExtractor(
        actor,
        [
            ExtractionSpec(ToyCritic([1.]), negate = False, name = 'goal'),
            ExtractionSpec(ToyCritic([-1.]), negate = True, name = 'crash')
        ],
        base_lr = 1e-2
    )

    losses = extractor.step(torch.zeros(4, 1))

    assert actor.calls == 1
    assert set(losses) == {'goal', 'crash', 'total'}

def test_separate_critics_with_distinct_events():
    actor = CountingActor(1)
    goal_critic = RecordingCritic()
    crash_critic = RecordingCritic()

    goal_event = torch.full((4, 1), 1.)
    crash_event = torch.full((4, 1), -1.)

    extractor = PolicyExtractor(
        actor,
        [
            ExtractionSpec(goal_critic, event = goal_event, negate = False, name = 'goal'),
            ExtractionSpec(crash_critic, event = crash_event, negate = True, name = 'crash')
        ],
        base_lr = 1e-2
    )

    extractor.step(torch.zeros(4, 1))

    assert actor.calls == 1
    assert len(goal_critic.events) == 1 and len(crash_critic.events) == 1
    assert torch.allclose(goal_critic.events[0], goal_event)
    assert torch.allclose(crash_critic.events[0], crash_event)

def test_same_critic_with_distinct_events():
    actor = CountingActor(1)
    critic = RecordingCritic()

    goal_event = torch.full((4, 1), 1.)
    crash_event = torch.full((4, 1), -1.)

    extractor = PolicyExtractor(
        actor,
        [
            ExtractionSpec(critic, event = goal_event, negate = False, name = 'goal'),
            ExtractionSpec(critic, event = crash_event, negate = True, name = 'crash')
        ],
        base_lr = 1e-2
    )

    extractor.step(torch.zeros(4, 1))

    # one actor forward, two critic calls with their own events

    assert actor.calls == 1
    assert len(critic.events) == 2
    assert torch.allclose(critic.events[0], goal_event)
    assert torch.allclose(critic.events[1], crash_event)

def test_same_critic_with_distinct_actor_events():
    actor = EventActor()
    critic = RecordingCritic()

    goal_event = torch.full((4, 1), 1.)
    crash_event = torch.full((4, 1), -1.)

    extractor = PolicyExtractor(
        actor,
        [
            ExtractionSpec(critic, event = goal_event, actor_event = goal_event, name = 'goal'),
            ExtractionSpec(critic, event = crash_event, actor_event = crash_event, name = 'crash')
        ],
        base_lr = 1e-2
    )

    extractor.step(torch.zeros(4, 1), event = torch.zeros(4, 1))

    # each spec conditions the actor on its own event, no default forward

    assert len(actor.calls) == 2
    assert torch.allclose(actor.calls[0], goal_event)
    assert torch.allclose(actor.calls[1], crash_event)
    assert torch.allclose(critic.actions[0], goal_event)
    assert torch.allclose(critic.actions[1], crash_event)

def test_action_adapter_for_smoothness():
    class ChunkActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.actions = nn.Parameter(torch.tensor([1., 0., -1., 0.]))

        def forward(self, state):
            return repeat(self.actions, 'd -> b d', b = size(state, '[b] ...'))

    actor = ChunkActor()

    def smoothness(actions, states, event):
        return ((actions[:, 1:] - actions[:, :-1]) ** 2).mean()

    extractor = PolicyExtractor(
        actor,
        [ExtractionSpec(
            loss_fn = smoothness,
            action_adapter = lambda actions: rearrange(actions, 'b (c d) -> b c d', c = 2, d = 2),
            name = 'smooth'
        )],
        base_lr = 0.1,
        max_grad_norm = None
    )

    states = torch.zeros(4, 1)
    actions = rearrange(actor.actions, '(c d) -> 1 c d', c = 2, d = 2)

    before = smoothness(actions, states, None).item()

    for _ in range(50):
        extractor.step(states)

    actions = rearrange(actor.actions, '(c d) -> 1 c d', c = 2, d = 2)
    after = smoothness(actions, states, None).item()

    assert after < before

def test_critic_on_contiguous_action_chunk():
    class ChunkActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.actions = nn.Parameter(torch.tensor([1., 0., -1., 0.]))

        def forward(self, state):
            return repeat(self.actions, 'd -> b d', b = size(state, '[b] ...'))

    actor = ChunkActor()
    critic = SmoothnessCritic()

    extractor = PolicyExtractor(
        actor,
        [ExtractionSpec(
            critic,
            action_adapter = lambda actions: rearrange(actions, 'b (c d) -> b c d', c = 2, d = 2),
            name = 'smooth'
        )],
        base_lr = 0.1,
        max_grad_norm = None
    )

    states = torch.zeros(4, 1)

    def jerk():
        actions = rearrange(actor.actions, '(c d) -> 1 c d', c = 2, d = 2)
        return ((actions[:, 1:] - actions[:, :-1]) ** 2).mean().item()

    before = jerk()

    for _ in range(50):
        extractor.step(states)

    after = jerk()

    assert after < before

def test_state_critic_backprops_through_random_goal():
    actor = GoalActor()
    critic = ToyCritic([0.])

    extractor = PolicyExtractor(
        actor,
        [ExtractionSpec(critic, negate = True)],
        base_lr = 1e-2
    )

    extractor.step(torch.randn(4, 2), event = torch.randn(4, 2))

    assert actor.goal_proj.weight.grad is not None
    assert actor.goal_proj.weight.grad.abs().sum() > 0.

# actual hazard critics - synthetic data, then extract

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
def test_policy_extractor_hazard_critic_e2e(critic_klass):
    torch.manual_seed(0)

    dim_state, num_actions, bins = 2, 2, 4
    actor = ToyActor(num_actions, init = 0.)

    goal_critic = critic_klass(
        dim = 32,
        depth = 2,
        dim_state = dim_state,
        num_actions = num_actions,
        pred_time_bins = bins,
        dim_event = dim_state,
        discount_factor = 0.9
    )

    crash_critic = critic_klass(
        dim = 32,
        depth = 2,
        dim_state = dim_state,
        num_actions = num_actions,
        pred_time_bins = bins,
        discount_factor = 0.9,
        condition_on_event = False
    )

    states = torch.zeros(16, dim_state)
    actions = repeat(torch.tensor([[-1., -1.], [1., 1.]]), 'n d -> (b n) d', b = 8)
    event = repeat(torch.tensor([1., 0.]), 'd -> b d', b = 16)

    # +1 reaches the goal fastest, -1 crashes fastest

    goal_reach = repeat(torch.tensor([3, 0]), 'n -> (b n)', b = 8)
    crash_reach = repeat(torch.tensor([0, 3]), 'n -> (b n)', b = 8)
    cutoff = torch.full((16,), bins)

    goal_optim = AdamW(goal_critic.parameters(), lr = 1e-2)
    crash_optim = AdamW(crash_critic.parameters(), lr = 1e-2)

    for _ in range(200):
        goal_optim.zero_grad()
        loss = goal_critic(states, actions, event, reach_event_index = goal_reach, horizon_cutoff = cutoff)
        loss.backward()
        goal_optim.step()

        crash_optim.zero_grad()
        loss = crash_critic(states, actions, reach_event_index = crash_reach, horizon_cutoff = cutoff)
        loss.backward()
        crash_optim.step()

    probe_states = torch.zeros(2, dim_state)
    probe_actions = torch.tensor([[-1., -1.], [1., 1.]])
    probe_event = repeat(torch.tensor([1., 0.]), 'd -> b d', b = 2)

    goal_values = goal_critic(probe_states, probe_actions, probe_event, return_values = True)
    assert goal_values[1] > goal_values[0]

    crash_survival = -crash_critic(probe_states, probe_actions, return_values = True)
    assert crash_survival[1] > crash_survival[0]

    extractor = PolicyExtractor(
        actor,
        [
            ExtractionSpec(goal_critic, event = probe_event[:1], negate = False, name = 'goal', lr = 1e-2),
            ExtractionSpec(crash_critic, negate = True, name = 'crash', lr = 1e-3)
        ],
        base_lr = 1e-2,
        max_grad_norm = None
    )

    for _ in range(80):
        extractor.step(states)

    # both the pull and the push prefer the +1 action

    assert actor.action[0] > 0.1

# lunar continuous shape - state-only crash critic, goal-conditioned actor

def test_lunar_crash_critic_with_goal_actor():
    torch.manual_seed(0)

    dim_state, dim_goal, dim_action, chunk_len, bins = 8, 6, 2, 2, 16

    class LunarActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0
            self.state_proj = nn.Linear(dim_state, 32)
            self.goal_proj = nn.Linear(dim_goal, 32)
            self.out = nn.Linear(32, dim_action * chunk_len)

        def forward(self, state, goal = None):
            self.calls += 1

            if goal is None:
                goal = torch.zeros(dim_goal, device = state.device)

            if goal.ndim == 1:
                goal = repeat(goal, 'd -> b d', b = size(state, '[b] ...'))

            return torch.tanh(self.out(self.state_proj(state) + self.goal_proj(goal[..., :dim_goal])))

    actor = LunarActor()

    goal_critic = HazardCriticCompetitive(
        dim = 32,
        depth = 2,
        dim_state = dim_state,
        num_actions = dim_action * chunk_len,
        pred_time_bins = bins,
        dim_event = dim_goal + 1,
        discount_factor = 0.9,
        actor_event_kwarg = 'goal'
    )

    crash_critic = HazardCriticCompetitive(
        dim = 32,
        depth = 2,
        dim_state = dim_state,
        num_actions = dim_action * chunk_len,
        pred_time_bins = bins,
        discount_factor = 0.9,
        condition_on_event = False,
        actor_event_kwarg = 'goal'
    )

    states = torch.randn(8, dim_state)
    events = torch.randn(8, dim_goal + 1)
    actions = torch.randn(8, dim_action * chunk_len)
    reach = torch.randint(0, bins, (8,))
    cutoff = torch.full((8,), bins)

    goal_loss = goal_critic(states, actions, events, reach_event_index = reach, horizon_cutoff = cutoff)
    goal_loss.backward()

    crash_loss = crash_critic(states, actions, reach_event_index = reach, horizon_cutoff = cutoff)
    crash_loss.backward()

    extractor = PolicyExtractor(
        actor,
        [
            ExtractionSpec(goal_critic, event = events, negate = False, name = 'goal'),
            ExtractionSpec(crash_critic, event = events, negate = True, name = 'crash'),
            ExtractionSpec(
                loss_fn = lambda actions, states, event: ((actions[:, 1:] - actions[:, :-1]) ** 2).mean(),
                action_adapter = lambda actions: rearrange(actions, 'b (c d) -> b c d', c = chunk_len, d = dim_action),
                weight = 0.01,
                name = 'smooth'
            )
        ],
        actor_event_kwarg = 'goal',
        base_lr = 3e-4,
        avoid_lr_scale = 0.1
    )

    assert extractor.spec_lr(extractor.specs[1]) == pytest.approx(3e-5)

    losses = extractor.step(states, event = events)

    assert actor.calls == 1
    assert set(losses) == {'goal', 'crash', 'smooth', 'total'}
    assert all(torch.isfinite(torch.tensor(loss)) for loss in losses.values())
    assert actor.goal_proj.weight.grad is not None
    assert actor.goal_proj.weight.grad.abs().sum() > 0.
