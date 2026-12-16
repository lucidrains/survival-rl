import pytest
param = pytest.mark.parametrize

import torch
from torch.nn import Module, Linear
from einops import repeat

from x_mlps_pytorch import MLP
from survival_rl import (
    HazardCritic,
    HazardCriticCompetitive,
    compute_first_dwell_time,
    first_event_bins,
    hazard_log_survival,
    hazard_logits_to_event_probs,
    hazard_nll,
    competitive_log_survival,
    competitive_logits_to_event_probs,
    competitive_hazard_nll,
    temporal_distance_loss,
    separation_loss,
    euclidean_reached
)

# mock actors

class Actor(Module):
    def __init__(self):
        super().__init__()
        self.mlp = MLP(8, 16, 16, 7)

    def forward(self, state, event):
        return self.mlp((state, event))

class CondActor(Module):
    def __init__(self):
        super().__init__()
        self.mlp = MLP(8, 16, 16, 7)

    def forward(self, state, cond):
        return self.mlp((state, cond))

class StateActor(Module):
    def __init__(self):
        super().__init__()
        self.mlp = MLP(4, 16, 16, 7)

    def forward(self, state):
        return self.mlp(state)

# helpers

def get_log_survival(output):
    return output.log_survival if isinstance(output, tuple) else output

# test

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
@param('reach_event_index, horizon_cutoff, shape', [
    (None, None, (2, 4)),
    (torch.tensor([0, 1]), None, ()),
    (torch.tensor([1, 2]), torch.tensor([3, 2]), ()),
])
def test_critic(critic_klass, reach_event_index, horizon_cutoff, shape):
    critic = critic_klass(dim = 16, depth = 2, dim_state = 4, num_actions = 7, pred_time_bins = 4)

    state = torch.randn(2, 4)
    action = torch.randn(2, 7)
    event = torch.randn(2, 4)

    output = critic(state, action, event, reach_event_index = reach_event_index, horizon_cutoff = horizon_cutoff)

    if isinstance(output, tuple):
        num_logits = 5 if critic_klass is HazardCriticCompetitive else 4
        assert output.logits.shape == (2, num_logits)
        output = output.log_survival

    assert output.shape == shape

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
@param('encode_event', (True, False))
def test_overridable_event_encoder(critic_klass, encode_event):
    torch.manual_seed(0)

    class CustomEventEncoder(Module):
        def __init__(self, dim_event, dim_out):
            super().__init__()
            self.proj = Linear(dim_event, dim_out)

        def forward(self, event):
            return self.proj(event).relu()

    critic = critic_klass(
        dim = 16,
        depth = 2,
        dim_state = 4,
        num_actions = 7,
        pred_time_bins = 4,
        dim_event = 6,
        dim_event_encoded = 8,
        encode_event = encode_event,
        event_encoder = CustomEventEncoder(6, 8)
    )

    assert isinstance(critic.mlp.cond_encoder, CustomEventEncoder)

    state = torch.randn(2, 4)
    action = torch.randn(2, 7)
    event = torch.randn(2, 6)

    output = critic(state, action, event)

    assert output.log_survival.shape == (2, 4)

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
def test_negative_reach_index_is_censored(critic_klass):
    torch.manual_seed(0)

    critic = critic_klass(dim = 16, depth = 2, dim_state = 4, num_actions = 7, pred_time_bins = 4)

    state = torch.randn(2, 4)
    action = torch.randn(2, 7)
    event = torch.randn(2, 4)

    loss = critic(state, action, event, reach_event_index = torch.tensor([-1, 1]))
    censored = critic(state, action, event, reach_event_index = torch.tensor([4, 1]))

    assert torch.allclose(loss, censored)

    loss = critic(state, action, event, reach_event_index = torch.tensor([-1, 1]), horizon_cutoff = torch.tensor([2, 4]))
    censored = critic(state, action, event, reach_event_index = torch.tensor([2, 1]), horizon_cutoff = torch.tensor([2, 4]))

    assert torch.allclose(loss, censored)

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
def test_e2e(critic_klass):
    torch.manual_seed(0)

    critic = critic_klass(dim = 16, depth = 2, dim_state = 4, num_actions = 7, pred_time_bins = 4, discount_factor = 0.9)
    optim = torch.optim.Adam(critic.parameters(), lr = 1e-2)

    state = torch.randn(2, 4)
    action = torch.randn(2, 7)
    event = torch.randn(2, 4)

    reach_event_index = torch.tensor([1, 2])

    for _ in range(600):
        optim.zero_grad()
        loss = critic(state, action, event, reach_event_index = reach_event_index)
        loss.backward()
        optim.step()

    values = critic(state, action, event, return_values = True)
    expected = -torch.tensor([1.0, 1.9])

    assert torch.allclose(values, expected, atol = 1e-2)

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
def test_bootstrap_e2e(critic_klass):
    torch.manual_seed(0)

    critic = critic_klass(dim = 16, depth = 2, dim_state = 4, num_actions = 7, pred_time_bins = 4, discount_factor = 0.9)
    optim = torch.optim.Adam(critic.parameters(), lr = 1e-2)

    state = torch.randn(3, 4)
    action = torch.randn(3, 7)
    event = repeat(torch.randn(4), 'd -> b d', b = 3)

    reach_event_index = torch.tensor([1, 2, -1])

    # the censored row is only supervised by row 0's prediction shifted by one bin,
    # so it should converge to an event time of 2 (value 1.9)

    for _ in range(600):
        optim.zero_grad()
        loss = critic(
            state,
            action,
            event,
            reach_event_index = reach_event_index,
            bootstrap_state = repeat(state[:1], '1 d -> b d', b = 3),
            bootstrap_action = repeat(action[:1], '1 d -> b d', b = 3),
            bootstrap_steps = torch.tensor([0, 0, 1])
        )
        loss.backward()
        optim.step()

    values = critic(state, action, event, return_values = True)
    expected = -torch.tensor([1.0, 1.9, 1.9])

    assert torch.allclose(values, expected, atol = 1e-2)

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
def test_time_bins_are_normalized(critic_klass):
    torch.manual_seed(0)

    num_time_bins = 4

    critic = critic_klass(dim = 16, depth = 2, dim_state = 4, num_actions = 7, pred_time_bins = num_time_bins)

    state = torch.randn(2, 4)
    action = torch.randn(2, 7)
    event = torch.randn(2, 4)

    survival = get_log_survival(critic(state, action, event)).exp()

    # bucket probabilities are survival differences, with the final bucket carrying the remaining mass

    probs = torch.cat((1. - survival[..., :1], survival[..., :-1] - survival[..., 1:], survival[..., -1:]), dim = -1)

    assert (probs >= -1e-6).all()
    assert torch.allclose(probs.sum(dim = -1), torch.ones(2), atol = 1e-5)

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
def test_censored_loss_is_tail_cross_entropy(critic_klass):
    torch.manual_seed(0)

    num_time_bins = 4

    critic = critic_klass(dim = 16, depth = 2, dim_state = 4, num_actions = 7, pred_time_bins = num_time_bins)

    state = torch.randn(2, 4)
    action = torch.randn(2, 7)
    event = torch.randn(2, 4)

    survival = get_log_survival(critic(state, action, event)).exp()
    probs = torch.cat((1. - survival[..., :1], survival[..., :-1] - survival[..., 1:], survival[..., -1:]), dim = -1)

    # censoring at an arbitrary cutoff is the cross entropy against all remaining buckets

    cutoff = torch.tensor([2, 3])
    loss = critic(state, action, event, reach_event_index = torch.tensor([-1, -1]), horizon_cutoff = cutoff)

    tail = torch.stack((probs[0, 2:].sum(), probs[1, 3:].sum()))
    expected = -tail.log().mean()

    assert torch.allclose(loss, expected, atol = 1e-5)

    # censoring at the horizon reduces to the final bucket cross entropy

    loss = critic(state, action, event, reach_event_index = torch.tensor([-1, -1]))
    expected = -probs[:, num_time_bins].log().mean()

    assert torch.allclose(loss, expected, atol = 1e-5)

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
@param('actor_event_kwarg, actor_klass', [
    ('event', Actor),
    ('cond', CondActor)
])
@param('negate', (False, True))
def test_actor_learning(critic_klass, actor_event_kwarg, actor_klass, negate):
    torch.manual_seed(0)

    critic = critic_klass(
        dim = 16,
        depth = 2,
        dim_state = 4,
        num_actions = 7,
        pred_time_bins = 4,
        actor_event_kwarg = actor_event_kwarg
    )

    actor = actor_klass()

    optim = torch.optim.Adam(actor.parameters(), lr = 1e-2)

    state = torch.randn(2, 4)
    event = torch.randn(2, 4)

    before = critic.extract_policy(actor, state, event, negate = negate).mean().item()

    for _ in range(10):
        optim.zero_grad()
        values = critic.extract_policy(actor, state, event, negate = negate).mean()
        (-values).backward()
        optim.step()

    after = critic.extract_policy(actor, state, event, negate = negate).mean().item()

    assert after > before

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
@param('negate', (False, True))
def test_actor_learning_without_event(critic_klass, negate):
    torch.manual_seed(0)

    critic = critic_klass(
        dim = 16,
        depth = 2,
        dim_state = 4,
        num_actions = 7,
        pred_time_bins = 4,
        condition_on_event = False
    )

    actor = StateActor()

    optim = torch.optim.Adam(actor.parameters(), lr = 1e-2)

    state = torch.randn(2, 4)

    before = critic.extract_policy(actor, state, negate = negate).mean().item()

    for _ in range(20):
        optim.zero_grad()
        values = critic.extract_policy(actor, state, negate = negate).mean()
        (-values).backward()
        optim.step()

    after = critic.extract_policy(actor, state, negate = negate).mean().item()

    assert after > before

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
def test_state_critic_can_shape_goal_actor(critic_klass):
    torch.manual_seed(0)

    # the critic never sees the goal, but the goal-conditioned actor still does

    critic = critic_klass(
        dim = 16,
        depth = 2,
        dim_state = 4,
        num_actions = 7,
        pred_time_bins = 4,
        condition_on_event = False,
        actor_event_kwarg = 'event'
    )

    actor = Actor()

    state = torch.randn(2, 4)
    event = torch.randn(2, 4)

    values = critic.extract_policy(actor, state, event, negate = True)
    (-values.mean()).backward()

    assert values.shape == (2,)
    assert all(p.grad is not None for p in actor.parameters())

def test_compute_first_dwell_time():
    goal = torch.tensor([[[1., 0.]]])
    next_states = torch.tensor([[[0., 0.], [1., 0.], [1., 0.], [0., 0.]]])

    reach, cutoff = compute_first_dwell_time(goal, next_states = next_states, eps = 0.5)
    assert reach.item() == 1
    assert cutoff.item() == 4

    # the same result when given the full states including the first

    states = torch.cat((torch.zeros(1, 1, 2), next_states), dim = 1)
    reach_states, cutoff_states = compute_first_dwell_time(goal, states = states, eps = 0.5)
    assert torch.equal(reach, reach_states)
    assert torch.equal(cutoff, cutoff_states)

    reach, cutoff = compute_first_dwell_time(goal, next_states = next_states, eps = 0.5, dwell_steps = 2)
    assert reach.item() == 1
    assert cutoff.item() == 3

    # batched multi-query

    goals = repeat(torch.tensor([1., 0.]), 'd -> b q d', b = 2, q = 4)

    next_states = torch.tensor([
        [[0., 0.], [1., 0.], [0., 0.], [1., 0.], [1., 0.], [1., 0.]],
        [[0., 0.], [0., 0.], [0., 0.], [0., 0.], [0., 0.], [0., 0.]]
    ])

    reach, cutoff = compute_first_dwell_time(goals, next_states = next_states, eps = 0.5, dwell_steps = 2)

    assert reach[0].tolist() == [3, 2, 1, 0]
    assert reach[1].tolist() == [-1, -1, -1, -1]
    assert cutoff.tolist() == [[5, 4, 3, 2], [5, 4, 3, 2]]

    # differing dwell steps per batch element

    reach, cutoff = compute_first_dwell_time(goals, next_states = next_states, eps = 0.5, dwell_steps = torch.tensor([1, 2]))

    assert reach[0].tolist() == [1, 0, 1, 0]
    assert reach[1].tolist() == [-1, -1, -1, -1]
    assert cutoff.tolist() == [[6, 5, 4, 3], [5, 4, 3, 2]]

    # variable lengths per batch element

    reach, cutoff = compute_first_dwell_time(
        goals,
        next_states = next_states,
        eps = 0.5,
        dwell_steps = 2,
        lens = torch.tensor([4, 6])
    )

    assert reach[0].tolist() == [-1, -1, -1, -1]
    assert reach[1].tolist() == [-1, -1, -1, -1]
    assert cutoff.tolist() == [[3, 2, 1, 0], [5, 4, 3, 2]]

def test_temporal_distance_loss():
    distance = torch.tensor([0.5, 3.0, 1.0])
    reach = torch.tensor([1, 2, 0])
    cutoff = torch.tensor([10, 10, 10])

    # reach indexes next states: reach 0 is tau = 1

    loss = temporal_distance_loss(distance, reach, cutoff, kappa = 0.1)
    expected = (0.045 + 2.2 + 0.405) / 3

    assert torch.allclose(loss, torch.tensor(expected), atol = 1e-6)

def test_separation_loss():
    phi = torch.zeros(3, 2)
    psi = repeat(torch.tensor([[1., 0.]]), '1 d -> b d', b = 3)
    goal = torch.tensor([[0.], [1.], [3.]])

    # two censored examples and six mismatched pairs, all at distance 1

    reach = torch.tensor([2, -1, 5])
    cutoff = torch.full((3,), 5)

    loss = separation_loss(phi, psi, goal, reach, cutoff, kappa = 1., horizon = 5)
    expected = (8 * 4.) / 8

    assert torch.allclose(loss, torch.tensor(expected), atol = 1e-6)

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
def test_temporal_geometry_critic(critic_klass):
    torch.manual_seed(0)

    critic = critic_klass(
        dim = 16,
        depth = 2,
        dim_state = 4,
        num_actions = 7,
        pred_time_bins = 16,
        time_loss_weight = 1.,
        separation_loss_weight = 1.
    )

    assert critic.temporal_geometry
    assert critic.has_time_loss and critic.has_separation_loss

    state = torch.randn(8, 4)
    action = torch.randn(8, 7)
    goal = torch.randn(8, 4)

    reach = torch.tensor([1, 2, 3, -1, 0, 16, 4, 5])
    cutoff = torch.full((8,), 16)

    losses = critic(state, action, goal, reach_event_index = reach, horizon_cutoff = cutoff, return_losses = True)

    assert losses.total.shape == ()
    assert losses.hazard.shape == losses.time.shape == losses.separation.shape == ()
    assert torch.isfinite(losses.total)

    losses.total.backward()
    assert all(p.grad is not None for p in critic.temporal.parameters())

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
def test_temporal_geometry_toggles(critic_klass):
    critic = critic_klass(
        dim = 16,
        depth = 2,
        dim_state = 4,
        num_actions = 7,
        pred_time_bins = 4,
        time_loss_weight = 1.,
        separation_loss_weight = 0.
    )

    assert critic.has_time_loss
    assert not critic.has_separation_loss

    critic = critic_klass(dim = 16, depth = 2, dim_state = 4, num_actions = 7, pred_time_bins = 4)

    assert not critic.temporal_geometry
    assert not critic.has_time_loss and not critic.has_separation_loss

def test_logit0_value():
    torch.manual_seed(0)

    critic = HazardCritic(
        dim = 16,
        depth = 2,
        dim_state = 4,
        num_actions = 7,
        pred_time_bins = 16,
        temporal_geometry = True,
        predict_already_reached = True
    )

    state = torch.randn(4, 4)
    action = torch.randn(4, 7)
    goal = torch.randn(4, 4)

    # value is conditional on not already reached

    value = critic(state, action, goal, return_values = True)
    assert value.abs().min() > 0.

    # hard onset: already reached means exactly zero

    value = critic(state, action, goal, return_values = True, already_reached = torch.ones(4, dtype = torch.bool))
    assert value.abs().max() < 1e-6

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
def test_already_reached_fn(critic_klass):
    critic = critic_klass(
        dim = 16,
        depth = 2,
        dim_state = 2,
        num_actions = 1,
        pred_time_bins = 4,
        temporal_geometry = True,
        time_loss_weight = 1.,
        separation_loss_weight = 1.,
        already_reached_fn = lambda state, goal: (state - goal).norm(dim = -1) <= 0.1
    )

    state = torch.tensor([[0., 0.], [5., 5.]])
    goal = torch.tensor([[0., 0.], [0., 0.]])
    action = torch.zeros(2, 1)

    assert critic.goal_reached(state, goal).tolist() == [True, False]

    # the already-reached row contributes exactly zero value

    values = critic(state, action, goal, return_values = True)
    assert values[0].item() == 0.
    assert values[1].item() < 0.

    # the helper exposed for custom predicates

    reached = euclidean_reached(0.1, dim = 2)(state, goal)
    assert reached.tolist() == [True, False]

@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
def test_bootstrap_event(critic_klass):
    torch.manual_seed(0)

    critic = critic_klass(
        dim = 16,
        depth = 2,
        dim_state = 4,
        num_actions = 2,
        dim_event = 3,
        pred_time_bins = 8,
    )
    target = critic_klass(
        dim = 16,
        depth = 4,
        dim_state = 4,
        num_actions = 2,
        dim_event = 3,
        pred_time_bins = 8,
    )
    with torch.no_grad():
        for name, p in target.named_parameters():
            if 'film' in name:
                p.normal_(0., 0.5)

    state = torch.randn(4, 4)
    action = torch.randn(4, 2)
    event = torch.randn(4, 3)
    boot_state = torch.randn(4, 4)
    boot_action = torch.randn(4, 2)
    boot_event = torch.randn(4, 3)
    reach = torch.tensor([-1, 2, -1, -1])
    boot_steps = torch.tensor([2, 0, 3, 1])

    loss_default = critic(
        state, action, event,
        reach_event_index = reach,
        bootstrap_state = boot_state,
        bootstrap_action = boot_action,
        bootstrap_steps = boot_steps,
        bootstrap_critic = target,
    )
    loss_same = critic(
        state, action, event,
        reach_event_index = reach,
        bootstrap_state = boot_state,
        bootstrap_action = boot_action,
        bootstrap_steps = boot_steps,
        bootstrap_critic = target,
        bootstrap_event = event,
    )
    loss_rel = critic(
        state, action, event,
        reach_event_index = reach,
        bootstrap_state = boot_state,
        bootstrap_action = boot_action,
        bootstrap_steps = boot_steps,
        bootstrap_critic = target,
        bootstrap_event = boot_event,
    )

    assert torch.allclose(loss_default, loss_same, atol = 1e-6)
    assert torch.isfinite(loss_rel)
    assert not torch.allclose(loss_default, loss_rel)
    loss_rel.backward()
    assert any(p.grad is not None for p in critic.parameters())


def test_first_event_bins_1d_2d_3d_onset_and_step_mask():
    # 1D single-event trajectory
    ep1 = torch.zeros(12)
    ep1[6] = 1.
    r1, c1 = first_event_bins(ep1, num_bins = 2, bin_width = 4)
    assert r1.shape == (12,) and c1.shape == (12,)
    assert r1[0].item() == 1 and c1[0].item() == 2
    assert r1[11].item() == -1 and c1[11].item() == 0

    # 2D multi-channel trajectory with onset_only
    ep2 = torch.zeros(25, 2)
    ep2[0:4, 0] = 1.
    ep2[12:16, 0] = 1.
    ep2[11, 1] = 1.
    r2, c2 = first_event_bins(ep2, num_bins = 4, bin_width = 5, onset_only = False)
    assert r2[0].tolist() == [0, 2] and c2[0].item() == 4
    r2_on, _ = first_event_bins(ep2, num_bins = 4, bin_width = 5, onset_only = True)
    assert r2_on[0].tolist() == [2, 2]

    # 3D with step_mask right-censoring (early termination)
    events = torch.zeros(2, 16, 2)
    step_mask = torch.zeros(2, 16, dtype = torch.bool)
    step_mask[0, :3] = True
    events[0, 2, 0] = 1.
    events[0, 10, 1] = 1.  # post-termination padding must be ignored
    step_mask[1, :10] = True
    events[1, 9, 1] = 1.

    r3, c3 = first_event_bins(events, num_bins = 4, bin_width = 4, step_mask = step_mask)
    assert r3[0].tolist() == [0, -1] and c3[0].tolist() == [1, 0]
    assert r3[1].tolist() == [-1, 2] and c3[1].tolist() == [2, 3]


@param('critic_klass', (HazardCritic, HazardCriticCompetitive))
@param('has_actions', (True, False))
def test_multi_event_and_state_only_hazard_critic(critic_klass, has_actions):
    torch.manual_seed(0)
    num_events, num_bins = 6, 4
    extra = dict(zero_tail_logit = True) if critic_klass is HazardCriticCompetitive else dict()
    critic = critic_klass(
        dim = 16,
        depth = 2,
        dim_state = 8,
        num_actions = 5 if has_actions else None,
        num_events = num_events,
        pred_time_bins = num_bins,
        condition_on_event = False,
        **extra
    )

    state = torch.randn(4, 8, requires_grad = True)
    actions = torch.randn(4, 5) if has_actions else None

    out = critic(state, actions)
    assert out.logits.shape == (4, num_events, num_bins)
    assert out.log_survival.shape == (4, num_events, num_bins)

    vals = critic(state, actions, return_values = True)
    assert vals.shape == (4, num_events)

    reach = torch.tensor([
        [0, 2, -1, 3, 1, -1],
        [-1, -1, 0, 1, 2, 3],
        [3, 1, 2, -1, 0, 1],
        [-1, -1, -1, -1, -1, -1],
    ])
    cutoff = torch.tensor([4, 2, 4, 0])  # row 3 has cutoff 0 and must be excluded from mean

    nll_none = critic(state, actions, reach_event_index = reach, horizon_cutoff = cutoff, reduction = 'none')
    assert nll_none.shape == (4, num_events)
    assert (nll_none[3] == 0.).all()

    loss = critic(state, actions, reach_event_index = reach, horizon_cutoff = cutoff)
    expected = nll_none[:3].mean()
    assert torch.allclose(loss, expected, atol = 1e-6)

    # functional parity on dim=-1 and transposed dim=-2

    is_comp = critic_klass is HazardCriticCompetitive
    fn_log_surv = (
        competitive_log_survival(out.logits, zero_tail_logit = True)
        if is_comp else hazard_log_survival(out.logits)
    )
    assert torch.allclose(out.log_survival, fn_log_surv, atol = 1e-6)

    fn_nll = (
        competitive_hazard_nll(out.logits.transpose(-1, -2), reach, cutoff, dim = -2, zero_tail_logit = True)
        if is_comp else hazard_nll(out.logits.transpose(-1, -2), reach, cutoff, dim = -2)
    )
    assert torch.allclose(loss, fn_nll, atol = 1e-6)

    probs = (
        competitive_logits_to_event_probs(out.logits, zero_tail_logit = True)
        if is_comp else hazard_logits_to_event_probs(out.logits)
    )
    assert probs.shape == (4, num_events, num_bins + 1)
    assert torch.allclose(probs.sum(dim = -1), torch.ones(4, num_events), atol = 1e-5)

    loss.backward()
    assert state.grad is not None and torch.isfinite(state.grad).all()
