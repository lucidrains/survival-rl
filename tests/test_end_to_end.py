import torch
from torch import nn
from torch.optim import AdamW

from survival_rl import (
    HazardCriticCompetitive,
    PolicyExtractor,
    ExtractionSpec
)

# a one dimensional world
#
#   crash wall  <--  state x = 0  -->  goal
#        -1                              +1
#
# action -1 moves left, action +1 moves right
#
# the goal critic is conditioned on a goal
# the crash critic is state-only, because crashing does not depend on the goal
#
# extraction then mixes
#   the goal critic at +1, pulling toward +1
#   the same goal critic at -1 with negate, pushing away from -1
#   the separate crash critic with negate, pushing away from the left wall
#
# all three objectives prefer moving right

def test_end_to_end_separate_critics_and_events():
    torch.manual_seed(0)

    num_bins = 4
    dim_state, dim_event, num_actions = 1, 1, 1

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim_state + dim_event, 32),
                nn.SiLU(),
                nn.Linear(32, num_actions),
                nn.Tanh()
            )

        def forward(self, state, goal):
            return self.net(torch.cat((state, goal), dim = -1))

    # synthetic data - an action toward an event reaches it immediately (bin 0),
    # an action away from it is slow (bin 3)

    batch = 256
    states = torch.zeros(batch, dim_state)
    events = torch.where(torch.rand(batch, 1) < 0.5, -1., 1.)
    actions = torch.where(torch.rand(batch, 1) < 0.5, -1., 1.)

    goal_reach = torch.where(actions * events > 0., 0, 3).squeeze(-1)
    crash_reach = torch.where(actions < 0., 0, 3).squeeze(-1)
    cutoff = torch.full((batch,), num_bins)

    goal_critic = HazardCriticCompetitive(
        dim = 32,
        depth = 2,
        dim_state = dim_state,
        num_actions = num_actions,
        pred_time_bins = num_bins,
        dim_event = dim_event,
        discount_factor = 0.9
    )

    crash_critic = HazardCriticCompetitive(
        dim = 32,
        depth = 2,
        dim_state = dim_state,
        num_actions = num_actions,
        pred_time_bins = num_bins,
        discount_factor = 0.9,
        condition_on_event = False
    )

    goal_optim = AdamW(goal_critic.parameters(), lr = 1e-2)
    crash_optim = AdamW(crash_critic.parameters(), lr = 1e-2)

    for _ in range(200):
        loss = goal_critic(states, actions, events, reach_event_index = goal_reach, horizon_cutoff = cutoff)
        goal_optim.zero_grad()
        loss.backward()
        goal_optim.step()

        loss = crash_critic(states, actions, reach_event_index = crash_reach, horizon_cutoff = cutoff)
        crash_optim.zero_grad()
        loss.backward()
        crash_optim.step()

    # both critics value the rightward action - goal value is negative time-to-event

    probe_states = torch.zeros(2, dim_state)
    probe_actions = torch.tensor([[1.], [-1.]])
    probe_event = torch.ones(2, dim_event)

    goal_values = goal_critic(probe_states, probe_actions, probe_event, return_values = True)
    crash_values = crash_critic(probe_states, probe_actions, return_values = True)

    assert goal_values[0] > goal_values[1]
    assert crash_values[1] > crash_values[0]

    # extraction - separate critics, plus one critic evaluated at two events

    actor = Actor()
    states = torch.zeros(32, dim_state)
    goal_event = torch.ones(32, dim_event)
    other_event = -torch.ones(32, dim_event)

    specs = [
        ExtractionSpec(goal_critic, event = goal_event, actor_event = goal_event, name = 'goal'),
        ExtractionSpec(goal_critic, event = other_event, actor_event = other_event, negate = True, name = 'avoid'),
        ExtractionSpec(crash_critic, actor_event = goal_event, negate = True, name = 'crash')
    ]

    extractor = PolicyExtractor(
        actor,
        specs,
        actor_event_kwarg = 'goal',
        base_lr = 1e-2,
        max_grad_norm = None
    )

    before = actor(states, goal_event).mean().item()

    for _ in range(80):
        extractor.step(states, event = goal_event)

    after = actor(states, goal_event).mean().item()

    assert after > before
    assert after > 0.3
