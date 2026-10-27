import torch

from survival_rl import DwellCurriculum

def test_dwell_curriculum_featurize():
    curriculum = DwellCurriculum(scale = 10.)
    goal = torch.randn(3, 4)

    # int['b'] dwell conditioning

    event = curriculum.featurize(goal, torch.tensor([1, 2, 3]))
    assert event.shape == (3, 5)
    assert torch.allclose(event[:, -1], torch.tensor([0.1, 0.2, 0.3]))

    # no dwell -> null feature

    event = curriculum.featurize(goal)
    assert event.shape == (3, 5)
    assert (event[:, -1] == 0.).all()

    # drop dwell -> null feature

    event = curriculum.featurize(goal, torch.tensor([1, 2, 3]), drop_prob = 1.)
    assert (event[:, -1] == 0.).all()

    # per-batch dwell broadcasts over time

    goal = torch.randn(2, 5, 4)
    event = curriculum.featurize(goal, torch.tensor([3, 3]))
    assert event.shape == (2, 5, 5)
    assert torch.allclose(event[..., -1], torch.full((2, 5), 0.3))

    # no dwell feature -> goal unchanged

    no_dwell = DwellCurriculum(dwell_feature_dim = 0)
    assert no_dwell.featurize(goal, 3) is goal

def test_dwell_curriculum_ema():
    curriculum = DwellCurriculum(scale = 10., std_fraction = 0.5)

    assert curriculum.update(torch.tensor([1., 1., 1.])) == 1
    assert curriculum.update(torch.tensor([5., 5., 5.])) == 5

    assert curriculum.target >= 1

    curriculum = DwellCurriculum(std_fraction = 0.5)
    curriculum.update(torch.tensor([1., 3.]))

    assert curriculum.above_mean(0.) == 2
    assert curriculum.above_mean(0.5) == 3
    assert curriculum.above_mean(1.) == 3
    assert curriculum.target == 3
