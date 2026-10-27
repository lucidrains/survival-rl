from __future__ import annotations
from math import ceil, sqrt

import torch
from torch import Tensor
from torch.nn import Module

from ema_pytorch import EMA

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

# tracks the observed dwell and featurizes a dwell condition for the goal event

class DwellCurriculum(Module):
    def __init__(
        self,
        *,
        scale = 1.,
        dwell_feature_dim = 1,
        beta = 0.99,
        std_fraction = 0.5,
        min_dwell = 1,
        null_prob = 0.,
        device = None,
        **ema_kwargs
    ):
        super().__init__()
        assert dwell_feature_dim >= 0

        self.scale = scale
        self.dwell_feature_dim = dwell_feature_dim
        self.std_fraction = std_fraction
        self.min_dwell = min_dwell
        self.null_prob = null_prob

        ema_kwargs = dict(beta = beta, update_after_step = 0, update_every = 1, **ema_kwargs)

        self.mean_ema = EMA(torch.tensor(0., device = device), **ema_kwargs)
        self.sq_ema = EMA(torch.tensor(0., device = device), **ema_kwargs)

    @property
    def mean(self):
        return self.mean_ema.ema_model.item()

    @property
    def std(self):
        variance = self.sq_ema.ema_model.item() - self.mean ** 2
        return sqrt(max(variance, 0.))

    def above_mean(self, std_multiplier = None):
        std_multiplier = default(std_multiplier, self.std_fraction)
        return max(self.min_dwell, ceil(self.mean + std_multiplier * self.std))

    @property
    def target(self):
        return self.above_mean()

    @torch.no_grad()
    def update(self, dwell):
        dwell = torch.as_tensor(dwell, device = self.mean_ema.ema_model.device, dtype = torch.float32)

        self.mean_ema.pytree.fill_(dwell.mean())
        self.sq_ema.pytree.fill_((dwell ** 2).mean())

        self.mean_ema.update()
        self.sq_ema.update()

        return self.target

    def featurize(self, goal, dwell = None, drop_prob = None):
        # dwell: scalar, int['b'], or int['b ...']
        # None gives a null feature, useful for classifier-free guidance

        if self.dwell_feature_dim == 0:
            return goal

        if not exists(dwell):
            null = goal.new_zeros(*goal.shape[:-1], self.dwell_feature_dim)
            return torch.cat((goal, null), dim = -1)

        if not isinstance(dwell, Tensor):
            dwell = torch.as_tensor(dwell, device = goal.device, dtype = goal.dtype)

        if dwell.numel() == 1:
            dwell = torch.full_like(goal[..., :1], dwell.item())
        else:
            while dwell.ndim < goal.ndim:
                dwell = dwell.unsqueeze(-1)

            dwell = dwell.expand(*goal.shape[:-1], 1)

        dwell = dwell.to(goal.dtype) / self.scale

        drop_prob = default(drop_prob, self.null_prob)

        if drop_prob > 0.:
            dwell = dwell.masked_fill(torch.rand_like(dwell) < drop_prob, 0.)

        if self.dwell_feature_dim > 1:
            dwell = dwell.expand(*dwell.shape[:-1], self.dwell_feature_dim)

        return torch.cat((goal, dwell), dim = -1)
