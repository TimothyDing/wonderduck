"""Bound PPO exploration while retaining the Gaussian likelihood and mean."""

import math

import torch
from torch.distributions import Normal
from rsl_rl.modules.distribution import GaussianDistribution

from ..runner import WonderduckOnPolicyRunner


class BoundedGaussianDistribution(GaussianDistribution):
    """Use the same bounded standard deviation for sampling, loss and KL.

    Project the learned parameter into its feasible range before constructing
    the distribution. Clamping only the resulting scale leaves out-of-range
    checkpoint parameters with zero gradients, permanently freezing exploration.
    Sampling, likelihood and KL use the same scale; deterministic export and
    checkpoint tensor layouts remain unchanged.
    """

    def __init__(self, output_dim, *, min_std, max_std, start_step, end_step,
                 init_std=1., std_type="scalar"):
        if not (math.isfinite(min_std) and math.isfinite(max_std)
                and 0 < min_std <= max_std <= init_std and 0 <= start_step < end_step):
            raise ValueError("Exploration bounds must be finite and 0 < min <= max")
        super().__init__(output_dim, init_std=init_std, std_type=std_type)
        self.min_std = min_std
        self.max_std = max_std
        self.initial_max_std = init_std
        self.start_step = start_step
        self.end_step = end_step
        self._environment = None

    def bind_environment(self, env):
        self._environment = env

    def update(self, mlp_output):
        if self._environment is None:
            raise RuntimeError("The exploration schedule requires the training environment")
        step = self._environment.common_step_counter
        if step < self.start_step:
            return super().update(mlp_output)
        fraction = min(1., (step - self.start_step) / (self.end_step - self.start_step))
        maximum = (self.max_std if fraction == 1. else
                   self.initial_max_std + fraction * (self.max_std - self.initial_max_std))
        with torch.no_grad():
            if self.std_type == "scalar":
                self.std_param.clamp_(self.min_std, maximum)
            else:
                self.log_std_param.clamp_(math.log(self.min_std), math.log(maximum))
        # Each forward owns its scale so a later projection cannot invalidate
        # a still-live autograd graph (e.g. multiple actor forwards in PPO).
        std = (self.std_param.clone() if self.std_type == "scalar"
               else self.log_std_param.clone().exp())
        self._distribution = Normal(mlp_output, std.expand_as(mlp_output))


class SitStandRunner(WonderduckOnPolicyRunner):
    """Use the restored environment clock for the exploration schedule."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        distribution = self.alg.actor.distribution
        if not isinstance(distribution, BoundedGaussianDistribution):
            raise ValueError("SitStand requires its scheduled Gaussian distribution")
        distribution.bind_environment(self.env.unwrapped)
