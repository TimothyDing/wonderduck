"""Keep forward kick credit while charging lateral motion outside its goal."""

import math

import torch
from mjlab.managers.manager_base import ManagerTermBase

from .kick_sequence import elapsed_steps, window_speed
from mjlab_microduck.tasks.mdp import _ball_kick_dir


MAX_DIRECTION_ERROR_DEG = 3.


def directed_credit(forward_peak, lateral_at_peak, max_speed, max_direction_error_deg):
    """Use the same speed units and reward weight for forward and excess lateral speed."""
    allowed = forward_peak.clamp_min(0.) * math.tan(math.radians(max_direction_error_deg))
    excess = (lateral_at_peak.abs() - allowed).clamp_min(0.)
    return forward_peak.clamp(0., max_speed) - excess


class DirectedWindowSpeed(ManagerTermBase):
    """Associate direction with the actual forward peak, before Stand takes over.

    The existing peak-speed overshoot term still reads the unmodified forward
    peak. Lateral motion cannot gain credit; both sideways signs cost the same.
    Neither ball state nor this reward state is added to the blind actor.
    """

    def __init__(self, cfg, env):
        super().__init__(env)
        self.lateral_at_peak = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.lateral_at_peak[slice(None) if env_ids is None else env_ids] = 0.

    def __call__(self, env, asset_name='ball', max_speed=1.,
                 max_direction_error_deg=MAX_DIRECTION_ERROR_DEG):
        previous_peak = env._kick_window_speed.clone()
        window_speed(env, asset_name=asset_name, max_speed=max_speed)
        velocity = env.scene[asset_name].data.root_link_lin_vel_w[:, :2]
        direction = _ball_kick_dir(env)
        forward = (velocity * direction).sum(1)
        lateral = (velocity[:, 1] * direction[:, 0] - velocity[:, 0] * direction[:, 1]).abs()
        elapsed = elapsed_steps(env)
        active = (elapsed > 0) & (elapsed <= env._kick_complete_step) & ~env._kick_invalid_entry
        new_peak = active & (forward > previous_peak)
        equal_peak = active & (forward == previous_peak)
        self.lateral_at_peak.copy_(torch.where(new_peak, lateral,
            torch.where(equal_peak, torch.maximum(self.lateral_at_peak, lateral), self.lateral_at_peak)))
        return directed_credit(env._kick_window_speed, self.lateral_at_peak,
                               max_speed, max_direction_error_deg)
