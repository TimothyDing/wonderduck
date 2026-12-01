"""Training credit for returning to the pose held before a kick."""

import math

import torch
from mjlab.managers import EventTermCfg, RewardTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from .motion_tracking import refinement_fraction, refinement_steps

MAX_POSITION_ERROR_M = .010
MAX_YAW_ERROR_RAD = math.radians(5.)


def return_potential(position_error, yaw_error):
    """Zero inside the requested tolerances; smooth linear growth outside."""
    distance = (position_error / MAX_POSITION_ERROR_M - 1.).clamp_min(0.)
    turn = (yaw_error.abs() / MAX_YAW_ERROR_RAD - 1.).clamp_min(0.)
    excess = torch.stack((distance, turn), dim=-1)
    return torch.where(excess < 1., .5 * excess.square(), excess - .5).sum(-1)


def root_pose(env):
    """Read the current free joint, including reset states before forward()."""
    robot = env.scene['robot']
    pose = env.sim.data.qpos[:, robot.indexing.free_joint_q_adr]
    w, x, y, z = pose[:, 3:7].unbind(-1)
    yaw = torch.atan2(2. * (w*z + x*y), 1. - 2. * (y*y + z*z))
    return pose[:, :2], yaw


class ReturnProgress(ManagerTermBase):
    """Charge remaining error at handoff and credit actual recovery thereafter.

    The reference is captured at the trigger, not at handoff. An excursion
    during the kick is allowed. Failed/terminated kicks settle their error too.
    Holding a displaced pose pays no repeated hidden-target cost; reducing its
    error refunds the previously charged cost. Reset never issues a refund.
    """

    def __init__(self, cfg, env):
        super().__init__(env)
        self.position = torch.zeros(env.num_envs, 2, device=env.device)
        self.yaw = torch.zeros(env.num_envs, device=env.device)
        self.previous = torch.zeros_like(self.yaw)
        self.last_step = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        self.credit = torch.zeros_like(self.yaw)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        # Reset events capture the new physical pose before reward-manager reset.
        self.previous[ids] = 0.
        self.credit[ids] = 0.
        self.last_step[ids] = -1

    def capture(self, env, ids):
        position, yaw = root_pose(env)
        self.position[ids] = position[ids]
        self.yaw[ids] = yaw[ids]
        self.reset(ids)

    def __call__(self, env, refinement_start_step, refinement_end_step):
        position, yaw = root_pose(env)
        difference = yaw - self.yaw
        heading = torch.atan2(difference.sin(), difference.cos())
        distance = (position - self.position).norm(dim=-1)
        elapsed = env.episode_length_buf - env._kick_trigger_step
        active = (elapsed >= 0) & ~env._kick_invalid_entry
        settle = (elapsed >= env._kick_complete_step) | env.termination_manager.dones
        potential = torch.where(active & settle, return_potential(distance, heading), 0.)
        fresh = self.last_step != env.common_step_counter
        self.credit = torch.where(fresh, (self.previous - potential) / env.step_dt, self.credit)
        self.previous = torch.where(fresh, potential, self.previous).detach()
        self.last_step[fresh] = env.common_step_counter
        return refinement_fraction(env, refinement_start_step, refinement_end_step) * self.credit


def capture_origin(env, env_ids, *, at_trigger):
    """Reset capture covers cold starts; trigger capture covers Stand preparation."""
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    if at_trigger:
        elapsed = env.episode_length_buf[ids] - env._kick_trigger_step[ids]
        ids = ids[(elapsed == 0) & ~env._kick_invalid_entry[ids]]
    env.reward_manager.get_term_cfg('kick_return').func.capture(env, ids)


def configure(env, *, play=False):
    """Add only return credit and its references to an existing kick recipe."""
    if 'kick_return' in env.rewards:
        raise ValueError('Kick return credit is already configured')
    env.rewards['kick_return'] = RewardTermCfg(
        func=ReturnProgress, weight=1., params=refinement_steps(
            play=play, default_start_iteration=10000, duration_iterations=10000))
    env.events['kick_return_reset'] = EventTermCfg(
        func=capture_origin, mode='reset', params=dict(at_trigger=False))
    env.events['kick_return_trigger'] = EventTermCfg(
        func=capture_origin, mode='step', params=dict(at_trigger=True))
