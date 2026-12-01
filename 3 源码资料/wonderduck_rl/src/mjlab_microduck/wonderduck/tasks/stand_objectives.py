"""Correct the measured P15 reward loopholes without changing robot physics."""

import torch

from mjlab.entity import Entity
from mjlab.managers import SceneEntityCfg
from mjlab_microduck.tasks.mdp import _NECK_JOINT_PATTERNS

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def head_pose_error(
    env, command_name: str = "head_pose", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Return commanded head error in the actuator/encoder observation frame."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 4)

    if not hasattr(env, "_head_pose_neck_ids"):
        ids, names = asset.find_joints_by_actuator_names(_NECK_JOINT_PATTERNS)
        env._head_pose_neck_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
        name_to_id = {n: i for i, n in enumerate(asset.joint_names)}
        bl = [name_to_id.get(f"passive_{n}_backlash") for n in names]
        env._head_pose_bl_ids = torch.tensor(
            [0 if b is None else b for b in bl], device=env.device, dtype=torch.long
        )
        env._head_pose_bl_mask = torch.tensor(
            [0.0 if b is None else 1.0 for b in bl], device=env.device
        )

    neck_ids = env._head_pose_neck_ids
    joint_pos = asset.data.joint_pos
    measured = (
        joint_pos[:, neck_ids]
        + joint_pos[:, env._head_pose_bl_ids] * env._head_pose_bl_mask
    )
    actual = measured - asset.data.default_joint_pos[:, neck_ids]
    return actual - cmd


def upright_leg_home(env, pose_func, pose_params):
    """Apply the original HOME score or cost in proportion to uprightness."""
    upright = (-env.scene['robot'].data.projected_gravity_b[:, 2]).clamp(0., 1.)
    return pose_func(env, **pose_params) * upright.square()


def position_and_target_limits(env, position_func, position_params, margin_rad):
    """Keep actual joint costs and deter targets far beyond mechanical stops."""
    original = position_func(env, **position_params)
    ids = env.action_manager.get_term('joint_pos').target_ids
    data = env.scene['robot'].data
    limits, target = data.joint_pos_limits[:, ids], data.joint_pos_target[:, ids]
    excess = ((limits[..., 0] - margin_rad - target).clamp_min(0.)
              + (target - limits[..., 1] - margin_rad).clamp_min(0.))
    return original + excess.sum(dim=-1)


def complete_standing_goal(env, score_func, score_params, head_scale_rad):
    """The standing composite includes the commanded head pose on every axis."""
    error = head_pose_error(env)
    head_accuracy = 1. / (1. + (error / head_scale_rad).square().amax(dim=-1))
    return score_func(env, **score_params) * head_accuracy


def complete_body_goal(env, score_func, score_params, head_scale_rad):
    """Keep complete commanded body poses above single-axis partial matches."""
    if tuple(score_params['axis_weights']) != (0., 0., 1., 1., 1., 0.):
        raise ValueError('Body completion requires the declared height/roll/pitch contract')
    data = env.scene['robot'].data
    command = env.command_manager.get_command(score_params['command_name'])
    q = data.root_link_quat_w
    roll = torch.atan2(2. * (q[:, 0] * q[:, 1] + q[:, 2] * q[:, 3]),
                       1. - 2. * (q[:, 1].square() + q[:, 2].square()))
    pitch = torch.asin((2. * (q[:, 0] * q[:, 2] - q[:, 3] * q[:, 1])).clamp(-1., 1.))
    height = data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    height_error = height - score_params['nominal_height'] - command[:, 2]
    body_error = ((height_error / score_params['z_std']).square()
                  + ((roll - command[:, 3]) / score_params['angle_std']).square()
                  + ((pitch - command[:, 4]) / score_params['angle_std']).square())
    head_error = (head_pose_error(env) / head_scale_rad).square().amax(dim=-1)
    return score_func(env, **score_params) / (1. + body_error + head_error)
