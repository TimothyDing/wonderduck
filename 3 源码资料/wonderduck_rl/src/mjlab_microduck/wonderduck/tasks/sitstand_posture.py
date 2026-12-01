"""Posture scoring retained by the wonderduck sit/stand recipe."""

from __future__ import annotations
import torch
from mjlab.managers import SceneEntityCfg
from mjlab_microduck.tasks.mdp import _posture_targets, _posture_height, _servo_joint_pos
from .velocity.tracking import head_pose_error

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

def posture_pose_match(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    std: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    worst_joint_weight: float = 0.0,
) -> torch.Tensor:
    """Blend mean and worst-joint scores against the slewed posture target."""
    if not 0.0 <= worst_joint_weight <= 1.0:
        raise ValueError("worst_joint_weight must lie in [0, 1]")
    asset = env.scene[asset_cfg.name]
    _, target = _posture_targets(env, asset, command_name, sit_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    scores = torch.exp(-((joint_pos - target) / std) ** 2)
    return ((1.0 - worst_joint_weight) * scores.mean(dim=-1)
            + worst_joint_weight * scores.amin(dim=-1))


def posture_pose_l1(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    worst_joint_weight: float = 0.0,
) -> torch.Tensor:
    """L1 companion that retains a gradient for a badly misplaced joint."""
    if not 0.0 <= worst_joint_weight <= 1.0:
        raise ValueError("worst_joint_weight must lie in [0, 1]")
    asset = env.scene[asset_cfg.name]
    _, target = _posture_targets(env, asset, command_name, sit_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    error = torch.abs(joint_pos - target)
    return -((1.0 - worst_joint_weight) * error.mean(dim=-1)
             + worst_joint_weight * error.amax(dim=-1))


def posture_composite(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    sit_z: float,
    stand_z: float,
    height_std: float = 0.03,
    upright_std: float = 0.40,
    pose_std: float = 0.40,
    head_std: float | None = None,
    head_command_name: str = "head_pose",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Multiplicative goal score vs the commanded posture (height·upright·pose
    [·head]).

    The posture-conditioned version of ``standing_composite_score``: a
    deficiency in any factor collapses the whole term, so partial-sum
    compromises (plank, flop, lean) never pay. Both rest states demand an
    upright trunk, so the upright factor is posture-independent.

    ``head_std`` (optional): adds a fourth factor on the neck/head joints vs
    the ``head_pose`` command (same error convention as head_pose_tracking).
    Without it the goal state is head-blind: the trained policy rested with
    the head dangling to the floor — trunk upright, legs in pose, z on target
    all held while the head hung, costing only the light tracking term. With
    the factor, "arrived" REQUIRES the head at its commanded pose, so head
    assist stays free mid-transition (composite is ≈0 there anyway) but must
    be retracted to collect the goal reward.
    """
    asset = env.scene[asset_cfg.name]
    _, target = _posture_targets(env, asset, command_name, sit_overrides)
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)

    height_score = torch.exp(-((z - target_z) / height_std) ** 2)

    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright_score = torch.exp(-tilt_sq / (upright_std * upright_std))

    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    pose_err_sq = ((joint_pos - target[:, joint_indices]) ** 2).mean(dim=-1)
    pose_score = torch.exp(-pose_err_sq / (pose_std * pose_std))

    score = height_score * upright_score * pose_score

    if head_std is not None:
        error = head_pose_error(env, head_command_name, asset_cfg)
        head_err_sq = error.square().mean(dim=-1)
        score = score * torch.exp(-head_err_sq / (head_std * head_std))

    return score
