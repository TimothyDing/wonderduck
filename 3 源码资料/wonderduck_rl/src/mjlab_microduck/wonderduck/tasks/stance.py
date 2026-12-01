"""Foot orientation and spacing during pickup."""
import math
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat
from mjlab_microduck.tasks.mdp import phase_pose_blend

def phase_foot_allowance(env, command_name, stand, down,
                         descent_end, hold_end, rise_end):
    """Open a reaching envelope, then close it with the commanded rise."""
    command = env.command_manager.get_command(command_name)
    phase = (torch.atan2(command[:, 1], command[:, 0]) / (2 * math.pi)) % 1.
    blend = phase_pose_blend(phase, descent_end, hold_end, rise_end)
    return stand + (down - stand) * blend

def phase_feet_heading_cost(env, asset_cfg, command_name, stand_tolerance,
                            down_tolerance, stand_common_tolerance,
                            down_common_tolerance, scale, **phase_params):
    """Allow the reaching pivot, but charge excessive or one-sided foot yaw."""
    data = env.scene[asset_cfg.name].data
    feet = data.site_quat_w[:, asset_cfg.site_ids]
    axis = torch.zeros_like(feet[..., :3])
    axis[..., 0] = 1.
    forward = quat_apply_inverse(
        yaw_quat(data.root_link_quat_w)[:, None].expand_as(feet), quat_apply(feet, axis),
    )
    yaw = torch.atan2(forward[..., 1], forward[..., 0])
    tolerance = phase_foot_allowance(
        env, command_name, stand_tolerance, down_tolerance, **phase_params,
    )
    common_tolerance = phase_foot_allowance(
        env, command_name, stand_common_tolerance, down_common_tolerance, **phase_params,
    )
    each = ((yaw.abs() - tolerance[:, None]).clamp_min(0.) / scale).square().sum(1)
    common = torch.atan2(yaw.sin().mean(1), yaw.cos().mean(1))
    asymmetric = ((common.abs() - common_tolerance).clamp_min(0.) / scale).square()
    # No contact/height gate: lifting or crouching must not erase the error.
    return each + asymmetric

def phase_feet_stagger_cost(env, asset_cfg, command_name, stand_tolerance,
                            down_tolerance, scale, **phase_params):
    """Bound forward foot separation independently of lateral stance width."""
    data = env.scene[asset_cfg.name].data
    feet = data.site_pos_w[:, asset_cfg.site_ids]
    delta = quat_apply_inverse(yaw_quat(data.root_link_quat_w), feet[:, 0] - feet[:, 1])
    tolerance = phase_foot_allowance(
        env, command_name, stand_tolerance, down_tolerance, **phase_params,
    )
    return ((delta[:, 0].abs() - tolerance).clamp_min(0.) / scale).square()

def phase_feet_width_cost(env, asset_cfg, command_name, stand_width, down_width,
                          tolerance, scale, **phase_params):
    """Keep reaching width near a phase target without copying another geometry."""
    if min(stand_width, down_width, scale) <= 0 or tolerance < 0:
        raise ValueError("Foot widths and scale must be positive; tolerance nonnegative")
    data = env.scene[asset_cfg.name].data
    feet = data.site_pos_w[:, asset_cfg.site_ids]
    delta = quat_apply_inverse(yaw_quat(data.root_link_quat_w), feet[:, 0] - feet[:, 1])
    target = phase_foot_allowance(
        env, command_name, stand_width, down_width, **phase_params,
    )
    return (((delta[:, 1] - target).abs() - tolerance).clamp_min(0.) / scale).square()
