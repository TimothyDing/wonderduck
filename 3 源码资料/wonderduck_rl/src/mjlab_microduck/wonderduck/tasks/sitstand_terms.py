"""Sit/stand reward functions from the selected current recipe."""

from __future__ import annotations
import math
import torch
from mjlab.envs.mdp.rewards import action_rate_l2
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_inv, quat_mul
from mjlab_microduck.tasks import mdp
from ..position_target_filter import quantize_position_targets
from .sitstand_commands import AutonomousCommand
from . import sitstand_posture as posture

def varied_standing_reset(env, env_ids, **params):
    """Only set initial states; no forces or state writes during policy motion."""
    mdp.set_random_ground_state(env, env_ids, **params)
    if env_ids is None or len(env_ids) == 0:
        return
    robot = env.scene['robot']
    if len(robot.joint_names) != 14:
        raise ValueError('Autonomous standing coverage requires the public fourteen-axis layout')
    ground = env.scene.terrain.env_origins[env_ids, 2]
    is_standing = env.sim.data.qpos[env_ids, 2] - ground > 0.09
    selected = env_ids[is_standing].long()
    knee = torch.empty(len(selected), device=env.device).uniform_(math.radians(-2.0), math.radians(8.0))
    balance = torch.empty(len(selected), device=env.device).uniform_(math.radians(-3.0), math.radians(3.0))
    offsets = dict(hip_pitch=-knee / 2.0 + balance, knee=knee, ankle=-knee / 2.0 - balance)
    for side, sign in (('left', 1.0), ('right', -1.0)):
        for joint, offset in offsets.items():
            column = 7 + list(robot.joint_names).index(side + '_' + joint)
            env.sim.data.qpos[selected, column] += sign * offset
    term = env.command_manager.get_term('twist')
    if not isinstance(term, AutonomousCommand):
        raise ValueError('The reset coverage and command schedule must be installed together')
    term.schedule_standing(selected)


def seated_arrival_gate(position, home, height, sit_overrides, seated_joint_indices, pose_std, sit_z, band_full, band_zero):
    """Use the existing physical height band and seated joint match together."""
    if not 0.0 <= band_full < band_zero or pose_std <= 0.0:
        raise ValueError('Invalid seated arrival scales')
    seated = home.clone()
    for index, value in sit_overrides.items():
        seated[:, index] = value
    error = position[:, seated_joint_indices] - seated[:, seated_joint_indices]
    pose = torch.exp(-error.square().mean(dim=1) / pose_std ** 2)
    z = ((band_zero - (height - sit_z).abs()) / (band_zero - band_full)).clamp(0.0, 1.0)
    return pose * z.square() * (3.0 - 2.0 * z)


def sitting_settling_upright(env, pitch_weight_ratio, band_full, band_zero, **params):
    baseline = arrival_upright(env, **params)
    robot = env.scene[params['asset_cfg'].name]
    data = robot.data
    height = data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    gate = seated_arrival_gate(mdp._servo_joint_pos(env, robot), mdp._servo_default_joint_pos(env, robot), height, params['sit_overrides'], params['seated_joint_indices'], params['pose_std'], params['sit_z'], band_full, band_zero)
    quat = data.root_link_quat_w
    pitch_sin = 2.0 * (quat[:, 0] * quat[:, 2] - quat[:, 3] * quat[:, 1])
    pitch_tilt = 1.0 - (1.0 - pitch_sin.square()).clamp_min(0.0).sqrt()
    precision = torch.exp(-pitch_tilt / params['upright_std'] ** 2)
    height_match = torch.exp(-((height - params['sit_z']) / params['height_std']).square())
    upright = mdp.body_upright_linear(env, asset_cfg=params['asset_cfg'])
    cost = gate * (upright.clamp_min(0.0) * (1.0 - height_match) * (1.0 - precision) + pitch_weight_ratio * data.root_link_ang_vel_b[:, 1].square())
    sitting = env.command_manager.get_command(params['command_name'])[:, 0] >= 0.5
    return baseline - torch.where(sitting, cost, torch.zeros_like(cost))


def standing_pose_score(env, pose_function, home_std, home_strength, **params):
    """Restore the existing per-axis HOME refinement for the standing phase."""
    original = pose_function(env, **params)
    robot = env.scene[params['feet_cfg'].name]
    indices = params['joint_indices']
    error = mdp._servo_joint_pos(env, robot)[:, indices] - mdp._servo_default_joint_pos(env, robot)[:, indices]
    scores = torch.exp(-(error / home_std).square())
    fine = 0.5 * (scores.mean(dim=1) + scores.amin(dim=1))
    command = params['command_name']
    standing = env.command_manager.get_command(command)[:, 0] < 0.5
    alpha = env.command_manager.get_term(command).alpha
    return original * (1.0 - home_strength * standing * (1.0 - alpha) * (1.0 - fine))


def complete_pose_credit(leg_error, head_error, leg_std, head_std):
    """Every actual joint error reduces credit; large errors retain a gradient."""
    if min(leg_std, head_std) <= 0.0:
        raise ValueError('Complete standing requires positive existing pose scales')
    error = (leg_error / leg_std).square().sum(dim=1) + (head_error / head_std).square().sum(dim=1)
    return 1.0 / (1.0 + error)


def completed_stillness(env, reward_function, leg_std, **params):
    original = reward_function(env, **params)
    native = mdp.posture_stillness(env, **{name: params[name] for name in ('command_name', 'sit_z', 'stand_z', 'band_full', 'band_zero', 'vel_std', 'tilt_full_deg', 'tilt_zero_deg', 'asset_cfg')})
    robot = env.scene[params['asset_cfg'].name]
    indices = params['joint_indices']
    leg_error = (mdp._servo_joint_pos(env, robot) - mdp._servo_default_joint_pos(env, robot))[:, indices]
    head_error = posture.head_pose_error(env, params['head_command_name'], params['asset_cfg'])
    precision = complete_pose_credit(leg_error, head_error, leg_std, params['head_std'])
    standing = env.command_manager.get_command(params['command_name'])[:, 0] < 0.5
    return original - torch.where(standing, native * (1.0 - precision), torch.zeros_like(original))


def endpoint_stillness(env, command_name, sit_z, stand_z, band_full, band_zero, vel_std, tilt_full_deg, tilt_zero_deg, joint_indices, seated_joint_indices, sit_overrides, pose_std, head_std, head_command_name, angular_weight_ratio, head_cfg, asset_cfg):
    """Credit quiet physical arrival without changing the posture command."""
    if not 0.0 <= band_full < band_zero or min(vel_std, pose_std, head_std) <= 0.0 or angular_weight_ratio <= 0.0 or (head_cfg.name != asset_cfg.name):
        raise ValueError('Invalid endpoint stability score parameters')
    original = mdp.posture_stillness(env, command_name, sit_z, stand_z, band_full, band_zero, vel_std, tilt_full_deg, tilt_zero_deg, asset_cfg)
    robot = env.scene[asset_cfg.name]
    data = robot.data
    position = mdp._servo_joint_pos(env, robot)
    home = mdp._servo_default_joint_pos(env, robot)
    seated = home.clone()
    for index, value in sit_overrides.items():
        seated[:, index] = value
    stand_error = position[:, joint_indices] - home[:, joint_indices]
    sit_error = position[:, seated_joint_indices] - seated[:, seated_joint_indices]
    stand_pose = torch.exp(-stand_error.square().mean(dim=1) / pose_std ** 2)
    sit_pose = torch.exp(-sit_error.square().mean(dim=1) / pose_std ** 2)
    sitting = env.command_manager.get_command(command_name)[:, 0] >= 0.5
    pose = torch.where(sitting, sit_pose, stand_pose)
    target_z = torch.where(sitting, pose.new_tensor(sit_z), pose.new_tensor(stand_z))
    height = data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    z = ((band_zero - (height - target_z).abs()) / (band_zero - band_full)).clamp(0.0, 1.0)
    z_gate = z.square() * (3.0 - 2.0 * z)
    quat = data.root_link_quat_w
    upright = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
    cosine_full, cosine_zero = (math.cos(math.radians(tilt_full_deg)), math.cos(math.radians(tilt_zero_deg)))
    tilt = ((upright - cosine_zero) / (cosine_full - cosine_zero)).clamp(0.0, 1.0)
    tilt_gate = tilt.square() * (3.0 - 2.0 * tilt)
    endpoint_gate = pose * z_gate * tilt_gate
    head_error = posture.head_pose_error(env, head_command_name, asset_cfg)
    head_alignment = torch.exp(-head_error.square().mean(dim=1) / head_std ** 2)
    linear_speed = data.root_link_lin_vel_w.norm(dim=1)
    endpoint = endpoint_gate * head_alignment * torch.exp(-(linear_speed / vel_std).square())
    trunk = data.root_link_ang_vel_w
    head = data.body_link_ang_vel_w[:, head_cfg.body_ids, :].squeeze(1)
    if head.shape != trunk.shape:
        raise ValueError('Endpoint stability requires one head body')
    independent_head = torch.minimum(head.square().sum(dim=1), (head - trunk).square().sum(dim=1))
    angular = trunk[:, :2].square().sum(dim=1) + head_alignment * independent_head
    return torch.maximum(original, endpoint) - angular_weight_ratio * endpoint_gate * angular


def standing_joint_error(env, base_function, reward_function, command_name, joint_indices, released_joint_indices, sit_overrides, endpoint_composite_params, stillness_vel_std, standing_worst_joint_weight, **params):
    """Use the existing worst-axis L1 only for the standing command."""
    arguments = (env, base_function, reward_function, command_name, joint_indices, released_joint_indices, sit_overrides, endpoint_composite_params, stillness_vel_std)
    original = settled_arrival(*arguments, **params)
    worst_params = dict(params, worst_joint_weight=standing_worst_joint_weight)
    standing_score = settled_arrival(*arguments, **worst_params)
    standing = env.command_manager.get_command(command_name)[:, 0] < 0.5
    return torch.where(standing, standing_score, original)


def measured_target_rate(env, action_name, command_name, leg_joint_indices):
    """Price reversals during descent without double-charging steady leg motion."""
    manager = env.action_manager
    term = manager.get_term(action_name)
    if term.cfg.clip is not None:
        raise ValueError('Target scoring requires the existing unclipped action term')
    action_index = manager.active_terms.index(action_name)
    start = sum(manager.action_term_dim[:action_index])
    stop = start + term.action_dim
    target_ids = [int(index) for index in term.target_ids]
    if len(target_ids) != term.action_dim or len(set(target_ids)) != len(target_ids):
        raise ValueError('Target scoring requires an explicit unique actuator order')
    leg_set = set(leg_joint_indices)
    leg_columns = [i for i, joint in enumerate(target_ids) if joint in leg_set]
    if len(leg_columns) != len(leg_set) or not leg_columns:
        raise ValueError('Leg joints do not match the position-action target order')
    limits = env.scene[term.cfg.entity_name].data.joint_pos_limits[:, term.target_ids]

    def physical_targets(action):
        target = action[:, start:stop] * term.scale + term.offset
        target = torch.clamp(target, min=limits[..., 0], max=limits[..., 1])
        return quantize_position_targets(target.double(), floor=torch.floor, clamp=torch.clamp).to(action.dtype)
    current, previous, older = (physical_targets(action) for action in (manager.action, manager.prev_action, manager.prev_prev_action))
    delta, previous_delta = (current - previous, previous - older)
    ordinary = delta.square().sum(dim=1)
    leg_delta = delta[:, leg_columns]
    reversal = (-leg_delta * previous_delta[:, leg_columns]).clamp_min(0.0).sum(dim=1)
    descent = ordinary - leg_delta.square().sum(dim=1) + reversal
    sitting = env.command_manager.get_command(command_name)[:, 0] >= 0.5
    in_descent = sitting & ~posture_rest_weight(env, command_name)
    return action_rate_l2(env) + torch.where(in_descent, descent, ordinary)


def inward_components(root_quaternion, foot_quaternions, home_yaw):
    """Measure foot axes in the trunk frame, positive towards the midline."""
    if root_quaternion.ndim != 2 or root_quaternion.shape[1] != 4 or foot_quaternions.shape != (len(root_quaternion), 2, 4) or (len(home_yaw) != 2):
        raise ValueError('Inward guidance requires one trunk and two foot orientations')
    axis = torch.zeros_like(foot_quaternions[..., :3])
    axis[..., 0] = 1.0
    forward = quat_apply(foot_quaternions, axis)
    trunk = root_quaternion[:, None].expand_as(foot_quaternions)
    forward = quat_apply_inverse(trunk, forward)
    yaw = forward.new_tensor(home_yaw)
    lateral = -yaw.sin() * forward[..., 0] + yaw.cos() * forward[..., 1]
    return torch.stack((-lateral[:, 0], lateral[:, 1]), dim=1)


def seated_inward_credit(env, command_name, feet_cfg, home_yaw, stillness_params):
    """Reuse the earlier direction-only preference at a stable seated pose."""
    data = env.scene[feet_cfg.name].data
    components = inward_components(data.root_link_quat_w, data.site_quat_w[:, feet_cfg.site_ids], home_yaw)
    score = (1.0 + 0.5 * (components.mean(dim=1) + components.amin(dim=1))) / 2.0
    flag = env.command_manager.get_command(command_name)[:, 0] >= 0.5
    return score * (flag & posture_rest_weight(env, command_name)) * mdp.posture_stillness(env, **stillness_params)


def seated_pose_selection(env, reward_function, command_name, joint_indices, released_joint_indices, sit_overrides, **params):
    """Release the seated hip-roll targets without rescaling the other axes."""
    full = reward_function(env, command_name=command_name, joint_indices=joint_indices, sit_overrides=sit_overrides, **params)
    position = mdp._servo_joint_pos(env, env.scene['robot'])
    relaxed = dict(sit_overrides)
    for index in released_joint_indices:
        relaxed[index] = position[:, index]
    seated = reward_function(env, command_name=command_name, joint_indices=joint_indices, sit_overrides=relaxed, **params)
    flag = env.command_manager.get_command(command_name)[:, 0] >= 0.5
    return torch.where(flag & posture_rest_weight(env, command_name), seated, full)


def seated_joint_error(env, base_function, reward_function, command_name, joint_indices, released_joint_indices, sit_overrides, endpoint_composite_params, stillness_vel_std, standing_worst_joint_weight, seated_worst_joint_weight, **params):
    """Price the worst seated axis only after the original sitting ramp."""
    arguments = (env, base_function, reward_function, command_name, joint_indices, released_joint_indices, sit_overrides, endpoint_composite_params, stillness_vel_std)
    original = standing_joint_error(*arguments, standing_worst_joint_weight=standing_worst_joint_weight, **params)
    seated_params = dict(params, worst_joint_weight=seated_worst_joint_weight)
    seated_score = settled_arrival(*arguments, **seated_params)
    sitting = env.command_manager.get_command(command_name)[:, 0] >= 0.5
    return torch.where(sitting & posture_rest_weight(env, command_name), seated_score, original)


def settled_arrival(env, base_function, reward_function, command_name, joint_indices, released_joint_indices, sit_overrides, endpoint_composite_params, stillness_vel_std, **params):
    """Allow HOME credit near standing height with low trunk linear speed."""
    native = base_function(env, reward_function, command_name, joint_indices, released_joint_indices, sit_overrides, **params)
    endpoint_composite = posture.posture_composite(env, **endpoint_composite_params)
    if reward_function is posture.posture_composite:
        endpoint = endpoint_composite
    elif reward_function is posture.posture_pose_l1:
        endpoint = reward_function(env, command_name=command_name, joint_indices=joint_indices, sit_overrides={}, **params)
    else:
        raise ValueError('Settled standing guidance requires an existing posture score')
    speed = env.scene['robot'].data.root_link_lin_vel_w.norm(dim=-1)
    linear_stillness = torch.exp(-(speed / stillness_vel_std) ** 2)
    credit = endpoint_composite * linear_stillness * (endpoint - native).clamp_min(0.0)
    standing = env.command_manager.get_command(command_name)[:, 0] < 0.5
    return torch.where(standing, native + credit, native)


def goal_approach_rate(position, velocity, target, scales):
    """Signed knee-goal distance reduction per existing HOME-to-SIT excursion."""
    if position.shape != velocity.shape or position.shape != target.shape or position.shape[1] != len(scales) or (min(scales) <= 0.0):
        raise ValueError('Goal progress needs matching states and positive seated excursions')
    return -(torch.sign(position - target) * velocity / position.new_tensor(scales)).mean(dim=1)


def seated_head_precision(head_error, quaternion, head_std, upright_std):
    """Apply the existing precision scales to all four commanded head axes."""
    if min(head_std, upright_std) <= 0.0 or head_error.ndim != 2 or head_error.shape[1] != 4:
        raise ValueError('Seated precision requires four axes and positive existing scales')
    head = 1.0 / (1.0 + (head_error / head_std).square().sum(dim=1))
    w, x, y, z = quaternion.unbind(dim=1)
    sin_pitch = 2.0 * (w * y - z * x)
    tilt = 1.0 - (1.0 - sin_pitch.square()).clamp_min(0.0).sqrt()
    return head * torch.exp(-tilt / upright_std ** 2)


def seated_head_stillness(env, source_function, upright_std, **params):
    """Limit seated rest credit by command error, keeping existing costs."""
    original = source_function(env, **params)
    native_params = {name: params[name] for name in ('command_name', 'sit_z', 'stand_z', 'band_full', 'band_zero', 'vel_std', 'tilt_full_deg', 'tilt_zero_deg', 'asset_cfg')}
    native = mdp.posture_stillness(env, **native_params)
    head_error = posture.head_pose_error(env, params['head_command_name'], params['asset_cfg'])
    quat = env.scene[params['asset_cfg'].name].data.root_link_quat_w
    precision = seated_head_precision(head_error, quat, params['head_std'], upright_std)
    sitting = env.command_manager.get_command(params['command_name'])[:, 0] >= 0.5
    return original - torch.where(sitting, native * (1.0 - precision), torch.zeros_like(original))


def sitting_goal_with_unfinished_cost(env, **params):
    """Use actual knee progress and price waiting before seated arrival."""
    robot = env.scene[params['asset_cfg'].name]
    position = mdp._servo_joint_pos(env, robot)
    home = mdp._servo_default_joint_pos(env, robot)
    seated = home.clone()
    for index, value in params['sit_overrides'].items():
        seated[:, index] = value
    knees = params['progress_joint_indices']
    velocity = mdp._servo_joint_vel(env, robot)
    rate = goal_approach_rate(position[:, knees], velocity[:, knees], seated[:, knees], params['progress_scales'])
    remaining = unfinished_sit_fraction(position[:, knees], home[:, knees], seated[:, knees])
    height = robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    arrival = seated_arrival_gate(position, home, height, params['sit_overrides'], params['seated_joint_indices'], params['std'], params['sit_z'], params['band_full'], params['band_zero'])
    command = env.command_manager.get_term(params['command_name'])
    sitting = env.command_manager.get_command(params['command_name'])[:, 0] >= 0.5
    progress = (rate - command.alpha.clamp(0.0, 1.0) * remaining) * (1.0 - arrival)
    return torch.where(sitting, progress, torch.zeros_like(progress))


def unfinished_sit_fraction(position, home, seated):
    """Distance still to go from HOME to SIT, with each knee scored once."""
    if position.shape != home.shape or position.shape != seated.shape:
        raise ValueError('Sitting progress requires matching knee positions')
    travel = seated - home
    return ((seated - position) / travel).clamp(0.0, 1.0).mean(dim=1)


def mirrored_seated_pose_score(env, command_name, sit_overrides, joint_indices, std, feet_cfg):
    """Retain the existing pose score and compare both soles at seated rest."""
    baseline = posture.posture_pose_match(env, command_name, sit_overrides, joint_indices, std)
    robot = env.scene['robot']
    home = mdp._servo_default_joint_pos(env, robot)
    seated = home.clone()
    for index, value in sit_overrides.items():
        seated[:, index] = value
    command = env.command_manager.get_command(command_name)[:, 0]
    target = torch.where((command >= 0.5)[:, None], seated, home)
    position = mdp._servo_joint_pos(env, robot)[:, joint_indices]
    endpoint = torch.exp(-((position - target[:, joint_indices]) / std).square()).mean(dim=1)
    score = torch.maximum(baseline, endpoint)
    angle = mirrored_sole_angle(env, feet_cfg)
    symmetry = torch.exp(-(angle / std).square())
    seated_rest = (command >= 0.5) & posture_rest_weight(env, command_name)
    return score * torch.where(seated_rest, symmetry, torch.ones_like(symmetry))


def refined_seated_pose_score(env, command_name, sit_overrides, joint_indices, std, feet_cfg):
    """Retain the previous score and refine residual seated differences."""
    previous = mirrored_seated_pose_score(env, command_name, sit_overrides, joint_indices, std, feet_cfg)
    data = env.scene[feet_cfg.name].data
    feet = data.site_pos_w[:, feet_cfg.site_ids]
    if feet.ndim != 3 or feet.shape[1:] != (2, 3):
        raise ValueError('The refinement requires left and right foot sites')
    rotation = data.root_link_quat_w[:, None].expand(-1, 2, -1)
    local = quat_apply_inverse(rotation, feet - data.root_link_pos_w[:, None])
    forward_difference = local[:, 0, 0] - local[:, 1, 0]
    angle = mirrored_sole_angle(env, feet_cfg)
    orientation = torch.exp(-(angle / 0.2).square())
    forward = torch.exp(-(forward_difference / 0.01).square())
    seated = env.command_manager.get_command(command_name)[:, 0] >= 0.5
    at_rest = seated & posture_rest_weight(env, command_name)
    factor = 0.25 * orientation + 0.75 * forward
    return previous * torch.where(at_rest, factor, torch.ones_like(factor))


def mirrored_sole_angle(env, feet_cfg):
    """Return the angle between the left sole and the mirrored right sole.

    The reflection is across the trunk sagittal plane. It is applied to both
    the trunk-frame and sole-frame lateral axes, producing a proper rotation.
    Thus matching inward or outward directions are equally valid.
    """
    data = env.scene[feet_cfg.name].data
    feet = data.site_quat_w[:, feet_cfg.site_ids]
    if feet.ndim != 3 or feet.shape[1:] != (2, 4):
        raise ValueError('The sole symmetry score requires left and right sites')
    trunk_inv = quat_inv(data.root_link_quat_w)[:, None].expand_as(feet)
    local = quat_mul(trunk_inv, feet)
    right = local[:, 1] * local.new_tensor([1.0, -1.0, 1.0, -1.0])
    delta = quat_mul(quat_conjugate(local[:, 0]), right)
    return 2.0 * torch.atan2(torch.linalg.vector_norm(delta[:, 1:], dim=-1), delta[:, 0].abs())


def outward_target_cost(position, home, target, joint_indices, pose_std, worst_weight):
    """Score goals that push an already displaced joint further from HOME."""
    if pose_std <= 0.0 or not 0.0 <= worst_weight <= 1.0:
        raise ValueError('Invalid terminal-direction score scales')
    displaced = position[:, joint_indices] - home[:, joint_indices]
    commanded = target[:, joint_indices] - position[:, joint_indices]
    outward = (displaced * commanded).clamp_min(0.0) / pose_std ** 2
    return (1.0 - worst_weight) * outward.mean(dim=1) + worst_weight * outward.amax(dim=1)


def terminal_stillness(env, action_name, worst_weight, **params):
    """Keep existing endpoint scoring and gently price outward standing goals."""
    original = endpoint_stillness(env, **params)
    manager = env.action_manager
    term = manager.get_term(action_name)
    if term.cfg.clip is not None:
        raise ValueError('Terminal scoring requires the original unclipped action')
    action_index = manager.active_terms.index(action_name)
    first = sum(manager.action_term_dim[:action_index])
    last = first + term.action_dim
    robot = env.scene[term.cfg.entity_name]
    target_ids = [int(index) for index in term.target_ids]
    servo_ids = [int(index) for index in mdp._servo_joint_ids(env, robot)]
    if len(target_ids) != term.action_dim or len(set(target_ids)) != len(target_ids) or len(set(servo_ids)) != len(servo_ids) or (set(target_ids) != set(servo_ids)):
        raise ValueError('Terminal scoring requires the full uniquely ordered servo action')
    limits = robot.data.joint_pos_limits[:, target_ids]
    action = manager.action[:, first:last]
    goal = torch.clamp(action * term.scale + term.offset, min=limits[..., 0], max=limits[..., 1])
    goal = quantize_position_targets(goal.double(), floor=torch.floor, clamp=torch.clamp).to(action.dtype)
    target = goal[:, [target_ids.index(index) for index in servo_ids]]
    position = mdp._servo_joint_pos(env, robot)
    home = mdp._servo_default_joint_pos(env, robot)
    cost = outward_target_cost(position, home, target, params['joint_indices'], params['pose_std'], worst_weight)
    standing = env.command_manager.get_command(params['command_name'])[:, 0] < 0.5
    gate = original.clamp(0.0, 1.0) * standing
    return original - gate * cost


def arrival_upright(env, asset_cfg, command_name, joint_indices, seated_joint_indices, sit_overrides, pose_std, sit_z, stand_z, height_std, upright_std):
    """Keep the old upright reward, with extra precision near either endpoint.

    Both smooth proximity scores and the upright scale come from existing
    posture rewards. There is no switch-time gate or required angle. The
    seated roll axes stay free for the existing toe-in guidance.
    """
    if min(pose_std, height_std, upright_std) <= 0.0:
        raise ValueError('Existing posture score scales must be positive')
    asset = env.scene[asset_cfg.name]
    upright = mdp.body_upright_linear(env, asset_cfg=asset_cfg)
    position = mdp._servo_joint_pos(env, asset)
    home = mdp._servo_default_joint_pos(env, asset)
    seated = home.clone()
    for index, value in sit_overrides.items():
        seated[:, index] = value
    stand_error = position[:, joint_indices] - home[:, joint_indices]
    sit_error = position[:, seated_joint_indices] - seated[:, seated_joint_indices]
    stand_pose = torch.exp(-stand_error.square().mean(dim=1) / pose_std ** 2)
    sit_pose = torch.exp(-sit_error.square().mean(dim=1) / pose_std ** 2)
    sitting = env.command_manager.get_command(command_name)[:, 0] >= 0.5
    pose = torch.where(sitting, sit_pose, stand_pose)
    target_height = torch.where(sitting, upright.new_tensor(sit_z), upright.new_tensor(stand_z))
    height = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    height_match = torch.exp(-((height - target_height) / height_std).square())
    tilt = (1.0 - upright).clamp_min(0.0)
    precision = torch.exp(-tilt / upright_std ** 2)
    return upright - upright.clamp_min(0.0) * pose * height_match * (1.0 - precision)


def posture_rest_weight(env, command_name):
    """End correction grace with the ramp; bad posture cannot extend it."""
    target = env.command_manager.get_command(command_name)[:, 0]
    blend = env.command_manager.get_term(command_name).alpha
    return (target - blend).abs() < 1e-05


def posture_yaw_motion_cost(env, asset_cfg, tolerance, scale):
    """Discourage accumulated turning without taxing required pitch motion."""
    if tolerance < 0 or scale <= 0:
        raise ValueError('Invalid yaw-rate tolerances')
    rate = env.scene[asset_cfg.name].data.root_link_ang_vel_w[:, 2].abs()
    return (rate - tolerance).clamp_min(0.0) / scale
