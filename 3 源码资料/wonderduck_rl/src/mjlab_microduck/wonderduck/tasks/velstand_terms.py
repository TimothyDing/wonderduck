"""Commands, resets and rewards for the wonderduck walk-and-recover task."""

from __future__ import annotations
from dataclasses import dataclass, fields
import math
from typing import Optional
import numpy as np
import torch
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab_microduck.tasks.mdp import (
    UniformPoseCommand, UniformPoseCommandCfg, _CROUCH_ANCHOR_BY_NAME,
    _env_origin_z, _servo_joint_ids, _uniform_random_quat, randomize_servo_joints_uniform,
    set_random_ground_state, set_random_prone_orientation,
)
from .geometry import HEAD_JOINT_NAMES
from .wonderduck_standup_env_cfg import head_limits_at_mechanical_stops
from .velocity.commands import VelocityCommandCommandOnly, VelocityCommandCommandOnlyCfg
from .velocity.tracking import HeadingRateMeasurement, head_pose_error

COMMAND_ALPHA = .2
CONTROL_PERIOD_S = .02
NECK_TARGET_RANGE = (math.radians(-70.), math.radians(55.))
HEAD_JOINTS = ('neck_pitch', 'head_pitch', 'head_yaw', 'head_roll')
_DEFAULT_ASSET_CFG = SceneEntityCfg('robot')

class DirectionalCommand(VelocityCommandCommandOnly):
    """Practice pure directions and fast, continuous command transitions."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._ramp_start = torch.zeros_like(self.vel_command_b)
        self._ramp_target = torch.zeros_like(self.vel_command_b)
        self._ramp_remaining = torch.zeros(env.num_envs, device=self.device)

    def reset(self, env_ids):
        self._ramp_start[env_ids] = 0.0
        self._ramp_target[env_ids] = 0.0
        self._ramp_remaining[env_ids] = 0.0
        return super().reset(env_ids)

    def _resample(self, env_ids):
        transition_time = float(getattr(self.cfg, 'transition_time', 0.0))
        previous = self.vel_command_b[env_ids].clone() if len(env_ids) else None
        super()._resample(env_ids)
        if transition_time > 0.0 and len(env_ids):
            target = self.vel_command_b[env_ids].clone()
            target[self.is_standing_env[env_ids]] = 0.0
            starts_moving = previous.norm(dim=1) > 0.02
            targets_moving = target.norm(dim=1) > 0.02
            rest_transition = ~(starts_moving & targets_moving)
            self._ramp_start[env_ids] = previous
            self._ramp_target[env_ids] = target
            self._ramp_remaining[env_ids] = rest_transition * transition_time
            ramp_ids = env_ids[rest_transition]
            self.vel_command_b[ramp_ids] = previous[rest_transition]
            self.vel_command_w[ramp_ids] = previous[rest_transition]

    def _update_command(self):
        super()._update_command()
        transition_time = float(getattr(self.cfg, 'transition_time', 0.0))
        if transition_time <= 0.0 or not self._ramp_remaining.any():
            return
        active = self._ramp_remaining > 0.0
        self._ramp_remaining[active] = (self._ramp_remaining[active] - self._env.step_dt).clamp_min(0.0)
        alpha = 1.0 - self._ramp_remaining[active] / transition_time
        self.vel_command_b[active] = torch.lerp(self._ramp_start[active], self._ramp_target[active], alpha[:, None])
        self.vel_command_w[active] = self.vel_command_b[active]

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        eligible = ~self.is_standing_env[env_ids] & (self.vel_command_b[env_ids, :2].norm(dim=1) > 0.02)
        longitudinal, lateral = (self.cfg.rel_longitudinal_envs, self.cfg.rel_lateral_envs)
        if longitudinal < 0.0 or lateral < 0.0 or longitudinal + lateral > 1.0:
            raise ValueError('Directional command fractions must be nonnegative and sum to at most 1')
        draw = torch.rand(len(env_ids), device=self.device)
        buckets = ((0, draw < longitudinal, self.cfg.ranges.lin_vel_x, 0.35), (1, (draw >= longitudinal) & (draw < longitudinal + lateral), self.cfg.ranges.lin_vel_y, self.cfg.lateral_min_fraction))
        for axis, mask, (lo, hi), minimum_fraction in buckets:
            selected = env_ids[eligible & mask]
            sign = torch.where(torch.rand(len(selected), device=self.device) < 0.5, -1.0, 1.0)
            bound = torch.where(sign < 0, -lo, hi)
            speed = bound * (minimum_fraction + (1.0 - minimum_fraction) * torch.rand(len(selected), device=self.device))
            self.vel_command_b[selected] = 0.0
            self.vel_command_b[selected, axis] = speed * sign
            self.vel_command_w[selected] = self.vel_command_b[selected]


@dataclass(kw_only=True)
class DirectionalCommandCfg(VelocityCommandCommandOnlyCfg):
    rel_longitudinal_envs: float = 0.35
    rel_lateral_envs: float = 0.3
    lateral_min_fraction: float = 0.6
    transition_time: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.lateral_min_fraction) or not 0.0 < self.lateral_min_fraction <= 1.0:
            raise ValueError('lateral_min_fraction must lie in (0, 1]')
        if self.transition_time < 0.0:
            raise ValueError('transition_time must be nonnegative')

    def build(self, env):
        return DirectionalCommand(self, env)


class HardwareVelocityCommand(DirectionalCommand):
    """Add symmetric lateral samples and the recorded command transition."""

    def __init__(self, cfg, env):
        if abs(float(env.step_dt) - CONTROL_PERIOD_S) > 1e-09:
            raise ValueError('Recorded command filtering requires a 20 ms control period')
        super().__init__(cfg, env)
        self._applied_command = torch.zeros_like(self.vel_command_b)

    @property
    def command(self):
        return self._applied_command

    @property
    def target_command(self):
        return self.vel_command_b

    def reset(self, env_ids):
        result = super().reset(env_ids)
        self._applied_command[env_ids] = 0.0
        return result

    def _update_metrics(self):
        steps = self.cfg.resampling_time_range[1] / self._env.step_dt
        velocity = self.robot.data.root_link_lin_vel_b[:, :2]
        yaw_rate = self.robot.data.root_link_ang_vel_b[:, 2]
        self.metrics['error_vel_xy'] += torch.linalg.vector_norm(self.command[:, :2] - velocity, dim=-1) / steps
        self.metrics['error_vel_yaw'] += (self.command[:, 2] - yaw_rate).abs() / steps

    def _update_command(self):
        super()._update_command()
        self._applied_command.add_(COMMAND_ALPHA * (self.vel_command_b - self._applied_command))
        released = (self.vel_command_b == 0.0) & (self._applied_command.abs() < 0.001)
        self._applied_command.masked_fill_(released, 0.0)


@dataclass(kw_only=True)
class HardwareVelocityCommandCfg(DirectionalCommandCfg):

    def build(self, env):
        return HardwareVelocityCommand(self, env)


def head_target_ranges(robot_cfg):
    spec = robot_cfg.spec_fn()
    result = []
    for name in HEAD_JOINT_NAMES:
        lower, upper = map(float, spec.joint(name).range)
        home = float(robot_cfg.init_state.joint_pos[name])
        if name == 'neck_pitch':
            if not lower <= NECK_TARGET_RANGE[0] < home < NECK_TARGET_RANGE[1] <= upper:
                raise ValueError('The requested neck range differs from the public mechanical stops')
            lower, upper = NECK_TARGET_RANGE
        if not all((math.isfinite(value) for value in (lower, home, upper))) or not lower < home < upper:
            raise ValueError('Head HOME must lie inside its mechanical stops: ' + name)
        result.append((lower - home, upper - home))
    return tuple(result)


class BalancedHeadCommand(UniformPoseCommand):
    """Preserve neutral commands and sample reachable asymmetric head travel."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if len(env_ids) == 0:
            return
        active = self._command[env_ids].ne(0.0).any(dim=1)
        selected = env_ids[active & (torch.rand(len(env_ids), device=self.device) < self.cfg.coverage_fraction)]
        for axis, ((lower, upper), (_, current_upper)) in enumerate(zip(self.cfg.coverage_ranges, self.cfg.ranges, strict=True)):
            extent = min(-lower, upper)
            fraction = current_upper / extent
            negative = torch.rand(len(selected), device=self.device) < upper / (upper - lower)
            magnitude = torch.rand(len(selected), device=self.device)
            self._command[selected, axis] = fraction * magnitude * torch.where(negative, lower, upper)


@dataclass(kw_only=True)
class BalancedHeadCommandCfg(UniformPoseCommandCfg):
    coverage_ranges: tuple[tuple[float, float], ...] = ()
    coverage_fraction: float = 0.2

    def build(self, env):
        if len(self.ranges) != len(HEAD_JOINT_NAMES) or len(self.coverage_ranges) != len(HEAD_JOINT_NAMES) or (not 0.0 <= self.coverage_fraction <= 1.0) or (not 0.0 <= self.zero_command_prob <= 1.0):
            raise ValueError('Invalid balanced head command coverage')
        for (low, high), (full_low, full_high) in zip(self.ranges, self.coverage_ranges, strict=True):
            if not all((math.isfinite(value) for value in (low, high, full_low, full_high))) or not full_low < 0.0 < full_high or (not math.isclose(-low, high)) or (not 0.0 < high <= min(-full_low, full_high)):
                raise ValueError('Balanced head ranges must be reachable and symmetric around HOME')
        return BalancedHeadCommand(self, env)


def configure_head_coverage(cfg):
    """Add 20% full-range samples to the original neutral-command proportion."""
    full = head_target_ranges(cfg.scene.entities['robot'])
    stages = cfg.curriculum['head_pose_range'].params['range_stages']
    head = cfg.commands['head_pose']
    if not stages or type(head) is not UniformPoseCommandCfg:
        raise ValueError('Expected the original head command curriculum')
    final = stages[-1]['ranges']

    def symmetric(ranges):
        result = []
        for bounds, last, (lower, upper) in zip(ranges, final, full, strict=True):
            if not last[0] < 0.0 < last[1] or not bounds[0] < 0.0 < bounds[1]:
                raise ValueError('Original head command stages must straddle HOME')
            fraction = min(bounds[0] / last[0], bounds[1] / last[1])
            if not 0.0 < fraction <= 1.0:
                raise ValueError('Head command stage lies outside its final range')
            extent = fraction * min(-lower, upper)
            result.append((-extent, extent))
        return tuple(result)
    values = {item.name: getattr(head, item.name) for item in fields(head) if item.init}
    values['ranges'] = symmetric(head.ranges)
    cfg.commands['head_pose'] = BalancedHeadCommandCfg(**values, coverage_ranges=full)
    replacements = [symmetric(stage['ranges']) for stage in stages]
    for stage, ranges in zip(stages, replacements, strict=True):
        stage['ranges'] = ranges
    cfg.events['head_command_limits'] = EventTermCfg(func=head_limits_at_mechanical_stops, mode='startup', params={'asset_cfg': SceneEntityCfg('robot', joint_names=HEAD_JOINT_NAMES, preserve_order=True)})
    return cfg


def head_joints(robot):
    ids, names = robot.find_joints_by_actuator_names(tuple((f'^{name}$' for name in HEAD_JOINTS)))
    if tuple(names) != HEAD_JOINTS:
        raise ValueError('Head guidance requires the ordered neck and head joints')
    return ids


def feasible_error(env, command_name, asset_cfg, joints):
    robot = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    desired = robot.data.default_joint_pos[:, joints] + command
    limits = robot.data.joint_pos_limits[:, joints]
    feasible = torch.maximum(torch.minimum(desired, limits[..., 1]), limits[..., 0])
    return head_pose_error(env, command_name, asset_cfg) + desired - feasible


def tilt_gate(env, asset_cfg, full_deg, zero_deg):
    robot = env.scene[asset_cfg.name]
    quat = robot.data.root_link_quat_w
    cosine = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
    tilt = torch.rad2deg(torch.acos(cosine.clamp(-1.0, 1.0)))
    t = ((zero_deg - tilt) / (zero_deg - full_deg)).clamp(0.0, 1.0)
    return t.square() * (3.0 - 2.0 * t)


def head_is_free(env, sensor_name):
    found = env.scene.sensors[sensor_name].data.found
    if found is None:
        raise ValueError('Head guidance needs the head-ground contact found field')
    return ~(found.reshape(env.num_envs, -1) > 0).any(dim=1)


class FreeHeadReturn(ManagerTermBase):
    """Encourage command tracking during late recovery when the head is free."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._joints = head_joints(env.scene[cfg.params['asset_cfg'].name])
        self._recovering = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._settled_time = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._recovering[ids] = False
        self._settled_time[ids] = 0.0

    def __call__(self, env, command_name, sensor_name, smooth_rad, gate_tilt_full_deg, gate_tilt_zero_deg, settled_rad, settled_s, asset_cfg=SceneEntityCfg('robot')):
        error = feasible_error(env, command_name, asset_cfg, self._joints)
        free = head_is_free(env, sensor_name)
        quat = env.scene[asset_cfg.name].data.root_link_quat_w
        cosine = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
        fallen = (cosine < math.cos(math.radians(60.0))) | ~free & (cosine < math.cos(math.radians(35.0)))
        self._recovering |= fallen
        gate = tilt_gate(env, asset_cfg, gate_tilt_full_deg, gate_tilt_zero_deg)
        cost = (torch.sqrt(error.square() + smooth_rad ** 2) - smooth_rad).mean(dim=1)
        result = cost * gate * free * self._recovering
        settled = self._recovering & free & (cosine > math.cos(math.radians(20.0))) & (error.abs().amax(dim=1) <= settled_rad)
        self._settled_time = torch.where(settled, self._settled_time + float(env.step_dt), 0.0)
        self._recovering &= self._settled_time < settled_s
        return result


class AttainableHeadTracking(ManagerTermBase):
    """Keep the original wide Gaussian, scoring achievable encoder targets."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._joints = head_joints(env.scene[cfg.params.get('asset_cfg', SceneEntityCfg('robot')).name])

    def __call__(self, env, command_name='head_pose', std=0.5, asset_cfg=SceneEntityCfg('robot')):
        error = feasible_error(env, command_name, asset_cfg, self._joints)
        return torch.exp(-(error / std).square()).mean(dim=-1)


class AttainableHeadBias(ManagerTermBase):
    """Original gated head-bias cost with the same achievable target."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._joints = head_joints(env.scene[cfg.params.get('asset_cfg', SceneEntityCfg('robot')).name])
        self._bias = torch.zeros((env.num_envs, 4), device=env.device)

    def reset(self, env_ids=None):
        self._bias[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, command_name='head_pose', tau_s=1.0, gate_height_low=None, gate_height_high=0.11, gate_tilt_full_deg=20.0, gate_tilt_zero_deg=45.0, worst_joint_weight=0.0, asset_cfg=SceneEntityCfg('robot')):
        if tau_s <= 0.0 or not 0.0 <= worst_joint_weight <= 1.0 or (gate_height_low is not None and gate_height_low >= gate_height_high):
            raise ValueError('Invalid head-bias parameters')
        error = feasible_error(env, command_name, asset_cfg, self._joints)
        gate = None
        if gate_height_low is not None:
            data = env.scene[asset_cfg.name].data
            height = torch.nan_to_num(data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2])
            fraction = ((height - gate_height_low) / (gate_height_high - gate_height_low)).clamp(0.0, 1.0)
            gate = fraction.square() * (3.0 - 2.0 * fraction)
            quat = data.root_link_quat_w
            angle = torch.rad2deg(torch.acos((1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())).clamp(-1.0, 1.0)))
            fraction = ((gate_tilt_zero_deg - angle) / max(gate_tilt_zero_deg - gate_tilt_full_deg, 1e-06)).clamp(0.0, 1.0)
            gate *= fraction.square() * (3.0 - 2.0 * fraction)
            error = error * gate[:, None]
        self._bias[env.episode_length_buf <= 1] = 0.0
        alpha = min(1.0, float(env.step_dt) / tau_s)
        self._bias = (1.0 - alpha) * self._bias + alpha * error
        magnitude = self._bias.abs()
        result = -((1.0 - worst_joint_weight) * magnitude.mean(dim=-1) + worst_joint_weight * magnitude.amax(dim=-1))
        return result if gate is None else result * gate


class SustainedLateralVelocityCost(ManagerTermBase):
    """Price signed mean lateral tracking error equally in either direction."""

    def __init__(self, cfg, env):
        super().__init__(env)
        if min(cfg.params['time_constant'], cfg.params['scale']) <= 0.0:
            raise ValueError('Lateral error time constant and scale must be positive')
        self._alpha = 1.0 - math.exp(-float(env.step_dt) / cfg.params['time_constant'])
        self._error = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self._error[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, asset_cfg, command_name, time_constant, scale, gate_tilt_full_deg, gate_tilt_zero_deg):
        del time_constant
        command = env.command_manager.get_command(command_name)[:, 1]
        actual = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 1]
        gate = tilt_gate(env, asset_cfg, gate_tilt_full_deg, gate_tilt_zero_deg)
        active = command.ne(0.0) & (gate > 0.0)
        self._error = torch.where(active, self._error + self._alpha * (actual - command - self._error), 0.0)
        scaled = self._error / scale
        return (torch.sqrt(1.0 + scaled.square()) - 1.0) * gate * active


class ReleaseAngularSettling(ManagerTermBase):
    """Price remaining angular motion after allowing time for the first step."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._was_moving = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._released = torch.zeros_like(self._was_moving)
        self._age = torch.zeros(env.num_envs, device=env.device)
        self._heading = HeadingRateMeasurement(env)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._was_moving[ids] = False
        self._released[ids] = False
        self._age[ids] = 0.0
        self._heading.reset(env_ids)

    def __call__(self, env, command_name, head_command_name, ramp_start_s, ramp_end_s, gate_tilt_full_deg, gate_tilt_zero_deg, asset_cfg=SceneEntityCfg('robot')):
        if not 0.0 <= ramp_start_s < ramp_end_s or gate_tilt_full_deg >= gate_tilt_zero_deg:
            raise ValueError('Invalid stop-settling phase parameters')
        target = env.command_manager.get_term(command_name).target_command
        command = env.command_manager.get_command(command_name)
        moving = target.ne(0.0).any(dim=1)
        first = self._was_moving & ~moving
        active = ~moving & (self._released | first)
        self._age = torch.where(first, 0.0, torch.where(active, self._age + float(env.step_dt), 0.0))
        self._released.copy_(active)
        self._was_moving.copy_(moving)
        fraction = ((self._age - ramp_start_s) / (ramp_end_s - ramp_start_s)).clamp(0.0, 1.0)
        ramp = fraction.square() * (3.0 - 2.0 * fraction)
        robot = env.scene[asset_cfg.name]
        angular = robot.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :].squeeze(1)
        heading_rate = self._heading.measure(robot.data.heading_w)
        residual_yaw = heading_rate - command[:, 2]
        neutral_head = env.command_manager.get_command(head_command_name).eq(0.0).all(dim=1)
        gate = active * neutral_head * tilt_gate(env, asset_cfg, gate_tilt_full_deg, gate_tilt_zero_deg)
        return (angular[:, :2].square().sum(dim=1) + residual_yaw.square()) * ramp * gate


def configure_stop_guidance(env):
    """Keep original stop and action costs; add a modest physical-motion cost."""
    if 'release_angular_settling' in env.rewards:
        raise ValueError('Stop guidance is already configured')
    env.rewards['release_angular_settling'] = RewardTermCfg(func=ReleaseAngularSettling, weight=-0.05, params=dict(command_name='twist', head_command_name='head_pose', ramp_start_s=0.2, ramp_end_s=0.5, gate_tilt_full_deg=20.0, gate_tilt_zero_deg=40.0, asset_cfg=SceneEntityCfg('robot', body_names=('trunk_base',))))


def set_random_crouch_state(env: ManagerBasedRlEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg=_DEFAULT_ASSET_CFG, depth_min: float=0.35, depth_max: float=1.0, pitch_max_deg: float=55.0, joint_noise: float=0.12, z_stand: float=0.115, z_deep: float=0.06, joint_pose: Optional[dict]=None):
    """Reset selected envs into a random mid-recovery crouch.

    Reverse curriculum for the recovery last mile (velstand run-5 lesson):
    prone-init episodes spend most of their fallen budget getting TO the deep
    crouch and are recycled shortly after reaching it, so the crouch→stand
    mile gets almost no on-policy data — the policy converged to parking
    there. Seeding resets ACROSS that mile (depth λ ∈ [depth_min, depth_max]
    between standing and the deep-crouch anchor, trunk pitch and z scaled
    with λ) makes the frontier dense from step 0 of the episode.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    num = len(env_ids)
    asset: Entity = env.scene[asset_cfg.name]
    lam = torch.rand(num, device=env.device) * (depth_max - depth_min) + depth_min
    joints = asset.data.default_joint_pos[env_ids].clone()
    anchors = _CROUCH_ANCHOR_BY_NAME if joint_pose is None else joint_pose
    for name, anchor in anchors.items():
        ids, _ = asset.find_joints(f'^{name}$')
        j = ids[0]
        joints[:, j] = joints[:, j] + lam * (anchor - joints[:, j])
    noise_mask = torch.zeros(joints.shape[1], device=joints.device)
    noise_mask[_servo_joint_ids(env, asset)] = 1.0
    joints += (torch.rand_like(joints) * 2 - 1) * joint_noise * noise_mask
    pitch = lam * math.radians(pitch_max_deg) + (torch.rand(num, device=env.device) * 2 - 1) * math.radians(10.0)
    pitch = torch.clamp(pitch, min=math.radians(5.0))
    roll = (torch.rand(num, device=env.device) * 2 - 1) * math.radians(8.0)
    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)
    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    quat = torch.stack([qw, qx, qy, qz], dim=1)
    z = z_stand + lam * (z_deep - z_stand) + torch.rand(num, device=env.device) * 0.01
    env.sim.data.qpos[env_ids, 2] = z + _env_origin_z(env, env_ids)
    env.sim.data.qpos[env_ids, 3:7] = quat
    env.sim.data.qpos[env_ids, 7:] = joints
    env.sim.data.qvel[env_ids, :] = 0.0


def maybe_set_random_prone_orientation(env: ManagerBasedRlEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg=_DEFAULT_ASSET_CFG, prone_prob: float=0.0, face_down_prob: float=0.5, prone_z_min: float=0.2, prone_z_max: float=0.25, crouch_prob: float=0.0, crouch_joint_pose: Optional[dict]=None, crouch_z_stand: float=0.115, crouch_z_deep: float=0.06, side_prob: float=0.0, joint_random_prob: float=0.0, joint_range_frac: float=0.8, joint_random_extra_z: float=0.06, so3_prob: float=0.0, so3_extra_z: float=0.04, sit_prob: float=0.0, sit_params: Optional[dict]=None):
    """Reset event that overrides orientation to prone with probability `prone_prob`.

    ``so3_prob`` (2026-10, velstand stand-up coverage): fraction of the prone
    slice that gets a UNIFORMLY random orientation instead of an exact ±90°
    one, always with randomized servo joints (head included) and
    ``joint_random_extra_z + so3_extra_z`` of extra clearance — the robot drops
    a few cm and lands in whatever rest state that pose gives. Covers the
    "put down / fell somewhere odd" starts the ±90° HOME-joint spawns never show.

    ``sit_prob``: an exclusive slice (after prone and crouch) reset into the
    sitting bucket of ``set_random_ground_state`` with ``sit_params`` (joint
    overrides, noise, tilt, z band).

    ``joint_random_extra_z``: extra spawn clearance for the joint-randomized
    envs. Randomly folded legs reach ~10 cm below the trunk; on rough terrain
    they interpenetrate a step/slope at spawn (measured 800-1200 N spikes vs
    ~110 N for HOME joints). The short extra drop costs ~70 N.

    ``side_prob`` (fraction of the prone slice lying on a side) is passed through
    to set_random_prone_orientation.

    ``joint_random_prob``: fraction of the prone slice whose SERVO joints are
    re-sampled uniformly over the central ``joint_range_frac`` of each joint's
    limits (velocities zeroed). Post-fall-like spawns (2026-09-10, protective
    fall run 4): a real fall leaves the legs wherever the gait had them — hip
    roll pinned at its limit, head yaw 1.7 rad off, knees anywhere — and the
    policy recovered only 58-77% of face-up landings after a push vs 100% from
    HOME-pose face-up spawns. The remaining fraction keeps the HOME pose (the
    daemon's stand-from-init case).

    With prob `prone_prob`, replaces the upright orientation (already set by
    reset_base) with a prone orientation; otherwise leaves it upright. Among the
    overridden envs, `face_down_prob` picks face-down (belly) vs face-up (back).

    Also lifts z to [prone_z_min, prone_z_max] for the overridden envs so the
    head/neck clearance is sufficient — the vel-env reset z (~0.125) would
    clip the head through the ground at 90° pitch.

    At prone_prob=2/3 and face_down_prob=0.5 you get a balanced 33/33/33 split
    of upright/face-down/face-up resets, which is the standard mixture for
    learning fall recovery alongside normal upright start.

    With ``crouch_prob`` > 0, an additional exclusive slice of envs is reset
    into a random mid-recovery crouch via ``set_random_crouch_state`` (reverse
    curriculum for the recovery last mile — see its docstring).
    """
    if prone_prob <= 0.0 and crouch_prob <= 0.0 and (sit_prob <= 0.0):
        return
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    env_ids_t = env_ids.to(env.device, dtype=torch.long) if isinstance(env_ids, torch.Tensor) else torch.tensor(env_ids, device=env.device, dtype=torch.long)
    u = torch.rand(len(env_ids_t), device=env.device)
    selected = env_ids_t[u < prone_prob]
    crouch_selected = env_ids_t[(u >= prone_prob) & (u < prone_prob + crouch_prob)]
    sit_selected = env_ids_t[(u >= prone_prob + crouch_prob) & (u < prone_prob + crouch_prob + sit_prob)]
    if len(selected) > 0:
        set_random_prone_orientation(env, selected, asset_cfg=asset_cfg, face_down_prob=face_down_prob, side_prob=side_prob)
        z = torch.rand(len(selected), device=env.device) * (prone_z_max - prone_z_min) + prone_z_min
        env.sim.data.qpos[selected, 2] = z + _env_origin_z(env, selected)
        so3 = torch.rand(len(selected), device=env.device) < so3_prob
        if so3.any():
            ids = selected[so3]
            env.sim.data.qpos[ids, 3:7] = _uniform_random_quat(len(ids), env.device)
            env.sim.data.qpos[ids, 2] += so3_extra_z
        if joint_random_prob > 0.0 or so3.any():
            jr = selected[(torch.rand(len(selected), device=env.device) < joint_random_prob) | so3]
            if len(jr) > 0:
                randomize_servo_joints_uniform(env, jr, asset_cfg=asset_cfg, range_frac=joint_range_frac)
                env.sim.data.qpos[jr, 2] += joint_random_extra_z
    if len(crouch_selected) > 0:
        set_random_crouch_state(env, crouch_selected, asset_cfg=asset_cfg, joint_pose=crouch_joint_pose, z_stand=crouch_z_stand, z_deep=crouch_z_deep)
    if len(sit_selected) > 0:
        set_random_ground_state(env, sit_selected, asset_cfg=asset_cfg, face_down_prob=0.0, face_up_prob=0.0, sitting_prob=1.0, standing_prob=0.0, **sit_params or {})
