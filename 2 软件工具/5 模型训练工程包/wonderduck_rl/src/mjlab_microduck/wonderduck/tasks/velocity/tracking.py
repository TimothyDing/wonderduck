"""Velocity tracking, heading, head and air-time rewards."""
from __future__ import annotations
import math
from types import SimpleNamespace
import torch
from mjlab.managers import SceneEntityCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.tasks.velocity.mdp.rewards import feet_air_time, track_angular_velocity
from mjlab_microduck.tasks import mdp
from .common import feet_heading_geometry_cost, supported_upright_weight, upright_weight

ROBOT = SceneEntityCfg('robot')
_NECK_JOINT_PATTERNS = [r".*neck_pitch.*", r".*head_pitch.*", r".*head_yaw.*", r".*head_roll.*"]


def head_pose_error(
    env, command_name: str = "head_pose", asset_cfg: SceneEntityCfg = ROBOT,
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

class StraightYawBiasCost(ManagerTermBase):
    """Price sustained signed yaw while translating, retaining cyclic sway."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._yaw = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self._yaw[slice(None) if env_ids is None else env_ids] = 0.

    def __call__(self, env, asset_cfg, command_name, time_constant=.5, scale=.05):
        if time_constant <= 0. or scale <= 0.:
            raise ValueError('Yaw averaging time and scale must be positive')
        command = env.command_manager.get_command(command_name)
        weight = supported_upright_weight(env, asset_cfg)
        active = (command[:, :2].norm(dim=1) > .02) & (command[:, 2].abs() < .05)
        # A commanded turn or a ground recovery must not leave a bias debt.
        active &= weight > 0.
        velocity = env.scene[asset_cfg.name].data.root_link_ang_vel_w[:, 2]
        alpha = 1. - math.exp(-env.step_dt / time_constant)
        self._yaw = torch.where(active, self._yaw + alpha * (velocity - self._yaw), 0.)
        return torch.log1p((self._yaw / scale).square()) * weight * active

class HeadingRateMeasurement:
    """Measure full-step heading motion, rather than an aliased gyro endpoint."""

    def __init__(self, env):
        self._dt = env.step_dt
        self._heading = torch.zeros(env.num_envs, device=env.device)
        self._initialized = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._heading[ids] = 0.
        self._initialized[ids] = False

    def measure(self, heading):
        delta = heading - self._heading
        rate = torch.atan2(delta.sin(), delta.cos()) / self._dt
        rate = torch.where(self._initialized, rate, 0.)
        self._heading.copy_(heading)
        self._initialized[:] = True
        return rate

class SpeedStraightYawBiasCost(StraightYawBiasCost):
    """Keep heading feedback through flight, with a non-saturating DC cost."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._heading_rate = HeadingRateMeasurement(env)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._heading_rate.reset(env_ids)

    def __call__(self, env, asset_cfg, command_name, time_constant, scale, tolerance):
        if min(time_constant, scale) <= 0. or tolerance < 0.:
            raise ValueError('Invalid straight-yaw averaging time, scale or tolerance')
        command = env.command_manager.get_command(command_name)
        weight = upright_weight(env, asset_cfg, 20., 40.)
        active = ((command[:, :2].norm(dim=1) > .02)
                  & (command[:, 2].abs() < .05) & (weight > 0.))
        actual = self._heading_rate.measure(env.scene[asset_cfg.name].data.heading_w)
        alpha = 1. - math.exp(-env.step_dt / time_constant)
        self._yaw = torch.where(active, self._yaw + alpha * (actual - self._yaw), 0.)
        error = (self._yaw.abs() - tolerance).clamp_min(0.) / scale
        return (torch.sqrt(1. + error.square()) - 1.) * weight * active

def measured_twist(env, heading_rate):
    data = env.scene['robot'].data
    return torch.cat((data.root_link_lin_vel_b[:, :2],
                      heading_rate[:, None]), dim=1)

def _command_motion_quality(command, robot, velocity):
    translation = velocity[:, :2]
    target = command[:, :2]
    speed = target.norm(dim=1)
    direction = target / speed.clamp_min(1e-6)[:, None]
    projected = (translation * direction).sum(1)
    progress = (projected / speed.clamp_min(.05)).clamp(0., 1.)
    # On mixed commands, excess on one axis must not pay for a missing axis.
    significant = target.abs() >= .05
    coverage = (translation * target.sign() / target.abs().clamp_min(.05)).clamp(0., 1.)
    progress = torch.where(significant.all(1), coverage.amin(1), progress)
    cross = translation - projected[:, None] * direction
    idle = torch.exp(-translation.square().sum(1) / .01)
    quality = torch.exp(-cross.square().sum(1) / .04)
    yaw_error = velocity[:, 2] - command[:, 2]
    quality *= torch.exp(-yaw_error.square() / .04)
    upright = (-robot.data.projected_gravity_b[:, 2]).clamp(0., 1.)
    turning = (speed <= .01) & (command[:, 2].abs() > .02)
    turn_progress = (velocity[:, 2] * command[:, 2].sign()
                     / command[:, 2].abs().clamp_min(.05)).clamp(0., 1.)
    stationary = torch.where(turning, turn_progress * idle, idle)
    return torch.where(speed > .01, progress, stationary) * quality * upright

def motion_quality(env, velocity):
    """Useful command-direction motion; no extra credit for overshoot or spin."""
    command = env.command_manager.get_command('twist')
    robot = env.scene['robot']
    return _command_motion_quality(command, robot, velocity)

class SpeedProgressTerm(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        self.quality_integral = torch.zeros(env.num_envs, device=env.device)
        self.elapsed = torch.zeros_like(self.quality_integral)
        self.episode_elapsed = torch.zeros_like(self.elapsed)
        self.turn_quality_integral = torch.zeros(env.num_envs, 2, device=env.device)
        self.turn_elapsed = torch.zeros_like(self.turn_quality_integral)
        self.turn_active = torch.zeros_like(self.turn_quality_integral, dtype=torch.bool)
        self._velocity = torch.zeros(env.num_envs, 3, device=env.device)
        self._alpha = 1. - math.exp(-env.step_dt / .5)
        self._reward_reference = torch.zeros_like(self._velocity)
        self._reference_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._heading_rate = HeadingRateMeasurement(env)
        self._quality = torch.zeros(env.num_envs, device=env.device)

    @property
    def quality(self):
        return self._quality.clone()

    def __call__(self, env):
        # Average motion, not observations/actions: ordinary stride sway cancels.
        rate = self._heading_rate.measure(env.scene['robot'].data.heading_w)
        self._velocity += self._alpha * (measured_twist(env, rate) - self._velocity)
        quality = motion_quality(env, self._velocity)
        self._quality.copy_(quality)
        command = env.command_manager.get_command('twist')
        # Reward history is matched; every original review accumulator stays strict.
        self._reward_reference.copy_(torch.where(self._reference_initialized[:, None],
                                                self._reward_reference, command[:, :3]))
        self._reference_initialized[:] = True
        self._reward_reference += self._alpha * (command[:, :3] - self._reward_reference)
        reward_quality = _command_motion_quality(self._reward_reference, env.scene['robot'],
                                                self._velocity)
        straight = (command[:, :2].norm(dim=1) > .05) & (command[:, 2].abs() < .05)
        self.quality_integral += quality * straight * env.step_dt
        self.elapsed += straight * env.step_dt
        self.episode_elapsed += env.step_dt
        yaw_max = env.command_manager.get_term('twist').cfg.ranges.ang_vel_z[1]
        frontier_turn = command[:, 2].abs() >= .8*yaw_max
        translation = command[:, :2].norm(dim=1) > .05
        self.turn_active[:] = torch.stack((frontier_turn & ~translation,
                                          frontier_turn & translation), dim=1)
        self.turn_quality_integral += quality[:, None] * self.turn_active * env.step_dt
        self.turn_elapsed += self.turn_active * env.step_dt
        env.extras['log']['Metrics/sustained_speed_progress'] = quality.mean()
        env.extras['log']['Metrics/reward_speed_progress'] = reward_quality.mean()
        return reward_quality

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.quality_integral[ids] = 0.
        self.elapsed[ids] = 0.
        self.episode_elapsed[ids] = 0.
        self.turn_quality_integral[ids] = 0.
        self.turn_elapsed[ids] = 0.
        self.turn_active[ids] = False
        self._velocity[ids] = 0.
        self._reward_reference[ids] = 0.
        self._reference_initialized[ids] = False
        self._quality[ids] = 0.
        self._heading_rate.reset(env_ids)

class MeanAngularTrackingReward(ManagerTermBase):
    """Track sustained turn motion, without charging each ordinary stride sway."""

    def __init__(self, cfg, env):
        super().__init__(env)
        if min(cfg.params['time_constant'], cfg.params['std']) <= 0.:
            raise ValueError('Angular averaging time and tracking width must be positive')
        self._alpha = 1. - math.exp(-env.step_dt / cfg.params['time_constant'])
        self._angular = torch.zeros(env.num_envs, 3, device=env.device)
        self._reference = torch.zeros(env.num_envs, device=env.device)
        self._reference_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._heading_rate = HeadingRateMeasurement(env)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._angular[ids] = 0.
        self._reference[ids] = 0.
        self._reference_initialized[ids] = False
        self._heading_rate.reset(env_ids)

    def __call__(self, env, asset_cfg, command_name, time_constant, std):
        del time_constant
        data = env.scene[asset_cfg.name].data
        actual = torch.cat((data.root_link_ang_vel_b[:, :2],
                            self._heading_rate.measure(data.heading_w)[:, None]), dim=1)
        self._angular += self._alpha * (actual - self._angular)
        command = env.command_manager.get_command(command_name)
        self._reference.copy_(torch.where(self._reference_initialized, self._reference, command[:, 2]))
        self._reference_initialized[:] = True
        self._reference += self._alpha * (command[:, 2] - self._reference)
        error = (self._angular[:, 2] - self._reference).square()
        error += self._angular[:, :2].square().sum(1)
        return torch.exp(-error / std**2)

class MovingAngularTrackingReward(MeanAngularTrackingReward):
    """Keep the original instantaneous reward whenever translation is inactive."""

    def __call__(self, env, asset_cfg, command_name, time_constant, std, moving_threshold):
        if moving_threshold != .05:
            raise ValueError('Use the existing translation threshold of0.05m/s')
        mean = super().__call__(env, asset_cfg, command_name, time_constant, std)
        native = track_angular_velocity(env, std, command_name, asset_cfg)
        moving = env.command_manager.get_command(command_name)[:, :2].norm(dim=1) > moving_threshold
        return torch.where(moving, mean, native)

class OvershootProgress(SpeedProgressTerm):
    def __call__(self, env):
        value = super().__call__(env)
        reference = self._reward_reference[:, :2]
        speed = reference.norm(dim=1)
        direction = reference / speed.clamp_min(1e-6)[:, None]
        projected = (self._velocity[:, :2] * direction).sum(1)
        excess = (projected - speed).clamp_min(0.)
        factor = torch.exp(-excess.square() / .1**2)
        command = env.command_manager.get_command('twist')
        active = (command[:, :2].norm(dim=1) > .05) & (speed > .05)
        return torch.where(active, value * factor, value)

class ReleaseAwareProgress(OvershootProgress):
    """Retain moving and steady-idle prices; correct only the release window."""

    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self._previous_moving=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
        self._release_remaining=torch.zeros(env.num_envs,dtype=torch.long,device=env.device)
        self._instant_heading=HeadingRateMeasurement(env)

    def reset(self,env_ids=None):
        super().reset(env_ids)
        ids=slice(None) if env_ids is None else env_ids
        self._previous_moving[ids]=False
        self._release_remaining[ids]=0
        self._instant_heading.reset(env_ids)

    def __call__(self,env,release_window_s,fade_start_step,fade_end_step):
        if release_window_s<=0. or fade_end_step<=fade_start_step:
            raise ValueError('Release timing and gradual activation bounds must be positive')
        value=super().__call__(env)
        command=env.command_manager.get_term('twist').target_command
        moving=command.ne(0.).any(dim=1)
        released=self._previous_moving & ~moving
        steps=math.ceil(release_window_s/env.step_dt)
        remaining=torch.where(released,steps,(self._release_remaining-1).clamp_min(0))
        self._release_remaining.copy_(torch.where(moving,0,remaining))
        self._previous_moving.copy_(moving)
        rate=self._instant_heading.measure(env.scene['robot'].data.heading_w)
        # Release begins at the zero request; an exponential tail never snaps
        # to exact zero. Retain the existing idle price and two-second window.
        idle=_command_motion_quality(torch.zeros_like(command),env.scene['robot'],
                                     measured_twist(env,rate))
        active=~moving & (self._release_remaining>0)
        phase=min(1.,max(0.,(env.common_step_counter-fade_start_step)/(fade_end_step-fade_start_step)))
        env.extras['log']['Metrics/release_progress_active_fraction']=active.float().mean()
        return torch.where(active,value+phase*(idle-value),value)

class StableLateralProgress(ReleaseAwareProgress):
    """Retain the original progress histories and gate only its moving gain."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._last_command = torch.zeros(env.num_envs, 3, device=env.device)
        self._stable_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.applied_gain = torch.ones(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._last_command[ids] = 0.
        self._stable_steps[ids] = 0
        self.applied_gain[ids] = 1.

    def __call__(self, env, release_window_s, fade_start_step, fade_end_step,
                 lateral_low, lateral_high, lateral_max_gain, stable_command_s):
        if (not all(math.isfinite(value) for value in
                    (lateral_low, lateral_high, lateral_max_gain, stable_command_s))
                or lateral_low < 0. or lateral_high <= lateral_low
                or lateral_max_gain < 1. or stable_command_s <= 0.):
            raise ValueError('Require ordered lateral bounds and positive stability duration')
        value = super().__call__(env, release_window_s, fade_start_step, fade_end_step)
        command = env.command_manager.get_command('twist')
        target = env.command_manager.get_term('twist').target_command
        unchanged = target.eq(self._last_command).all(dim=1)
        self._stable_steps = torch.where(unchanged, self._stable_steps+1, 0)
        self._last_command.copy_(target)
        stable = self._stable_steps >= math.ceil(stable_command_s/env.step_dt)
        pure_lateral = target[:, 0].eq(0.) & target[:, 2].eq(0.) & target[:, 1].ne(0.)
        fraction = ((command[:, 1].abs()-lateral_low)/(lateral_high-lateral_low)).clamp(0., 1.)
        phase = min(1., max(0., (env.common_step_counter-fade_start_step)
                           /(fade_end_step-fade_start_step)))
        self.applied_gain = 1.+(lateral_max_gain-1.)*fraction*phase*pure_lateral*stable
        env.extras['log']['Metrics/stable_lateral_progress_gain'] = self.applied_gain.mean()
        return value*self.applied_gain

class ZeroAxisVelocityBiasCost(ManagerTermBase):
    """Separate a persistent translation bias from ordinary stride sway."""

    def __init__(self, cfg, env):
        super().__init__(env)
        params = cfg.params
        if (min(params['time_constant'], params['scale']) <= 0.
                or params['tolerance'] < 0.):
            raise ValueError('Invalid translation-bias averaging or error scales')
        self._alpha = 1. - math.exp(-env.step_dt / params['time_constant'])
        self._velocity = torch.zeros(env.num_envs, 2, device=env.device)

    def reset(self, env_ids=None):
        self._velocity[slice(None) if env_ids is None else env_ids] = 0.

    def __call__(self, env, asset_cfg, command_name, time_constant, scale, tolerance):
        del time_constant
        command = env.command_manager.get_command(command_name)
        weight = upright_weight(env, asset_cfg, 20., 40.)
        moving = command.norm(dim=1) > .02
        active = (command[:, :2].abs() <= 1e-6) & moving[:, None] & (weight > 0.)[:, None]
        actual = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, :2]
        self._velocity = torch.where(active,
            self._velocity + self._alpha * (actual - self._velocity), 0.)
        error = (self._velocity.abs() - tolerance).clamp_min(0.) / scale
        return ((torch.sqrt(1. + error.square()) - 1.) * active).sum(1) * weight

class StraightYawAndZeroAxisBiasCost(SpeedStraightYawBiasCost):
    """Keep the original yaw history; do not charge gait sway as a DC bias."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._translation_params = dict(
            asset_cfg=cfg.params['asset_cfg'], command_name=cfg.params['command_name'],
            time_constant=cfg.params['zero_axis_time_constant'],
            scale=cfg.params['zero_axis_scale'], tolerance=cfg.params['zero_axis_tolerance'])
        self._translation = ZeroAxisVelocityBiasCost(
            SimpleNamespace(params=self._translation_params), env)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._translation.reset(env_ids)

    def __call__(self, env, asset_cfg, command_name, time_constant, scale, tolerance,
                 zero_axis_time_constant, zero_axis_scale, zero_axis_tolerance):
        del zero_axis_time_constant, zero_axis_scale, zero_axis_tolerance
        yaw = super().__call__(env, asset_cfg, command_name, time_constant, scale, tolerance)
        translation = self._translation(env, **self._translation_params)
        env.extras['log']['Metrics/zero_axis_translation_bias_cost'] = translation.mean()
        return yaw + translation

class RequestedReleaseYawCost(ManagerTermBase):
    """Include the rest-transition ramp and retain the original post-zero window."""

    def __init__(self, cfg, env):
        super().__init__(env)
        p = cfg.params
        if (any(not math.isfinite(p[k]) for k in ('window_s','tolerance','scale'))
                or p['window_s'] <= 0. or p['scale'] <= 0. or p['tolerance'] < 0.):
            raise ValueError('Invalid requested-stop heading scales')
        self._window_steps = math.ceil(p['window_s']/env.step_dt)
        self._step_dt = env.step_dt
        self._remaining = torch.zeros(env.num_envs,dtype=torch.long,device=env.device)
        self._goal_moving = torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
        self._previous_idle = torch.ones(env.num_envs,dtype=torch.bool,device=env.device)
        self._armed = torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
        self._angle = torch.zeros(env.num_envs,device=env.device)
        self._heading_rate = HeadingRateMeasurement(env)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._remaining[ids] = 0
        self._goal_moving[ids] = False
        self._previous_idle[ids] = True
        self._armed[ids] = False
        self._angle[ids] = 0.
        self._heading_rate.reset(env_ids)

    def __call__(self, env, asset_cfg, command_name, window_s, tolerance, scale):
        del window_s
        command = env.command_manager.get_command(command_name)
        target = env.command_manager.get_term(command_name).target_command
        requested_idle = target.eq(0.).all(dim=1)
        idle = command.eq(0.).all(dim=1)
        released = self._goal_moving & requested_idle
        armed = self._armed | released
        zero_begins = armed & idle & (~self._previous_idle | released)
        remaining = torch.where(zero_begins,self._window_steps,(self._remaining-1).clamp_min(0))
        self._remaining = torch.where(requested_idle,remaining,0)
        active = requested_idle & armed & (~idle | (self._remaining > 0))
        self._armed.copy_(active)
        self._goal_moving.copy_(~requested_idle)
        self._previous_idle.copy_(idle)
        data = env.scene[asset_cfg.name].data
        # Rewards precede command updates: this is the command used for the
        # physical interval just scored, including its first stopping interval.
        delta = (self._heading_rate.measure(data.heading_w)-command[:,2])*self._step_dt
        origin = torch.where(released,0.,self._angle)
        self._angle = torch.where(active,origin+delta,0.)
        excess = (self._angle.abs()-tolerance).clamp_min(0.)/scale
        return (torch.sqrt(1.+excess.square())-1.)*active*upright_weight(env,asset_cfg,20.,40.)

class RequestedReleaseBiasCost(StraightYawAndZeroAxisBiasCost):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self._release_params = dict(asset_cfg=cfg.params['asset_cfg'],
            command_name=cfg.params['command_name'],window_s=cfg.params['release_window_s'],
            tolerance=cfg.params['release_tolerance'],scale=cfg.params['release_scale'])
        self._release = RequestedReleaseYawCost(SimpleNamespace(params=self._release_params),env)

    def reset(self,env_ids=None):
        super().reset(env_ids)
        self._release.reset(env_ids)

    def __call__(self,env,asset_cfg,command_name,time_constant,scale,tolerance,
                 zero_axis_time_constant,zero_axis_scale,zero_axis_tolerance,
                 release_window_s,release_tolerance,release_scale):
        del release_window_s,release_tolerance,release_scale
        moving = super().__call__(env,asset_cfg,command_name,time_constant,scale,tolerance,
            zero_axis_time_constant,zero_axis_scale,zero_axis_tolerance)
        stopping = self._release(env,**self._release_params)
        command = env.command_manager.get_command(command_name)
        target = env.command_manager.get_term(command_name).target_command
        ramp = target.eq(0.).all(dim=1)&command.ne(0.).any(dim=1)
        env.extras['log']['Metrics/command_release_yaw_cost'] = stopping.mean()
        env.extras['log']['Metrics/requested_release_ramp_cost'] = (stopping*ramp).mean()
        env.extras['log']['Metrics/requested_release_ramp_fraction'] = ramp.float().mean()
        return moving+stopping

def head_tracking_with_roll_error(env, command_name, std, roll_cost_per_rad,
                                  fade_start_step, fade_end_step, asset_cfg=ROBOT):
    if (not math.isfinite(roll_cost_per_rad) or roll_cost_per_rad <= 0.
            or fade_start_step < 0 or fade_end_step <= fade_start_step):
        raise ValueError('Require a positive roll cost and ordered activation course')
    baseline = mdp.head_pose_tracking(env, command_name=command_name, std=std, asset_cfg=asset_cfg)
    error = head_pose_error(env, command_name=command_name, asset_cfg=asset_cfg)[:, 3].abs()
    phase = min(1., max(0., (env.common_step_counter-fade_start_step)/(fade_end_step-fade_start_step)))
    cost = phase*roll_cost_per_rad*error
    env.extras['log']['Metrics/head_roll_instant_abs_error_deg'] = torch.rad2deg(error).mean()
    env.extras['log']['Metrics/head_roll_instant_cost'] = cost.mean()
    return baseline-cost

def lateral_air_time_reward(env, sensor_name, threshold_min, threshold_max,
                            command_name, command_threshold, lateral_low,
                            lateral_high, turn_threshold, fade_start_step,
                            fade_end_step):
    if lateral_high <= lateral_low or fade_end_step <= fade_start_step:
        raise ValueError('Lateral bonus fading requires ordered speed and clock bounds')
    original = feet_air_time(env, sensor_name=sensor_name, threshold_min=threshold_min,
        threshold_max=threshold_max, command_name=command_name,
        command_threshold=command_threshold)
    command = env.command_manager.get_command(command_name)
    lateral = ((command[:, 1].abs() - lateral_low)
               / (lateral_high - lateral_low)).clamp(0., 1.)
    lateral = torch.where(command[:, 2].abs() <= turn_threshold, lateral, 0.)
    phase = min(1., max(0., (env.common_step_counter - fade_start_step)
                       / (fade_end_step - fade_start_step)))
    discount = lateral * phase
    env.extras['log']['Metrics/lateral_air_time_discount'] = discount.mean()
    return original * (1. - discount)

def nonturn_feet_heading_cost(env, asset_cfg, command_name, body_command_name,
                            toe_out_target, tolerance, scale, turn_threshold):
    """Price each foot separately during translation or idle; leave turns free."""
    if not math.isfinite(turn_threshold) or turn_threshold < 0.:
        raise ValueError('The turn command threshold must be finite and nonnegative')
    value = feet_heading_geometry_cost(env, asset_cfg, command_name, body_command_name,
        toe_out_target, tolerance, scale, turn_time=0.)
    yaw_command = env.command_manager.get_command(command_name)[:, 2]
    return value * (yaw_command.abs() <= turn_threshold)
