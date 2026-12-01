"""Left-kick direction, peak settlement, and physical excursion scoring."""

import math
import mujoco
import torch
from mjlab.managers import EventTermCfg, MetricsTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab_microduck.tasks.mdp import _ball_kick_dir, pose_target_match
from mjlab_microduck.wonderduck.robot.gear_play import encoder_values
from .kick_completion import MAX_CONTROL_STEPS
from .kick_direction import MAX_DIRECTION_ERROR_DEG, DirectedWindowSpeed, directed_credit
from .kick_sequence import elapsed_steps
from .motion_tracking import refinement_fraction, refinement_steps

POSITIVE_CREDIT_PLATEAU = .8
STATE = '_kick_peak_excursion'
METRIC = 'left_hip_peak_increment'

def ball_position_xy(env, asset_name):
    """读当前自由关节位置，避免奖励阶段派生位置落后一个物理子步。"""
    ball = env.scene[asset_name]
    return env.sim.data.qpos[:, ball.indexing.free_joint_q_adr[:2]]


class DirectionOrigin(ManagerTermBase):
    """只采集已接受的触发球位，不移动球或修改原触发逻辑。"""

    def __init__(self, cfg, env):
        super().__init__(env)
        position = ball_position_xy(env, cfg.params['asset_name'])
        env._kick_direction_origin_xy_w = torch.full_like(position, torch.nan)

    def reset(self, env_ids=None):
        self._env._kick_direction_origin_xy_w[slice(None) if env_ids is None else env_ids] = torch.nan

    def __call__(self, env, env_ids, asset_name='ball'):
        triggered = (elapsed_steps(env) == 0) & ~env._kick_invalid_entry
        env._kick_direction_origin_xy_w[triggered] = ball_position_xy(env, asset_name)[triggered]


class ContinuousDirectionSpeed(DirectedWindowSpeed):
    """保留原速度收益，只替换有资格的窗口内方向代价。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.direction_excess = torch.zeros(env.num_envs, device=env.device)
        self.direction_observed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        selected = slice(None) if env_ids is None else env_ids
        self.direction_excess[selected] = 0.0
        self.direction_observed[selected] = False

    def __call__(self, env, asset_name='ball', max_speed=1.0, max_direction_error_deg=MAX_DIRECTION_ERROR_DEG):
        original = super().__call__(env, asset_name, max_speed, max_direction_error_deg)
        elapsed = elapsed_steps(env)
        time = elapsed * env.step_dt
        contact = env._kick_contact_time
        eligible = (elapsed > 0) & (elapsed <= MAX_CONTROL_STEPS) & ~env._kick_invalid_entry & (contact >= 0.0) & (contact <= time)
        ids = eligible.nonzero(as_tuple=False).flatten()
        if len(ids):
            origin = env._kick_direction_origin_xy_w[ids]
            if not torch.isfinite(origin).all():
                raise ValueError('Direction origin was not recorded after the accepted trigger')
            velocity = (ball_position_xy(env, asset_name)[ids] - origin) / time[ids, None]
            direction = _ball_kick_dir(env)[ids]
            forward = (velocity * direction).sum(1)
            lateral = velocity[:, 1] * direction[:, 0] - velocity[:, 0] * direction[:, 1]
            credit = directed_credit(forward, lateral, max_speed, max_direction_error_deg)
            self.direction_excess[ids] = forward.clamp(0.0, max_speed) - credit
            self.direction_observed[ids] = True
        peak_credit = env._kick_window_speed.clamp(0.0, max_speed)
        excess = torch.maximum(self.direction_excess, peak_credit - original)
        return torch.where(self.direction_observed, peak_credit - excess, original)


def configure_direction_feedback(env):
    """显式安装至候选配置；仅改变一个方向函数并插入一个采集事件。"""
    reward = env.rewards['ball_forward_velocity']
    if env.events['reset_ball'].params['kicking_foot'] != 'left':
        raise ValueError('This candidate requires the independent left-kick factory')
    if reward.func is not DirectedWindowSpeed:
        raise ValueError('Expected the current DirectedWindowSpeed reward')
    if 'kick_direction_origin' in env.events:
        raise ValueError('Direction origin event is already configured')
    trigger = env.events['kick_trigger']
    if trigger.mode != 'step':
        raise ValueError('Direction origin requires the existing step trigger')
    events = {}
    for name, event in env.events.items():
        events[name] = event
        if name == 'kick_trigger':
            events['kick_direction_origin'] = EventTermCfg(func=DirectionOrigin, mode='step', params={'asset_name': reward.params['asset_name']})
    env.events = events
    reward.func = ContinuousDirectionSpeed


def rotate_world(quaternion, vector):
    """Rotate a ball-local vector using the free joint's wxyz quaternion."""
    xyz = quaternion[:, 1:]
    return vector + 2.0 * torch.linalg.cross(xyz, torch.linalg.cross(xyz, vector) + quaternion[:, :1] * vector)


def rolling_velocity_xy(velocity, quaternion, local_angular, radius, fraction):
    angular = rotate_world(quaternion, local_angular)
    slip = velocity[:, :2] + radius * torch.stack((-angular[:, 1], angular[:, 0]), -1)
    return velocity[:, :2] - fraction[:, None] * slip


def compiled_ball(env, asset_name):
    """Read the actual free sphere and isotropic inertia; never substitute a model."""
    ball, model = (env.scene[asset_name], env.sim.mj_model)
    qadr = tuple((int(i) for i in ball.indexing.free_joint_q_adr))
    vadr = tuple((int(i) for i in ball.indexing.free_joint_v_adr))
    if len(qadr) != 7 or len(vadr) != 6:
        raise ValueError('Rolling credit requires the actual ball free joint')
    joint = list(model.jnt_qposadr).index(qadr[0])
    if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE or model.jnt_dofadr[joint] != vadr[0]:
        raise ValueError('Ball free position and velocity coordinates differ')
    body = int(model.jnt_bodyid[joint])
    geoms = [i for i, owner in enumerate(model.geom_bodyid) if owner == body]
    if len(geoms) != 1 or model.geom_type[geoms[0]] != mujoco.mjtGeom.mjGEOM_SPHERE:
        raise ValueError('Rolling credit requires one centered sphere geometry')
    geom = geoms[0]
    if any((abs(float(x)) > 1e-12 for x in (*model.geom_pos[geom], *model.body_ipos[body]))):
        raise ValueError('Ball geometry and center of mass must share the free-joint origin')
    radius = float(model.geom_size[geom, 0])
    mass = env.sim.model.body_mass[..., body]
    inertia = env.sim.model.body_inertia[..., body, :]
    if not math.isfinite(radius) or radius <= 0.0 or (not torch.isfinite(mass).all()) or (not torch.isfinite(inertia).all()) or (mass <= 0.0).any() or (inertia <= 0.0).any() or (not torch.allclose(inertia, inertia[..., :1].expand_as(inertia), atol=1e-12, rtol=1e-06)):
        raise ValueError('Rolling credit requires positive mass and isotropic actual inertia')
    fraction = (inertia[..., 0] / (inertia[..., 0] + mass * radius ** 2)).reshape(-1)
    if fraction.numel() not in (1, env.num_envs):
        raise ValueError('Compiled ball parameters do not cover the actual worlds')
    return (qadr, vadr, radius, fraction.expand(env.num_envs).clone())


class RollingDirectionSpeed(ContinuousDirectionSpeed):
    """Remove positive speed credit outside the existing3degree rolling goal."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        name = cfg.params.get('asset_name', 'ball')
        self.qadr, self.vadr, self.radius, self.momentum_fraction = compiled_ball(env, name)
        self.asset_name = name
        self.rolling_gate = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.rolling_observed = torch.zeros_like(self.rolling_gate)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        selected = slice(None) if env_ids is None else env_ids
        self.rolling_gate[selected] = True
        self.rolling_observed[selected] = False

    def __call__(self, env, asset_name='ball', max_speed=1.0, max_direction_error_deg=MAX_DIRECTION_ERROR_DEG):
        if asset_name != self.asset_name:
            raise ValueError('Reward ball differs from its compiled sphere')
        continuous = super().__call__(env, asset_name, max_speed, max_direction_error_deg)
        elapsed = elapsed_steps(env)
        time = elapsed * env.step_dt
        contact = env._kick_contact_time
        valid = (elapsed > 0) & ~env._kick_invalid_entry & (contact >= 0.0) & (contact <= time)
        eligible = valid & (elapsed <= MAX_CONTROL_STEPS)
        pose, velocity = (env.sim.data.qpos[:, self.qadr], env.sim.data.qvel[:, self.vadr])
        projected = rolling_velocity_xy(velocity[:, :3], pose[:, 3:7], velocity[:, 3:], self.radius, self.momentum_fraction)
        direction = _ball_kick_dir(env)
        forward = (projected * direction).sum(-1)
        lateral = projected[:, 1] * direction[:, 0] - projected[:, 0] * direction[:, 1]
        gate = (forward > 0.0) & (lateral.abs() <= forward * math.tan(math.radians(max_direction_error_deg)))
        self.rolling_gate.copy_(torch.where(eligible, gate, self.rolling_gate))
        self.rolling_observed |= eligible
        denied = valid & self.rolling_observed & ~self.rolling_gate
        peak = env._kick_window_speed.clamp(0.0, max_speed)
        return continuous - peak * denied


class ContactQualifiedRollingSpeed(RollingDirectionSpeed):
    """Only positive speed peaks produced after the intended touch earn credit.

    The original peak remains available to both direction costs and overshoot.
    A later intended touch cannot unlock an earlier wrong-body peak. This adds
    no contact fee, weight, sensor, observation or action restriction.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.qualified_peak = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.qualified_peak[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, asset_name='ball', max_speed=1.0, max_direction_error_deg=MAX_DIRECTION_ERROR_DEG):
        original = super().__call__(env, asset_name, max_speed, max_direction_error_deg)
        elapsed = elapsed_steps(env)
        contact = env._kick_contact_time
        valid = (elapsed > 0) & ~env._kick_invalid_entry & (contact >= 0.0) & (contact <= elapsed * env.step_dt)
        active = valid & (elapsed <= env._kick_complete_step)
        velocity = env.scene[asset_name].data.root_link_lin_vel_w[:, :2]
        forward = (velocity * _ball_kick_dir(env)).sum(-1)
        self.qualified_peak.copy_(torch.where(active, torch.maximum(self.qualified_peak, forward), self.qualified_peak))
        peak = env._kick_window_speed.clamp(0.0, max_speed)
        qualified = self.qualified_peak.clamp(0.0, max_speed)
        denied = valid & self.rolling_observed & ~self.rolling_gate
        return original - (peak - qualified) * ~denied


def qualified_positive(term, env, max_speed):
    elapsed = elapsed_steps(env)
    contact = env._kick_contact_time
    valid = (elapsed > 0) & ~env._kick_invalid_entry & (contact >= 0.0) & (contact <= elapsed * env.step_dt)
    denied = valid & term.rolling_observed & ~term.rolling_gate
    return term.qualified_peak.clamp(0.0, max_speed) * ~denied


def settlement_positive(env, positive):
    """TerminationManager has already computed the existing no_fall signal."""
    failed = env.reset_terminated & env.termination_manager.get_term('fell_over')
    return torch.where(failed, torch.zeros_like(positive), positive)


class SettledQualifiedSpeed(ContactQualifiedRollingSpeed):
    """Alter only positive credit accounting; parent owns all original gates."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous_positive = torch.zeros_like(self.qualified_peak)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.previous_positive[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, asset_name='ball', max_speed=1.0, max_direction_error_deg=MAX_DIRECTION_ERROR_DEG):
        original = super().__call__(env, asset_name, max_speed, max_direction_error_deg)
        positive = qualified_positive(self, env, max_speed)
        payable = settlement_positive(env, positive)
        value = original - positive + (payable - self.previous_positive) / env.step_dt
        self.previous_positive.copy_(payable)
        return value


def positive_settlement_delta(payable, previous):
    """Pure Tensor formula; no host reads, validation sync, or mutable state."""
    increment = payable - previous
    plateau_increment = payable.clamp_max(POSITIVE_CREDIT_PLATEAU) - previous.clamp_max(POSITIVE_CREDIT_PLATEAU)
    return torch.where(increment > 0.0, plateau_increment - increment, torch.zeros_like(increment))


class PositivePlateauSpeed(SettledQualifiedSpeed):
    """Delegate original stateful accounting once; alter only positive delta."""

    def __call__(self, env, asset_name='ball', max_speed=1.0, max_direction_error_deg=MAX_DIRECTION_ERROR_DEG):
        previous = self.previous_positive.clone()
        original = super().__call__(env, asset_name, max_speed, max_direction_error_deg)
        return original + positive_settlement_delta(self.previous_positive, previous) / env.step_dt


def compact_score(error, std):
    if not math.isfinite(std) or std <= 0.0:
        raise ValueError('Leg pose scale must be finite and positive')
    distance = error.abs() / std
    original = torch.exp(-distance.square())
    tangent = (1.0 - 2.0 * (distance - 1.0)) / math.e
    return torch.where(distance <= 1.0, original, tangent)


class BaseCompactLegPose(ManagerTermBase):
    """Use the same public output encoder angles and default servo HOME."""

    def __init__(self, cfg, env):
        super().__init__(env)
        params = cfg.params
        if params['target_overrides'] is not None or params['std'] != 0.5:
            raise ValueError('Require the unchanged fixed HOME and original leg scale')
        self.indices = tuple(params['joint_indices'])
        self.asset = env.scene['robot']
        main, names = self.asset.find_joints('^(?!passive_).*')
        if len(main) != 14 or len(self.indices) != 10 or len(set(self.indices)) != 10:
            raise ValueError('Require the original fourteen servos and ten selected leg axes')
        selected = [names[i] for i in self.indices]
        expected = {side + '_' + joint for side in ('left', 'right') for joint in ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee', 'ankle')}
        if set(selected) != expected:
            raise ValueError('Leg selector differs from the original kicking contract')
        self.main = main

    def __call__(self, env, std, joint_indices, target_overrides=None):
        if std != 0.5 or tuple(joint_indices) != self.indices or target_overrides is not None:
            raise ValueError('The prepared compact-leg callback parameters changed')
        actual = encoder_values(self.asset, self.main)
        home = self.asset.data.default_joint_pos[:, self.main]
        return compact_score((actual - home)[:, self.indices], std).mean(dim=-1)


def delta_gap(error, std):
    return torch.exp(-(error / std).square()) - compact_score(error, std)


def replace_hip_tail(compact_mean, actual_error, raw_error, student, std, axes=10):
    correction = (delta_gap(actual_error, std) - delta_gap(raw_error, std)) / axes
    return compact_mean + torch.where(student, correction, torch.zeros_like(correction))


def student_frames(env):
    elapsed = elapsed_steps(env)
    return (elapsed > 0) & (elapsed <= env._kick_complete_step) & ~env._kick_invalid_entry


class RequestedHipPose(BaseCompactLegPose):
    """An independent callback; old compact sources and proofs stay unchanged."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        _, names = self.asset.find_joints('^(?!passive_).*')
        self.hip = names.index('left_hip_pitch')
        self.action = env.action_manager.get_term('joint_pos')
        raw_names = list(self.action.target_names)
        if len(raw_names) != 14 or len(set(raw_names)) != 14 or set(raw_names) != set(names):
            raise ValueError('Raw action targets must name the actual fourteen servos')
        self.raw_hip = raw_names.index('left_hip_pitch')
        if [int(x) for x in self.action.target_ids] != [self.main[names.index(n)] for n in raw_names]:
            raise ValueError('Raw action target IDs differ from their named servo mapping')
        home = self.asset.data.default_joint_pos[:, self.main[self.hip]]
        offset = self.action.offset
        if not isinstance(offset, torch.Tensor) or not torch.equal(offset[:, self.raw_hip], home):
            raise ValueError('Raw action reference must exactly equal the public hip HOME')
        if self.action.raw_action.shape != (env.num_envs, 14):
            raise ValueError('Raw action shape differs from the actual fourteen-axis contract')

    def errors(self, env):
        actual = encoder_values(self.asset, self.main)
        home = self.asset.data.default_joint_pos[:, self.main]
        raw = self.action.raw_action * self.action.scale
        return (actual - home, raw[:, self.raw_hip], student_frames(env))

    def __call__(self, env, std, joint_indices, target_overrides=None):
        if std != 0.5 or tuple(joint_indices) != self.indices or target_overrides is not None:
            raise ValueError('Raw hip candidate changed the original compact parameters')
        error, raw, student = self.errors(env)
        base = compact_score(error[:, self.indices], std).mean(-1)
        return replace_hip_tail(base, error[:, self.hip], raw, student, std)


def student_substep(env):
    elapsed = elapsed_steps(env)
    return (elapsed >= 0) & (elapsed < env._kick_complete_step) & (elapsed < MAX_CONTROL_STEPS) & ~env._kick_invalid_entry


class PeakState:
    """Shared by the metric and pose callback, independent of learned state."""

    def __init__(self, env):
        self.asset = env.scene['robot']
        ids, names = self.asset.find_joints('left_hip_pitch')
        if list(names) != ['left_hip_pitch'] or len(ids) != 1:
            raise ValueError('Peak excursion requires the named independent left hip')
        self.ids = ids
        self.previous = self.position().clone()
        self.entry = self.previous.clone()
        self.peak = torch.zeros_like(self.previous)
        self.period_increment = torch.zeros_like(self.previous)
        self.started = torch.zeros_like(self.previous, dtype=torch.bool)
        self.charged_clock = torch.full_like(self.previous, -1, dtype=torch.long)
        self.period_clock = -1

    def position(self):
        return encoder_values(self.asset, self.ids).squeeze(-1)

    def reset(self, env_ids=None):
        selected = slice(None) if env_ids is None else env_ids
        position = self.position()
        self.previous[selected] = position[selected]
        self.entry[selected] = position[selected]
        self.peak[selected] = 0.0
        self.period_increment[selected] = 0.0
        self.started[selected] = False
        self.charged_clock[selected] = -1

    def update(self, env):
        clock = int(env.common_step_counter)
        if clock != self.period_clock:
            self.period_increment.zero_()
            self.period_clock = clock
        position = self.position()
        active = student_substep(env)
        first = active & ~self.started
        self.entry[first] = self.previous[first]
        self.started |= active
        peak = torch.where(active, torch.maximum(self.peak, (position - self.entry).abs()), self.peak)
        increment = peak - self.peak
        self.period_increment += increment
        self.peak.copy_(peak)
        self.previous.copy_(position)
        return increment

    def consume(self, env):
        clock = int(env.common_step_counter)
        if self.period_clock != clock - 1:
            raise RuntimeError('Peak reward requires the preceding physical control period')
        increment = torch.where(self.charged_clock != clock, self.period_increment, torch.zeros_like(self.period_increment))
        self.charged_clock.fill_(clock)
        return increment


def state(env):
    if not hasattr(env, STATE):
        setattr(env, STATE, PeakState(env))
    return getattr(env, STATE)


class HipPeakMetric:

    def __init__(self, cfg, env):
        self.state = state(env)

    def reset(self, env_ids=None):
        self.state.reset(env_ids)

    def __call__(self, env):
        return self.state.update(env) * env.cfg.decimation


class PeakExcursionPose(RequestedHipPose):

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.peak_state = state(env)

    def __call__(self, env, std, joint_indices, target_overrides,
                 refinement_start_step, refinement_end_step):
        retained = super().__call__(env, std, joint_indices, target_overrides)
        peak_cost = self.peak_state.consume(env) / (env.step_dt * std * len(self.indices))
        phase = refinement_fraction(env, refinement_start_step, refinement_end_step)
        if phase == 1.:
            return retained - peak_cost
        baseline = pose_target_match(env, std=std, joint_indices=joint_indices,
                                     target_overrides=target_overrides)
        if phase == 0.:
            return baseline
        return baseline + phase * (retained - peak_cost - baseline)

def configure_left_rewards(env, *, play=False):
    configure_direction_feedback(env)
    env.rewards['ball_forward_velocity'].func = PositivePlateauSpeed
    env.rewards['pose_stand_legs'].func = PeakExcursionPose
    env.rewards['pose_stand_legs'].params.update(refinement_steps(
        play=play, default_start_iteration=10000, duration_iterations=10000))
    env.metrics[METRIC] = MetricsTermCfg(func=HipPeakMetric, per_substep=True)
