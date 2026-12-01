"""Head impact and recovery tracking for the recorded standing recipe."""

import math
import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab_microduck.wonderduck.robot.wonderduck_contact import GROUND_CONTACT_GEOMS

HEAD_GEOMS = ('head_roll_ground_collision', 'head_bottom_ground_collision', 'mouth_ground_collision')
CONTACT_SLOTS = 8
CLEAR_TIME_S = .04
PEAK_EXPOSURE_S = .02
TOUCH_EXPOSURE_S = .1
STANDING_CONFIRM_S = .1
SETTLED_CONFIRM_S = .1
BODY_ROLES = ('trunk_base', 'left_hip_roll', 'right_hip_roll', 'left_knee', 'right_knee')
def frontal_fraction(local_normal):
    """Head +X is front, +Z is cap, and +/-Y are sides.

    A soft boundary spans normals within about ten degrees of the diagonal.
    The outward normal must point from the head towards the floor.
    """
    other = local_normal[..., 1:].abs().amax(dim=-1)
    return ((local_normal[..., 0] - other + .15) / .3).clamp(0., 1.)


class LandingQuality(ManagerTermBase):
    """Read solved substeps; exclude reset contacts and later recovery flight."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._head = env.scene['robot'].find_bodies('head_roll')[0][0]
        self._bodies = env.scene['robot'].indexing.body_ids
        self._gravity = abs(float(env.sim.mj_model.opt.gravity[2]))
        if self._gravity <= 0.:
            raise ValueError('Head landing sensing requires vertical gravity')
        self._step = None
        self._armed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._touching = torch.zeros_like(self._armed)
        self._clear_s = torch.zeros(env.num_envs, device=env.device)
        self._peak_rate = torch.zeros_like(self._clear_s)
        self._head_period = torch.zeros_like(self._clear_s)
        self._flight_period = torch.zeros_like(self._clear_s)
        self._previous_path = torch.zeros_like(self._clear_s)
        self._previous_air_s = torch.zeros_like(self._clear_s)
        self._flight_closed = torch.zeros_like(self._armed)
        self._bout_counts = torch.zeros_like(self._clear_s)
        self._totals = {name: torch.zeros_like(self._clear_s) for name in (
            'head_cost_s', 'flight_cost_m', 'frontal_impulse_ns', 'frontal_peak_n',
            'first_touches', 'frontal_first_touches', 'sensor_overflow', 'flight_ground_ends',
            'head_impulse_ns', 'head_peak_n')}
        env.landing_quality = self

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for value in (self._armed, self._touching, self._clear_s, self._peak_rate,
                      self._head_period, self._flight_period, self._previous_path,
                      self._previous_air_s, self._flight_closed, self._bout_counts,
                      *self._totals.values()):
            value[ids] = 0

    def observe(self, forces, local_normals, body_weight, airborne_path, airborne_s,
                valid, dt, step, overflow=None, grounded=None, bouts=None,
                all_head_impacts=False):
        """Pure tensor boundary shared by the GPU collector and CPU replay."""
        if self._step != step:
            self._head_period.zero_()
            self._flight_period.zero_()
            self._step = step
        fractions = frontal_fraction(local_normals)
        total = forces.sum(-1)
        frontal = (forces * fractions).sum(-1)
        touching = (total > .5) & valid
        first = touching & ~self._touching & self._armed
        share = frontal / total.clamp_min(1e-6)
        impact_force = total if all_head_impacts else frontal
        rate = (impact_force / (2. * body_weight) - 1.).clamp_min(0.).square()
        rate *= self._armed & valid
        cost = (rate * dt + (rate - self._peak_rate).clamp_min(0.) * PEAK_EXPOSURE_S
                + first * share * TOUCH_EXPOSURE_S)
        self._peak_rate = torch.maximum(self._peak_rate, rate)
        self._clear_s = torch.where(~touching & valid, self._clear_s + dt, 0.)
        clear = self._clear_s >= CLEAR_TIME_S - 1e-6
        self._armed |= clear
        self._peak_rate[clear] = 0.
        # A brief bounce stays the same landing; rearm only after a clear gap.
        self._touching = touching | (self._touching & ~clear)
        path_delta = (airborne_path - self._previous_path).clamp_min(0.) * valid
        time_delta = (airborne_s - self._previous_air_s).clamp_min(0.) * valid
        self._previous_path.copy_(airborne_path)
        self._previous_air_s.copy_(airborne_s)
        flight = path_delta + .05 * time_delta
        if grounded is not None:
            if bouts is None:
                raise ValueError('Flight phase boundaries require the push bout count')
            self._flight_closed &= ~(bouts > self._bout_counts)
            self._bout_counts.copy_(bouts)
            # Charge the landing interval, then leave recovery to the original
            # balance/recovery meters. A later push starts a new surcharge phase.
            flight *= ~self._flight_closed
            ended = grounded & valid & (bouts > 0.) & ~self._flight_closed
            self._totals['flight_ground_ends'] += ended
            self._flight_closed |= ended
        self._head_period += cost
        self._flight_period += flight
        self._totals['head_cost_s'] += cost
        self._totals['flight_cost_m'] += flight
        self._totals['frontal_impulse_ns'] += frontal * valid * dt
        self._totals['frontal_peak_n'] = torch.maximum(
            self._totals['frontal_peak_n'], frontal * valid)
        self._totals['head_impulse_ns'] += total * valid * dt
        self._totals['head_peak_n'] = torch.maximum(self._totals['head_peak_n'], total * valid)
        self._totals['first_touches'] += first
        self._totals['frontal_first_touches'] += first * share
        if overflow is not None:
            self._totals['sensor_overflow'] += overflow * valid
        return frontal

    def __call__(self, env, end_flight_on_ground=False, nominal_height=None,
                 all_head_impacts=False):
        contact = env.scene['landing_head_contact'].data
        # maxforce retains contact axes: normal, tangent, second tangent.
        forces = contact.force[..., 0].abs()
        quaternion = env.scene['robot'].data.body_link_quat_w[:, self._head]
        quaternion = quaternion[:, None].expand(-1, forces.shape[1], -1)
        normals = quat_apply_inverse(quaternion, contact.normal)
        weight = env.sim.model.body_mass[:, self._bodies].sum(-1) * self._gravity
        overflow = (contact.found > CONTACT_SLOTS).any(dim=-1)
        grounded, bouts = None, None
        if end_flight_on_ground:
            if nominal_height is None:
                raise ValueError('Flight phase boundaries require the standing height')
            data = env.scene['robot'].data
            feet = env.scene['feet_ground_contact'].data.force[..., 2].abs().sum(-1)
            body = env.scene['recovery_body_ground_contact'].data.force[..., 2].abs().sum(-1)
            target = nominal_height + env.command_manager.get_command('body_pose')[:, 2].clamp(max=0.)
            low = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] < target - .025
            fallen = (-data.projected_gravity_b[:, 2] < .5) | low
            grounded = (fallen & (body > .5) & (body > .1 * (feet + body))
                        & env.balance_travel.metric('unfinished').bool())
            bouts = env.balance_travel.metric('bouts')
        return self.observe(forces, normals, weight,
            env.balance_travel.metric('airborne_path_m'),
            env.balance_travel.metric('airborne_s'), env.episode_length_buf > 0,
            env.physics_dt, env.common_step_counter, overflow, grounded, bouts, all_head_impacts)

    def cost(self, name, step_dt):
        period = self._head_period if name == 'head' else self._flight_period
        return period / step_dt

    def metric(self, name):
        return self._totals[name]


def landing_cost(env, name):
    return env.landing_quality.cost(name, env.step_dt)


def landing_metric(env, name):
    return env.landing_quality.metric(name)


class FallWindow:
    """Arm after standing; close on supported recovery progress or settlement."""

    def __init__(self, count, device):
        zero = torch.zeros(count, device=device)
        self.standing_s = zero.clone()
        self.settled_s = zero.clone()
        self.lowest_upright = torch.ones_like(zero)
        self.previous_upright = torch.ones_like(zero)
        self.armed = zero.bool()
        self.active = zero.bool()
        self.previous_grounded = zero.bool()
        self.falls = zero.clone()
        self.active_s = zero.clone()
        self.recovery_ends = zero.clone()

    def reset(self, ids=None):
        ids = slice(None) if ids is None else ids
        for value in (self.standing_s, self.settled_s, self.armed, self.active,
                      self.previous_grounded, self.falls, self.active_s, self.recovery_ends):
            value[ids] = 0
        self.lowest_upright[ids] = self.previous_upright[ids] = 1.

    def observe(self, height, upright, vertical_speed, angular_speed, feet_force,
                body_contact, head_force, target_height, valid, dt):
        grounded = body_contact | (head_force > .5)
        standing = ((feet_force > .5).all(-1) & ~grounded & valid
            & (upright >= math.cos(math.radians(20.)))
            & (height >= target_height - .015) & (vertical_speed.abs() <= .1))
        self.standing_s = torch.where(standing, self.standing_s + dt, 0.)
        ready = self.standing_s >= STANDING_CONFIRM_S - 1e-6
        self.armed |= ready & ~self.active
        # A disturbance alone is insufficient: require substantial tilt moving
        # away from upright, or a low trunk with an actual downward velocity.
        tipping = ((upright < math.cos(math.radians(35.)))
                   & ((upright < self.previous_upright - .0005) | (vertical_speed < -.03)))
        dropping = (height < target_height - .02) & (vertical_speed < -.1)
        entering = self.armed & ~self.active & valid & (tipping | dropping)
        self.active |= entering
        self.armed &= ~entering
        self.lowest_upright = torch.where(entering, upright,
            torch.minimum(self.lowest_upright, upright))
        self.falls += entering
        # Require support from a preceding substep: an impact's instantaneous
        # rebound must still be charged. Once recovery begins it stays exempt,
        # even if the head contacts again, until standing is confirmed again.
        recovering = (self.previous_grounded & grounded & ~entering
            & ((vertical_speed > .02) | (upright > self.lowest_upright + .03)))
        settled = grounded & (vertical_speed.abs() <= .05) & (angular_speed <= 1.)
        self.settled_s = torch.where(self.active & settled, self.settled_s + dt, 0.)
        ending = self.active & (recovering | ready
            | (self.settled_s >= SETTLED_CONFIRM_S - 1e-6))
        mask = self.active & valid & ~recovering
        self.recovery_ends += ending
        self.active_s += mask * dt
        self.active &= ~ending
        self.armed &= ~ending
        self.standing_s[ending] = 0.
        self.previous_grounded.copy_(grounded & valid)
        self.previous_upright.copy_(upright)
        return mask, entering


class HeadProtection(LandingQuality):
    """Reuse anatomical first-touch and peak costs without balance/flight meters."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._zero = torch.zeros_like(self._clear_s)
        self._sensor = env.scene['landing_head_contact']
        self._body_sensor = env.scene['fall_body_presence']
        self.phase = FallWindow(env.num_envs, env.device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.phase.reset(env_ids)

    def __call__(self, env):
        contact = self._sensor.data
        forces = contact.force[..., 0].abs()
        quaternion = env.scene['robot'].data.body_link_quat_w[:, self._head]
        normals = quat_apply_inverse(
            quaternion[:, None].expand(-1, forces.shape[1], -1), contact.normal)
        weight = env.sim.model.body_mass[:, self._bodies].sum(-1) * self._gravity
        valid = env.episode_length_buf > 0
        robot = env.scene['robot']
        pose = env.sim.data.qpos[:, robot.indexing.free_joint_q_adr]
        velocity = env.sim.data.qvel[:, robot.indexing.free_joint_v_adr]
        upright = 1. - 2. * pose[:, 4:6].square().sum(-1)
        height = pose[:, 2] - env.scene.env_origins[:, 2]
        target = env.cfg.rewards['height_stand'].params['target_height']
        target += env.command_manager.get_command('body_pose')[:, 2].clamp(max=0.)
        mask, entering = self.phase.observe(height, upright, velocity[:, 2],
            velocity[:, 3:6].norm(dim=-1),
            env.scene['feet_ground_contact'].data.force[..., 2].abs(),
            (self._body_sensor.data.found > 0).any(-1), forces.sum(-1),
            target, valid, env.physics_dt)
        self._touching[entering] = False
        self._clear_s[entering] = self._peak_rate[entering] = 0.
        self._armed |= entering
        return self.observe(forces, normals, weight, self._zero, self._zero,
            mask, env.physics_dt, env.common_step_counter,
            overflow=(contact.found > CONTACT_SLOTS).any(dim=-1),
            all_head_impacts=True)

    def metric(self, name):
        if name in ('falls', 'active_s', 'recovery_ends'):
            return getattr(self.phase, name)
        return super().metric(name)


def configure_head_protection(cfg):
    if any(sensor.name == 'landing_head_contact' for sensor in cfg.scene.sensors):
        raise ValueError('Head protection must be configured exactly once')
    cfg.scene.sensors += (ContactSensorCfg(
        name='landing_head_contact',
        primary=ContactMatch(mode='geom', pattern=HEAD_GEOMS, entity='robot'),
        secondary=ContactMatch(mode='body', pattern='terrain'),
        fields=('found', 'force', 'normal'), reduce='maxforce', num_slots=CONTACT_SLOTS),
        ContactSensorCfg(name='fall_body_presence',
            primary=ContactMatch(mode='geom', pattern=tuple(GROUND_CONTACT_GEOMS[name]
                for name in BODY_ROLES), entity='robot'),
            secondary=ContactMatch(mode='body', pattern='terrain'),
            fields=('found',), num_slots=1))
    cfg.metrics['head_protection_samples'] = MetricsTermCfg(
        func=HeadProtection, per_substep=True)
    for name in ('head_cost_s', 'head_impulse_ns', 'head_peak_n',
                 'frontal_impulse_ns', 'frontal_peak_n', 'first_touches',
                 'frontal_first_touches', 'sensor_overflow', 'falls', 'active_s', 'recovery_ends'):
        cfg.metrics['head_protection_' + name] = MetricsTermCfg(
            func=landing_metric, reduce='last', params=dict(name=name))
    cfg.rewards['head_impact_and_frontal_first_touch'] = RewardTermCfg(
        func=landing_cost, weight=-3., params=dict(name='head'))
    return cfg
