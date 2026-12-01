"""Velocity foot-clearance, motion and target-rate rewards."""
import math
import torch
from mjlab.envs.mdp.rewards import action_rate_l2
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.tasks.velocity.mdp.rewards import body_angular_velocity_penalty
from mjlab.utils.lab_api.math import quat_apply
from mjlab_microduck.wonderduck.robot.wonderduck_contact import add_walk_contacts
from mjlab_microduck.wonderduck.robot.resources import ROBOT_XML
from ..motion_tracking import refinement_fraction
from .common import (GEOM_NAMES, collision_sole_normals, compiled_or_eager,
                     contact_support_vertices, supported_upright_weight)

MINIMUM_CLEARANCE_M = .010


class SoleClearanceExcessCost(ManagerTermBase):
    """Charge only excessive true sole clearance, leaving low lifts untaxed.

    Use the same convex support vertices as the supported ground resets.
    Measuring the rotated collision mesh avoids confusing a tilted site frame
    with the minimum clearance of the actual shoe. This task is flat-ground.
    """

    def __init__(self, cfg, env):
        super().__init__(env)

        selector = cfg.params['asset_cfg']
        robot = env.scene[selector.name]
        self._geoms = robot.indexing.geom_ids[selector.geom_ids].cpu().tolist()
        if len(self._geoms) != 2:
            raise ValueError('Sole clearance requires exactly the two shoe meshes')
        self._vertices = []
        for geom in self._geoms:
            vertices, _ = contact_support_vertices(env.sim.mj_model, [geom])
            self._vertices.append(torch.as_tensor(vertices, device=env.device, dtype=torch.float32))

    def clearances(self, env):
        heights = []
        for geom, vertices in zip(self._geoms, self._vertices, strict=True):
            up = env.sim.data.geom_xmat[:, geom].reshape(-1, 3, 3)[:, 2]
            heights.append((up @ vertices.T).amin(dim=1)
                           + env.sim.data.geom_xpos[:, geom, 2] - env.scene.env_origins[:, 2])
        return torch.stack(heights, dim=1)

    def __call__(self, env, asset_cfg, command_name, target_height=.020,
                 tolerance=.002, scale=.010):
        if target_height <= 0. or tolerance < 0. or scale <= 0.:
            raise ValueError('Invalid sole clearance target, tolerance or scale')
        command = env.command_manager.get_command(command_name)
        moving = command[:, :2].norm(dim=1) + command[:, 2].abs() > .02
        excess = (self.clearances(env) - target_height - tolerance).clamp_min(0.) / scale
        return excess.square().sum(dim=1) * moving * supported_upright_weight(env, asset_cfg)

class SoleSwingPeakCost(SoleClearanceExcessCost):
    """Charge actual sole peak error once per landing, independent of step dt."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if (cfg.params['target_height'] <= 0. or cfg.params['scale'] <= 0.
                or not 0. <= cfg.params['tolerance'] < cfg.params['target_height']):
            raise ValueError('Invalid sole swing peak target, tolerance or scale')
        self._peaks = torch.zeros(env.num_envs, 2, device=env.device)
        self._valid = torch.zeros_like(self._peaks, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._peaks[ids] = 0.
        self._valid[ids] = False

    def __call__(self, env, asset_cfg, sensor_name, command_name, target_height,
                 tolerance, scale, command_threshold):
        del asset_cfg  # Resolved mesh selectors are cached at construction.
        sensor = env.scene[sensor_name]
        in_air = sensor.data.current_air_time > 0.
        command = env.command_manager.get_command(command_name)
        moving = command[:, :2].norm(dim=1) + command[:, 2].abs() > command_threshold
        self._peaks = torch.where(moving[:, None], torch.where(
            in_air, torch.maximum(self._peaks, self.clearances(env)), self._peaks), 0.)
        self._valid = (self._valid | in_air) & moving[:, None]
        landed = sensor.compute_first_contact(dt=env.step_dt) & self._valid
        error = ((self._peaks - target_height).abs() - tolerance).clamp_min(0.) / scale
        # RewardManager multiplies by step_dt. Undo that for an event cost,
        # otherwise a 50 Hz landing penalty is diluted by a factor of 50.
        cost = (error.square() * landed).sum(1) / env.step_dt
        env.extras['log']['Metrics/sole_peak_height'] = (
            (self._peaks * landed).sum() / landed.sum().clamp_min(1))
        self._peaks = torch.where(landed, 0., self._peaks)
        self._valid &= ~landed
        return cost

class SoleClearanceCost(SoleClearanceExcessCost):
    """Keep the original velocity-weighted clearance cost with collision soles."""

    def __call__(self, env, target_height, asset_cfg, command_name, command_threshold):
        robot = env.scene[asset_cfg.name]
        speed = robot.data.site_lin_vel_w[:, asset_cfg.site_ids, :2].norm(dim=-1)
        command = env.command_manager.get_command(command_name)
        moving = command[:, :2].norm(dim=1) + command[:, 2].abs() > command_threshold
        return ((self.clearances(env)-target_height).abs()*speed).sum(1)*moving

class SoleSwingCost(SoleSwingPeakCost):
    """Settle10mm minimum clearance at landing, retaining swings across a stop."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not math.isclose(cfg.params['target_height']-cfg.params['tolerance'],
                            MINIMUM_CLEARANCE_M, abs_tol=1e-12):
            raise ValueError('Every completed motion swing must clear at least10mm')

    def __call__(self, env, asset_cfg, sensor_name, command_name, target_height,
                 tolerance, scale, command_threshold):
        del asset_cfg
        sensor = env.scene[sensor_name]
        air = sensor.data.current_air_time
        if air is None or air.shape != self._peaks.shape:
            raise ValueError('Require both feet contact clocks in policy foot order')
        command = env.command_manager.get_command(command_name)
        moving = command[:, :2].norm(dim=1) + command[:, 2].abs() > command_threshold
        in_air = air > 0.
        self._valid |= in_air & moving[:, None]
        self._peaks = torch.where(self._valid & in_air,
            torch.maximum(self._peaks, self.clearances(env)), self._peaks)
        landed = sensor.compute_first_contact(dt=env.step_dt) & self._valid
        error = ((self._peaks-target_height).abs()-tolerance).clamp_min(0.)/scale
        cost = (error.square()*landed).sum(1)/env.step_dt
        count = landed.sum().clamp_min(1)
        env.extras['log'].update({
            'Metrics/sole_swing_peak_m': (self._peaks*landed).sum()/count,
            'Metrics/sole_swings_below_10mm_fraction':
                ((self._peaks < MINIMUM_CLEARANCE_M) & landed).sum()/count,
            'Metrics/sole_completed_swings': landed.sum().float()})
        self._peaks = torch.where(landed, 0., self._peaks)
        self._valid &= ~landed
        return cost

def large_step_action_rate(env, maximum_step_rad, scale_rad):
    """Keep native targets and the base cost; price single steps above20degrees."""
    if maximum_step_rad <= 0. or scale_rad <= 0.:
        raise ValueError('Target step scales must be positive')
    delta = (env.action_manager.action-env.action_manager.prev_action).abs()
    excess = (delta-maximum_step_rad).clamp_min(0.)/scale_rad
    extra = excess.square().sum(1)
    env.extras['log']['Metrics/large_target_step_cost'] = extra.mean()
    return action_rate_l2(env)+extra

def stopped_request(env, command_name):
    """Read the requested command, before its retained command EMA."""
    target = env.command_manager.get_term(command_name).target_command
    if target.shape != (env.num_envs, 3):
        raise ValueError('Require the actual three-axis requested motion command')
    return target.eq(0.).all(1)

class SettlingClearanceCost(SoleClearanceCost):
    """Remove the low-height price immediately on a requested stop."""

    def __call__(self, env, target_height, asset_cfg, command_name, command_threshold):
        robot = env.scene[asset_cfg.name]
        speed = robot.data.site_lin_vel_w[:, asset_cfg.site_ids, :2].norm(dim=-1)
        command = env.command_manager.get_command(command_name)
        moving = command[:, :2].norm(dim=1) + command[:, 2].abs() > command_threshold
        error = self.clearances(env) - target_height
        cost = torch.where(stopped_request(env, command_name)[:, None],
                           error.clamp_min(0.), error.abs())
        return (cost * speed).sum(1) * moving

class SettlingSwingCost(SoleSwingCost):
    """Exempt the lower bound once a swing encounters a stop, until landing."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._stop_seen = torch.zeros_like(self._valid)
        self._motion_seen = torch.zeros_like(self._valid)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._stop_seen[ids] = self._motion_seen[ids] = False

    def __call__(self, env, asset_cfg, sensor_name, command_name, target_height,
                 tolerance, scale, command_threshold):
        del asset_cfg
        sensor = env.scene[sensor_name]
        air = sensor.data.current_air_time
        if air is None or air.shape != self._peaks.shape:
            raise ValueError('Require both feet contact clocks in policy foot order')
        command = env.command_manager.get_command(command_name)
        moving = command[:, :2].norm(dim=1) + command[:, 2].abs() > command_threshold
        stopped = stopped_request(env, command_name)
        in_air = air > 0.
        self._valid |= in_air
        self._motion_seen |= in_air & moving[:, None] & ~stopped[:, None]
        # Include a stop on the landing control. A quick restart must not
        # reinstate the lower bound partway through the same settling swing.
        self._stop_seen |= self._valid & stopped[:, None]
        self._peaks = torch.where(in_air,
            torch.maximum(self._peaks, self.clearances(env)), self._peaks)
        landed = sensor.compute_first_contact(dt=env.step_dt) & self._valid
        required = landed & self._motion_seen & ~self._stop_seen
        lower = ((target_height-tolerance-self._peaks).clamp_min(0.)/scale).square()
        upper = ((self._peaks-target_height-tolerance).clamp_min(0.)/scale).square()
        # Retain the event price above30mm, including a settling swing.
        cost = (lower*required + upper*landed).sum(1)/env.step_dt
        count = landed.sum().clamp_min(1)
        required_count = required.sum().clamp_min(1)
        env.extras['log'].update({
            'Metrics/sole_swing_peak_m': (self._peaks*landed).sum()/count,
            'Metrics/sole_swings_below_10mm_fraction':
                ((self._peaks < .010) & required).sum()/required_count,
            'Metrics/sole_completed_swings': landed.sum().float(),
            'Metrics/sole_height_required_swings': required.sum().float(),
            'Metrics/sole_stop_exempt_swings': (landed & self._stop_seen).sum().float()})
        self._peaks = torch.where(landed, 0., self._peaks)
        self._valid &= ~landed
        self._stop_seen &= ~landed
        self._motion_seen &= ~landed
        return cost

class ClearanceMarginCost(SettlingSwingCost):
    """Raise the training floor while retaining stop latches and the upper bound."""

    def __call__(self, env, asset_cfg, sensor_name, command_name, target_height,
                 tolerance, scale, command_threshold, minimum_training_height):
        upper = target_height+tolerance
        if not target_height-tolerance < minimum_training_height < target_height:
            raise ValueError('Require training clearance margin above the accepted floor')
        # Recenter the inherited interval to [15,30]mm. Its per-swing state,
        # raw-stop exemption,10mm diagnostic and30mm upper cost stay intact.
        center = (minimum_training_height+upper)/2.
        width = (upper-minimum_training_height)/2.
        env.extras['log']['Metrics/sole_training_minimum_m'] = minimum_training_height
        return super().__call__(env, asset_cfg, sensor_name, command_name,
                                center, width, scale, command_threshold)

class OnsetTargetStepCost(ManagerTermBase):
    """Apply extra cost only to >20degree changes after an actual held stop."""

    def __init__(self, cfg, env):
        super().__init__(env)
        p = cfg.params
        if (min(p['stop_hold_s'],p['onset_window_s']) < env.step_dt
                or p['onset_excess_multiplier'] <= 1.):
            raise ValueError('Require a real stop, positive onset window and excess emphasis')
        self._held = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._remaining = torch.zeros_like(self._held)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._held[ids] = self._remaining[ids] = 0

    def __call__(self, env, maximum_step_rad, scale_rad, command_name,
                 stop_hold_s, onset_window_s, onset_excess_multiplier):
        stop_steps = math.ceil(stop_hold_s/env.step_dt-1e-9)
        window_steps = math.ceil(onset_window_s/env.step_dt-1e-9)
        stopped = stopped_request(env,command_name)
        onset = ~stopped & self._held.ge(stop_steps)
        self._remaining = torch.where(onset, window_steps,
                                      torch.where(stopped,0,self._remaining))
        active = self._remaining.gt(0)
        self._remaining = (self._remaining-1).clamp_min(0)
        self._held = torch.where(stopped,self._held+1,0)
        original = large_step_action_rate(env,maximum_step_rad,scale_rad)
        delta = (env.action_manager.action-env.action_manager.prev_action).abs()
        excess = ((delta-maximum_step_rad).clamp_min(0.)/scale_rad).square().sum(1)
        extra = excess*active*(onset_excess_multiplier-1.)
        env.extras['log'].update({
            'Metrics/onset_target_active_fraction': active.float().mean(),
            'Metrics/onset_target_added_cost': extra.mean(),
            'Metrics/onset_target_excess_multiplier': onset_excess_multiplier})
        return original+extra

class ReleaseTargetStepCost(OnsetTargetStepCost):
    """Emphasize only >20degree changes during the first half-second of stop."""

    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        if (cfg.params['release_window_s']<env.step_dt
                or cfg.params['release_excess_multiplier']<=1.):
            raise ValueError('Require a positive release window and excess emphasis')
        self._was_moving=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
        self._release_remaining=torch.zeros(env.num_envs,dtype=torch.long,device=env.device)

    def reset(self,env_ids=None):
        super().reset(env_ids)
        ids=slice(None) if env_ids is None else env_ids
        self._was_moving[ids]=False
        self._release_remaining[ids]=0

    def __call__(self,env,maximum_step_rad,scale_rad,command_name,
                 stop_hold_s,onset_window_s,onset_excess_multiplier,
                 release_window_s,release_excess_multiplier):
        original=super().__call__(env,maximum_step_rad,scale_rad,command_name,
                                  stop_hold_s,onset_window_s,onset_excess_multiplier)
        stopped=stopped_request(env,command_name)
        released=stopped&self._was_moving
        steps=math.ceil(release_window_s/env.step_dt-1e-9)
        self._release_remaining=torch.where(released,steps,
            torch.where(stopped,self._release_remaining,0))
        active=self._release_remaining.gt(0)
        self._release_remaining=(self._release_remaining-1).clamp_min(0)
        self._was_moving.copy_(~stopped)
        delta=(env.action_manager.action-env.action_manager.prev_action).abs()
        excess=((delta-maximum_step_rad).clamp_min(0.)/scale_rad).square().sum(1)
        extra=excess*active*(release_excess_multiplier-1.)
        env.extras['log'].update({
            'Metrics/release_target_active_fraction':active.float().mean(),
            'Metrics/release_target_added_cost':extra.mean(),
            'Metrics/release_target_excess_multiplier':release_excess_multiplier})
        return original+extra

class TargetMarginCost(ReleaseTargetStepCost):
    """Start the existing excess cost below20degrees without clipping outputs."""

    def __call__(self, env, maximum_step_rad, scale_rad, command_name,
                 stop_hold_s, onset_window_s, onset_excess_multiplier,
                 release_window_s, release_excess_multiplier, training_step_rad):
        if not 0. < training_step_rad < maximum_step_rad:
            raise ValueError('Require a training margin below the unchanged acceptance limit')
        delta = (env.action_manager.action-env.action_manager.prev_action).abs()
        env.extras['log'].update({
            'Metrics/target_training_limit_deg': math.degrees(training_step_rad),
            'Metrics/target_acceptance_limit_deg': math.degrees(maximum_step_rad),
            'Metrics/target_controls_above_acceptance_fraction':
                (delta > maximum_step_rad+1e-7).any(1).float().mean()})
        return super().__call__(env, training_step_rad, scale_rad, command_name,
            stop_hold_s, onset_window_s, onset_excess_multiplier,
            release_window_s, release_excess_multiplier)

class FirstSwingClearanceCost(ClearanceMarginCost):
    """Retain the full gait recipe and emphasize the first required landing."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = cfg.params
        if (params['startup_stop_hold_s'] < env.step_dt
                or not math.isfinite(params['startup_swing_cost_multiplier'])
                or params['startup_swing_cost_multiplier'] < 1.):
            raise ValueError('Require a held stop and a finite first-swing multiplier')
        self._held_stop = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._first_pending = torch.zeros_like(self._valid)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._held_stop[ids] = 0
        self._first_pending[ids] = False

    def __call__(self, env, asset_cfg, sensor_name, command_name, target_height,
                 tolerance, scale, command_threshold, minimum_training_height,
                 startup_stop_hold_s, startup_swing_cost_multiplier):
        stopped = stopped_request(env, command_name)
        hold_steps = math.ceil(startup_stop_hold_s / env.step_dt - 1e-9)
        onset = ~stopped & self._held_stop.ge(hold_steps)
        self._first_pending &= ~stopped[:, None]
        self._first_pending |= onset[:, None]
        self._held_stop = torch.where(stopped, self._held_stop + 1, 0)
        sensor = env.scene[sensor_name]
        in_air = sensor.data.current_air_time > 0.
        command = env.command_manager.get_command(command_name)
        moving = command[:, :2].norm(dim=1) + command[:, 2].abs() > command_threshold
        landed = sensor.compute_first_contact(dt=env.step_dt) & (self._valid | in_air)
        required = (landed & (self._motion_seen | (in_air & moving[:, None]))
                    & ~self._stop_seen & ~stopped[:, None])
        first = required & self._first_pending
        peaks = torch.where(in_air, torch.maximum(self._peaks, self.clearances(env)), self._peaks)
        deficit = ((minimum_training_height - peaks).clamp_min(0.) / scale).square()
        extra = (startup_swing_cost_multiplier - 1.) * (deficit * first).sum(1) / env.step_dt
        base = super().__call__(env, asset_cfg, sensor_name, command_name, target_height,
            tolerance, scale, command_threshold, minimum_training_height)
        self._first_pending &= ~required
        count = first.sum().clamp_min(1)
        env.extras['log'].update({
            'Metrics/startup_first_swing_count': first.sum().float(),
            'Metrics/startup_first_swing_peak_m': (peaks * first).sum() / count,
            'Metrics/startup_first_swing_below10_fraction': ((peaks < .010) & first).sum() / count,
            'Metrics/startup_first_swing_added_cost': extra.mean(),
            'Metrics/startup_first_swing_multiplier': startup_swing_cost_multiplier})
        return base + extra

class SoleClearanceCache:
    """Share one unchanged measurement within a control reward computation."""

    def __init__(self, owner):
        self.geoms = tuple(owner._geoms)
        self.owner = owner
        self.invalidate()

    def invalidate(self):
        self.token = None

    def read(self, env):
        token = (env.common_step_counter, env._sim_step_counter)
        if token != self.token:
            self.value = SoleClearanceExcessCost.clearances(self.owner, env)
            self.token = token
        return self.value

class CachedSoleClearance:
    """Keep the inherited reward and invalidate shared geometry on every reset."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not hasattr(env, 'velocity_sole_clearance_cache'):
            env.velocity_sole_clearance_cache = SoleClearanceCache(self)
        self._clearance_cache = env.velocity_sole_clearance_cache
        if self._clearance_cache.geoms != tuple(self._geoms):
            raise ValueError('Shared clearance rewards must use exactly the same ordered sole meshes')

    def clearances(self, env):
        return self._clearance_cache.read(env)

    def reset(self, env_ids=None):
        self._clearance_cache.invalidate()
        return super().reset(env_ids)

class CachedSettlingClearanceCost(CachedSoleClearance, SettlingClearanceCost):
    """Use the unchanged continuous height cost with a shared measurement."""

class CachedFirstSwingClearanceCost(CachedSoleClearance, FirstSwingClearanceCost):
    """Reuse height in both the first-landing term and its inherited swing cost."""

class MotionSwingClearanceCost(CachedFirstSwingClearanceCost):
    """Emphasize every required low landing, retaining first-step and stop rules."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        value = cfg.params['normal_swing_lower_multiplier']
        if not math.isfinite(value) or value <= 1.:
            raise ValueError('Require a finite additional normal-swing lower cost')

    def __call__(self, env, asset_cfg, sensor_name, command_name, target_height,
                 tolerance, scale, command_threshold, minimum_training_height,
                 startup_stop_hold_s, startup_swing_cost_multiplier,
                 normal_swing_lower_multiplier, refinement_start_step,
                 refinement_end_step):
        sensor = env.scene[sensor_name]
        in_air = sensor.data.current_air_time > 0.
        stopped = stopped_request(env, command_name)
        command = env.command_manager.get_command(command_name)
        moving = command[:, :2].norm(dim=1) + command[:, 2].abs() > command_threshold
        landed = sensor.compute_first_contact(dt=env.step_dt) & (self._valid | in_air)
        required = (landed & (self._motion_seen | (in_air & moving[:, None]))
                    & ~self._stop_seen & ~stopped[:, None])
        hold_steps = math.ceil(startup_stop_hold_s / env.step_dt - 1e-9)
        onset = ~stopped & self._held_stop.ge(hold_steps)
        first = required & (self._first_pending | onset[:, None])
        peaks = torch.where(in_air, torch.maximum(self._peaks, self.clearances(env)), self._peaks)
        deficit = ((minimum_training_height-peaks).clamp_min(0.) / scale).square()
        first_gain = torch.where(first, startup_swing_cost_multiplier, 1.)
        extra = ((normal_swing_lower_multiplier-1.) *
                 (deficit * required * first_gain).sum(1) / env.step_dt)
        lower = ((target_height - tolerance - peaks).clamp_min(0.) / scale).square()
        upper = ((peaks - target_height - tolerance).clamp_min(0.) / scale).square()
        baseline = (lower * required + upper * landed).sum(1) / env.step_dt
        original = super().__call__(env, asset_cfg, sensor_name, command_name,
            target_height, tolerance, scale, command_threshold, minimum_training_height,
            startup_stop_hold_s, startup_swing_cost_multiplier)
        phase = refinement_fraction(env, refinement_start_step, refinement_end_step)
        env.extras['log']['Metrics/startup_first_swing_added_cost'] *= phase
        if phase == 0.:
            env.extras['log']['Metrics/sole_training_minimum_m'] = target_height - tolerance
        env.extras['log'].update({
            'Metrics/motion_swing_lower_added_cost': (phase * extra).mean(),
            'Metrics/motion_swing_lower_multiplier': normal_swing_lower_multiplier})
        return original + extra if phase == 1. else baseline + phase * (original + extra - baseline)

class MotionTargetMarginCost(TargetMarginCost):
    """Strengthen only moving target excess, preserving smooth-action penalties."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        value = cfg.params['moving_target_excess_multiplier']
        if not math.isfinite(value) or value <= 1.:
            raise ValueError('Require a finite additional moving-target excess cost')

    def __call__(self, env, maximum_step_rad, scale_rad, command_name,
                 stop_hold_s, onset_window_s, onset_excess_multiplier,
                 release_window_s, release_excess_multiplier, training_step_rad,
                 moving_target_excess_multiplier, refinement_start_step,
                 refinement_end_step):
        original = super().__call__(env, maximum_step_rad, scale_rad, command_name,
            stop_hold_s, onset_window_s, onset_excess_multiplier,
            release_window_s, release_excess_multiplier, training_step_rad)
        stopped = stopped_request(env, command_name)
        # Strengthen the moving component without multiplying the smooth-action
        # term or the parent's separate held-start and release additions.
        delta = (env.action_manager.action-env.action_manager.prev_action).abs()
        excess = ((delta-training_step_rad).clamp_min(0.) / scale_rad).square().sum(1)
        extra = (moving_target_excess_multiplier-1.) * excess * ~stopped
        phase = refinement_fraction(env, refinement_start_step, refinement_end_step)
        for name in ('large_target_step_cost', 'onset_target_added_cost', 'release_target_added_cost'):
            env.extras['log']['Metrics/' + name] *= phase
        env.extras['log'].update({
            'Metrics/motion_target_added_cost': (phase * extra).mean(),
            'Metrics/motion_target_excess_multiplier': moving_target_excess_multiplier,
            'Metrics/refinement_fraction': delta.new_tensor(phase)})
        baseline = action_rate_l2(env)
        return original + extra if phase == 1. else baseline + phase * (original + extra - baseline)

def excessive_sole_tilt(normal_z, allowed_degrees=20., scale_degrees=45.):
    """Leave normal lift/landing rotation free; price excessive sole inclination."""
    start = math.cos(math.radians(allowed_degrees))
    scale = start-math.cos(math.radians(scale_degrees))
    return ((start-normal_z).clamp_min(0.) / scale).square().sum(1)

def low_edge_motion(vertices, rotations, positions, site_positions, site_linear,
                    site_angular, ground_height, safe_height, speed_scale):
    """Maximum per-foot vertex risk; all four public foot parts participate."""
    risks = []
    for part, points in enumerate(vertices):
        foot = part // 2
        world = (rotations[:, part, None, :, 0] * points[None, :, 0, None]
                 + rotations[:, part, None, :, 1] * points[None, :, 1, None]
                 + rotations[:, part, None, :, 2] * points[None, :, 2, None]
                 + positions[:, part, None])
        offset = world - site_positions[:, foot, None]
        velocity = (site_linear[:, foot, None]
                    + torch.cross(site_angular[:, foot, None].expand_as(offset), offset, dim=-1))
        height = world[:, :, 2] - ground_height[:, None]
        low = ((safe_height-height) / safe_height).clamp(0., 1.)
        speed_squared = velocity[:, :, :2].square().sum(-1) / speed_scale**2
        risks.append((low.square() * speed_squared).amax(1))
    return torch.stack(risks, dim=1).reshape(-1, 2, 2).amax(2).sum(1)

class SafeFootMotionCost(CachedSettlingClearanceCost):
    """Keep prior clearance and stop rules, while measuring each moving edge."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        import mujoco

        selector = cfg.params['asset_cfg']
        robot = env.scene[selector.name]
        indices, names = robot.find_geoms(GEOM_NAMES, preserve_order=True)
        if tuple(names) != GEOM_NAMES:
            raise ValueError('Require every public foot collision part in its defined order')
        self._edge_geoms = robot.indexing.geom_ids[indices].cpu().tolist()
        self._edge_vertices = [torch.as_tensor(contact_support_vertices(env.sim.mj_model, [g])[0],
            device=env.device, dtype=torch.float32) for g in self._edge_geoms]
        # The measurement helper uses the public unprefixed site names. Read
        # the same public CAD, independently of the scene's entity prefix.
        public_model = add_walk_contacts(mujoco.MjSpec.from_file(str(ROBOT_XML))).compile()
        normals, _ = collision_sole_normals(public_model)
        self._sole_normals = torch.as_tensor(normals, device=env.device, dtype=torch.float32)
        self._edge_cost = (compiled_or_eager(low_edge_motion)
                           if torch.device(env.device).type == 'cuda' else low_edge_motion)

    def __call__(self, env, target_height, asset_cfg, command_name, command_threshold,
                 edge_safe_height, edge_speed_scale, edge_cost_scale, tilt_cost_scale,
                 refinement_start_step, refinement_end_step):
        original = super().__call__(env, target_height, asset_cfg, command_name, command_threshold)
        phase = refinement_fraction(env, refinement_start_step, refinement_end_step)
        if phase == 0.:
            env.extras['log'].update({'Metrics/low_edge_added_cost': original.new_zeros(()),
                                     'Metrics/sole_tilt_added_cost': original.new_zeros(())})
            return original
        robot = env.scene[asset_cfg.name]
        data = robot.data
        sites = asset_cfg.site_ids
        edge = self._edge_cost(self._edge_vertices,
            env.sim.data.geom_xmat[:, self._edge_geoms].reshape(-1, 4, 3, 3),
            env.sim.data.geom_xpos[:, self._edge_geoms], data.site_pos_w[:, sites],
            data.site_lin_vel_w[:, sites], data.site_ang_vel_w[:, sites],
            env.scene.env_origins[:, 2], edge_safe_height, edge_speed_scale)
        normal = quat_apply(data.site_quat_w[:, sites], self._sole_normals.expand(env.num_envs, -1, -1))
        tilt = excessive_sole_tilt(normal[:, :, 2])
        command = env.command_manager.get_command(command_name)
        moving = command[:, :2].norm(dim=1) + command[:, 2].abs() > command_threshold
        active = moving & ~stopped_request(env, command_name)
        edge_added = phase * edge_cost_scale * edge * active
        tilt_added = phase * tilt_cost_scale * tilt * active
        env.extras['log'].update({'Metrics/low_edge_added_cost': edge_added.mean(),
                                 'Metrics/sole_tilt_added_cost': tilt_added.mean()})
        return original + edge_added + tilt_added

def lateral_body_damping(env, asset_cfg, command_name, lateral_gain):
    """Strengthen the existing roll/pitch damping during lateral motion only."""
    original = body_angular_velocity_penalty(env, asset_cfg)
    requested = env.command_manager.get_term(command_name).target_command[:, 1].abs()
    filtered = env.command_manager.get_command(command_name)[:, 1].abs()
    fraction = (torch.maximum(requested, filtered)/.3).clamp(0., 1.)
    added = (lateral_gain-1.) * fraction * original
    env.extras['log']['Metrics/lateral_body_added_cost'] = added.mean()
    return original + added
