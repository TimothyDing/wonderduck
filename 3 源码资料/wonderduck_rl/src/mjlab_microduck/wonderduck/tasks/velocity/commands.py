"""Velocity command sampling and request filtering."""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import math
import numpy as np
import torch
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import matrix_from_quat

COMMAND_ALPHA = .2
CONTROL_PERIOD_S = .02
PATTERNS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
PATTERNS += tuple((x, y, 0) for x, y in itertools.product((1, -1), repeat=2))
PATTERNS += tuple((x, 0, yaw) for x, yaw in itertools.product((1, -1), repeat=2))
PATTERNS += tuple((0, y, yaw) for y, yaw in itertools.product((1, -1), repeat=2))
PATTERNS += tuple(itertools.product((1, -1), repeat=3))


class VelocityCommandCommandOnly(UniformVelocityCommand):
    """Like UniformVelocityCommand but only draws the command arrows (no actual velocity arrows)."""

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        # Turn-in-place practice: for a fraction of envs, zero the linear velocity
        # and force a meaningful (away-from-zero) yaw command. Independent uniform
        # sampling almost never produces "lin≈0, |ang| large" (~2% of samples), so
        # spinning on the spot was effectively untrained → slow/unstable real-robot
        # turning. Mirrors the base rel_forward_envs mechanism.
        p = getattr(self.cfg, "rel_turn_in_place_envs", 0.0)
        if p <= 0.0:
            return
        r = torch.empty(len(env_ids), device=self.device)
        turn_ids = env_ids[r.uniform_(0.0, 1.0) < p]
        if len(turn_ids) == 0:
            return
        self.vel_command_b[turn_ids, 0] = 0.0
        self.vel_command_b[turn_ids, 1] = 0.0
        lo, hi = self.cfg.ranges.ang_vel_z
        maxr = max(abs(lo), abs(hi))
        rr = torch.empty(len(turn_ids), device=self.device)
        sign = torch.where(rr.uniform_(0.0, 1.0) < 0.5, -1.0, 1.0)
        minimum_fraction = self.cfg.turn_in_place_min_frac
        if not 0. <= minimum_fraction <= 1.:
            raise ValueError("turn_in_place_min_frac must be within [0, 1]")
        mag = torch.empty(len(turn_ids), device=self.device).uniform_(minimum_fraction * maxr, maxr)
        self.vel_command_b[turn_ids, 2] = sign * mag
        # These envs must actually turn — un-mark them as standing (which would
        # zero the command) and refresh the world-frame reference copy.
        self.is_standing_env[turn_ids] = False
        self.vel_command_w[turn_ids] = self.vel_command_b[turn_ids]

    def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
        batch = visualizer.env_idx
        if batch >= self.num_envs:
            return

        cmds = self.command.cpu().numpy()
        base_pos_ws = self.robot.data.root_link_pos_w.cpu().numpy()
        base_quat_w = self.robot.data.root_link_quat_w
        base_mat_ws = matrix_from_quat(base_quat_w).cpu().numpy()

        base_pos_w = base_pos_ws[batch]
        base_mat_w = base_mat_ws[batch]
        cmd = cmds[batch]

        if np.linalg.norm(base_pos_w) < 1e-6:
            return

        def local_to_world(vec: np.ndarray) -> np.ndarray:
            return base_pos_w + base_mat_w @ vec

        scale = self.cfg.viz.scale * 2.0
        z_offset = self.cfg.viz.z_offset

        # Command linear velocity arrow (blue).
        cmd_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
        cmd_lin_to = local_to_world(
            (np.array([0, 0, z_offset]) + np.array([cmd[0], cmd[1], 0])) * scale
        )
        visualizer.add_arrow(cmd_lin_from, cmd_lin_to, color=(0.2, 0.2, 0.6, 0.6), width=0.015)

@dataclass(kw_only=True)
class VelocityCommandCommandOnlyCfg(UniformVelocityCommandCfg):
    # Fraction of envs commanded to turn in place (lin=0, |ang| forced to
    # [0.4·max, max]) each resample. 0 = disabled (base uniform sampling only).
    rel_turn_in_place_envs: float = 0.0
    # Keep pure-turn samples away from zero so both yaw signs receive a useful
    # tracking gradient.  Wonderduck VelStand lowers this for startup/turning
    # coverage; the base velocity recipe retains the historical 0.4 value.
    turn_in_place_min_frac: float = 0.4

    def __post_init__(self):
        super().__post_init__()
        if not 0. <= self.rel_turn_in_place_envs <= 1.:
            raise ValueError("rel_turn_in_place_envs must be within [0, 1]")
        if not 0. <= self.turn_in_place_min_frac <= 1.:
            raise ValueError("turn_in_place_min_frac must be within [0, 1]")

    def build(self, env: ManagerBasedRlEnv) -> "VelocityCommandCommandOnly":
        return VelocityCommandCommandOnly(self, env)

def select_lateral(command, env_ids, fraction):
    """Use only mixed samples; preserve standing, forward and turn buckets."""
    values = command.vel_command_b[env_ids]
    mixed = ((~command.is_standing_env[env_ids]) & (values[:, 0] != 0.)
             & (values[:, 1] != 0.) & (values[:, 2] != 0.))
    chosen = mixed & (torch.rand(len(env_ids), device=command.device) < fraction)
    ids = env_ids[chosen]
    command.vel_command_b[ids, 0] = 0.
    command.vel_command_b[ids, 2] = 0.
    command.vel_command_w[ids] = command.vel_command_b[ids]
    return chosen

class CoveredVelocityCommand(VelocityCommandCommandOnly):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        select_lateral(self, env_ids, self.cfg.lateral_fraction_of_mixed)

@dataclass(kw_only=True)
class CoveredVelocityCommandCfg(VelocityCommandCommandOnlyCfg):
    lateral_fraction_of_mixed: float = .5

    def __post_init__(self):
        super().__post_init__()
        if not 0. < self.lateral_fraction_of_mixed < 1.:
            raise ValueError('Retain a nonempty mixed-command share')

    def build(self, env):
        return CoveredVelocityCommand(self, env)

class SignedLongitudinalCommand(CoveredVelocityCommand):
    def _resample_command(self, env_ids):
        import torch

        super()._resample_command(env_ids)
        values = self.vel_command_b[env_ids]
        forward = ((values[:, 0] > 0.) & (values[:, 1] == 0.) & (values[:, 2] == 0.)
                   & ~self.is_standing_env[env_ids])
        selected = env_ids[forward & (torch.rand(len(env_ids), device=self.device)
                                     < self.cfg.backward_fraction)]
        self.vel_command_b[selected, 0] *= -1.
        self.vel_command_w[selected] = self.vel_command_b[selected]

@dataclass(kw_only=True)
class SignedLongitudinalCommandCfg(CoveredVelocityCommandCfg):
    backward_fraction: float = .5

    def __post_init__(self):
        super().__post_init__()
        if self.backward_fraction != .5 or self.ranges.lin_vel_x != (-.4, .4):
            raise ValueError('Split the existing symmetric longitudinal range equally by sign')

    def build(self, env):
        return SignedLongitudinalCommand(self, env)

def filter_velocity_command(current, target):
    """Accept either NumPy arrays or Torch tensors, retaining their dtype."""
    return current + COMMAND_ALPHA * (target - current)

class FilteredVelocityCommand(SignedLongitudinalCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if (not math.isclose(env.step_dt, CONTROL_PERIOD_S, abs_tol=1e-12)
                or cfg.rel_world_envs != 0. or cfg.rel_heading_envs != 0.):
            raise ValueError('The robot EMA requires 50 Hz body-frame commands')
        self._filtered = torch.zeros_like(self.vel_command_b)
        self._requested = torch.zeros_like(self.vel_command_b)

    @property
    def target_command(self):
        return self._requested

    def reset(self, env_ids):
        self._filtered[env_ids] = 0.
        self._requested[env_ids] = 0.
        self.vel_command_b[env_ids] = 0.
        self.vel_command_w[env_ids] = 0.
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Keep the established random draws, including their exact-zero endpoints.
        self.is_heading_env[env_ids] = False
        self.is_world_env[env_ids] = False

    def _resample(self, env_ids):
        super()._resample(env_ids)
        target = self.vel_command_b[env_ids].clone()
        target[self.is_standing_env[env_ids]] = 0.
        self._requested[env_ids] = target
        self.vel_command_b[env_ids] = self._filtered[env_ids]
        self.vel_command_w[env_ids] = self._filtered[env_ids]

    def _update_command(self):
        # Standing is a zero request, so upstream must not erase the EMA tail.
        self._filtered.copy_(filter_velocity_command(self._filtered, self._requested))
        self.vel_command_b.copy_(self._filtered)
        self.vel_command_w.copy_(self._filtered)

    def timing_state(self):
        if (not torch.isfinite(self._filtered).all()
                or not torch.isfinite(self._requested).all()
                or not torch.equal(self.command, self._filtered)
                or not torch.equal(self.vel_command_w, self._filtered)
                or self.is_world_env.any() or self.is_heading_env.any()):
            raise ValueError('The live EMA state differs from the robot command contract')
        return dict(command_filter='exponential', command_alpha=COMMAND_ALPHA,
            control_period_s=CONTROL_PERIOD_S, num_envs=self.num_envs,
            filtered_and_requested_finite=True, all_command_changes_filtered=True,
            max_target_distance=float((self._requested-self._filtered).abs().max()),
            stop_timer_reference='raw_requested_target', exact_zero_snap=False)

@dataclass(kw_only=True)
class FilteredVelocityCommandCfg(SignedLongitudinalCommandCfg):
    command_alpha: float = COMMAND_ALPHA

    def __post_init__(self):
        super().__post_init__()
        if self.command_alpha != COMMAND_ALPHA:
            raise ValueError('Use the robot velocity EMA alpha=0.2')

    def build(self, env):
        return FilteredVelocityCommand(self, env)

class LongitudinalCoverageCommand(FilteredVelocityCommand):
    """Sample the full pure longitudinal range instead of the upstream0.3 floor."""

    def __init__(self, cfg, env):
        import torch

        super().__init__(cfg, env)
        self._sequence = torch.arange(env.num_envs, device=self.device).remainder(4).eq(0)
        self._next_stop = torch.ones(env.num_envs, device=self.device, dtype=torch.bool)
        self._first_stop = torch.ones_like(self._next_stop)
        self._held_steps = torch.zeros(env.num_envs, device=self.device, dtype=torch.long)
        self._onset_remaining = torch.zeros_like(self._held_steps)
        self._coverage_counts = torch.zeros(5, device=self.device, dtype=torch.long)

    def reset(self, env_ids):
        import torch

        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self._next_stop[env_ids] = self._first_stop[env_ids] = True
        self._held_steps[env_ids] = self._onset_remaining[env_ids] = 0
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        import torch

        super()._resample_command(env_ids)
        values = self.vel_command_b[env_ids]
        pure = (values[:, 0].ne(0.) & values[:, 1:].eq(0.).all(1)
                & ~self.is_standing_env[env_ids])
        ids = env_ids[pure]
        sign = values[pure, 0].sign()
        low, high = self.cfg.ranges.lin_vel_x
        maximum = torch.where(sign < 0., -low, high)
        minimum = self.cfg.longitudinal_min_speed_m_s
        if (maximum < minimum).any():
            raise ValueError('Longitudinal command bounds do not cover the requested minimum')
        speed = minimum+(maximum-minimum)*torch.rand(len(ids), device=self.device)
        self.vel_command_b[ids, 0] = sign*speed
        self.vel_command_w[ids] = self.vel_command_b[ids]
        sequence = env_ids[self._sequence[env_ids]]
        stopped = sequence[self._next_stop[sequence]]
        moving = sequence[~self._next_stop[sequence]]
        self.is_standing_env[stopped], self.is_standing_env[moving] = True, False
        self.vel_command_b[sequence] = 0.
        sign = torch.where(torch.rand(len(moving), device=self.device) < .5, -1., 1.)
        maximum = torch.where(sign < 0., -low, high)
        speed = minimum+(maximum-minimum)*torch.rand(len(moving), device=self.device)
        self.vel_command_b[moving, 0] = sign*speed
        self.vel_command_w[sequence] = self.vel_command_b[sequence]
        self.time_left[stopped], self.time_left[moving] = 1., 3.
        first = stopped[self._first_stop[stopped]]
        self.time_left[first] = 1.+3.*torch.rand(len(first), device=self.device)
        self._first_stop[sequence] = False
        self._next_stop[sequence] = ~self._next_stop[sequence]

    def _update_command(self):
        import torch

        super()._update_command()
        requested = self.target_command
        zero = requested.eq(0.).all(1)
        forward = requested[:,0].gt(0.) & requested[:,1:].eq(0.).all(1)
        first = forward & self._held_steps.ge(20)
        self._onset_remaining = torch.where(first, 10,
            torch.where(forward, self._onset_remaining, 0))
        active = self._onset_remaining.gt(0)
        self._onset_remaining = (self._onset_remaining-1).clamp_min(0)
        self._held_steps = torch.where(zero, self._held_steps+1, 0)
        self._coverage_counts += torch.stack((torch.full_like(first.sum(), self.num_envs),
            active.sum(), first.sum(), forward.sum(), (forward & requested[:,0].le(.2)).sum()))

    def coverage_state(self):
        total, onset, first, forward, low = self._coverage_counts.tolist()
        return dict(total_observation_frames=total, forward_onset_frames=onset,
            forward_onsets_after_real_stop=first, pure_forward_frames=forward,
            pure_forward_at_most_point2_frames=low,
            forward_onset_fraction=onset/total if total else None,
            pure_forward_at_most_point2_fraction=low/forward if forward else None,
            sequence_environments=int(self._sequence.sum()), environment_count=self.num_envs)

@dataclass(kw_only=True)
class LongitudinalCoverageCommandCfg(FilteredVelocityCommandCfg):
    longitudinal_min_speed_m_s: float = .05
    sequence_environment_fraction: float = .25

    def __post_init__(self):
        super().__post_init__()
        if self.longitudinal_min_speed_m_s != .05 or self.sequence_environment_fraction != .25:
            raise ValueError('The reviewed correction covers longitudinal speeds from0.05m/s')

    def build(self, env):
        return LongitudinalCoverageCommand(self, env)

class BalancedSequenceCommand(LongitudinalCoverageCommand):
    """Use the retained nonzero distribution for all sequence motion intervals."""

    def _resample_command(self, env_ids):
        base = FilteredVelocityCommand
        base._resample_command(self,env_ids)
        sequence = env_ids[self._sequence[env_ids]]
        stopped = sequence[self._next_stop[sequence]]
        moving = sequence[~self._next_stop[sequence]]
        pending = moving[self.is_standing_env[moving]
                         | self.vel_command_b[moving].eq(0.).all(1)]
        # Rejection sampling retains the original mixture conditional on motion.
        # No command axis, direction or amplitude is invented for this cohort.
        while len(pending):
            base._resample_command(self,pending)
            pending = pending[self.is_standing_env[pending]
                              | self.vel_command_b[pending].eq(0.).all(1)]
        values = self.vel_command_b[env_ids]
        pure = (values[:,0].ne(0.) & values[:,1:].eq(0.).all(1)
                & ~self.is_standing_env[env_ids])
        ids = env_ids[pure]
        sign = values[pure,0].sign()
        low, high = self.cfg.ranges.lin_vel_x
        maximum = torch.where(sign < 0.,-low,high)
        minimum = self.cfg.longitudinal_min_speed_m_s
        if (maximum < minimum).any():
            raise ValueError('Longitudinal bounds do not cover the retained minimum')
        self.vel_command_b[ids,0] = sign*(minimum+(maximum-minimum)*torch.rand(len(ids),device=self.device))
        self.is_standing_env[stopped] = True
        self.vel_command_b[stopped] = 0.
        self.vel_command_w[env_ids] = self.vel_command_b[env_ids]
        self.time_left[stopped], self.time_left[moving] = 1., 3.
        first = stopped[self._first_stop[stopped]]
        self.time_left[first] = 1.+3.*torch.rand(len(first),device=self.device)
        self._first_stop[sequence] = False
        self._next_stop[sequence] = ~self._next_stop[sequence]

class MotionSequenceCommand(BalancedSequenceCommand):
    """Keep the stopping cohort and cover every nonzero direction combination."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._patterns = torch.tensor(PATTERNS, device=self.device, dtype=torch.float32)
        self._first_family = torch.arange(env.num_envs, device=self.device).div(4, rounding_mode='floor') % len(PATTERNS)
        self._family = self._first_family.clone()
        self._last_family = torch.full_like(self._family, -1)
        self._motion_counts = torch.zeros(len(PATTERNS), device=self.device, dtype=torch.long)
        self._stop_counts = torch.zeros_like(self._motion_counts)

    def reset(self, env_ids):
        ids = slice(None) if env_ids is None else env_ids
        self._family[ids] = self._first_family[ids]
        self._last_family[ids] = -1
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        sequence = env_ids[self._sequence[env_ids]]
        moving = sequence[~self.is_standing_env[sequence]]
        stopped = sequence[self.is_standing_env[sequence]]
        stopped_families = self._last_family[stopped]
        valid = stopped_families >= 0
        self._stop_counts += torch.bincount(stopped_families[valid], minlength=len(PATTERNS))
        family = self._family[moving]
        pattern = self._patterns[family]
        ranges = self.cfg.ranges
        bounds = pattern.new_tensor((ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z))
        maximum = torch.where(pattern < 0., -bounds[:, 0], bounds[:, 1])
        minimum = pattern.new_tensor((.05, .05, .1))
        if (maximum < minimum).any():
            raise ValueError('Full-direction motion ranges must cover the reviewed lower speeds')
        values = pattern * (minimum + (maximum-minimum)*torch.rand_like(pattern))
        self.vel_command_b[moving] = values
        self.vel_command_w[moving] = values
        self._motion_counts += torch.bincount(family, minlength=len(PATTERNS))
        self._last_family[moving] = family
        self._family[moving] = (family+1) % len(PATTERNS)

    def coverage_state(self):
        return dict(super().coverage_state(), motion_patterns=list(PATTERNS),
                    sequence_motion_counts=self._motion_counts.tolist(),
                    sequence_stop_counts=self._stop_counts.tolist())

@dataclass(kw_only=True)
class MotionSequenceCommandCfg(LongitudinalCoverageCommandCfg):
    sequence_command_distribution: str = 'stratified_body_motion_families'
    motion_sequence_families: int = len(PATTERNS)

    def __post_init__(self):
        super().__post_init__()
        if (self.motion_sequence_families != len(PATTERNS)
                or self.sequence_command_distribution != 'stratified_body_motion_families'):
            raise ValueError('Cover every moving family without changing the cohort size')

    def build(self, env):
        return MotionSequenceCommand(self, env)
