"""Kick-only return and foot-contact feedback for continuation training."""

from dataclasses import asdict, dataclass, replace

import torch
from mjlab.managers import RewardTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from rsl_rl.algorithms import PPO

from .kick_completion import CONTACT_DEADLINE_S, HOME_DEADLINE_S, MAX_CONTROL_STEPS
from .kick_return import ReturnProgress, return_potential, root_pose
from .motion_tracking import refinement_fraction
from .kick_sequence import RECOVERY_STEPS, elapsed_steps, timing_failure, update_completion, window_overshoot
from .kick_sequence_ppo import SequencePpo
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg


class DenseReturnProgress(ReturnProgress):
    """Price net drift during the kick, freezing the balance at its boundary."""

    def __call__(self, env, refinement_start_step, refinement_end_step):
        position, yaw = root_pose(env)
        angle = yaw - self.yaw
        heading = torch.atan2(angle.sin(), angle.cos())
        distance = (position - self.position).norm(dim=-1)
        elapsed = elapsed_steps(env)
        active = ((elapsed >= 0) & (elapsed <= env._kick_complete_step)
                  & ~env._kick_invalid_entry)
        potential = torch.where(active, return_potential(distance, heading), self.previous)
        fresh = self.last_step != env.common_step_counter
        self.credit = torch.where(fresh, (self.previous - potential) / env.step_dt, self.credit)
        self.previous = torch.where(fresh, potential, self.previous).detach()
        self.last_step[fresh] = env.common_step_counter
        return refinement_fraction(env, refinement_start_step, refinement_end_step) * self.credit


class LandingImpact(ManagerTermBase):
    """Charge increases in each kicking-foot contact peak after the foot lifts.

    Contact forces are sampled at every physics substep.  Accumulating the
    increases means a sustained landing is charged once for its maximum, while
    a second lift and impact is charged separately. Static initial support is
    not a landing. This is a soft training cost, not an actuator constraint.
    """

    def __init__(self, cfg, env):
        super().__init__(env)
        robot = env.scene['robot']
        self.sensor = env.scene['feet_ground_contact']
        _, names = robot.find_bodies(self.sensor.cfg.primary.pattern)
        if len(names) != 2 or set(names) != {'left_ankle', 'right_ankle'}:
            raise ValueError('Landing feedback requires the two ankle subtrees')
        self.foot = names.index(cfg.params['kicking_foot'] + '_ankle')
        self.bodies = robot.indexing.body_ids
        self.gravity = abs(float(env.sim.mj_model.opt.gravity[2]))
        if not self.gravity or self.sensor.cfg.history_length != env.cfg.decimation:
            raise ValueError('Landing feedback requires a full control-period force history')
        self.airborne = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.peak = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.airborne[ids] = False
        self.peak[ids] = 0.

    def __call__(self, env, kicking_foot):
        del kicking_foot
        history = self.sensor.data.force_history
        if history is None:
            raise ValueError('Landing feedback requires contact-force history')
        forces = history[:, self.foot].norm(dim=-1).flip(-1)
        elapsed = elapsed_steps(env)
        active = ((elapsed > 0) & (elapsed <= env._kick_complete_step)
                  & ~env._kick_invalid_entry)
        cost = torch.zeros_like(self.peak)
        for force in forces.unbind(-1):
            contact = force > 0.
            self.airborne |= active & ~contact
            landing = active & self.airborne & contact
            new_peak = torch.maximum(self.peak, force)
            cost += torch.where(landing, new_peak - self.peak, 0.)
            self.peak = torch.where(active & ~contact, 0.,
                                    torch.where(landing, new_peak, self.peak))
        weight = env.sim.model.body_mass[:, self.bodies].sum(dim=-1) * self.gravity
        return cost / weight / env.step_dt


def kick_finished(env):
    """End the episode at the kick boundary, without a recovery controller."""
    update_completion(env, None)
    elapsed = elapsed_steps(env)
    return (timing_failure(env)
            | ((elapsed >= MAX_CONTROL_STEPS) & (env._kick_complete_step > MAX_CONTROL_STEPS))
            | ((elapsed >= env._kick_complete_step) & ~env._kick_invalid_entry))


def timely_completion(env):
    contact, home = env._kick_contact_time, env._kick_home_time
    return ((contact >= 0.) & (contact <= CONTACT_DEADLINE_S + 1.e-7)
            & (home >= contact) & (home - contact <= HOME_DEADLINE_S + 1.e-7))


def incomplete_kick_penalty(env):
    """Retain the original failure cost if completion precedes ball contact."""
    elapsed = elapsed_steps(env)
    failed = ((elapsed == env._kick_complete_step) & ~env._kick_invalid_entry
              & ~timely_completion(env) & ~timing_failure(env))
    return -failed.float() * (2. / env.step_dt)


def ball_terminal_credit(env, discount):
    """Settle the already achieved ball objective without executing Stand.

    The original sequence kept its peak ball score constant for 100 recovery
    steps. Discount those fixed future scores back to the kick boundary so an
    earlier episode termination does not silently discard the ball objective.
    """
    from .kick_direction import DirectedWindowSpeed, directed_credit

    speed = env.reward_manager.get_term_cfg('ball_forward_velocity')
    overshoot = env.reward_manager.get_term_cfg('ball_speed_overshoot')
    if not isinstance(speed.func, DirectedWindowSpeed):
        raise ValueError('Require the original directed peak-speed term')
    peak = directed_credit(env._kick_window_speed, speed.func.lateral_at_peak,
        speed.params['max_speed'], speed.params['max_direction_error_deg'])
    excess = window_overshoot(env, **overshoot.params)
    score = speed.weight * peak + overshoot.weight * excess
    elapsed = elapsed_steps(env)
    completed = ((elapsed == env._kick_complete_step) & ~env._kick_invalid_entry
                 & timely_completion(env) & ~timing_failure(env))
    horizon = sum(discount ** i for i in range(1, RECOVERY_STEPS + 1))
    return completed.float() * score * horizon


@dataclass
class KickOnlyPpoCfg(PpoWithSymmetryCfg):
    pass


class KickOnlyPpo(SequencePpo):
    """Prepare each initial pose with a pose hold; train only kick actions."""

    construct_algorithm = staticmethod(PPO.construct_algorithm)

    def __init__(self, *args, **kwargs):
        PPO.__init__(self, *args, **kwargs)
        if (self.symmetry or self.rnd or self.is_multi_gpu or self.actor.is_recurrent
                or self.critic.is_recurrent or self.normalize_advantage_per_mini_batch):
            raise ValueError('Kick-only PPO requires independent feedforward policies')
        self.hold = None
        self.hold_fresh = None

    def act(self, obs):
        sampled = PPO.act(self, obs)
        position = obs['actor'][:, 6:20]
        if self.hold is None:
            self.hold = torch.zeros_like(position)
            self.hold_fresh = torch.ones(len(position), dtype=torch.bool, device=position.device)
        self.hold = torch.where(self.hold_fresh[:, None], position, self.hold)
        self.hold_fresh.zero_()
        return torch.where(self._student_mask(obs)[:, None], sampled, self.hold)

    def process_env_step(self, obs, rewards, dones, extras):
        PPO.process_env_step(self, obs, rewards, dones, extras)
        self.hold_fresh |= dones.bool().reshape(-1)


def configure(env, agent, foot):
    """Apply kick-only feedback to the existing same-foot return recipe."""
    from .kick_placement import BatchedTriggerBall

    if foot not in ('left', 'right') or env.rewards['kick_return'].func is not ReturnProgress:
        raise ValueError('Require the existing same-foot kick return recipe')
    sensors = list(env.scene.sensors)
    indices = [i for i, sensor in enumerate(sensors) if sensor.name == 'feet_ground_contact']
    if len(indices) != 1 or sensors[indices[0]].history_length != 0:
        raise ValueError('Require the original feet contact sensor')
    sensors[indices[0]] = replace(sensors[indices[0]], history_length=env.decimation)
    env.scene.sensors = tuple(sensors)
    env.rewards['kick_return'].func = DenseReturnProgress
    env.rewards['kick_landing_impact'] = RewardTermCfg(
        func=LandingImpact, weight=-.1, params=dict(kicking_foot=foot))
    env.rewards['kick_ball_terminal'] = RewardTermCfg(
        func=ball_terminal_credit, weight=1., params=dict(discount=agent.algorithm.gamma))
    env.rewards['kick_no_contact_completion'] = RewardTermCfg(func=incomplete_kick_penalty, weight=1.)
    env.terminations['kick_finished'].func = kick_finished
    env.events['kick_trigger'].func = BatchedTriggerBall
    values = asdict(agent.algorithm)
    values.pop('stand_policy')
    values.pop('stand_sha256')
    values['class_name'] = 'mjlab_microduck.wonderduck.tasks.kick_feedback:KickOnlyPpo'
    agent.algorithm = KickOnlyPpoCfg(**values)
