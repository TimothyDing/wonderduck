"""Stand preparation, completed kick motion, and Stand recovery in one rollout."""

from dataclasses import asdict
import logging

import torch
from mjlab.managers import EventTermCfg, ObservationTermCfg, TerminationTermCfg, RewardTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import quat_apply_inverse

from .kick_completion import (
    CONTACT_DEADLINE_S, HOME_DEADLINE_S, MAX_CONTROL_STEPS, STATE_WIDTH,
    advance_completion, phase_value,
)

RECOVERY_STEPS = 100
PHASE_SCALE = .01


def strike_mask(phase):
    return (phase > 0.) & (phase <= PHASE_SCALE)


def elapsed_steps(env):
    return env.episode_length_buf - env._kick_trigger_step


def phase_observation(env):
    result = torch.zeros(env.num_envs, 3, device=env.device)
    elapsed = elapsed_steps(env)
    result[:, 0] = torch.where(elapsed >= env._kick_complete_step, -.01, phase_value(elapsed))
    result[env._kick_invalid_entry, 0] = .02
    return result


class SequenceReset(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        env._kick_trigger_step = torch.full((env.num_envs,), 50, device=env.device, dtype=torch.long)
        env._kick_window_speed = torch.zeros(env.num_envs, device=env.device)
        env._kick_completion_state = torch.zeros(env.num_envs, STATE_WIDTH, device=env.device)
        env._kick_complete_step = torch.full((env.num_envs,), 100000, device=env.device, dtype=torch.long)
        env._kick_invalid_entry = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        env._kick_contact_time = torch.full((env.num_envs,), -1., device=env.device)
        env._kick_home_time = torch.full((env.num_envs,), -1., device=env.device)
        env._kick_completion_update = -1
        names = [name for name in env.scene['robot'].joint_names if not name.startswith('passive_')]
        env._kick_hip_index = 6 + names.index(cfg.params['kicking_foot'] + '_hip_pitch')

    def __call__(self, env, env_ids, kicking_foot, **ball_params):
        from mjlab_microduck.tasks.mdp import reset_ball_in_front_of_foot
        env._kick_trigger_step[env_ids] = torch.randint(25, 76, (len(env_ids),), device=env.device)
        env._kick_window_speed[env_ids] = 0.
        env._kick_completion_state[env_ids] = 0.
        env._kick_complete_step[env_ids] = 100000
        env._kick_invalid_entry[env_ids] = False
        env._kick_contact_time[env_ids] = -1.
        env._kick_home_time[env_ids] = -1.
        # Stand cannot accidentally score before the trigger. Only the ball is
        # moved; robot, actuator queues and previous actions remain continuous.
        reset_ball_in_front_of_foot(env, env_ids, **dict(ball_params, offset=(2., 0.)))


class TriggerBall(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        model = env.sim.mj_model
        robot, ball = env.scene['robot'], env.scene['ball']
        self.ball_q = ball.indexing.free_joint_q_adr[:3]
        ball_geom = int(ball.indexing.geom_ids[0])
        self.geoms = [int(i) for i in robot.indexing.geom_ids
                      if ((model.geom_contype[i] & model.geom_conaffinity[ball_geom])
                          or (model.geom_conaffinity[i] & model.geom_contype[ball_geom]))]
        self.centers = torch.tensor(model.geom_aabb[self.geoms, :3], device=env.device, dtype=torch.float32)
        self.sizes = torch.tensor(model.geom_aabb[self.geoms, 3:], device=env.device, dtype=torch.float32)

    def __call__(self, env, env_ids, **params):
        from .wonderduck_ball_kick_env_cfg import ball_box_clearance
        from mjlab_microduck.tasks.mdp import reset_ball_in_front_of_foot
        pending = (elapsed_steps(env) == 0).nonzero(as_tuple=False).flatten()
        if pending.numel() == 0:
            return
        for _ in range(128):
            if pending.numel() == 0:
                # Step events run after the normal forward pass. Refresh ball
                # kinematics before the critic observes its triggered position.
                env.sim.forward()
                return
            reset_ball_in_front_of_foot(env, pending, **params)
            clearance = ball_box_clearance(env.sim.data.qpos[pending][:, self.ball_q],
                env.sim.data.geom_xpos[pending[:, None], self.geoms],
                env.sim.data.geom_xmat[pending[:, None], self.geoms].reshape(len(pending), -1, 3, 3),
                self.centers, self.sizes, params['ball_radius'])
            pending = pending[(clearance < .001).any(dim=1)]
        if pending.numel():
            # A pre-run pose may block the whole allowed ball region. Reject
            # that episode explicitly, without aborting every parallel learner
            # or letting an intersecting ball create an artificial kick reward.
            logging.getLogger(__name__).warning(
                'Rejecting %d Stand-to-kick entries after 128 ball draws; envs=%s',
                pending.numel(), pending[:8].tolist())
            env._kick_invalid_entry[pending] = True
            reset_ball_in_front_of_foot(env, pending, **dict(params, offset=(2., 0.)))
        env.sim.forward()


def invalid_entry(env):
    """Step events follow termination checks; terminate on the next physics step."""
    return env._kick_invalid_entry


def window_speed(env, asset_name='ball', max_speed=1.):
    """Credit only speed produced during the strike; Stand cannot add kick credit."""
    from mjlab_microduck.tasks.mdp import _ball_kick_dir
    elapsed = elapsed_steps(env)
    forward = (env.scene[asset_name].data.root_link_lin_vel_w[:, :2] * _ball_kick_dir(env)).sum(1)
    # Post-action rewards include the last action before the completed handoff.
    active = (elapsed > 0) & (elapsed <= env._kick_complete_step) & ~env._kick_invalid_entry
    env._kick_window_speed = torch.where(active, torch.maximum(env._kick_window_speed, forward),
                                         env._kick_window_speed)
    return env._kick_window_speed.clamp(0., max_speed)


def window_overshoot(env, asset_name='ball', target_speed=1., max_penalty=5.):
    return (env._kick_window_speed - target_speed).clamp(0., max_penalty)


def sequence_finished(env):
    # Terminations run before step events. Settle the current observation and
    # its four contact substeps before deciding a deadline has failed.
    update_completion(env, None)
    elapsed = elapsed_steps(env)
    return (timing_failure(env)
            | (elapsed >= MAX_CONTROL_STEPS) & (env._kick_complete_step > MAX_CONTROL_STEPS)
            | (elapsed >= env._kick_complete_step + RECOVERY_STEPS))


def completion_credit(env):
    elapsed = elapsed_steps(env)
    contact, home = env._kick_contact_time, env._kick_home_time
    timely = ((contact >= 0.) & (contact <= CONTACT_DEADLINE_S + 1.e-7)
              & (home >= contact) & (home - contact <= HOME_DEADLINE_S + 1.e-7))
    complete = (elapsed == env._kick_complete_step) & timely
    failed = timing_failure(env) | ((elapsed >= MAX_CONTROL_STEPS) & (env._kick_complete_step > MAX_CONTROL_STEPS))
    return (complete.float() - failed.float()) * (2. / env.step_dt)


def timing_failure(env):
    time = elapsed_steps(env) * env.step_dt
    contact, home = env._kick_contact_time, env._kick_home_time
    missed = (time >= CONTACT_DEADLINE_S - 1.e-7) & ((contact < 0.) | (contact > CONTACT_DEADLINE_S + 1.e-7))
    late_home = ((contact >= 0.) & (time >= contact + HOME_DEADLINE_S - 1.e-7)
                 & ((home < contact) | (home > contact + HOME_DEADLINE_S + 1.e-7)))
    return missed | late_home


def update_completion(env, env_ids):
    if env._kick_completion_update == env.common_step_counter:
        return  # The current boundary was already settled by termination checks.
    env._kick_completion_update = env.common_step_counter
    robot = env.scene['robot']
    # Terminations precede forward(): xquat/cvel still describe the preceding
    # substep. Free-joint qpos/qvel are current; angular qvel is already body-frame.
    data = robot.data
    quat = data.data.qpos[:, data.indexing.free_joint_q_adr[3:7]]
    gyro = data.data.qvel[:, data.indexing.free_joint_v_adr[3:6]]
    gravity = quat_apply_inverse(quat, data.gravity_vec_w)
    indices = [i for i, name in enumerate(robot.joint_names) if not name.startswith('passive_')]
    observation = torch.cat((gyro, gravity,
        (robot.data.joint_pos - robot.data.default_joint_pos)[:, indices],
        robot.data.joint_vel[:, indices], env.action_manager.action,
        torch.zeros(env.num_envs, 13, device=env.device)), dim=1)
    elapsed = elapsed_steps(env)
    active = (elapsed >= 0) & (elapsed < env._kick_complete_step) & ~env._kick_invalid_entry
    history = env.scene['kick_ball_contact'].data.force_history
    hit = (history.norm(dim=-1) > 1.e-7).any(dim=1)
    oldest = torch.where(hit, torch.arange(history.shape[2], device=env.device), -1).amax(1)
    time = elapsed * env.step_dt
    first = active & (elapsed > 0) & (env._kick_contact_time < 0.) & (oldest >= 0)
    env._kick_contact_time = torch.where(first, time - oldest * env.physics_dt, env._kick_contact_time)
    state = advance_completion(observation, env._kick_completion_state, env._kick_hip_index)
    env._kick_completion_state = torch.where(active[:, None], state, env._kick_completion_state)
    newly_done = active & (state[:, 4] > .5) & (env._kick_complete_step == 100000)
    env._kick_home_time = torch.where(newly_done, time, env._kick_home_time)
    # This observation is the handoff boundary: Stand selects the next action
    # immediately, including an inclusive completion at elapsed == 100.
    env._kick_complete_step = torch.where(newly_done, elapsed, env._kick_complete_step)


def configure_sequence(env, agent, stand_policy, kicking_foot):
    from .kick_sequence_ppo import SequencePpoCfg, STAND_SHA256
    if abs(env.sim.mujoco.timestep * env.decimation - .02) > 1.e-9:
        raise ValueError('Kick sequence requires a 50Hz policy')
    for group in ('actor', 'critic'):
        env.observations[group].terms['command'] = ObservationTermCfg(func=phase_observation)
    ball_params = dict(env.events['reset_ball'].params)
    env.events['reset_ball'] = EventTermCfg(func=SequenceReset, mode='reset',
        params=dict(ball_params, kicking_foot=kicking_foot))
    env.events['kick_trigger'] = EventTermCfg(func=TriggerBall, mode='step', params=ball_params)
    env.events['kick_completion'] = EventTermCfg(func=update_completion, mode='step')
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    from mjlab_microduck.wonderduck.robot.wonderduck_contact import foot_collision_geom_names
    # Contact history retains every5ms substep, including a touch that ends
    # before the20ms control boundary. It is never exposed to the blind actor.
    env.scene.sensors += (ContactSensorCfg(name='kick_ball_contact',
        primary=ContactMatch(mode='geom', pattern=tuple('^'+name+'$' for name in foot_collision_geom_names(kicking_foot)), entity='robot'),
        secondary=ContactMatch(mode='body', pattern='ball', entity='ball'),
        fields=('force',), reduce='netforce', num_slots=1, history_length=env.decimation),)
    env.rewards['kick_completion'] = RewardTermCfg(func=completion_credit, weight=1.)
    env.rewards['ball_forward_velocity'].func = window_speed
    env.rewards['ball_speed_overshoot'].func = window_overshoot
    env.episode_length_s = 5.6  # Stand pre-run + at most2s of Kick + Stand recovery.
    env.terminations['kick_finished'] = TerminationTermCfg(func=sequence_finished, time_out=False)
    env.terminations['invalid_kick_entry'] = TerminationTermCfg(func=invalid_entry, time_out=False)
    values = asdict(agent.algorithm)
    values.update(class_name='mjlab_microduck.wonderduck.tasks.kick_sequence_ppo:SequencePpo',
                  stand_policy=str(stand_policy), stand_sha256=STAND_SHA256)
    agent.algorithm = SequencePpoCfg(**values)
