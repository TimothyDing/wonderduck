"""Left-kick boundary sampling and cold-entry reset."""

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.dr import Distribution, geom_friction
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab_microduck.wonderduck.actuator.command_history import CommandHistory
from mjlab_microduck.tasks.mdp import _ball_kick_dir, reset_action_history, reset_ball_in_front_of_foot
from .kick_completion import advance_completion
from .kick_sequence import TriggerBall, elapsed_steps
from .kick_left_rewards import DirectionOrigin, ball_position_xy

COLD_PROBABILITY = .5

def boundary_ids(env, env_ids):
    """A persistent cohort shared by startup friction and every ball redraw."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    return env_ids[env_ids.remainder(4) == 3]


def friction_edges(lower, upper, shape, device):
    choice = torch.randint(3, shape, device=device)
    return torch.where(choice == 0, lower, torch.where(choice == 1, 1.0, upper))


EDGE_FRICTION = Distribution(name='kick_friction_edges', sample=friction_edges)


@requires_model_fields('geom_friction')
def boundary_friction(env, env_ids, ranges, asset_cfg, operation='abs', shared_random=True):
    """Keep continuous draws, then replace only the fixed cohort using native DR."""
    geom_friction(env, env_ids, ranges, asset_cfg, operation=operation, shared_random=shared_random)
    ids = boundary_ids(env, env_ids)
    if len(ids):
        geom_friction(env, ids, ranges, asset_cfg, operation=operation, shared_random=shared_random, distribution=EDGE_FRICTION)


def boundary_ball(env, env_ids, offset, noise_xy, ball_radius, asset_name):
    """Keep the native pose/velocity/direction contract and continuous other worlds."""
    reset_ball_in_front_of_foot(env, env_ids, offset, noise_xy, ball_radius, asset_name)
    ids = boundary_ids(env, env_ids)
    if not len(ids):
        return
    robot, ball = (env.scene['robot'], env.scene[asset_name])
    root = env.sim.data.qpos[ids][:, robot.indexing.free_joint_q_adr]
    pose = env.sim.data.qpos[ids][:, ball.indexing.free_joint_q_adr].clone()
    xy = root.new_tensor(offset) + (torch.randint(3, (len(ids), 2), device=env.device) - 1) * noise_xy
    forward = _ball_kick_dir(env)[ids]
    pose[:, 0] = root[:, 0] + forward[:, 0] * xy[:, 0] - forward[:, 1] * xy[:, 1]
    pose[:, 1] = root[:, 1] + forward[:, 1] * xy[:, 0] + forward[:, 0] * xy[:, 1]
    ball.write_root_link_pose_to_sim(pose, ids)


def refresh_kinematics(env):
    """Refresh reset geometry without a motor tick or an extra sim.forward()."""
    import mujoco_warp as mjwarp
    import warp as wp
    with wp.ScopedDevice(env.device):
        mjwarp.kinematics(env.sim.wp_model, env.sim.wp_data)


class ScopedTrigger(TriggerBall):
    """Reuse public geometry, boundary draws and the existing rejection contract."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        env._cold_ball_placed = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def place(self, env, ids, *, cold, **params):
        from .wonderduck_ball_kick_env_cfg import ball_box_clearance
        if not len(ids):
            return
        if env._cold_ball_placed[ids].any():
            raise ValueError('A kicking entry must be placed only once per reset')
        if cold:
            refresh_kinematics(env)
        pending = ids
        for _ in range(128):
            if not len(pending):
                break
            boundary_ball(env, pending, **params)
            clearance = ball_box_clearance(env.sim.data.qpos[pending][:, self.ball_q], env.sim.data.geom_xpos[pending[:, None], self.geoms], env.sim.data.geom_xmat[pending[:, None], self.geoms].reshape(len(pending), -1, 3, 3), self.centers, self.sizes, params['ball_radius'])
            pending = pending[(clearance < 0.001).any(dim=1)]
        if len(pending):
            env._kick_invalid_entry[pending] = True
            reset_ball_in_front_of_foot(env, pending, **dict(params, offset=(2.0, 0.0)))
        env._cold_ball_placed[ids] = True
        if not cold:
            env.sim.forward()

    def __call__(self, env, env_ids, **params):
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        ids = ids[(elapsed_steps(env)[ids] == 0) & ~env._cold_ball_placed[ids]]
        self.place(env, ids, cold=False, **params)


class ScopedOrigin(DirectionOrigin):

    def __call__(self, env, env_ids, asset_name='ball'):
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        selected = (elapsed_steps(env)[ids] == 0) & env._cold_ball_placed[ids] & ~env._kick_invalid_entry[ids] & ~torch.isfinite(env._kick_direction_origin_xy_w[ids]).all(-1)
        ids = ids[selected]
        env._kick_direction_origin_xy_w[ids] = ball_position_xy(env, asset_name)[ids]


def prime_completion(env, ids):
    """Match native clock advancement at the first policy call, before physics."""
    robot = env.scene['robot']
    data = robot.data
    pose = env.sim.data.qpos[ids][:, robot.indexing.free_joint_q_adr]
    gyro = env.sim.data.qvel[ids][:, robot.indexing.free_joint_v_adr[3:6]]
    gravity = quat_apply_inverse(pose[:, 3:7], data.gravity_vec_w[ids])
    joints = [i for i, name in enumerate(robot.joint_names) if not name.startswith('passive_')]
    observation = torch.cat((gyro, gravity, (data.joint_pos[ids] - data.default_joint_pos[ids])[:, joints], data.joint_vel[ids][:, joints], env.action_manager.action[ids], torch.zeros(len(ids), 13, device=env.device)), -1)
    env._kick_completion_state[ids] = advance_completion(observation, env._kick_completion_state[ids], env._kick_hip_index)


class ColdEntryEnv(ManagerBasedRlEnv):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cold_rng = torch.Generator(device=self.device).manual_seed(torch.initial_seed() ^ 78757917)
        self._kick_cold_entry = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._cold_reset_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

    def load_managers(self):
        super().load_managers()
        delay = self.observation_manager._group_obs_term_delay_buffer['actor']['joint_vel']
        if delay.min_lag != 1 or delay.max_lag != 1 or delay.is_initialized:
            raise ValueError('Require the original uninitialized one-frame encoder delay')
        delay._buffer = CommandHistory(delay._buffer.max_length, self.num_envs, self.device)

    def _reset_idx(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        super()._reset_idx(ids)
        self._cold_ball_placed[ids] = False
        cold = torch.rand(len(ids), device=self.device, generator=self._cold_rng) < COLD_PROBABILITY
        self._kick_cold_entry[ids] = cold
        self._cold_reset_count[ids] += 1
        self.initialize_cold(ids[cold])

    def initialize_cold(self, ids):
        """Only called after native manager resets, before the canonical reset forward."""
        if not len(ids):
            return
        if self.episode_length_buf[ids].any() or self.action_manager.action[ids].any():
            raise ValueError('Cold initialization requires a completed native reset')
        self._kick_trigger_step[ids] = 0
        trigger = self.event_manager.get_term_cfg('kick_trigger')
        trigger.func.place(self, ids, cold=True, **trigger.params)
        origin = self.event_manager.get_term_cfg('kick_direction_origin')
        origin.func(self, ids, **origin.params)
        reset_action_history(self, ids)
        history = self.observation_manager._group_obs_term_delay_buffer['actor']['joint_vel']._buffer
        pointer = history._pointer
        history.initialize_rows(torch.zeros(self.num_envs, 14, device=self.device), ids)
        history._pointer = pointer
        prime_completion(self, ids)

def configure_left_entry(env):
    env.events['foot_friction'].func = boundary_friction
    env.events['kick_trigger'].func = ScopedTrigger
    env.events['kick_direction_origin'].func = ScopedOrigin
