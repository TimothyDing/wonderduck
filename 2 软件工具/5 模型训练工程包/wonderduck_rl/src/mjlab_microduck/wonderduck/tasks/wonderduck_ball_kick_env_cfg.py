"""Independent left/right policies with the official ball objective and shared robot."""

from copy import deepcopy
from dataclasses import fields, replace
import math

import torch
from mjlab.envs.mdp import reset_joints_by_offset
from mjlab.managers.manager_base import ManagerTermBase

from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.actuator.reset_memory import ResetIsolatedFittedActuatorCfg
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (
    WONDERDUCK_CONTACT_ROBOT_CFG, WONDERDUCK_HOME_BASE_HEIGHT,
)
from mjlab_microduck.wonderduck.robot.wonderduck_contact import foot_collision_geom_names
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from .geometry import HEAD_BODY_NAMES
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import (
    make_microduck_ball_kick_env_cfg, MicroduckBallKickRlCfg,
)
from mjlab_microduck.tasks.mdp import height_l1_penalty, pose_l1_penalty


def reset_kick_entry_joints(env, env_ids, position_range, velocity_range, asset_cfg,
                            wide_position_range, wide_probability):
    """Mix the original starts with wider random leg offsets from public HOME."""
    if (not 0. <= wide_probability <= 1. or len(wide_position_range) != 2
            or not all(math.isfinite(x) for x in wide_position_range)
            or wide_position_range[0] >= wide_position_range[1]):
        raise ValueError('Invalid random kicking entry distribution')
    reset_joints_by_offset(env, env_ids, position_range, velocity_range, asset_cfg)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    robot = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    indices = torch.arange(len(robot.joint_names), device=env.device)[joint_ids]
    leg_ids = indices[torch.tensor([
        robot.joint_names[int(i)].startswith(('left_', 'right_')) for i in indices
    ], device=env.device)]
    if len(leg_ids) != 10:
        raise ValueError('Kicking entry requires all ten leg joints')
    selected = torch.rand(len(env_ids), device=env.device) < wide_probability
    if not hasattr(env, '_kick_wide_entry'):
        env._kick_wide_entry = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env._kick_wide_entry[env_ids] = selected
    ids = env_ids[selected]
    if not len(ids):
        return
    home = robot.data.default_joint_pos[ids][:, leg_ids]
    bounds = robot.data.soft_joint_pos_limits[ids][:, leg_ids]
    low = torch.maximum(home + wide_position_range[0], bounds[..., 0])
    high = torch.minimum(home + wide_position_range[1], bounds[..., 1])
    if torch.any(low >= high):
        raise ValueError('Random kicking entry has no valid joint range')
    positions = low + torch.rand_like(home) * (high - low)
    velocities = robot.data.default_joint_vel[ids][:, leg_ids]
    robot.write_joint_state_to_sim(positions, velocities, joint_ids=leg_ids, env_ids=ids)


def ball_box_clearance(ball, positions, rotations, centers, half_sizes, radius):
    """Conservative clearance from a sphere to geometry-local enclosing boxes."""
    local = torch.einsum('...ji,...j->...i', rotations, ball[..., None, :] - positions)
    delta = (local - centers).abs() - half_sizes
    return torch.linalg.vector_norm(delta.clamp_min(0.), dim=-1) - radius


class CollisionFreeKickBallReset(ManagerTermBase):
    """Keep the ball distribution; resample only intersecting random leg poses."""

    def __init__(self, cfg, env):
        super().__init__(env)
        model = env.sim.mj_model
        robot, ball = env.scene['robot'], env.scene[cfg.params['asset_name']]
        self.ball_q = ball.indexing.free_joint_q_adr[:3]
        ball_geom = int(ball.indexing.geom_ids[0])
        self.geoms = [int(i) for i in robot.indexing.geom_ids
                      if ((model.geom_contype[i] & model.geom_conaffinity[ball_geom])
                          or (model.geom_conaffinity[i] & model.geom_contype[ball_geom]))]
        self.centers = torch.tensor(model.geom_aabb[self.geoms, :3], device=env.device, dtype=torch.float32)
        self.half_sizes = torch.tensor(model.geom_aabb[self.geoms, 3:], device=env.device, dtype=torch.float32)
        self.legs = [i for i, name in enumerate(robot.joint_names) if name.startswith(('left_', 'right_'))]

    def __call__(self, env, env_ids, offset, noise_xy, ball_radius, asset_name):
        import mujoco_warp as mjwarp
        import warp as wp
        from mjlab_microduck.tasks.mdp import reset_ball_in_front_of_foot

        reset_ball_in_front_of_foot(env, env_ids, offset, noise_xy, ball_radius, asset_name)
        if env_ids is None or len(env_ids) == 0:
            return
        pending = env_ids.clone()
        robot = env.scene['robot']
        params = env.cfg.events['reset_robot_joints'].params
        for attempt in range(128):
            with wp.ScopedDevice(env.device):
                mjwarp.kinematics(env.sim.wp_model, env.sim.wp_data)
            clearance = ball_box_clearance(
                env.sim.data.qpos[pending][:, self.ball_q],
                env.sim.data.geom_xpos[pending[:, None], self.geoms],
                env.sim.data.geom_xmat[pending[:, None], self.geoms].reshape(len(pending), -1, 3, 3),
                self.centers, self.half_sizes, ball_radius)
            pending = pending[(clearance < .001).any(dim=1)]
            if len(pending) == 0:
                return
            home = robot.data.default_joint_pos[pending][:, self.legs]
            wide = env._kick_wide_entry[pending, None]
            low = torch.where(wide, params['wide_position_range'][0], params['position_range'][0])
            high = torch.where(wide, params['wide_position_range'][1], params['position_range'][1])
            bounds = robot.data.soft_joint_pos_limits[pending][:, self.legs]
            low = torch.maximum(home + low, bounds[..., 0])
            high = torch.minimum(home + high, bounds[..., 1])
            robot.write_joint_state_to_sim(low + torch.rand_like(home) * (high - low),
                robot.data.default_joint_vel[pending][:, self.legs], joint_ids=self.legs, env_ids=pending)
        raise RuntimeError('No collision-free random kicking entry after 128 draws')


def head_home_feedback(env, std, joint_indices, target_overrides=None):
    """Track actual head pose and keep head targets informative beyond stops."""
    if target_overrides is not None or std <= 0.:
        raise ValueError('Kicking head feedback requires the fixed HOME goal and a positive scale')
    pose_cost = pose_l1_penalty(env, joint_indices=joint_indices)
    action = env.action_manager.get_term('joint_pos')
    target_offset = action.raw_action * action.scale
    target_cost = -target_offset[:, joint_indices].abs().mean(dim=-1)
    return 1. + (pose_cost + target_cost) / std


def standing_height_feedback(env, std, target_height, asset_cfg):
    """Keep height feedback informative after the trunk sinks far below HOME."""
    if std <= 0.:
        raise ValueError('Kicking height feedback requires a positive scale')
    return 1. + height_l1_penalty(env, target_height, asset_cfg) / std


def build_config(foot, *, parameters=None, num_envs=4096, play=False, stand_policy=None):
    """Keep official ball goals and adapt calibrated mechanics, sensors and head HOME."""
    if foot not in ('left', 'right'):
        raise ValueError('The kicking foot must be left or right')
    if type(num_envs) is not int or num_envs < 1:
        raise ValueError('The kicking environment count must be positive')
    parameters = require_current_calibration(parameters)
    env = deepcopy(make_microduck_ball_kick_env_cfg(play=play, kick_foot=foot))
    official_robot = env.scene.entities['robot']
    actuator, = deepcopy(official_robot.articulation.actuators)
    actuator = replace(actuator, motor_name=None, model=None, json_path=str(parameters))
    robot = deepcopy(WONDERDUCK_CONTACT_ROBOT_CFG)
    robot.articulation = replace(robot.articulation, actuators=(actuator,))
    env.scene.entities = dict(robot=robot, ball=env.scene.entities['ball'])
    configure_calibration(env, parameters, 'official', backlash_total_deg=0.)
    calibrated, = robot.articulation.actuators
    isolated = ResetIsolatedFittedActuatorCfg(**{
        field.name: getattr(calibrated, field.name) for field in fields(calibrated) if field.init})
    robot.articulation = replace(robot.articulation, actuators=(isolated,))
    env.scene.num_envs = env.scene.terrain.num_envs = num_envs
    env.events['randomize_head_com'].params['asset_cfg'].body_names = HEAD_BODY_NAMES
    env.events['foot_friction'].params['ranges'] = (.4, 1.5)
    from mjlab_microduck.tasks.mdp import randomize_bam_friction
    env.events['randomize_joint_friction'].func = randomize_bam_friction
    env.commands['twist'].rel_forward_envs = 0.
    env.events['foot_friction'].params['asset_cfg'].geom_names = tuple(
        name for side in ('left', 'right') for name in foot_collision_geom_names(side))
    sensors = {sensor.name: sensor for sensor in env.scene.sensors}
    sensors['feet_ground_contact'].primary.mode = 'subtree'
    sensors['feet_ground_contact'].primary.pattern = ('^left_ankle$', '^right_ankle$')
    sensors['support_foot_ground_contact'].primary.mode = 'subtree'
    support = 'right' if foot == 'left' else 'left'
    sensors['support_foot_ground_contact'].primary.pattern = f'^{support}_ankle$'
    env.events['reset_base'].params['pose_range']['z'] = (
        WONDERDUCK_HOME_BASE_HEIGHT - .005, WONDERDUCK_HOME_BASE_HEIGHT + .005)
    ground_reset = env.events['set_ground_state'].params
    ground_reset.update(standing_z_min=WONDERDUCK_HOME_BASE_HEIGHT - .005,
                        standing_z_max=WONDERDUCK_HOME_BASE_HEIGHT + .005)
    env.events['reset_robot_joints'].func = reset_kick_entry_joints
    env.events['reset_robot_joints'].params.update(
        wide_position_range=(-math.radians(10), math.radians(10)), wide_probability=.5)
    env.events['reset_ball'].func = CollisionFreeKickBallReset
    env.rewards['height_stand'].params['target_height'] = WONDERDUCK_HOME_BASE_HEIGHT
    env.rewards['height_stand'].func = standing_height_feedback
    env.rewards['pose_stand_neck'].func = head_home_feedback
    for name, amplitude in dict(base_ang_vel=.06, projected_gravity=.03,
                                joint_pos=.01, joint_vel=.25).items():
        term = env.observations['actor'].terms[name]
        term.noise = replace(term.noise, n_min=-amplitude, n_max=amplitude)
    term = env.observations['critic'].terms['joint_pos']
    term.noise = replace(term.noise, n_min=-.01, n_max=.01)
    agent = deepcopy(MicroduckBallKickRlCfg)
    agent.resume = False
    agent.load_run = agent.load_checkpoint = ''
    agent.warm_start = None
    agent.warm_start_keep_curriculum = False
    agent.warm_start_reset_std = False
    agent.experiment_name = 'wonderduck_ball_kick_' + foot
    agent.run_name = 'ball_kick_' + foot
    agent.logger = 'tensorboard'
    agent.upload_model = False
    from pathlib import Path
    from .kick_sequence import configure_sequence
    if stand_policy is None:
        stand_policy = Path(__file__).resolve().parents[1] / 'teachers/kick_standing.onnx'
    configure_sequence(env, agent, stand_policy, foot)
    from .kick_direction import DirectedWindowSpeed, MAX_DIRECTION_ERROR_DEG

    speed = env.rewards['ball_forward_velocity']
    speed.func = DirectedWindowSpeed
    speed.params['max_direction_error_deg'] = MAX_DIRECTION_ERROR_DEG
    if foot == 'left':
        from .kick_left_rewards import configure_left_rewards
        from .kick_left_entry import configure_left_entry

        configure_left_rewards(env, play=play)
        configure_left_entry(env)
    from .kick_return import configure as configure_return

    configure_return(env, play=play)
    if foot == 'right':
        from .kick_feedback import configure as configure_feedback

        configure_feedback(env, agent, foot)
    return env, agent
