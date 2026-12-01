"""Walking, falling and recovery with the selected two-teacher recipe."""

from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
import math
from pathlib import Path

import tyro
from mjlab.managers import RewardTermCfg, SceneEntityCfg
from mjlab_microduck.tasks.microduck_velstand_env_cfg import (
    MicroduckVelStandRlCfg,
    SIT_JOINT_OVERRIDES,
    make_microduck_velstand_env_cfg,
)
from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (
    FULL_CONTACT_ROBOT_CFG,
    WONDERDUCK_HOME_BASE_HEIGHT,
)
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from . import velstand_terms as terms
from .geometry import HEAD_BODY_NAMES, adapt_robot_geometry
from mjlab_microduck.tasks.mdp import randomize_bam_friction
from .velocity.tracking import SpeedStraightYawBiasCost


TEACHERS = Path(__file__).resolve().parents[1] / 'teachers'
WALKING_SHA256 = '017254d6933cce73ca363b6e01cae3775e011f81fe5fed288b1314559f2cf43c'
STANDING_SHA256 = 'f33cb8b6389a7c19b513ae54735ffe295a956658994dd2bfe570ee17ebb29d8f'
HEAD_COMMAND_RANGE = ((-1.1, 1.1), (-1.1, 1.1), (-1.4, 1.4), (-.31, .31))


@dataclass
class ExpertAlgorithmCfg(type(MicroduckVelStandRlCfg.algorithm)):
    """Keep the teacher dictionary in the native CLI's configuration."""

    bc_cfg: tyro.conf.Suppress[dict | None] = field(default_factory=dict)
    class_name: str = 'mjlab_microduck.wonderduck.tasks.velstand_distill.PpoWithExpertBc'


def make_velstand_config(*, play=False):
    env = deepcopy(make_microduck_velstand_env_cfg())
    adapt_robot_geometry(env, FULL_CONTACT_ROBOT_CFG)
    env.scene.sensors = tuple(
        replace(sensor, primary=replace(sensor.primary, pattern=f"^({'|'.join(HEAD_BODY_NAMES)})$"))
        if sensor.name == 'head_ground_contact' else sensor for sensor in env.scene.sensors)
    delta = WONDERDUCK_HOME_BASE_HEIGHT - .115
    env.terminations['fallen_too_long'].params['gate_z_below'] += delta
    reset = env.events['random_prone_init']
    reset.func = terms.maybe_set_random_prone_orientation
    crouch = {
        f'{side}_{joint}': angle for side in ('left', 'right')
        for joint, angle in (
            ('hip_roll', env.scene.entities['robot'].init_state.joint_pos[f'{side}_hip_roll']),
            ('hip_pitch', .25 if side == 'left' else -.25),
            ('knee', 1.35 if side == 'left' else -1.35),
            ('ankle', 1.1 if side == 'left' else -1.1),
        )
    }
    spec = env.scene.entities['robot'].spec_fn()
    for name, value in crouch.items():
        lower, upper = spec.joint(name).range
        crouch[name] = min(max(value, lower + .03), upper - .03)
    reset.params.update(
        prone_z_min=.11, prone_z_max=.15, crouch_joint_pose=crouch,
        crouch_z_stand=WONDERDUCK_HOME_BASE_HEIGHT + .006, crouch_z_deep=.083,
        joint_random_prob=.5, joint_range_frac=.9, so3_prob=.25, sit_prob=.05,
        sit_params=dict(sitting_joint_overrides=deepcopy(SIT_JOINT_OVERRIDES),
                        sitting_joint_noise_std=.15, sitting_tilt_max=math.radians(20.),
                        sitting_z_min=.06, sitting_z_max=.09))

    rough = make_microduck_velstand_env_cfg(rough=True)
    env.scene.terrain = deepcopy(rough.scene.terrain)
    env.scene.spec_fn = rough.scene.spec_fn
    env.sim = deepcopy(rough.sim)
    env.curriculum['terrain_levels'] = deepcopy(rough.curriculum['terrain_levels'])
    env.rewards = deepcopy(rough.rewards)
    env.sim.contact_sensor_maxmatch = 128

    parameters = require_current_calibration()
    actuator, = deepcopy(rough.scene.entities['robot'].articulation.actuators)
    actuator = replace(actuator, motor_name=None, model=None, json_path=str(parameters))
    robot = env.scene.entities['robot']
    robot.articulation = replace(robot.articulation, actuators=(actuator,))
    configure_calibration(env, parameters, 'official')
    env.events['foot_friction'].params['ranges'] = (.4, 1.5)
    env.events['randomize_joint_friction'].func = randomize_bam_friction
    for name, amplitude in (('base_ang_vel', .06), ('projected_gravity', .03), ('joint_pos', .01)):
        term = env.observations['actor'].terms[name]
        term.noise = replace(term.noise, n_min=-amplitude, n_max=amplitude)
    critic_position = env.observations['critic'].terms['joint_pos']
    critic_position.noise = replace(critic_position.noise, n_min=-.01, n_max=.01)

    head = env.commands['head_pose']
    head.resampling_time_range = (2., 5.)
    head.zero_command_prob = .25
    head.ranges = HEAD_COMMAND_RANGE
    env.curriculum['head_pose_range'].params['range_stages'] = [dict(step=0, ranges=HEAD_COMMAND_RANGE)]
    terms.configure_head_coverage(env)
    twist = env.commands['twist']
    env.commands['twist'] = terms.HardwareVelocityCommandCfg(
        **{item.name: deepcopy(getattr(twist, item.name)) for item in fields(twist) if item.init},
        rel_longitudinal_envs=0., rel_lateral_envs=.2, lateral_min_fraction=.05, transition_time=0.)

    env.scene.sensors = tuple(
        replace(sensor, fields=('found', 'force')) if sensor.name == 'head_ground_contact' else sensor
        for sensor in env.scene.sensors)
    env.rewards['head_pose_tracking'].func = terms.AttainableHeadTracking
    env.rewards['head_pose_bias'].func = terms.AttainableHeadBias
    env.rewards['free_head_return'] = RewardTermCfg(
        func=terms.FreeHeadReturn, weight=-1., params=dict(
            command_name='head_pose', sensor_name='head_ground_contact', smooth_rad=.12,
            gate_tilt_full_deg=35., gate_tilt_zero_deg=80., settled_rad=math.radians(6.),
            settled_s=.5, asset_cfg=SceneEntityCfg('robot')))
    terms.configure_stop_guidance(env)
    env.rewards['straight_yaw_bias'] = RewardTermCfg(
        func=SpeedStraightYawBiasCost, weight=-1., params=dict(
            asset_cfg=SceneEntityCfg('robot'), command_name='twist',
            time_constant=.5, scale=.06, tolerance=.02))
    env.rewards['walking_lateral_error'] = RewardTermCfg(
        func=terms.SustainedLateralVelocityCost, weight=-.5, params=dict(
            asset_cfg=SceneEntityCfg('robot'), command_name='twist', time_constant=.5, scale=.1,
            gate_tilt_full_deg=20., gate_tilt_zero_deg=40.))

    env.scene.num_envs = env.scene.terrain.num_envs = 1 if play else 3500
    env.seed = 42
    agent = deepcopy(MicroduckVelStandRlCfg)
    agent.algorithm = ExpertAlgorithmCfg(**{
        item.name: getattr(agent.algorithm, item.name) for item in fields(agent.algorithm)})
    agent.algorithm.class_name = 'mjlab_microduck.wonderduck.tasks.velstand_distill.PpoWithExpertBc'
    bc = agent.algorithm.bc_cfg
    bc.update(
        wandb_run_path=None, checkpoint_name=None, checkpoint_path=str(TEACHERS / 'standing.onnx'),
        anchor_wandb_run_path=None, anchor_checkpoint_name=None,
        anchor_checkpoint_path=str(TEACHERS / 'walking.onnx'),
        checkpoint_sha256=STANDING_SHA256, anchor_checkpoint_sha256=WALKING_SHA256,
        anchor_max_ang_vel=None, catch_to_expert=False, ang_vel_slice=(0, 3),
        catch_recent_fall_s=None, recent_fall_tilt_deg=40.,
        expert_mask_cols=(), anchor_yaw_remap=None,
        require_joint_contract=True, initialize_from_velocity=True)
    bc.pop('hf_checkpoint', None)
    bc.pop('anchor_hf_checkpoint', None)
    agent.seed = 42
    agent.max_iterations = 60000
    agent.save_interval = 250
    agent.logger = 'tensorboard'
    agent.upload_model = False
    agent.resume = False
    agent.load_run = agent.load_checkpoint = ''
    agent.warm_start = None
    agent.warm_start_keep_curriculum = False
    agent.warm_start_reset_std = False
    agent.experiment_name = 'wonderduck_velstand'
    agent.run_name = 'velstand'
    return env, agent
