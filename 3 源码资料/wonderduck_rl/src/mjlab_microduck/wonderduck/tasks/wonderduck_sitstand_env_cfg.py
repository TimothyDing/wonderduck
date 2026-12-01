"""Sitting and standing recipe on the wonderduck robot."""

from copy import deepcopy
from dataclasses import fields, replace

from mjlab.managers import CurriculumTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import MicroduckSitStandRlCfg, make_microduck_sitstand_env_cfg
from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import WONDERDUCK_CONTACT_ROBOT_CFG
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from . import sitstand_terms as terms, sitstand_posture as posture
from .geometry import HEAD_BODY_NAMES
from .sitstand_commands import SitStandCommandCfg
from .motion_tracking import refinement_steps
from mjlab_microduck.tasks.mdp import randomize_bam_friction
import mjlab.tasks.velocity.mdp.rewards as velocity_rewards
import mjlab.envs.mdp.rewards as env_rewards


STANDING_HEIGHT = .111848115018488
SITTING_HEIGHT = .0603
LEG_JOINTS = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
SEATED_JOINTS = (0, 2, 3, 4, 9, 11, 12, 13)
RELEASED_JOINTS = (1, 10)
SITTING_OVERRIDES = {
    1: 0., 2: -.5585053606381855, 3: 1.2217304763960306, 4: .24434609527920614,
    10: 0., 11: .5585053606381855, 12: -1.2217304763960306, 13: -.24434609527920614,
}


def make_sitstand_config(*, play=False):
    env = deepcopy(make_microduck_sitstand_env_cfg())
    refinement = refinement_steps(play=False, default_start_iteration=6000, duration_iterations=6000)
    start = refinement['refinement_start_step'] // 24
    actuator, = deepcopy(env.scene.entities['robot'].articulation.actuators)
    parameters = require_current_calibration()
    actuator = replace(actuator, motor_name=None, model=None, json_path=str(parameters))
    robot = deepcopy(WONDERDUCK_CONTACT_ROBOT_CFG)
    robot.articulation = replace(robot.articulation, actuators=(actuator,))
    env.scene.entities = {'robot': robot}
    configure_calibration(env, parameters, 'official')
    env.scene.num_envs = env.scene.terrain.num_envs = 1 if play else 4096
    env.episode_length_s = 26.
    for group, name, amplitude in (('actor', 'base_ang_vel', .06), ('actor', 'projected_gravity', .03),
                                    ('actor', 'joint_pos', .01), ('critic', 'joint_pos', .01)):
        term = env.observations[group].terms[name]
        term.noise = replace(term.noise, n_min=-amplitude, n_max=amplitude)
    env.events['foot_friction'].params['ranges'] = (.4, 1.5)
    env.events['randomize_head_com'].params['asset_cfg'].body_names = HEAD_BODY_NAMES
    env.events['randomize_joint_friction'].func = randomize_bam_friction
    env.events['reset_base'].params['pose_range']['z'] = (.106848115018488, .116848115018488)
    env.events['set_ground_state'].func = terms.varied_standing_reset
    env.events['set_ground_state'].params = {'face_down_prob': 0.0, 'face_up_prob': 0.0, 'sitting_prob': 0.5, 'standing_prob': 0.5, 'sitting_joint_overrides': deepcopy(SITTING_OVERRIDES), 'sitting_joint_noise_std': 0.1, 'sitting_tilt_max': 0.13962634015954636, 'sitting_z_min': SITTING_HEIGHT, 'sitting_z_max': 0.0753, 'standing_z_min': 0.106848115018488, 'standing_z_max': 0.116848115018488}
    for name in ('push_robot', 'seated_tip'):
        env.events.pop(name)
    command = env.commands['twist']
    env.commands['twist'] = SitStandCommandCfg(**{f.name: getattr(command, f.name)
        for f in fields(command) if f.init and f.name != 'class_type'})
    env.commands['twist'].sit_z = .0603
    env.commands['twist'].stand_z = .111848115018488
    env.commands['head_pose'].zero_command_prob = .5
    env.rewards = {
        'body_ang_vel': RewardTermCfg(func=velocity_rewards.body_angular_velocity_penalty, weight=-0.05, params={'asset_cfg': SceneEntityCfg(name='robot', body_names=('trunk_base',))}),
        'angular_momentum': RewardTermCfg(func=velocity_rewards.angular_momentum_penalty, weight=-0.02, params={'sensor_name': 'robot/root_angmom'}),
        'dof_pos_limits': RewardTermCfg(func=env_rewards.joint_pos_limits, weight=-1.0, params={}),
        'action_rate_l2': RewardTermCfg(func=terms.measured_target_rate, weight=-0.1, params={'action_name': 'joint_pos', 'command_name': 'twist', 'leg_joint_indices': list(LEG_JOINTS)}),
        'posture_pose_legs': RewardTermCfg(func=terms.standing_pose_score, weight=4.0, params={'command_name': 'twist', 'std': 0.5, 'joint_indices': list(LEG_JOINTS), 'sit_overrides': deepcopy(SITTING_OVERRIDES), 'feet_cfg': SceneEntityCfg(name='robot', site_names=('left_foot', 'right_foot'), preserve_order=True), 'reward_function': terms.refined_seated_pose_score, 'released_joint_indices': list(RELEASED_JOINTS), 'pose_function': terms.seated_pose_selection, 'home_std': 0.2, 'home_strength': 0.5}),
        'head_pose_tracking': RewardTermCfg(func=mdp.head_pose_tracking, weight=0.75, params={'command_name': 'head_pose', 'std': 0.5}),
        'posture_pose_l1': RewardTermCfg(func=terms.seated_joint_error, weight=1.0, params={'command_name': 'twist', 'joint_indices': list(LEG_JOINTS), 'sit_overrides': deepcopy(SITTING_OVERRIDES), 'reward_function': posture.posture_pose_l1, 'released_joint_indices': list(RELEASED_JOINTS), 'base_function': terms.seated_pose_selection, 'endpoint_composite_params': {'command_name': 'twist', 'sit_overrides': {}, 'joint_indices': list(LEG_JOINTS), 'sit_z': STANDING_HEIGHT, 'stand_z': STANDING_HEIGHT, 'height_std': 0.03, 'upright_std': 0.4, 'pose_std': 0.4, 'head_std': 0.4}, 'stillness_vel_std': 0.05, 'standing_worst_joint_weight': 0.5, 'seated_worst_joint_weight': 0.5}),
        'posture_height': RewardTermCfg(func=mdp.posture_height_gaussian, weight=1.0, params={'command_name': 'twist', 'sit_z': SITTING_HEIGHT, 'stand_z': STANDING_HEIGHT, 'std': 0.04}),
        'posture_height_sharp': RewardTermCfg(func=mdp.posture_height_gaussian, weight=1.0, params={'command_name': 'twist', 'sit_z': SITTING_HEIGHT, 'stand_z': STANDING_HEIGHT, 'std': 0.015}),
        'posture_height_l1': RewardTermCfg(func=mdp.posture_height_l1, weight=6.0, params={'command_name': 'twist', 'sit_z': SITTING_HEIGHT, 'stand_z': STANDING_HEIGHT}),
        'rise_bootstrap': RewardTermCfg(func=mdp.posture_rise_bootstrap, weight=0.75, params={'command_name': 'twist', 'max_height': STANDING_HEIGHT + .01, 'max_vz': 0.08}),
        'descent_speed': RewardTermCfg(func=mdp.trunk_downward_velocity_penalty, weight=10.0, params={'max_down_vel': 0.05, 'asset_cfg': SceneEntityCfg(name='robot', body_names=('trunk_base',))}),
        'rise_speed': RewardTermCfg(func=mdp.trunk_upward_velocity_penalty, weight=0.0, params={'max_up_vel': 0.08, 'asset_cfg': SceneEntityCfg(name='robot', body_names=('trunk_base',))}),
        'gentle_motion': RewardTermCfg(func=mdp.trunk_vertical_accel_penalty, weight=0.05, params={'asset_cfg': SceneEntityCfg(name='robot', body_names=('trunk_base',))}),
        'upright_linear': RewardTermCfg(func=terms.sitting_settling_upright, weight=2.5, params={'asset_cfg': SceneEntityCfg(name='robot', body_names=('trunk_base',)), 'command_name': 'twist', 'joint_indices': list(LEG_JOINTS), 'seated_joint_indices': list(SEATED_JOINTS), 'sit_overrides': deepcopy(SITTING_OVERRIDES), 'pose_std': 0.5, 'sit_z': SITTING_HEIGHT, 'stand_z': STANDING_HEIGHT, 'height_std': 0.03, 'upright_std': 0.4, 'band_full': 0.012, 'band_zero': 0.03, 'pitch_weight_ratio': 0.02}),
        'upright_while_tall': RewardTermCfg(func=mdp.upright_while_tall, weight=1.5, params={'height_low': 0.074358576823224, 'height_high': 0.09778953819526401, 'asset_cfg': SceneEntityCfg(name='robot', body_names=('trunk_base',))}),
        'posture_stillness': RewardTermCfg(func=terms.seated_head_stillness, weight=2.0, params={'command_name': 'twist', 'sit_z': SITTING_HEIGHT, 'stand_z': STANDING_HEIGHT, 'band_full': 0.012, 'band_zero': 0.03, 'vel_std': 0.05, 'tilt_full_deg': 25.0, 'tilt_zero_deg': 60.0, 'joint_indices': list(LEG_JOINTS), 'seated_joint_indices': list(SEATED_JOINTS), 'sit_overrides': deepcopy(SITTING_OVERRIDES), 'pose_std': 0.5, 'head_std': 0.4, 'head_command_name': 'head_pose', 'angular_weight_ratio': 0.025, 'head_cfg': SceneEntityCfg(name='robot', body_names=('head_roll',)), 'asset_cfg': SceneEntityCfg(name='robot'), 'action_name': 'joint_pos', 'worst_weight': 0.5, 'reward_function': terms.terminal_stillness, 'leg_std': 0.2, 'source_function': terms.completed_stillness, 'upright_std': 0.4}),
        'posture_composite': RewardTermCfg(func=terms.settled_arrival, weight=3.0, params={'command_name': 'twist', 'sit_overrides': deepcopy(SITTING_OVERRIDES), 'joint_indices': list(LEG_JOINTS), 'sit_z': SITTING_HEIGHT, 'stand_z': STANDING_HEIGHT, 'height_std': 0.03, 'upright_std': 0.4, 'pose_std': 0.4, 'head_std': 0.4, 'reward_function': posture.posture_composite, 'released_joint_indices': list(RELEASED_JOINTS), 'base_function': terms.seated_pose_selection, 'endpoint_composite_params': {'command_name': 'twist', 'sit_overrides': {}, 'joint_indices': list(LEG_JOINTS), 'sit_z': STANDING_HEIGHT, 'stand_z': STANDING_HEIGHT, 'height_std': 0.03, 'upright_std': 0.4, 'pose_std': 0.4, 'head_std': 0.4}, 'stillness_vel_std': 0.05}),
        'joint_torque_rate_l2': RewardTermCfg(func=mdp.joint_torque_rate_l2, weight=0.0, params={}),
        'neck_strain_leaned': RewardTermCfg(func=mdp.neck_torque_when_tilted, weight=-0.5, params={'command_name': 'twist', 'tilt_start_deg': 12.0, 'tilt_full_deg': 25.0, 'torque_scale': 0.1}),
        'self_collisions': RewardTermCfg(func=velocity_rewards.self_collision_cost, weight=-1.0, params={'sensor_name': 'self_collision'}),
        'posture_sitting_inward': RewardTermCfg(func=terms.seated_inward_credit, weight=1.0, params={'command_name': 'twist', 'feet_cfg': SceneEntityCfg(name='robot', site_names=('left_foot', 'right_foot'), preserve_order=True), 'home_yaw': (0.010737865514986455, -0.010737865514986678), 'stillness_params': {'command_name': 'twist', 'sit_z': SITTING_HEIGHT, 'stand_z': STANDING_HEIGHT, 'band_full': 0.012, 'band_zero': 0.03, 'vel_std': 0.05, 'tilt_full_deg': 25.0, 'tilt_zero_deg': 60.0}}),
        'posture_yaw_motion': RewardTermCfg(func=terms.posture_yaw_motion_cost, weight=-0.5, params={'asset_cfg': SceneEntityCfg(name='robot'), 'tolerance': 0.0, 'scale': 0.5}),
        'posture_sit_start_progress': RewardTermCfg(func=terms.sitting_goal_with_unfinished_cost, weight=4.0, params={'command_name': 'twist', 'std': 0.5, 'asset_cfg': SceneEntityCfg(name='robot'), 'sit_z': SITTING_HEIGHT, 'sit_overrides': deepcopy(SITTING_OVERRIDES), 'seated_joint_indices': list(SEATED_JOINTS), 'band_full': 0.012, 'band_zero': 0.03, 'progress_joint_indices': [3, 12], 'progress_scales': [1.2217304763960306, 1.2217304763960306]}),
    }
    env.curriculum = {
        'head_pose_range': CurriculumTermCfg(func=mdp.pose_command_range_curriculum, params={'command_name': 'head_pose', 'range_stages': [{'step': 0, 'ranges': ((-0.05, 0.05), (-0.05, 0.05), (-0.07, 0.07), (-0.015, 0.015))}, {'step': 12000, 'ranges': ((-0.17, 0.17), (-0.17, 0.17), (-0.21, 0.21), (-0.047, 0.047))}, {'step': 24000, 'ranges': ((-0.39, 0.39), (-0.39, 0.39), (-0.49, 0.49), (-0.11, 0.11))}, {'step': 36000, 'ranges': ((-0.72, 0.5488242374438812), (-0.72, 0.72), (-0.91, 0.91), (-0.2, 0.2))}, {'step': 48000, 'ranges': ((-1.1, 0.5488242374438812), (-1.1, 1.0988756595172935), (-1.4, 1.4), (-0.29670597283903605, 0.29670597283903605))}]}),
        'com_range': CurriculumTermCfg(func=mdp.com_range_curriculum, params={'event_name': 'randomize_com', 'range_stages': [{'step': 0, 'range': 0.003}, {'step': 12000, 'range': 0.005}, {'step': 24000, 'range': 0.01}, {'step': 36000, 'range': 0.015}]}),
        'head_com_range': CurriculumTermCfg(func=mdp.com_range_curriculum, params={'event_name': 'randomize_head_com', 'range_stages': [{'step': 0, 'range': 0.003}, {'step': 12000, 'range': 0.005}, {'step': 24000, 'range': 0.01}]}),
        'action_rate_weight': CurriculumTermCfg(func=mdp.reward_weight, params={'reward_name': 'action_rate_l2', 'weight_stages': [{'step': 0, 'weight': -0.1}, {'step': 12000, 'weight': -0.2}, {'step': 18000, 'weight': -0.4}, {'step': 24000, 'weight': -0.6}, {'step': 30000, 'weight': -0.8}, {'step': 36000, 'weight': -1.0}]}),
        'descent_speed_weight': CurriculumTermCfg(func=mdp.reward_weight, params={'reward_name': 'descent_speed', 'weight_stages': [{'step': 0, 'weight': 10.0}, {'step': 12000, 'weight': 20.0}]}),
        'rise_speed_weight': CurriculumTermCfg(func=mdp.reward_weight, params={'reward_name': 'rise_speed', 'weight_stages': [{'step': 0, 'weight': 0.0}, {'step': 36000, 'weight': 5.0}, {'step': 60000, 'weight': 10.0}]}),
        'seated_head_jerk_prob': CurriculumTermCfg(func=mdp.event_param_curriculum, params={'event_name': 'seated_head_jerk', 'param_stages': [{'step': 0, 'params': {'prob': 0.0}}, {'step': 36000, 'params': {'prob': 0.2}}, {'step': 48000, 'params': {'prob': 0.4}}]}),
        'torque_rate_weight': CurriculumTermCfg(func=mdp.reward_weight, params={'reward_name': 'joint_torque_rate_l2', 'weight_stages': [{'step': 0, 'weight': 0.0}, {'step': 18000, 'weight': -0.0005}, {'step': 30000, 'weight': -0.001}]}),
    }
    if not play:
        # The yaw correction was added to an established sitting policy.
        env.rewards['posture_yaw_motion'].weight = 0.
        env.curriculum['posture_yaw_motion_weight'] = CurriculumTermCfg(
            func=mdp.reward_weight, params=dict(reward_name='posture_yaw_motion',
                weight_stages=[dict(step=iteration * 24, weight=weight) for iteration, weight in
                               ((0, 0.), (start, -.125), (start + 2000, -.25),
                                (start + 4000, -.375), (start + 6000, -.5))]))
    agent = deepcopy(MicroduckSitStandRlCfg)
    agent.seed = 42
    agent.max_iterations = 60000
    agent.save_interval = 250
    agent.logger = 'tensorboard'
    agent.upload_model = False
    agent.resume = False
    agent.experiment_name = 'wonderduck_sitstand'
    agent.run_name = 'sitstand'
    agent.actor.distribution_cfg = dict(
        class_name='mjlab_microduck.wonderduck.tasks.action_exploration.BoundedGaussianDistribution',
        init_std=1., std_type='scalar', min_std=.005, max_std=.05235987755982989,
        start_step=refinement['refinement_start_step'], end_step=refinement['refinement_end_step'])
    return env, agent
