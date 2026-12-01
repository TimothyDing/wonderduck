"""Reward and curriculum terms of the selected walking recipe."""
from mjlab.managers import CurriculumTermCfg, MetricsTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab_microduck.tasks.mdp import reward_weight
from ..motion_tracking import refinement_steps
from . import clearance, common, tracking


def configure_rewards(cfg, *, play=False):
    refinement = refinement_steps(play=play, default_start_iteration=6000, duration_iterations=6000)
    start = 6000 if play else refinement['refinement_start_step'] // 24
    cfg.rewards['track_angular_velocity'] = RewardTermCfg(
        func=tracking.MovingAngularTrackingReward, weight=2.0, params={'asset_cfg': SceneEntityCfg(name='robot'), 'command_name': 'twist', 'time_constant': 0.3, 'std': 0.7071067811865476, 'moving_threshold': 0.05})
    cfg.rewards['body_ang_vel'] = RewardTermCfg(
        func=clearance.lateral_body_damping, weight=-0.05, params={'asset_cfg': SceneEntityCfg(name='robot', body_names=['trunk_base']), 'command_name': 'twist', 'lateral_gain': 2.0})
    cfg.rewards['action_rate_l2'] = RewardTermCfg(
        func=clearance.MotionTargetMarginCost, weight=-0.1, params={'maximum_step_rad': 0.3490658503988659, 'scale_rad': 0.17453292519943295, 'command_name': 'twist', 'stop_hold_s': 0.4, 'onset_window_s': 0.2, 'onset_excess_multiplier': 5.0, 'release_window_s': 0.5, 'release_excess_multiplier': 5.0, 'training_step_rad': 0.2617993877991494, 'moving_target_excess_multiplier': 3.0})
    cfg.rewards['air_time'] = RewardTermCfg(
        func=tracking.lateral_air_time_reward, weight=3.0, params={'sensor_name': 'feet_ground_contact', 'threshold_min': 0.125, 'threshold_max': 0.3, 'command_name': 'twist', 'command_threshold': 0.01, 'lateral_low': 0.1, 'lateral_high': 0.3, 'turn_threshold': 0.05, 'fade_start_step': 12000, 'fade_end_step': 36000})
    cfg.rewards['foot_clearance'] = RewardTermCfg(
        func=clearance.SafeFootMotionCost, weight=-2.0, params={'target_height': 0.02, 'command_name': 'twist', 'command_threshold': 0.01, 'asset_cfg': SceneEntityCfg(name='robot', geom_names=['left_foot_collision', 'right_foot_collision'], site_names=['left_foot', 'right_foot'], preserve_order=True), 'edge_safe_height': 0.005, 'edge_speed_scale': 0.1, 'edge_cost_scale': 0.02, 'tilt_cost_scale': 0.02})
    cfg.rewards['foot_swing_height'] = RewardTermCfg(
        func=clearance.MotionSwingClearanceCost, weight=-0.25, params={'sensor_name': 'feet_ground_contact', 'target_height': 0.02, 'command_name': 'twist', 'command_threshold': 0.01, 'asset_cfg': SceneEntityCfg(name='robot', geom_names=['left_foot_collision', 'right_foot_collision'], site_names=['left_foot', 'right_foot'], preserve_order=True), 'tolerance': 0.01, 'scale': 0.01, 'minimum_training_height': 0.015, 'startup_stop_hold_s': 0.4, 'startup_swing_cost_multiplier': 3.0, 'normal_swing_lower_multiplier': 2.0})
    cfg.rewards['self_collisions'] = RewardTermCfg(
        func=common.standing_self_collision_cost, weight=-1.0, params={})
    cfg.rewards['head_pose_tracking'] = RewardTermCfg(
        func=tracking.head_tracking_with_roll_error, weight=2.0, params={'command_name': 'head_pose', 'std': 0.5, 'roll_cost_per_rad': 1.0, 'fade_start_step': 12000, 'fade_end_step': 36000})
    cfg.rewards['speed_progress'] = RewardTermCfg(
        func=tracking.StableLateralProgress, weight=2.0, params={'release_window_s': 2.0, 'fade_start_step': 12000, 'fade_end_step': 36000, 'lateral_low': 0.1, 'lateral_high': 0.3, 'lateral_max_gain': 2.5, 'stable_command_s': 0.4})
    cfg.rewards['feet_heading'] = RewardTermCfg(
        func=tracking.nonturn_feet_heading_cost, weight=-0.1, params={'asset_cfg': SceneEntityCfg(name='robot', site_names=['left_foot', 'right_foot'], preserve_order=True), 'command_name': 'twist', 'body_command_name': 'body_pose', 'toe_out_target': 0.010737865514986613, 'tolerance': 0.05235987755982989, 'scale': 0.17453292519943295, 'turn_threshold': 0.05})
    cfg.rewards['straight_yaw_bias'] = RewardTermCfg(
        func=tracking.RequestedReleaseBiasCost, weight=0.0, params={'asset_cfg': SceneEntityCfg(name='robot'), 'command_name': 'twist', 'time_constant': 2.0, 'scale': 0.05, 'tolerance': 0.025, 'zero_axis_time_constant': 1.0, 'zero_axis_tolerance': 0.01, 'zero_axis_scale': 0.02, 'release_window_s': 1.0, 'release_tolerance': 0.017453292519943295, 'release_scale': 0.03490658503988659})
    cfg.metrics["standing_self_collision_samples"] = MetricsTermCfg(
        func=common.ReusedFootMarginCollision, per_substep=True, params={'sensor_name': 'self_collision', 'minimum_gap': 0.003, 'asset_cfg': SceneEntityCfg(name='robot', geom_names=['left_foot_collision', 'left_foot_upper_collision', 'right_foot_collision', 'right_foot_upper_collision'], preserve_order=True), 'lateral_minimum_gap': 0.008, 'command_name': 'twist'})
    cfg.curriculum["straight_yaw_bias_weight"] = CurriculumTermCfg(
        func=reward_weight, params={'reward_name': 'straight_yaw_bias', 'weight_stages': [
            {'step': iteration * 24, 'weight': weight} for iteration, weight in
            ((0, 0.), (start, -.125), (start + 2000, -.25),
             (start + 4000, -.375), (start + 6000, -.5))]})
    for name in ('action_rate_l2', 'foot_swing_height', 'foot_clearance'):
        cfg.rewards[name].params.update(refinement)
    cfg.metrics['standing_self_collision_samples'].params.update(refinement)
    for name in ('air_time', 'head_pose_tracking'):
        cfg.rewards[name].params.update(
            fade_start_step=0 if play else refinement['refinement_start_step'],
            fade_end_step=1 if play else refinement['refinement_end_step'])
    if not play:
        cfg.rewards['feet_heading'].weight = 0.
        cfg.curriculum['feet_heading_weight'] = CurriculumTermCfg(
            func=reward_weight, params=dict(reward_name='feet_heading', weight_stages=[
                dict(step=iteration * 24, weight=weight) for iteration, weight in
                ((0, 0.), (start, -.025), (start + 2000, -.05),
                 (start + 4000, -.075), (start + 6000, -.1))]))
