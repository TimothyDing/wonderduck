"""Ground pickup on the wonderduck robot."""
from copy import deepcopy
from dataclasses import replace
import math
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_ground_pick_env_cfg import make_microduck_ground_pick_env_cfg
from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import WONDERDUCK_CONTACT_ROBOT_CFG, WONDERDUCK_HOME_BASE_HEIGHT
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from .geometry import adapt_robot_geometry
from mjlab_microduck.tasks.mdp import randomize_bam_friction
from .stance import phase_feet_heading_cost, phase_feet_stagger_cost
from .motion_tracking import refinement_steps
STAND_HEIGHT = WONDERDUCK_HOME_BASE_HEIGHT
reward_weight = microduck_mdp.reward_weight

def make_ground_pick_env_cfg(play=False, rough=False):
    """Refine the observed deep squat and excessive foot pivot during pickup."""
    cfg = deepcopy(make_microduck_ground_pick_env_cfg(play=play, rough=rough))
    refinement = refinement_steps(play=play, default_start_iteration=6000, duration_iterations=6000)
    start = 6000 if play else refinement['refinement_start_step'] // 24
    adapt_robot_geometry(cfg, WONDERDUCK_CONTACT_ROBOT_CFG)
    robot = cfg.scene.entities["robot"]
    actuator, = robot.articulation.actuators
    robot.articulation = replace(
        robot.articulation, actuators=(replace(actuator, vin=None, vin_range=(6.5, 8.2)),))
    configure_calibration(cfg, require_current_calibration(), "official")
    for name, amplitude in (("base_ang_vel", .06), ("projected_gravity", .03),
                            ("joint_pos", .01)):
        term = cfg.observations["actor"].terms[name]
        term.noise = replace(term.noise, n_min=-amplitude, n_max=amplitude)
    term = cfg.observations["critic"].terms["joint_pos"]
    term.noise = replace(term.noise, n_min=-.01, n_max=.01)
    cfg.events["foot_friction"].params["ranges"] = (.4, 1.5)
    cfg.events["randomize_joint_friction"].func = randomize_bam_friction
    orientation = cfg.rewards.pop("mouth_perpendicular_to_ground")
    orientation.params["pitch_down"] = math.radians(12.)
    cfg.rewards["mouth_forward_down"] = orientation
    # Learn the coarse reach first, then distinguish centimetre-scale misses.
    from .motion_tracking import tracking_tolerance_curriculum

    if play:
        cfg.rewards["mouth_ground_proximity"].params["std"] = .03
    else:
        cfg.curriculum["mouth_proximity_tolerance"] = CurriculumTermCfg(
            func=tracking_tolerance_curriculum, params=dict(
                reward_name="mouth_ground_proximity", param_stages=[
                    dict(step=iteration * 24, params=dict(std=std))
                    for iteration, std in ((0, .10), (4000, .05), (6000, .03))
                ],
            ),
        )
    # Use the latest public joint limits and the shared 0.9 soft-limit factor.
    # The historical absolute 24-degree cap is no longer a measured bound for
    # this model and leaves less than half a degree above its current HOME.
    cfg.scene.sensors = tuple(
        replace(sensor, primary=replace(sensor.primary, pattern="head_pitch"))
        if sensor.name == "head_impact_contact" else sensor
        for sensor in cfg.scene.sensors
    )
    cfg.rewards["mouth_payload_force"].params["asset_cfg"].body_names = ["mouth"]
    phase = dict(command_name="twist", descent_end=.375, hold_end=.425, rise_end=.80)
    feet = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"), preserve_order=True)
    cfg.rewards["pick_feet_heading"] = RewardTermCfg(
        func=phase_feet_heading_cost, weight=-.5, params=dict(
            asset_cfg=deepcopy(feet), stand_tolerance=math.radians(8.),
            down_tolerance=math.radians(30.), stand_common_tolerance=math.radians(5.),
            down_common_tolerance=math.radians(12.), scale=math.radians(20.), **phase,
        ),
    )
    cfg.rewards["pick_feet_stagger"] = RewardTermCfg(
        func=phase_feet_stagger_cost, weight=-.25, params=dict(
            asset_cfg=deepcopy(feet), stand_tolerance=.004,
            down_tolerance=.012, scale=.015, **phase,
        ),
    )
    for name, final_weight in (("pick_feet_heading", -2.), ("pick_feet_stagger", -1.)):
        if play:
            cfg.rewards[name].weight = final_weight
        else:
            cfg.curriculum[name + "_weight"] = CurriculumTermCfg(
                func=reward_weight, params=dict(reward_name=name, weight_stages=[
                    dict(step=iteration * 24, weight=final_weight * fraction)
                    for iteration, fraction in ((0, .25), (start, .4), (start + 2000, .6),
                                                (start + 4000, .8), (start + 6000, 1.))
                ]),
            )
    from .pick_motion import configure_pick_motion
    from .plane_mesh_contact import install_ground_contact_alignment
    from mjlab_microduck.wonderduck.position_target_filter import configure_position_target_filter

    cfg.events['ground_contact_alignment'] = EventTermCfg(
        func=install_ground_contact_alignment, mode='startup',
        params=dict(geom_names=('robot/left_foot_collision', 'robot/right_foot_collision')),
    )
    configure_position_target_filter(cfg)
    configure_pick_motion(cfg, play=play)
    if not play:
        for name, final_weight in (("pick_head_alignment", -1.), ("pick_feet_width", -2.)):
            cfg.rewards[name].weight = 0.
            cfg.curriculum[name + "_weight"] = CurriculumTermCfg(
                func=reward_weight, params=dict(reward_name=name, weight_stages=[
                    dict(step=iteration * 24, weight=final_weight * fraction)
                    for iteration, fraction in ((0, 0.), (start, .25), (start + 2000, .5),
                                                (start + 4000, .75), (start + 6000, 1.))
                ]))
    return cfg
