"""Standing recipe for the wonderduck robot."""

from copy import deepcopy
from dataclasses import replace
import math

from mjlab.managers import CurriculumTermCfg
from mjlab_microduck.tasks import mdp as stand_policy
from mjlab_microduck.tasks.microduck_standup_env_cfg import (
    MicroduckStandUpRlCfg,
    make_microduck_standup_env_cfg,
)

from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (
    WONDERDUCK_HOME_BASE_HEIGHT,
    make_wonderduck_contact_robot_cfg,
)
from mjlab_microduck.wonderduck.robot.resources import require_current_calibration
from . import stand_objectives
from .stand_prone import configure_prone_impact
from .stand_protection import configure_head_protection


HEAD_JOINTS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
HEAD_BODIES = ("head_pitch", "neck_pitch", "head_yaw", "head_roll", "mouth")

SITTING_POSE = {
    "left_hip_yaw": -0.10200915430689816,
    "left_hip_roll": 0.004844023184119599,
    "left_hip_pitch": -0.5432310966261384,
    "left_knee": 1.2915436464758039,
    "left_ankle": 0.32817395551813483,
    "right_hip_yaw": 0.01923762496923255,
    "right_hip_roll": -0.05100048615862445,
    "right_hip_pitch": 0.5577799750362862,
    "right_knee": -1.2915436464758039,
    "right_ankle": -0.35297921742536864,
    "neck_pitch": 0.4293744289442481,
    "head_pitch": 0.3447682492767556,
    "head_yaw": 0.0014528326402642373,
    "head_roll": -0.007223391306365117,
}


def head_limits_at_mechanical_stops(env, env_ids, asset_cfg):
    """Allow a task to use full head limits when its recipe requires them."""
    del env_ids
    data = env.scene[asset_cfg.name].data
    data.soft_joint_pos_limits[:, asset_cfg.joint_ids] = data.joint_pos_limits[:, asset_cfg.joint_ids]


def make_stand_config(*, play=False):
    """Recreate the recorded recovery, head protection and prone-impact recipe."""
    env = make_microduck_standup_env_cfg(play=play)
    agent = deepcopy(MicroduckStandUpRlCfg)
    official_actuator, = deepcopy(env.scene.entities["robot"].articulation.actuators)
    parameters = require_current_calibration()
    official_actuator = replace(official_actuator, motor_name=None, model=None, json_path=str(parameters))
    robot = make_wonderduck_contact_robot_cfg(delay_min_lag=3, delay_max_lag=6)
    robot.articulation = replace(robot.articulation, actuators=(official_actuator,))
    env.scene.entities = {"robot": robot}
    configure_calibration(env, parameters, "official")
    env.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODIES
    env.observations["actor"].terms["joint_pos"].noise = replace(
        env.observations["actor"].terms["joint_pos"].noise, n_min=-.01, n_max=.01)
    env.events["foot_friction"].params["ranges"] = (.4, 1.5)

    for name, field in (
        ("height_stand", "target_height"), ("height_stand_sharp", "target_height"),
        ("height_stand_l1", "target_height"), ("standing_composite", "target_height"),
        ("body_pose_tracking", "nominal_height"), ("upright_sharp", "height_high"),
        ("com_upward_velocity", "max_height"),
    ):
        env.rewards[name].params[field] = WONDERDUCK_HOME_BASE_HEIGHT + (
            .01 if name == "com_upward_velocity" else 0.)

    names = list(robot.init_state.joint_pos)
    if len(names) != 14 or set(names) != set(SITTING_POSE):
        raise ValueError("Standing reset requires the complete fourteen-joint seated pose")
    spec = robot.spec_fn()
    for name, angle in SITTING_POSE.items():
        lower, upper = spec.joint(name).range
        if not math.isfinite(angle) or not lower <= angle <= upper:
            raise ValueError(f"Seated pose lies outside the mechanical limit: {name}")
    env.events["set_ground_state"].params["sitting_joint_overrides"] = {
        names.index(name): angle for name, angle in SITTING_POSE.items()}

    stages = env.curriculum["head_pose_range"].params["range_stages"]
    stages[3]["ranges"] = ((-.72, .5488242374438812), (-.72, .72), (-.91, .91), (-.20, .20))
    stages[4]["ranges"] = ((-1.10, .5488242374438812), (-1.10, 1.0988756595172935),
                            (-1.40, 1.40), (-.29670597283903605, .29670597283903605))
    env.commands["head_pose"].ranges = stages[0]["ranges"]
    env.commands["head_pose"].zero_command_prob = .5
    env.commands["twist"].rel_forward_envs = 0.

    for name in ("pose_stand_legs", "pose_stand_l1"):
        term = env.rewards[name]
        term.params = {"pose_func": term.func, "pose_params": deepcopy(term.params)}
        term.func = stand_objectives.upright_leg_home
    term = env.rewards["dof_pos_limits"]
    term.params = {"position_func": term.func, "position_params": deepcopy(term.params), "margin_rad": .3}
    term.func = stand_objectives.position_and_target_limits
    for name, function in (("standing_composite", stand_objectives.complete_standing_goal),
                           ("body_pose_tracking", stand_objectives.complete_body_goal)):
        term = env.rewards[name]
        term.params = {"score_func": term.func, "score_params": deepcopy(term.params), "head_scale_rad": .5}
        term.func = function

    configure_head_protection(env)
    env.rewards["head_impact_and_frontal_first_touch"].weight = 0.
    env.curriculum["head_protection_weight"] = CurriculumTermCfg(
        func=stand_policy.reward_weight, params={
            "reward_name": "head_impact_and_frontal_first_touch",
            "weight_stages": [{"step": 0, "weight": 0.}, {"step": 48000, "weight": -.3},
                              {"step": 72000, "weight": -1.}, {"step": 108000, "weight": -3.}],
        })
    configure_prone_impact(env)
    env.scene.num_envs = env.scene.terrain.num_envs = 4096
    env.seed = agent.seed = 42
    # The historical smaller learning rate and 40389-iteration budget were
    # the remainder of a continuation from iteration 19611, not a scratch run.
    agent.algorithm.learning_rate = 1.e-3
    agent.max_iterations = 60000
    agent.save_interval = 250
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.experiment_name = "wonderduck_stand"
    agent.run_name = "stand"
    return env, agent
