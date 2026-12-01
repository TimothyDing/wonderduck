"""Geometry adaptations shared by the wonderduck tasks."""
from copy import deepcopy
from mjlab.managers import EventTermCfg, SceneEntityCfg
from mjlab_microduck.wonderduck.robot.wonderduck_constants import WONDERDUCK_WALK_ROBOT_CFG, WONDERDUCK_HOME_BASE_HEIGHT
HOME_BASE_HEIGHT = WONDERDUCK_HOME_BASE_HEIGHT
HEAD_BODY_NAMES = ("head_pitch", "neck_pitch", "head_yaw", "head_roll", "mouth")
HEAD_JOINT_NAMES = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")

def set_joint_soft_upper(env, env_ids, asset_cfg, upper):
    """Set the training bound without changing the physical joint stop."""
    del env_ids  # Startup event; applies to every environment.
    data = env.scene[asset_cfg.name].data
    data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 1] = upper

def adapt_robot_geometry(cfg, robot_cfg=WONDERDUCK_WALK_ROBOT_CFG, *, neck_soft_upper=None):
    """Retain the official recipe; substitute measured geometry and selectors."""
    cfg.scene.entities = {"robot": deepcopy(robot_cfg)}
    pose_range = cfg.events["reset_base"].params["pose_range"]
    half_width = (pose_range["z"][1] - pose_range["z"][0]) / 2
    pose_range["z"] = (HOME_BASE_HEIGHT - half_width, HOME_BASE_HEIGHT + half_width)
    if "body_pose_tracking" in cfg.rewards:
        cfg.rewards["body_pose_tracking"].params["nominal_height"] = HOME_BASE_HEIGHT
    cfg.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODY_NAMES

    if "head_pose" not in cfg.commands:
        return
    spec = robot_cfg.spec_fn()
    bounds = []
    for name in HEAD_JOINT_NAMES:
        lower, upper = spec.joint(name).range
        middle = (lower + upper) / 2
        half = (upper - lower) / 2 * robot_cfg.articulation.soft_joint_pos_limit_factor
        soft_lower, soft_upper = middle - half, middle + half
        if name == "neck_pitch" and neck_soft_upper is not None:
            if not soft_lower < neck_soft_upper < upper:
                raise ValueError("Neck soft upper bound must remain inside the physical stops")
            soft_upper = neck_soft_upper
            cfg.events["neck_soft_limit"] = EventTermCfg(
                func=set_joint_soft_upper, mode="startup", params=dict(
                    asset_cfg=SceneEntityCfg("robot", joint_names=(name,)),
                    upper=soft_upper,
                ),
            )
        home = robot_cfg.init_state.joint_pos[name]
        bounds.append((soft_lower - home, soft_upper - home))

    def reachable(ranges):
        return tuple((max(lo, blo), min(hi, bhi))
                     for (lo, hi), (blo, bhi) in zip(ranges, bounds, strict=True))

    cfg.commands["head_pose"].ranges = reachable(cfg.commands["head_pose"].ranges)
    for stage in cfg.curriculum["head_pose_range"].params["range_stages"]:
        stage["ranges"] = reachable(stage["ranges"])
