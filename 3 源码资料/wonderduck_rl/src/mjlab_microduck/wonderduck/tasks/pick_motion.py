"""A sustained pickup endpoint and a continuous route back to standing."""

from copy import deepcopy
import math

import torch
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse

from mjlab_microduck.tasks.mdp import (
    _gp_phase, _servo_joint_pos, _servo_joint_vel, apply_mouth_payload_force,
    phase_pose_blend,
)
from .stance import phase_feet_width_cost
from .motion_tracking import refinement_fraction, refinement_steps


PERIOD = 4.0
DESCENT_END, HOLD_END, RISE_END = .375, .425, .80


def apply_pick_payload(env, env_ids, **params):
    """Apply the sampled load each control step independently of reward weights."""
    if env_ids is not None:
        raise ValueError('Pickup payload is an all-environment step event')
    if env._mouth_payload_kg is None:
        raise RuntimeError('Pickup payload must be sampled before stepping')
    apply_mouth_payload_force(env, **params)

def pick_body_angular_velocity_cost(env, asset_cfg):
    """Price trunk rotation on all three world axes, including heading drift."""
    velocity = env.scene[asset_cfg.name].data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
    return velocity.squeeze(1).square().sum(dim=1)

class PickHoldMotionCost(ManagerTermBase):
    """Measure head motion during the hold without prescribing a joint pose."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._anchor = torch.zeros((env.num_envs, len(cfg.params["joint_indices"])),
                                   device=env.device)
        self._holding = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self._ready = torch.zeros_like(self._holding)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._holding[ids] = False
        self._ready[ids] = False

    def __call__(self, env, asset_cfg, command_name, joint_indices,
                 descent_end, hold_end, position_tolerance, position_scale,
                 speed_tolerance, speed_scale, endpoint_cfg, target_height,
                 height_tolerance,
                 pitch_down, maximum_angle, head_cfg, feet_cfg,
                 maximum_bank, maximum_lateral, maximum_body_bank,
                 refinement_start_step, refinement_end_step):
        if min(position_scale, speed_scale) <= 0 or min(position_tolerance, speed_tolerance) < 0:
            raise ValueError("Invalid pickup hold motion tolerances")
        if not (math.isfinite(target_height) and target_height >= 0
                and math.isfinite(height_tolerance) and height_tolerance > 0
                and math.isfinite(maximum_angle) and 0 < maximum_angle < math.pi
                and math.isfinite(pitch_down)):
            raise ValueError("Invalid pickup hold endpoint limits")
        asset = env.scene[asset_cfg.name]
        joints = _servo_joint_pos(env, asset)[:, joint_indices]
        velocity = _servo_joint_vel(env, asset)[:, joint_indices]
        phase = _gp_phase(env, command_name)
        holding = (phase >= descent_end) & (phase < hold_end)
        # Arrival is a measured task endpoint, never a prescribed head pose.
        # Keep corrective motion free before arrival. Once arrived, leaving
        # the endpoint cannot clear the anchor until the hold actually ends.
        self._ready &= holding & self._holding
        data = env.scene[endpoint_cfg.name].data
        height = (data.site_pos_w[:, endpoint_cfg.site_ids[0], 2]
                  - env.scene.env_origins[:, 2])
        axis = matrix_from_quat(data.site_quat_w[:, endpoint_cfg.site_ids[0]])[:, :, 0]
        axis = quat_apply_inverse(data.root_link_quat_w, axis)
        alignment = math.cos(pitch_down) * axis[:, 0] - math.sin(pitch_down) * axis[:, 2]
        endpoint = ((height >= 0) & ((height - target_height).abs() <= height_tolerance)
                    & (alignment >= math.cos(maximum_angle)))
        bank, lateral = pick_head_alignment_values(env, endpoint_cfg, head_cfg, feet_cfg)
        endpoint &= (bank.abs() <= maximum_bank) & (lateral.abs() <= maximum_lateral)
        body_bank = pick_body_relative_bank(env, endpoint_cfg)
        endpoint &= body_bank.abs() <= maximum_body_bank
        entered = holding & endpoint & ~self._ready
        self._anchor[entered] = joints[entered]
        self._ready |= entered
        self._holding.copy_(holding)
        drift = ((joints - self._anchor).abs() - position_tolerance).clamp_min(0.) / position_scale
        speed = (velocity.abs() - speed_tolerance).clamp_min(0.) / speed_scale
        phase = refinement_fraction(env, refinement_start_step, refinement_end_step)
        return phase * self._ready * (drift.square() + speed.square()).mean(dim=-1)


def pick_head_alignment_values(env, mouth_cfg, head_cfg, feet_cfg):
    """Measure face bank and head position against the actual support midline."""
    data = env.scene[mouth_cfg.name].data
    rotation = matrix_from_quat(data.site_quat_w[:, mouth_cfg.site_ids[0]])
    # The mouth forward axis alone leaves this rotation unobserved. World
    # vertical defines face level without fixing any neck/head joint angle.
    bank = torch.atan2(rotation[:, 2, 1], rotation[:, 2, 2])
    feet = env.scene[feet_cfg.name].data.site_pos_w[:, feet_cfg.site_ids]
    baseline = feet[:, 0] - feet[:, 1]
    horizontal = baseline * baseline.new_tensor([1., 1., 0.])
    lateral_axis = horizontal / horizontal.norm(dim=1, keepdim=True).clamp_min(1e-6)
    head = env.scene[head_cfg.name].data.body_link_pos_w[:, head_cfg.body_ids[0]]
    lateral = ((head - feet.mean(dim=1)) * lateral_axis).sum(dim=1)
    return bank, lateral


def pick_body_relative_bank(env, mouth_cfg):
    """Measure head sideways tilt against the trunk, independently of gravity."""
    data = env.scene[mouth_cfg.name].data
    mouth = matrix_from_quat(data.site_quat_w[:, mouth_cfg.site_ids[0]])
    trunk = matrix_from_quat(data.root_link_quat_w)
    relative = trunk.transpose(1, 2) @ mouth
    return torch.atan2(relative[:, 2, 1], relative[:, 2, 2])


def pick_head_alignment_cost(env, mouth_cfg, head_cfg, feet_cfg,
                             bank_tolerance, bank_scale,
                             lateral_tolerance, lateral_scale,
                             body_bank_tolerance, body_bank_scale):
    """Allow small corrections while pricing a banked or off-centre head."""
    if (min(bank_scale, lateral_scale, body_bank_scale) <= 0
            or min(bank_tolerance, lateral_tolerance, body_bank_tolerance) < 0):
        raise ValueError("Invalid pickup head alignment scales")
    bank, lateral = pick_head_alignment_values(env, mouth_cfg, head_cfg, feet_cfg)
    bank_error = (bank.abs() - bank_tolerance).clamp_min(0.) / bank_scale
    lateral_error = (lateral.abs() - lateral_tolerance).clamp_min(0.) / lateral_scale
    body_bank = pick_body_relative_bank(env, mouth_cfg)
    body_error = (body_bank.abs() - body_bank_tolerance).clamp_min(0.) / body_bank_scale
    return bank_error.square() + lateral_error.square() + body_error.square()


def pick_path(phase, stand_height, target_height, period,
              descent_end, hold_end, rise_end):
    """Smooth position and velocity targets, with zero velocity at each stop."""
    if not (0 < descent_end < hold_end < rise_end < 1) or period <= 0:
        raise ValueError("Invalid pickup phase intervals or period")
    blend = phase_pose_blend(phase, descent_end, hold_end, rise_end)
    smooth = blend.square() * (3. - 2. * blend)
    descent = phase < descent_end
    rising = (phase >= hold_end) & (phase < rise_end)
    rate = torch.where(descent, 1. / (period * descent_end), 0.)
    rate = torch.where(rising, -1. / (period * (rise_end - hold_end)), rate)
    travel = target_height - stand_height
    return stand_height + travel * smooth, travel * 6. * blend * (1. - blend) * rate


def direction_score(env, pitch_down, asset_cfg, angle_std, command_name,
                    descent_end, hold_end, rise_end, refinement_start_step,
                    refinement_end_step):
    """Score the mouth direction in trunk coordinates throughout the reach."""
    if angle_std <= 0:
        raise ValueError("Pickup angular width must be positive")
    data = env.scene[asset_cfg.name].data
    axis = matrix_from_quat(data.site_quat_w[:, asset_cfg.site_ids[0]])[:, :, 0]
    axis = quat_apply_inverse(data.root_link_quat_w, axis)
    alignment = math.cos(pitch_down) * axis[:, 0] - math.sin(pitch_down) * axis[:, 2]
    phase = refinement_fraction(env, refinement_start_step, refinement_end_step)
    if phase < 1.:
        angle_std = math.radians(30.) + phase * (angle_std - math.radians(30.))
    return torch.exp(-2. * (1. - alignment.clamp(-1., 1.)) / angle_std**2)


def pick_direction_reward(env, pitch_down, asset_cfg, angle_std, command_name,
                          descent_end, hold_end, rise_end, refinement_start_step,
                          refinement_end_step):
    gate = phase_pose_blend(_gp_phase(env, command_name), descent_end, hold_end, rise_end)
    return gate * direction_score(env, pitch_down, asset_cfg, angle_std, command_name,
                                 descent_end, hold_end, rise_end,
                                 refinement_start_step, refinement_end_step)


def pick_endpoint_reward(env, asset_cfg, std, precision_std, target_height, pitch_down, angle_std,
                         command_name, descent_end, hold_end, rise_end,
                         refinement_start_step, refinement_end_step):
    """Full ground-reaching credit requires the requested direction as well."""
    if min(std, precision_std) <= 0:
        raise ValueError("Pickup height width must be positive")
    height = (env.scene[asset_cfg.name].data.site_pos_w[:, asset_cfg.site_ids[0], 2]
              - env.scene.env_origins[:, 2])
    error = height - target_height
    coarse = torch.exp(-(error / std).square())
    precise = torch.exp(-(error / precision_std).square())
    # Retain the reach gradient while making the final millimetres valuable.
    phase = refinement_fraction(env, refinement_start_step, refinement_end_step)
    proximity = (.2 * coarse + .8 * precise if phase == 1. else
                 (1. - .8 * phase) * coarse + .8 * phase * precise)
    gate = phase_pose_blend(_gp_phase(env, command_name), descent_end, hold_end, rise_end)
    direction = direction_score(env, pitch_down, asset_cfg, angle_std, command_name,
                                descent_end, hold_end, rise_end,
                                refinement_start_step, refinement_end_step)
    # A small coarse gradient remains when the endpoint direction is far away.
    return gate * proximity * (.2 + .8 * direction)


def path_cost_from_values(height, speed, target, target_speed,
                          height_tolerance, height_scale, speed_tolerance, speed_scale):
    if min(height_scale, speed_scale) <= 0 or min(height_tolerance, speed_tolerance) < 0:
        raise ValueError("Pickup path scales and tolerances are invalid")
    position = ((height - target).abs() - height_tolerance).clamp_min(0.) / height_scale
    velocity = ((speed - target_speed).abs() - speed_tolerance).clamp_min(0.) / speed_scale
    return position.square() + velocity.square()


class PickPathCost(ManagerTermBase):
    """Price delayed descent and burst rises without modifying inference actions."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._previous = torch.zeros(env.num_envs, device=env.device)
        self._ready = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None):
        self._ready[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env, asset_cfg, command_name, stand_height, target_height,
                 period, descent_end, hold_end, rise_end, refinement_start_step,
                 refinement_end_step, **scales):
        height = (env.scene[asset_cfg.name].data.site_pos_w[:, asset_cfg.site_ids[0], 2]
                  - env.scene.env_origins[:, 2])
        phase = _gp_phase(env, command_name)
        target, target_speed = pick_path(phase, stand_height, target_height, period,
                                         descent_end, hold_end, rise_end)
        speed = torch.where(self._ready, (height - self._previous) / env.step_dt, target_speed)
        self._previous.copy_(height)
        self._ready.fill_(True)
        cost = path_cost_from_values(height, speed, target, target_speed, **scales)
        strength = refinement_fraction(env, refinement_start_step, refinement_end_step)
        return strength * cost * (phase < rise_end)


def configure_pick_motion(cfg, *, play=False):
    """Keep pickup targets and use the official four-second phase schedule."""
    import mujoco

    cfg.rewards["body_ang_vel"].func = pick_body_angular_velocity_cost
    robot = cfg.scene.entities["robot"]
    model = robot.spec_fn().compile()
    data = mujoco.MjData(model)
    # This task places the base through its reset event. The Entity default
    # position is zero and must not erase the measured standing base height.
    base_range = cfg.events["reset_base"].params["pose_range"]["z"]
    data.qpos[2] = sum(base_range) / 2.
    data.qpos[3:7] = robot.init_state.rot
    for name, value in robot.init_state.joint_pos.items():
        data.qpos[int(model.joint(name).qposadr[0])] = value
    mujoco.mj_forward(model, data)
    feet = [model.site(side + "_foot").id for side in ("left", "right")]
    home_width = float(data.site_xpos[feet[0], 1] - data.site_xpos[feet[1], 1])
    mouth_height = float(data.site_xpos[model.site("mouth_tip").id, 2])
    if home_width <= 0 or mouth_height <= 0:
        raise ValueError("Pickup HOME geometry does not define a reachable route")
    phase = dict(command_name="twist", descent_end=DESCENT_END,
                 hold_end=HOLD_END, rise_end=RISE_END)
    refinement = refinement_steps(play=play, default_start_iteration=6000, duration_iterations=6000)
    # All phase users must share the endpoint and the official timing; keep the
    # 61-input/14-output encoding and the deployed four-second period.
    cfg.commands["twist"].period = PERIOD
    for term in cfg.rewards.values():
        for key in ("descent_end", "hold_end", "rise_end"):
            if key in term.params:
                term.params[key] = phase[key]
    # RewardManager skips zero-weight terms. A step event prepares the world
    # wrench after command/FK updates and it persists through the next four
    # physics substeps. The phase gate also writes zero when the load releases.
    payload = cfg.rewards.pop('mouth_payload_force')
    cfg.events['mouth_payload_force'] = EventTermCfg(
        func=apply_pick_payload, mode='step', params=deepcopy(payload.params))
    endpoint = cfg.rewards["mouth_ground_proximity"]
    endpoint.func = pick_endpoint_reward
    endpoint.params.update(target_height=0., precision_std=.004, pitch_down=math.radians(12.),
                           angle_std=math.radians(8.), **refinement)
    direction = cfg.rewards["mouth_forward_down"]
    direction.func = pick_direction_reward
    direction.params.update(angle_std=math.radians(8.), **refinement)
    hold_motion = cfg.rewards.pop("neck_vel_descent")
    hold_motion.func = PickHoldMotionCost
    hold_motion.params.update(asset_cfg=SceneEntityCfg("robot"), descent_end=DESCENT_END,
                              position_tolerance=math.radians(1.), position_scale=math.radians(2.),
                              speed_tolerance=math.radians(5.), speed_scale=math.radians(30.),
                              endpoint_cfg=SceneEntityCfg("robot", site_names=("mouth_tip",)),
                              target_height=0., height_tolerance=.002,
                              pitch_down=math.radians(12.),
                              maximum_angle=math.radians(5.),
                              head_cfg=SceneEntityCfg("robot", body_names=("head_roll",)),
                              feet_cfg=SceneEntityCfg("robot", site_names=("left_foot", "right_foot"), preserve_order=True),
                              maximum_bank=math.radians(5.), maximum_lateral=.012,
                              maximum_body_bank=math.radians(5.), **refinement)
    cfg.rewards["pick_hold_motion"] = hold_motion
    cfg.rewards["pick_head_alignment"] = RewardTermCfg(
        func=pick_head_alignment_cost, weight=-1., params=dict(
            mouth_cfg=SceneEntityCfg("robot", site_names=("mouth_tip",)),
            head_cfg=SceneEntityCfg("robot", body_names=("head_roll",)),
            feet_cfg=SceneEntityCfg("robot", site_names=("left_foot", "right_foot"), preserve_order=True),
            bank_tolerance=math.radians(3.), bank_scale=math.radians(10.),
            lateral_tolerance=.004, lateral_scale=.020,
            body_bank_tolerance=math.radians(3.), body_bank_scale=math.radians(10.)))
    foot_cfg = deepcopy(cfg.rewards["pick_feet_stagger"].params["asset_cfg"])
    cfg.rewards["pick_feet_width"] = RewardTermCfg(
        func=phase_feet_width_cost, weight=-2., params=dict(
            asset_cfg=foot_cfg, stand_width=home_width, down_width=home_width,
            tolerance=.004, scale=.020, **phase))
    cfg.rewards["pick_mouth_path"] = RewardTermCfg(
        func=PickPathCost, weight=-2., params=dict(
            asset_cfg=SceneEntityCfg("robot", site_names=("mouth_tip",)),
            stand_height=mouth_height, target_height=0., period=PERIOD,
            height_tolerance=.015, height_scale=.040,
            speed_tolerance=.050, speed_scale=.200, **phase, **refinement))
    return cfg
