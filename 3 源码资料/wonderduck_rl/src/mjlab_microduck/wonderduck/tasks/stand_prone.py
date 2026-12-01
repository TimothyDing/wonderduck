"""Prone recovery impact feedback for the recorded standing recipe."""

import math
import mujoco
import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab_microduck.tasks.mdp import set_random_ground_state
from .stand_ground_reset import GroundedReset
def upright_from_quaternion(quaternion):
    return (1. - 2. * (quaternion[:, 1].square() + quaternion[:, 2].square())).clamp(0., 1.)


def initial_prone(quaternion):
    w, x, y, z = quaternion.unbind(-1)
    front_z = 2. * (x * z - w * y)
    return torch.isclose(front_z, -torch.ones_like(front_z), atol=1.e-5, rtol=0.)


class ProneTrunkImpact(ManagerTermBase):
    """Integrate excess trunk IMU specific force over each physical substep."""

    def __init__(self, cfg, env):
        del cfg
        super().__init__(env)
        model = env.sim.mj_model
        matches = [i for i in range(model.nsensor)
                   if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i))
                   and name.split("/")[-1] == "imu_accel"]
        if len(matches) != 1 or model.sensor_dim[matches[0]] != 3:
            raise ValueError("Stand requires one three-axis trunk IMU accelerometer")
        self.address = int(model.sensor_adr[matches[0]])
        self.gravity = abs(float(model.opt.gravity[2]))
        if self.gravity <= 0.:
            raise ValueError("Stand requires nonzero gravity")
        self.grace_substeps = math.ceil(.1 / env.physics_dt - 1.e-9)
        self.age = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.period = torch.zeros(env.num_envs, device=env.device)
        self.group = None
        env.prone_trunk_impact = self

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.age[ids] = 0
        self.period[ids] = 0.

    def __call__(self, env):
        group = (env._sim_step_counter - 1) // env.cfg.decimation
        if group != self.group:
            self.period.zero_()
            self.group = group
        acceleration = env.sim.data.sensordata[:, self.address:self.address + 3]
        excess = (torch.linalg.vector_norm(acceleration, dim=-1) / self.gravity - 1.).clamp_min(0.)
        active = env.prone_guidance.active & (self.age >= self.grace_substeps)
        rate = excess.square() * active
        self.period.add_(rate * env.physics_dt)
        self.age.add_(1)
        return rate


def prone_trunk_impact_rate(env):
    return env.prone_trunk_impact.period / env.step_dt


class ProneTrunkImpactEarly(ProneTrunkImpact):
    """Keep reset grace while counting the subsequent early body acceleration."""

    grace_seconds = .04

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.grace_substeps = math.ceil(self.grace_seconds / env.physics_dt - 1.e-9)


class ProneTrunkImpactResponsive(ProneTrunkImpactEarly):
    """Keep the existing whole-body impact cost but start it after 20 ms."""

    grace_seconds = .02


class ProneRecoveryScope(ManagerTermBase):
    """Track initially prone episodes until the existing standing confirmation."""

    def __init__(self, cfg, env):
        del cfg
        super().__init__(env)
        self.root_qaddr = env.scene["robot"].indexing.free_joint_q_adr
        self.active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env.prone_guidance = self

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        quaternion = self._env.sim.data.qpos[ids][:, self.root_qaddr][:, 3:7]
        self.active[ids] = initial_prone(quaternion)

    def __call__(self, env):
        self.active &= ~env.landing_quality.phase.armed
        return self.active.float()


def configure_prone_impact(env):
    """Preserve the recorded recipe except for reset projection and prone impact."""
    if (len(env.rewards) != 21 or len(env.curriculum) != 15
            or env.events["set_ground_state"].func is not set_random_ground_state
            or "head_protection_samples" not in env.metrics
            or any(name in env.rewards or name in env.metrics
                   for name in ("prone_recovery_scope", "prone_trunk_impact",
                                "prone_trunk_impact_samples"))):
        raise ValueError("The recorded Stand recipe does not match the required baseline")
    env.events["set_ground_state"].func = GroundedReset
    env.metrics["prone_recovery_scope"] = MetricsTermCfg(func=ProneRecoveryScope)
    env.metrics["prone_trunk_impact_samples"] = MetricsTermCfg(
        func=ProneTrunkImpactResponsive, per_substep=True)
    env.rewards["prone_trunk_impact"] = RewardTermCfg(func=prone_trunk_impact_rate, weight=-10.)
    return env
