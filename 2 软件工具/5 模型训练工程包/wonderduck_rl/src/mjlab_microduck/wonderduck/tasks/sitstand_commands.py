"""Posture commands and reset schedule for the wonderduck robot."""

from dataclasses import dataclass

import torch

from mjlab_microduck.tasks import mdp


class AutonomousCommand(mdp.SitStandCommand):
    """Hold a standing reset briefly before commanding a sit."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.pending_sit = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def schedule_standing(self, env_ids):
        self.pending_sit[env_ids] = True
        self.vel_command_b[env_ids] = 0.
        self.time_left[env_ids] = 2.

    def reset(self, env_ids):
        self.pending_sit[env_ids] = False
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        scheduled = env_ids[self.pending_sit[env_ids]]
        self.vel_command_b[scheduled, 0] = 1.
        self.time_left[scheduled] = 6.
        self.pending_sit[scheduled] = False


class RepeatedAutonomousCommand(AutonomousCommand):
    """Retain the two-cycle schedule and its sampled reset behavior."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.cycle_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.cycle_stage = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.stage_flags = torch.tensor([0., 1., 0., 1., 0.], device=self.device)
        self.stage_seconds = torch.tensor([2., 6., 6., 6., 6.], device=self.device)

    def schedule_standing(self, env_ids):
        super().schedule_standing(env_ids)
        self.cycle_active[env_ids] = True
        self.cycle_stage[env_ids] = 0

    def reset(self, env_ids):
        self.cycle_active[env_ids] = False
        self.cycle_stage[env_ids] = 0
        result = super().reset(env_ids)
        env = self._env_ref
        ground = env.scene.terrain.env_origins[env_ids, 2]
        standing = env.sim.data.qpos[env_ids, 2] - ground > .09
        self.schedule_standing(env_ids[standing])
        return result

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        selected = env_ids[self.cycle_active[env_ids]]
        stage = torch.clamp(self.cycle_stage[selected] + 1, max=4)
        self.cycle_stage[selected] = stage
        self.vel_command_b[selected] = 0.
        self.vel_command_b[selected, 0] = self.stage_flags[stage]
        self.time_left[selected] = self.stage_seconds[stage]


class StandTimedCommand(RepeatedAutonomousCommand):
    """Use a two-second sit ramp and a one-second stand ramp."""

    def compute(self, dt):
        super().compute(dt)
        if self._ramp_s != 2.:
            raise ValueError('The sitting target must retain its two-second ramp')
        standing = self.command[:, 0] < .5
        self._alpha = torch.where(standing, (self._alpha - dt / self._ramp_s).clamp_min(0.),
                                  self._alpha)


@dataclass(kw_only=True)
class SitStandCommandCfg(mdp.SitStandCommandCfg):
    class_type: type = StandTimedCommand

    def build(self, env):
        return self.class_type(self, env)
