"""Isolate motor-memory updates during another environment's reset refresh."""

from dataclasses import dataclass, replace
import json
from pathlib import Path

import torch

from mjlab_microduck.wonderduck.actuator.friction_dr_bam import (
    FrictionDRBamActuator, FrictionDRBamActuatorCfg,
)
from mjlab_microduck.wonderduck.actuator.fitted_bam import FittedBamActuator, FittedBamActuatorCfg
from mjlab_microduck.wonderduck.fitted_control import SlewServoActuator, servo_actuator_registry


class ResetMemoryBamActuator(FrictionDRBamActuator):
    """Keep native reset outputs while preserving unreset motor memory."""

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self._reset_refresh_ids = None

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = torch.arange(self._num_envs, device=self._device)
        if env_ids is not None:
            ids = ids[env_ids]
        if self._reset_refresh_ids is not None:
            ids = torch.cat((self._reset_refresh_ids, ids)).unique()
        self._reset_refresh_ids = ids

    def compute(self, cmd):
        memory = self._prev_motor_torque
        torque = super().compute(cmd)
        ids = self._reset_refresh_ids
        if ids is not None:
            # Reset forward() is not a physical motor tick for other worlds.
            preserved = memory.clone()
            preserved[ids] = self._prev_motor_torque[ids]
            self._prev_motor_torque = preserved
            self._reset_refresh_ids = None
        return torque


@dataclass(kw_only=True)
class ResetMemoryBamActuatorCfg(FrictionDRBamActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return ResetMemoryBamActuator(self, entity, target_ids, target_names)


class ResetIsolatedFittedActuator(FittedBamActuator):
    """Keep reset forward refreshes outside calibrated motor and delay clocks."""

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self._reset_refresh_ids = None
        self._last_control = torch.zeros_like(self._prev_motor_torque)
        self._reset_position_targets = torch.zeros_like(self._prev_motor_torque)
        controller = self._bam_model.actuator
        if not isinstance(controller, SlewServoActuator):
            raise ValueError('Reset isolation requires the calibrated target slew controller')
        controller.vin = self.vin_tensor.clone()
        controller.kp = self._base_kp * self.kp_scale
        controller.duty_cycle = torch.zeros_like(self._prev_motor_torque)

    def apply_delay(self, cmd):
        if self._reset_refresh_ids is None:
            return super().apply_delay(cmd)
        ids = self._reset_refresh_ids
        target = cmd.position_target.clone()
        target[ids] = self._reset_position_targets[ids]
        cmd = replace(cmd, position_target=target)
        if self._delay_buffer is not None:
            self._delay_buffer.initialize_rows(target, ids)
        return cmd

    def set_reset_position_targets(self, env_ids, position_targets):
        """Seed a measured reset's prior command without advancing motor time."""
        if self._reset_refresh_ids is None:
            raise RuntimeError('Initial motor commands must be supplied during reset')
        if position_targets.shape != (len(env_ids), len(self.target_ids)):
            raise ValueError('Initial motor commands must match selected actuator rows')
        self._reset_position_targets[env_ids] = position_targets

    def _write_frictions(self, frictionloss, damping):
        if self._reset_refresh_ids is None:
            return super()._write_frictions(frictionloss, damping)
        model, ids = self._mjwarp_model, self._reset_refresh_ids
        if self._num_envs > 1 and model.dof_frictionloss.stride(0) == 0:
            raise RuntimeError('Reset refresh requires per-environment friction fields')
        model.dof_frictionloss[ids[:, None], self._dof_ids] = frictionloss[ids]
        model.dof_damping[ids[:, None], self._dof_ids] = damping

    def compute(self, cmd):
        ids = self._reset_refresh_ids
        if ids is None:
            self._last_control = super().compute(cmd)
            return self._last_control
        memory = self._prev_motor_torque
        controller = self._bam_model.actuator
        voltage, gain, duty = controller.vin, controller.kp, controller.duty_cycle
        target, reset_mask = controller.q_target_smooth.clone(), controller._reset_mask.clone()
        torque = super().compute(cmd)
        voltage[ids], gain[ids], duty[ids] = controller.vin[ids], controller.kp[ids], controller.duty_cycle[ids]
        controller.vin, controller.kp, controller.duty_cycle = voltage, gain, duty
        controller.q_target_smooth.copy_(target)
        controller._reset_mask.copy_(reset_mask)
        self._prev_motor_torque = memory
        self._last_control = self._last_control.index_copy(0, ids, torque[ids])
        self._reset_refresh_ids = None
        return self._last_control

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = torch.arange(self._num_envs, device=self._device)
        if env_ids is not None:
            ids = ids[env_ids]
        self._reset_position_targets[ids] = self.entity.data.default_joint_pos[ids[:, None], self.target_ids]
        if self._reset_refresh_ids is not None:
            ids = torch.cat((self._reset_refresh_ids, ids)).unique()
        self._reset_refresh_ids = ids


@dataclass(kw_only=True)
class ResetIsolatedFittedActuatorCfg(FittedBamActuatorCfg):
    def build(self, entity, target_ids, target_names):
        parameters = json.loads(Path(self.json_path).read_text())
        if parameters['actuator'] != 'servo_p' or self.backlash_total_deg != 0.:
            raise ValueError('Reset isolation requires the calibrated P controller without gear play')
        with servo_actuator_registry(parameters):
            return ResetIsolatedFittedActuator(self, entity, target_ids, target_names)
