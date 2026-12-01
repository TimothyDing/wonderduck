"""GPU actuator matching the calibrated PD law and canonical CPU M6 friction."""

from dataclasses import dataclass, fields, replace
import hashlib
import json
import math
from pathlib import Path

import torch

from mjlab_microduck.wonderduck.actuator.friction_dr_bam import (
    FrictionDRBamActuator, FrictionDRBamActuatorCfg, BacklashEncoderBamActuator,
)
from mjlab_microduck.wonderduck.fitted_control import (
    DELAY_STEPS, validate_actuator_parameters, register_fitted_actuator,
    calibration_firmware, CalibratedServoActuator,
    SlewServoActuator, servo_actuator_registry,
)


class FittedBamActuator(FrictionDRBamActuator):
    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        if isinstance(self._bam_model.actuator, SlewServoActuator):
            self._bam_model.actuator.prepare_state(torch.zeros_like(self._prev_motor_torque))

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if isinstance(self._bam_model.actuator, SlewServoActuator):
            self._bam_model.actuator.reset(env_ids)

    def _compute_friction_budget(self, motor_torque, external_torque, stribeck_coeff):
        bam = self._bam_model
        motor, external = torch.abs(motor_torque), torch.abs(external_torque)
        friction = (bam.friction_base.value + stribeck_coeff * bam.friction_stribeck.value
                    + torch.abs(external_torque * bam.load_friction_external.value
                                - motor_torque * bam.load_friction_motor.value)
                    + stribeck_coeff * torch.abs(
                        external_torque * bam.load_friction_external_stribeck.value
                        - motor_torque * bam.load_friction_motor_stribeck.value))
        quadratic = ((motor > external) * bam.load_friction_external_quad.value * external**2
                     + (external > motor) * bam.load_friction_motor_quad.value * motor**2)
        friction += stribeck_coeff * quadratic * (torch.sign(external_torque) != torch.sign(motor_torque))
        return friction * self.friction_scale


@dataclass(kw_only=True)
class FittedBamActuatorCfg(FrictionDRBamActuatorCfg):
    def build(self, entity, target_ids, target_names):
        parameters = json.loads(Path(self.json_path).read_text())
        if parameters['actuator'] == 'servo_p':
            with servo_actuator_registry(parameters):
                return FittedBamActuator(self, entity, target_ids, target_names)
        else:
            register_fitted_actuator()
        return FittedBamActuator(self, entity, target_ids, target_names)


class FittedBacklashBamActuator(BacklashEncoderBamActuator, FittedBamActuator):
    """Output encoder PD feedback with unchanged motor EMF and M6 friction."""

    def get_command(self, data):
        cmd = super().get_command(data)
        self._encoder_velocity = (cmd.vel
            + data.joint_vel[:, self._backlash_joint_ids] * self._backlash_mask)
        return cmd

    def compute(self, cmd):
        actuator = self._bam_model.actuator
        if isinstance(actuator, CalibratedServoActuator):
            # BAM005 is pure P: encoder position is already handled above;
            # it has no output-velocity D feedback to install.
            return super().compute(cmd)
        actuator.set_feedback_velocity(self._encoder_velocity * self.kd_scale)
        try:
            return super().compute(cmd)
        finally:
            actuator.set_feedback_velocity(None)


@dataclass(kw_only=True)
class FittedBacklashBamActuatorCfg(FittedBamActuatorCfg):
    def build(self, entity, target_ids, target_names):
        parameters = json.loads(Path(self.json_path).read_text())
        if parameters['actuator'] == 'servo_p':
            with servo_actuator_registry(parameters):
                return FittedBacklashBamActuator(self, entity, target_ids, target_names)
        else:
            register_fitted_actuator()
        return FittedBacklashBamActuator(self, entity, target_ids, target_names)


def configure_calibration(env, parameters_path, delay_mode, *, backlash_total_deg=0.):
    robot = env.scene.entities['robot']
    factory = getattr(robot.spec_fn, 'base_spec_fn', robot.spec_fn)
    if getattr(factory, '__module__', None) == 'mjlab_microduck.wonderduck.robot.wonderduck_constants':
        from mjlab_microduck.wonderduck.robot.resources import require_current_calibration

        parameters_path = require_current_calibration(parameters_path)
    value = validate_actuator_parameters(json.loads(Path(parameters_path).read_text()))
    fitted = value['actuator'] in ('fitted_pd', 'servo_p')
    if fitted and value['actuator'] != 'servo_p':
        register_fitted_actuator()
    elif not fitted:
        from mjlab_microduck.wonderduck.cpu_actuator import register_wonderduck_actuator

        register_wonderduck_actuator()
    if not math.isclose(env.sim.mujoco.timestep, .005, rel_tol=0., abs_tol=1e-12):
        raise ValueError('Delay comparison requires the verified 5ms physics timestep')
    if delay_mode not in DELAY_STEPS:
        raise ValueError('Actuator delay mode must be current, official or combined')
    lags = DELAY_STEPS[delay_mode]
    original, = robot.articulation.actuators
    config_class = FittedBamActuatorCfg if fitted else FrictionDRBamActuatorCfg
    cfg = config_class(**{
        field.name: getattr(original, field.name) for field in fields(original) if field.init})
    firmware = calibration_firmware(value)
    cfg = replace(cfg, json_path=str(Path(parameters_path).resolve()), kp_fw=firmware['kp'],
                  delay_min_lag=lags[0], delay_max_lag=lags[1])
    robot.articulation = replace(robot.articulation, actuators=(cfg,))
    result = dict(path=cfg.json_path, sha256=hashlib.sha256(Path(cfg.json_path).read_bytes()).hexdigest(),
                delay_mode=delay_mode, delay_steps=lags, fitted_delay_s=value['command_delay'],
                firmware=firmware, q_offset_applied=False)
    if backlash_total_deg:
        from mjlab_microduck.wonderduck.robot.gear_play import configure_gear_play

        result['gear_play'] = configure_gear_play(env, backlash_total_deg)
    return result
