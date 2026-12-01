"""Wonderduck actuator model for CPU MuJoCo policy rehearsal.

The JSON defines BAM's M6 load-dependent friction model. This module owns only
the device-specific firmware PWM law needed to load that JSON in CPU rehearsal.
"""

from __future__ import annotations

import json

from mjlab_microduck.wonderduck.robot.resources import (
    BAM_CALIBRATION_PATH, BAM_DEFAULT_KP_FW, require_current_calibration,
)

import numpy as np
from bam.actuator import TorchBackend, VoltageControlledActuator
from bam.actuators import actuators
from bam.parameter import Parameter
from bam.testbench import Pendulum


# Calibration files use this BAM actuator tag; it is not the task name.
ACTUATOR_SCHEMA_NAME = "identified"
WONDERDUCK_PARAMS_PATH = BAM_CALIBRATION_PATH
WONDERDUCK_DEFAULT_KP_FW = BAM_DEFAULT_KP_FW
WONDERDUCK_DEFAULT_VIN = 7.7


class WonderduckActuator(VoltageControlledActuator):
    """Firmware control law shared by the wonderduck actuator model."""

    def __init__(self):
        super().__init__(
            Pendulum,
            vin=WONDERDUCK_DEFAULT_VIN,
            kp=WONDERDUCK_DEFAULT_KP_FW,
            error_gain=1.0,
            max_pwm=1.0,
        )

    def initialize(self) -> None:
        # Fitting bounds; the wonderduck JSON replaces them with measured values.
        self.model.max_friction_base = 0.08
        self.model.max_viscous_friction = 0.08
        self.model.kt = Parameter(0.6, 0.05, 2.5)
        self.model.R = Parameter(8.0, 0.1, 30.0)
        self.model.armature = Parameter(0.0003, 0.000001, 0.005)
        self.model.firmware_gain = Parameter(0.03625, 0.02, 0.06, optimize=False)
        self.model.minimum_pwm = Parameter(0.006, 0.0, 0.02, optimize=False)
        self.model.deadband_rad = Parameter(
            2 * 2 * np.pi / 4096, 0.0, 0.02, optimize=False
        )

    def get_extra_inertia(self) -> float:
        return self.model.armature.value

    def compute_control(self, q_target, q, dq, dt):
        """Apply firmware P gain, PWM floor and encoder deadband."""
        del dq, dt
        error = q_target - q
        if isinstance(self.backend, TorchBackend):
            import torch

            sign = torch.sign(error)
            outside_deadband = torch.abs(error) > self.model.deadband_rad.value
        else:
            sign = np.sign(error)
            outside_deadband = np.abs(error) > self.model.deadband_rad.value

        duty = self.model.firmware_gain.value * self.kp * error
        duty += self.model.minimum_pwm.value * sign
        duty *= outside_deadband
        self.duty_cycle = self.backend.clamp(duty, -self.max_pwm, self.max_pwm)
        return self.vin * self.duty_cycle


def register_wonderduck_actuator() -> None:
    """Register the schema-required custom actuator without replacing another."""
    registered = actuators.get(ACTUATOR_SCHEMA_NAME)
    if registered is None:
        actuators[ACTUATOR_SCHEMA_NAME] = WonderduckActuator
    elif registered is not WonderduckActuator:
        raise RuntimeError(
            f"BAM actuator schema {ACTUATOR_SCHEMA_NAME!r} is already registered by "
            f"{registered!r}; refusing to load an incompatible wonderduck model"
        )


def load_wonderduck_model(kp_fw: float, vin: float, max_current):
    """Load the wonderduck model with CPU simulation settings."""
    if max_current is not None:
        raise ValueError(
            "The Wonderduck model has no measured firmware current "
            "limit; omit --current-limit with --bam-profile identified"
        )

    from mjlab_microduck.wonderduck.fitted_control import load_fitted_model

    path = require_current_calibration(WONDERDUCK_PARAMS_PATH)
    model = load_fitted_model(json.loads(path.read_text()), vin)
    if model.name != "m6":
        raise RuntimeError(f"Expected M6 parameters, got {model.name!r}")
    model.actuator.kp = kp_fw
    model.actuator.vin = vin
    return model
