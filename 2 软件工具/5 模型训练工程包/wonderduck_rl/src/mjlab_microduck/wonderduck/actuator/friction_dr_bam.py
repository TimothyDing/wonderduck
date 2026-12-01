"""Extend the official BAM actuator with the recorded command history."""

from dataclasses import dataclass

from mjlab_microduck.actuator.friction_dr_bam import (
    BacklashEncoderBamActuator as OfficialBacklashEncoderBamActuator,
    FrictionDRBamActuator as OfficialFrictionDRBamActuator,
    FrictionDRBamActuatorCfg as OfficialFrictionDRBamActuatorCfg,
)
from mjlab_microduck.wonderduck.actuator.command_history import CommandDelay


class FrictionDRBamActuator(OfficialFrictionDRBamActuator):
    """Keep the recorded command delay and reset-boundary motor state."""

    def _init_delay_buffer(self, num_envs: int, device: str) -> None:
        if not self.has_delay:
            return
        if self.command_field is None:
            raise ValueError("An actuator command field is required for delay simulation")
        self._delay_buffer = CommandDelay(
            min_lag=self.cfg.delay_min_lag,
            max_lag=self.cfg.delay_max_lag,
            batch_size=num_envs,
            device=device,
            hold_prob=self.cfg.delay_hold_prob,
            update_period=self.cfg.delay_update_period,
            per_env_phase=self.cfg.delay_per_env_phase,
        )

    def restore_entry_state(self, env_ids, *, target_history, previous_motor_torque) -> None:
        """Restore recorded commands and BAM load state at a reset boundary."""
        if self._delay_buffer is None or self._prev_motor_torque is None:
            raise RuntimeError("Entry restoration requires initialized delayed BAM actuators")
        expected = (len(env_ids), len(self.target_ids))
        if previous_motor_torque.shape != expected:
            raise ValueError("Recorded motor torque must match the selected actuator rows")
        self._delay_buffer.restore_rows(target_history, env_ids)
        self._prev_motor_torque[env_ids] = previous_motor_torque


@dataclass(kw_only=True)
class FrictionDRBamActuatorCfg(OfficialFrictionDRBamActuatorCfg):
    backlash_total_deg: float = 0.

    def build(self, entity, target_ids, target_names) -> FrictionDRBamActuator:
        return FrictionDRBamActuator(self, entity, target_ids, target_names)


class BacklashEncoderBamActuator(OfficialBacklashEncoderBamActuator, FrictionDRBamActuator):
    """Combine the official encoder feedback with the recorded command delay."""


@dataclass(kw_only=True)
class BacklashEncoderBamActuatorCfg(FrictionDRBamActuatorCfg):
    def build(self, entity, target_ids, target_names) -> BacklashEncoderBamActuator:
        return BacklashEncoderBamActuator(self, entity, target_ids, target_names)
