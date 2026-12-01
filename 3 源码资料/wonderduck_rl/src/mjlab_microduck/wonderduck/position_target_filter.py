"""Policy-period position filtering matching the deployed host controller."""

from dataclasses import dataclass, fields
import math

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg


def quantize_position_targets(targets, *, floor, clamp):
    """Convert array goals through HX counts using the supplied array operations."""
    counts = clamp(floor(4096 * (math.pi - targets) / math.tau + .5), 0, 4095)
    return math.pi - counts * math.tau / 4096


class FilteredJointPositionAction(JointPositionAction):
    """Filter absolute goals once per action while retaining raw action history."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not math.isfinite(cfg.output_lowpass_alpha) or not 0. < cfg.output_lowpass_alpha <= 1.:
            raise ValueError('Position target lowpass alpha must be in (0,1]')
        self._previous_target = torch.zeros_like(self._processed_actions)
        self._filter_initialized = torch.zeros(
            (self.num_envs, 1), dtype=torch.bool, device=self.device)

    def process_actions(self, actions):
        # Host filtering precedes safety clipping. Its retained target is the
        # unclipped goal; previous-action observations retain the raw network output.
        self._raw_actions[:] = actions
        target = self._raw_actions * self._scale + self._offset
        alpha = self.cfg.output_lowpass_alpha
        filtered = alpha * target + (1. - alpha) * self._previous_target
        self._previous_target.copy_(torch.where(self._filter_initialized, filtered, target))
        self._filter_initialized.fill_(True)
        self._processed_actions = self._previous_target.clone()
        if self.cfg.clip is not None:
            self._processed_actions.clamp_(min=self._clip[:, :, 0], max=self._clip[:, :, 1])
        limits = self._entity.data.joint_pos_limits[:, self._target_ids]
        safe = self._processed_actions.clamp(min=limits[..., 0], max=limits[..., 1])
        self._processed_actions = quantize_position_targets(
            safe.double(), floor=torch.floor, clamp=torch.clamp,
        ).to(self._previous_target.dtype)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._filter_initialized[env_ids] = False
        self._previous_target[env_ids] = 0.


@dataclass(kw_only=True)
class FilteredJointPositionActionCfg(JointPositionActionCfg):
    output_lowpass_alpha: float = .6

    def build(self, env):
        return FilteredJointPositionAction(self, env)


def configure_position_target_filter(cfg):
    """Use the final hardware coefficient for every SitStand training stage."""
    previous = cfg.actions['joint_pos']
    if type(previous) is not JointPositionActionCfg:
        raise ValueError('Position filtering requires the standard joint position action')
    cfg.actions['joint_pos'] = FilteredJointPositionActionCfg(**{
        field.name: getattr(previous, field.name) for field in fields(previous) if field.init})
