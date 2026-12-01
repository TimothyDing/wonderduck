"""Restore the full walking state before training the combined task."""

from copy import deepcopy
import math
import os

import torch
from tensordict import TensorDict
from mjlab.rl.runner import MjlabOnPolicyRunner

from .runner import WonderduckOnPolicyRunner


class VelStandRunner(WonderduckOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device='cpu', **kwargs):
        if not train_cfg.get('resume') and not os.environ.get('MICRODUCK_INIT_CHECKPOINT'):
            raise ValueError('VelStand requires a complete matching Velocity checkpoint')
        bc = train_cfg['algorithm']['bc_cfg']
        bc['joint_contract'] = self._robot_joint_contract(env.unwrapped.scene['robot'])
        super().__init__(env, train_cfg, log_dir, device, **kwargs)

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if (saved.get('infos') or {}).get('joint_contract') != self._joint_contract():
            raise ValueError('Checkpoint joint names or HOME differ from the current robot')
        warm_start = 'bc_optimizer_state_dict' not in saved
        if warm_start:
            if os.environ.get('MICRODUCK_WARM_START') != '1':
                raise ValueError('Velocity initialization requires MICRODUCK_WARM_START=1')
            if load_cfg is not None and not all(
                    load_cfg.get(key) for key in ('actor', 'critic', 'optimizer', 'iteration')):
                raise ValueError('Velocity initialization requires the complete learning state')
            if saved['infos']['env_state']['common_step_counter'] != (saved['iter'] + 1) * 24:
                raise ValueError('Velocity checkpoint does not have a complete learning boundary')
            if not saved['optimizer_state_dict']['state']:
                raise ValueError('Velocity initialization requires the PPO optimizer state')
            sections = (saved['actor_state_dict'], saved['critic_state_dict'],
                        *saved['optimizer_state_dict']['state'].values())
            if any(not torch.isfinite(value).all() for section in sections
                   for value in section.values() if isinstance(value, torch.Tensor)):
                raise ValueError('Velocity checkpoint contains non-finite learning state')
            actor = deepcopy(self.alg.actor)
            actor.load_state_dict(saved['actor_state_dict'], strict=True)
            actor.eval()
            generator = torch.Generator(device=self.device).manual_seed(42)
            inputs = TensorDict({'actor': torch.randn(32, 61, generator=generator, device=self.device)},
                                batch_size=[32], device=self.device)
            with torch.no_grad():
                if not torch.allclose(actor(inputs), self.alg.anchor(inputs), atol=2.e-5, rtol=1.e-5):
                    raise ValueError('Velocity checkpoint and walking teacher do not match')
        elif os.environ.get('MICRODUCK_WARM_START') == '1':
            raise ValueError('A VelStand continuation must retain its existing training clocks')

        rates = {group['lr'] for group in saved['optimizer_state_dict']['param_groups']}
        if len(rates) != 1 or not all(math.isfinite(rate) and rate > 0. for rate in rates):
            raise ValueError('Checkpoint has inconsistent optimizer learning rates')
        infos = MjlabOnPolicyRunner.load(
            self, path, load_cfg=load_cfg, strict=strict,
            map_location=map_location if map_location is not None else self.device)
        self.alg.learning_rate = rates.pop()
        self.current_learning_iteration = 0 if warm_start else saved['iter'] + 1
        if warm_start and (self.env.unwrapped.common_step_counter != 0
                           or self.alg.bc_optimizer.state_dict()['state']):
            raise ValueError('Velocity transfer must restart the clock and BC optimizer')
        self.env.reset()
        return infos
