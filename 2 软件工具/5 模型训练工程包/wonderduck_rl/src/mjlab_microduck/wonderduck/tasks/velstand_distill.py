"""PPO with the selected standing and walking ONNX teachers."""

import hashlib
import os
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO

from mjlab_microduck.tasks.distill import (
    _with_flat,
    body_frame_masks,
    expert_input,
    fallen_mask_from_obs,
    turn_in_place_mask,
)
from .onnx_teacher import OnnxTeacher


class PpoWithExpertBc(PPO):
    """Apply PPO and then clone the appropriate teacher on sampled states."""

    def __init__(self, actor, critic, storage, *args, bc_cfg, **kwargs):
        super().__init__(actor, critic, storage, *args, **kwargs)
        self.bc_cfg = bc_cfg
        if (bc_cfg.get('anchor_max_ang_vel') is not None
                or bc_cfg.get('catch_recent_fall_s') is not None
                or bc_cfg.get('anchor_yaw_remap') is not None
                or bc_cfg.get('expert_mask_cols')):
            raise ValueError('The selected teacher routing configuration has changed')

        def teacher(prefix):
            path = Path(bc_cfg[prefix + 'checkpoint_path'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != bc_cfg[prefix + 'checkpoint_sha256']:
                raise ValueError(f'Teacher SHA256 mismatch: {path}')
            with torch.random.fork_rng(devices=[]):
                result = OnnxTeacher(path, actor.obs_groups, bc_cfg['joint_contract'])
            return result.to(self.device)

        self.expert = teacher('')
        self.anchor = teacher('anchor_')
        self.bc_optimizer = torch.optim.Adam(self.actor.parameters(), lr=bc_cfg['learning_rate'])

    def _bc_update(self):
        cfg = self.bc_cfg
        obs = self.storage.observations.flatten(0, 1)
        groups = list(self.actor.obs_groups)
        flat = torch.cat([obs[group] for group in groups], dim=-1)
        gravity = tuple(cfg['gravity_slice'])
        fallen = fallen_mask_from_obs(flat, gravity, cfg['gate_tilt_deg'])
        upright = ~fallen_mask_from_obs(flat, gravity, cfg['anchor_tilt_deg'])
        body_teach = torch.zeros_like(fallen)
        if cfg.get('body_slice') is not None:
            body_frames, body_teach = body_frame_masks(
                flat, tuple(cfg['twist_slice']), tuple(cfg['body_slice']),
                tuple(cfg['body_active_axes']), tuple(cfg['body_no_teacher_axes']))
            upright &= ~body_frames
            body_teach &= ~fallen
        turn_free = torch.zeros_like(fallen)
        if cfg.get('unanchor_turn_in_place'):
            turn_free = turn_in_place_mask(flat, tuple(cfg['twist_slice']))
            upright &= ~turn_free
        stats = {
            'expert_bc_fallen_frac': fallen.float().mean().item(),
            'expert_bc_anchor_frac': upright.float().mean().item(),
            'expert_bc_body_teach_frac': body_teach.float().mean().item(),
            'expert_bc_turn_free_frac': turn_free.float().mean().item(),
        }
        fallen |= body_teach
        if fallen.sum().item() < cfg['min_samples']:
            fallen = torch.zeros_like(fallen)
        indices = (fallen | upright).nonzero().flatten()
        if indices.numel() == 0:
            stats['expert_bc'] = 0.
            return stats
        obs, fallen = obs[indices], fallen[indices]
        weight = torch.where(fallen, torch.full_like(fallen, cfg['coef'], dtype=torch.float),
                             torch.full_like(fallen, cfg['anchor_coef'], dtype=torch.float))
        active = weight > 0.
        if not active.any():
            stats['expert_bc'] = 0.
            return stats
        obs, fallen, weight = obs[active], fallen[active], weight[active]
        n = weight.numel()
        with torch.no_grad():
            target = torch.zeros(n, self.storage.actions.shape[-1], device=self.device)
            if fallen.any():
                inputs = obs[fallen].clone()
                values = torch.cat([inputs[group] for group in groups], dim=-1)
                values = expert_input(values, tuple(cfg['twist_slice']))
                target[fallen] = self.expert(_with_flat(inputs, groups, values))
            if (~fallen).any():
                target[~fallen] = self.anchor(obs[~fallen])

        total = 0.
        steps = 0
        if self.is_multi_gpu:
            steps_per_rank = max(1, cfg['epochs'] * cfg['mini_batches'])
            batch_size = max(cfg['min_mini_batch'], (n + cfg['mini_batches'] - 1) // cfg['mini_batches'])
            perm = torch.randperm(n, device=self.device) if n else None
            selections = (perm[(torch.arange(batch_size, device=self.device) + i * batch_size) % n]
                          for i in range(steps_per_rank))
        else:
            batch_count = min(cfg['mini_batches'], max(1, n // cfg['min_mini_batch']))
            selections = (batch for _ in range(cfg['epochs'])
                          for batch in torch.randperm(n, device=self.device).tensor_split(batch_count))
        for selected in selections:
            prediction = self.actor(obs[selected])
            loss = (weight[selected] * (prediction - target[selected]).square().mean(dim=1)).mean()
            self.bc_optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.bc_optimizer.step()
            total += loss.item()
            steps += 1
        stats['expert_bc'] = total / max(steps, 1)
        return stats

    def update(self):
        stats = super().update()
        stats.update(self._bc_update())
        return stats

    def save(self):
        state = super().save()
        state['bc_optimizer_state_dict'] = self.bc_optimizer.state_dict()
        state['bc_teacher_identity'] = {key: self.bc_cfg[key] for key in (
            'checkpoint_sha256', 'anchor_checkpoint_sha256', 'joint_contract')}
        return state

    def load(self, state, load_cfg=None, strict=True):
        if load_cfg is None or load_cfg.get('optimizer'):
            if 'bc_optimizer_state_dict' not in state:
                if os.environ.get('MICRODUCK_WARM_START') != '1':
                    raise ValueError('Velocity initialization requires MICRODUCK_WARM_START=1')
            else:
                expected = {key: self.bc_cfg[key] for key in (
                    'checkpoint_sha256', 'anchor_checkpoint_sha256', 'joint_contract')}
                if state.get('bc_teacher_identity') != expected:
                    raise ValueError('Resuming requires the same teacher pair and joint contract')
                self.bc_optimizer.load_state_dict(state['bc_optimizer_state_dict'])
        return super().load(state, load_cfg, strict)
