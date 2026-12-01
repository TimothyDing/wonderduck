"""Tracking tolerance curriculum."""
import os

import torch


def refinement_steps(*, play, default_start_iteration, duration_iterations):
    """Choose a manually postponable start on the saved control-step clock."""
    if play:
        return dict(refinement_start_step=-1, refinement_end_step=0)
    raw = os.environ.get('TRAINING_REFINEMENT_START_ITERATION')
    start = default_start_iteration if raw is None else int(raw)
    if start < 0 or duration_iterations <= 0:
        raise ValueError('Refinement iterations must be nonnegative with a positive duration')
    return dict(refinement_start_step=start * 24,
                refinement_end_step=(start + duration_iterations) * 24)


def refinement_fraction(env, start_step, end_step):
    """Fade an additional objective using the saved control-step clock."""
    if end_step <= start_step:
        raise ValueError("Refinement end must follow its start")
    return min(1., max(0., (env.common_step_counter - start_step) / (end_step - start_step)))

def tracking_tolerance_curriculum(env, env_ids, reward_name, param_stages):
    """Tighten the live tracking tolerance after coarse motion can be learned."""
    del env_ids
    term = env.reward_manager.get_term_cfg(reward_name)
    for stage in param_stages:
        if env.common_step_counter >= stage["step"]:
            term.params.update(stage["params"])
    return torch.tensor(term.params["std"], device=env.device)
