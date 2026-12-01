"""Observable completion of one leg excursion followed by sustained HOME balance."""
import math
import torch

LEG_INDICES = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
STATE_WIDTH = 5
CONTROL_PERIOD_S = .02
CONTACT_DEADLINE_S = 1.
HOME_DEADLINE_S = 1.
MAX_CONTROL_STEPS = 100  # Failed training ends; elapsed time never asserts deployment completion.
HOLD_STEPS = 1  # Measured return event; the separate strict acceptance still holds for1s.


def phase_value(elapsed):
    running = .01 / (1. + elapsed.clamp(0., MAX_CONTROL_STEPS) / 50.)
    return torch.where(elapsed < 0, .02, running)


def advance_completion(observation, state, hip_index=8):
    """State: elapsed frames, initial hip pitch, excursion seen, quiet frames, done.

    This observes motion, not ball contact. True contact remains a separately
    measured acceptance item. A quiet start cannot masquerade as a finished kick.
    """
    elapsed, initial, moved, hold, done = state.unbind(-1)
    initial = torch.where(elapsed == 0., observation[:, hip_index], initial)
    moved = (moved > .5) | ((observation[:, hip_index] - initial).abs() >= math.radians(15.))
    gravity = observation[:, 3:6]
    upright = -gravity[:, 2] >= math.cos(math.radians(5.)) * gravity.norm(dim=1).clamp_min(1e-6)
    quiet = (upright & (observation[:, :3].norm(dim=1) < .3)
             & (observation[:, 6:20].abs().amax(1) < math.radians(10.))
             & (observation[:, 20:34][:, LEG_INDICES].square().mean(1).sqrt() < .8))
    hold = torch.where(moved & quiet, hold + 1., 0.).clamp_max(HOLD_STEPS)
    done = (done > .5) | (hold >= HOLD_STEPS)
    return torch.stack(((elapsed + 1.).clamp_max(500.), initial, moved.float(), hold, done.float()), dim=1)


class CompletionExport(torch.nn.Module):
    def __init__(self, hip_index=8):
        super().__init__()
        self.hip_index = hip_index

    def forward(self, obs, h_in, c_in):
        state = h_in.reshape(1, STATE_WIDTH)
        phase = torch.where(state[:, 4] > .5, -.01, phase_value(state[:, 0]))
        conditioned = torch.cat((obs[:, :48], phase[:, None], torch.zeros_like(obs[:, 49:])), dim=1)
        return conditioned, advance_completion(obs, state, self.hip_index).reshape(1, 1, STATE_WIDTH), c_in * 0.
