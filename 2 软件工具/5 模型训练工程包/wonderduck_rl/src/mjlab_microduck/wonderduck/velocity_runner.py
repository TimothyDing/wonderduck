"""Velocity learning with the retained stop and slow-lateral sample weights."""

from .runner import WonderduckOnPolicyRunner
from .tasks.velocity.priority import BalancedLearningPriority


class VelocityRunner(WonderduckOnPolicyRunner):
    def learn(self, *args, **kwargs):
        priority = BalancedLearningPriority(self.alg, self.env.unwrapped)
        priority.install()
        try:
            return super().learn(*args, **kwargs)
        finally:
            priority.restore()
