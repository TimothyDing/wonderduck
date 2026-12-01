"""PPO sample weighting for requested stops and slow lateral commands."""
import math
import torch

CONTRACT = dict(window_s=1.2, initial_factor=1., mature_factor=2.,
                begin_iteration=5000, end_iteration=15000, steps_per_iteration=24,
                rollout_mean_weight=1., actor_critic_inputs_unchanged=True,
                gae_returns_normalization_rewards_and_sampling_unchanged=True,
                mirror_and_entropy_coefficients_unchanged=True)
KEY = 'stop_learning_priority'


def factor(control_steps):
    if type(control_steps) is not int or control_steps < 0:
        raise ValueError('Require the actual nonnegative control clock')
    stage = (control_steps/CONTRACT['steps_per_iteration']-CONTRACT['begin_iteration'])/(
        CONTRACT['end_iteration']-CONTRACT['begin_iteration'])
    return 1.+min(1., max(0., stage))

class StopSamples:
    """Own the stopping clock; read commands without changing their sampler."""

    def __init__(self, env):
        self.window_steps = math.ceil(CONTRACT['window_s']/env.step_dt)
        self.previous_moving = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.remaining = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def measure(self, env):
        reset = env.episode_length_buf.eq(0)
        self.previous_moving &= ~reset
        self.remaining = torch.where(reset, 0, self.remaining)
        target = env.command_manager.get_term('twist').target_command
        moving = target.ne(0.).any(1)
        released = self.previous_moving & ~moving
        self.remaining = torch.where(moving, 0,
            torch.where(released, self.window_steps, self.remaining))
        active = ~moving & self.remaining.gt(0)
        self.remaining = (self.remaining-1).clamp_min(0)
        self.previous_moving.copy_(moving)
        return active

class LearningPriority:
    """Attach weights only while the original minibatch iterator is consumed."""

    def __init__(self, algorithm, env):
        self.algorithm, self.env = algorithm, env
        self.samples = StopSamples(env)
        st = algorithm.storage
        self.weights = torch.ones(st.num_transitions_per_env, env.num_envs, 1, device=env.device)
        self.original_act, self.original_update = algorithm.act, algorithm.update

    def act(self, observations):
        st = self.algorithm.storage
        active = self.samples.measure(self.env)
        current = factor(int(self.env.common_step_counter))
        self.weights[st.step, :, 0] = 1.+(current-1.)*active
        return self.original_act(observations)

    def update(self, *args, **kwargs):
        st = self.algorithm.storage
        if st.step != st.num_transitions_per_env or KEY in st.observations.keys():
            raise ValueError('Require exactly one complete original PPO rollout')
        weights = self.weights/self.weights.mean()
        st.observations.set(KEY, weights)
        original = st.mini_batch_generator

        def batches(*batch_args, **batch_kwargs):
            for batch in original(*batch_args, **batch_kwargs):
                weight = batch.observations[KEY]
                batch.observations = batch.observations.exclude(KEY)
                batch.advantages = batch.advantages*weight
                yield batch

        st.mini_batch_generator = batches
        self.env.extras['log'].update({
            'Metrics/ppo_stop_priority_factor': factor(int(self.env.common_step_counter)),
            'Metrics/ppo_stop_priority_active_fraction': self.weights.gt(1.).float().mean(),
            'Metrics/ppo_stop_priority_normalized_weight_mean': weights.mean()})
        try:
            return self.original_update(*args, **kwargs)
        finally:
            st.mini_batch_generator = original
            st.observations.del_(KEY)

    def install(self):
        self.algorithm.act, self.algorithm.update = self.act, self.update

    def restore(self):
        self.algorithm.act, self.algorithm.update = self.original_act, self.original_update

def low_lateral(target):
    return (target[:, 0].eq(0.) & target[:, 2].eq(0.)
            & target[:, 1].abs().ge(.05) & target[:, 1].abs().le(.15))

class BalancedLearningPriority(LearningPriority):
    def __init__(self, algorithm, env, low_factor=2.):
        super().__init__(algorithm, env)
        if low_factor not in (1., 2.):
            raise ValueError('Use the reviewed factor2 or exact factor1 equivalence control')
        self.low_factor = low_factor
        self.low_samples = torch.zeros_like(self.weights, dtype=torch.bool)
        self.stop_samples = torch.zeros_like(self.weights, dtype=torch.bool)

    def act(self, observations):
        step = self.algorithm.storage.step
        action = super().act(observations)
        low = low_lateral(self.env.command_manager.get_term('twist').target_command)
        self.low_samples[step, :, 0] = low
        self.stop_samples[step, :, 0] = self.weights[step, :, 0].gt(1.)
        if (low & self.stop_samples[step, :, 0]).any():
            raise ValueError('A moving lateral request cannot be a stopping transition')
        current = 1.+(self.low_factor-1.)*(factor(int(self.env.common_step_counter))-1.)
        self.weights[step, :, 0] *= 1.+(current-1.)*low.float()
        return action

    def update(self, *args, **kwargs):
        result = super().update(*args, **kwargs)
        self.env.extras['log'].update({
            'Metrics/ppo_stop_priority_active_fraction': self.stop_samples.float().mean(),
            'Metrics/ppo_low_lateral_priority_active_fraction': self.low_samples.float().mean(),
            'Metrics/ppo_low_lateral_priority_factor':
                1.+(self.low_factor-1.)*(factor(int(self.env.common_step_counter))-1.),
            'Metrics/ppo_combined_priority_normalized_weight_mean':
                (self.weights/self.weights.mean()).mean()})
        return result
