"""PPO credit only for the student's strike; frozen Stand controls both ends."""

from dataclasses import dataclass
from copy import deepcopy
import hashlib
import math
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg
from .kick_sequence import strike_mask

STAND_SHA256 = '8dcc645c6e83c3ad92952bc79a7fb014809c8194beb7995575e3a18706b36a10'
CLOCK_KEY = 'controlled_ppo_clock'


def _integer(value, label):
    if type(value) is not int or value < 0:
        raise ValueError('Require a nonnegative integer: ' + label)
    return value


def _adam_step(state):
    value = state['step']
    if isinstance(value, torch.Tensor):
        if value.numel() != 1 or value.dtype == torch.bool:
            raise ValueError('Adam step must be a scalar integer clock')
        value = float(value)
    elif type(value) not in (int, float):
        raise ValueError('Adam step must be a scalar integer clock')
    if not math.isfinite(value) or value < 0 or int(value) != value:
        raise ValueError('Adam step must be a finite nonnegative integer')
    return int(value)


def _saved_parameters(saved):
    parameters = [(role + '.' + name, value) for role in ('actor', 'critic')
                  for name, value in saved[role + '_state_dict'].items()
                  if not name.startswith('obs_normalizer.')]
    if (not parameters or any(not isinstance(value, torch.Tensor) for _, value in parameters)
            or not any(name.startswith('actor.') for name, _ in parameters)
            or not any(name.startswith('critic.') for name, _ in parameters)):
        raise ValueError('Controlled PPO requires independent model parameter states')
    ids = [identity for group in saved['optimizer_state_dict']['param_groups'] for identity in group['params']]
    if (len(ids) != len(parameters) or len(ids) != len(set(ids))
            or any(type(identity) is not int or identity < 0 for identity in ids)):
        raise ValueError('Controlled PPO optimizer parameter binding differs')
    return [(identity, name, value) for identity, (name, value) in zip(ids, parameters, strict=True)]


def inspect_controlled_optimizer_clock(saved, completed, steps_per_update):
    """Verify real per-role Adam clocks without constructing a policy or env."""
    _integer(completed, 'completed updates')
    if type(steps_per_update) is not int or steps_per_update <= 0:
        raise ValueError('Controlled PPO needs a positive number of minibatches per update')
    clock = saved[CLOCK_KEY]
    fields = {'schema', 'anchor_completed_updates', 'steps_per_update', 'parameters',
              'actor_minibatches', 'critic_minibatches', 'teacher_only_minibatches'}
    if set(clock) != fields or type(clock['schema']) is not int or clock['schema'] != 1:
        raise ValueError('Controlled PPO clock schema differs')
    for name in ('anchor_completed_updates', 'actor_minibatches', 'critic_minibatches', 'teacher_only_minibatches'):
        _integer(clock[name], name)
    if (clock['steps_per_update'] != steps_per_update or type(clock['steps_per_update']) is not int
            or completed < clock['anchor_completed_updates']
            or clock['critic_minibatches'] != (completed - clock['anchor_completed_updates']) * steps_per_update
            or clock['actor_minibatches'] + clock['teacher_only_minibatches'] != clock['critic_minibatches']):
        raise ValueError('Controlled PPO completed/owned minibatch clocks differ')
    bindings = _saved_parameters(saved)
    if len(clock['parameters']) != len(bindings):
        raise ValueError('Controlled PPO clock parameter count differs')
    states = saved['optimizer_state_dict']['state']
    if not set(states).issubset({identity for identity, _, _ in bindings}):
        raise ValueError('Controlled PPO has an unbound Adam state')
    role_steps = {'actor': {}, 'critic': {}}
    for item, (identity, name, parameter) in zip(clock['parameters'], bindings, strict=True):
        if (set(item) != {'id', 'name', 'anchor_step'} or item['id'] != identity
                or type(item['id']) is not int or item['name'] != name):
            raise ValueError('Controlled PPO named parameter/optimizer binding differs')
        anchor = _integer(item['anchor_step'], 'parameter anchor step')
        if anchor != clock['anchor_completed_updates'] * steps_per_update:
            raise ValueError('Controlled PPO parameter anchor is not the original complete native clock')
        role = name.split('.', 1)[0]
        expected = anchor + clock[role + '_minibatches']
        state = states.get(identity)
        if state is None:
            if expected != 0:
                raise ValueError('Controlled PPO is missing an advanced Adam state')
            actual = 0
        else:
            if not {'step', 'exp_avg', 'exp_avg_sq'}.issubset(state):
                raise ValueError('Controlled PPO is missing Adam moments')
            actual = _adam_step(state)
            if any(not isinstance(state[key], torch.Tensor)
                    or state[key].shape != parameter.shape or state[key].dtype != parameter.dtype
                    or not bool(torch.isfinite(state[key]).all()) for key in ('exp_avg', 'exp_avg_sq')):
                raise ValueError('Controlled PPO Adam moments do not match the named model parameter')
        if actual != expected:
            raise ValueError('Controlled PPO actual Adam parameter clock differs: ' + name)
        role_steps[role][name] = actual
    return dict(anchor_completed_updates=clock['anchor_completed_updates'], completed_updates=completed,
        steps_per_update=steps_per_update, actor_minibatches=clock['actor_minibatches'],
        critic_minibatches=clock['critic_minibatches'], teacher_only_minibatches=clock['teacher_only_minibatches'],
        actual_parameter_steps=role_steps)


@dataclass
class SequencePpoCfg(PpoWithSymmetryCfg):
    stand_policy: str = ''
    stand_sha256: str = ''


def masked_mean(values, mask):
    weight = mask.to(values.dtype)
    return (values * weight).sum() / weight.sum().clamp_min(1.)


class SequencePpo(PPO):
    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        from .onnx_teacher import OnnxTeacher
        from ..runner import WonderduckOnPolicyRunner
        alg = PPO.construct_algorithm(obs, env, cfg, device)
        contract = WonderduckOnPolicyRunner._robot_joint_contract(env.unwrapped.scene['robot'])
        alg.stand = OnnxTeacher(alg.stand_path, ('actor',), contract).to(device)
        return alg

    def __init__(self, *args, stand_policy, stand_sha256, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.symmetry or self.rnd or self.is_multi_gpu or self.actor.is_recurrent
                or self.critic.is_recurrent or self.normalize_advantage_per_mini_batch):
            raise ValueError('Sequence PPO requires the independent feedforward kick configuration')
        self.stand_path = Path(stand_policy)
        if hashlib.sha256(self.stand_path.read_bytes()).hexdigest() != stand_sha256:
            raise ValueError('Frozen Stand handoff identity changed')

    def student_mask(self, observations):
        """Identify executed student actions; derived controllers own their gate."""
        return strike_mask(observations['actor'][..., 48])

    def _student_mask(self, observations):
        active = self.student_mask(observations)
        if (not isinstance(active, torch.Tensor) or active.dtype != torch.bool
                or active.shape != observations['actor'].shape[:-1]):
            raise ValueError('Student ownership must be a boolean per actual observation row')
        return active

    def _step_snapshot(self):
        result = {}
        for role in ('actor', 'critic'):
            for name, parameter in getattr(self, role).named_parameters():
                state = self.optimizer.state.get(parameter)
                result[role + '.' + name] = _adam_step(state) if state else 0
        return result

    def _ensure_clock(self):
        if not hasattr(self, '_controlled_clock'):
            if self.optimizer.state:
                raise ValueError('An advanced optimizer needs an explicitly loaded complete clock anchor')
            state = PPO.save(self)
            actor = {id(parameter) for parameter in self.actor.parameters()}
            critic = {id(parameter) for parameter in self.critic.parameters()}
            if actor & critic:
                raise ValueError('Student and critic parameters must be independent')
            ordered = [parameter for group in self.optimizer.param_groups for parameter in group['params']]
            named = dict((id(parameter), role + '.' + name) for role in ('actor', 'critic')
                         for name, parameter in getattr(self, role).named_parameters())
            bindings = _saved_parameters(state)
            if any(named[id(parameter)] != name for parameter, (_, name, _) in zip(ordered, bindings, strict=True)):
                raise ValueError('Controlled PPO model/optimizer order differs')
            self._controlled_clock = dict(schema=1, anchor_completed_updates=0,
                steps_per_update=self.num_mini_batches * self.num_learning_epochs,
                parameters=[dict(id=identity, name=name, anchor_step=0) for identity, name, _ in bindings],
                actor_minibatches=0, critic_minibatches=0, teacher_only_minibatches=0)

    def _record_step(self, active, before):
        after = self._step_snapshot()
        changes = {role: {after[name] - step for name, step in before.items() if name.startswith(role + '.')}
                   for role in ('actor', 'critic')}
        if changes == {'actor': {0}, 'critic': {0}}:
            return  # A read-only backward diagnostic intercepted the actual Adam step.
        if changes != {'actor': {int(active)}, 'critic': {1}}:
            raise ValueError('Actual controlled Adam step differs from executed student ownership')
        self._controlled_clock['critic_minibatches'] += 1
        self._controlled_clock['actor_minibatches'] += int(active)
        self._controlled_clock['teacher_only_minibatches'] += int(not active)

    def save(self):
        self._ensure_clock()
        saved = PPO.save(self)
        saved[CLOCK_KEY] = deepcopy(self._controlled_clock)
        steps = self.num_mini_batches * self.num_learning_epochs
        if self._controlled_clock['critic_minibatches'] % steps:
            raise ValueError('Controlled PPO save requires a complete update boundary')
        completed = self._controlled_clock['anchor_completed_updates'] + self._controlled_clock['critic_minibatches'] // steps
        inspect_controlled_optimizer_clock(saved, completed, steps)
        return saved

    def load(self, loaded_dict, load_cfg=None, strict=True):
        complete = load_cfg is None or all(load_cfg.get(key) is True
            for key in ('actor', 'critic', 'optimizer', 'iteration'))
        if not complete:
            # The existing kick warm_start loads only the Actor into a fresh
            # Critic/Adam. It is initialization at update zero, never a resume.
            if self.optimizer.state or load_cfg.get('optimizer') or load_cfg.get('iteration'):
                raise ValueError('Partial model initialization requires a fresh optimizer and iteration zero')
            result = super().load(loaded_dict, load_cfg, strict)
            if hasattr(self, '_controlled_clock'):
                del self._controlled_clock
            self._ensure_clock()
            return result
        if not strict:
            raise ValueError('Controlled PPO requires a strict complete Actor/Critic/optimizer/iteration resume')
        steps = self.num_mini_batches * self.num_learning_epochs
        source = dict(loaded_dict)
        if CLOCK_KEY in source:
            clock = deepcopy(source[CLOCK_KEY])
            if (type(clock.get('critic_minibatches')) is not int
                    or clock['critic_minibatches'] % steps):
                raise ValueError('Controlled PPO source is not a complete update boundary')
            completed = clock['anchor_completed_updates'] + clock['critic_minibatches'] // steps
            if 'iter' in source and source['iter'] + 1 != completed:
                raise ValueError('Controlled PPO source iteration differs from the actual Adam clocks')
        else:
            if type(source.get('iter')) is not int or source['iter'] < 0:
                raise ValueError('A legacy controlled PPO anchor requires the complete source iteration')
            completed = source['iter'] + 1
            bindings = _saved_parameters(source)
            states = source['optimizer_state_dict']['state']
            if set(states) != {identity for identity, _, _ in bindings} or any(
                    _adam_step(states[identity]) != completed * steps for identity, _, _ in bindings):
                raise ValueError('Legacy source Adam clocks are not a complete native learning boundary')
            clock = dict(schema=1, anchor_completed_updates=completed, steps_per_update=steps,
                parameters=[dict(id=identity, name=name, anchor_step=_adam_step(states[identity]))
                            for identity, name, _ in bindings],
                actor_minibatches=0, critic_minibatches=0, teacher_only_minibatches=0)
            source[CLOCK_KEY] = clock
        inspect_controlled_optimizer_clock(source, completed, steps)
        result = super().load(source, load_cfg, strict)
        self._controlled_clock = clock
        self.save()  # Verify the target's actual parameter binding after native restore.
        return result

    def act(self, obs):
        sampled = super().act(obs)
        flat = obs['actor']
        teacher_obs = flat.clone()
        teacher_obs[:, 48:] = 0.
        with torch.no_grad():
            stand = self.stand({'actor': teacher_obs})
        # Keep sampled student actions/log probabilities in PPO storage. Outside
        # its window the environment ignores that random variable, so its policy
        # gradient, entropy and KL must all be masked out, not labelled as Stand.
        return torch.where(self._student_mask(obs)[:, None], sampled, stand)

    def compute_returns(self, obs):
        super().compute_returns(obs)
        active = self._student_mask(self.storage.observations)[..., None]
        raw = self.storage.returns - self.storage.values
        mean = masked_mean(raw, active)
        variance = masked_mean((raw - mean).square(), active)
        self.storage.advantages = torch.where(active, (raw - mean) / (variance.sqrt() + 1.e-8), 0.)

    def update(self):
        # The objective is upstream PPO with actor terms restricted to executed
        # student frames. The critic learns all frames so post-handoff balance
        # can propagate back through GAE to the strike.
        totals = dict(value=0., surrogate=0., entropy=0., strike_fraction=0.)
        count = 0
        self._ensure_clock()
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            active = self._student_mask(batch.observations)
            owned = bool(active.any())
            self.optimizer.zero_grad(set_to_none=True)
            values = self.critic(batch.observations)
            surrogate, entropy_loss = values.new_zeros(()), values.new_zeros(())
            if owned:
                self.actor(batch.observations, stochastic_output=True)
                log_prob = self.actor.get_output_log_prob(batch.actions)
                n = len(active)
                if (log_prob.shape != (n,) or batch.old_actions_log_prob.shape != (n, 1)
                        or batch.advantages.shape != (n, 1) or self.actor.output_entropy.shape != (n,)):
                    raise ValueError('Controlled PPO rejects broadcasted per-sample actor quantities')
                if self.desired_kl is not None and self.schedule == 'adaptive':
                    with torch.no_grad():
                        kl = self.actor.get_kl_divergence(tuple(value[active] for value in batch.old_distribution_params),
                            tuple(value[active] for value in self.actor.output_distribution_params))
                        if kl.shape != (int(active.sum()),):
                            raise ValueError('Controlled PPO KL must contain one scalar per executed student frame')
                        mean = kl.mean()
                        if mean > self.desired_kl * 2.:
                            self.learning_rate = max(1.e-5, self.learning_rate / 1.5)
                        elif 0. < mean < self.desired_kl / 2.:
                            self.learning_rate = min(1.e-2, self.learning_rate * 1.5)
                        for group in self.optimizer.param_groups:
                            group['lr'] = self.learning_rate
                ratio = torch.exp(log_prob[active] - batch.old_actions_log_prob[active, 0])
                advantage = batch.advantages[active, 0]
                surrogate = torch.maximum(-advantage * ratio,
                    -advantage * ratio.clamp(1. - self.clip_param, 1. + self.clip_param)).mean()
                entropy_loss = self.actor.output_entropy[active].mean()
            if self.use_clipped_value_loss:
                clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_loss = torch.maximum((values - batch.returns).square(),
                                           (clipped - batch.returns).square()).mean()
            else:
                value_loss = (values - batch.returns).square().mean()
            loss = surrogate + self.value_loss_coef * value_loss - self.entropy_coef * entropy_loss
            loss.backward()
            if owned:
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            before = self._step_snapshot()
            self.optimizer.step()
            self._record_step(owned, before)
            for key, value in dict(value=value_loss, surrogate=surrogate, entropy=entropy_loss,
                                   strike_fraction=active.float().mean()).items():
                totals[key] += float(value.detach())
            count += 1
        self.storage.clear()
        return {key: value / count for key, value in totals.items()}
