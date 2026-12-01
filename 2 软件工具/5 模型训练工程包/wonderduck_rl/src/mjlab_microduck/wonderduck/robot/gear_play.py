"""Serial mechanical play with named encoder readings and unchanged actions."""

from dataclasses import dataclass, replace
from copy import deepcopy
import math

import mujoco
import numpy as np


LIMIT_SOLREF = (.01, 1.)
LIMIT_SOLIMP = (.95, .999, .0001, .5, 2.)
PASSIVE_ARMATURE = .001
PASSIVE_DAMPING = .01
# CPU serial joint limits and floor contacts require convergence beyond 10/20.
GEAR_SOLVER_ITERATIONS = (30, 50)


def validate_total_degrees(value):
    if isinstance(value, bool) or not math.isfinite(value) or not 0. < value <= 2.:
        raise ValueError('Total mechanical gear play must be finite and within (0, 2] degrees')
    return float(value)


def gear_play_metadata(total_deg):
    return dict(total_deg=validate_total_degrees(total_deg),
                passive_armature=PASSIVE_ARMATURE, passive_damping=PASSIVE_DAMPING,
                limit_solref=list(LIMIT_SOLREF), limit_solimp=list(LIMIT_SOLIMP),
                position_feedback='output', velocity_feedback='output',
                emf_and_friction_velocity='motor')


def add_gear_play(spec, total_deg):
    """Add a free serial hinge; the existing BAM rotor inertia stays motor-side.

    The link angle is motor + play. Reuse the upstream passive-joint inertia,
    damping and stiff limits: zero auxiliary inertia produced excessive tooth
    penetration during contact in the 5 ms dynamic probe. These auxiliary
    values are recorded separately from the measured motor-side BAM inertia.
    Keyframes are expanded by joint name.
    """
    half = math.radians(validate_total_degrees(total_deg)) / 2.
    joints = [j for j in spec.joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
    if any(j.name.startswith('passive_') for j in joints):
        raise ValueError('Gear play injection requires the plain 14-servo model')
    if len(joints) != 14 or any(j.type != mujoco.mjtJoint.mjJNT_HINGE for j in joints):
        raise ValueError('Gear play injection requires exactly 14 named hinges')
    if any(j.armature <= 0. for j in joints):
        raise ValueError('Serial gear play requires positive motor-side rotor inertia')
    old = spec.compile()
    keys = [(key, old.key_qpos[i].copy(), old.key_qvel[i].copy())
            for i, key in enumerate(spec.keys)]
    for joint in joints:
        joint.parent.add_joint(
            name=f'passive_{joint.name}_backlash', type=mujoco.mjtJoint.mjJNT_HINGE,
            pos=joint.pos.copy(), axis=joint.axis.copy(), limited=True,
            range=(-half, half), armature=PASSIVE_ARMATURE, damping=PASSIVE_DAMPING,
            frictionloss=0., solref_limit=LIMIT_SOLREF, solimp_limit=LIMIT_SOLIMP,
        )
    # Existing key widths are invalid until expanded, so clear them before
    # compiling to resolve the new addresses. Preserve every original DOF.
    for key, _, _ in keys:
        key.qpos = []; key.qvel = []
    new = spec.compile()
    for key, qpos, qvel in keys:
        position, velocity = new.qpos0.copy(), np.zeros(new.nv)
        for i in range(old.njnt):
            name = old.joint(i).name
            j = new.joint(name).id
            nq, nv = ((7, 6) if old.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE else (1, 1))
            qa, da = old.jnt_qposadr[i], old.jnt_dofadr[i]
            qb, db = new.jnt_qposadr[j], new.jnt_dofadr[j]
            position[qb:qb+nq] = qpos[qa:qa+nq]
            velocity[db:db+nv] = qvel[da:da+nv]
        key.qpos, key.qvel = position, velocity
    spec.option.iterations, spec.option.ls_iterations = GEAR_SOLVER_ITERATIONS
    return spec


@dataclass(frozen=True)
class GearPlaySpec:
    base_spec_fn: object
    total_deg: float

    def __call__(self):
        return add_gear_play(self.base_spec_fn(), self.total_deg)


def configure_gear_play(env_cfg, total_deg):
    """Reuse the task wrapper and preserve the selected model and BAM physics."""
    from mjlab_microduck.wonderduck.actuator.fitted_bam import (
        FittedBamActuatorCfg, FittedBacklashBamActuatorCfg,
    )
    from mjlab_microduck.wonderduck.actuator.friction_dr_bam import BacklashEncoderBamActuatorCfg
    from mjlab_microduck.tasks.backlash import make_backlash_variant
    from dataclasses import fields

    total_deg = validate_total_degrees(total_deg)
    robot = deepcopy(env_cfg.scene.entities['robot'])
    if isinstance(robot.spec_fn, GearPlaySpec):
        raise ValueError('Mechanical gear play is already configured')
    actuator, = robot.articulation.actuators
    cls = (FittedBacklashBamActuatorCfg if isinstance(actuator, FittedBamActuatorCfg)
           else BacklashEncoderBamActuatorCfg)
    selected = cls(**{f.name: getattr(actuator, f.name) for f in fields(actuator) if f.init})
    selected = replace(selected, backlash_total_deg=total_deg)
    robot.articulation = replace(robot.articulation, actuators=(selected,))
    robot.spec_fn = GearPlaySpec(robot.spec_fn, total_deg)
    robot.init_state = replace(robot.init_state,
        joint_pos={r'.*_backlash$': 0., **robot.init_state.joint_pos})
    make_backlash_variant(env_cfg, robot)
    # Base reset/armature DR patterns include all hinges. Gear gaps must start
    # at zero and retain their configured physics, rather than receive servo
    # reset noise or rotor-inertia randomization.
    for name in ('reset_robot_joints', 'randomize_armature'):
        term = env_cfg.events.get(name)
        if term is not None:
            asset_cfg = deepcopy(term.params['asset_cfg'])
            patterns = asset_cfg.joint_names or ('.*',)
            asset_cfg.joint_names = tuple(
                p if p.startswith(r'^(?!passive_)') else
                r'^(?!passive_).*' if p == '.*' else
                r'^(?!passive_)' + p.lstrip('^') for p in patterns)
            term.params['asset_cfg'] = asset_cfg
    return gear_play_metadata(total_deg)


def encoder_values(asset, joint_ids, *, velocity=False):
    """Read output angles/speeds without including passive DOFs as new channels."""
    import torch

    values = asset.data.joint_vel if velocity else asset.data.joint_pos
    cache = asset.__dict__.setdefault('_gear_encoder_ids', {})
    key = (str(joint_ids), values.device)
    if key not in cache:
        primary = (joint_ids if isinstance(joint_ids, slice) else
                   torch.as_tensor(joint_ids, dtype=torch.long, device=values.device))
        ids, mask = None, None
        if values.shape[1] != 14:
            names = asset.joint_names
            selected = (list(range(len(names)))[joint_ids] if isinstance(joint_ids, slice)
                        else list(joint_ids))
            lookup = {n: i for i, n in enumerate(names)}
            passive = [lookup.get(f'passive_{names[int(i)]}_backlash') for i in selected]
            if any(i is not None for i in passive):
                ids = torch.tensor([0 if i is None else i for i in passive],
                                   dtype=torch.long, device=values.device)
                mask = torch.tensor([i is not None for i in passive], device=values.device)
        # Cache the driven selector too: Python-list CUDA indexing allocates
        # and transfers an index tensor on every observation and physical step.
        cache[key] = primary, ids, mask
    primary, ids, mask = cache[key]
    selected = values[:, primary]
    return selected if ids is None else selected + values[:, ids] * mask
