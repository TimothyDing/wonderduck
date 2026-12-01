"""Place sampled Stand reset states above the current robot's ground colliders."""

import mujoco
import numpy as np
import torch
import warp as wp
from mjlab.managers.manager_base import ManagerTermBase
from mjlab_microduck.tasks.mdp import set_random_ground_state
from mujoco_warp._src import math as warp_math
from mujoco_warp._src.smooth import _kinematics_branch
from scipy.spatial import ConvexHull

def contact_support_vertices(model, geom_ids):
    """Pack exact convex support vertices of terrain-enabled robot meshes."""
    vertices, indices = [], []
    for index in geom_ids:
        if not (model.geom_contype[index] & 1 or model.geom_conaffinity[index] & 1):
            continue
        if model.geom_type[index] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError('Roll reset requires the measured mesh contact model')
        mesh = model.mesh(int(model.geom_dataid[index]))
        start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
        points = model.mesh_vert[start:start + count]
        points = points[ConvexHull(points).vertices]
        vertices.append(points)
        indices.extend([index] * len(points))
    if not vertices:
        raise ValueError('Roll reset has no robot geometry eligible for ground contact')
    return np.concatenate(vertices), np.asarray(indices)


@wp.kernel
def _prepare_selected(
    ids: wp.array(dtype=wp.int64),
    source_qpos: wp.array2d(dtype=float),
    selected_qpos: wp.array2d(dtype=float),
    home_joints: wp.array(dtype=float),
    at_home: wp.array(dtype=int),
    bottom: wp.array(dtype=float),
):
    selected, position = wp.tid()
    selected_qpos[selected, position] = source_qpos[ids[selected], position]
    if position == 0:
        bottom[selected] = 1.e10
        matches = int(1)
        for joint in range(home_joints.shape[0]):
            if source_qpos[ids[selected], joint + 7] != home_joints[joint]:
                matches = 0
        at_home[selected] = matches


@wp.kernel
def _support_bottom(
    vertices: wp.array(dtype=wp.vec3),
    home_vertices: wp.array(dtype=wp.vec3),
    home_chunks: int,
    chunk_starts: wp.array(dtype=int),
    chunk_ends: wp.array(dtype=int),
    chunk_geoms: wp.array(dtype=int),
    geom_bodyid: wp.array(dtype=int),
    geom_pos: wp.array2d(dtype=wp.vec3),
    geom_quat: wp.array2d(dtype=wp.quat),
    body_xpos: wp.array2d(dtype=wp.vec3),
    body_xquat: wp.array2d(dtype=wp.quat),
    qpos: wp.array2d(dtype=float),
    at_home: wp.array(dtype=int),
    bottom: wp.array(dtype=float),
):
    selected, chunk = wp.tid()
    if at_home[selected] != 0:
        if chunk >= home_chunks:
            return
        rotation = wp.normalize(wp.quat(qpos[selected, 3], qpos[selected, 4],
                                        qpos[selected, 5], qpos[selected, 6]))
        up = warp_math.rot_vec_quat(wp.vec3(0., 0., 1.), warp_math.quat_inv(rotation))
        lowest = float(1.e10)
        for index in range(chunk * 32, wp.min((chunk + 1) * 32, home_vertices.shape[0])):
            lowest = wp.min(lowest, wp.dot(up, home_vertices[index]))
        wp.atomic_min(bottom, selected, lowest + qpos[selected, 2])
        return
    geom = chunk_geoms[chunk]
    body = geom_bodyid[geom]
    body_quat = body_xquat[selected, body]
    rotation = warp_math.mul_quat(body_quat, geom_quat[0, geom])
    up = warp_math.rot_vec_quat(wp.vec3(0., 0., 1.), warp_math.quat_inv(rotation))
    origin = body_xpos[selected, body] + warp_math.rot_vec_quat(geom_pos[0, geom], body_quat)
    lowest = float(1.e10)
    for index in range(chunk_starts[chunk], chunk_ends[chunk]):
        lowest = wp.min(lowest, wp.dot(up, vertices[index]))
    wp.atomic_min(bottom, selected, lowest + origin[2])


@wp.kernel
def _lift_root(
    ids: wp.array(dtype=wp.int64),
    bottom: wp.array(dtype=float),
    origins: wp.array(dtype=wp.vec3),
    qpos: wp.array2d(dtype=float),
):
    selected = wp.tid()
    world = ids[selected]
    floor = origins[world][2]
    if bottom[selected] < floor:
        qpos[world, 2] += floor - bottom[selected] + 1.e-7


class GroundedReset(ManagerTermBase):
    """Retain the official sampler and resolve ground penetration before stepping."""

    def __init__(self, cfg, env):
        super().__init__(env)
        robot = env.scene['robot']
        vertices, geom_ids = contact_support_vertices(
            env.sim.mj_model, robot.indexing.geom_ids.cpu().tolist())
        indices = sorted(set(geom_ids.tolist()))
        if len(indices) != 16:
            raise ValueError('Stand reset requires the current ground collision profile')
        self._geom_ids = tuple(indices)
        model_cpu = env.sim.mj_model
        addresses = robot.indexing.joint_q_adr.cpu().numpy()
        if model_cpu.nq != 21 or set(addresses.tolist()) != set(range(7, 21)):
            raise ValueError('Stand reset requires the public free-root and 14-joint layout')
        reference = mujoco.MjData(model_cpu)
        reference.qpos[:7] = [0., 0., 0., 1., 0., 0., 0.]
        reference.qpos[addresses] = robot.data.default_joint_pos[0].cpu().numpy()
        mujoco.mj_fwdPosition(model_cpu, reference)
        points = np.concatenate([
            vertices[geom_ids == index] @ reference.geom_xmat[index].reshape(3, 3).T
            + reference.geom_xpos[index] for index in indices])
        home_vertices = points[ConvexHull(points).vertices].astype(np.float32)
        # Mesh boundaries need their own chunks, even when not aligned to 32 vertices.
        chunks = []
        for index in indices:
            positions = np.flatnonzero(geom_ids == index)
            if positions[-1] - positions[0] + 1 != len(positions):
                raise ValueError('Support vertices must be grouped by collision geometry')
            for start in range(int(positions[0]), int(positions[-1]) + 1, 32):
                chunks.append((start, min(start + 32, int(positions[-1]) + 1), index))
        device = wp.get_device(env.device)
        self._vertices = wp.array(vertices, dtype=wp.vec3, device=device)
        self._home_vertices = wp.array(home_vertices, dtype=wp.vec3, device=device)
        self._home_joints = wp.array(reference.qpos[7:].astype(np.float32), dtype=float, device=device)
        self._at_home = wp.empty(env.num_envs, dtype=int, device=device)
        self._home_chunk_count = (len(home_vertices) + 31) // 32
        self._starts = wp.array([item[0] for item in chunks], dtype=int, device=device)
        self._ends = wp.array([item[1] for item in chunks], dtype=int, device=device)
        self._geoms = wp.array([item[2] for item in chunks], dtype=int, device=device)
        self._bottom = wp.empty(env.num_envs, dtype=float, device=device)
        self._origins = wp.from_torch(env.scene.env_origins, dtype=wp.vec3)
        self._chunk_count = len(chunks)
        model = env.sim.wp_model
        fixed = ('qpos0', 'body_pos', 'body_quat', 'jnt_pos', 'jnt_axis', 'geom_pos', 'geom_quat')
        if any(getattr(model, name).shape[0] != 1 for name in fixed) or model.nmocap:
            raise ValueError('Selected-world kinematics requires the current fixed robot geometry')
        self._qpos = wp.empty((env.num_envs, model.nq), dtype=float, device=device)
        self._xpos = wp.zeros((env.num_envs, model.nbody), dtype=wp.vec3, device=device)
        self._xquat = wp.zeros((env.num_envs, model.nbody), dtype=wp.quat, device=device)
        self._xanchor = wp.empty((env.num_envs, model.njnt), dtype=wp.vec3, device=device)
        self._xaxis = wp.empty((env.num_envs, model.njnt), dtype=wp.vec3, device=device)
        self._graphs = {}
        self._selected_tensor = torch.empty(env.num_envs, dtype=torch.long, device=env.device)
        self._selected = wp.from_torch(self._selected_tensor, dtype=wp.int64)

    def _project(self, env, selected, count):
        model, data = env.sim.wp_model, env.sim.wp_data
        wp.launch(_prepare_selected, dim=(count, model.nq),
            inputs=[selected, data.qpos, self._qpos, self._home_joints, self._at_home, self._bottom])
        wp.launch(_kinematics_branch, dim=(count, model.nbranch),
            inputs=[model.qpos0, model.body_parentid, model.body_mocapid,
                    model.body_jntnum, model.body_jntadr, model.body_pos, model.body_quat,
                    model.jnt_type, model.jnt_qposadr, model.jnt_pos, model.jnt_axis,
                    model.body_branches, model.body_branch_start, self._qpos,
                    data.mocap_pos, data.mocap_quat],
            outputs=[self._xpos, self._xquat, self._xanchor, self._xaxis])
        wp.launch(_support_bottom, dim=(count, self._chunk_count),
            inputs=[self._vertices, self._home_vertices, self._home_chunk_count,
                    self._starts, self._ends, self._geoms,
                    model.geom_bodyid, model.geom_pos, model.geom_quat,
                    self._xpos, self._xquat, self._qpos, self._at_home, self._bottom])
        wp.launch(_lift_root, dim=count,
            inputs=[selected, self._bottom, self._origins, data.qpos])

    def __call__(self, env, env_ids, **params):
        if env_ids is None:
            return
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        if len(env_ids) == 0:
            return
        env_ids = env_ids.to(device=env.device, dtype=torch.long)
        set_random_ground_state(env, env_ids, **params)
        with wp.ScopedDevice(env.device):
            if env.sim.use_cuda_graph:
                count = len(env_ids)
                self._selected_tensor[:count].copy_(env_ids)
                if count not in self._graphs:
                    self._project(env, self._selected, count)
                    with wp.ScopedCapture() as capture:
                        self._project(env, self._selected, count)
                    self._graphs[count] = capture.graph
                wp.capture_launch(self._graphs[count])
            else:
                self._project(env, wp.from_torch(env_ids, dtype=wp.int64), len(env_ids))
