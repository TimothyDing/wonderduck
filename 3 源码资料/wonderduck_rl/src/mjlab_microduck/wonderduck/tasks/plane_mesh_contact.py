# SPDX-License-Identifier: Apache-2.0
# Geometry selection follows MuJoCo's engine_collision_convex.c (Google DeepMind).
"""Match native plane/mesh contacts for the rigid robot and training floor."""

import mujoco
import numpy as np
import warp as wp
from mujoco_warp._src.collision_core import contact_params, write_contact
from mujoco_warp._src.math import make_frame
from mujoco_warp._src.types import vec5


wp.set_module_options({'fuse_fp': False, 'enable_backward': False})


@wp.func
def support_projection(direction: wp.vec3, vertex: wp.vec3):
    # Native support selection promotes mesh vertices to double precision.
    return (wp.float64(direction[0])*wp.float64(vertex[0]) +
            wp.float64(direction[1])*wp.float64(vertex[1]) +
            wp.float64(direction[2])*wp.float64(vertex[2]))


@wp.struct
class PlaneManifold:
    count: int
    distances: wp.vec3
    positions: wp.mat33
    vertices: wp.vec3i


@wp.func
def native_manifold(position: wp.vec3, rotation: wp.mat33,
                    plane_position: wp.vec3, normal: wp.vec3,
                    graph: wp.array2d[int], vertices: wp.array2d[wp.vec3],
                    side: int, radius: float, margin: float):
    result = PlaneManifold()
    direction = wp.transpose(rotation) @ (-normal)
    count = graph[side, 0]
    global_start = 2 + count
    edge_start = 2 + 2*count
    best = int(0)
    maximum = support_projection(direction, vertices[side, graph[side, global_start]])
    change = int(1)
    # This is the libccd support search used by native mjc_PlaneConvex.
    while change == 1:
        change = int(0)
        edge = graph[side, 2+best]
        while graph[side, edge_start+edge] >= 0:
            neighbor = graph[side, edge_start+edge]
            projection = support_projection(direction, vertices[side, graph[side, global_start+neighbor]])
            if projection > maximum:
                maximum = projection
                best = neighbor
                change = int(1)
            edge += 1
    global_id = graph[side, global_start+best]
    first = position + rotation @ vertices[side, global_id]
    distance = wp.dot(normal, first-plane_position)
    if distance > margin:
        return result
    midpoint = first-.5*distance*normal
    result.count = 1
    result.distances[0] = distance
    for axis in range(3):
        result.positions[0, axis] = midpoint[axis]
    result.vertices[0] = global_id
    threshold = wp.dot(normal, position-plane_position)-margin
    edge = graph[side, 2+best]
    while graph[side, edge_start+edge] >= 0 and result.count < 3:
        neighbor = graph[side, edge_start+edge]
        vertex_id = graph[side, global_start+neighbor]
        vertex = vertices[side, vertex_id]
        if support_projection(direction, vertex) > wp.float64(threshold):
            point = position + rotation @ vertex
            # Native addplanemesh compares against the first contact midpoint.
            if wp.length(point-midpoint) >= .3*radius:
                gap = wp.dot(normal, point-plane_position)
                slot = result.count
                result.distances[slot] = gap
                contact_point = point-.5*gap*normal
                for axis in range(3):
                    result.positions[slot, axis] = contact_point[axis]
                result.vertices[slot] = vertex_id
                result.count += 1
        edge += 1
    return result


@wp.kernel
def compute_manifolds(geom_position: wp.array2d[wp.vec3], geom_rotation: wp.array2d[wp.mat33],
                      mesh_ids: wp.array[int], floor: int,
                      graphs: wp.array2d[int], vertices: wp.array2d[wp.vec3],
                      radii: wp.array[float], result: wp.array2d[PlaneManifold]):
    world, side = wp.tid()
    geom = mesh_ids[side]
    plane_rotation = geom_rotation[world, floor]
    normal = wp.vec3(plane_rotation[0, 2], plane_rotation[1, 2], plane_rotation[2, 2])
    result[world, side] = native_manifold(
        geom_position[world, geom], geom_rotation[world, geom],
        geom_position[world, floor], normal, graphs, vertices, side, radii[side], 0.)


class NativePlaneMeshGeometry:
    """Own compiled mesh topology; read live world poses without writes."""

    def __init__(self, model, mesh_ids, floor, device):
        if model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE:
            raise ValueError('Native plane/mesh contact alignment requires a plane')
        if not mesh_ids:
            raise ValueError('Contact alignment requires collision meshes')
        if (model.geom_margin[[floor, *mesh_ids]] != 0.).any():
            raise ValueError('Native plane/mesh contact alignment requires zero geom margin')
        graphs, vertices = [], []
        for geom in mesh_ids:
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError('Native plane/mesh contact alignment requires collision meshes')
            mesh = int(model.geom_dataid[geom])
            first, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            graph = int(model.mesh_graphadr[mesh])
            if graph < 0 or count < 10:
                raise ValueError('Native plane/mesh contact alignment requires native hull adjacency')
            number = int(model.mesh_graph[graph])
            faces = int(model.mesh_graph[graph+1])
            # A triangular hull has three directed edges per face and one
            # sentinel per vertex; graph[1] counts faces, not edges.
            stop = graph+2+3*number+3*faces
            adjacency = model.mesh_graph[graph+2+2*number:stop]
            addresses = model.mesh_graph[graph+2:graph+2+number]
            if (adjacency >= number).any() or np.count_nonzero(adjacency == -1) != number:
                raise ValueError('Invalid native hull adjacency length')
            for address in addresses:
                end = int(address)
                while end < len(adjacency) and adjacency[end] >= 0:
                    end += 1
                if end >= len(adjacency) or adjacency[end] != -1:
                    raise ValueError('Native hull adjacency lacks its sentinel')
            graphs.append(model.mesh_graph[graph:stop].copy())
            vertices.append(model.mesh_vert[first:first+count].copy())
        self.mesh_count = len(mesh_ids)
        graph_array = np.full((self.mesh_count, max(map(len, graphs))), -1, dtype=np.int32)
        vertex_array = np.zeros((self.mesh_count, max(map(len, vertices)), 3), dtype=np.float32)
        for index in range(self.mesh_count):
            graph_array[index, :len(graphs[index])] = graphs[index]
            vertex_array[index, :len(vertices[index])] = vertices[index]
        self.mesh_ids = wp.array(mesh_ids, dtype=int, device=device)
        self.floor = floor
        self.graphs = wp.array(graph_array, dtype=int, device=device)
        self.vertices = wp.array(vertex_array, dtype=wp.vec3, device=device)
        self.radii = wp.array(model.geom_rbound[mesh_ids], dtype=float, device=device)

    def compute(self, data):
        output = wp.empty((data.nworld, self.mesh_count), dtype=PlaneManifold, device=data.qpos.device)
        wp.launch(compute_manifolds, dim=(data.nworld, self.mesh_count),
            inputs=[data.geom_xpos, data.geom_xmat, self.mesh_ids, self.floor,
                    self.graphs, self.vertices, self.radii], outputs=[output],
            device=data.qpos.device)
        return output


@wp.struct
class MaterialFields:
    geom_condim: wp.array[int]
    geom_priority: wp.array[int]
    geom_solmix: wp.array2d[float]
    geom_solref: wp.array2d[wp.vec2]
    geom_solimp: wp.array2d[vec5]
    geom_friction: wp.array2d[wp.vec3]
    geom_margin: wp.array2d[float]
    geom_gap: wp.array2d[float]
    pair_dim: wp.array[int]
    pair_solref: wp.array2d[wp.vec2]
    pair_solreffriction: wp.array2d[wp.vec2]
    pair_solimp: wp.array2d[vec5]
    pair_margin: wp.array2d[float]
    pair_gap: wp.array2d[float]
    pair_friction: wp.array2d[vec5]


@wp.struct
class ContactFields:
    dist: wp.array[float]
    pos: wp.array[wp.vec3]
    frame: wp.array[wp.mat33]
    includemargin: wp.array[float]
    friction: wp.array[vec5]
    solref: wp.array[wp.vec2]
    solreffriction: wp.array[wp.vec2]
    solimp: wp.array[vec5]
    dim: wp.array[int]
    geom: wp.array[wp.vec2i]
    flex: wp.array[wp.vec2i]
    vert: wp.array[wp.vec2i]
    efc_address: wp.array2d[int]
    worldid: wp.array[int]
    type: wp.array[int]
    geomcollisionid: wp.array[int]


@wp.kernel
def clear_mesh_contacts(nacon: wp.array[int], contacts: ContactFields,
                        mesh_mask: wp.array[int], floor: int):
    index = wp.tid()
    if index < nacon[0]:
        pair = contacts.geom[index]
        if ((pair[0] == floor and pair[1] >= 0 and mesh_mask[pair[1]] == 1) or
                (pair[1] == floor and pair[0] >= 0 and mesh_mask[pair[0]] == 1)):
            contacts.type[index] = 0
            for axis in range(contacts.efc_address.shape[1]):
                contacts.efc_address[index, axis] = -1


@wp.kernel
def append_mesh_contacts(geom_position: wp.array2d[wp.vec3],
                       geom_rotation: wp.array2d[wp.mat33],
                       mesh_ids: wp.array[int], floor: int,
                       graphs: wp.array2d[int], vertices: wp.array2d[wp.vec3],
                       radii: wp.array[float], pairs: wp.array[wp.vec2i],
                       pair_ids: wp.array[wp.vec2i], materials: MaterialFields,
                       contacts: ContactFields, naconmax: int, nacon: wp.array[int]):
    world, side = wp.tid()
    plane_rotation = geom_rotation[world, floor]
    normal = wp.vec3(plane_rotation[0, 2], plane_rotation[1, 2], plane_rotation[2, 2])
    geoms, margin, gap, dimension, friction, solref, solreffriction, solimp = contact_params(
        materials.geom_condim, materials.geom_priority, materials.geom_solmix,
        materials.geom_solref, materials.geom_solimp, materials.geom_friction,
        materials.geom_margin, materials.geom_gap, materials.pair_dim,
        materials.pair_solref, materials.pair_solreffriction, materials.pair_solimp,
        materials.pair_margin, materials.pair_gap, materials.pair_friction,
        pairs, pair_ids, side, world)
    manifold = native_manifold(geom_position[world, mesh_ids[side]],
        geom_rotation[world, mesh_ids[side]], geom_position[world, floor], normal,
        graphs, vertices, side, radii[side], margin)
    frame = make_frame(normal)
    for point in range(manifold.count):
        write_contact(naconmax, point, manifold.distances[point],
            wp.vec3(manifold.positions[point, 0], manifold.positions[point, 1],
                    manifold.positions[point, 2]), frame, margin, gap, dimension,
            friction, solref, solreffriction, solimp, pairs[side], pair_ids[side],
            world, contacts.dist, contacts.pos, contacts.frame,
            contacts.includemargin, contacts.friction, contacts.solref,
            contacts.solreffriction, contacts.solimp, contacts.dim, contacts.geom,
            contacts.efc_address, contacts.worldid, contacts.type,
            contacts.geomcollisionid, nacon)
        # write_contact does not write rigid-body flex/vertex markers. Set
        # them in a separate pass after all atomically allocated slots exist.


@wp.kernel
def clear_rigid_markers(nacon: wp.array[int], contacts: ContactFields,
                       mesh_mask: wp.array[int], floor: int):
    index = wp.tid()
    if index < nacon[0]:
        pair = contacts.geom[index]
        if pair[0] == floor and pair[1] >= 0 and mesh_mask[pair[1]] == 1:
            contacts.flex[index] = wp.vec2i(-1, -1)
            contacts.vert[index] = wp.vec2i(-1, -1)


class NativePlaneMeshContactFilter(NativePlaneMeshGeometry):
    """Per-model contact alignment preserving all other collision pairs."""

    def __init__(self, model, warp_model, mesh_ids, floor, device):
        super().__init__(model, mesh_ids, floor, device)
        if any(geom <= floor for geom in mesh_ids):
            raise ValueError('Contact alignment requires the plane before its meshes')
        ids = warp_model.nxn_pairid.numpy()
        pairs = np.array([(floor, geom) for geom in mesh_ids], dtype=np.int32)
        indices = [(floor*(2*model.ngeom-floor-3))//2+geom-1 for geom in mesh_ids]
        chosen = ids[indices]
        if (chosen[:, 0] < -1).any():
            raise ValueError('Foot/plane pair is not enabled for constraints')
        self.pairs = wp.array(pairs, dtype=wp.vec2i, device=device)
        self.pair_ids = wp.array(chosen, dtype=wp.vec2i, device=device)
        mask = np.zeros(model.ngeom, dtype=np.int32)
        mask[mesh_ids] = 1
        self.mesh_mask = wp.array(mask, dtype=int, device=device)
        self.warp_model = warp_model

    def __call__(self, model, data):
        if model is not self.warp_model:
            raise ValueError('Contact filter cannot be shared across models')
        materials = MaterialFields()
        for field in MaterialFields.vars:
            setattr(materials, field, getattr(model, field))
        contacts = ContactFields()
        for field in ContactFields.vars:
            setattr(contacts, field, getattr(data.contact, field))
        wp.launch(clear_mesh_contacts, dim=data.naconmax,
            inputs=[data.nacon, contacts, self.mesh_mask, self.floor], device=data.qpos.device)
        wp.launch(append_mesh_contacts, dim=(data.nworld, self.mesh_count), inputs=[
            data.geom_xpos, data.geom_xmat, self.mesh_ids, self.floor,
            self.graphs, self.vertices, self.radii, self.pairs, self.pair_ids,
            materials, contacts, data.naconmax, data.nacon], device=data.qpos.device)
        wp.launch(clear_rigid_markers, dim=data.naconmax,
            inputs=[data.nacon, contacts, self.mesh_mask, self.floor], device=data.qpos.device)


def install_ground_contact_alignment(env, env_ids, *, geom_names=None):
    """Install after startup randomization and recapture the physics graphs."""
    del env_ids
    model, warp_model = env.sim.mj_model, env.sim.wp_model
    if warp_model.callback.contactfilter is not None:
        raise ValueError('Ground alignment requires sole ownership of contactfilter')
    floor = model.geom('terrain').id
    eligible = [g for g in range(model.ngeom) if g != floor and (
        (model.geom_contype[g] & model.geom_conaffinity[floor]) or
        (model.geom_conaffinity[g] & model.geom_contype[floor]))]
    if geom_names is None:
        meshes = eligible
    else:
        if not geom_names or len(set(geom_names)) != len(geom_names):
            raise ValueError('Contact alignment requires distinct named geometries')
        meshes = [model.geom(name).id for name in geom_names]
        if not set(meshes).issubset(eligible):
            raise ValueError('Selected geometry cannot contact the training floor')
    warp_model.callback.contactfilter = NativePlaneMeshContactFilter(
        model, warp_model, meshes, floor, env.sim.wp_data.qpos.device)
    env.sim.create_graph()
