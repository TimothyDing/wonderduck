"""Physical support and self-contact terms used by walking."""
import importlib.util
import math
import os

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat
from mjlab_microduck.wonderduck.robot.wonderduck_contact import foot_collision_geom_names
from ..motion_tracking import refinement_fraction

PAIRS = ((0, 2), (0, 3), (1, 2), (1, 3))
GEOM_NAMES = sum((foot_collision_geom_names(side) for side in ('left', 'right')), ())


def compiled_or_eager(fn):
    """Compile with torch.compile only where inductor can actually run.

    The default inductor backend needs Triton, and Triton has no Windows
    wheel: on a CUDA Windows box `torch.compile(...)` builds fine but throws
    `torch._inductor.exc.TritonMissing` on the first call, which killed
    training mid-rollout (found 2026-11-23 on an RTX 3060 laptop). Every
    caller keeps an eager path for CPU, so use it instead of crashing.
    Also honours the standard opt-outs, and is a no-op if Triton shows up.
    """
    if os.environ.get('TORCHDYNAMO_DISABLE') or os.environ.get('TORCH_COMPILE_DISABLE'):
        return fn
    if importlib.util.find_spec('triton') is None:
        return fn
    return torch.compile(fn, fullgraph=True, dynamic=False)


def foot_support_fraction(feet_history, min_force):
    """Fraction of physics substeps with at least one load-bearing foot."""
    if feet_history is None:
        raise ValueError("Foot support requires contact force history")
    return (feet_history[..., 2].abs() > min_force).any(dim=1).float().mean(dim=1)

def upright_weight(env, asset_cfg, tilt_full_deg, tilt_zero_deg):
    """Fade posture costs for actual tipping, independently of body support."""
    robot = env.scene[asset_cfg.name]
    upright = -robot.data.projected_gravity_b[:, 2]
    full = math.cos(math.radians(tilt_full_deg))
    zero = math.cos(math.radians(tilt_zero_deg))
    return ((upright - zero) / (full - zero)).clamp(0., 1.)

def feet_heading_geometry_cost(env, asset_cfg, command_name, body_command_name,
                               toe_out_target, tolerance, scale, turn_time):
    """Measure each sole heading with a shared allowance for commanded turns."""
    if toe_out_target < 0 or tolerance < 0 or scale <= 0 or turn_time < 0:
        raise ValueError("Invalid foot heading tolerance, scale or turn time")
    data = env.scene[asset_cfg.name].data
    feet = data.site_quat_w[:, asset_cfg.site_ids]
    axis = torch.zeros_like(feet[..., :3])
    axis[..., 0] = 1.
    forward = quat_apply(feet, axis)
    rotation = yaw_quat(data.root_link_quat_w)[:, None].expand_as(feet)
    forward = quat_apply_inverse(rotation, forward)
    yaw = torch.atan2(forward[..., 1], forward[..., 0])
    # body_pose yaw is trunk yaw minus mean foot yaw; honor that command.
    body_yaw = env.command_manager.get_command(body_command_name)[:, 5]
    error = torch.atan2(torch.sin(yaw + body_yaw[:, None]),
                        torch.cos(yaw + body_yaw[:, None]))
    turn_rate = env.command_manager.get_command(command_name)[:, 2].abs()
    # A turn rotates the feet together relative to the trunk. Widening each
    # foot's band independently also excused an inward-pointing pair. Allow
    # only the common yaw, bounded by the commanded turn rate in either direction.
    common_yaw = torch.atan2(error.sin().mean(dim=1), error.cos().mean(dim=1))
    allowance = turn_time * turn_rate
    pivot = common_yaw.clamp(-allowance, allowance)
    aligned = torch.atan2(torch.sin(error - pivot[:, None]),
                          torch.cos(error - pivot[:, None]))
    # Site order is LEFT, RIGHT. Positive outward yaw has opposite signs.
    outward = aligned * aligned.new_tensor((1., -1.))
    excess = ((outward - toe_out_target).abs() - tolerance).clamp_min(0.)
    return (excess / scale).square().sum(dim=1)

def supported_upright_weight(env, asset_cfg):
    """Release refinement terms while falling, rising or without foot support."""

    robot = env.scene[asset_cfg.name]
    height = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return (upright_weight(env, asset_cfg, 20., 40.)
            * ((height - .085) / .020).clamp(0., 1.)
            * foot_support_fraction(env.scene['feet_ground_contact'].data.force_history, .5))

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

def quat2mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64))
    return m.reshape(3, 3)

class SoleSurface:
    """The sole collision mesh of one foot, as triangles in the foot-site frame."""

    def __init__(self, model, side):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f'{side}_foot')
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'{side}_foot_collision')
        if sid < 0 or gid < 0:
            raise SystemExit(f'scene lacks {side}_foot site or {side}_foot_collision geom')
        if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            raise SystemExit(f'{side}_foot_collision is not a mesh geom')
        if model.geom_bodyid[gid] != model.site_bodyid[sid]:
            raise SystemExit(f'{side}_foot site and sole geom are on different bodies')
        mid = model.geom_dataid[gid]
        v0, nv = (model.mesh_vertadr[mid], model.mesh_vertnum[mid])
        f0, nf = (model.mesh_faceadr[mid], model.mesh_facenum[mid])
        verts = model.mesh_vert[v0:v0 + nv].astype(np.float64)
        faces = model.mesh_face[f0:f0 + nf]
        in_body = verts @ quat2mat(model.geom_quat[gid]).T + model.geom_pos[gid]
        in_site = (in_body - model.site_pos[sid]) @ quat2mat(model.site_quat[sid])
        self.tri = in_site[faces]
        self.lo, self.hi = (in_site.min(axis=0), in_site.max(axis=0))
        a, b, c = (self.tri[:, 0], self.tri[:, 1], self.tri[:, 2])
        self._d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        self._ok = np.abs(self._d) > 1e-15

    def bottom_z(self, x, y):
        """Lowest mesh surface point on the vertical line through (x, y), or NaN."""
        a, b, c, d = (self.tri[self._ok, 0], self.tri[self._ok, 1], self.tri[self._ok, 2], self._d[self._ok])
        l1 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / d
        l2 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / d
        l3 = 1.0 - l1 - l2
        hit = (l1 >= -1e-09) & (l2 >= -1e-09) & (l3 >= -1e-09)
        if not hit.any():
            return float('nan')
        z = l1[hit] * a[hit, 2] + l2[hit] * b[hit, 2] + l3[hit] * c[hit, 2]
        return float(z.min())

def fit_sole_plane(surface, *, convex):
    """Report raw CAD and collision-hull measurements as separate results."""
    center,span=(surface.lo+surface.hi)/2,surface.hi-surface.lo
    xy=np.array([(center[0]+x*span[0],center[1]+y*span[1])
                 for x in np.linspace(-.2,.2,5) for y in np.linspace(-.2,.2,5)])
    if convex:
        vertices=np.unique(surface.tri.reshape(-1,3),axis=0)
        hull=ConvexHull(vertices)
        # The convex body is n.p + d <= 0. Its lower intersection with
        # a vertical line is the largest bound from downward-facing facets.
        planes=hull.equations[hull.equations[:,2]<-1e-10]
        lower=-(xy@planes[:,:2].T+planes[:,3])/planes[:,2]
        z=lower.max(axis=1)
        hits=np.column_stack((xy,z))
        if np.max(hits@hull.equations[:,:3].T+hull.equations[:,3])>1e-8:
            raise ValueError('The central collision-hull probe is outside the convex sole')
    else:
        z=np.array([surface.bottom_z(x,y) for x,y in xy])
    if not np.isfinite(z).all():
        raise ValueError('The central sole surface could not be sampled')
    design=np.column_stack((xy,np.ones(len(xy))))
    plane=np.linalg.lstsq(design,z,rcond=None)[0]
    residual=float(np.abs(design@plane-z).max())
    normal=np.array([-plane[0],-plane[1],1.])
    normal/=np.linalg.norm(normal)
    return dict(planar_within_0_1mm=residual<=.0001,
        maximum_fit_error_mm=residual*1000.,height_range_mm=float(np.ptp(z)*1000.),
        normal=normal.tolist(),kind='convex_collision_hull' if convex else 'raw_CAD_surface')

def collision_sole_normals(model):
    """Return central collision-plane normals in each foot site's frame."""
    details=[fit_sole_plane(SoleSurface(model,side),convex=True)
             for side in ('left','right')]
    if not all(row['planar_within_0_1mm'] for row in details):
        raise ValueError('The collision sole is nonplanar; a single flatness normal is invalid')
    return np.asarray([row['normal'] for row in details]),details

class StandingSelfCollision(ManagerTermBase):
    """Latch each contact channel's peak count across physics substeps."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._sensor = env.scene[cfg.params['sensor_name']]
        found = self._sensor.data.found
        if found is None or found.ndim != 2 or found.shape[0] != env.num_envs:
            raise ValueError('Standing self-contact requires per-environment contact counts')
        self._peak = torch.zeros_like(found)
        self._step = None
        env.standing_self_collision = self

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._peak[ids] = 0

    def __call__(self, env, sensor_name):
        del sensor_name  # Resolved once at construction.
        if self._step != env.common_step_counter:
            self._peak.zero_()
            self._step = env.common_step_counter
        found = self._sensor.data.found
        self._peak.copy_(torch.maximum(self._peak, found))
        return found.sum(dim=-1).float()

    def cost(self):
        """Preserve instantaneous count units; do not multiply by decimation."""
        return self._peak.sum(dim=-1).float()

def standing_self_collision_cost(env):
    return env.standing_self_collision.cost()

def mesh_gap_lower_bound(vertices, rotations, positions, body_frame):
    """Bound convex separation in body and both mesh frames, plus the center axis.

    Each box encloses the complete collision mesh. Distances between those boxes
    and support planes are conservative lower bounds, not native CCD distances.
    Recenter first to retain precision across the vectorized environment grid.
    """
    origin = positions.mean(dim=1)
    points = [torch.matmul(v[None], rotations[:, i].transpose(1, 2))
              + (positions[:, i]-origin)[:, None] for i, v in enumerate(vertices)]
    bounds = []
    for frame in (body_frame, rotations[:, 0], rotations[:, 1]):
        projected = [torch.matmul(p, frame) for p in points]
        low, high = [torch.stack([getattr(p, method)(dim=1) for p in projected], dim=1)
                     for method in ('amin', 'amax')]
        gap = torch.maximum(low[:, 0]-high[:, 1], low[:, 1]-high[:, 0]).clamp_min(0.)
        bounds.append(gap.norm(dim=-1))
    direction = points[1].mean(1)-points[0].mean(1)
    length = direction.norm(dim=-1, keepdim=True)
    # Coincident centers are already within both boxes; their cost is maximal.
    direction = direction/length.clamp_min(1e-9)
    supports = [(p*direction[:, None]).sum(-1) for p in points]
    bounds.append((supports[1].amin(1)-supports[0].amax(1)).clamp_min(0.))
    return torch.stack(bounds, dim=1).amax(1)

class FootMarginCollision(StandingSelfCollision):
    """Retain contact counts and charge proximity throughout all physics steps."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

        if cfg.params['minimum_gap'] <= 0.:
            raise ValueError('Require a positive precontact clearance margin')
        selector = cfg.params['asset_cfg']
        robot = env.scene[selector.name]
        self._geoms = robot.indexing.geom_ids[selector.geom_ids].cpu().tolist()
        bodies, _ = robot.find_bodies('trunk_base')
        if len(self._geoms) != 2 or len(bodies) != 1:
            raise ValueError('Require the two public foot meshes and one trunk frame')
        self._body = int(robot.indexing.body_ids[bodies[0]])
        self._vertices = [torch.as_tensor(contact_support_vertices(env.sim.mj_model, [geom])[0],
            device=env.device, dtype=torch.float32) for geom in self._geoms]
        self._margin_peak = torch.zeros(env.num_envs, device=env.device)
        self._gap_minimum = torch.zeros_like(self._margin_peak)
        self._margin_step = None
        self._log_environment = env

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._margin_peak[ids] = 0.
        self._gap_minimum[ids] = 0.

    def __call__(self, env, sensor_name, asset_cfg, minimum_gap):
        del asset_cfg  # Public mesh IDs were resolved once during construction.
        raw = super().__call__(env, sensor_name)
        data = env.sim.data
        gap = mesh_gap_lower_bound(self._vertices,
            data.geom_xmat[:, self._geoms].reshape(env.num_envs, 2, 3, 3),
            data.geom_xpos[:, self._geoms], data.xmat[:, self._body].reshape(-1, 3, 3))
        margin = ((minimum_gap-gap).clamp_min(0.)/minimum_gap).square()
        if self._margin_step != env.common_step_counter:
            self._margin_peak.copy_(margin)
            self._gap_minimum.copy_(gap)
            self._margin_step = env.common_step_counter
        else:
            self._margin_peak.copy_(torch.maximum(self._margin_peak, margin))
            self._gap_minimum.copy_(torch.minimum(self._gap_minimum, gap))
        return raw

    def cost(self):
        contact = super().cost()
        self._log_environment.extras['log'].update({
            'Metrics/foot_pair_proximity_cost': self._margin_peak.mean(),
            'Metrics/foot_pair_minimum_gap_mean_m': self._gap_minimum.mean(),
            'Metrics/foot_pair_near_fraction': (self._margin_peak > 0.).float().mean(),
            'Metrics/retained_self_contact_cost': contact.mean()})
        return contact+self._margin_peak

def complete_foot_gap(vertices, rotations, positions, body_frame):
    """Return a conservative whole-foot lower bound, including upper parts."""
    gaps = [mesh_gap_lower_bound([vertices[a], vertices[b]],
        rotations[:, [a, b]], positions[:, [a, b]], body_frame) for a, b in PAIRS]
    return torch.stack(gaps, dim=1).amin(1)

class CompleteFootMarginCollision(FootMarginCollision):
    """Keep the original contact cost and per-control substep maximum."""

    def __init__(self, cfg, env):
        StandingSelfCollision.__init__(self, cfg, env)

        selector = cfg.params['asset_cfg']
        robot = env.scene[selector.name]
        self._geoms = robot.indexing.geom_ids[selector.geom_ids].cpu().tolist()
        model = env.sim.mj_model
        if (tuple(model.geom(g).name.rsplit('/', 1)[-1] for g in self._geoms) != GEOM_NAMES
                or not 0. < cfg.params['minimum_gap'] <= cfg.params['lateral_minimum_gap']):
            raise ValueError('Require all four ordered public foot parts and positive margins')
        bodies, _ = robot.find_bodies('trunk_base')
        if len(bodies) != 1:
            raise ValueError('Require the unique public trunk frame')
        self._body = int(robot.indexing.body_ids[bodies[0]])
        self._vertices = [torch.as_tensor(contact_support_vertices(model, [geom])[0],
            device=env.device, dtype=torch.float32) for geom in self._geoms]
        self._margin_peak = torch.zeros(env.num_envs, device=env.device)
        self._gap_minimum = torch.zeros_like(self._margin_peak)
        self._margin_step = None
        self._log_environment = env

    def __call__(self, env, sensor_name, asset_cfg, minimum_gap,
                 lateral_minimum_gap, command_name):
        del asset_cfg
        raw = StandingSelfCollision.__call__(self, env, sensor_name)
        data = env.sim.data
        gap = complete_foot_gap(self._vertices,
            data.geom_xmat[:, self._geoms].reshape(env.num_envs, 4, 3, 3),
            data.geom_xpos[:, self._geoms], data.xmat[:, self._body].reshape(-1, 3, 3))
        requested = env.command_manager.get_term(command_name).target_command[:, 1].abs()
        filtered = env.command_manager.get_command(command_name)[:, 1].abs()
        lateral = (requested > 1e-6) | (filtered > 1e-6)
        required = torch.where(lateral, lateral_minimum_gap, minimum_gap)
        margin = ((required-gap).clamp_min(0.)/required).square()
        if self._margin_step != env.common_step_counter:
            self._margin_peak.copy_(margin)
            self._gap_minimum.copy_(gap)
            self._margin_step = env.common_step_counter
        else:
            self._margin_peak.copy_(torch.maximum(self._margin_peak, margin))
            self._gap_minimum.copy_(torch.minimum(self._gap_minimum, gap))
        return raw

def directional_support(vertices, rotation, direction):
    local = (rotation[:, 0] * direction[:, 0, None]
             + rotation[:, 1] * direction[:, 1, None]
             + rotation[:, 2] * direction[:, 2, None])
    values = (vertices[None, :, 0] * local[:, 0, None]
              + vertices[None, :, 1] * local[:, 1, None]
              + vertices[None, :, 2] * local[:, 2, None])
    return values.amin(1), values.amax(1)

def projected_extents(vertices, rotation, frame):
    """Project in mesh coordinates, without materializing rotated world meshes."""
    local = (rotation[:, 0, :, None] * frame[:, 0, None, :]
             + rotation[:, 1, :, None] * frame[:, 1, None, :]
             + rotation[:, 2, :, None] * frame[:, 2, None, :])
    points = (vertices[None, :, 0, None] * local[:, None, 0, :]
              + vertices[None, :, 1, None] * local[:, None, 1, :]
              + vertices[None, :, 2, None] * local[:, None, 2, :])
    return points.amin(1), points.amax(1)

def reused_foot_gap(vertices, centroids, rotations, positions, body_frame):
    """Reuse 16 extents and fuse 3D support arithmetic for the unchanged bound."""
    frames = [body_frame, *rotations.unbind(1)]
    extents, centers = {}, []
    for part in range(4):
        opposites = (3, 4) if part < 2 else (1, 2)
        for frame in (0, part + 1, *opposites):
            extents[part, frame] = projected_extents(vertices[part], rotations[:, part], frames[frame])
        centers.append((rotations[:, part, :, 0] * centroids[part][0]
                        + rotations[:, part, :, 1] * centroids[part][1]
                        + rotations[:, part, :, 2] * centroids[part][2]))
    gaps = []
    for first, second in PAIRS:
        delta = positions[:, second] - positions[:, first]
        bounds = []
        for frame in (0, first + 1, second + 1):
            low_a, high_a = extents[first, frame]
            low_b, high_b = extents[second, frame]
            basis = frames[frame]
            shift = (delta[:, 0, None] * basis[:, 0]
                     + delta[:, 1, None] * basis[:, 1]
                     + delta[:, 2, None] * basis[:, 2])
            separated = torch.maximum(low_a - high_b - shift, low_b - high_a + shift).clamp_min(0.)
            bounds.append(separated.norm(dim=-1))
        direction = delta + centers[second] - centers[first]
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        _, high_a = directional_support(vertices[first], rotations[:, first], direction)
        low_b, _ = directional_support(vertices[second], rotations[:, second], direction)
        bounds.append(((delta * direction).sum(-1) + low_b - high_a).clamp_min(0.))
        gaps.append(torch.stack(bounds, dim=1).amax(1))
    return torch.stack(gaps, dim=1).amin(1)

class ReusedFootMarginCollision(CompleteFootMarginCollision):
    """Retain every 5ms sample while reusing projections across all four pairs."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._refinement_start_step = cfg.params['refinement_start_step']
        self._refinement_end_step = cfg.params['refinement_end_step']
        self._centroids = [vertices.mean(0) for vertices in self._vertices]
        self._geom_indices = torch.tensor(self._geoms, dtype=torch.long, device=env.device)
        self._gap = (compiled_or_eager(reused_foot_gap)
                     if torch.device(env.device).type == 'cuda' else reused_foot_gap)

    def __call__(self, env, sensor_name, asset_cfg, minimum_gap,
                 lateral_minimum_gap, command_name, refinement_start_step,
                 refinement_end_step):
        del asset_cfg, refinement_start_step, refinement_end_step
        raw = StandingSelfCollision.__call__(self, env, sensor_name)
        data = env.sim.data
        gap = self._gap(self._vertices, self._centroids,
            data.geom_xmat.index_select(1, self._geom_indices).reshape(env.num_envs, 4, 3, 3),
            data.geom_xpos.index_select(1, self._geom_indices),
            data.xmat[:, self._body].reshape(-1, 3, 3))
        requested = env.command_manager.get_term(command_name).target_command[:, 1].abs()
        filtered = env.command_manager.get_command(command_name)[:, 1].abs()
        lateral = (requested > 1e-6) | (filtered > 1e-6)
        required = torch.where(lateral, lateral_minimum_gap, minimum_gap)
        margin = ((required-gap).clamp_min(0.)/required).square()
        if self._margin_step != env.common_step_counter:
            self._margin_peak.copy_(margin)
            self._gap_minimum.copy_(gap)
            self._margin_step = env.common_step_counter
        else:
            self._margin_peak.copy_(torch.maximum(self._margin_peak, margin))
            self._gap_minimum.copy_(torch.minimum(self._gap_minimum, gap))
        return raw

    def cost(self):
        full = super().cost()
        phase = refinement_fraction(self._log_environment, self._refinement_start_step,
                                    self._refinement_end_step)
        contact = StandingSelfCollision.cost(self)
        self._log_environment.extras['log']['Metrics/foot_pair_proximity_cost'] *= phase
        if phase == 0.:
            return contact
        return full if phase == 1. else contact + phase * (full - contact)
