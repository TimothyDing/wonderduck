"""Batch collision-free kick ball placement without serial GPU retries."""

import torch

from .wonderduck_ball_kick_env_cfg import ball_box_clearance
from .kick_sequence import TriggerBall, elapsed_steps
from mjlab_microduck.tasks.mdp import _ball_kick_dir


class BatchedTriggerBall(TriggerBall):
    """Choose the first valid sample from the same 128-draw distribution.

    Samples are evaluated in groups so that an impossible pose does not force
    128 GPU-to-host synchronizations. Invalid episodes still terminate through
    the existing invalid-entry signal; they are counted by the normal metrics.
    """

    def __call__(self, env, env_ids, offset, noise_xy, ball_radius, asset_name):
        del env_ids
        ids = (elapsed_steps(env) == 0).nonzero(as_tuple=False).flatten()
        if not ids.numel():
            return
        robot, ball = env.scene['robot'], env.scene[asset_name]
        root = env.sim.data.qpos[ids][:, robot.indexing.free_joint_q_adr]
        w, x, y, z = root[:, 3:7].unbind(-1)
        yaw = torch.atan2(2. * (w*z + x*y), 1. - 2. * (y*y + z*z))
        cosine, sine = yaw.cos(), yaw.sin()
        origins_z = env.scene.terrain.env_origins[ids, 2] + ball_radius
        chosen = torch.zeros((len(ids), 3), device=env.device, dtype=root.dtype)
        valid = torch.zeros(len(ids), device=env.device, dtype=torch.bool)
        pending = torch.arange(len(ids), device=env.device)
        offset_tensor = torch.as_tensor(offset, dtype=root.dtype, device=env.device)

        for _ in range(8):
            if not pending.numel():
                break
            noise = (torch.rand(len(pending), 16, 2, device=env.device) * 2. - 1.) * noise_xy
            xy = noise + offset_tensor
            px = root[pending, 0, None] + cosine[pending, None]*xy[..., 0] - sine[pending, None]*xy[..., 1]
            py = root[pending, 1, None] + sine[pending, None]*xy[..., 0] + cosine[pending, None]*xy[..., 1]
            pz = origins_z[pending, None].expand_as(px)
            candidates = torch.stack((px, py, pz), dim=-1)
            rows = ids[pending]
            geom_pos = env.sim.data.geom_xpos[rows[:, None], self.geoms][:, None]
            geom_rot = env.sim.data.geom_xmat[rows[:, None], self.geoms].reshape(
                len(rows), 1, len(self.geoms), 3, 3)
            clearance = ball_box_clearance(candidates, geom_pos, geom_rot,
                                           self.centers, self.sizes, ball_radius)
            available = (clearance >= .001).all(dim=-1)
            accepted = available.any(dim=-1)
            first = available.to(torch.int64).argmax(dim=-1)
            selected = candidates[torch.arange(len(pending), device=env.device), first]
            chosen[pending] = selected
            valid[pending] = accepted
            pending = pending[~accepted]

        # Keep the existing far-away placement for rejected entries. No
        # collision or clearance rule is relaxed for those episodes.
        fallback = torch.tensor((2., 0.), dtype=root.dtype, device=env.device)
        fallback = fallback + (torch.rand(len(ids), 2, device=env.device) * 2. - 1.) * noise_xy
        fallback_x = root[:, 0] + cosine*fallback[:, 0] - sine*fallback[:, 1]
        fallback_y = root[:, 1] + sine*fallback[:, 0] + cosine*fallback[:, 1]
        fallback_pos = torch.stack((fallback_x, fallback_y, origins_z), dim=-1)
        pose = torch.zeros(len(ids), 7, dtype=root.dtype, device=env.device)
        pose[:, :3] = torch.where(valid[:, None], chosen, fallback_pos)
        pose[:, 3] = 1.
        ball.write_root_link_pose_to_sim(pose, ids)
        ball.write_root_link_velocity_to_sim(torch.zeros(len(ids), 6, device=env.device), ids)
        direction = _ball_kick_dir(env)
        direction[ids, 0], direction[ids, 1] = cosine, sine
        env._kick_invalid_entry[ids] |= ~valid
        env.sim.forward()
