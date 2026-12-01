"""Export and resume the independent kicking policies."""

from pathlib import Path

import onnx
import torch

from .runner import WonderduckOnPolicyRunner
from .tasks.kick_policy import attach_clock


class KickRunner(WonderduckOnPolicyRunner):
    foot = None
    recipe = None

    def save(self, path, infos=None):
        return super().save(path, dict(infos or {}, kicking_foot=self.foot,
                                       independent_scratch=True, recipe=self.recipe))

    def load(self, path, *args, **kwargs):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if (saved.get("infos") or {}).get("kicking_foot") != self.foot:
            raise ValueError("Kicking checkpoint belongs to another foot")
        return super().load(path, *args, **kwargs)

    def export_policy_to_onnx(self, path, filename="policy.onnx", verbose=False):
        super().export_policy_to_onnx(path, filename, verbose)
        target = Path(path) / filename
        model = onnx.load(target)
        metadata = {entry.key: entry.value for entry in model.metadata_props}
        metadata.update(model_api="1", policy_architecture="MLP", command_encoding="zero_padding",
                        kicking_foot=self.foot, ball_target_speed_m_s="1.0",
                        raw_action_history="unclipped", absolute_position_target_bounds="official_native")
        metadata["policy_joint_reference"] = ",".join(
            str(float(value)) for value in self.env.unwrapped.scene["robot"].data.default_joint_pos[0].tolist())
        onnx.helper.set_model_props(model, metadata)
        attach_clock(model)
        onnx.checker.check_model(model)
        onnx.save(model, target)


class LeftKickRunner(KickRunner):
    foot = "left"
    recipe = "official_ball_kick"

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        from .tasks.kick_left_entry import ColdEntryEnv

        if not isinstance(env.unwrapped, ColdEntryEnv):
            raise ValueError("Left kick requires its cold-entry environment")
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


class RightKickRunner(KickRunner):
    foot = "right"
    recipe = "kick_only_feedback"
