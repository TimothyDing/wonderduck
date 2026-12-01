"""Checkpoint and export contract for the wonderduck robot."""

import math
import os
from pathlib import Path

import torch
import wandb
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.rl.runner import MjlabOnPolicyRunner

from .fitted_control import attach_policy_calibration, environment_calibration
from .policy_metadata import get_policy_metadata
from .robot.contact_profiles import training_contact_profile


class WonderduckOnPolicyRunner(MjlabOnPolicyRunner):
    """Retain the full learning state and export the named actuator channels."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        algorithm = train_cfg.get("algorithm", {})
        symmetry = algorithm.get("symmetry_cfg")
        if isinstance(symmetry, dict) and "_env" in symmetry:
            algorithm["symmetry_cfg"] = {k: v for k, v in symmetry.items() if k != "_env"}

    @staticmethod
    def _robot_joint_contract(robot):
        indices = [i for i, name in enumerate(robot.joint_names) if not name.startswith("passive_")]
        return {
            "joint_names": [robot.joint_names[i] for i in indices],
            "home": robot.data.default_joint_pos[0, indices].cpu().tolist(),
        }

    def _joint_contract(self):
        contract = self._robot_joint_contract(self.env.unwrapped.scene["robot"])
        action = self.env.unwrapped.action_manager.get_term("joint_pos")
        if isinstance(action.cfg.offset, dict) and not action.cfg.use_default_offset:
            contract["policy_reference"] = action.offset[0].cpu().tolist()
        return contract

    def save(self, path, infos=None):
        infos = dict(infos or {}, joint_contract=self._joint_contract())
        infos["action_limit_origin_step"] = int(
            getattr(self.env.unwrapped, "action_limit_origin_step", 0))
        MjlabOnPolicyRunner.save(self, path, infos)
        policy_dir, filename, onnx_path = self._get_export_paths(path)
        self.export_policy_to_onnx(str(policy_dir), filename)
        run_name = wandb.run.name if self.logger.logger_type == "wandb" and wandb.run else "local"
        metadata = get_policy_metadata(self.env.unwrapped, run_name)
        attach_metadata_to_onnx(str(onnx_path), metadata)
        if self.logger.logger_type == "wandb" and self.cfg["upload_model"]:
            wandb.save(str(onnx_path), base_path=str(policy_dir))

    def export_policy_to_onnx(self, path, filename="policy.onnx", verbose=False):
        policy = self.alg.get_policy().as_onnx(verbose=verbose)
        clip_actions = self.cfg["clip_actions"]
        if clip_actions is not None:
            policy.deterministic_output = torch.nn.Sequential(
                policy.deterministic_output, torch.nn.Hardtanh(-clip_actions, clip_actions))
        policy.cpu().eval()
        Path(path).mkdir(parents=True, exist_ok=True)
        output = Path(path) / filename
        torch.onnx.export(
            policy, policy.get_dummy_inputs(), str(output), export_params=True,
            opset_version=18, verbose=verbose, input_names=policy.input_names,
            output_names=policy.output_names, dynamic_axes={}, dynamo=False)
        robot_cfg = self.env.unwrapped.cfg.scene.entities["robot"]
        attach_metadata_to_onnx(str(output), {
            "collision_profile": training_contact_profile(robot_cfg.spec_fn)})
        calibration = environment_calibration(self.env.unwrapped.cfg)
        if calibration is not None:
            attach_policy_calibration(output, calibration)

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if (saved.get("infos") or {}).get("joint_contract") != self._joint_contract():
            raise ValueError("Checkpoint joint names or HOME differ from the current robot")
        infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        if infos and "action_limit_origin_step" in infos:
            self.env.unwrapped.action_limit_origin_step = int(infos["action_limit_origin_step"])
        if load_cfg is None or load_cfg.get("optimizer"):
            rates = {group["lr"] for group in saved["optimizer_state_dict"]["param_groups"]}
            if len(rates) != 1 or not all(math.isfinite(rate) and rate > 0. for rate in rates):
                raise ValueError("Checkpoint has inconsistent optimizer learning rates")
            self.alg.learning_rate = rates.pop()
        if load_cfg is None or load_cfg.get("iteration"):
            if os.environ.get("MICRODUCK_WARM_START", "") in ("", "0"):
                self.current_learning_iteration = saved["iter"] + 1
            self.env.reset()
        return infos
