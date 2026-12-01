"""Load the standard exported MLP as a frozen GPU teacher, including its bounds."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch


class OnnxTeacher(torch.nn.Module):
    """Strict importer for our normalized 61→512→256→128→14 ELU export.

    This imports inference only. It never initializes the student or reconstructs
    training normalization statistics from an inference graph.
    """

    def __init__(self, path, obs_groups, joint_contract):
        super().__init__()
        model = onnx.load(Path(path))
        onnx.checker.check_model(model)
        graph = model.graph
        metadata = {entry.key: entry.value for entry in model.metadata_props}
        if metadata.get("joint_names", "").split(",") != joint_contract["joint_names"]:
            raise ValueError("ONNX teacher joint order differs from the student")
        home = np.fromstring(metadata["default_joint_pos"], sep=",")
        # Export metadata rounds HOME to three decimals; model coordinates do not.
        if home.shape != (14,) or not np.allclose(home, joint_contract["home"], atol=.000501, rtol=0):
            raise ValueError("ONNX teacher HOME differs from the student")
        if metadata.get("command_names") != "twist,head_pose,body_pose" or float(metadata["action_scale"]) != 1.:
            raise ValueError("ONNX teacher command/action contract differs")
        if metadata.get("command_encoding"):
            raise ValueError("A phase-command teacher cannot supervise velocity commands")
        if metadata.get("observation_names") != (
            "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command,head_command,body_command"
        ):
            raise ValueError("ONNX teacher observation order differs")
        for entries, width in ((graph.input, 61), (graph.output, 14)):
            if len(entries) != 1 or len(entries[0].type.tensor_type.shape.dim) != 2:
                raise ValueError("Expected one rank-two ONNX input/output")
            if entries[0].type.tensor_type.shape.dim[1].dim_value != width:
                raise ValueError("ONNX teacher must have 61 observations and 14 actions")
        arrays = {v.name: numpy_helper.to_array(v).copy() for v in graph.initializer}
        nodes = list(graph.node)
        ops = [node.op_type for node in nodes]
        trunk_ops = ["Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"]
        if ops not in (trunk_ops, trunk_ops + ["Constant", "Constant", "Clip"]):
            raise ValueError(f"Unsupported teacher graph: {ops}")
        source = graph.input[0].name
        modules = []
        widths = iter(((61, 512), (512, 256), (256, 128), (128, 14)))
        for i, node in enumerate(nodes[:9]):
            if node.input[0] != source or len(node.output) != 1:
                raise ValueError("Expected a sequential teacher graph")
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            if i < 2:
                value = arrays[node.input[1]]
                if attrs or value.shape != (1, 61):
                    raise ValueError("Unexpected teacher normalization")
                if i == 1 and not np.all(value > 0):
                    raise ValueError("Teacher normalization divisor must be positive")
                self.register_buffer("mean" if i == 0 else "divisor", torch.from_numpy(value))
            elif node.op_type == "Gemm":
                if attrs != {"alpha": 1., "beta": 1., "transB": 1}:
                    raise ValueError("Unexpected teacher linear transform")
                n_in, n_out = next(widths)
                weight, bias = (arrays[name] for name in node.input[1:])
                if weight.shape != (n_out, n_in) or bias.shape != (n_out,):
                    raise ValueError("Unexpected teacher MLP dimensions")
                layer = torch.nn.Linear(n_in, n_out)
                layer.weight = torch.nn.Parameter(torch.from_numpy(weight), requires_grad=False)
                layer.bias = torch.nn.Parameter(torch.from_numpy(bias), requires_grad=False)
                modules.append(layer)
            else:
                if attrs != {"alpha": 1.}:
                    raise ValueError("Unexpected teacher activation")
                modules.append(torch.nn.ELU())
            source = node.output[0]
        if len(nodes) > 9:
            limits = {}
            for node in nodes[9:11]:
                attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                limits[node.output[0]] = float(numpy_helper.to_array(attrs["value"]))
            clip = nodes[-1]
            if clip.input[0] != source or clip.attribute:
                raise ValueError("Unexpected teacher action bounds")
            lo, hi = (limits[name] for name in clip.input[1:])
            if not np.isfinite([lo, hi]).all() or lo >= hi:
                raise ValueError("Invalid teacher action bounds")
            modules.append(torch.nn.Hardtanh(lo, hi))
            source = clip.output[0]
        if source != graph.output[0].name:
            raise ValueError("Teacher output does not match its MLP")
        self.mlp = torch.nn.Sequential(*modules)
        self.obs_groups = tuple(obs_groups)
        if not all(torch.isfinite(value).all() for value in self.state_dict().values()):
            raise ValueError("Teacher contains non-finite values")
        self.requires_grad_(False)
        self.eval()

    def forward(self, obs):
        flat = torch.cat([obs[group] for group in self.obs_groups], dim=-1)
        return self.mlp((flat - self.mean) / self.divisor)
