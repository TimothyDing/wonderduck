"""ONNX metadata in action-channel order, excluding passive coordinates."""

from mjlab.rl.exporter_utils import get_base_metadata


def get_policy_metadata(env, run_path):
    """Describe the joints the policy actually commands, including their HOME."""
    metadata = get_base_metadata(env, run_path)
    robot = env.scene["robot"]
    action = env.action_manager.get_term("joint_pos")
    indices = action.target_ids.cpu().tolist()
    names = list(action.target_names)
    if names != [robot.joint_names[index] for index in indices]:
        raise ValueError("Policy action names differ from their joint indices")
    controls = {actuator.target.split("/")[-1]: actuator.id
                for actuator in robot.spec.actuators}
    control_ids = [controls[name] for name in names]
    metadata.update(
        joint_names=names,
        default_joint_pos=",".join(format(value, ".9g") for value in
                                 robot.data.default_joint_pos[0, indices].cpu().tolist()),
        policy_joint_reference=",".join(format(value, ".9g") for value in
                                       action.offset[0].cpu().tolist()),
        joint_stiffness=env.sim.mj_model.actuator_gainprm[control_ids, 0].tolist(),
        joint_damping=(-env.sim.mj_model.actuator_biasprm[control_ids, 2]).tolist(),
    )
    return metadata
