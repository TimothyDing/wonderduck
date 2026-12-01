"""The wonderduck deployment path of infer_policy.py.

`wonderduck-robot-src` ships no motor calibration, and the deployed policies
(model-defaults/walk.onnx, Model/velocity.onnx, …) all carry
`actuator_calibration.sha256 = dc24ebc6…` + `delay_steps [3,6]` +
`policy_joint_reference`. Running them through the bundled `xl330/m6` model at
kp_fw=200 with the microduck STAND2 reference is a sim/real mismatch in the
motor friction model, the reflected armature (1.8e-3 vs 6.3e-4 kg·m²) and a
~4 deg joint-observation offset; it is why they "walk badly" in this rehearsal.

These tests lock the three pieces that fix it:
  * --calibration loads the fitted servo file (kp from its own firmware block),
  * the joint reference is read from the ONNX metadata,
  * the training walking contact profile can be applied to a scene.

Ablation on Model/velocity.onnx (cmd +0.2 m/s, 20 s, 5 seeds) — distance, falls:
  bundled xl330/m6 kp200, legacy pose ...  1.65 m, 3/5 fall
  + ONNX joint reference ................  1.72 m, 3/5 fall
  + --calibration (fitted servo file) ...  3.10 m, 0/5 fall
  fitted model but with the bundled armature ... 0.91 m, 5/5 fall
  bundled model but with the fitted armature ... 1.20 m, 0/5 fall
So the difference is not a single scalar: the fitted file's friction law
(alpha 0.66 vs 8.68, dtheta_stribeck 0.98 vs 2.89) plus its 2.9x lower rotor
inertia are what make the gait work. Keep them together — do not "fix" kp alone.
"""

import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
CALIB = REPO / "src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/actuators/wonderduck.json"
SCENE = REPO / "src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/scene_groundcontact.xml"


@pytest.fixture(scope="module")
def ip():
    spec = importlib.util.spec_from_file_location(
        "infer_policy_wd", REPO / "scripts" / "infer_policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_default_calibration_is_the_shipped_servo_fit(ip):
    """The preset must point at the file the ONNX metadata was exported with."""
    path = REPO / ip.DEFAULT_CALIBRATION_JSON
    assert path.is_file()
    parameters = json.loads(path.read_text())
    assert parameters["actuator"] == "servo_p"
    assert parameters["model"] == "m6"
    # The stub policies record this digest; a mismatch means the preset drifted.
    import hashlib
    assert hashlib.sha256(path.read_bytes()).hexdigest().startswith("dc24ebc6")


def test_calibration_loader_uses_the_files_own_firmware_gain(ip):
    model, firmware = ip.load_calibration_bam(str(REPO / ip.DEFAULT_CALIBRATION_JSON), 7.4, None, 0.0)
    assert firmware["kp"] == ip.CALIBRATION_DEFAULT_KP_FW
    assert model.actuator.kp == ip.CALIBRATION_DEFAULT_KP_FW
    # The fitted fit, not the bundled xl330/m6 numbers.
    assert model.kt.value != pytest.approx(0.366013, abs=1e-5)
    assert model.actuator.get_extra_inertia() == pytest.approx(6.3116e-4, rel=1e-3)
    # Explicit override still works (parity with --kp-fw on the legacy path).
    overridden, _ = ip.load_calibration_bam(str(REPO / ip.DEFAULT_CALIBRATION_JSON), 7.4, 42.0, 0.0)
    assert overridden.actuator.kp == 42.0


def test_calibration_rejects_a_current_limit_it_cannot_model(ip):
    with pytest.raises(ValueError, match="current limit"):
        ip.load_calibration_bam(str(REPO / ip.DEFAULT_CALIBRATION_JSON), 7.4, None, 1.75)


def test_calibration_differs_from_the_bundled_model_in_the_dc_constants(ip):
    """The duty-cycle gains are close; the DC model is what actually differs.

    (Corrects an earlier note that claimed a 5.7x stiffness difference — that
    number forgot the fitted law's own error_gain=0.166. Measured duty/rad is
    0.544 fitted vs 0.575 bundled, i.e. parity. What really changes is kt/R and
    above all the reflected armature: 6.3e-4 vs 1.8e-3, ~2.9x.)
    """
    fitted, _ = ip.load_calibration_bam(str(REPO / ip.DEFAULT_CALIBRATION_JSON), 7.4, None, 0.0)
    legacy = ip.load_bam_model(ip.BAM_KP_FW, 7.4, None)
    f = fitted.actuator
    fitted_duty = f.error_gain * f.model.error_gain_ratio.value * f.kp
    legacy_duty = legacy.actuator.error_gain * legacy.actuator.kp
    assert fitted_duty == pytest.approx(0.544, abs=0.005)
    assert legacy_duty == pytest.approx(0.575, abs=0.005)
    assert fitted_duty / legacy_duty == pytest.approx(0.945, abs=0.01)
    # The parts that DO differ materially.
    assert fitted.kt.value != pytest.approx(legacy.kt.value, rel=1e-3)
    assert fitted.R.value != pytest.approx(legacy.R.value, rel=1e-3)
    assert (legacy.actuator.get_extra_inertia()
            / fitted.actuator.get_extra_inertia()) == pytest.approx(2.86, abs=0.05)


def test_joint_reference_comes_from_onnx_metadata(ip, tmp_path):
    onnx = REPO.parent / "Model" / "velocity.onnx"
    if not onnx.is_file():
        pytest.skip("Model/velocity.onnx not present")
    import onnxruntime as ort
    session = ort.InferenceSession(str(onnx))
    ref = ip.onnx_joint_reference(session)
    assert ref is not None and ref.shape == (14,)
    home = ip.scene_home_reference(str(SCENE), 14)
    assert home is not None
    assert np.allclose(ref, home, atol=1e-6)
    # And it differs from the legacy microduck STAND2 constant it replaces.
    assert not np.allclose(ref, ip.DEFAULT_POSE, atol=1e-3)
    assert np.degrees(abs(ref[2] - ip.DEFAULT_POSE[2])) > 4.0


def test_scene_home_reference_reads_the_keyframe(ip):
    home = ip.scene_home_reference(str(SCENE), 14)
    assert home is not None and home.shape == (14,)
    assert home[0] == pytest.approx(-0.0107378655, abs=1e-9)
    assert ip.scene_home_reference(str(SCENE), 13) is None  # wrong joint count


def test_walk_contacts_switch_the_sole_to_the_foot_plate(ip):
    plain = mujoco.MjModel.from_xml_path(str(SCENE))
    spec = ip.walk_contact_spec_transform(mujoco.MjSpec.from_file(str(SCENE)))
    walk = spec.compile()

    def foot_geoms(model):
        out = {}
        for g in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
            if name and name.startswith(("left_foot", "right_foot")):
                out[name] = (int(model.geom_contype[g]), int(model.geom_conaffinity[g]))
        return out

    plain_feet, walk_feet = foot_geoms(plain), foot_geoms(walk)
    # Stock scene: only the ankle housing collides; the upper foot is disabled.
    assert plain_feet["left_foot_upper_collision"] == (0, 0)
    assert walk_feet["left_foot_upper_collision"] == (1, 3)
    assert walk_feet["right_foot_collision"] == (1, 3)
    # Complete foot plate is a different (larger) collision mesh than the ankle.
    assert plain.geom_rbound[plain.geom("left_foot_collision").id] != pytest.approx(
        walk.geom_rbound[walk.geom("left_foot_collision").id], abs=1e-6)


def test_delay_metadata_is_read_in_physics_steps(ip, tmp_path):
    onnx = REPO.parent / "Model" / "velocity.onnx"
    if not onnx.is_file():
        pytest.skip("Model/velocity.onnx not present")
    import onnxruntime as ort
    assert ip.onnx_delay_steps(ort.InferenceSession(str(onnx))) == (3, 6)
