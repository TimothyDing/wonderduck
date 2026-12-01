"""Load a verified fitted PD actuator and retain the canonical M6 equations."""

import hashlib
from contextlib import contextmanager
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from bam.actuator import TorchBackend, VoltageControlledActuator
from bam.actuators import actuators
from bam.model import load_model_from_dict
from bam.parameter import Parameter
from bam.testbench import Pendulum

from mjlab_microduck.wonderduck.cpu_actuator import WonderduckActuator
from mjlab_microduck.wonderduck.robot.resources import BAM_DEFAULT_KP_FW


SCHEMA_NAME = 'fitted_pd'
DELAY_STEPS = {'current': (1, 2), 'official': (3, 6), 'combined': (1, 6)}
SERVO_FIRMWARE = dict(kp=BAM_DEFAULT_KP_FW, ki=0, kd=0, min_drive=0,
                      deadband_cw=2, deadband_ccw=2)


class CalibratedServoActuator(WonderduckActuator):
    """Pure P servo law with the selected bench firmware settings."""

    def initialize(self):
        super().initialize()
        self.model.minimum_pwm = Parameter(0., 0., 0., optimize=False)
        self.model.deadband_rad = Parameter(math.tau * 2 / 4096,
                                            0., .02, optimize=False)
        self.model.firmware_d_gain = Parameter(0., 0., .02, optimize=False)


class SlewServoActuator(CalibratedServoActuator):
    """Bench pure-P control with its fitted gain and internal target slew."""

    def __init__(self):
        VoltageControlledActuator.__init__(self, Pendulum, vin=7.7, kp=BAM_DEFAULT_KP_FW,
            error_gain=.166, max_pwm=1.)
        self.q_target_smooth = None
        self._reset_mask = None

    def initialize(self):
        super().initialize()
        self.model.error_gain_ratio = Parameter(1., .1, 10.)
        self.model.max_velocity = Parameter(100., 100., 100., optimize=False)

    def prepare_state(self, q):
        if isinstance(q, torch.Tensor):
            self.q_target_smooth = q.clone()
            self._reset_mask = torch.ones_like(q, dtype=torch.bool)
        else:
            self.q_target_smooth = np.array(q, copy=True)
            self._reset_mask = np.ones_like(q, dtype=bool)

    def reset(self, env_ids=None):
        if self.q_target_smooth is None:
            return
        if env_ids is None:
            self._reset_mask[...] = True
        else:
            self._reset_mask[env_ids] = True

    def compute_control(self, q_target, q, dq, dt):
        del dq  # Pure-P firmware: D=0.
        tensor = isinstance(q, torch.Tensor)
        if self.q_target_smooth is None:
            self.prepare_state(q)
        select = torch.where if tensor else np.where
        previous = select(self._reset_mask, q, self.q_target_smooth)
        step = self.model.max_velocity.value * dt
        smooth = self.backend.clamp(q_target, previous - step, previous + step)
        if tensor:
            self.q_target_smooth.copy_(smooth)
            self._reset_mask.fill_(False)
            outside = torch.abs(smooth - q) > self.model.deadband_rad.value
        else:
            self.q_target_smooth[...] = smooth
            self._reset_mask[...] = False
            outside = np.abs(smooth - q) > self.model.deadband_rad.value
        duty = self.error_gain * self.model.error_gain_ratio.value * self.kp * (smooth - q)
        self.duty_cycle = self.backend.clamp(duty * outside, -self.max_pwm, self.max_pwm)
        return self.vin * self.duty_cycle


def servo_actuator_class(parameters):
    """Select an explicit measured control format; reject incomplete formats."""
    slew = {'error_gain_ratio', 'max_velocity'}
    if slew <= parameters.keys():
        if any(not math.isfinite(parameters[name]) or parameters[name] <= 0. for name in slew):
            raise ValueError('Fitted servo gain and target velocity must be positive and finite')
        return SlewServoActuator
    if slew & parameters.keys() or 'firmware_gain' not in parameters:
        raise ValueError('Servo calibration must declare its complete feedback control format')
    return CalibratedServoActuator


@contextmanager
def servo_actuator_registry(parameters):
    """Load an explicitly selected motor without changing subsequent models."""
    previous = actuators.get('servo_p')
    actuators['servo_p'] = servo_actuator_class(parameters)
    try:
        yield
    finally:
        if previous is None:
            del actuators['servo_p']
        else:
            actuators['servo_p'] = previous


def calibration_firmware(value):
    """Resolve the controller that actually consumes the calibration parameters."""
    if value['actuator'] == SCHEMA_NAME:
        return value['firmware']
    if value['actuator'] == 'servo_p':
        return dict(SERVO_FIRMWARE, kp=BAM_DEFAULT_KP_FW
                    if servo_actuator_class(value) is SlewServoActuator else 66)
    if value['actuator'] == 'identified':
        return dict(kp=66)
    raise ValueError('Unsupported calibrated motor control law')


class FittedPDActuator(WonderduckActuator):
    def __init__(self):
        super().__init__()
        self.kp, self.kd = 96., 56.
        self._feedback_velocity = None

    def set_feedback_velocity(self, velocity):
        """Separate output-encoder D feedback from motor back-EMF speed."""
        self._feedback_velocity = velocity

    def initialize(self):
        super().initialize()
        self.model.firmware_d_gain = Parameter(0., 0., .02, optimize=False)

    def compute_control(self, q_target, q, dq, dt):
        del dt
        if self._feedback_velocity is not None:
            dq = self._feedback_velocity
        error = q_target - q
        sign = torch.sign(error) if isinstance(self.backend, TorchBackend) else np.sign(error)
        outside = (torch.abs(error) if isinstance(self.backend, TorchBackend) else np.abs(error)) \
            > self.model.deadband_rad.value
        duty = (self.model.firmware_gain.value * self.kp * error
                - self.model.firmware_d_gain.value * self.kd * dq
                + self.model.minimum_pwm.value * sign) * outside
        self.duty_cycle = self.backend.clamp(duty, -self.max_pwm, self.max_pwm)
        return self.vin * self.duty_cycle


def register_fitted_actuator():
    registered = actuators.get(SCHEMA_NAME)
    if registered is not None and registered is not FittedPDActuator:
        raise RuntimeError('Fitted PD schema is already registered by an incompatible actuator')
    actuators[SCHEMA_NAME] = FittedPDActuator


def validate_calibration(value):
    if (value['model'] != 'm6' or value['actuator'] != SCHEMA_NAME
            or value['firmware'] != dict(kp=96, ki=0, kd=56, min_drive=12)):
        raise ValueError('Expected the fitted M6 fixed-PD calibration')
    if any(not math.isfinite(float(item)) for item in value.values()
           if isinstance(item, (float, int))):
        raise ValueError('Calibration parameters must be finite')
    names = ('kt', 'R', 'armature', 'firmware_gain', 'firmware_d_gain',
             'minimum_pwm', 'deadband_rad', 'command_delay', 'q_offset',
             'friction_base', 'friction_stribeck', 'friction_viscous',
             'load_friction_motor', 'load_friction_external',
             'load_friction_motor_stribeck', 'load_friction_external_stribeck',
             'load_friction_motor_quad', 'load_friction_external_quad',
             'dtheta_stribeck', 'alpha')
    for name in names:
        if not math.isfinite(float(value[name])) or (name != 'q_offset' and value[name] < 0.):
            raise ValueError(f'Invalid fitted parameter: {name}')
    if any(value[name] <= 0. for name in ('kt', 'R', 'armature', 'dtheta_stribeck', 'alpha')):
        raise ValueError('Motor constants, inertia and Stribeck scales must be positive')
    return value


def load_calibration(path):
    return validate_calibration(json.loads(Path(path).read_text()))


def validate_actuator_parameters(value):
    if value['actuator'] == SCHEMA_NAME:
        return validate_calibration(value)
    if value['actuator'] not in ('identified', 'servo_p') or value['model'] != 'm6':
        raise ValueError('Unsupported calibrated motor control law')
    if (any(not math.isfinite(float(v)) for v in value.values() if isinstance(v, (int, float)))
            or any(value[k] <= 0 for k in ('kt', 'R', 'armature', 'dtheta_stribeck', 'alpha'))):
        raise ValueError('Invalid wonderduck M6 motor parameters')
    return value


def load_fitted_model(parameters, vin=7.7):
    validate_actuator_parameters(parameters)
    if parameters['actuator'] == SCHEMA_NAME:
        register_fitted_actuator()
    elif parameters['actuator'] != 'servo_p':
        from mjlab_microduck.wonderduck.cpu_actuator import register_wonderduck_actuator

        register_wonderduck_actuator()
    if parameters['actuator'] == 'servo_p':
        with servo_actuator_registry(parameters):
            model = load_model_from_dict(parameters)
    else:
        model = load_model_from_dict(parameters)
    model.actuator.vin = vin
    model.actuator.kp = calibration_firmware(parameters)['kp']
    return model


def import_calibration_package(archive, output):
    """Read checked data from a handoff archive, without importing its code."""
    with ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read('manifest.json'))
        candidates = []
        for item in manifest['files']:
            contents = bundle.read(item['file'])
            if hashlib.sha256(contents).hexdigest() != item['sha256']:
                raise ValueError(f"Handoff manifest mismatch: {item['file']}")
            if item['file'].endswith('.json'):
                value = json.loads(contents)
                if isinstance(value, dict) and value.get('model') == 'm6' and 'firmware_d_gain' in value:
                    candidates.append((item, value))
        if len(candidates) != 1:
            raise ValueError('Expected exactly one selected fixed-PD M6 parameter file')
        item, value = candidates[0]
        control = json.loads(bundle.read('pd_control_selected.json'))
    value['actuator'] = SCHEMA_NAME
    value['firmware'] = control['fixed_firmware']
    for name in ('firmware_gain', 'firmware_d_gain', 'minimum_pwm', 'command_delay'):
        if value[name] != control[name]:
            raise ValueError(f'Parameter selection and fixed-PD controller disagree: {name}')
    output.mkdir(parents=True, exist_ok=False)
    path = output / 'parameters.json'
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    load_calibration(path)
    provenance = dict(archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
                      source_parameter_file=item['file'], source_parameter_sha256=item['sha256'],
                      parameter_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      status=manifest['status'], firmware=value['firmware'],
                      rig_offset_used_for_robot=False, fitted_delay_s=value['command_delay'])
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return path


def attach_policy_calibration(model_path, record):
    """Make the exported policy carry the exact actuator data needed for replay."""
    import onnx

    path = Path(record['path'])
    contents = path.read_text()
    if hashlib.sha256(contents.encode()).hexdigest() != record['sha256']:
        raise ValueError('Export calibration changed after training configuration')
    value = dict(record, parameters_json=contents)
    value.pop('path')
    model = onnx.load(model_path)
    metadata = {item.key: item.value for item in model.metadata_props}
    metadata['actuator_calibration'] = json.dumps(value, allow_nan=False)
    onnx.helper.set_model_props(model, metadata)
    onnx.save(model, model_path)


def environment_calibration(env_cfg):
    """Describe the actual fitted actuator, including randomized command lag."""
    from mjlab_microduck.wonderduck.actuator.fitted_bam import FittedBamActuatorCfg

    actuators = env_cfg.scene.entities['robot'].articulation.actuators
    calibrated = [a for a in actuators if a.json_path and
                  json.loads(Path(a.json_path).read_text())['actuator'] in ('identified', 'servo_p', SCHEMA_NAME)]
    if not calibrated:
        return None
    if len(actuators) != 1 or len(calibrated) != 1:
        raise ValueError('Portable fitted export requires one shared actuator configuration')
    actuator, = calibrated
    lags = (actuator.delay_min_lag, actuator.delay_max_lag)
    modes = {steps: name for name, steps in DELAY_STEPS.items()}
    if lags not in modes or not math.isclose(env_cfg.sim.mujoco.timestep, .005, abs_tol=1e-12):
        raise ValueError('Fitted export requires a verified 5ms delay group')
    parameters = Path(actuator.json_path).resolve(strict=True)
    value = validate_actuator_parameters(json.loads(parameters.read_text()))
    firmware = calibration_firmware(value)
    if (actuator.kp_fw != firmware['kp']
            or isinstance(actuator, FittedBamActuatorCfg) != (value['actuator'] in ('servo_p', SCHEMA_NAME))):
        raise ValueError('Exported firmware gain differs from the fitted actuator')
    result = dict(path=str(parameters), sha256=hashlib.sha256(parameters.read_bytes()).hexdigest(),
                delay_mode=modes[lags], delay_steps=list(lags),
                fitted_delay_s=value['command_delay'], firmware=firmware,
                q_offset_applied=False)
    if actuator.backlash_total_deg:
        from mjlab_microduck.wonderduck.robot.gear_play import GearPlaySpec

        robot = env_cfg.scene.entities['robot']
        if (not isinstance(robot.spec_fn, GearPlaySpec)
                or robot.spec_fn.total_deg != actuator.backlash_total_deg):
            raise ValueError('Exported gear play differs from the physical model')
        from mjlab_microduck.wonderduck.robot.gear_play import gear_play_metadata

        result['gear_play'] = gear_play_metadata(actuator.backlash_total_deg)
    return result


def restore_checkpoint_calibration(env_cfg, checkpoint):
    """Restore campaign calibration before constructing an export environment."""
    receipt = Path(checkpoint).parent / 'model-training.json'
    if not receipt.exists():
        return
    from mjlab_microduck.wonderduck.actuator.fitted_bam import configure_calibration

    record = json.loads(receipt.read_text())
    calibration = record['actuator_calibration']
    path = Path(calibration['path']).resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != calibration['sha256']:
        raise ValueError('Checkpoint calibration changed after training')
    actual = configure_calibration(env_cfg, path, calibration['delay_mode'],
        backlash_total_deg=calibration.get('gear_play', {}).get('total_deg', 0.))
    if tuple(actual['delay_steps']) != tuple(calibration['delay_steps']):
        raise ValueError('Checkpoint and export actuator delays differ')
    if actual.get('gear_play') != calibration.get('gear_play'):
        raise ValueError('Checkpoint and export mechanical gear play differ')


def policy_calibration(model_path, *, allow_firmware_mismatch=False):
    import onnx

    model = onnx.load(model_path, load_external_data=False)
    metadata = {item.key: item.value for item in model.metadata_props}
    if 'actuator_calibration' not in metadata:
        return None
    record = json.loads(metadata['actuator_calibration'])
    if hashlib.sha256(record['parameters_json'].encode()).hexdigest() != record['sha256']:
        raise ValueError('Policy calibration hash mismatch')
    parameters = validate_actuator_parameters(json.loads(record['parameters_json']))
    if parameters['actuator'] == 'servo_p':
        expected_firmware = calibration_firmware(parameters)
        recorded_firmware = record['firmware']
        if recorded_firmware != expected_firmware:
            kp_only_difference = (
                allow_firmware_mismatch
                and isinstance(recorded_firmware, dict)
                and recorded_firmware.keys() == expected_firmware.keys()
                and all(recorded_firmware[name] == expected_firmware[name]
                        for name in expected_firmware if name != 'kp')
                and isinstance(recorded_firmware.get('kp'), (int, float))
                and math.isfinite(recorded_firmware['kp'])
                and recorded_firmware['kp'] > 0.
            )
            if not kp_only_difference:
                raise ValueError('Policy firmware differs from the calibrated servo P profile')
    if record['delay_mode'] not in DELAY_STEPS:
        raise ValueError('Unknown policy actuator delay mode')
    expected = list(DELAY_STEPS[record['delay_mode']])
    if record['delay_steps'] != expected or record['q_offset_applied'] is not False:
        raise ValueError('Policy delay or joint-zero convention does not match its calibration')
    if 'gear_play' in record:
        from mjlab_microduck.wonderduck.robot.gear_play import gear_play_metadata

        gear = record['gear_play']
        if gear != gear_play_metadata(gear['total_deg']):
            raise ValueError('Unsupported exported mechanical gear play contract')
    return record
