"""Single source of the current robot's mechanical and display resources."""

import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[4]
ROBOT_DIRECTORY = Path(__file__).with_name("wonderduck").resolve()
ROBOT_XML = ROBOT_DIRECTORY / "mujoco/robot.xml"
BAM_CALIBRATION_PATH = ROBOT_DIRECTORY / 'mujoco/actuators/wonderduck.json'
BAM_CALIBRATION_SHA256 = 'dc24ebc614f8ff7572848aab0976abe4362aab098e5a7c4d75680a21c02ba58d'
BAM_DEFAULT_KP_FW = 15.0
EXPLICIT_CALIBRATION_SHA256 = frozenset({
    # The independent walking experiment remains on its explicitly selected fit.
    '05f3d32e48259d0018fc7fbd85d92d56ee25e7c216e43d7390e45156c0818de4',
})


def require_current_calibration(path=None):
    """Require the explicitly selected public 013/004 M6 calibration."""
    public = BAM_CALIBRATION_PATH.resolve(strict=True)
    path = public if path is None else Path(path).resolve(strict=True)
    if path != public:
        raise ValueError('Current robot must read the public 013/004 calibration: ' + str(public))
    if hashlib.sha256(path.read_bytes()).hexdigest() != BAM_CALIBRATION_SHA256:
        raise ValueError('Current robot requires the user-selected 013/004 calibration: ' + str(path))
    return path


def require_explicit_calibration(path):
    """Check a command-line selection without letting policy metadata choose it."""
    path = Path(path).resolve(strict=True)
    if path == BAM_CALIBRATION_PATH.resolve(strict=True):
        return require_current_calibration(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest == BAM_CALIBRATION_SHA256:
        return require_current_calibration()
    if digest not in EXPLICIT_CALIBRATION_SHA256:
        raise ValueError('Motor parameters are not an explicitly approved task calibration: ' + str(path))
    return path

SCENE_XML = ROBOT_DIRECTORY / "mujoco/scene.xml"
VISUAL_SCENE_XML = ROBOT_DIRECTORY / "mujoco/scene_visual.xml"
DISPLAY_ASSETS = tuple(ROBOT_DIRECTORY / "display" / name for name in (
    "robot_visual.glb", "robot_kinematics.json",
))


def model_identity():
    """Record the live public source without copying a model into a run."""
    robot = ET.parse(ROBOT_XML).getroot()
    compiler = robot.find('compiler')
    mesh_dir = ROBOT_XML.parent / compiler.get('meshdir', '')
    meshes = [(mesh_dir / node.get('file')).resolve(strict=True)
              for node in robot.findall('./asset/mesh') if node.get('file')]
    paths = (ROBOT_XML, SCENE_XML, VISUAL_SCENE_XML, require_current_calibration(),
             *DISPLAY_ASSETS, *meshes)
    return {
        "directory": str(ROBOT_DIRECTORY),
        "files": {str(path.relative_to(ROBOT_DIRECTORY)):
                  hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    }


def home_joint_positions():
    """Read the complete joint HOME from the shared scene in XML joint order."""
    robot = ET.parse(ROBOT_XML).getroot()
    names = [node.get('name') for node in robot.findall('./worldbody//joint')]
    roots = robot.findall('./worldbody//freejoint')
    scene = ET.parse(SCENE_XML).getroot()
    key = scene.find('./keyframe/key[@name="home"]')
    if key is None or len(roots) != 1 or len(names) != 14 or len(set(names)) != 14:
        raise ValueError('Shared robot requires one floating root and fourteen HOME joints')
    values = [float(value) for value in key.get('qpos').split()]
    if len(values) != 21 or not all(math.isfinite(value) for value in values):
        raise ValueError('Shared HOME must contain a complete finite floating pose and fourteen joints')
    return dict(zip(names, values[7:]))


def require_source_root(path):
    """Reject private runtime bundles at current training entry points."""
    if Path(path).resolve(strict=True) != SOURCE_ROOT:
        raise ValueError(f"Training must use the public checkout: {SOURCE_ROOT}")
    return SOURCE_ROOT


def require_campaign_model(bundle, manifest):
    """Reject private or stale campaign models before allocating a GPU slot."""
    if set(manifest["variants"]) != {"original"}:
        raise ValueError("Current campaigns use one shared robot, without model variants")
    definition = manifest["variants"]["original"]
    source = require_source_root(Path(bundle) / definition["runtime"])
    actual = model_identity()["files"]["mujoco/robot.xml"]
    if definition["model_sha256"] != actual:
        raise ValueError("Campaign model hash differs from the shared robot; prepare it again")
    actual_identity = model_identity()
    if manifest['model_identity'] != actual_identity:
        raise ValueError('Prepared shared resources changed; prepare the campaign again')
    for relative, expected in manifest['source_files_sha256'].items():
        path = source / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Prepared source changed: ' + relative)
    return source
