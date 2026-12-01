"""Task contact selections on the current public robot geometry."""

import mujoco


_BASE_GROUND_CONTACT_GEOMS = {
    "trunk_base": "trunk_base_ground_collision",
    "left_hip_roll": "left_hip_roll_ground_collision",
    "right_hip_roll": "right_hip_roll_ground_collision",
    "left_knee": "left_knee_ground_collision",
    "right_knee": "right_knee_ground_collision",
    "left_foot": "left_foot_collision",
    "right_foot": "right_foot_collision",
    "head_roll": "head_roll_ground_collision",
    "mouth": "mouth_ground_collision",
    "head_bottom": "head_bottom_ground_collision",
}

# Stand follows the archived part selection, using only current public CAD.
GROUND_CONTACT_GEOMS = {
    **_BASE_GROUND_CONTACT_GEOMS,
    "left_knee": "left_knee_self_collision_0",
    "right_knee": "right_knee_self_collision_0",
    "left_hip_pitch": "left_hip_pitch_full_4_collision",
    "right_hip_pitch": "right_hip_pitch_full_4_collision",
    "trunk_shell_left": "trunk_base_self_collision_1",
    "trunk_shell_right": "trunk_base_self_collision_2",
}
SELF_COLLISION_GEOMS = {
    "battery_cell": "battery_cell_self_collision",
    "power_board": "power_board_self_collision",
    "board_mount": "board_mount_self_collision",
}
# Walking keeps exactly the Stand shins and all three purple rear parts.
WALK_SELF_COLLISION_GEOMS = {
    'left_knee': 'left_knee_self_collision_0',
    'right_knee': 'right_knee_self_collision_0',
    **SELF_COLLISION_GEOMS,
}

FOOT_COLLISION_GEOMS = {
    side: (f'{side}_foot_collision', f'{side}_foot_upper_collision')
    for side in ('left', 'right')
}
GROUND_UPPER_FOOT_GEOMS = tuple(FOOT_COLLISION_GEOMS[side][1] for side in ('left', 'right'))
# Robot-side friction must also take effect below the floor's nominal value.
GROUND_FRICTION_PRIORITY_GEOMS = tuple(GROUND_CONTACT_GEOMS.values()) + GROUND_UPPER_FOOT_GEOMS


def foot_collision_geom_names(side):
    """Return the complete public foot plate, including its upper structure."""
    if side not in FOOT_COLLISION_GEOMS:
        raise ValueError('Foot collision selection requires left or right')
    return FOOT_COLLISION_GEOMS[side]


def _select_complete_foot_meshes(spec):
    meshes = {
        'left_foot_collision': 'c_left_foot_plate',
        'right_foot_collision': 'c_right_full_foot_plate',
        'left_foot_upper_collision': 'c_left_foot_upper',
        'right_foot_upper_collision': 'c_right_full_foot_upper',
    }
    for name, mesh in meshes.items():
        if spec.geom(name) is None or spec.mesh(mesh) is None:
            raise ValueError(f'Missing public complete foot part: {name}, {mesh}')
        spec.geom(name).meshname = mesh

# The user disabled the existing blue ankle brackets in every task profile.
DISABLED_CONTACT_GEOMS = tuple(
    f"{side}_ankle_full_1_collision" for side in ("left", "right")
)

HEAD_BODY_CLEARANCE_MARGIN = 0.002


def robot_geometries(spec):
    """Select only robot descendants, preserving independent scene props."""
    if spec.body('trunk_base') is None:
        raise ValueError('Shared robot XML is missing trunk_base')
    for geom in spec.geoms:
        body = geom.parent
        while body.name != 'world':
            if body.name == 'trunk_base':
                yield geom
                break
            body = body.parent


def add_ground_contacts(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Select Stand supports and internal self contacts on the current CAD."""
    if spec.site("mouth_tip") is None:
        raise ValueError("Shared robot XML is missing the confirmed mouth_tip site")
    for geom in robot_geometries(spec):
        geom.contype = geom.conaffinity = 0
    for names, mask in ((GROUND_CONTACT_GEOMS.values(), (1, 3)),
                        (SELF_COLLISION_GEOMS.values(), (2, 2))):
        for name in names:
            geom = spec.geom(name)
            if geom is None:
                raise ValueError(f"Missing public Stand collision part: {name}")
            geom.contype, geom.conaffinity = mask
            geom.condim = 3
            geom.priority = 1 if name in GROUND_FRICTION_PRIORITY_GEOMS else 0
            geom.friction[0] = 1.
    for name in GROUND_UPPER_FOOT_GEOMS:
        geom = spec.geom(name)
        if geom is None:
            raise ValueError(f'Missing public upper foot collision part: {name}')
        geom.contype, geom.conaffinity = 1, 3
        geom.priority = 1
    for side in ("left", "right"):
        for geom_name, mesh in (
            (f"{side}_foot_collision", f"c_{side}_foot_plate"),
            (f"{side}_hip_roll_ground_collision", f"c_{side}_hip_support"),
            (f"{side}_knee_self_collision_0", f"c_{side}_shin_support"),
        ):
            if spec.mesh(mesh) is None:
                raise ValueError(f"Missing public Stand contact mesh: {mesh}")
            # All meshes retain their source frames. In particular, the foot
            # keeps the ankle-to-foot transform and its observation site.
            spec.geom(geom_name).meshname = mesh
    return spec


def add_walk_contacts(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Use complete VelStand feet, Stand shins and its self-only rear region."""
    add_ground_contacts(spec)
    for name in GROUND_UPPER_FOOT_GEOMS:
        spec.geom(name).priority = 0
    _select_complete_foot_meshes(spec)
    feet = {name for names in FOOT_COLLISION_GEOMS.values() for name in names}
    internal = set(WALK_SELF_COLLISION_GEOMS.values())
    for geom in robot_geometries(spec):
        geom.contype = 1 if geom.name in feet else 2 if geom.name in internal else 0
        geom.conaffinity = 3 if geom.name in feet else 2 if geom.name in internal else 0
    return spec


def add_full_contacts(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Extend Stand contacts to all selected parts, keeping blue brackets off."""
    add_ground_contacts(spec)
    for name in GROUND_UPPER_FOOT_GEOMS:
        spec.geom(name).priority = 0
    # Compound Stand hips and shins already cover these single pieces.
    replaced = {f'{side}_{part}_full_1_collision'
                for side in ('left', 'right') for part in ('hip_roll', 'knee')}
    added = {'trunk_base_self_collision_0', 'trunk_base_self_collision_3',
             'left_foot_upper_collision', 'right_foot_upper_collision'}
    for name in added:
        if spec.geom(name) is None:
            raise ValueError(f'Missing full-contact part: {name}')
    for geom in spec.geoms:
        if geom.name in replaced or geom.name in DISABLED_CONTACT_GEOMS:
            continue
        if '_full_' in geom.name or geom.name in added:
            geom.contype, geom.conaffinity = 1, 3
            geom.condim = 1 if geom.name.endswith('_servo_collision') else 3
    _select_complete_foot_meshes(spec)
    # Filter mounting surfaces inside the hollow head, as in the previous full
    # profile, without disabling head contacts with the rest of the robot.
    spec.add_exclude(name='head_mount', bodyname1='neck_pitch', bodyname2='head_roll')
    spec.add_exclude(name='jaw_mount', bodyname1='neck_pitch', bodyname2='mouth')
    return spec
