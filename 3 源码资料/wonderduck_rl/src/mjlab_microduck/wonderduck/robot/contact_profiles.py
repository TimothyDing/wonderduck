"""Apply the task's training collision rules to CPU inference scenes."""

from pathlib import Path


CONTACT_PROFILES = ("walk", "ground", "full")


def training_contact_profile(spec_factory):
    """Name the collision model used by an wonderduck training environment."""
    from mjlab_microduck.wonderduck.robot.gear_play import GearPlaySpec

    if isinstance(spec_factory, GearPlaySpec):
        spec_factory = spec_factory.base_spec_fn
    profiles = {
        "get_wonderduck_walk_spec": "walk",
        "get_wonderduck_contact_spec": "ground",
        "get_full_contact_spec": "full",
    }
    name = spec_factory.__name__
    if name not in profiles:
        raise ValueError(f"Unknown training collision model: {name}")
    return profiles[name]


def policy_contact_profile(path, role, *, wonderduck=True):
    """Read exported contacts, or identify an existing task-labelled policy."""
    import onnx

    path = Path(path)
    model = onnx.load(path, load_external_data=False)
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    declared = metadata.get('collision_profile')
    if declared is not None and declared not in CONTACT_PROFILES:
        raise ValueError(f"{path}: invalid collision_profile {declared!r}")
    stem = path.stem.lower()
    recovery = stem == 'recovery' or stem.startswith('recovery_')
    if wonderduck and ((role in ("standing", "sit", "sitstand", "squatstand", "ground_pick",
                                 "roulade", "headstand", "jump", "kick_left", "kick_right") and not recovery) or
                       metadata.get('command_encoding') in ('roll_phase', 'headstand_phase', 'jump_once')):
        # The current task contract selects the shared Stand contacts. Old
        # exports retain their historical metadata; they do not select CAD.
        return "ground"
    if "collision_profile" in metadata:
        profile = metadata["collision_profile"]
        return profile

    if metadata.get("command_encoding") in ("roll_phase", "headstand_phase"):
        return "full"
    # These are the task labels used by the policy download/publish commands.
    # In particular, the --walking slot can hold Velocity or VelStand, while
    # --standing can hold StandUp or the separate Recovery task.
    for label, profile in (
        ("velocity", "walk"), ("alpha_walking", "walk"),
        ("velstand", "full"), ("walking", "full"), ("recovery", "full"),
    ):
        if stem == label or stem.startswith(label + "_"):
            return profile
    if role in ("standing", "sit", "sitstand", "squatstand", "ground_pick"):
        return "ground"
    if role == "headstand":
        return "full"
    if role == "roulade":
        return "ground"
    if role == "jump":
        return "full"
    if role in ("kick_left", "kick_right", "slope"):
        return "walk"
    raise ValueError(
        f"{path}: cannot distinguish Velocity from VelStand in --{role}; "
        "use an export containing collision_profile metadata or a task-labelled "
        "filename (velocity.onnx / walking.onnx / velstand.onnx)"
    )


def resolve_contact_profile(*, policy_profiles=(), ground_contact=False, override=None):
    """Use each policy's contacts; combined policies share the broadest model."""
    if override is not None:
        if override not in CONTACT_PROFILES:
            raise ValueError(f"Unknown collision profile: {override}")
        return override
    if policy_profiles:
        return max(policy_profiles, key=CONTACT_PROFILES.index)
    # With no policy (HOME inspection), this flag selects ground contacts.
    return "ground" if ground_contact else "walk"


def apply_contact_profile(spec, *, wonderduck, profile=None, wonderduck_contacts=None):
    """Preserve scene objects while matching the robot's training configuration."""
    if wonderduck:
        if wonderduck_contacts is None:
            from mjlab_microduck.wonderduck.robot import wonderduck_contact as wonderduck_contacts

        if profile == "full":
            return wonderduck_contacts.add_full_contacts(spec)
        if profile == "ground":
            wonderduck_contacts.add_ground_contacts(spec)
        elif profile in (None, "walk"):
            wonderduck_contacts.add_walk_contacts(spec)
        else:
            raise ValueError(f"Unknown collision profile: {profile}")
    # Keep this loader independent of mjlab's task discovery. The CPU viewer
    # must not initialize the GPU training registry to change contact rules.
    # These are the overrides of the training CollisionCfg, checked against
    # actual compiled Entity models for all five task families.
    servo_counts = {}
    for geom in spec.geoms:
        if not wonderduck and geom.meshname == "xl330" and (geom.contype or geom.conaffinity):
            body = geom.parent.name
            index = servo_counts.get(body, 0)
            servo_counts[body] = index + 1
            geom.name = f"{body}_{index}_servo_collision"
        if not wonderduck and geom.name.endswith("_collision"):
            geom.contype = geom.conaffinity = 1
            geom.condim = 1
        if geom.name in ("left_foot_collision", "right_foot_collision"):
            geom.contype = 1
            geom.conaffinity = 3 if wonderduck else 1
            geom.condim = 3
            geom.priority = 1
            geom.friction[0] = 1.
    return spec
