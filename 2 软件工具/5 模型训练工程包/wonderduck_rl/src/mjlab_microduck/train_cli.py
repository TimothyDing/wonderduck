"""`train` console script — deliberately identical to mjlab's own, plus VRAM sizing.

This project must keep DECLARING a `train` script even though it no longer
needs one: `--hf-jobs` is intercepted from the `mjlab.tasks` plugin entry point
(train_hook.py), on mjlab's own import path, so the wrapper has nothing left to
do.

Why keep it anyway: same-name console scripts are last-writer-wins, and after
an install BOTH dist-info RECORDs claim `.venv/bin/train`. Removing this
declaration therefore does not hand the name back to mjlab — it makes the next
`uv sync` UNINSTALL the file (ours, per our RECORD) while nothing reinstalls
mjlab's. `train` then vanishes from the venv entirely and `uv run train` falls
through to whatever `train` sits on PATH: on one machine liblinear's, which
answered `can't open input file Mjlab-Velocity-Flat-MicroDuck` (2026-08-31).

So the collision stays, and is made harmless instead: whichever shim wins,
`train` behaves the same, and the flag is handled in exactly one place.

On top of that, a local run that does not pin `--env.scene.num-envs` gets a
count sized from the installed GPU (see `envs_for_vram`), so a 6 GiB laptop no
longer gets the 4096 environment count meant for a 24 GiB card.
"""

from __future__ import annotations

import sys

# Calibrated on Mjlab-Velocity-Flat-Wonderduck (2026-11-23, RTX 3060 Laptop
# 6 GiB): training used 2.3 GiB @ 1024 envs, 3.4 GiB @ 2048, 4.7 GiB @ 3072 —
# i.e. ~1.2 MiB per env plus ~1.1 GiB of fixed buffers (warp/mujoco model +
# compile artifacts + rollout storage). 3072 ran at 91% of the device, so the
# rule below budgets 92% of total, minus what the desktop already holds.
_FIXED_GIB = 1.1
_MIB_PER_ENV = 1.2
_DESKTOP_GIB = 0.9
_BUDGET = 0.92
_STEP = 256
_MIN_ENVS = 256
_MAX_ENVS = 32768
_ENV_FLAGS = ("--env.scene.num-envs", "--env.scene.num_envs")


def envs_for_vram(
    total_gib: float,
    *,
    budget: float = _BUDGET,
    fixed_gib: float = _FIXED_GIB,
    mib_per_env: float = _MIB_PER_ENV,
    desktop_gib: float = _DESKTOP_GIB,
    step: int = _STEP,
    lo: int = _MIN_ENVS,
    hi: int = _MAX_ENVS,
) -> int:
    """Environment count that should fit in `total_gib` of device memory.

    Deliberately conservative: the calibration is one task (velocity) on one
    GPU, tasks with extra assets can cost more per env, and overshooting on
    Windows means WDDM spilling into shared memory (slow) or a hard OOM.
    """
    usable_mib = (budget * total_gib - desktop_gib - fixed_gib) * 1024
    envs = int(usable_mib // mib_per_env)
    envs = (envs // step) * step
    return max(lo, min(hi, envs))


def should_auto_size(argv: list[str]) -> bool:
    """Auto-size only for a plain local run that did not pin a count."""
    if any(arg in ("-h", "--help") for arg in argv):
        return False
    if any(arg == "--hf-jobs" or arg.startswith("--hf-jobs=") for arg in argv):
        return False  # the remote job picks its own hardware
    return not any(
        arg == flag or arg.startswith(flag + "=")
        for arg in argv
        for flag in _ENV_FLAGS
    )


def _gpu_name_and_size() -> tuple[str, float] | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(0)
    except Exception:  # torch missing or broken: mjlab reports that itself
        return None
    return props.name, props.total_memory / 2**30


def main() -> int | None:
    if should_auto_size(sys.argv):
        gpu = _gpu_name_and_size()
        if gpu is not None:
            name, total_gib = gpu
            envs = envs_for_vram(total_gib)
            sys.argv += ["--env.scene.num-envs", str(envs)]
            print(
                f"[train] --env.scene.num-envs not given: {name} has "
                f"{total_gib:.1f} GiB, auto-selected {envs} envs "
                "(override with --env.scene.num-envs N)",
                flush=True,
            )

    # This import runs mjlab's plugin loader, which imports
    # mjlab_microduck.tasks -> train_hook.maybe_submit_to_hf_jobs(). A
    # `--hf-jobs` invocation submits and exits inside the import below; it
    # never comes back here.
    from mjlab.scripts.train import main as mjlab_train_main

    return mjlab_train_main()


if __name__ == "__main__":
    sys.exit(main())
