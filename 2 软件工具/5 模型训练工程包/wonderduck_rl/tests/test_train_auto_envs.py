"""A local `train` sizes its environment count from the installed GPU.

Sending a 6 GiB laptop the 4096-env default meant for a 24 GiB card is the
first thing that breaks a fresh Windows checkout, so `train_cli` probes the
device and appends `--env.scene.num-envs` when the caller did not pin one.
The calibration is documented in `train_cli` (1.2 MiB/env + 1.1 GiB fixed,
measured on Mjlab-Velocity-Flat-Wonderduck, RTX 3060 Laptop 6 GiB).
"""
import pytest

from mjlab_microduck.train_cli import envs_for_vram, should_auto_size


def test_six_gigabyte_laptop_gets_far_fewer_than_4096():
    """The measured fit: 3072 ran at 91% of a 6 GiB card, so stay below it."""
    envs = envs_for_vram(6.0)
    assert 2048 <= envs <= 3072, envs
    assert envs % 256 == 0


def test_bigger_cards_get_more_environments():
    sizes = [envs_for_vram(gib) for gib in (4, 6, 8, 12, 16, 24, 48)]
    assert sizes == sorted(sizes), sizes
    assert len(set(sizes)) == len(sizes), "each tier should differ"


def test_values_are_clamped_and_step_aligned():
    assert envs_for_vram(200.0) == 32768
    assert envs_for_vram(1.0) == 256
    for gib in (2, 3.5, 5, 7, 11, 23):
        assert envs_for_vram(gib) % 256 == 0


def test_an_explicit_count_wins():
    assert not should_auto_size(["train", "TASK", "--env.scene.num-envs", "64"])
    assert not should_auto_size(["train", "TASK", "--env.scene.num-envs=64"])
    assert not should_auto_size(["train", "TASK", "--env.scene.num_envs", "64"])


def test_help_and_remote_jobs_are_left_alone():
    assert not should_auto_size(["train", "--help"])
    assert not should_auto_size(["train", "TASK", "--hf-jobs"])


def test_a_plain_local_invocation_is_sized():
    assert should_auto_size(["train", "Mjlab-Velocity-Flat-Wonderduck"])
    assert should_auto_size(["train", "TASK", "--agent.max_iterations", "5"])


@pytest.mark.parametrize("gib", [4.0, 6.0, 24.0])
def test_the_rule_stays_below_the_budget(gib):
    """Never plan to fill the card: WDDM spills into shared memory on overflow."""
    envs = envs_for_vram(gib)
    planned_gib = 0.9 + 1.1 + envs * 1.2 / 1024  # desktop + fixed + per-env
    assert planned_gib <= 0.92 * gib + 1e-9
