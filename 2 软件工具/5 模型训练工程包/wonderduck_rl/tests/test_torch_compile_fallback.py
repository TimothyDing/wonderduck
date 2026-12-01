"""torch.compile must degrade to eager where inductor cannot run.

Triton has no Windows wheel, so `torch.compile(...)` on a CUDA Windows box
raises `torch._inductor.exc.TritonMissing` on the first call and kills the
training run mid-rollout (found 2026-11-23 on an RTX 3060 laptop).
"""
import importlib.util

from mjlab_microduck.wonderduck.tasks.velocity.common import compiled_or_eager


def _double(x):
    return x * 2


def test_env_opt_out_returns_the_plain_function(monkeypatch):
    monkeypatch.setenv('TORCHDYNAMO_DISABLE', '1')
    assert compiled_or_eager(_double) is _double


def test_falls_back_when_triton_is_missing(monkeypatch):
    monkeypatch.delenv('TORCHDYNAMO_DISABLE', raising=False)
    monkeypatch.delenv('TORCH_COMPILE_DISABLE', raising=False)
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: None)
    assert compiled_or_eager(_double) is _double
