"""BF16 optimizer checkpoint/continuation contract, selected explicitly at runtime.

G6_MUON_FACTORY must be module:callable. The callable accepts params, lr,
momentum and weight_decay and returns a torch.optim.Optimizer. A production
adapter may translate those arguments once the private API is released.
No production API or state-key name is assumed; there is no fallback import.
models.optim:Muon is an explicitly selected lab stand-in, not production proof.

All initialized state tensors must retain their pre-save dtype/device/values.
This catches fp32-to-bf16 state truncation if the selected optimizer owns fp32
state; the lab Muon stand-in itself creates bf16 momentum for bf16 parameters.
"""
from __future__ import annotations

import importlib
import os
from collections.abc import Mapping

import pytest
import torch

FACTORY_ENV = "G6_MUON_FACTORY"
SHAPES = ((7, 5), (5, 7))
WARMUP, CONTINUE = 3, 3


@pytest.fixture(scope="module")
def optimizer_factory():
    spec = os.environ.get(FACTORY_ENV)
    if not spec:
        pytest.skip(f"set {FACTORY_ENV}=module:callable; no implicit lab fallback")
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        pytest.fail(f"{FACTORY_ENV} must be module:callable, got {spec!r}")
    factory = importlib.import_module(module_name)
    for component in attribute.split("."):
        factory = getattr(factory, component)
    if not callable(factory):
        pytest.fail(f"{FACTORY_ENV}={spec!r} does not resolve to a callable")

    def build(params):
        opt = factory(params, lr=0.03, momentum=0.9, weight_decay=0.0)
        assert isinstance(opt, torch.optim.Optimizer), "factory must return a torch optimizer"
        return opt
    return build


@pytest.fixture(params=("cpu", "cuda"), ids=("cpu", "cuda"))
def device(request):
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        if not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA BF16 unsupported")
    return torch.device(request.param)


def _params(shape, device):
    gen = torch.Generator().manual_seed(191)
    return [
        torch.nn.Parameter((0.1 * torch.randn(shape, generator=gen)).to(device, torch.bfloat16))
        for _ in range(3)
    ]


def _train(opt, params, start, steps, idle=()):
    for step in range(start, start + steps):
        gen = torch.Generator().manual_seed(401 + step)
        for index, p in enumerate(params):
            p.grad = (None if index in idle else
                      torch.randn(p.shape, generator=gen).to(p.device, p.dtype))
        opt.step()


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)


def _assert_tree(actual, expected, independent=False):
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert actual.dtype == expected.dtype, "optimizer state dtype changed on restore"
        assert actual.device == expected.device, "optimizer state device changed on restore"
        assert torch.equal(actual, expected), "optimizer state values changed"
        if expected.is_floating_point():
            assert bool(torch.isfinite(actual).all())
        if independent and actual.numel():
            assert actual.data_ptr() != expected.data_ptr(), "restored state aliases live state"
    elif isinstance(expected, Mapping):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_tree(actual[key], expected[key], independent)
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for got, want in zip(actual, expected):
            _assert_tree(got, want, independent)
    else:
        assert actual == expected


def _checkpoint(opt, params, path):
    torch.save({"params": [p.detach().clone() for p in params],
                "optimizer": opt.state_dict()}, path)
    # Also exercises a portable CPU-loaded checkpoint of CUDA-origin state.
    return torch.load(path, map_location="cpu", weights_only=True)


def _resume(checkpoint, factory, device):
    params = [torch.nn.Parameter(value.to(device).clone()) for value in checkpoint["params"]]
    opt = factory(params)
    opt.load_state_dict(checkpoint["optimizer"])
    return params, opt


def _assert_same(params, opt, restored_params, restored):
    for live, resumed in zip(params, restored_params):
        assert live.dtype == resumed.dtype == torch.bfloat16
        assert live.device == resumed.device
        assert torch.equal(live, resumed), "resumed BF16 parameters differ from uninterrupted run"
    _assert_tree(restored.state_dict(), opt.state_dict(), independent=True)


@pytest.mark.parametrize("shape", SHAPES, ids=("tall", "wide"))
def test_bf16_roundtrip_preserves_state_and_exact_continuation(
        optimizer_factory, device, shape, tmp_path):
    params = _params(shape, device)
    opt = optimizer_factory(params)
    _train(opt, params, 0, WARMUP)
    for p in params:
        assert any(t.is_floating_point() and t.numel() and bool(torch.count_nonzero(t))
                   for t in _tensors(opt.state[p])), "fixture must populate nonzero optimizer state"
    checkpoint = _checkpoint(opt, params, tmp_path / "bf16.pt")
    resumed_params, resumed = _resume(checkpoint, optimizer_factory, device)
    _assert_same(params, opt, resumed_params, resumed)
    _train(opt, params, WARMUP, CONTINUE)
    _train(resumed, resumed_params, WARMUP, CONTINUE)
    _assert_same(params, opt, resumed_params, resumed)


@pytest.mark.parametrize("shape", SHAPES, ids=("tall", "wide"))
def test_bf16_resume_activates_previously_idle_parameter(
        optimizer_factory, device, shape, tmp_path):
    params = _params(shape, device)
    opt = optimizer_factory(params)
    _train(opt, params, 0, WARMUP, idle=(2,))
    checkpoint = _checkpoint(opt, params, tmp_path / "idle.pt")
    resumed_params, resumed = _resume(checkpoint, optimizer_factory, device)
    _assert_same(params, opt, resumed_params, resumed)
    _train(opt, params, WARMUP, CONTINUE)
    _train(resumed, resumed_params, WARMUP, CONTINUE)
    _assert_same(params, opt, resumed_params, resumed)
    assert any(t.numel() and bool(torch.count_nonzero(t))
               for t in _tensors(resumed.state[resumed_params[2]]))


@pytest.mark.parametrize("shape", SHAPES, ids=("tall", "wide"))
def test_bf16_control_omitting_optimizer_restore_changes_continuation(
        optimizer_factory, device, shape, tmp_path):
    params = _params(shape, device)
    opt = optimizer_factory(params)
    _train(opt, params, 0, WARMUP)
    checkpoint = _checkpoint(opt, params, tmp_path / "negative.pt")
    fresh_params = [torch.nn.Parameter(value.to(device).clone()) for value in checkpoint["params"]]
    fresh = optimizer_factory(fresh_params)  # Deliberately do not restore state.
    _train(opt, params, WARMUP, CONTINUE)
    _train(fresh, fresh_params, WARMUP, CONTINUE)
    assert any(not torch.equal(a, b) for a, b in zip(params, fresh_params)), (
        "negative control is insensitive to missing optimizer state")
