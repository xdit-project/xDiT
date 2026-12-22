"""Tests of the device helpers and of CPU mode (instance_a_2_8.md: 2.8). GPU mode runs on test doubles of `torch.cuda`."""

import os
import types

import pytest
import torch

from harness import device
from harness.testing.import_probe import probe_imports


DEVICE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..", "device.py"))


@pytest.fixture(autouse=True)
def unconfigured(monkeypatch):
    """Each test starts with the unconfigured module and restores its state and the CPU random-number state."""
    monkeypatch.setattr(device, "_cpu_mode", None)
    monkeypatch.setattr(device, "_cuda_device", None)
    cpu_state = torch.get_rng_state()
    yield
    torch.set_rng_state(cpu_state)


def set_backend(monkeypatch, backend):
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: backend)


@pytest.fixture
def cpu_mode(monkeypatch):
    """The backend `gloo`, with a failing double for each Python function of `torch.cuda`.

    A test must not call `torch.manual_seed()`, because it calls functions of `torch.cuda`.
    """

    def fail(*args, **kwargs):
        pytest.fail("a function of torch.cuda was called in CPU mode")

    for name, value in list(vars(torch.cuda).items()):
        if isinstance(value, types.FunctionType):
            monkeypatch.setattr(torch.cuda, name, fail)
    set_backend(monkeypatch, "gloo")


class FakeCuda:
    """The doubles of the functions of `torch.cuda` that GPU mode uses. `calls` holds the calls with their arguments."""

    def __init__(self):
        self.current = 3
        self.state = torch.tensor([1, 2, 3], dtype=torch.uint8)
        self.calls = []

    def current_device(self):
        return self.current

    def synchronize(self, device=None):
        self.calls.append(("synchronize", device))

    def get_rng_state(self, device="cuda"):
        self.calls.append(("get_rng_state", device))
        return self.state

    def set_rng_state(self, new_state, device="cuda"):
        self.calls.append(("set_rng_state", new_state, device))


@pytest.fixture
def fake_cuda(monkeypatch):
    """GPU mode: the backend `nccl` and the doubles of `torch.cuda`."""
    fake = FakeCuda()
    for name in ("current_device", "synchronize", "get_rng_state", "set_rng_state"):
        monkeypatch.setattr(torch.cuda, name, getattr(fake, name))
    set_backend(monkeypatch, "nccl")
    return fake


# ---------------------------------------------------------------------------------------------------------------
# The unconfigured module


@pytest.mark.parametrize(
    "call",
    [
        device.is_cpu_mode,
        device.synchronize,
        device.get_rng_states,
        lambda: device.set_rng_states((torch.get_rng_state(), None)),
    ],
    ids=["is_cpu_mode", "synchronize", "get_rng_states", "set_rng_states"],
)
def test_call_before_configure_mode_raises(call):
    with pytest.raises(RuntimeError, match="configure_mode"):
        call()


def test_failed_configure_mode_leaves_the_module_unconfigured(monkeypatch, fake_cuda):
    def fail():
        raise RuntimeError("no device")

    monkeypatch.setattr(torch.cuda, "current_device", fail)

    with pytest.raises(RuntimeError, match="no device"):
        device.configure_mode()
    with pytest.raises(RuntimeError, match="configure_mode"):
        device.is_cpu_mode()


# ---------------------------------------------------------------------------------------------------------------
# CPU mode


def test_cpu_mode_is_configured_and_synchronizes_without_cuda(cpu_mode):
    assert device.configure_mode() is True
    assert device.is_cpu_mode() is True
    assert device.synchronize() is None


def test_cpu_mode_restores_the_random_draws(cpu_mode):
    device.configure_mode()

    states = device.get_rng_states()
    first = torch.rand(8)
    second = torch.rand(8)
    device.set_rng_states(states)

    assert states[1] is None
    assert not torch.equal(first, second)
    assert torch.equal(torch.rand(8), first)


def test_cpu_mode_rejects_a_cuda_state_before_it_sets_a_state(cpu_mode):
    device.configure_mode()
    old_state = torch.get_rng_state()
    torch.rand(8)
    current_state = torch.get_rng_state()
    assert not torch.equal(old_state, current_state)

    with pytest.raises(ValueError, match="CPU mode"):
        device.set_rng_states((old_state, torch.zeros(16, dtype=torch.uint8)))

    assert torch.equal(torch.get_rng_state(), current_state)


# ---------------------------------------------------------------------------------------------------------------
# GPU mode


def test_gpu_mode_uses_the_device_of_configure_mode(fake_cuda):
    assert device.configure_mode() is False
    assert device.is_cpu_mode() is False
    fake_cuda.current = 5  # a component changed the current device

    device.synchronize()
    cpu_state, cuda_state = device.get_rng_states()
    first = torch.rand(8)
    device.set_rng_states((cpu_state, cuda_state))

    configured = torch.device("cuda", 3)
    assert cuda_state is fake_cuda.state
    assert torch.equal(torch.rand(8), first)
    assert fake_cuda.calls == [
        ("synchronize", configured),
        ("get_rng_state", configured),
        ("set_rng_state", fake_cuda.state, configured),
    ]


def test_second_configure_mode_replaces_the_configuration(monkeypatch, fake_cuda):
    device.configure_mode()
    fake_cuda.current = 5

    assert device.configure_mode() is False
    device.synchronize()
    assert fake_cuda.calls == [("synchronize", torch.device("cuda", 5))]

    set_backend(monkeypatch, "gloo")
    assert device.configure_mode() is True
    assert device.is_cpu_mode() is True


@pytest.mark.parametrize("cuda_state", [None, b"state"])
def test_gpu_mode_rejects_a_cuda_state_that_is_no_tensor_before_it_sets_a_state(fake_cuda, cuda_state):
    device.configure_mode()
    old_state = torch.get_rng_state()
    torch.rand(8)
    current_state = torch.get_rng_state()
    assert not torch.equal(old_state, current_state)

    with pytest.raises(ValueError, match="GPU mode"):
        device.set_rng_states((old_state, cuda_state))

    assert torch.equal(torch.get_rng_state(), current_state)
    assert fake_cuda.calls == []


# ---------------------------------------------------------------------------------------------------------------
# Alignment and imports


@pytest.mark.parametrize("backend", [None, "gloo", "nccl"])
def test_alignment_does_not_depend_on_the_mode(monkeypatch, fake_cuda, backend):
    if backend is not None:
        set_backend(monkeypatch, backend)
        device.configure_mode()

    assert device.alignment(torch.device("cpu")) == 64
    assert device.alignment(torch.device("cuda")) == 512
    assert device.alignment(torch.device("cuda", 1)) == 512
    with pytest.raises(ValueError, match="meta"):
        device.alignment(torch.device("meta"))


def test_import_device_loads_no_pytest_xfuser_or_other_harness_module():
    probe = probe_imports("harness.device")

    assert probe.files["harness.device"] == DEVICE_PATH
    assert probe.loaded("pytest", "xfuser") == []
    assert probe.submodules("harness") == ["harness.device"]
