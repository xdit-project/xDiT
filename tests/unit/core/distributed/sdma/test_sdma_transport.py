from types import SimpleNamespace

import pytest
import torch

from xfuser.core.distributed.sdma import transport


@pytest.mark.parametrize(
    "pci,address",
    [(0, "0000:00:00"), (0x4AB1C, "0025:58:1c"), (0x1FFFFFFF, "ffff:ff:1f")],
)
def test_duplicate_peer_error_names_readable_pci_addresses(monkeypatch, pci, address):
    def cpu_factory(factory):
        def allocate(*args, **kwargs):
            kwargs["device"] = "cpu"
            return factory(*args, **kwargs)

        return allocate

    monkeypatch.setattr(transport, "load", lambda: SimpleNamespace(sx_init=lambda *_: 0, sx_pci_of=lambda _: pci))
    monkeypatch.setattr(transport, "_arch", lambda: "gfx950")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch, "tensor", cpu_factory(torch.tensor))
    monkeypatch.setattr(torch, "empty", cpu_factory(torch.empty))
    monkeypatch.setattr(transport.dist, "all_gather_into_tensor", lambda output, local, **_: output.fill_(pci))

    with pytest.raises(RuntimeError, match="one GPU per rank") as error:
        transport.PeerGroup(SimpleNamespace(rank=lambda: 0, size=lambda: 2))

    assert str(error.value).endswith(f"PCI addresses {repr([address, address])}")
