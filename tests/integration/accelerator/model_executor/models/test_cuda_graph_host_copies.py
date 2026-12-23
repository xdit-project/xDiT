"""A forward that copies a complex CPU tensor to the device must still record in a CUDA graph."""

import pytest
import torch

from xfuser.model_executor.models.runner_models import base_model


class _CpuTableRope(torch.nn.Module):
    """Keeps a complex table on the CPU and copies it to the device in every forward, as diffusers' QwenEmbedRope does."""

    def __init__(self):
        super().__init__()
        self.freqs = torch.polar(torch.ones(4096, 64), torch.randn(4096, 64))
        self.proj = torch.nn.Linear(64, 64)

    def forward(self, x):
        freqs = self.freqs.to(x.device)
        return self.proj(x * freqs[: x.shape[0]].real.to(x.dtype))


def test_a_complex_cpu_table_copied_in_forward_records_in_a_cuda_graph():
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch._dynamo.reset()
    module = _CpuTableRope().cuda()
    x = torch.randn(16, 64, device="cuda")
    with torch._inductor.config.patch(custom_should_partition_ops=[]):
        base_model._keep_host_copies_out_of_cuda_graphs()
        compiled = torch.compile(module, mode="reduce-overhead")
        for _ in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            out = compiled(x).clone()
        torch.cuda.synchronize()

    torch.testing.assert_close(out, module(x))
