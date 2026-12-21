# Installation and containers

Use Python 3.11 or newer and PyTorch 2.5 or newer, built for your device: CUDA,
ROCm, or Ascend. Some [registered models](models.md) require newer Diffusers and Transformers
versions than the package minimum. Use an environment or container that supports
your selected checkpoint.

## Pip or source

Install the base package, then add the extras needed by your workload:

```bash
pip install xfuser
# Cache-DiT and torchao quantization, when needed:
pip install "xfuser[cache-dit,torchao]"
```

To use this checkout and its current model support:

```bash
git clone https://github.com/xdit-project/xDiT.git
cd xDiT
pip install -e ".[cache-dit,torchao]"
```

Combine extras in either install command. Base dependencies
include DistVAE, Diffusers, Transformers, Accelerate, and PEFT.
A published `xfuser` release can differ from this checkout. Inspect your
installed parser with `python -m xfuser.runner --help`.

| Extra | When to install it |
| --- | --- |
| `cache-dit` | DBCache, stage-aware PipeFusion caching, and model adapters using Cache-DiT. Requires Python 3.11 or newer and `cache-dit>=1.5.7,<1.6.0`. |
| `torchao` | Supported torchao GEMM and text-encoder quantization paths. AITER has separate installation requirements. |
| `flash-attn` | FlashAttention 2 (`>=2.7.0`). Other FlashAttention generations need their corresponding package; Ring requirements depend on the selected backend. |
| `yunchang` | Yunchang (`>=0.6.0`) for `xFuserLongContextAttention`: StepVideo and Sana linear attention with sequence parallelism. Other sequence parallelism, including Ring on Ascend, does not need it. |
| `optimum-quanto` | FP8 T5 conversion in legacy pipeline examples; separate from the runner's GEMM/text-encoder controls. |
| `opencv-python` | ConsisID examples; installs `opencv-python-headless`. |

Install the device runtime separately. Check
[attention backend](attention.md) and [quantization](quantization.md) requirements
before selecting optional kernels.

## Device environments

For external setup guidance, see [platform and ecosystem guides](../resources.md).

For offline MiniMax-H3 and VDN-H3 runs, download all required components first,
then set `HF_HUB_OFFLINE=1`. Component loading uses local files and fails if a
required component cannot load. See [Hugging Face offline mode](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhuboffline).

### CUDA

Use a CUDA-compatible PyTorch build and attention kernels supported by your GPU.
For a container, build the
[CUDA Dockerfile](https://github.com/AMD-AGI/diffusion-models-inference/blob/main/docker/Dockerfile.cuda)
locally using its [build instructions](https://github.com/AMD-AGI/diffusion-models-inference/blob/main/docker/README.md).

### ROCm

Use a ROCm-compatible PyTorch build. AITER kernels have separate architecture and
package requirements; see [attention](attention.md) and [quantization](quantization.md).
The [container build guide](https://github.com/AMD-AGI/diffusion-models-inference/blob/main/docker/README.md)
covers Instinct and RDNA 4. Release images are available at
[rocm/pytorch-xdit](https://hub.docker.com/r/rocm/pytorch-xdit); choose a tag matching
your hardware and model. Check the tag's dependency versions and xDiT revision for supported features.

For adapted hardware configurations, see [hardware recipes](examples.md#hardware-recipes).
The linked YAML files configure a separate benchmark harness. The runner has no
`xdit --config` option.

### Ascend

Install a compatible Ascend runtime and PyTorch NPU environment. Use a
`torch_npu` build matched to both your CANN Toolkit and PyTorch version; on a
CPU-only PyTorch base, install `torch` with the CPU wheel index
(`pip install torch --index-url https://download.pytorch.org/whl/cpu`) before
the matching `torch_npu`. Restrict the visible cards with
`ASCEND_RT_VISIBLE_DEVICES` (comma-separated indices). On Ascend, the features
that need the `yunchang` extra (StepVideo and Sana linear attention with
sequence parallelism) also need `yunchang.ring.utils.update_npu_out`, which no
PyPI release provides; Ring attention on Ascend uses USP and does not need it.
One compatible revision is:

```bash
pip install "yunchang @ git+https://github.com/feifeibear/long-context-attention.git@56118e0"
```

Check that helper's signature when using another revision. See
[USP](../methods/usp.md) for backend and Ring constraints.

The NPU support maps the library's `torch.cuda.*` call sites to `torch.npu.*`
so it runs untouched on Ascend, but that auto-migration is **opt-in and off by
default**: set `XDIT_NPU_AUTOMIGRATION=1` to enable it. Device selection is
GPU-first: `get_device()` returns `cuda`, `musa`, `mps`, or `npu` in that
preference order, so an NPU is selected only when no CUDA/ROCm/MUSA/MPS device
is effective. On an NPU-only host, xDiT selects the `npu` device and the `hccl`
distributed backend whether or not the auto-migration is enabled. On a host
that has both CUDA cards and `torch_npu`, automigration off keeps the original
CUDA semantics (the process runs on CUDA); automigration on routes the process
to the NPU.

Single-card FLUX.1-dev inference on NPU is verified with the migration **off**:
the engine's timing, stream and synchronisation helpers pick the effective
device (`npu` vs `cuda`) directly, so a default-off run needs no process-wide
alias. The opt-in alias remains available for the broader engine and covers
call sites this release has not yet made device-aware (a few loading-path
`torch.cuda.empty_cache()` / `synchronize()` sites are no-ops under
default-off, which also retains the allocator's cached memory).

The NPU support was validated on the following environment (other combinations
should work but are not end-to-end tested by this project):

| Component | Version |
| --- | --- |
| Hardware | Ascend 910B3 (A2 generation), 8 cards |
| Driver / `npu-smi` | 26.1.1 |
| CANN Toolkit | 9.2.0 |
| PyTorch | 2.10.0 (`+cpu`) |
| torch_npu | 2.10.0.post7 |

NPU parallelism notes: PipeFusion pipeline parallelism requires
`pipeline_parallel_degree` 1 on NPU; a larger degree stops the run at startup.
The `xFuserLongContextAttention` path (StepVideo, and Sana linear attention
with sequence parallelism) requires the `yunchang` fork above; Ring attention on
Ascend uses USP and does not need it.

When an Ascend NPU is the effective device, three options are rejected at
startup: `--use_onediff` (onediff/nexfort has no NPU backend), `--cache_method
pipefusion` (PipeFusion requires a pipeline degree above 1), and
`--attention_a2a` (the AITER CUDA/ROCm quantized-sidestream transport). The
other step caches (`teacache`, `fbcache`, `dbcache`) remain available.
`--use_torch_compile` stays opt-in and off by default; it is not recommended on
NPU because the auto-migration patch breaks dynamo tracing.

The attention value domain also narrows on NPU, where the sparse and AITER
kernels are unavailable:

- The explicit sparse options `--use_ssta_sparse_text_to_image`,
  `--use_sparseattn_head_balance` (and its deprecated alias
  `--use_spargeattn_head_balance`) are rejected. The default-on tuning options
  (`--spargeattn_reorder_sequence`, `--use_spargeattn_static_block_mask`) stay
  accepted; they are inert without a sparse backend.
- The FlexAttention block backends (`flex_block_attn`, `flex_block_sparge`) are
  reported unavailable, so selecting one stops the run at startup.
- `--use_fast_attn` (DiTFastAttn) is rejected: its inner `flash_attn` kernels
  are CUDA-only.
- VDN-H3 window attention narrows to `sdpa`: `--vdn_window_backend` must be
  `sdpa`, and a window backend derived from `--attention_backend` is refused.

Quantized-GEMM support is not part of this stage.
