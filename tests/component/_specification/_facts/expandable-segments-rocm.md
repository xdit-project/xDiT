# `expandable_segments:True` can corrupt live tensors on ROCm

## Facts

1. `expandable_segments` is an option of the PyTorch caching allocator (`PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF`, `PYTORCH_HIP_ALLOC_CONF`). The documentation of torch 2.13 calls it experimental, and its default is `False`. It lets one segment grow, so that less reserved memory is unusable because of fragmentation ([CUDA semantics](https://docs.pytorch.org/docs/2.13/notes/cuda.html)).
2. Reported, not reproduced here: on ROCm, live tensors change silently when the allocator unmaps memory and maps other memory at the same address, for example after `torch.cuda.empty_cache()` ([pytorch#204212](https://github.com/pytorch/pytorch/issues/204212), open on 2026-12-30).
   1. An AMD contributor gives the cause: if the CPU can access all GPU memory (Resizable BAR), the `amdgpu` kernel driver updates the page tables with the CPU and does not invalidate the TLB of the GPU after an unmap ([TheRock#8744](https://github.com/ROCm/TheRock/issues/8744), comment of 2026-10-13).
   2. The fix is the kernel commit `566ed98e48be`, which got into the mainline kernel on 2026-11-14. An update of torch or ROCm alone does not help.
   3. The reports are for gfx1101, gfx1200 and gfx1201. None of the reports that the search found is for gfx950 or gfx942.
3. The development machine (8 GPUs with the PCI device ID `0x75a3`, gfx950) meets the condition of fact 2.1: `mem_info_vis_vram_total` is equal to `mem_info_vram_total` (309220868096) for each GPU. It has the kernel `6.8.0-138-generic` and the `amdgpu` module `6.16.2`. It is not known if this module has the fix.
4. Reported: with an `amdgpu` DRM version below 3.64 and ROCm 7.14, the option makes the first copy to the GPU hang ([pytorch#192259](https://github.com/pytorch/pytorch/issues/192259)). The development machine has DRM 3.64.0.

Limits: no run with a GPU. Thus it is not known if the corruption occurs on gfx950.

## Consequences

1. An instance that runs with this option can give wrong outputs without an error. For a reference instance, a test can then fail, or possibly pass, for a reason outside xDiT.
2. A comparison of `mem_info_vis_vram_total` with `mem_info_vram_total` shows if a machine meets the reported condition. It does not show if the driver has the fix.
3. The out-of-memory message of torch recommends this option, also on ROCm.

## How the facts were established

On 2026-12-30: the documentation and the issues above, read through the web and the public GitHub API; the files `/sys/class/drm/card*/device/mem_info_*` and `/sys/module/amdgpu/version`; the DRM version with the ioctl `DRM_IOCTL_VERSION` on `/dev/dri/renderD128`. torch `2.13.0+git3369fa2`, HIP `7.17.26374`.
