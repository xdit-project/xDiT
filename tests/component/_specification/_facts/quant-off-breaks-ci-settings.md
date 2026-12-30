# `--gemm_quantization none` with a dense backend makes 38 of the 146 CI entries invalid in xDiT

## Facts

The runner object of each entry of `/app/.ci/benchmark_configs/*.yaml` (146 entries in 15 files) was built without
weights, up to the end of the constructor of the runner model, and with the checks of the settings by the loader.

1. With the settings of the entry and the forced settings of TD90, all 146 entries pass.
2. After only `attention_backend: sdpa_efficient`, `gemm_quantization: none` and the removal of
   `cross_attention_backend`, 38 entries fail:
   1. 35 entries set `use_fp8_text_encoder`: `create_config()` raises `ValueError` "--use_fp8_text_encoder requires a
      gemm_quantization profile containing FP8".
   2. The 3 `minimax_h3.*` entries: the constructor raises `ValueError`, because MiniMax-H3 does not list
      `SDPA_EFFICIENT` ([minimax_h3.py:60-68](../../../../xfuser/model_executor/models/runner_models/minimax_h3.py#L60-L68)).
      `sdpa` passes.
3. If `use_fp8_text_encoder` is also removed, only the 3 `minimax_h3.*` entries fail.
4. Settings that no CI entry uses, on Wan2.2 T2V with the settings of item: fact 2. xDiT raises `ValueError` for
   `sparseattn_block_size`, `solattn_beta`, `solattn_beta_schedule`, `solattn_tilt_rank`, `attention_a2a`,
   `attention_a2a_output`, `ulysses_sdma_*` without `ulysses_a2a: sdma`, a `gemm_config` file with precision targets,
   `fp8_precision_override_prefix_patterns`, `fp8_precision_override_suffix_patterns`, `use_fp8_comms`,
   `use_hybrid_attn_schedule` and `use_hybrid_gemm_schedule`. It raises nothing for the `spargeattn_*`, `sol_attn_*`,
   `vsa_*` and `bsa_*` options and for `mha_v4_kv_splits`, although no dense backend reads them. With an explicit
   `none`, it ignores `use_fp8_gemms`, `use_fp4_gemms` and `use_int8_gemms` with a warning.

## Consequences

1. A reference run or a benchmark that turns quantization off must remove the options that depend on it.
2. An entry that is valid does not stay valid with another attention backend.
3. A change of the backend can leave options of the old backend without an effect and without a message.

## How the facts were established

Run on 2026-12-30 on the CPU at xDiT commit `e58c9818`, with
[quant-off-breaks-ci-settings_code.md](quant-off-breaks-ci-settings_code.md). The run replaced the process group, the
result of the check for `yunchang` (which needs a GPU) and the GPU architecture (`gfx950`). It imported `xfuser` with a
`None` entry in `sys.modules` for the vendor packages. No load of weights, no memory use and no call of a kernel was
tested. The number of processes is `num_gpus`, or the product of the parallel degrees.
