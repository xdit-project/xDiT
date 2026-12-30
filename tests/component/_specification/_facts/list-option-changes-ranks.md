# Replacing a list-valued option can change the rank count

## Facts

1. With no explicit process count and `attention_backend: [sdpa, --ulysses_degree, "2"]`, the merge accepted the settings, the flag builder emitted the degree, the launcher parser accepted the flags and `get_nproc_per_node()` returned 2.
2. Replacing `attention_backend` with `sdpa_efficient` and setting `gemm_quantization` to `none` gave 1. Neither mapping had a degree key. Both parses had no explicit process count or shortened launcher option.

## Consequences

A check of only the retained mapping keys does not establish equal parallel layouts or world sizes. The builder expands list items as separate arguments ([ci_shared.py:45-65](../../harness/ci_shared.py#L45-L65)), and the launcher uses parsed degrees ([cli.py:50-81](../../../../xfuser/cli.py#L50-L81)).

## Evidence

[Parser probe](list-option-changes-ranks_code.md), Python 3.12.3, xDiT `e58c9818da6f2ffb8c666aa83e0dbc0ddf2fbef6`. The probe applies the two setting changes directly. No workers or model started.
