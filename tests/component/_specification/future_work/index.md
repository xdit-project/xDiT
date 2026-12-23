# Future work after version 1

These proposals are nonbinding and may be outdated ([index.md](../index.md): 6.3.10). Check applicability before relying on a match. Add new proposals to [index_new.md](index_new.md) under [plan.md](../plan.md): 3.8.

## 1. Order

1. Version 1 must first run end to end and validate the risky assumptions (index.md: 2.1.1).
2. Compiled mode comes next. It needs refactors of xDiT ([compiled_mode.md](compiled_mode.md)).
3. B1 comes after compiled mode (item: 2.2).
4. The order of the other items is not decided.

## 2. Items

### 2.1 [Compiled mode to test production code beyond eager execution](legacy/2.1.md)

### 2.2 [Instance B1 at world size 1 to expose parallel split errors shared by A and B](legacy/2.2.md)

### 2.3 [Multiple input sets per configuration](legacy/2.3.md)

### 2.4 [Chunked exact attention for bounded memory, fp32 reference accuracy and ring attention](legacy/2.4.md)

### 2.5 [Results after a crash or hang and restarting the remaining cases](legacy/2.5.md)

### 2.6 [Hardware tags to reject incompatible GPU architectures before running kernels](legacy/2.6.md)

### 2.7 [Fidelity tolerance from replay spread for nondeterministic components](legacy/2.7.md)

### 2.8 [Compare arguments mutated in place, including the Wan VAE cache](legacy/2.8.md)

### 2.9 [Refactors that remove hidden state from replay](legacy/2.9.md)

1. Calls depend on step counters, patch state and shared dictionaries.
2. Proposed refactors
   1. Scoped step plan for schedules and VSA.
   2. Explicit PipeFusion patch state.
   3. Explicit per-call context for shape and attention arguments.
   4. Glue code as components for guidance and latent de-normalization.

### 2.10 [Per-step schedules and VSA via a step plan](legacy/2.10.md)

### 2.11 [PipeFusion patch state and warmup outside compilation](legacy/2.11.md)

### 2.12 [Step caching requires capturing and restoring prior cache state](legacy/2.12.md)

### 2.13 [FSDP flat parameter dtype and reference weight rounding in B](legacy/2.13.md)

### 2.14 [Dequantize fp8 and packed MX inputs with their scales and map arguments to B](legacy/2.14.md)

### 2.15 [Shared elements and direct runner calls can misidentify the pipeline call or replay with different LoRA state](legacy/2.15.md)

### 2.16 [Full configuration directory cleanup on request while retaining data reuse](legacy/2.16.md)

### 2.17 [Pytest markers and CI for component tests](legacy/2.17.md)

### 2.18 [Separate tolerances for each rank](legacy/2.18.md)

### 2.19 [Sparse attention models can reject B's dense reference backend](legacy/2.19.md)

### 2.20 [Run-level determinism checks and single-component benchmarks](legacy/2.20.md)

### 2.21 [Arbitrary shape grids beyond shapes produced by model configurations](legacy/2.21.md)

### 2.22 [Share one instance B across similar configurations](legacy/2.22.md)

### 2.23 [Detect lost interceptions after reassignment of attributes, classes or hooks](legacy/2.23.md)
