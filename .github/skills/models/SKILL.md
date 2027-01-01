---
name: models
description: Place, port, vendor, or review model integrations under xfuser/model_executor/.
---

# xDiT models

- Prefer the smallest integration layer that meets the requirement: released `diffusers`, then `diffusers` from source (`min_diffusers_version = DIFFUSERS_FROM_SOURCE`), then a thin adapter over an installable upstream package, and port or vendor model code only when upstream lacks the needed architecture, hardware path, or execution control.
- Keep `xfuser/model_executor/models/runner_models/<model>.py` (and optional `<model>_interface.py`) limited to registration, config validation, loading orchestration, and output conversion. Put model internals elsewhere because `runner_models/__init__.py` eagerly imports every immediate module during runner discovery.
- Keep `xfuser/model_executor/models/runner_models/loading/` for cross-model loading helpers, `xfuser/model_executor/models/transformers/` and `xfuser/model_executor/pipelines/` for Diffusers wrappers, and `xfuser/model_executor/layers/` or `xfuser/core/attention/` for reusable ops with at least two model consumers.
- Put all non-Diffusers model code (native ports, vendored stacks, external runtime adapters, custom checkpoints, codecs, and model-specific kernels) under `xfuser/model_executor/models/customized/<model>/` rather than adding new top-level model folders under `models/`. A thin external-package runner with no custom internals may stay in `runner_models/`.
- Load optional model packages lazily on model selection, and never mutate `os.environ` or `diffusers` at import time. Verify `xfuser.model_executor.models.runner_models` imports cleanly in a fresh Python interpreter without optional model packages installed.
- Keep model-specific options out of `xfuser/model_executor/models/runner_models/base_model.py` unless they define a cross-model contract covered by tests on unaffected runners.
- For ported, vendored, or external-package models, record the upstream URL, pinned commit SHA, required adaptations, and license in the package or PR. Flag non-Apache-2.0 or commercially restricted licenses for maintainer review before merge.
