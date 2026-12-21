# Test definition

See [test_definition.md](test_definition.md)

## 2. The configuration call

See [test_definition.md](test_definition.md)

### 2.1 Example

This test module defines the configurations of [index.md](index.md): 2.2.3. The two configurations share their
settings through plain Python values ([test_definition_1.md](test_definition_1.md): 1.6).

```python
from datetime import timedelta

import harness

WAN22_YAML = "/app/.ci/benchmark_configs/wan2_2.yaml"
FEW_STEPS = {"args": {"num_inference_steps": 5}}
COMPONENTS = {
    "pipe.transformer": {"[0]": harness.Tolerance(abs=0.5, rel=0.05)},
    "pipe.transformer.blocks[0]": {"": harness.Tolerance()},
    "pipe.transformer_2:5": {"[0]": harness.Tolerance()},
    "pipe.vae.decode": {"[0]": harness.Tolerance()},
}


@harness.configuration(
    yaml_path=WAN22_YAML,
    entry="wan2_2.default.gfx950",
    overrides=FEW_STEPS,
    components=COMPONENTS,
)
class TestWan22Default:
    """Wan2.2 I2V A14B with bf16 attention."""


@harness.configuration(
    yaml_path=WAN22_YAML,
    entry="wan2_2.quantgemm_quantattn.gfx950",
    overrides=FEW_STEPS,
    components=COMPONENTS,
    fidelity_check_override={"pipe.vae.decode": True},
    deadlines=harness.Deadlines(run=timedelta(minutes=15)),
    reference=harness.Reference(fidelity_check_override={"pipe.vae.decode": False}),
)
class TestWan22QuantGemmQuantAttn:
    """Wan2.2 I2V A14B with quantized GEMMs and quantized attention."""
```

1. The tolerances, the fidelity check override flags and the deadline only show the syntax. They are not tuned values.
2. `pipe.transformer_2:5` selects the fifth call of `transformer_2`. With 5 steps, `transformer_2` has 6 calls ([test_definition_3_3.md](test_definition_3_3.md): 3.3).
3. The output names of the transformers and of the block follow [test_definition_5_2.md](test_definition_5_2.md): 5.2.4. The pipeline calls
   `self.vae.decode(latents, return_dict=False)[0]`
   ([pipeline_wan_i2v.py:272](../../../xfuser/model_executor/pipelines/pipeline_wan_i2v.py#L272-L272)), and diffusers
   then returns `(decoded,)`
   ([autoencoder_kl_wan.py:1239-1240](../../../../external/diffusers/src/diffusers/models/autoencoders/autoencoder_kl_wan.py#L1239-L1240),
   diffusers 0.41.0.dev0). Thus the output name of `pipe.vae.decode` is `[0]`. The parallel VAE of these
   configurations does not change this: DistVAE replaces only `vae.decoder`
   ([parallel.py:281](../../../../external/DistVAE/distvae/vae/parallel.py#L281-L281)), and the wrappers that xDiT
   puts on `vae.decode` return the value of the original method
   ([vae_manager.py:174-184](../../../xfuser/model_executor/models/runner_models/vae_manager.py#L174-L184),
   [vae_manager.py:357-377](../../../xfuser/model_executor/models/runner_models/vae_manager.py#L357-L377)).
