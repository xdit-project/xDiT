"""Which models may select an AITER Sol-Attn backend, and what they must configure alongside it.

Config validation only -- no kernel, no device. Whether the machine actually carries the manifest
row for a recipe is a separate check made against the device.
"""

import pytest

SOL_BACKENDS = ["aiter_fp8_sol", "aiter_bf16_sol", "aiter_f6f4_sol"]

# The registered name and any extra args its own validation demands.
MODELS = [
    ("Wan2.1-T2V", {}),
    ("Wan2.2-T2V", {}),
    ("Wan2.1-I2V", {}),
    ("Wan2.2-I2V", {}),
    ("Wan2.2-TI2V", {"task": "t2v"}),
    ("Wan2.2-Distilled-I2V", {}),
]


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")


def _build(model_name, **config):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models import wan  # noqa: F401  registers
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    return MODEL_REGISTRY[model_name](xFuserArgs(model=model_name, **config))


@pytest.mark.parametrize("model,extra", MODELS)
@pytest.mark.parametrize("backend", SOL_BACKENDS)
def test_sol_backends_are_accepted_with_a_dense_cross_attention_backend(model, extra, backend):
    _build(model, attention_backend=backend, cross_attention_backend="aiter_bf16", **extra)


@pytest.mark.parametrize("model,extra", MODELS)
def test_sol_needs_a_dense_cross_attention_backend(model, extra):
    """Unset, cross-attention would fall back to Sol on Wan's 512 text tokens: four KV blocks, too
    few for the routing threshold to mean anything. It would not fail, just answer worse."""
    with pytest.raises(ValueError, match="needs --cross_attention_backend set to a dense backend"):
        _build(model, attention_backend="aiter_fp8_sol", **extra)
    with pytest.raises(ValueError, match="cannot be AITER_FP8_SOL"):
        _build(model, attention_backend="aiter_fp8_sol", cross_attention_backend="aiter_fp8_sol", **extra)


@pytest.mark.parametrize("model,extra", MODELS)
def test_ulysses_stays_available(model, extra):
    """Ulysses is the sequence parallelism Sol-Attn supports."""
    _build(
        model,
        attention_backend="aiter_fp8_sol",
        cross_attention_backend="aiter_bf16",
        ulysses_degree=2,
        **extra,
    )


def test_a_hybrid_schedule_on_sol_is_gated_like_an_explicit_backend(monkeypatch):
    import dataclasses

    from xfuser.model_executor.models.runner_models import wan
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    model = MODEL_REGISTRY["Wan2.2-T2V"]
    assert issubclass(model, wan.xFuserWanModel)
    monkeypatch.setattr(
        model, "capabilities", dataclasses.replace(model.capabilities, supports_sol_attention_backends=False)
    )
    with pytest.raises(ValueError, match="does not support AITER_FP8_SOL"):
        _build(
            "Wan2.2-T2V",
            use_hybrid_attn_schedule=True,
            hybrid_attn_low_precision_backend="aiter_fp8_sol",
            hybrid_attn_high_precision_backend="aiter_bf16",
            cross_attention_backend="aiter_bf16",
        )
    # An explicit schedule names its backends too, and used to pass without the gate.
    with pytest.raises(ValueError, match="does not support AITER_BF16_SOL"):
        _build(
            "Wan2.2-T2V",
            use_hybrid_attn_schedule=True,
            hybrid_attn_schedule="AITER_BF16,AITER_BF16_SOL,AITER_BF16",
            cross_attention_backend="aiter_bf16",
        )


def test_a_model_without_the_capability_refuses_sol():
    """The gate is opt-in, so a Wan runner that has not been checked for Sol-Attn keeps saying no."""
    with pytest.raises(ValueError, match="does not support AITER_FP8_SOL"):
        _build("Wan2.1-VACE-14B", attention_backend="aiter_fp8_sol", cross_attention_backend="aiter_bf16")


@pytest.mark.parametrize("model", ["Wan2.2-T2V", "Wan2.1-VACE-14B"])
def test_a_sol_cross_attention_backend_is_refused_beside_a_dense_one(model):
    """A short text KV has too few blocks to route over, whatever the main backend is and whether
    or not the model accepts Sol for self-attention."""
    with pytest.raises(ValueError, match="cannot be AITER_FP8_SOL"):
        _build(model, attention_backend="aiter_bf16", cross_attention_backend="aiter_fp8_sol")


FLUX3_MODELS = ["FLUX.3-image-klein", "FLUX.3-image-klein-base"]


def _build_flux3(model_name, **config):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models import flux3  # noqa: F401  registers
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    return MODEL_REGISTRY[model_name](xFuserArgs(model=model_name, **config))


@pytest.mark.parametrize("model", FLUX3_MODELS)
def test_flux3_serves_sol_beside_a_dense_text_stage(model):
    """FLUX.3's text-mode blocks attend the prompt alone, on --cross_attention_backend."""
    _build_flux3(model, attention_backend="aiter_fp8_sol", cross_attention_backend="aiter", ulysses_degree=2)
    with pytest.raises(ValueError, match="needs --cross_attention_backend set to a dense backend"):
        _build_flux3(model, attention_backend="aiter_fp8_sol")
    with pytest.raises(ValueError, match="cannot be AITER_FP8_SOL"):
        _build_flux3(model, attention_backend="aiter_fp8_sol", cross_attention_backend="aiter_fp8_sol")


def _build_ideogram4(model="Ideogram-4", **config):
    from xfuser import xFuserArgs
    from xfuser.model_executor.models.runner_models import ideogram4, ideogram4_6  # noqa: F401  registers
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    return MODEL_REGISTRY[model](xFuserArgs(model=model, **config))


def _aiter_build(monkeypatch, *, hd256, sol_rows=None):
    """Stand in for an aiter build with or without the hd256 rows (see test_aiter_sol_contracts)."""
    from xfuser.core.attention.sparsity import sol

    sol_rows = hd256 if sol_rows is None else sol_rows

    class Names:
        def __getattr__(self, name):
            return name

    class Build:
        fmt = pack = Names()

        def native_fp8_format(self):
            return "fp8"

        def operands(self, *values):
            return values

        def block_tiles(self, operands, mode, head_dim=128):
            return ((256, 64),) if head_dim == 128 or sol_rows else ()

        def __getattr__(self, name):
            return object() if hd256 or not name.endswith("_hd256") else None

    monkeypatch.setattr(sol, "_AITER", Build())
    monkeypatch.setattr(sol, "_GEOMETRY_TAKES_HEAD_DIM", hd256)
    # The table the kernel module fills at selection answers for the real build; this one is a fake.
    from xfuser.core.attention.backends.aiter_sol import spec

    monkeypatch.setattr(spec, "SERVED_HEAD_DIMS", {})


HD256_BACKENDS = ["aiter_bf16_sol", "aiter_mxfp8_sol", "aiter_f6f6_sol", "aiter_mxfp4_sol"]


IDEOGRAM_MODELS = ["Ideogram-4", "Ideogram-4.6"]


@pytest.mark.parametrize("model", IDEOGRAM_MODELS)
@pytest.mark.parametrize("backend", HD256_BACKENDS)
def test_ideogram4_serves_the_sol_recipes_with_an_hd256_row(monkeypatch, backend, model):
    """Ideogram 4 and 4.6 run head dim 256 and have no text-only attention to put on a dense backend."""
    _aiter_build(monkeypatch, hd256=True)
    _build_ideogram4(model, attention_backend=backend, ulysses_degree=2)


@pytest.mark.parametrize("model", IDEOGRAM_MODELS)
@pytest.mark.parametrize("sol_rows", [False, None], ids=["hd256-quantizers-only", "hd128-build"])
@pytest.mark.parametrize("backend", HD256_BACKENDS)
def test_ideogram4_refuses_sol_before_loading_on_an_aiter_without_hd256_rows(monkeypatch, backend, sol_rows, model):
    _aiter_build(monkeypatch, hd256=sol_rows is False, sol_rows=sol_rows)
    with pytest.raises(ValueError, match="runs head dimension 256 and that backend serves only 128"):
        _build_ideogram4(model, attention_backend=backend, ulysses_degree=2)


@pytest.mark.parametrize("backend", ["aiter_fp8_sol", "aiter_f6f4_sol"])
def test_ideogram4_refuses_a_sol_recipe_without_an_hd256_row(monkeypatch, backend):
    _aiter_build(monkeypatch, hd256=True)
    with pytest.raises(ValueError, match="runs head dimension 256 and that backend serves only 128"):
        _build_ideogram4(attention_backend=backend)


@pytest.mark.parametrize(("cfg_parallel", "forwards"), [(False, 2), (True, 1)])
def test_ideogram4_takes_a_hybrid_dense_then_sol_schedule(monkeypatch, cfg_parallel, forwards):
    """Lettering needs the first steps dense; Ideogram 4 counts both guidance branches as one step."""
    _aiter_build(monkeypatch, hd256=True)
    from xfuser.core.attention.backends.aiter_mha_v4 import spec

    monkeypatch.setitem(spec.SERVED_HEAD_DIMS, "AITER_BF16", (128, 256))
    schedule = ",".join(["aiter_bf16"] * 2 + ["aiter_bf16_sol"] * 2)
    model = _build_ideogram4(
        use_hybrid_attn_schedule=True,
        num_hybrid_attn_high_precision_steps=2,
        hybrid_attn_schedule=schedule,
        use_cfg_parallel=cfg_parallel,
    )

    assert model._calculate_hybrid_attention_step_multiplier({}) == forwards
