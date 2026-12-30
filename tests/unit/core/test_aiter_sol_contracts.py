"""AITER Sol-Attn: what the backends promise before any kernel runs.

Sol-Attn (arXiv 2607.24027) routes for itself rather than through a Sparge
block mask, so what reaches the kernel is the call's own tensors plus the
attention_kwargs a model publishes. These pin that hand-off, and the calls the
backends refuse. The kernel itself is covered in
tests/integration/accelerator/core/test_aiter_sol_attn.py.
"""

from types import SimpleNamespace

import pytest
import torch

from xfuser.core.attention import registry
from xfuser.core.attention.spec import AttentionBackendType, AttnCall, Sparsity, VarlenPacking


def _sol_specs():
    return [registry.get(backend) for backend in sorted(registry.types_where(sparsity=Sparsity.SOL), key=str)]


def _run(backend, query, key, value, **kwargs):
    spec = registry.get(backend)
    spec.resolved()
    return spec.run(query, key, value, AttnCall(**kwargs))


def _trailing_pad(batch, valid, padded):
    """The varlen metadata for one sequence padded from valid to padded keys."""
    indices = torch.cat([torch.arange(valid) + row * padded for row in range(batch)])
    cu_seqlens = torch.arange(batch + 1, dtype=torch.int32) * valid
    return {"indices_k": indices, "cu_seqlens_k": cu_seqlens, "max_seqlen_k": valid, "valid_kv_len": valid}


def test_every_sol_recipe_has_a_selectable_backend():
    """--attention_backend resolves by enum member, so each recipe needs one, and every one
    of them has to land on a recipe sol.py actually builds. F6F6 is another name for MXFP6."""
    from xfuser.core.attention.sparsity.sol import SOL_ATTN_RECIPES

    recipes = [
        spec.impl.bound["recipe"] for spec in _sol_specs() if spec.type is not AttentionBackendType.AITER_F6F6_SOL
    ]
    assert sorted(recipes) == sorted(SOL_ATTN_RECIPES)
    assert registry.get(AttentionBackendType.AITER_F6F6_SOL).impl.bound["recipe"] == "mxfp6"


def test_sol_backends_are_head_balanced_and_never_a_ring_rank():
    """They publish the per-head cost the balancer consumes, and their routing threshold is taken
    over the blocks one rank holds, so no merge of per-rank partials could be exact."""
    from xfuser.model_executor.layers.usp import _HEAD_BALANCE_BACKENDS

    for spec in _sol_specs():
        assert spec.type in _HEAD_BALANCE_BACKENDS
        assert spec.ring.unmet() is not None, f"{spec.type.name} would be allowed onto a ring"


@pytest.mark.parametrize(
    "arch, served",
    [
        ("gfx942:sramecc+:xnack-", {"bf16", "bf16fp8", "i8fp8", "fp8"}),
        ("gfx950:sramecc+:xnack-", None),
    ],
    ids=["gfx942", "gfx950"],
)
def test_each_sol_recipe_passes_the_arch_gates_where_aiter_ships_its_row(arch, served):
    """aiter ships gfx950 a mode-2 row for every recipe and gfx942 one for the BF16 and FP8 recipes,
    which has no MX formats. Both gates a Sol backend consults, its arch requirement and sol.py's
    device check, must follow that; served=None means every recipe."""
    from unittest import mock

    from xfuser.core.attention import requirements
    from xfuser.core.attention.requirements import ARCH, All
    from xfuser.core.attention.sparsity import sol

    class _Props:
        gcnArchName = arch

    def arch_gate(spec):
        parts = spec.requires._flat() if isinstance(spec.requires, All) else (spec.requires,)
        (gate,) = [part for part in parts if isinstance(part, ARCH)]
        return gate

    served = set(sol.SOL_ATTN_RECIPES) if served is None else served
    requirements._arch_of.cache_clear()
    try:
        with (
            # These gates are about the ROCm device arch, so pin the process to a
            # non-NPU host: device_arch() short-circuits to "" on an effective NPU.
            mock.patch("xfuser.core.attention.requirements._is_npu", return_value=False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_properties", lambda index: _Props()),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
        ):
            assert sol._device_arch() == arch.split(":")[0]
            for spec in _sol_specs():
                unmet = arch_gate(spec).unmet()
                assert (unmet is None) == (spec.impl.bound["recipe"] in served), f"{spec.type.name}: {unmet}"
    finally:
        requirements._arch_of.cache_clear()


@pytest.mark.parametrize("arch, refused", [("gfx942:sramecc+:xnack-", True), ("gfx950:sramecc+:xnack-", False)])
def test_the_tilt_is_refused_at_setup_on_gfx942(arch, refused):
    """aiter's tilt takes float8_e4m3fn K, which gfx942 does not use, so a tilt request there must
    fail in check_sol_tilt rather than inside the compiled region. Rank 0 stays allowed everywhere."""
    from unittest import mock

    from xfuser.core.attention.sparsity import sol

    class _Props:
        gcnArchName = arch

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "get_device_properties", lambda index: _Props()),
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(sol, "_tilt_factors", object()),
        mock.patch.object(sol, "_jensen_cap", object()),
    ):
        sol.check_sol_tilt("fp8", 0)
        if refused:
            with pytest.raises(sol.SolAttnUnsupported, match="gfx950 only"):
                sol.check_sol_tilt("fp8", 2)
        else:
            sol.check_sol_tilt("fp8", 2)


@pytest.mark.parametrize(
    "call, dtype",
    [
        (AttnCall(is_causal=True), torch.bfloat16),
        (AttnCall(dropout_p=0.1), torch.bfloat16),
        (AttnCall(), torch.float16),
    ],
    ids=["causal", "dropout", "fp16"],
)
def test_sol_refuses_what_its_kernel_cannot_compute(call, dtype):
    """Causal is a conflict rather than a missing feature: the pooled correction assumes every
    skipped block is fully attendable."""
    tensor = torch.zeros((1, 2, 8, 128), dtype=dtype)
    for spec in _sol_specs():
        assert spec.rejects(tensor, tensor, tensor, call) is not None


def test_sol_serves_packed_keys_only_as_one_sequences_trailing_pad():
    """The pad is dropped by length, so it has to be one trailing block on one sequence. Keys
    gathered from several would be attended across their boundaries."""
    key = torch.zeros((1, 2, 256, 128), dtype=torch.bfloat16)
    spec = registry.get(AttentionBackendType.AITER_FP8_SOL)

    def call(kwargs):
        return AttnCall(varlen=VarlenPacking.from_kwargs(kwargs), attention_kwargs=kwargs)

    declared = _trailing_pad(1, 200, 256)
    assert spec.rejects(key, key, key, call(declared)) is None

    undeclared = {k: v for k, v in declared.items() if k != "valid_kv_len"}
    assert "valid_kv_len" in spec.rejects(key, key, key, call(undeclared))

    batch = torch.zeros((2, 2, 256, 128), dtype=torch.bfloat16)
    assert "batch size 2" in spec.rejects(batch, batch, batch, call(_trailing_pad(2, 200, 256)))


def test_sol_refuses_ring_parallelism_at_the_kernel(monkeypatch):
    """Ring is not a call constraint, so the kernel entry has to refuse it rather than merge
    partials each rank routed against its own shard."""
    from xfuser.core.attention.sparsity import sol
    from xfuser.core.attention.sparsity.sol import SolAttnUnsupported

    if sol._AITER is None:
        # Refused before any AITER call; only the availability check stands in front of it.
        monkeypatch.setattr(sol, "_AITER", object())
    tensor = torch.zeros((1, 2, 8, 128), dtype=torch.bfloat16)

    with pytest.raises(SolAttnUnsupported, match="ring"):
        _run(AttentionBackendType.AITER_FP8_SOL, tensor, tensor, tensor, ring_world_size=2)


def _record_sol_calls(monkeypatch, block_size=None):
    from xfuser.core.attention.backends.aiter_sol import kernel

    seen = {}

    def record(query, key, value, **kwargs):
        seen.update(kwargs)
        return torch.zeros_like(query), None

    monkeypatch.setattr(kernel, "sol_attn_bhsd", record)
    if block_size is not None:
        from xfuser.config.config import RuntimeConfig

        state = SimpleNamespace(runtime_config=RuntimeConfig(sparseattn_block_size=block_size))
        monkeypatch.setattr(kernel, "runtime_state_is_initialized", lambda: True)
        monkeypatch.setattr(kernel, "get_runtime_state", lambda: state)
    return seen


def test_the_backend_hands_beta_and_recipe_to_the_routing(monkeypatch):
    """Every piece correct on its own, and one connection between them never made, is the bug
    this guards: the model's beta has to reach sol_attn_bhsd, on the recipe the backend names."""
    seen = _record_sol_calls(monkeypatch)
    query = torch.zeros((1, 2, 256, 128), dtype=torch.bfloat16)

    _run(AttentionBackendType.AITER_F6F4_SOL, query, query, query, attention_kwargs={"solattn_beta": 0.25})

    assert seen["beta"] == 0.25
    assert seen["recipe"] == "f6f4"
    assert seen["key_seqlen"] is None
    assert seen["block_tile"] is None


def test_the_backend_hands_sparseattn_block_size_to_the_kernel(monkeypatch):
    """--sparseattn_block_size picks the Sol tile the same way it picks the Sparge one."""
    seen = _record_sol_calls(monkeypatch, block_size=(64, 64))
    query = torch.zeros((1, 2, 256, 128), dtype=torch.bfloat16)

    _run(AttentionBackendType.AITER_FP8_SOL, query, query, query, attention_kwargs={})

    assert seen["block_tile"] == (64, 64)
    assert seen["beta"] == 0.5


def test_the_backend_hands_exact_keys_and_rows_to_the_kernel(monkeypatch):
    """Both masks a model publishes reach sol_attn_bhsd, each under its own name."""
    from xfuser.core.attention.spec import EXACT_KV_TOKENS_KEY, EXACT_Q_TOKENS_KEY

    seen = _record_sol_calls(monkeypatch)
    query = torch.zeros((1, 2, 256, 128), dtype=torch.bfloat16)
    keys, rows = torch.ones(256, dtype=torch.bool), torch.zeros(256, dtype=torch.bool)

    _run(
        AttentionBackendType.AITER_FP8_SOL,
        query,
        query,
        query,
        attention_kwargs={EXACT_KV_TOKENS_KEY: keys, EXACT_Q_TOKENS_KEY: rows},
    )

    assert seen["exact_tokens"] is keys and seen["exact_query_tokens"] is rows


def test_a_call_that_needs_the_lse_gets_the_kernels(monkeypatch):
    """A model whose attention sinks need the log-sum-exp has to get it, and nobody else pays for it."""
    from xfuser.core.attention.backends.aiter_sol import kernel

    query, lse = torch.zeros((1, 2, 256, 128), dtype=torch.bfloat16), torch.ones(1, 2, 256)

    def sol(query, key, value, *, return_lse, **kwargs):
        return (query, None, lse) if return_lse else (query, None)

    monkeypatch.setattr(kernel, "sol_attn_bhsd", sol)
    assert _run(AttentionBackendType.AITER_FP8_SOL, query, query, query, needs_lse=True)[1] is lse
    assert _run(AttentionBackendType.AITER_FP8_SOL, query, query, query)[1] is None


def test_the_backend_hands_the_tilt_rank_to_the_kernel(monkeypatch):
    """--solattn_tilt_rank reaches every Sol call through the run config."""
    from xfuser.config.config import RuntimeConfig
    from xfuser.core.attention.backends.aiter_sol import kernel

    seen = _record_sol_calls(monkeypatch)
    state = SimpleNamespace(runtime_config=RuntimeConfig(solattn_tilt_rank=2))
    monkeypatch.setattr(kernel, "runtime_state_is_initialized", lambda: True)
    monkeypatch.setattr(kernel, "get_runtime_state", lambda: state)
    query = torch.zeros((1, 2, 256, 128), dtype=torch.bfloat16)

    _run(AttentionBackendType.AITER_FP8_SOL, query, query, query, attention_kwargs={})

    assert seen["tilt_rank"] == 2


@pytest.mark.parametrize(
    "backend,rank,match",
    [
        (AttentionBackendType.AITER_F6F8_SOL, 2, "no Sol-Attn 'f6f8' row with the pooled value tilt"),
        (AttentionBackendType.AITER_FP8_SOL, -1, "must be >= 0"),
    ],
)
def test_a_tilt_the_row_cannot_serve_is_refused_at_selection(backend, rank, match):
    from xfuser.config.config import RuntimeConfig

    with pytest.raises(ValueError, match=match):
        registry.get(backend).validate(RuntimeConfig(solattn_tilt_rank=rank))


def test_a_block_size_no_sol_kernel_serves_is_refused_at_selection(monkeypatch):
    from xfuser.config.config import RuntimeConfig
    from xfuser.core.attention.backends.aiter_sol import kernel

    checked = []

    def refuse(recipe, block_tile=None, head_dim=128):
        checked.append((recipe, block_tile, head_dim))
        raise kernel.SolAttnUnsupported("--sparseattn_block_size 64x64 has no Sol-Attn kernel")

    monkeypatch.setattr(kernel, "check_sol_attn_recipe", refuse)
    monkeypatch.setitem(kernel.SERVED_HEAD_DIMS, "f6f4", (128,))
    spec = registry.get(AttentionBackendType.AITER_F6F4_SOL)

    spec.validate(RuntimeConfig())
    with pytest.raises(ValueError, match="has no Sol-Attn kernel"):
        spec.validate(RuntimeConfig(sparseattn_block_size=(64, 64)))

    assert checked == [("f6f4", (64, 64), 128)]


def _rows_at(monkeypatch, recipe, head_dims, serves):
    """A build whose `recipe` rows are at `head_dims`, serving the (head dim, block size) pairs in `serves`."""
    from xfuser.core.attention.backends.aiter_sol import kernel

    checked = []

    def check(recipe_id, block_tile=None, head_dim=128):
        checked.append(head_dim)
        if (head_dim, tuple(block_tile)) not in serves:
            raise kernel.SolAttnUnsupported(f"--sparseattn_block_size has no Sol-Attn kernel at head dim {head_dim}")

    monkeypatch.setattr(kernel, "check_sol_attn_recipe", check)
    monkeypatch.setitem(kernel.SERVED_HEAD_DIMS, recipe, head_dims)
    return checked


def test_a_block_size_only_the_hd256_rows_serve_is_accepted_at_selection(monkeypatch):
    """gfx950's hd128 MX rows serve 256x128 and 64x64 and their hd256 rows 256x64; selection cannot
    tell which head dim the model runs, so a size some head dim serves passes, and each call checks
    its own row."""
    from xfuser.config.config import RuntimeConfig

    checked = _rows_at(monkeypatch, "mxfp8", (128, 256), {(128, (256, 128)), (256, (256, 64))})

    registry.get(AttentionBackendType.AITER_MXFP8_SOL).validate(RuntimeConfig(sparseattn_block_size=(256, 64)))

    assert checked == [128, 256]


def test_a_block_size_no_head_dim_serves_is_refused_at_selection(monkeypatch):
    from xfuser.config.config import RuntimeConfig

    _rows_at(monkeypatch, "mxfp8", (128, 256), {(128, (256, 128)), (256, (256, 64))})

    with pytest.raises(ValueError, match="no Sol-Attn kernel at head dim 128"):
        registry.get(AttentionBackendType.AITER_MXFP8_SOL).validate(RuntimeConfig(sparseattn_block_size=(64, 32)))


def test_after_selection_the_head_dim_check_is_a_table_read(monkeypatch):
    """Answering from aiter reads its manifest, which a compiled attention call cannot; once the
    kernel module has filled the table, each call only reads it."""
    from xfuser.core.attention.backends.aiter_sol import spec
    from xfuser.core.attention.sparsity import sol

    monkeypatch.setitem(spec.SERVED_HEAD_DIMS, "bf16", (128, 256))
    monkeypatch.setattr(sol, "sol_attn_head_dims_built", lambda recipe: pytest.fail("queried aiter per call"))
    accepts = registry.get(AttentionBackendType.AITER_BF16_SOL).accepts
    tensor = torch.zeros((1, 2, 8, 256), dtype=torch.bfloat16)

    assert accepts.unmet(tensor, tensor, tensor, AttnCall()) is None
    assert accepts.head_dims() == (128, 256)


def _a2a_operands():
    codes = tuple(torch.zeros((1, 256, 2, 128), dtype=torch.uint8) for _ in range(3))
    descales = tuple(torch.ones(1) for _ in range(3))
    return codes, descales


def test_the_a2a_launcher_hands_typed_codes_beta_and_recipe_to_the_prequantized_row(monkeypatch):
    """Attention A2A's input hop delivers bytes; the row has to get them as the recipe's codes,
    with the call's beta, on the recipe the backend names."""
    from xfuser.core.attention.backends.aiter_sol import kernel

    seen = {}

    def record(query, key, value, *descales, **kwargs):
        seen.update(kwargs, dtypes=(query.dtype, key.dtype, value.dtype), descales=descales)
        return torch.zeros(query.shape, dtype=torch.bfloat16)

    monkeypatch.setattr(kernel, "sol_attn_bshd_prequantized", record)
    monkeypatch.setattr(kernel, "sol_attn_code_dtypes", lambda recipe: (torch.int8, torch.float8_e4m3fn))
    codes, descales = _a2a_operands()

    kernel.sol_attention_a2a_packed(
        *codes, *descales, AttnCall(attention_kwargs={"solattn_beta": 0.25}), recipe="i8fp8"
    )

    assert seen["dtypes"] == (torch.int8, torch.int8, torch.float8_e4m3fn)
    assert all(actual is expected for actual, expected in zip(seen["descales"], descales, strict=True))
    assert (seen["recipe"], seen["beta"], seen["block_tile"], seen["tilt_rank"]) == ("i8fp8", 0.25, None, 0)


@pytest.mark.parametrize("name", ["cost sink", "exact keys", "exact rows"])
def test_the_a2a_launcher_refuses_what_has_no_route_over_the_input_hop(name):
    from xfuser.core.attention.backends.aiter_sol import kernel
    from xfuser.core.attention.sparsity.head_balance import COST_SINK_KEY
    from xfuser.core.attention.spec import EXACT_KV_TOKENS_KEY, EXACT_Q_TOKENS_KEY

    key = {"cost sink": COST_SINK_KEY, "exact keys": EXACT_KV_TOKENS_KEY, "exact rows": EXACT_Q_TOKENS_KEY}[name]
    codes, descales = _a2a_operands()

    with pytest.raises(kernel.SolAttnUnsupported, match="over Attention A2A's input hop does not take"):
        kernel.sol_attention_a2a_packed(
            *codes, *descales, AttnCall(attention_kwargs={key: torch.ones(2)}), recipe="i8fp8"
        )


# The Sol-Attn rows with an MXFP4 or MXFP6 operand, and their (Q, K, V) formats.
_MX_ROWS = {
    "f8f6": ("FP8", "FP8", "MXFP6"),
    "f6f8": ("MXFP6", "MXFP6", "FP8"),
    "mxfp6": ("MXFP6", "MXFP6", "MXFP6"),
    "f6f4": ("MXFP6", "MXFP6", "MXFP4"),
    "mxfp4": ("MXFP4", "MXFP4", "MXFP4"),
}


def _fake_aiter(**overrides):
    """AITER's namespace as Sol-Attn's pre-quantized route reads it, formats by name, with an
    mha_v4_sol_prequantized serving every row in _MX_ROWS."""
    namespace = {
        "fp8_dtype": torch.float8_e4m3fn,
        "fmt": SimpleNamespace(MXFP4="MXFP4", MXFP6="MXFP6"),
        "native_fp8_format": lambda: "FP8",
        "prequantized": None,
        "prequantized_recipes": tuple(_MX_ROWS.values()),
    }
    return SimpleNamespace(**{**namespace, **overrides})


@pytest.mark.parametrize(
    "recipe, served, match",
    [
        ("bf16", None, "'bf16' takes no pre-quantized operands"),
        ("mxfp6", (), "'mxfp6' row over pre-quantized operands needs an AITER whose mha_v4_sol_prequantized serves it"),
        ("mxfp4", (_MX_ROWS["mxfp6"],), "'mxfp4' row over pre-quantized operands needs an AITER"),
    ],
)
def test_prequantized_operands_need_a_row_this_aiter_serves_over_them(monkeypatch, recipe, served, match):
    from xfuser.core.attention.sparsity import sol

    overrides = {} if served is None else {"prequantized_recipes": served}
    monkeypatch.setattr(sol, "_AITER", _fake_aiter(**overrides))

    with pytest.raises(sol.SolAttnUnsupported, match=match):
        sol.sol_attn_code_dtypes(recipe)


@pytest.mark.parametrize(
    "recipe, change, match",
    [
        ("i8fp8", {"query": torch.zeros((1, 256, 2, 128), dtype=torch.bfloat16)}, "takes torch.int8 Q codes"),
        ("i8fp8", {"key_descale": torch.ones(2)}, "takes one float32 K descale"),
        ("fp8", {"value_descale": torch.ones(1, dtype=torch.bfloat16)}, "takes one float32 V descale"),
        ("mxfp8", {"query_descale": torch.ones(1)}, r"takes Q's E8M0 scales as uint8 \(1, 256, 2, 4\)"),
        ("mxfp8", {"key_descale": torch.zeros((1, 255, 2, 4), dtype=torch.uint8)}, "takes K's E8M0 scales"),
        ("mxfp8", {"value_descale": torch.zeros((1, 256, 2, 4), dtype=torch.uint8)}, "takes one float32 V descale"),
    ],
)
def test_prequantized_operands_are_an_addressable_rows_codes_and_scales(monkeypatch, recipe, change, match):
    """Checked before any AITER call: a mismatched view would otherwise reach the kernel as data."""
    from xfuser.core.attention.sparsity import sol

    monkeypatch.setattr(sol, "_AITER", _fake_aiter())
    qk = torch.int8 if recipe == "i8fp8" else torch.float8_e4m3fn
    qk_scale = torch.zeros((1, 256, 2, 4), dtype=torch.uint8) if recipe == "mxfp8" else torch.ones(1)
    operands = {
        "query": torch.zeros((1, 256, 2, 128), dtype=qk),
        "key": torch.zeros((1, 256, 2, 128), dtype=qk),
        "value": torch.zeros((1, 256, 2, 128), dtype=torch.float8_e4m3fn),
        "query_descale": qk_scale,
        "key_descale": qk_scale.clone(),
        "value_descale": torch.ones(1),
    }
    operands.update(change)

    with pytest.raises(sol.SolAttnUnsupported, match=match):
        sol.sol_attn_bshd_prequantized(**operands, recipe=recipe, beta=0.5)


def _mx_operands(recipe):
    """`recipe`'s codes in the dtypes the input hop's views give them, MXFP4 and MXFP6 ones as
    bytes, and stand-ins for their scales, which xDiT does not read."""

    def codes(fmt):
        return torch.zeros((1, 256, 2, 128), dtype=torch.float8_e4m3fn if fmt == "FP8" else torch.uint8)

    q_format, k_format, v_format = _MX_ROWS[recipe]
    return {
        "query": codes(q_format),
        "key": codes(k_format),
        "value": codes(v_format),
        "query_descale": torch.ones(1),
        "key_descale": torch.ones(1),
        "value_descale": torch.ones(1),
    }


@pytest.mark.parametrize("recipe", list(_MX_ROWS))
def test_prequantized_mx_codes_go_to_aiters_route_with_the_calls_settings(monkeypatch, recipe):
    """AITER routes and pools a row with an MX operand on its codes; xDiT hands them over as they
    came, with the call's beta and tile, and leaves the softmax scale at AITER's 1/sqrt(128), the
    one the hop folded into an MX Q."""
    from xfuser.core.attention.sparsity import sol

    seen = {}

    def record(*operands, **kwargs):
        seen.update(kwargs, operands=operands)
        return torch.zeros((1, 256, 2, 128), dtype=torch.bfloat16)

    monkeypatch.setattr(sol, "_AITER", _fake_aiter(prequantized=record))
    operands = _mx_operands(recipe)

    sol.sol_attn_bshd_prequantized(**operands, recipe=recipe, beta=0.25, block_tile=(256, 128))

    assert all(actual is expected for actual, expected in zip(seen["operands"][:6], operands.values(), strict=True))
    assert seen["operands"][6:] == _MX_ROWS[recipe]
    assert (seen["beta"], seen["softmax_scale"], seen["block_tile"]) == (0.25, None, (256, 128))


@pytest.mark.parametrize("recipe", ["mxfp6", "mxfp4"])
@pytest.mark.parametrize(
    "change, match",
    [({"tilt_rank": 1}, "--solattn_tilt_rank needs the BF16 Q"), ({"key_seqlen": 200}, "cannot be shortened")],
)
def test_prequantized_mx_refuses_what_its_codes_cannot_serve(monkeypatch, recipe, change, match):
    from xfuser.core.attention.sparsity import sol

    monkeypatch.setattr(sol, "_AITER", _fake_aiter(prequantized=lambda *a, **k: None))

    with pytest.raises(sol.SolAttnUnsupported, match=match):
        sol.sol_attn_bshd_prequantized(**_mx_operands(recipe), recipe=recipe, beta=0.5, block_tile=(256, 128), **change)


def test_the_backend_drops_a_declared_trailing_pad_by_length(monkeypatch):
    """Sol-Attn takes no mask. The pad's length is handed over rather than the pad gathered away,
    and the kernel attends the remaining keys as they are, however they fall on its tile."""
    seen = _record_sol_calls(monkeypatch)
    query = torch.zeros((1, 2, 256, 128), dtype=torch.bfloat16)
    kwargs = _trailing_pad(1, 201, 256)

    _run(
        AttentionBackendType.AITER_FP8_SOL,
        query,
        query,
        query,
        varlen=VarlenPacking.from_kwargs(kwargs),
        attention_kwargs=kwargs,
    )

    assert seen["key_seqlen"] == 201


def _aiter_build(monkeypatch, *, hd256, sol_rows=None):
    """Stand in for an aiter build with or without the hd256 rows: its hd256 quantizers, whether
    its geometry queries take a head dim, and whether its manifest has hd256 Sol rows (by default
    exactly when it has the rest)."""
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


@pytest.mark.parametrize("hd256", [True, False], ids=["hd256-build", "hd128-build"])
def test_each_backend_accepts_the_head_dims_its_aiter_build_has_rows_at(monkeypatch, hd256):
    """The model gate reads these at selection, so a head dim the build has no row for is refused
    before the model loads rather than at its first attention call."""
    from xfuser.core.attention.sparsity.sol import SOL_ATTN_HEAD_DIMS

    _aiter_build(monkeypatch, hd256=hd256)
    for spec in _sol_specs():
        declared = SOL_ATTN_HEAD_DIMS[spec.impl.bound["recipe"]]
        assert spec.accepts.head_dims() == (declared if hd256 else (128,)), spec.type.name


@pytest.mark.parametrize("hd256", [True, False], ids=["hd256-build", "hd128-build"])
def test_an_hd256_call_needs_a_recipe_and_a_build_with_an_hd256_row(monkeypatch, hd256):
    _aiter_build(monkeypatch, hd256=hd256)
    tensor = torch.zeros((1, 2, 8, 256), dtype=torch.bfloat16)
    assert "head dimension 128 only" in registry.get(AttentionBackendType.AITER_FP8_SOL).rejects(
        tensor, tensor, tensor, AttnCall()
    )
    refusal = registry.get(AttentionBackendType.AITER_MXFP4_SOL).rejects(tensor, tensor, tensor, AttnCall())
    assert (refusal is None) == hd256, refusal


def test_hd256_quantizers_without_an_hd256_sol_row_keep_the_backends_at_head_dim_128(monkeypatch):
    """aiter ships hd256 quantizers for its dense rows before it has hd256 Sol rows; the manifest
    decides."""
    _aiter_build(monkeypatch, hd256=True, sol_rows=False)
    for spec in _sol_specs():
        assert spec.accepts.head_dims() == (128,), spec.type.name
