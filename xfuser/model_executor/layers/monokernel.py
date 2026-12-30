"""Self-attention input through AITER's pre-attention monokernel (``--pre_attention_monokernel``).

With a fused AITER INT8 or MXFP6 Q/K/V projection and Attention A2A active, one persistent
launch per call runs the projection with the model's Q/K prep, quantizes into the Attention
A2A profile and sends the Ulysses all-to-all from inside the kernel
(``PreAttentionMonokernel``, on its INT8 or A6W6 host GEMM). The packed MHA then reads the
received buffers as it reads Attention A2A's.

A model supplies its Q/K prep as the fields of AITER's ``PrepSpec`` (norm, RoPE, Hadamard
and eps), its projection's bias, Q's and K's column vectors in the spec's order (such as the
norm weights), and the spec's per-token tables side by side (``rope_tables``).

With ``--post_attention_monokernel``, ``monokernel_attention_projected`` also runs AITER's
post-attention monokernel (``PostAttentionMonokernel``): the attention output quantized to
MXFP6 or INT8 and sent to its rows' owners on the copy engines, and the output projection as
one persistent A6W6 or INT8 GEMM that starts once all of it has landed.
"""

import functools
import operator
from typing import List, Optional

import torch

from xfuser.logger import init_logger

logger = init_logger(__name__)

# Q/K Hadamard placements the GEMM epilogue reproduces.
MONOKERNEL_HADAMARD = ("preprocess", "none")
HEAD_DIM = 128
# AITER's tiled K/V layouts take each rank's rows in 128-token tiles.
ROWS_MULTIPLE = 128
# The post-attention monokernel's GEMM takes them in 256-row blocks.
POST_ATTENTION_ROWS_MULTIPLE = 256
# The session's call counter is host state, so Inductor runs the op between CUDA graph
# partitions instead of capturing it.
_HOST_STATE = (torch.Tag.cudagraph_unsafe,) if hasattr(torch.Tag, "cudagraph_unsafe") else ()
_SESSIONS = {}
_POST_SESSIONS = {}
_COLUMNS = {}


@functools.cache
def monokernel_profiles() -> tuple[str, ...]:
    """The Attention A2A profiles the installed AITER's monokernel writes; none without it."""
    try:
        from aiter.ops.flydsl.attention_a2a_profiles import ATTENTION_A2A_PROFILES
        from aiter.ops.flydsl.pre_attention_monokernel import PreAttentionMonokernel  # noqa: F401
    except ImportError:
        return ()
    return tuple(ATTENTION_A2A_PROFILES)


def _gather_failures(error: Optional[str], group=None) -> Optional[str]:
    """Every rank's ``error`` in ``group`` as one message, or None where no rank has one. Collective
    where torch.distributed is initialized, so that every rank raises together rather than one
    rank raising while its peers wait for it in the next collective."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return error
    errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, error, group=group)
    return "; ".join(f"rank {rank}: {message}" for rank, message in enumerate(errors) if message is not None) or None


def require_pre_attention_monokernel() -> None:
    """Collective: raise on every rank where any rank lacks AITER's pre-attention monokernel."""
    error = None if monokernel_profiles() else "aiter.ops.flydsl.pre_attention_monokernel does not import"
    failures = _gather_failures(error)
    if failures:
        raise RuntimeError(
            "--pre_attention_monokernel needs AITER's pre-attention monokernel "
            f"(aiter.ops.flydsl.pre_attention_monokernel): {failures}"
        )


_POST_ATTENTION_SESSION = (
    "aiter.ops.flydsl.post_attention_monokernel",
    ("PostAttentionMonokernel", "post_attention_monokernel_unsupported"),
)
# What --post_attention_monokernel calls in AITER on each host GEMM, by module.
_POST_ATTENTION_AITER = {
    "a6w6": (
        (
            "aiter.ops.flydsl.a6w6_host_ops",
            ("a6w6_host_ops_unsupported", "a6w6_host_linear", "a6w6_host_linear_to_a", "norm_quant"),
        ),
        _POST_ATTENTION_SESSION,
        ("aiter.ops.flydsl.pre_attention_monokernel", ("host_weight_order",)),
    ),
    "int8": (
        (
            "aiter.ops.flydsl.int8_host_ops",
            ("int8_host_ops_unsupported", "int8_host_linear", "int8_host_linear_to_a", "norm_quant"),
        ),
        _POST_ATTENTION_SESSION,
    ),
}


def _post_attention_aiter_missing(gemm: str) -> Optional[str]:
    """What this rank's AITER lacks of the post-attention stack on the ``gemm`` host, or why its host ops cannot
    run here; None if nothing."""
    import importlib

    for name, functions in _POST_ATTENTION_AITER[gemm]:
        try:
            module = importlib.import_module(name)
        except ImportError as error:
            return f"{name} does not import: {error}"
        missing = [function for function in functions if not hasattr(module, function)]
        if missing:
            return f"{name} lacks {', '.join(missing)}"
    # An AITER whose session has no GEMMS runs the A6W6 host only.
    gemms = getattr(importlib.import_module(_POST_ATTENTION_SESSION[0]), "GEMMS", ("a6w6",))
    if gemm not in gemms:
        return f"{_POST_ATTENTION_SESSION[0]} runs {', '.join(gemms)}, not {gemm}"
    host_ops = importlib.import_module(f"aiter.ops.flydsl.{gemm}_host_ops")
    return getattr(host_ops, f"{gemm}_host_ops_unsupported")()


def require_post_attention_monokernel(gemm: str = "a6w6") -> None:
    """Collective: raise on every rank where any rank lacks AITER's post-attention stack on the ``gemm`` host."""
    failures = _gather_failures(_post_attention_aiter_missing(gemm))
    if failures:
        raise RuntimeError(
            f"--post_attention_monokernel needs AITER's post-attention monokernel and {gemm.upper()} host ops "
            f"(aiter.ops.flydsl.post_attention_monokernel, aiter.ops.flydsl.{gemm}_host_ops): {failures}"
        )


def rope_tables(freqs_cos: torch.Tensor, freqs_sin: torch.Tensor, head_dim: int):
    """Wan's interleaved cos/sin as the tables of AITER's interleaved ``RoPE``: per token, one
    FP32 value per rotation pair of cos, then of sin, [rows, head_dim]."""
    cos = freqs_cos.reshape(-1, head_dim)[:, 0::2]
    sin = freqs_sin.reshape(-1, head_dim)[:, 1::2]
    return torch.cat((cos, sin), dim=1).float().contiguous()


def _prep(norm, rope, has_bias, hadamard, eps):
    from aiter.ops.flydsl.pre_attention_monokernel import PrepSpec

    return PrepSpec(norm=norm, rope=rope, bias=has_bias, hadamard=hadamard, eps=eps)


def _direct_valid_kv_len(valid_kv_len, rows, world):
    """Direct K/V profiles receive K and V trimmed to valid_kv_len, as AITER's push sends them."""
    from xfuser.core.distributed import attention_a2a

    return attention_a2a._select_direct_valid_kv_len(attention_a2a._ATTENTION_A2A_CONFIG, valid_kv_len, rows, world)


def require_monokernel(
    rows: int,
    in_features: int,
    heads: int,
    norm: str,
    rope: str,
    has_bias: bool,
    hadamard: bool,
    eps: float,
    valid_kv_len: Optional[int],
    profile: str,
    gemm: str,
    sol_recipe: Optional[str],
) -> None:
    """Raise, with the reason, where ``monokernel_attention`` cannot take this call.
    The arguments are ``monokernel_attention``'s, with ``rows`` per rank, and ``sol_recipe``
    the step's Sol-Attn recipe, which the monokernel's dense MHA does not run."""
    # assume_constant_result takes no symbolic row count; operator.index specializes one with a guard.
    args = (operator.index(rows), in_features, heads, norm, rope, has_bias, hadamard, eps, valid_kv_len, profile, gemm)
    if not _serves(*args, sol_recipe):
        _raise_refusal(*args, sol_recipe)


@torch.compiler.assume_constant_result
def _serves(*args) -> bool:
    return monokernel_refusal(*args) is None


@torch._dynamo.disable
def _raise_refusal(*args):
    raise RuntimeError(
        f"--pre_attention_monokernel cannot run this self-attention: {monokernel_refusal(*args)}. "
        "Attention A2A runs it: drop --pre_attention_monokernel and keep --attention_a2a auto"
    )


def monokernel_refusal(
    rows, in_features, heads, norm, rope, has_bias, hadamard, eps, valid_kv_len, profile, gemm, sol_recipe
) -> Optional[str]:
    """Why ``monokernel_attention`` cannot take this call, or None when it can."""
    from xfuser.core.distributed import get_ulysses_parallel_world_size

    if sol_recipe is not None:
        return f"Sol-Attn ({sol_recipe}) routes on Attention A2A's input hop, not the monokernel's dense attention"
    world = get_ulysses_parallel_world_size()
    direct = _direct_valid_kv_len(valid_kv_len, rows, world)
    return _aiter_refusal(world, rows, in_features, heads, norm, rope, has_bias, hadamard, eps, direct, profile, gemm)


@functools.cache
def _aiter_refusal(world, rows, in_features, heads, norm, rope, has_bias, hadamard, eps, valid_kv_len, profile, gemm):
    from aiter.ops.flydsl.pre_attention_monokernel import pre_attention_monokernel_unsupported

    reason = pre_attention_monokernel_unsupported(
        world_size=world,
        rows=rows,
        K=in_features,
        heads=heads,
        profile=profile,
        gemm=gemm,
        prep=_prep(norm, rope, has_bias, hadamard, eps),
        valid_kv_len=valid_kv_len,
    )
    if reason is None:
        return None
    return f"AITER refuses {rows} rows per rank on profile {profile} with the {gemm} host: {reason}"


def _session(rows, in_features, heads, prep, profile, valid_kv_len, gemm):
    from xfuser.core.distributed import (
        get_ulysses_parallel_group,
        get_ulysses_parallel_rank,
        get_ulysses_parallel_world_size,
    )

    group = get_ulysses_parallel_group()
    key = (id(group), rows, in_features, heads, prep, profile, valid_kv_len, gemm)
    session = _SESSIONS.get(key)
    if session is None:
        from aiter.ops.flydsl.pre_attention_monokernel import PreAttentionMonokernel

        session = PreAttentionMonokernel(
            rank=get_ulysses_parallel_rank(),
            world_size=get_ulysses_parallel_world_size(),
            rows=rows,
            K=in_features,
            heads=heads,
            profile=profile,
            group=group,
            prep=prep,
            valid_kv_len=valid_kv_len,
            gemm=gemm,
        )
        _SESSIONS[key] = session
        logger.info(
            "monokernel session: %s host, %d rows per rank, %d heads, K %d, profile %s, prep %s",
            gemm,
            rows,
            heads,
            in_features,
            profile,
            prep,
        )
    return session


def _post_session(rows, heads_local, out_features, gemm):
    from xfuser.core.distributed import (
        get_ulysses_parallel_group,
        get_ulysses_parallel_rank,
        get_ulysses_parallel_world_size,
    )

    group = get_ulysses_parallel_group()
    key = (id(group), rows, heads_local, out_features, gemm)
    session = _POST_SESSIONS.get(key)
    if session is None:
        from aiter.ops.flydsl.post_attention_monokernel import (
            PostAttentionMonokernel,
            post_attention_monokernel_unsupported,
        )

        world = get_ulysses_parallel_world_size()
        shape = dict(world_size=world, rows=rows, heads_local=heads_local, out_features=out_features)
        if gemm != "a6w6":
            # A session that runs the A6W6 host only takes no gemm.
            shape["gemm"] = gemm
        reason = post_attention_monokernel_unsupported(**shape)
        failures = _gather_failures(reason, group)
        if failures:
            raise RuntimeError(
                f"AITER's post-attention monokernel refuses {rows} rows per rank, {heads_local} heads per rank "
                f"and {out_features} output features on the {gemm} host: {failures}"
            )
        session = PostAttentionMonokernel(rank=get_ulysses_parallel_rank(), group=group, **shape)
        _POST_SESSIONS[key] = session
        logger.info(
            "post-attention monokernel session: %s host, %d rows per rank, %d heads per rank, %d output features",
            gemm,
            rows,
            heads_local,
            out_features,
        )
    return session


def shutdown_monokernel() -> None:
    """Collective: close every cached session, as each rank's last call, and drop the packed columns."""
    sessions = [*_SESSIONS.values(), *_POST_SESSIONS.values()]
    _SESSIONS.clear()
    _POST_SESSIONS.clear()
    _COLUMNS.clear()
    first_error = None
    for session in sessions:
        try:
            session.close()
        except Exception as exc:  # noqa: BLE001 - every session still has to be closed
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise RuntimeError("failed to close a monokernel session") from first_error


def _columns(prep, weight_scale, bias, columns, heads, gemm):
    """The fused Q/K/V weight's column operand, as ``PrepSpec.pack_columns`` packs it: the
    INT8 column scales (none for the A6W6 host, whose MFMA applies the block scales), the
    biases, then the prep's column vectors, Q's and K's from ``columns`` (Q's, then K's, each
    in the spec's order) and ones for V. The parameters stay at their addresses for the life of
    the model, so the addresses name the module; xFuserArgs refuses the CPU offload and FSDP
    modes that free and reuse them."""
    tensors = (weight_scale, bias, *columns)
    key = (prep, gemm) + tuple(None if t is None else t.data_ptr() for t in tensors)
    packed = _COLUMNS.get(key)
    if packed is None:
        names = prep.columns
        if len(columns) != 2 * len(names):
            raise ValueError(f"the prep's column vectors {names} need Q's and K's, got {len(columns)} tensors")
        roles = [dict(zip(names, columns[r * len(names) : (r + 1) * len(names)])) for r in range(2)]
        scales = None if gemm == "a6w6" else weight_scale
        packed = prep.pack_columns(scales, bias, roles, heads, n=3 * heads * HEAD_DIM)
        _COLUMNS[key] = packed
    return packed


def _quantize(x_2d: torch.Tensor, gemm: str):
    """The activations as the host GEMM takes them: INT8 with row scales, or MXFP6 packed."""
    if gemm == "a6w6":
        from aiter.ops.gemm_op_a6w6 import quant_mxfp6_gemm

        return quant_mxfp6_gemm(x_2d)
    from xfuser.model_executor.layers.aiter_int8_linear import _quantize_rows_int8

    return _quantize_rows_int8(x_2d)


def _attention_inputs(
    x_2d,
    weight,
    weight_scale,
    bias,
    columns,
    tables,
    heads,
    norm,
    rope,
    hadamard,
    eps,
    valid_kv_len,
    profile,
    gemm,
    x_packed=None,
    x_packed_scale=None,
):
    """The monokernel launch and the packed MHA's views of what it sent: (query, key, value, scales, world).

    ``x_packed``/``x_packed_scale``: the input already as the host GEMM takes it (``_quantize``);
    ``x_2d`` then gives only the shape."""
    from xfuser.core.attention.backends.aiter_mha_v4.attention_a2a import (
        packed_output_views,
        trim_aiter_mha_v4_a2a_padding,
    )
    from xfuser.core.distributed import get_ulysses_parallel_world_size
    from xfuser.core.distributed.attention_a2a import get_fused_a2a_codecs

    world = get_ulysses_parallel_world_size()
    rows, in_features = x_2d.shape
    codecs = get_fused_a2a_codecs()
    prep = _prep(norm, rope, bias is not None, hadamard, eps)
    direct = _direct_valid_kv_len(valid_kv_len, rows, world)
    session = _session(rows, in_features, heads, prep, profile, direct, gemm)
    packed = _columns(prep, weight_scale, bias, columns, heads, gemm)
    if x_packed is None:
        x_quantized, x_scale = _quantize(x_2d, gemm)
    else:
        x_quantized, x_scale = x_packed, x_packed_scale
    results = session(
        x_quantized,
        x_scale.reshape(-1),
        weight,
        packed,
        None if tables is None else tables.reshape(-1),
        weight_scale=weight_scale if gemm == "a6w6" else None,
    )
    shape = (1, world * rows, heads // world, HEAD_DIM)
    (query, key, value), scales = packed_output_views(
        tuple(result.payload for result in results),
        tuple(result.scale for result in results),
        shape,
        codecs,
        valid_kv_len=direct,
    )
    key, value, scales = trim_aiter_mha_v4_a2a_padding(key, value, scales, valid_kv_len, codecs, profile)
    return query, key, value, scales, world


@torch.library.custom_op("xfuser::monokernel_attention", mutates_args=(), tags=_HOST_STATE)
def monokernel_attention(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    columns: List[torch.Tensor],
    tables: Optional[torch.Tensor],
    heads: int,
    norm: str,
    rope: str,
    hadamard: bool,
    eps: float,
    valid_kv_len: Optional[int],
    profile: str,
    gemm: str,
    x_packed: Optional[torch.Tensor] = None,
    x_packed_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The monokernel, then the packed MHA: [1, S_global, heads / world, 128] BF16.

    ``x_2d`` is the BF16 input [rows, in_features]. ``norm``, ``rope``, ``hadamard`` and
    ``eps`` are the fields of AITER's ``PrepSpec``, which also takes the bias when ``bias``
    is given. ``columns`` holds Q's and K's column vectors in the spec's order, ``tables``
    the spec's tables side by side, FP32 [rows, table width]. ``gemm``: "int8" takes the
    INT8 weight with its row scales (``xFuserAiterInt8Linear``); "a6w6" takes the weight
    packed in the A6W6 host's row order (``xFuserMXFP6Linear.weight_packed_host``,
    ``weight_scale_host``). ``x_packed``/``x_packed_scale``: ``x_2d`` already quantized for
    the host (``_attention_inputs``).
    """
    from xfuser.core.distributed.attention_a2a import launch_attention_a2a_packed

    query, key, value, scales, _ = _attention_inputs(
        x_2d,
        weight,
        weight_scale,
        bias,
        columns,
        tables,
        heads,
        norm,
        rope,
        hadamard,
        eps,
        valid_kv_len,
        profile,
        gemm,
        x_packed,
        x_packed_scale,
    )
    return launch_attention_a2a_packed(query, key, value, *scales, profile, HEAD_DIM**-0.5).contiguous()


@monokernel_attention.register_fake
def _(
    x_2d,
    weight,
    weight_scale,
    bias,
    columns,
    tables,
    heads,
    norm,
    rope,
    hadamard,
    eps,
    valid_kv_len,
    profile,
    gemm,
    x_packed=None,
    x_packed_scale=None,
):
    from xfuser.core.distributed import get_ulysses_parallel_world_size

    world = get_ulysses_parallel_world_size()
    return x_2d.new_empty((1, world * x_2d.shape[0], heads // world, HEAD_DIM), dtype=torch.bfloat16)


def output_projection_operands(linear, gemm: str):
    """``(weight, weight_scale, bias)`` of an output projection as the post-attention monokernel takes them on
    the ``gemm`` host: MXFP6 in the host's row order with its bias in FP32, or INT8 with its scales and then its
    bias in one operand and None for the bias."""
    if gemm == "int8":
        return linear.weight_int8, linear.columns_host, None
    return linear.weight_packed_host, linear.weight_scale_host, linear.bias_host


def _out_features(out_weight_scale, out_bias) -> int:
    return out_weight_scale.numel() // 2 if out_bias is None else out_bias.numel()


@torch.library.custom_op("xfuser::monokernel_attention_projected", mutates_args=(), tags=_HOST_STATE)
def monokernel_attention_projected(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    columns: List[torch.Tensor],
    tables: Optional[torch.Tensor],
    heads: int,
    norm: str,
    rope: str,
    hadamard: bool,
    eps: float,
    valid_kv_len: Optional[int],
    profile: str,
    gemm: str,
    out_weight: torch.Tensor,
    out_weight_scale: torch.Tensor,
    out_bias: Optional[torch.Tensor],
    x_packed: Optional[torch.Tensor] = None,
    x_packed_scale: Optional[torch.Tensor] = None,
    out_residual: Optional[torch.Tensor] = None,
    out_gate: Optional[torch.Tensor] = None,
    out_gemm: str = "a6w6",
) -> torch.Tensor:
    """``monokernel_attention``, then the post-attention monokernel: the output exchange and
    the output projection on the ``out_gemm`` host, its operands as ``output_projection_operands`` gives them:
    [1, rows, out_features] BF16; with ``out_residual`` and ``out_gate``, ``bf16(out_residual + out_gate * out)``."""
    from xfuser.core.distributed.attention_a2a import launch_attention_a2a_packed

    query, key, value, scales, world = _attention_inputs(
        x_2d,
        weight,
        weight_scale,
        bias,
        columns,
        tables,
        heads,
        norm,
        rope,
        hadamard,
        eps,
        valid_kv_len,
        profile,
        gemm,
        x_packed,
        x_packed_scale,
    )

    attention = launch_attention_a2a_packed(query, key, value, *scales, profile, HEAD_DIM**-0.5).contiguous()
    rows, n = x_2d.shape[0], _out_features(out_weight_scale, out_bias)
    residual = gate = None
    if out_residual is not None:
        residual = out_residual.reshape(rows, n).contiguous()
        gate = None if out_gate is None else out_gate.float().reshape(-1).contiguous()
    session = _post_session(rows, heads // world, n, out_gemm)
    out = session(attention, out_weight, out_weight_scale, out_bias, residual, gate)
    return out.view(1, rows, n)


@monokernel_attention_projected.register_fake
def _(
    x_2d,
    weight,
    weight_scale,
    bias,
    columns,
    tables,
    heads,
    norm,
    rope,
    hadamard,
    eps,
    valid_kv_len,
    profile,
    gemm,
    out_weight,
    out_weight_scale,
    out_bias,
    x_packed=None,
    x_packed_scale=None,
    out_residual=None,
    out_gate=None,
    out_gemm="a6w6",
):
    return x_2d.new_empty((1, x_2d.shape[0], _out_features(out_weight_scale, out_bias)), dtype=torch.bfloat16)
