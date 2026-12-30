"""Feature-gated MoRI fused all-to-all integration for Wan USP."""

import ctypes
import hashlib
import importlib
import inspect
import socket
from dataclasses import replace

import torch
import torch.distributed as dist

from xfuser.core.attention.backends.aiter_mha_v4.attention_a2a import (
    fake_packed_raw_outputs,
    packed_output_views,
)
from xfuser.logger import init_logger, warn_once

try:
    from torch._higher_order_ops.effects import (
        _EffectType,
        _register_effectful_op,
        with_effects,
    )
except (AttributeError, ImportError):
    _EffectType = None
    _register_effectful_op = None
    with_effects = None

try:
    from torch.fx.node import has_side_effect
except (AttributeError, ImportError):
    has_side_effect = None

from xfuser.config.attention_a2a import AttentionA2AConfig, attention_a2a_profiles_for_arch, sol_input_recipe
from xfuser.config.attention_a2a_codecs import (
    E4M3_EXTERNAL_SCALE,
    MXFP4,
    OUTPUT_CODEC_ARCHS,
    OUTPUT_CODECS,
    e4m3_external_scale_from_amax,
)
from xfuser.core.attention.requirements import device_arch

logger = init_logger(__name__)

_CUSTOM_OP_OPTIONS = (
    {"tags": (torch.Tag.cudagraph_unsafe,)}
    if hasattr(torch, "Tag") and "tags" in inspect.signature(torch.library.custom_op).parameters
    else {}
)
_ATTENTION_A2A_POLICY = AttentionA2AConfig()
_ATTENTION_A2A_CONFIG = AttentionA2AConfig()
# The input hop and the output hop of the active recipe; the output hop also runs without the input hop.
_ATTENTION_A2A_ENABLED = False
_ATTENTION_A2A_OUTPUT_ENABLED = False
_FUSED_A2A_SIDESTREAM = False
_FUSED_A2A_INTERLEAVE = False
_FUSED_A2A_HADAMARD_PLACEMENT = "none"
_TRANSPORT_HADAMARD = False
_FUSED_A2A_CODECS = _ATTENTION_A2A_CONFIG.codecs
_FUSED_A2A_PACKED = False
_FUSED_A2A_V_PACK = "default"

_MORI_GROUP_KEY = None
_MORI_CPU_GROUP = None
_OP_CACHE = {}
_OUTPUT_OP_CACHE = {}
_INPUT_SIDE_STREAMS = {}
_INPUT_PENDING = {}
_INPUT_COLLECTIVE_WAITS = {}
_INPUT_COLLECTIVE_LIB = None
_FUSED_A2A_COLLECTIVE = False
_ATTENTION_A2A_TIER2_ENABLED = False
_ATTENTION_A2A_TIER2_REASON = "Attention A2A is disabled"
_ATTENTION_A2A_TIER1_ENABLED = False
_ATTENTION_A2A_TIER1_REASON = "Attention A2A is disabled"
_ATTENTION_A2A_PACKED_LAUNCHER = None
_ATTENTION_A2A_SOL_LAUNCHER = None
_MAX_OP_CACHE_ENTRIES = 4
_ATTENTION_A2A_POISONED = None


def _call_contract_error(name, function, *args, **kwargs):
    if not callable(function):
        return f"{name} is unavailable or not callable"
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError) as exc:
        return f"{name} has no inspectable signature: {exc}"
    try:
        signature.bind(*args, **kwargs)
    except TypeError as exc:
        return f"{name} has an incompatible signature {signature}: {exc}"
    return None


def _tier2_support_status():
    """Probe the private Inductor contract needed by the async lowering."""
    actual = (torch.__version__, torch.version.git_version)
    try:
        from torch._inductor import config, ir
        from torch._inductor.lowering import (
            add_layout_constraint,
            constrain_to_fx_strides,
            register_lowering,
        )
    except (AttributeError, ImportError) as exc:
        return False, f"required Inductor lowering API is unavailable: {exc}"
    collective = getattr(ir, "_CollectiveKernel", None)
    wait = getattr(ir, "_WaitKernel", None)
    tensor_box = getattr(ir, "TensorBox", None)
    placeholder = object()
    contracts = (
        (
            "_CollectiveKernel.create_out_of_place",
            getattr(collective, "create_out_of_place", None),
            (placeholder,) * 10,
            {},
        ),
        (
            "_WaitKernel.create_wait",
            getattr(wait, "create_wait", None),
            (placeholder, placeholder),
            {},
        ),
        (
            "register_lowering",
            register_lowering,
            (placeholder,),
            {"type_promotion_kind": None},
        ),
        (
            "add_layout_constraint",
            add_layout_constraint,
            (placeholder, placeholder),
            {},
        ),
        (
            "constrain_to_fx_strides",
            constrain_to_fx_strides,
            (placeholder,),
            {},
        ),
        (
            "has_side_effect",
            has_side_effect,
            (placeholder,),
            {},
        ),
        (
            "TensorBox.create",
            getattr(tensor_box, "create", None),
            (placeholder,),
            {},
        ),
    )
    for name, function, args, kwargs in contracts:
        error = _call_contract_error(name, function, *args, **kwargs)
        if error is not None:
            return False, f"{error}; Torch build={actual}"
    required_config = (
        "reorder_for_compute_comm_overlap",
        "cpp_wrapper",
    )
    missing_config = [name for name in required_config if not hasattr(config, name)]
    if missing_config:
        return (
            False,
            "required Inductor config option(s) unavailable: " + ", ".join(missing_config) + f"; Torch build={actual}",
        )
    if getattr(getattr(torch, "Tag", None), "cudagraph_unsafe", None) is None:
        return False, f"torch.Tag.cudagraph_unsafe is unavailable; Torch build={actual}"
    return True, None


def _tier1_support_status():
    """Return whether Torch can preserve ordered side-effecting custom ops."""
    required = (
        _EffectType,
        _register_effectful_op,
        with_effects,
        has_side_effect,
        getattr(torch.library, "custom_op", None),
    )
    if any(symbol is None for symbol in required):
        return (
            False,
            "required Torch ordered-effect custom-op APIs are unavailable",
        )
    return True, None


def _register_ordered_effect(op):
    """Register one Tier-1 op when the current Torch exposes ordered effects."""
    if not _tier1_support_status()[0]:
        return
    _register_effectful_op(op, _EffectType.ORDERED)
    has_side_effect(op)


def _wait_tier2_outputs(pending, wait_op=None):
    wait_op = wait_op or torch.ops.xfuser.fused_a2a_input_wait.default
    return [wait_op(tensor) for tensor in pending]


def _consume_input_collective_wait(input):
    trio, handle, role = _INPUT_COLLECTIVE_WAITS.pop(input.data_ptr())
    stream = torch.cuda.current_stream(input.device)
    if trio["waited"] < role or trio["stream"] != stream:
        # Q/K/V share one side stream, so its latest event also covers earlier roles.
        stream.wait_event(trio["events"][-1])
        trio["waited"] = len(trio["events"]) - 1
        trio["stream"] = stream
    if role == 2:
        _INPUT_PENDING.pop(handle, None)
    return input


_LOWERING_CACHE_TAG_PREFIX = "xfuser-attention-a2a-lowering-"


def _tag_compile_caches_with_lowering(source):
    """Key Inductor's compile caches on the Tier-2 lowering's source, which they do not cover.

    Without it a graph compiled under an earlier lowering is reused as is. Tags set by the user stay.
    """
    tags = [
        tag
        for tag in torch.compiler.config.cache_key_tag.split(",")
        if tag and not tag.startswith(_LOWERING_CACHE_TAG_PREFIX)
    ]
    tags.append(_LOWERING_CACHE_TAG_PREFIX + hashlib.sha256(source.encode()).hexdigest()[:16])
    torch.compiler.config.cache_key_tag = ",".join(tags)


def _register_input_collective():
    from torch._inductor import config, ir
    from torch._inductor.lowering import (
        add_layout_constraint,
        constrain_to_fx_strides,
        register_lowering,
    )
    from torch._inductor.virtualized import V

    config.reorder_for_compute_comm_overlap = True
    lib = torch.library.Library("xfuser", "FRAGMENT")
    lib.define(
        "fused_a2a_input_collective(Tensor input, Tensor lifetime, "
        "Tensor[] previous, int role, str profile, int rank, "
        "int world_size, int? valid_kv_len, str group_name) -> Tensor[]",
        tags=(torch.Tag.cudagraph_unsafe,),
    )
    lib.define(
        "fused_a2a_input_wait(Tensor input) -> Tensor",
        tags=(torch.Tag.cudagraph_unsafe,),
    )
    lib.define(
        "fused_a2a_input_wait_kernel(Tensor input) -> ()",
        tags=(torch.Tag.cudagraph_unsafe,),
    )

    def submit(input, lifetime, previous, role, profile, rank, world_size, valid_kv_len, group_name):
        del lifetime, previous, world_size
        _require_active_profile(profile)
        group = dist.distributed_c10d._resolve_process_group(group_name)
        handle = (group_name, rank, input.device.index)
        pending = _INPUT_PENDING.get(handle)
        if role == 0 and pending is not None:
            raise ValueError("previous interleaved input has not been consumed")
        pending = _submit_input_role(
            input,
            role,
            group,
            rank,
            pending,
            valid_kv_len,
        )
        _INPUT_PENDING[handle] = pending
        result = pending["results"][-1]
        payload = result.payload
        scale = result.scale
        done = torch.cuda.Event()
        done.record(pending["side"])
        trio = pending.setdefault("trio_waits", {"events": [], "waited": -1, "stream": None})
        trio["events"].append(done)
        for tensor in (payload, scale):
            _INPUT_COLLECTIVE_WAITS[tensor.data_ptr()] = (trio, handle, role)
        return [payload, scale]

    def submit_fake(input, lifetime, previous, role, profile, rank, world_size, valid_kv_len, group_name):
        del lifetime, previous, group_name, rank
        head_major = input.transpose(1, 2)
        payloads, scales = fake_packed_raw_outputs(
            head_major,
            profile,
            world_size,
            valid_kv_len,
        )
        return [payloads[role], scales[role]]

    def wait(input):
        return _consume_input_collective_wait(input)

    def wait_kernel(input):
        _consume_input_collective_wait(input)

    lib.impl("fused_a2a_input_collective", submit, "CUDA")
    lib.impl("fused_a2a_input_wait", wait, "CUDA")
    lib.impl("fused_a2a_input_wait_kernel", wait_kernel, "CUDA")
    torch.library.register_fake("xfuser::fused_a2a_input_collective", submit_fake)
    torch.library.register_fake("xfuser::fused_a2a_input_wait", lambda input: input)
    torch.library.register_fake("xfuser::fused_a2a_input_wait_kernel", lambda input: None)
    submit_op = torch.ops.xfuser.fused_a2a_input_collective.default
    wait_op = torch.ops.xfuser.fused_a2a_input_wait.default
    wait_kernel_op = torch.ops.xfuser.fused_a2a_input_wait_kernel.default
    for op in (submit_op, wait_op):
        add_layout_constraint(op, constrain_to_fx_strides)
        has_side_effect(op)

    @register_lowering(submit_op, type_promotion_kind=None)
    def lower_submit(input, lifetime, previous, role, profile, rank, world_size, valid_kv_len, group_name):
        outputs = ir._CollectiveKernel.create_out_of_place(
            submit_op,
            input,
            lifetime,
            previous,
            role,
            profile,
            rank,
            world_size,
            valid_kv_len,
            group_name,
        )
        # The outputs alias AITER's double-buffered receive buffers, which peers rewrite for the
        # trio two submits later while Inductor still considers them free for its own buffers.
        V.graph.never_reuse_buffers.update(output.get_name() for output in outputs)
        return [ir.TensorBox.create(output) for output in outputs]

    @register_lowering(wait_op, type_promotion_kind=None)
    def lower_wait(input):
        if config.cpp_wrapper:
            raise RuntimeError("Attention A2A Tier-2 wait does not support the C++ wrapper")
        # Compiled graphs reject a custom op that returns its input (always when the CI
        # environment variable is set), so the generated code calls the variant that returns nothing.
        ir._WaitKernel.create_wait(wait_kernel_op, input)
        return input

    _tag_compile_caches_with_lowering(inspect.getsource(_register_input_collective))
    return lib


def _prepare_attention_a2a_packed_launcher():
    """Resolve the traceable packed MHA and Sol-Attn launchers before model compilation."""
    global _ATTENTION_A2A_PACKED_LAUNCHER
    global _ATTENTION_A2A_SOL_LAUNCHER
    if _ATTENTION_A2A_PACKED_LAUNCHER is None:
        from xfuser.core.attention.backends.aiter_mha_v4.kernel import (
            mha_v4_attention_a2a_packed,
        )

        _ATTENTION_A2A_PACKED_LAUNCHER = mha_v4_attention_a2a_packed
    if _ATTENTION_A2A_SOL_LAUNCHER is None:
        from xfuser.core.attention.backends.aiter_sol.kernel import (
            sol_attention_a2a_packed,
        )

        _ATTENTION_A2A_SOL_LAUNCHER = sol_attention_a2a_packed


def _check_attention_output_a2a_contract(arch):
    output_a2a = importlib.import_module("aiter.ops.flydsl.attention_output_a2a_intranode")

    if getattr(output_a2a.PackedAttentionOutputResult, "_fields", ()) != ("payload", "scale"):
        raise RuntimeError("installed AITER has an incompatible attention-output A2A result")
    # AITER that does not list the codecs each architecture serves runs only e4m3 on gfx942.
    served = getattr(
        output_a2a,
        "ATTENTION_OUTPUT_A2A_ARCH_CODECS",
        {"gfx942": ("e4m3",), "gfx950": output_a2a.ATTENTION_OUTPUT_A2A_CODECS},
    ).get(arch, ())
    missing = [codec for codec in OUTPUT_CODECS if arch in OUTPUT_CODEC_ARCHS[codec] and codec not in served]
    if missing:
        raise RuntimeError(
            f"installed AITER does not serve attention-output A2A codec(s) {', '.join(missing)} on {arch}"
        )


def _preflight_attention_a2a_input(config: AttentionA2AConfig, arch: str) -> None:
    """Check that the installed AITER serves the input hop's recipes on ``arch``."""
    from aiter.ops.flydsl.attention_a2a_intranode import (
        AttentionA2AIntraNodeOp,
        PackedRoleResult,
    )

    _prepare_attention_a2a_packed_launcher()
    if getattr(PackedRoleResult, "_fields", ()) != ("payload", "scale"):
        raise RuntimeError("installed AITER has an incompatible PackedRoleResult contract")
    constructor_parameters = inspect.signature(AttentionA2AIntraNodeOp.__init__).parameters
    if "valid_kv_len" not in constructor_parameters:
        raise RuntimeError("installed AITER lacks Attention A2A direct valid K/V output")
    if "group" not in constructor_parameters:
        raise RuntimeError("installed AITER lacks mandatory Attention A2A group validation")
    served = attention_a2a_profiles_for_arch(arch)
    if not served:
        raise RuntimeError(f"Attention A2A requires gfx942 or gfx950, found {arch}")
    if not config.is_auto and config.profile not in served:
        raise RuntimeError(
            f"Attention A2A profile {config.profile} requires {' or '.join(config.archs)}; "
            f"{arch} serves {', '.join(served)}"
        )
    # Auto can select any profile the architecture serves.
    profiles = served if config.is_auto else (config.profile,)
    required_codecs = {codec for profile in profiles for codec in AttentionA2AConfig(profile=profile).codecs}
    source = inspect.getsource(AttentionA2AIntraNodeOp.__init__)
    missing = sorted(codec for codec in required_codecs & {"e4m3_pc", "mxfp6_p"} if repr(codec) not in source)
    if missing:
        raise RuntimeError("installed AITER lacks Attention A2A codec(s) " + ", ".join(missing))


def preflight_attention_a2a(config: AttentionA2AConfig) -> None:
    """Collectively validate the optional A2A runtime before model execution."""
    if not config.any_enabled:
        return
    error = None
    try:
        import mori.shmem as ms

        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
        if config.enabled:
            _preflight_attention_a2a_input(config, arch)
        if config.output_enabled:
            if not any(arch in archs for archs in OUTPUT_CODEC_ARCHS.values()):
                raise RuntimeError(f"the Attention A2A output hop requires gfx942 or gfx950, found {arch}")
            _check_attention_output_a2a_contract(arch)
        required_mori = (
            "shmem_get_unique_id",
            "shmem_init_attr",
            "MORI_SHMEM_INIT_WITH_UNIQUEID",
            "mori_shmem_create_tensor",
            "shmem_finalize",
        )
        missing_mori = [name for name in required_mori if not hasattr(ms, name)]
        if missing_mori:
            raise RuntimeError("installed MORI lacks " + ", ".join(missing_mori))
        if dist.is_initialized():
            hosts = [None] * dist.get_world_size()
            dist.all_gather_object(hosts, socket.gethostname())
            if len(set(hosts)) != 1:
                raise RuntimeError("Attention A2A is intranode-only; all ranks must share one host")
    except Exception as exc:  # noqa: BLE001 - must report any rank-local preflight failure
        error = f"{type(exc).__name__}: {exc}"

    if dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        failures = [f"rank {rank}: {message}" for rank, message in enumerate(errors) if message is not None]
        if failures:
            raise RuntimeError("Attention A2A preflight failed collectively: " + "; ".join(failures))
    elif error is not None:
        raise RuntimeError(f"Attention A2A preflight failed: {error}")


def configure_attention_a2a(
    config: AttentionA2AConfig,
    attention_backend=None,
    *,
    hybrid_schedule: bool = False,
) -> None:
    """Install the process policy and select its initial backend recipe.

    With ``hybrid_schedule``, ``attention_backend`` only stands in until the schedule's first step, so
    ``auto`` accepts one that no hop serves. Otherwise it is the run's backend and has to be served.
    """
    global _ATTENTION_A2A_POLICY
    global _ATTENTION_A2A_TIER2_ENABLED
    global _ATTENTION_A2A_TIER2_REASON
    global _ATTENTION_A2A_TIER1_ENABLED
    global _ATTENTION_A2A_TIER1_REASON
    global _INPUT_COLLECTIVE_LIB

    if not isinstance(config, AttentionA2AConfig):
        raise TypeError("Attention A2A configuration must be AttentionA2AConfig")
    if config != _ATTENTION_A2A_POLICY and (
        _OP_CACHE or _OUTPUT_OP_CACHE or _INPUT_SIDE_STREAMS or _INPUT_PENDING or _MORI_GROUP_KEY is not None
    ):
        raise RuntimeError("Attention A2A policy cannot change after its runtime state is created")
    if not config.any_enabled:
        _ATTENTION_A2A_POLICY = config
        _ATTENTION_A2A_TIER2_ENABLED = False
        _ATTENTION_A2A_TIER2_REASON = "Attention A2A is disabled"
        _ATTENTION_A2A_TIER1_ENABLED = False
        _ATTENTION_A2A_TIER1_REASON = "Attention A2A is disabled"
        _activate_attention_a2a_config(AttentionA2AConfig())
        return
    tier2_enabled, tier2_reason = _tier2_support_status()
    tier1_enabled = False
    tier1_reason = None
    if not tier2_enabled:
        tier1_enabled, tier1_reason = _tier1_support_status()
        if not tier1_enabled:
            raise RuntimeError(
                "Attention A2A is unsupported by this Torch build: "
                f"Tier-2 unavailable ({tier2_reason}); "
                f"Tier-1 unavailable ({tier1_reason}). "
                "Disable quantized Attention A2A with "
                "--attention_a2a none and --attention_a2a_output none, "
                "or install a supported Torch build."
            )
    preflight_attention_a2a(config)
    _ATTENTION_A2A_POLICY = config
    _ATTENTION_A2A_TIER2_ENABLED = tier2_enabled
    _ATTENTION_A2A_TIER2_REASON = tier2_reason
    _ATTENTION_A2A_TIER1_ENABLED = tier1_enabled
    _ATTENTION_A2A_TIER1_REASON = tier1_reason
    if tier2_enabled:
        if _INPUT_COLLECTIVE_LIB is None:
            _INPUT_COLLECTIVE_LIB = _register_input_collective()
    elif not dist.is_initialized() or dist.get_rank() == 0:
        logger.warning(
            "[ATTENTION_A2A] async Inductor collective lowering unavailable; using the Tier-1 ordered AITER path (%s)",
            tier2_reason,
        )
    if attention_backend is None:
        if config.enabled and not config.is_auto:
            raise ValueError(f"Attention A2A profile {config.profile} requires backend {config.attention_backend}")
        # Under auto, a hybrid schedule installs its first backend before the first step.
        # An output-only policy needs no backend.
        _activate_attention_a2a_config(AttentionA2AConfig() if config.enabled else config)
        return
    try:
        resolved = resolve_attention_a2a_backend(config, attention_backend)
    except ValueError:
        # A hybrid schedule installs its first concrete backend immediately
        # before the first denoising step. The initialization backend itself is
        # not part of that schedule, whose backends set_attention_schedule checks.
        if not (config.is_auto and hybrid_schedule):
            raise
        _activate_attention_a2a_config(AttentionA2AConfig())
        return
    _activate_attention_a2a_config(resolved)


def resolve_attention_a2a_backend(policy, attention_backend):
    """The hops ``policy`` runs for ``attention_backend`` with this AITER.

    ``policy.resolve_for_backend``, or its output hop alone where the backend's Sol-Attn row cannot
    consume the input hop's operands (a row with an MXFP4 or MXFP6 operand needs an
    mha_v4_sol_prequantized that serves it). That holds under ``auto`` with the output hop; any
    other policy has no hop left and raises ValueError."""
    resolved = policy.resolve_for_backend(attention_backend)
    recipe = sol_input_recipe(attention_backend) if resolved.enabled else None
    if recipe is None:
        return resolved
    from xfuser.core.attention.sparsity.sol import sol_attn_prequantized_unavailable

    reason = sol_attn_prequantized_unavailable(recipe)
    if reason is None:
        return resolved
    name = attention_backend.name.lower() if hasattr(attention_backend, "name") else str(attention_backend)
    if policy.is_auto and resolved.output_enabled:
        warn_once(logger, "[ATTENTION_A2A] %s keeps the output hop alone: %s", name, reason)
        return replace(resolved, profile="none", hadamard="auto")
    raise ValueError(f"Attention A2A input hop for {name}: {reason}")


def _clear_hip_error_left_by(what: str) -> None:
    """Read and clear an error `what` left pending in HIP's per-thread last-error slot.

    PyTorch reads that slot after its next kernel launch, so a stale error there fails whatever op
    runs next.
    """
    try:
        hip = ctypes.CDLL("libamdhip64.so")
    except OSError:
        return
    error = hip.hipGetLastError()
    if error:
        hip.hipGetErrorName.restype = ctypes.c_char_p
        logger.warning("%s left HIP error %s pending; cleared it", what, hip.hipGetErrorName(error).decode())


def shutdown_attention_a2a() -> None:
    """Synchronously release MoRI and all process-local Attention A2A state."""
    global _ATTENTION_A2A_POLICY
    global _MORI_GROUP_KEY
    global _MORI_CPU_GROUP
    global _ATTENTION_A2A_POISONED
    global _ATTENTION_A2A_TIER2_ENABLED
    global _ATTENTION_A2A_TIER2_REASON
    global _ATTENTION_A2A_TIER1_ENABLED
    global _ATTENTION_A2A_TIER1_REASON

    finalize_error = None
    try:
        if torch.cuda.is_available() and (
            _OP_CACHE or _OUTPUT_OP_CACHE or _INPUT_SIDE_STREAMS or _MORI_GROUP_KEY is not None
        ):
            torch.cuda.synchronize()
        if _MORI_GROUP_KEY is not None:
            import mori.shmem as ms

            ms.shmem_finalize()
            # Once AITER's A2A ops have used MoRI's heap, shmem_finalize returns normally with
            # hipErrorInvalidValue still pending.
            _clear_hip_error_left_by("MoRI's shmem_finalize")
    except Exception as exc:  # noqa: BLE001 - cleanup still has to release process state
        finalize_error = exc
    finally:
        _INPUT_PENDING.clear()
        _INPUT_COLLECTIVE_WAITS.clear()
        _INPUT_SIDE_STREAMS.clear()
        _OP_CACHE.clear()
        _OUTPUT_OP_CACHE.clear()
        if _MORI_CPU_GROUP is not None and dist.is_initialized():
            try:
                dist.destroy_process_group(_MORI_CPU_GROUP)
            except Exception as exc:  # noqa: BLE001 - report after state is reset
                if finalize_error is None:
                    finalize_error = exc
        _MORI_CPU_GROUP = None
        _MORI_GROUP_KEY = None
        _ATTENTION_A2A_POISONED = None
        _ATTENTION_A2A_TIER2_ENABLED = False
        _ATTENTION_A2A_TIER2_REASON = "Attention A2A is disabled"
        _ATTENTION_A2A_TIER1_ENABLED = False
        _ATTENTION_A2A_TIER1_REASON = "Attention A2A is disabled"
        _ATTENTION_A2A_POLICY = AttentionA2AConfig()
        _activate_attention_a2a_config(AttentionA2AConfig())
    if finalize_error is not None:
        raise RuntimeError("failed to finalize MORI Attention A2A") from finalize_error


def activate_attention_a2a_backend(attention_backend) -> None:
    """Select the recipe matching the current denoising-step backend."""
    if not _ATTENTION_A2A_POLICY.any_enabled:
        return
    if _INPUT_PENDING:
        raise RuntimeError("cannot switch Attention A2A recipe while Q/K/V roles are pending")
    _activate_attention_a2a_config(resolve_attention_a2a_backend(_ATTENTION_A2A_POLICY, attention_backend))


def _activate_attention_a2a_config(config: AttentionA2AConfig) -> None:
    global _ATTENTION_A2A_CONFIG
    global _ATTENTION_A2A_ENABLED
    global _ATTENTION_A2A_OUTPUT_ENABLED
    global _FUSED_A2A_SIDESTREAM
    global _FUSED_A2A_INTERLEAVE
    global _FUSED_A2A_HADAMARD_PLACEMENT
    global _TRANSPORT_HADAMARD
    global _FUSED_A2A_CODECS
    global _FUSED_A2A_PACKED
    global _FUSED_A2A_V_PACK
    global _FUSED_A2A_COLLECTIVE

    previous = _ATTENTION_A2A_CONFIG
    runtime_supported = _ATTENTION_A2A_TIER2_ENABLED or _ATTENTION_A2A_TIER1_ENABLED
    runtime_enabled = config.enabled and runtime_supported
    output_enabled = config.output_enabled and runtime_supported
    desired_collective = config.enabled and _ATTENTION_A2A_TIER2_ENABLED
    if (
        config == previous
        and _ATTENTION_A2A_ENABLED == runtime_enabled
        and _ATTENTION_A2A_OUTPUT_ENABLED == output_enabled
        and _FUSED_A2A_COLLECTIVE == desired_collective
    ):
        return

    _ATTENTION_A2A_CONFIG = config
    _ATTENTION_A2A_ENABLED = runtime_enabled
    _ATTENTION_A2A_OUTPUT_ENABLED = output_enabled
    _FUSED_A2A_SIDESTREAM = runtime_enabled
    _FUSED_A2A_INTERLEAVE = runtime_enabled
    effective_hadamard = config.hadamard_placement if runtime_enabled else "none"
    _FUSED_A2A_HADAMARD_PLACEMENT = effective_hadamard
    _TRANSPORT_HADAMARD = effective_hadamard == "transport"
    _FUSED_A2A_CODECS = config.codecs
    _FUSED_A2A_PACKED = runtime_enabled
    _FUSED_A2A_V_PACK = config.v_pack
    _FUSED_A2A_COLLECTIVE = desired_collective
    if config.any_enabled and dist.is_initialized() and dist.get_rank() == 0:
        logger.info(
            "[ATTENTION_A2A_PROFILE] %s->%s hadamard=%s output=%s path=%s",
            previous.profile,
            config.profile,
            effective_hadamard,
            config.output,
            "tier2" if desired_collective else "tier1",
        )


def _input_side_stream(device):
    if not (_FUSED_A2A_SIDESTREAM and (_FUSED_A2A_PACKED or use_fused_a2a_interleave())):
        return None
    if device not in _INPUT_SIDE_STREAMS:
        _INPUT_SIDE_STREAMS[device] = torch.cuda.Stream(device=device)
        logger.debug(
            "Attention A2A sidestream rank=%s device=%s compute=%s side=%s hadamard=%s codecs=%s path=%s",
            dist.get_rank(),
            device,
            torch.cuda.current_stream(device).cuda_stream,
            _INPUT_SIDE_STREAMS[device].cuda_stream,
            _FUSED_A2A_HADAMARD_PLACEMENT,
            _FUSED_A2A_CODECS,
            "tier2" if _FUSED_A2A_COLLECTIVE else "tier1",
        )
    return _INPUT_SIDE_STREAMS[device]


def get_fused_a2a_mode():
    """Return 1 for Attention A2A input transport, otherwise 0."""
    return int(_ATTENTION_A2A_ENABLED)


def get_fused_a2a_hadamard_placement():
    """Return where Q/K Hadamard is applied for the current process."""
    return _FUSED_A2A_HADAMARD_PLACEMENT


def use_fused_a2a_packed():
    return _FUSED_A2A_PACKED


def use_fused_a2a_collective():
    return _FUSED_A2A_COLLECTIVE


def use_fused_a2a_output():
    """Whether the active recipe sends the attention output through the output hop, with or without the input hop."""
    return _ATTENTION_A2A_OUTPUT_ENABLED


def get_attention_a2a_execution_path():
    if not _ATTENTION_A2A_CONFIG.enabled:
        return "disabled"
    return "tier2" if _FUSED_A2A_COLLECTIVE else "tier1"


def get_attention_a2a_tier2_reason():
    return _ATTENTION_A2A_TIER2_REASON


def get_attention_a2a_tier1_reason():
    return _ATTENTION_A2A_TIER1_REASON


def get_fused_a2a_codecs():
    return _FUSED_A2A_CODECS


def get_fused_a2a_profile():
    return _ATTENTION_A2A_CONFIG.profile


def get_fused_a2a_v_pack():
    return _FUSED_A2A_V_PACK


def launch_attention_a2a_packed(
    query,
    key,
    value,
    query_scale,
    key_scale,
    value_scale,
    profile,
    softmax_scale,
):
    """Call the plain packed MHA launcher resolved during A2A preflight."""
    launcher = _ATTENTION_A2A_PACKED_LAUNCHER
    if launcher is None:
        raise RuntimeError("Attention A2A packed MHA launcher was not initialized")
    return launcher(
        query,
        key,
        value,
        query_scale,
        key_scale,
        value_scale,
        profile,
        softmax_scale,
    )


def launch_attention_a2a_sol(
    query,
    key,
    value,
    query_scale,
    key_scale,
    value_scale,
    call,
    *,
    recipe,
):
    """Call the Sol-Attn launcher resolved during A2A preflight, on ``recipe``'s row."""
    launcher = _ATTENTION_A2A_SOL_LAUNCHER
    if launcher is None:
        raise RuntimeError("Attention A2A Sol-Attn launcher was not initialized")
    return launcher(query, key, value, query_scale, key_scale, value_scale, call, recipe=recipe)


def _require_active_profile(profile):
    if _ATTENTION_A2A_POISONED is not None:
        raise RuntimeError(
            f"Attention A2A runtime is poisoned after an earlier submission failure: {_ATTENTION_A2A_POISONED}"
        )
    if profile != _ATTENTION_A2A_CONFIG.profile:
        raise RuntimeError(
            f"compiled Attention A2A profile {profile!r} does not match active "
            f"profile {_ATTENTION_A2A_CONFIG.profile!r}"
        )


def _select_direct_valid_kv_len(
    config,
    valid_kv_len,
    local_sequence,
    world_size,
):
    if valid_kv_len is None or not config.supports_direct_kv_output:
        return None
    full_sequence = local_sequence * world_size
    if not full_sequence - local_sequence < valid_kv_len <= full_sequence:
        return None
    return valid_kv_len


def use_fused_a2a_interleave():
    return _FUSED_A2A_INTERLEAVE and _FUSED_A2A_SIDESTREAM and _FUSED_A2A_PACKED


def fused_a2a_input_role(
    input,
    role,
    group,
    rank,
    pending=None,
    valid_kv_len=None,
):
    """Submit one role, retaining only a traceable handle outside the opaque op."""
    world_size = dist.get_world_size(group)
    valid_kv_len = _select_direct_valid_kv_len(
        _ATTENTION_A2A_CONFIG,
        valid_kv_len,
        input.shape[1],
        world_size,
    )
    if _FUSED_A2A_COLLECTIVE:
        previous = [] if pending is None else list(pending)
        outputs = torch.ops.xfuser.fused_a2a_input_collective.default(
            input,
            input,
            previous,
            role,
            _ATTENTION_A2A_CONFIG.profile,
            rank,
            world_size,
            valid_kv_len,
            group.group_name,
        )
        return (*previous, *outputs)
    handle = (group.group_name, rank, input.device.index)
    if role not in (0, 1, 2) or (role != 0 and pending != (*handle, role)):
        raise ValueError("interleave requires Q, K, V in order")
    _fused_a2a_submit_role(
        input,
        role,
        _ATTENTION_A2A_CONFIG.profile,
        group.group_name,
        rank,
        valid_kv_len,
    )
    return (*handle, role + 1)


@torch.library.custom_op(
    "xfuser::fused_a2a_submit_role",
    mutates_args=(),
    **_CUSTOM_OP_OPTIONS,
)
def _fused_a2a_submit_role(
    input: torch.Tensor,
    role: int,
    profile: str,
    group_name: str,
    rank: int,
    valid_kv_len: int | None,
) -> None:
    # The ordered effect owns peer buffers, handshake state and host parity. CUDA
    # graph replay would bypass those host updates and the runtime pending bridge.
    _require_active_profile(profile)
    group = dist.distributed_c10d._resolve_process_group(group_name)
    handle = (group_name, rank, input.device.index)
    pending = _INPUT_PENDING.get(handle)
    if role == 0 and pending is not None:
        raise ValueError("previous interleaved input has not been consumed")
    try:
        _INPUT_PENDING[handle] = _submit_input_role(
            input,
            role,
            group,
            rank,
            pending,
            valid_kv_len,
        )
    except Exception as exc:
        global _ATTENTION_A2A_POISONED
        _INPUT_PENDING.pop(handle, None)
        _ATTENTION_A2A_POISONED = f"{type(exc).__name__}: {exc}"
        raise


@_fused_a2a_submit_role.register_fake
def _fused_a2a_submit_role_fake(
    input,
    role,
    profile,
    group_name,
    rank,
    valid_kv_len,
):
    return None


_register_ordered_effect(torch.ops.xfuser.fused_a2a_submit_role.default)
# PyTorch 2.9 FX DCE must retain both the original no-return node and AOT's
# token wrapper; otherwise Inductor silently removes the ordered submissions.
if _tier1_support_status()[0]:
    has_side_effect(with_effects)


def _submit_input_role(
    input,
    role,
    group,
    rank,
    pending=None,
    valid_kv_len=None,
):
    """Submit one already-normalized sequence-major role without a compute join."""
    if not use_fused_a2a_interleave():
        raise RuntimeError("per-role input requires quantized sidestream interleave")
    if role == 0:
        in_op = _get_ops(
            group,
            rank,
            tuple(input.shape),
            input.dtype,
            input.device,
            valid_kv_len=valid_kv_len,
        )
        side = _input_side_stream(input.device)
        pending = {
            "op": in_op,
            "side": side,
            "inputs": [],
            "results": [],
            "next_role": 0,
            "valid_kv_len": valid_kv_len,
        }
    if pending is None or pending["next_role"] != role:
        raise ValueError("interleave requires Q, K, V in order")
    if pending["valid_kv_len"] != valid_kv_len:
        raise ValueError("interleaved Q, K, and V must use the same valid_kv_len")
    side = pending["side"]
    # On role 0 this producer is downstream of the preceding block's MHA, so
    # its compute-to-side event also drains the prior packed-buffer consumer
    # before AITER publishes parity reuse.
    producer_done = torch.cuda.Event()
    producer_done.record(torch.cuda.current_stream(input.device))
    side.wait_event(producer_done)
    # Raw-pointer launchers do not inform the caching allocator about side reads.
    input.record_stream(side)
    pending["inputs"].append(input)
    result = pending["op"].submit_role(role, input, stream=side)
    if (
        result is None
        or not torch.is_tensor(getattr(result, "payload", None))
        or not torch.is_tensor(getattr(result, "scale", None))
    ):
        raise RuntimeError("AITER submit_role must return PackedRoleResult(payload, scale) for every packed Q/K/V role")
    pending["results"].append(result)
    pending["next_role"] += 1
    return pending


def fused_a2a_pad_multiple(world_size):
    if _FUSED_A2A_PACKED:
        return world_size * _ATTENTION_A2A_CONFIG.local_sequence_multiple
    return world_size


def _group_ranks(group):
    if hasattr(dist, "get_process_group_ranks"):
        return tuple(dist.get_process_group_ranks(group))
    return tuple(dist.get_global_rank(group, rank) for rank in range(dist.get_world_size(group)))


def _init_mori(group, ranks):
    global _MORI_GROUP_KEY, _MORI_CPU_GROUP

    group_key = (id(group), ranks)
    if _MORI_GROUP_KEY == group_key:
        return
    if _MORI_GROUP_KEY is not None:
        raise RuntimeError("Attention A2A supports one live MoRI Ulysses group per process")

    import mori.shmem as ms

    # Only this Ulysses group's members participate. This is intentionally not the
    # sequence-parallel CPU group, whose membership differs when ring degree > 1.
    # Members enter this lazy initialization together on their first fused call;
    # non-members need not participate in subgroup creation.
    _MORI_CPU_GROUP = dist.new_group(ranks=list(ranks), backend="gloo", use_local_synchronization=True)
    torch._C._distributed_c10d._register_process_group("mori", _MORI_CPU_GROUP)
    # ms.shmem_torch_process_group_init broadcasts the unique id from global rank 0, which
    # the Ulysses groups of the second CFG-parallel half do not hold.
    rank = dist.get_rank(_MORI_CPU_GROUP)
    unique_id = [ms.shmem_get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(unique_id, src=dist.get_global_rank(_MORI_CPU_GROUP, 0), group=_MORI_CPU_GROUP)
    ms.shmem_init_attr(ms.MORI_SHMEM_INIT_WITH_UNIQUEID, rank, dist.get_world_size(_MORI_CPU_GROUP), unique_id[0])
    _MORI_GROUP_KEY = group_key


def _get_ops(
    group,
    rank,
    shape,
    dtype,
    device,
    softmax_scale=None,
    valid_kv_len=None,
):
    from aiter.ops.flydsl.attention_a2a_intranode import (
        AttentionA2AIntraNodeOp,
    )
    from aiter.ops.mha_v4 import AttentionPack

    ranks = _group_ranks(group)
    group_key = (id(group), ranks)
    device_key = (device.type, device.index)
    b, s_local, h_total, d = shape
    if softmax_scale is None:
        softmax_scale = d**-0.5
    v_pack = AttentionPack.V_FOR_FP6_P if _FUSED_A2A_V_PACK == "fp6_p" else AttentionPack.DEFAULT
    key = (
        group_key,
        rank,
        device_key,
        dtype,
        b,
        s_local,
        h_total,
        d,
        softmax_scale,
        _FUSED_A2A_CODECS,
        v_pack,
        _TRANSPORT_HADAMARD,
        _ATTENTION_A2A_CONFIG.block_num,
        valid_kv_len,
    )
    op = _OP_CACHE.get(key)
    if op is None:
        if len(_OP_CACHE) >= _MAX_OP_CACHE_ENTRIES:
            raise RuntimeError(
                "Attention A2A symmetric-buffer cache limit reached; "
                "shutdown and reinitialize before using another shape/profile"
            )
        _init_mori(group, ranks)
        op = AttentionA2AIntraNodeOp(
            rank=rank,
            world_size=len(ranks),
            shape=shape,
            block_num=_ATTENTION_A2A_CONFIG.block_num,
            quant=(_FUSED_A2A_CODECS[0], _FUSED_A2A_CODECS[2]),
            return_packed=True,
            v_pack=v_pack,
            softmax_scale=softmax_scale,
            hadamard=_TRANSPORT_HADAMARD,
            valid_kv_len=valid_kv_len,
            group=_MORI_CPU_GROUP,
        )
        _OP_CACHE[key] = op
    return op


def _collect_packed_role_results(results):
    """Collect public per-role AITER results in Q/K/V order."""
    if len(results) != 3:
        raise ValueError(f"expected packed results for Q, K, and V; got {len(results)}")
    return (
        tuple(result.payload for result in results),
        tuple(result.scale for result in results),
    )


def _fused_a2a_input_runtime(
    query,
    key,
    value,
    group,
    rank,
    norm_q=None,
    norm_k=None,
    cos=None,
    sin=None,
    softmax_scale=None,
    pending=None,
    valid_kv_len=None,
):
    """Run the fused in-hop from USP head-major views."""
    sequence_major = tuple(tensor.transpose(1, 2) for tensor in (query, key, value))
    if not all(tensor.is_contiguous() for tensor in sequence_major):
        raise ValueError("fused A2A requires Q/K/V backed by contiguous [B,S_local,H,D] tensors")

    q, k, v = sequence_major
    in_op = _get_ops(
        group,
        rank,
        tuple(q.shape),
        q.dtype,
        q.device,
        softmax_scale,
        valid_kv_len,
    )
    side_stream = _input_side_stream(q.device)
    if pending is not None:
        if pending != (group.group_name, rank, q.device.index, 3):
            raise ValueError("interleaved input handle must finish this group's Q/K/V trio")
        pending = _INPUT_PENDING.pop(pending[:3])
        if pending["op"] is not in_op or pending["next_role"] != 3:
            raise ValueError("interleaved input must finish the same op's Q/K/V trio")
        transport_done = torch.cuda.Event()
        transport_done.record(pending["side"])
        torch.cuda.current_stream(q.device).wait_event(transport_done)
        outputs = _collect_packed_role_results(pending["results"])
    elif side_stream is None:
        results = tuple(in_op.submit_role(role, tensor) for role, tensor in enumerate((q, k, v)))
        outputs = _collect_packed_role_results(results)
    else:
        compute_stream = torch.cuda.current_stream(q.device)
        producer_done = torch.cuda.Event()
        # Q/K/V are downstream of the preceding block's packed MHA. Waiting
        # for their producer therefore also drains any earlier consumer before
        # AITER's stream-ordered parity-reuse barrier publishes readiness.
        # This avoids a separate event and ordered custom op after every MHA.
        producer_done.record(compute_stream)
        side_stream.wait_event(producer_done)
        for tensor in (q, k, v):
            tensor.record_stream(side_stream)
        results = tuple(in_op.submit_role(role, tensor, stream=side_stream) for role, tensor in enumerate((q, k, v)))
        outputs = _collect_packed_role_results(results)
        transport_done = torch.cuda.Event()
        transport_done.record(side_stream)
        compute_stream.wait_event(transport_done)
    b, s_local, h_total, d = q.shape
    world_size = dist.get_world_size(group)
    if _FUSED_A2A_PACKED:
        outputs, scales = outputs
        output_shape = (b, world_size * s_local, h_total // world_size, d)
        return packed_output_views(
            outputs,
            scales,
            output_shape,
            codecs=_FUSED_A2A_CODECS,
            valid_kv_len=valid_kv_len,
        )
    output_shape = (b, h_total // world_size, world_size * s_local, d)
    return tuple(output.view(output_shape) for output in outputs)


def _owned_transport_tensor(tensor):
    # Custom-op results must own storage: cached symmetric buffers alias across
    # epochs, and tiled packed K/V consumers also read their backing padding.
    size = tensor.untyped_storage().nbytes() // tensor.element_size()
    storage = tensor.as_strided((size,), (1,), 0).clone()
    return storage.as_strided(tensor.shape, tensor.stride(), tensor.storage_offset())


def fused_a2a_input(
    query,
    key,
    value,
    group,
    rank,
    norm_q=None,
    norm_k=None,
    cos=None,
    sin=None,
    softmax_scale=None,
    pending=None,
    valid_kv_len=None,
):
    world_size = dist.get_world_size(group)
    valid_kv_len = _select_direct_valid_kv_len(
        _ATTENTION_A2A_CONFIG,
        valid_kv_len,
        query.shape[2],
        world_size,
    )
    if _FUSED_A2A_COLLECTIVE and pending is not None:
        if len(pending) != 6:
            raise ValueError("Tier-2 input requires all three role outputs")
        # Inductor keeps a collective's input alive only until that output's
        # wait, so every payload and scale needs its own wait before MHA.
        outputs = _wait_tier2_outputs(pending)
        b, h, s, d = query.shape
        output_shape = (
            b,
            s * dist.get_world_size(group),
            h // dist.get_world_size(group),
            d,
        )
        return packed_output_views(
            (outputs[0], outputs[2], outputs[4]),
            (outputs[1], outputs[3], outputs[5]),
            output_shape,
            codecs=_ATTENTION_A2A_CONFIG.codecs,
            valid_kv_len=valid_kv_len,
        )
    if pending is not None and pending != (group.group_name, rank, query.device.index, 3):
        raise ValueError("interleaved input handle must finish this group's Q/K/V trio")
    outputs = _fused_a2a_wait(
        query,
        key,
        value,
        _ATTENTION_A2A_CONFIG.profile,
        group.group_name,
        rank,
        world_size,
        norm_q,
        norm_k,
        cos,
        sin,
        softmax_scale,
        valid_kv_len,
        pending is not None,
    )
    if _FUSED_A2A_PACKED:
        return tuple(outputs[:3]), tuple(outputs[3:])
    return tuple(outputs)


@torch.library.custom_op(
    "xfuser::fused_a2a_wait",
    mutates_args=(),
    **_CUSTOM_OP_OPTIONS,
)
def _fused_a2a_wait(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    profile: str,
    group_name: str,
    rank: int,
    world_size: int,
    norm_q: torch.Tensor | None,
    norm_k: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    softmax_scale: float | None,
    valid_kv_len: int | None,
    interleaved: bool,
) -> list[torch.Tensor]:
    _require_active_profile(profile)
    group = dist.distributed_c10d._resolve_process_group(group_name)
    pending = (group_name, rank, query.device.index, 3) if interleaved else None
    outputs = _fused_a2a_input_runtime(
        query,
        key,
        value,
        group,
        rank,
        norm_q,
        norm_k,
        cos,
        sin,
        softmax_scale,
        pending,
        valid_kv_len,
    )
    if _FUSED_A2A_PACKED:
        outputs = (*outputs[0], *outputs[1])
    return [_owned_transport_tensor(tensor) for tensor in outputs]


@_fused_a2a_wait.register_fake
def _fused_a2a_wait_fake(
    query,
    key,
    value,
    profile,
    group_name,
    rank,
    world_size,
    norm_q,
    norm_k,
    cos,
    sin,
    softmax_scale,
    valid_kv_len,
    interleaved,
):
    del key, value, group_name, rank, norm_q, norm_k, cos, sin
    del softmax_scale, interleaved
    config = AttentionA2AConfig(profile=profile)
    b, h, s, d = query.shape
    if not config.enabled:
        return [query.new_empty((b, h // world_size, s * world_size, d)) for _ in range(3)]
    direct_valid_kv_len = _select_direct_valid_kv_len(
        config,
        valid_kv_len,
        s,
        world_size,
    )
    raw_payloads, raw_scales = fake_packed_raw_outputs(
        query,
        profile,
        world_size,
        direct_valid_kv_len,
    )
    shape = (b, s * world_size, h // world_size, d)
    payloads, scales = packed_output_views(
        raw_payloads,
        raw_scales,
        shape,
        codecs=config.codecs,
        valid_kv_len=direct_valid_kv_len,
    )
    return [*payloads, *scales]


_register_ordered_effect(torch.ops.xfuser.fused_a2a_wait.default)


def _get_output_op(group, rank, shape, device, codec):
    from aiter.ops.flydsl.attention_output_a2a_intranode import (
        AttentionOutputA2AIntraNodeOp,
    )

    ranks = _group_ranks(group)
    key = ((id(group), ranks), rank, (device.type, device.index), shape, codec)
    op = _OUTPUT_OP_CACHE.get(key)
    if op is None:
        if len(_OUTPUT_OP_CACHE) >= _MAX_OP_CACHE_ENTRIES:
            raise RuntimeError(
                "Attention A2A output symmetric-buffer cache limit reached; "
                "shutdown and reinitialize before using another shape/codec"
            )
        _init_mori(group, ranks)
        op = AttentionOutputA2AIntraNodeOp(
            rank=rank,
            world_size=len(ranks),
            shape=shape,
            group=_MORI_CPU_GROUP,
            codec=codec,
        )
        _OUTPUT_OP_CACHE[key] = op
    return op


def _e4m3_destination_scales(output, world_size, group):
    """Descales of every destination's full attention output, as TorchAO's per-tensor quantization computes them.

    AITER writes the device's native E4M3, which TorchAO also quantizes to: E4M3FNUZ on gfx942.
    A projection with per-row scales applies its destination's descale to every row.
    """
    b, s, h_local, d = output.shape
    amax = output.view(b, world_size, s // world_size, h_local, d).abs().amax(dim=(0, 2, 3, 4))
    dist.all_reduce(amax, op=dist.ReduceOp.MAX, group=group)
    float8_dtype = torch.float8_e4m3fnuz if "gfx942" in device_arch() else torch.float8_e4m3fn
    return e4m3_external_scale_from_amax(amax, float8_dtype)


def fused_a2a_output(output, group, rank, codec):
    """Quantize the BSHD MHA output for ``codec`` and return this rank's sequence shard.

    Returns the payload and scale in the activation layout of the output projection
    GEMM that consumes ``codec``.
    """
    return torch.ops.xfuser.fused_a2a_output.default(
        output,
        codec,
        rank,
        dist.get_world_size(group),
        group.group_name,
    )


@torch.library.custom_op(
    "xfuser::fused_a2a_output",
    mutates_args=(),
    **_CUSTOM_OP_OPTIONS,
)
def _fused_a2a_output(
    output: torch.Tensor,
    codec: str,
    rank: int,
    world_size: int,
    group_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if codec not in OUTPUT_CODECS:
        raise ValueError(f"unsupported Attention A2A output codec {codec!r}")
    group = dist.distributed_c10d._resolve_process_group(group_name)
    if dist.get_world_size(group) != world_size:
        raise ValueError("Attention A2A output world size changed after tracing")
    destination_scales = None
    if codec == E4M3_EXTERNAL_SCALE:
        destination_scales = _e4m3_destination_scales(output, world_size, group)
    op = _get_output_op(group, rank, tuple(output.shape), output.device, codec)
    result = op(output, destination_scales=destination_scales)
    if destination_scales is not None:
        # This rank's descale is a view at offset ``rank``; Inductor requires 16-byte aligned op outputs.
        return result.payload, result.scale.clone()
    return result.payload, result.scale


@_fused_a2a_output.register_fake
def _fused_a2a_output_fake(output, codec, rank, world_size, group_name):
    del rank, group_name
    if codec not in OUTPUT_CODECS:
        raise ValueError(f"unsupported Attention A2A output codec {codec!r}")
    b, s, h_local, d = output.shape
    rows, features = b * s // world_size, h_local * world_size * d
    if codec == E4M3_EXTERNAL_SCALE:
        return (
            output.new_empty((b, s // world_size, h_local * world_size, d), dtype=torch.uint8),
            output.new_empty((1, 1), dtype=torch.float32),
        )
    if codec == MXFP4:
        # A4W4 scales use 256-row and 8-column tiles.
        return (
            output.new_empty((rows, features // 2), dtype=torch.uint8),
            output.new_empty(((rows + 255) // 256 * 256, (features // 32 + 7) // 8 * 8), dtype=torch.uint8),
        )
    from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

    payload_size, scale_size = mxfp6_gemm_pack_size(rows, features)
    return (
        output.new_empty((payload_size,), dtype=torch.uint8),
        output.new_empty((scale_size,), dtype=torch.uint8),
    )


_register_ordered_effect(torch.ops.xfuser.fused_a2a_output.default)


# Cached outputs are persistent symmetric buffers. A same-key launch is safe only
# after the prior attention consumer has finished reading them on its stream.
