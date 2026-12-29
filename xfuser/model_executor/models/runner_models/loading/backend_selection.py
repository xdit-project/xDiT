"""Which quantization implementation a run uses, and whether FSDP placement permits it.

Selection is a question about the run, not about being a diffusion model, so it lives here rather
than on the runner base. ``ModelLoader`` owns the one cached selection for the run.

Two questions, and they are not independent. Which adapter owns a format is decided by the load
contract; whether that adapter is *allowed* is decided by where FSDP will put its tensors, because
some storage forms cannot be sharded. A TorchAO Float8Tensor inside an FSDP2 block needs patches the
environment may not have, so the placement predicates below run before allocation and fail there
rather than at the first all-gather.

Adapters are cached: selecting one probes the environment, and every consumer must get the same
answer. The cache lives on the instance, which is itself cached on the model, so it lasts as long as
the run and no longer.
"""

import functools
from types import SimpleNamespace

from .format_backends import module_path_is_covered, module_paths_overlap


class QuantizationBackends:
    """The adapters this run quantizes through, and the placement rules that gate them.

    Holds the ``xFuserModel`` to read its load contract, settings, and config. Keeps no state beyond
    the adapter caches, so it stays correct across the settings edits some runners make while
    loading.
    """

    def __init__(self, loader) -> None:
        self.loader = loader
        self.model = loader.model

    def preflight(self) -> None:
        """Resolve and validate only the adapters required by this run."""
        _ = self.fp8
        _ = self.format
        if self.model.config.use_fp8_text_encoder and self.model.settings.fp8_text_encoder_module_list:
            _ = self.text_encoder_fp8
        if self._uses_mxfp6_contract():
            _ = self.fp6
        if self._uses_a6w4_contract():
            _ = self.mixed_mxfp
        if self.uses_blockwise_fp8():
            _ = self.blockwise_fp8

    def _format_value(self) -> str | None:
        contract = getattr(getattr(self, "loader", None), "load_contract", None)
        return None if contract is None else contract.requested_format.value

    def _uses_mxfp6_contract(self) -> bool:
        return self._format_value() in {"fp6", "fp4_fp6"}

    def _uses_a6w4_contract(self) -> bool:
        return self._format_value() in {"a6w4", "fp4_a6w4"}

    @functools.cached_property
    def fp8(self):
        """The selected FP8 implementation, validated before allocation."""
        contract = self.loader.load_contract
        if contract is None or contract.requested_format.value != "fp8":
            return None
        from .fp8_backends import (
            probe_fp8_backend_capabilities,
            select_fp8_backend,
        )

        return select_fp8_backend(
            contract,
            capabilities=probe_fp8_backend_capabilities(),
            row_scales=self._fp8_row_scales(),
        )

    def _fp8_row_scales(self) -> bool:
        """Per-row TorchAO FP8 scales where they are faster, but not under FSDP2, whose Float8Tensor patches
        handle only one scale per tensor."""
        from xfuser.core.utils.runner_utils import prefers_fp8_row_scales

        return prefers_fp8_row_scales() and not self.places_torchao_tensor_subclass_under_fsdp2(
            None, assume_torchao_fp8=True
        )

    def aiter_fp8_per_token(self) -> bool:
        """AITER's per-token FP8 GEMM where it is faster than TorchAO's FP8: on gfx950, unless
        --use_torch_compile compiles the transformer without CUDA graphs. There each per-token call
        takes more host time than TorchAO's compiled linear, which costs where the host bounds the step.
        A graph replay issues no per-call host work, and eager the per-token linear is the faster: on
        8 MI355X, eager FLUX.3 took 40 % less time per image with it. TorchAO also stays under
        --attention_a2a_output mori, whose output hop sends an activation only TorchAO's per-tensor FP8
        linear consumes, and for FP8 weights under FSDP2, where the per-token linear has not been run."""
        from xfuser.core.utils.runner_utils import aiter_fp8_per_token_reason

        model = self.model
        compiles_without_graphs = model.config.use_torch_compile and not model._transformer_records_cudagraphs()
        if model.config.attention_a2a_output != "none" or compiles_without_graphs:
            return False
        if aiter_fp8_per_token_reason() is not None:
            return False
        return not self.places_torchao_tensor_subclass_under_fsdp2(None, assume_torchao_fp8=True)

    @functools.cached_property
    def text_encoder_fp8(self):
        """The FP8 implementation of text-encoder targets: TorchAO's where the transformer runs AITER's
        per-token GEMM, unless --gemm_config sets fp8_text_encoder_backend: per_token; otherwise the
        contract's own."""
        from .contracts import QuantizationBackend
        from .fp8_backends import (
            AiterPerTokenFp8BackendAdapter,
            probe_fp8_backend_capabilities,
            select_fp8_backend,
        )

        adapter = self.fp8_adapter_for_contract()
        if (
            not isinstance(adapter, AiterPerTokenFp8BackendAdapter)
            or getattr(self.model.config, "fp8_text_encoder_backend", "auto") == "per_token"
        ):
            return adapter
        return select_fp8_backend(
            SimpleNamespace(
                requested_format=self.loader.load_contract.requested_format,
                selected_backend=QuantizationBackend.TORCHAO,
            ),
            capabilities=probe_fp8_backend_capabilities(),
            row_scales=self._fp8_row_scales(),
        )

    def fp8_adapter_for(self, module_path: str):
        """The FP8 implementation of one pipeline-level target: text_encoder_fp8 for a text encoder's."""
        text_encoder_targets = self.model.settings.fp8_text_encoder_module_list or ()
        if any(module_paths_overlap(module_path, target) for target in text_encoder_targets):
            return self.text_encoder_fp8
        return self.fp8_adapter_for_contract()

    @functools.cached_property
    def format_capabilities(self):
        """Probe format capabilities once, and only include MXFP6 when requested."""

        from .format_backends import probe_format_backend_capabilities

        return probe_format_backend_capabilities(
            require_mxfp6=self._uses_mxfp6_contract(),
            require_a6w4=self._uses_a6w4_contract(),
            require_aiter_int8=self._format_value() == "int8",
        )

    @functools.cached_property
    def format(self):
        """Primary FP4/FP6/INT8 implementation, validated before allocation."""
        contract = self.loader.load_contract
        if contract is None or contract.requested_format.value not in {
            "fp4",
            "fp8_fp4",
            "fp6",
            "fp4_fp6",
            "a6w4",
            "fp4_a6w4",
            "int8",
        }:
            return None
        from .format_backends import (
            select_format_backend,
            validate_format_fsdp_placement,
        )

        capabilities = self.format_capabilities
        adapter = select_format_backend(
            contract,
            capabilities=capabilities,
            hybrid=self.model.config.use_hybrid_gemm_schedule,
        )
        validate_format_fsdp_placement(
            contract,
            adapter,
            capabilities=capabilities,
            required=self.places_format_backend_under_fsdp2(),
        )
        return self._with_monokernel_qkv(adapter)

    def _with_monokernel_qkv(self, adapter):
        """The INT8, MXFP6 and MXFP4 adapters fuse Wan's Q/K/V projections for the pre-attention monokernel;
        the MXFP6 and MXFP4 ones also pack the projections the post-attention monokernel's stack runs."""
        if hasattr(adapter, "fuse_qkv"):
            adapter.fuse_qkv = getattr(self.model.config, "pre_attention_monokernel", False)
        if hasattr(adapter, "post_attention"):
            adapter.post_attention = getattr(self.model.config, "post_attention_monokernel", False)
        return adapter

    @functools.cached_property
    def mixed_mxfp(self):
        if not self._uses_a6w4_contract():
            return None
        if self._format_value() == "a6w4":
            return self.format
        from .format_backends import (
            select_mixed_mxfp_backend,
            validate_format_fsdp_placement,
        )

        adapter = select_mixed_mxfp_backend(
            self.loader.load_contract,
            capabilities=self.format_capabilities,
        )
        validate_format_fsdp_placement(
            self.loader.load_contract,
            adapter,
            capabilities=self.format_capabilities,
            required=self.places_format_backend_under_fsdp2(),
        )
        return adapter

    @functools.cached_property
    def fp6(self):
        """MXFP6 owner for pure mode or the mixed mode's FP8 remainder."""

        contract = self.loader.load_contract
        if contract is None:
            return None
        format_value = contract.requested_format.value
        if format_value == "fp6":
            return self.format
        if format_value != "fp4_fp6":
            return None
        from .format_backends import (
            select_mxfp6_backend,
            validate_format_fsdp_placement,
        )

        adapter = select_mxfp6_backend(
            contract,
            capabilities=self.format_capabilities,
        )
        validate_format_fsdp_placement(
            contract,
            adapter,
            capabilities=self.format_capabilities,
            required=self.places_mxfp6_backend_under_fsdp2(),
        )
        return self._with_monokernel_qkv(adapter)

    @functools.cached_property
    def blockwise_fp8(self):
        """FP8 converter for pure FP8 and FP8-only portions of hybrid loads."""
        contract = self.loader.load_contract
        if contract is None:
            return None
        from .fp8_backends import (
            probe_fp8_backend_capabilities,
            select_blockwise_fp8_backend,
            validate_torchao_fsdp2_patches,
        )

        capabilities = probe_fp8_backend_capabilities()
        adapter = select_blockwise_fp8_backend(contract, capabilities=capabilities, row_scales=self._fp8_row_scales())
        validate_torchao_fsdp2_patches(
            contract,
            capabilities=capabilities,
            required=self.places_torchao_tensor_subclass_under_fsdp2(adapter),
        )
        return adapter

    def fp8_adapter_for_contract(self):
        """The backend that owns FP8 storage for the active contract.

        FP8 storage has two owners depending on the format requested: a pure fp8 run quantizes
        through the fp8 adapter, while an fp4 run quantizes its fp8-only remainder through the
        blockwise one.
        """
        contract = self.loader.load_contract
        if contract is None:
            return None
        format_value = contract.requested_format.value
        if format_value == "fp8":
            return self.fp8
        if format_value in {"fp4", "fp8_fp4"}:
            return self.blockwise_fp8
        return None

    def _fsdp_target_paths(self) -> set:
        """Every pipe-level module path FSDP will wrap, empty when nothing is sharded."""
        if self.model.config.fully_shard_degree <= 1:
            return set()
        return {
            f"{component_name}.{wrap_attr}"
            for component_name, strategy in (self.model.settings.fsdp_strategy or {}).items()
            for wrap_attr in strategy.get("wrap_attrs", ())
        }

    def places_torchao_tensor_subclass_under_fsdp2(
        self,
        fp8_adapter,
        *,
        assume_torchao_fp8: bool = False,
    ) -> bool:
        """Whether configured FSDP2 blocks will contain TorchAO Float8Tensor.

        assume_torchao_fp8 answers the question before an adapter has been selected, which is how
        the selection itself avoids depending on its own result.
        """
        fsdp_target_paths = self._fsdp_target_paths()
        if not fsdp_target_paths:
            return False
        if self._uses_mxfp6_contract() or self._uses_a6w4_contract():
            return False

        settings, config = self.model.settings, self.model.config
        fp4_targets = set(settings.fp4_gemm_module_list or ())
        fp8_only_targets = {
            target
            for target in self.loader.quantization_plan.module_list()
            if not any(module_path_is_covered(target, fp4_target) for fp4_target in fp4_targets)
        }
        is_torchao = assume_torchao_fp8 or (fp8_adapter is not None and fp8_adapter.backend.value == "torchao")
        if is_torchao and any(
            module_paths_overlap(target, fsdp_path) for target in fp8_only_targets for fsdp_path in fsdp_target_paths
        ):
            return True

        # An fp4 run still emits fp8 tensors wherever a precision override or the hybrid schedule
        # holds a layer back from fp4, so fp4 targets count too once any of those is in play.
        fp4_can_emit_fp8 = bool(
            settings.fp8_precision_overrides
            or settings.fp8_precision_override_suffixes
            or config.use_hybrid_gemm_schedule
        )
        return bool(
            config.use_fp4_gemms
            and fp4_can_emit_fp8
            and any(
                module_paths_overlap(target, fsdp_path) for target in fp4_targets for fsdp_path in fsdp_target_paths
            )
        )

    def places_format_backend_under_fsdp2(self) -> bool:
        fsdp_target_paths = self._fsdp_target_paths()
        if not fsdp_target_paths:
            return False
        targets = set(self._format_entries())
        return any(module_paths_overlap(target, fsdp_path) for target in targets for fsdp_path in fsdp_target_paths)

    def places_mxfp6_backend_under_fsdp2(self) -> bool:
        """Whether pure/mixed MXFP6 creates packed parameters inside FSDP2."""

        fsdp_target_paths = self._fsdp_target_paths()
        if not fsdp_target_paths or not self._uses_mxfp6_contract():
            return False
        settings = self.model.settings
        if self._format_value() == "fp6":
            fp6_targets = set(self.loader.quantization_plan.module_list("fp6"))
        else:
            fp4_targets = set(settings.fp4_gemm_module_list or ())
            fp6_targets = {
                target
                for target in self.loader.quantization_plan.module_list()
                if not any(module_path_is_covered(target, fp4_target) for fp4_target in fp4_targets)
            }
            if settings.fp8_precision_overrides or settings.fp8_precision_override_suffixes:
                fp6_targets.update(fp4_targets)
        return any(module_paths_overlap(target, fsdp_path) for target in fp6_targets for fsdp_path in fsdp_target_paths)

    def requires_blockwise_fp8(self) -> bool:
        """Whether FP4 mode declares whole components owned only by FP8."""
        if self._uses_mxfp6_contract() or self._uses_a6w4_contract():
            return False
        if not self.model.config.use_fp4_gemms:
            return False
        fp4_targets = set(self.model.settings.fp4_gemm_module_list or ())
        return any(
            not any(module_path_is_covered(target, fp4_target) for fp4_target in fp4_targets)
            for target in self.loader.quantization_plan.module_list()
        )

    def uses_blockwise_fp8(self) -> bool:
        contract = self.loader.load_contract
        if contract is None or self._uses_mxfp6_contract() or self._uses_a6w4_contract():
            return False
        if self.requires_blockwise_fp8():
            return True
        if self.places_torchao_tensor_subclass_under_fsdp2(None):
            return True
        if contract.requested_format.value == "fp8" and (
            self.places_torchao_tensor_subclass_under_fsdp2(None, assume_torchao_fp8=True)
        ):
            return True
        return contract.materialization_mode.value != "eager" and contract.requested_format.value == "fp8"

    def _format_entries(self):
        """This run's primary-format targets."""
        format_value = self.loader.load_contract.requested_format.value
        if format_value in {"fp4", "fp8_fp4", "fp4_fp6", "fp4_a6w4"}:
            return self.loader.quantization_plan.module_list("fp4")
        if format_value == "fp6":
            return self.loader.quantization_plan.module_list("fp6")
        if format_value == "a6w4":
            return self.loader.quantization_plan.module_list(format_value)
        if format_value == "int8":
            return self.loader.quantization_plan.module_list("int8")
        return ()

    def format_entries(self):
        """Public stable view used by eager placement."""

        return tuple(self._format_entries())

    def format_targets_for(self, component_name: str) -> tuple:
        """Primary-format targets under one component, with its prefix stripped."""
        prefix = f"{component_name}."
        return tuple(
            "" if entry == component_name else entry[len(prefix) :]
            for entry in self._format_entries()
            if entry == component_name or entry.startswith(prefix)
        )

    def transformer_adapter(self, component_name: str):
        """The adapter and component-relative targets owning one transformer.

        Format targets win over fp8 ones: a component listed for fp4 or int8 is quantized by the
        format backend, and its fp8 entries describe the remainder that backend leaves behind.
        """
        format_targets = self.format_targets_for(component_name)
        if format_targets:
            return self.format, format_targets
        fp8_targets = tuple(self.loader.quantization_plan.targets_for(component_name))
        if not fp8_targets:
            return None, ()
        if self._format_value() == "fp4_fp6":
            return self.fp6, fp8_targets
        if self._format_value() == "fp4_a6w4":
            return self.mixed_mxfp, fp8_targets
        return self.fp8_adapter_for_contract(), fp8_targets
