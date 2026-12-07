"""Load the upstream MAGI-2 Preview pipeline with xDiT attention."""

import os
from functools import partial
from pathlib import Path

import torch
from inference.common.magi2_config import load_config
from inference.infra.distributed import initialize_expert_parallel, initialize_model_parallel, psm
from inference.model import magi2_preview
from inference.pipeline import entry
from inference.pipeline.pipeline import Magi2Pipeline
from magi_compiler import magi_register_custom_op

from xfuser.core.distributed import get_ring_parallel_world_size
from xfuser.model_executor.layers.magi2_cudnn import segmented_cudnn_r1
from xfuser.model_executor.layers.magi2_attention import packed_attention_with_sinks


def _output_meta(q, *args, **kwargs):
    return torch.empty_like(q, dtype=torch.bfloat16).squeeze(0)


@magi_register_custom_op(
    "xfuser::magi2_preview_attention", infer_output_meta_fn=_output_meta, is_subgraph_boundary=True
)
def _attention_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offsets: torch.Tensor, sinks: torch.Tensor, use_cudnn: bool
) -> torch.Tensor:
    if use_cudnn and get_ring_parallel_world_size() == 1:
        return segmented_cudnn_r1(q, k, v, offsets, sinks)
    q, k, v = (t.transpose(1, 2).to(torch.bfloat16) for t in (q, k, v))
    return (
        packed_attention_with_sinks(q, k, v, offsets, sinks, use_cudnn=use_cudnn)
        .transpose(1, 2)
        .squeeze(0)
        .contiguous()
    )


def _preview_attention(q, k, v, varlen_handler, cp_split_sizes, attn_softcap, attn_sinks, *, use_cudnn=False):
    # Q and K share the same cumulative lengths for packed self-attention.
    return _attention_op(q, k, v, varlen_handler.cu_seqlens_q, attn_sinks, use_cudnn)


def load_preview_pipeline(world_size, attention_backend="SDPA_FLASH", *, resolution="540p"):
    if not hasattr(magi2_preview.Attention, "attention_fn"):
        raise RuntimeError("The MAGI-2 Preview checkout must provide Attention.attention_fn for per-model attention")
    config_path = Path(entry.__file__).resolve().parents[2] / entry.RESOLUTION_PRESETS[resolution]["config"]
    config = load_config(str(config_path))
    if config.arch_config.attn_softcap > 0:
        raise ValueError("MAGI-2 Preview USP requires the released checkpoint's uncapped attention logits")
    if 48 % world_size:
        raise ValueError("The MAGI-2 packed sequence alignment (48) must divide evenly across sequence-parallel ranks")
    config.engine_config.cp_size = config.engine_config.ep_size = world_size
    if not psm.is_initialized():
        initialize_model_parallel(cp_size=world_size)
    elif psm.get_world_size("cp") != world_size:
        raise ValueError("An existing MAGI-2 context-parallel group uses a different world size")
    if psm.get_parallel_group("ep") is None:
        initialize_expert_parallel(world_size)
    elif psm.get_world_size("ep") != world_size:
        raise ValueError("An existing MAGI-2 expert-parallel group uses a different world size")
    use_cudnn = attention_backend.upper() == "CUDNN"
    if use_cudnn and (not torch.backends.cudnn.is_available() or not torch.backends.cudnn.enabled):
        raise RuntimeError("MAGI-2 CUDNN attention requires an enabled cuDNN runtime")
    moe_backend = os.environ.get("MAGI2_MOE_BACKEND", "triton").lower()
    if moe_backend not in {"triton", "flashinfer"}:
        raise ValueError("MAGI2_MOE_BACKEND must be triton or flashinfer")
    pipeline = Magi2Pipeline(config)
    for layer in pipeline.model.modules():
        if isinstance(layer, magi2_preview.Attention):
            layer.attention_fn = partial(_preview_attention, use_cudnn=use_cudnn)
    if moe_backend == "flashinfer":
        from xfuser.model_executor.layers.magi2_moe import install_flashinfer_moe

        install_flashinfer_moe(pipeline)
    if config.evaluation_config.use_magi2_refiner:
        from xfuser.model_executor.models.customized.magi2.refiner import install_refiner_attention

        engine = pipeline.evaluator.inference_engine
        install_refiner_attention(engine.magi2_refiner)
        # Preview and Refiner have different latent time lengths. The upstream
        # compiled decoder specializes that dimension to the first call.
        if hasattr(engine, "turbo_vae"):
            engine.turbo_vae.decode = engine.turbo_vae._sliding_window_decode
    return pipeline
