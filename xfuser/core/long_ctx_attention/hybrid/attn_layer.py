import torch
from torch import Tensor

import torch.distributed

import xfuser.envs as envs

if torch.cuda.is_available() or envs._is_npu():
    try:
        from yunchang import LongContextAttention
        from yunchang.kernels import AttnType
    except ImportError as error:
        raise ImportError(
            "xFuserLongContextAttention needs yunchang 0.6.0 or later. Install it with: pip install 'xfuser[yunchang]'"
        ) from error

    from yunchang.comm.all_to_all import SeqAllToAll4D
    from yunchang.globals import HAS_SPARSE_SAGE_ATTENTION, PROCESS_GROUP
else:
    LongContextAttention = object
    AttnType = None
    HAS_SPARSE_SAGE_ATTENTION = False


from xfuser.logger import init_logger

from xfuser.core.distributed import (
    get_ring_parallel_group,
    get_ring_parallel_world_size,
    get_ulysses_parallel_group,
)

logger = init_logger(__name__)
env_info = envs.PACKAGES_CHECKER.get_packages_info()


def _resolve_attn_type(attn_type):
    """Pick the default kernel for this machine, or fail early if a requested FlashAttention is missing."""
    if attn_type is None:
        if envs._is_npu():
            return AttnType.NPU
        if env_info["has_flash_attn"]:
            return AttnType.FA
        logger.warning("flash-attn is not available; xFuserLongContextAttention uses AttnType.TORCH_FLASH.")
        return AttnType.TORCH_FLASH
    required = {AttnType.FA: ("has_flash_attn", "flash-attn"), AttnType.FA3: ("has_flash_attn_3", "FlashAttention-3")}
    if attn_type in required and not env_info[required[attn_type][0]]:
        raise ImportError(
            f"xFuserLongContextAttention was asked for {attn_type}, but {required[attn_type][1]} is not "
            "available here. Leave attn_type unset to use a kernel that is."
        )
    return attn_type


class xFuserLongContextAttention(LongContextAttention):
    ring_impl_type_supported_kv_cache = ["basic"]

    def __init__(
        self,
        scatter_idx: int = 2,
        gather_idx: int = 1,
        ring_impl_type: str = "basic",
        use_pack_qkv: bool = False,
        use_kv_cache: bool = False,
        use_sync: bool = False,
        attn_type: AttnType = None,
        attn_processor: torch.nn.Module = None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    ) -> None:
        """
        Arguments:
            scatter_idx: int = 2, the scatter dimension index for Ulysses All2All
            gather_idx: int = 1, the gather dimension index for Ulysses All2All
            ring_impl_type: str = "basic", the ring implementation type, currently only support "basic"
            use_pack_qkv: bool = False, whether to use pack qkv in the input
            use_kv_cache: bool = False, whether to use kv cache in the attention layer, which is applied in PipeFusion.
            attn_type: AttnType = None, the attention type supported inside long context attention, including "FA", "FA3", "TORCH_FLASH", "SAGE_FP16", "SAGE_FP8", "NPU". None picks NPU on Ascend, else FA when flash-attn is available, else TORCH_FLASH.
            attn_processor: nn.Module = None, the attention processor can be passed in to replace the attention processor if attn_type is do not support it.
        """

        attn_type = _resolve_attn_type(attn_type)

        # yunchang's LongContextAttention reads its process groups from
        # yunchang's PROCESS_GROUP, and xDiT makes the groups. Thus give the
        # groups of xDiT to yunchang before it reads them.
        PROCESS_GROUP.ULYSSES_PG = get_ulysses_parallel_group()
        PROCESS_GROUP.RING_PG = get_ring_parallel_group()
        super().__init__(
            scatter_idx=scatter_idx,
            gather_idx=gather_idx,
            ring_impl_type=ring_impl_type,
            use_pack_qkv=use_pack_qkv,
            use_sync=use_sync,
            attn_type=attn_type,
        )
        self.use_kv_cache = use_kv_cache
        self.q_descale = q_descale
        self.k_descale = k_descale
        self.v_descale = v_descale
        if use_kv_cache and ring_impl_type not in self.ring_impl_type_supported_kv_cache:
            raise RuntimeError(f"ring_impl_type: {ring_impl_type} do not support SP kv cache.")

        if HAS_SPARSE_SAGE_ATTENTION:
            from spas_sage_attn.autotune import SparseAttentionMeansim

            if (
                isinstance(attn_processor, SparseAttentionMeansim)
                and torch.distributed.get_world_size(self.ring_pg) > 1
            ):
                raise RuntimeError("Sparse Sage attention does not support ring degree > 1.")

        self.attn_processor = attn_processor
        if attn_type == AttnType.NPU:
            from xfuser.core.long_ctx_attention.ring import xdit_ring_npu_flash_attn_func

            self.ring_attn_fn = xdit_ring_npu_flash_attn_func
        else:
            from xfuser.core.long_ctx_attention.ring import xdit_ring_flash_attn_func

            self.ring_attn_fn = xdit_ring_flash_attn_func

    @torch.compiler.disable
    def forward(
        self,
        attn,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        joint_tensor_query=None,
        joint_tensor_key=None,
        joint_tensor_value=None,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
        joint_strategy="none",
    ) -> Tensor:
        """forward

        Arguments:
            attn (Attention): the attention module
            query (Tensor): query input to the layer
            key (Tensor): key input to the layer
            value (Tensor): value input to the layer
            args: other args,
            joint_tensor_query: Tensor = None, a replicated tensor among processes appended to the front or rear of query, depends the joint_strategy
            joint_tensor_key: Tensor = None, a replicated tensor among processes appended to the front or rear of key, depends the joint_strategy
            joint_tensor_value: Tensor = None, a replicated tensor among processes appended to the front or rear of value, depends the joint_strategy,
            *args: the args same as flash_attn_interface
            joint_strategy: str = "none", the joint strategy for joint attention, currently only support "front" and "rear"

        Returns:
            * output (Tensor): context output
        """
        is_joint = False
        if joint_tensor_query is not None and joint_tensor_key is not None and joint_tensor_value is not None:
            supported_joint_strategy = ["front", "rear"]
            if joint_strategy not in supported_joint_strategy:
                raise ValueError(
                    f"joint_strategy: {joint_strategy} not supprted. supported joint strategy: {supported_joint_strategy}"
                )
            elif joint_strategy == "rear":
                query = torch.cat([query, joint_tensor_query], dim=1)
                is_joint = True
            else:
                query = torch.cat([joint_tensor_query, query], dim=1)
                is_joint = True
        elif joint_tensor_query is None and joint_tensor_key is None and joint_tensor_value is None:
            pass
        else:
            raise ValueError(
                "joint_tensor_query, joint_tensor_key, and joint_tensor_value should be None or not None simultaneously."
            )

        if is_joint:
            ulysses_world_size = torch.distributed.get_world_size(self.ulysses_pg)
            ulysses_rank = torch.distributed.get_rank(self.ulysses_pg)
            attn_heads_per_ulysses_rank = joint_tensor_key.shape[-2] // ulysses_world_size
            joint_tensor_key = joint_tensor_key[
                ...,
                attn_heads_per_ulysses_rank * ulysses_rank : attn_heads_per_ulysses_rank * (ulysses_rank + 1),
                :,
            ]
            joint_tensor_value = joint_tensor_value[
                ...,
                attn_heads_per_ulysses_rank * ulysses_rank : attn_heads_per_ulysses_rank * (ulysses_rank + 1),
                :,
            ]

        # 3 X (bs, seq_len/N, head_cnt, head_size) -> 3 X (bs, seq_len, head_cnt/N, head_size)
        # scatter 2, gather 1
        if self.use_pack_qkv:
            # (3*bs, seq_len/N, head_cnt, head_size)
            qkv = torch.cat([query, key, value]).contiguous()
            # (3*bs, seq_len, head_cnt/N, head_size)
            qkv = SeqAllToAll4D.apply(self.ulysses_pg, qkv, self.scatter_idx, self.gather_idx)
            qkv = torch.chunk(qkv, 3, dim=0)
            query_layer, key_layer, value_layer = qkv

        else:
            query_layer = SeqAllToAll4D.apply(self.ulysses_pg, query, self.scatter_idx, self.gather_idx)
            key_layer = SeqAllToAll4D.apply(self.ulysses_pg, key, self.scatter_idx, self.gather_idx)
            value_layer = SeqAllToAll4D.apply(self.ulysses_pg, value, self.scatter_idx, self.gather_idx)

        out = self.ring_attn_fn(
            query_layer,
            key_layer,
            value_layer,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
            group=self.ring_pg,
            attn_type=self.attn_type,
            attn_processor=self.attn_processor,
            attn_layer=attn if self.use_kv_cache else None,
            joint_tensor_key=joint_tensor_key,
            joint_tensor_value=joint_tensor_value,
            joint_strategy=joint_strategy,
            q_descale=self.q_descale,
            k_descale=self.k_descale,
            v_descale=self.v_descale,
        )

        if isinstance(out, tuple):
            context_layer, _, _ = out
        else:
            context_layer = out

        # (bs, seq_len, head_cnt/N, head_size) -> (bs, seq_len/N, head_cnt, head_size)
        # scatter 1, gather 2
        output = SeqAllToAll4D.apply(self.ulysses_pg, context_layer, self.gather_idx, self.scatter_idx)

        # out e.g., [s/p::h]
        return output


class xFuserSanaLinearLongContextAttention(xFuserLongContextAttention):
    def __init__(
        self,
        scatter_idx: int = 2,
        gather_idx: int = 1,
        ring_impl_type: str = "basic",
        use_pack_qkv: bool = False,
        use_kv_cache: bool = False,
        attn_type: AttnType = None,
        attn_processor: torch.nn.Module = None,
    ):
        super().__init__(scatter_idx, gather_idx, ring_impl_type, use_pack_qkv, use_kv_cache, attn_type, attn_processor)
        # TODO need to check the attn_type
        from xfuser.core.long_ctx_attention.ring import xdit_sana_ring_flash_attn_func

        self.ring_attn_fn = xdit_sana_ring_flash_attn_func
        # self.ring_attn_fn = xdit_sana_linear_ring_flash_attn_func
        self.ring_world_size = get_ring_parallel_world_size()

    def forward(
        self,
        attn,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        attn_mask: Tensor = None,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=False,
    ) -> Tensor:
        """forward

        Arguments:
            attn (Attention): the attention module
            query (Tensor): query input to the layer
            key (Tensor): key input to the layer
            value (Tensor): value input to the layer
            args: other args,
            joint_tensor_query: Tensor = None, a replicated tensor among processes appended to the front or rear of query, depends the joint_strategy
            joint_tensor_key: Tensor = None, a replicated tensor among processes appended to the front or rear of key, depends the joint_strategy
            joint_tensor_value: Tensor = None, a replicated tensor among processes appended to the front or rear of value, depends the joint_strategy,
            *args: the args same as flash_attn_interface
            joint_strategy: str = "none", the joint strategy for joint attention, currently only support "front" and "rear"

        Returns:
            * output (Tensor): context output
        """
        # (bs, seq_len/N, head_cnt, head_size)

        # 3 X (bs, seq_len/N, head_cnt, head_size) -> 3 X (bs, seq_len, head_cnt/N, head_size)
        # scatter 2, gather 1
        if self.use_pack_qkv:
            # (3*bs, seq_len/N, head_cnt, head_size)
            qkv = torch.cat([query, key, value]).contiguous()
            # (3*bs, seq_len, head_cnt/N, head_size)
            qkv = SeqAllToAll4D.apply(self.ulysses_pg, qkv, self.scatter_idx, self.gather_idx)
            qkv = torch.chunk(qkv, 3, dim=0)
            query_layer, key_layer, value_layer = qkv

        else:
            query_layer = SeqAllToAll4D.apply(self.ulysses_pg, query, self.scatter_idx, self.gather_idx)
            key_layer = SeqAllToAll4D.apply(self.ulysses_pg, key, self.scatter_idx, self.gather_idx)
            value_layer = SeqAllToAll4D.apply(self.ulysses_pg, value, self.scatter_idx, self.gather_idx)

        out = self.ring_attn_fn(
            query_layer,
            key_layer,
            value_layer,
            group=self.ring_pg,
            attn_layer=attn if self.use_kv_cache else None,
        )
        out = out.transpose(1, 2)

        if isinstance(out, tuple):
            context_layer, _, _ = out
        else:
            context_layer = out

        # scatter 1, gather 2
        output: Tensor = SeqAllToAll4D.apply(self.ulysses_pg, context_layer, self.gather_idx, self.scatter_idx)

        output = output.flatten(2, 3)

        return output
