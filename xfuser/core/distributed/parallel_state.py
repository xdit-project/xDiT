# Copyright 2024 xDiT team.
# Adapted from
# https://github.com/vllm-project/vllm/blob/main/vllm/distributed/parallel_state.py
# Copyright 2023 The vLLM team.
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
import contextlib
import socket
import sys
from typing import List, Optional, Tuple

import torch
import torch.distributed
from torch.cuda import set_device
import xfuser.envs as envs
from xfuser.logger import init_logger
from .group_coordinator import (
    GroupCoordinator,
    PipelineGroupCoordinator,
    SequenceParallelGroupCoordinator,
)

try:
    from torch_musa.core.device import set_device
except ModuleNotFoundError:
    pass

try:
    from torch.npu import set_device
except ModuleNotFoundError:
    pass

from .utils import RankGenerator

logger = init_logger(__name__)


_WORLD: Optional[GroupCoordinator] = None
_TP: Optional[GroupCoordinator] = None
_SP: Optional[SequenceParallelGroupCoordinator] = None
_PP: Optional[PipelineGroupCoordinator] = None
_SHARED_SP: Optional[SequenceParallelGroupCoordinator] = None
_CFG: Optional[GroupCoordinator] = None
_DP: Optional[GroupCoordinator] = None
_FS: Optional[GroupCoordinator] = None
_DIT: Optional[GroupCoordinator] = None
_VAE: Optional[GroupCoordinator] = None
_MODEL_REPLICA: Optional[GroupCoordinator] = None


def get_model_replica_group() -> GroupCoordinator:
    """Return a group of ranks constituting current DP replica, i.e.
    the ranks with varying "tp-sp-pp-cfg" grid coordinates"""
    assert _MODEL_REPLICA is not None
    return _MODEL_REPLICA


# * QUERY
def get_world_group() -> GroupCoordinator:
    assert _WORLD is not None, "world group is not initialized"
    return _WORLD


# TP
def get_tp_group() -> GroupCoordinator:
    assert _TP is not None, "tensor model parallel group is not initialized"
    return _TP


def get_tensor_model_parallel_world_size():
    """Return world size for the tensor model parallel group."""
    return get_tp_group().world_size


def get_tensor_model_parallel_rank():
    """Return my rank for the tensor model parallel group."""
    return get_tp_group().rank_in_group


# SP
def get_sp_group() -> SequenceParallelGroupCoordinator:
    assert _SP is not None, "pipeline model parallel group is not initialized"
    return _SP


def get_sequence_parallel_world_size():
    """Return world size for the sequence parallel group."""
    return get_sp_group().world_size


def get_sequence_parallel_rank():
    """Return my rank for the sequence parallel group."""
    return get_sp_group().rank_in_group


def get_ulysses_parallel_world_size():
    return get_sp_group().ulysses_world_size


def get_ulysses_parallel_rank():
    return get_sp_group().ulysses_rank


def get_ring_parallel_world_size():
    return get_sp_group().ring_world_size


def get_ring_parallel_rank():
    return get_sp_group().ring_rank


def get_ulysses_parallel_group():
    """Return the Ulysses process group of this rank."""
    return get_sp_group().ulysses_group


def get_ring_parallel_group():
    """Return the ring process group of this rank."""
    return get_sp_group().ring_group


def is_attention2d_enabled() -> bool:
    return _SP is not None and getattr(_SP, "attention2d_row_group", None) is not None


def get_attention2d_row_group():
    """Ranks that share queries and reduce their disjoint KV contributions."""
    if not is_attention2d_enabled():
        raise RuntimeError("Attention2D process groups are not initialized")
    return get_sp_group().attention2d_row_group


def get_attention2d_col_group():
    """Ranks that all-gather KV shards at a fixed grid column."""
    if not is_attention2d_enabled():
        raise RuntimeError("Attention2D process groups are not initialized")
    return get_sp_group().attention2d_col_group


def split_attention2d_parallel_ranks(sp_group_ranks, ulysses_degree, row_degree, col_degree):
    """Split SP ranks with a row-major [row, column, Ulysses] layout."""
    if min(ulysses_degree, row_degree, col_degree) < 1:
        raise ValueError("Attention2D and Ulysses degrees must be greater than or equal to 1")
    size = ulysses_degree * row_degree * col_degree
    ulysses_groups, row_groups, col_groups = [], [], []
    for ranks in sp_group_ranks:
        if len(ranks) != size:
            raise ValueError(f"Sequence-parallel group must contain {size} ranks for this Attention2D mesh")
        ulysses_groups.extend(ranks[start : start + ulysses_degree] for start in range(0, size, ulysses_degree))
        row_groups.extend(
            [ranks[(row * col_degree + col) * ulysses_degree + u] for col in range(col_degree)]
            for row in range(row_degree)
            for u in range(ulysses_degree)
        )
        col_groups.extend(
            [ranks[(row * col_degree + col) * ulysses_degree + u] for row in range(row_degree)]
            for col in range(col_degree)
            for u in range(ulysses_degree)
        )
    return ulysses_groups, row_groups, col_groups


def _new_attention2d_subgroups(sp_group_ranks, ulysses_degree, row_degree, col_degree, backend):
    ulysses_ranks, row_ranks, col_ranks = split_attention2d_parallel_ranks(
        sp_group_ranks, ulysses_degree, row_degree, col_degree
    )
    # Ring remains disabled. Each rank still needs its one-member Ring group
    # for existing callers of get_ring_parallel_world_size and rank.
    ring_ranks = [[rank] for ranks in sp_group_ranks for rank in ranks]
    rank = torch.distributed.get_rank()
    own_groups = []
    for rank_lists in (ulysses_ranks, ring_ranks, row_ranks, col_ranks):
        own = None
        for ranks in rank_lists:
            group = torch.distributed.new_group(ranks, backend=backend)
            if rank in ranks:
                own = group
        own_groups.append(own)
    return tuple(own_groups)


def split_sequence_parallel_ranks(
    sp_group_ranks: List[List[int]], ulysses_degree: int, ring_degree: int
) -> Tuple[List[List[int]], List[List[int]]]:
    """Split each sequence-parallel group into Ulysses groups and ring groups.

    The Ulysses ranks are adjacent in the sequence-parallel group, and the
    ring ranks have the stride ``ulysses_degree``. This is the "Ulysses low"
    layout of yunchang. Each rank is in exactly one Ulysses group and one ring
    group, and both groups are in the sequence-parallel group of the rank.

    Returns:
        The Ulysses rank groups and the ring rank groups.
    """
    ulysses_groups, ring_groups = [], []
    for ranks in sp_group_ranks:
        if len(ranks) != ulysses_degree * ring_degree:
            raise ValueError(
                f"sequence-parallel group {ranks} does not have "
                f"ulysses_degree ({ulysses_degree}) x ring_degree ({ring_degree}) ranks"
            )
        ulysses_groups.extend(ranks[i * ulysses_degree : (i + 1) * ulysses_degree] for i in range(ring_degree))
        ring_groups.extend(ranks[i::ulysses_degree] for i in range(ulysses_degree))
    return ulysses_groups, ring_groups


def _new_sequence_parallel_subgroups(sp_group_ranks, ulysses_degree, ring_degree, backend):
    """Create the Ulysses and ring process groups, and return the two groups of this rank.

    Collective: each rank must call this function with the same arguments,
    because torch.distributed.new_group must see the groups in the same order
    on all ranks.
    """
    rank = torch.distributed.get_rank()
    ulysses_ranks, ring_ranks = split_sequence_parallel_ranks(sp_group_ranks, ulysses_degree, ring_degree)
    ulysses_group = ring_group = None
    for ranks in ulysses_ranks:
        group = torch.distributed.new_group(ranks, backend=backend)
        if rank in ranks:
            ulysses_group = group
    for ranks in ring_ranks:
        group = torch.distributed.new_group(ranks, backend=backend)
        if rank in ranks:
            ring_group = group
    return ulysses_group, ring_group


# PP
def get_pp_group() -> PipelineGroupCoordinator:
    assert _PP is not None, "pipeline model parallel group is not initialized"
    return _PP


def get_pipeline_parallel_world_size():
    """Return world size for the pipeline model parallel group."""
    return get_pp_group().world_size


def get_pipeline_parallel_rank():
    """Return my rank for the pipeline model parallel group."""
    return get_pp_group().rank_in_group


def is_pipeline_first_stage():
    """Return True if in the first pipeline model parallel stage, False otherwise."""
    return get_pipeline_parallel_rank() == 0


def is_pipeline_last_stage():
    """Return True if in the last pipeline model parallel stage, False otherwise."""
    return get_pipeline_parallel_rank() == (get_pipeline_parallel_world_size() - 1)


# CFG
def get_cfg_group() -> GroupCoordinator:
    assert _CFG is not None, "classifier_free_guidance parallel group is not initialized"
    return _CFG


def get_classifier_free_guidance_world_size():
    """Return world size for the classifier_free_guidance parallel group."""
    return get_cfg_group().world_size


def get_classifier_free_guidance_rank():
    """Return my rank for the classifier_free_guidance parallel group."""
    return get_cfg_group().rank_in_group


# Sequence parallelism over every guidance branch
def init_shared_sp_group() -> bool:
    """Make one Ulysses group of the ranks of all CFG-parallel branches, for work whose inputs, and so its results, are
    the same in every branch (``shared_sequence_parallel``). Collective over the DiT ranks; a later call does nothing.

    An attention module that runs in it carries its size as ``shared_ulysses_degree``, for what is set up per module and
    group: FP8 communication's scales, and the weights that ``--ulysses_sdma_overlap_qkv`` splits.

    Returns whether the group exists: not without CFG parallelism, with ring, Attention2D, tensor or pipeline
    parallelism, with ranks outside the DiT, or with branches on different nodes: work that each repeats on its own node
    needs no exchange between them, which SDMA's copy engines could not make."""
    global _SHARED_SP
    if _SHARED_SP is not None:
        return True
    branches, sp = get_classifier_free_guidance_world_size(), get_sp_group()
    if branches == 1 or sp.ulysses_world_size != sp.world_size:
        return False
    size = branches * sp.world_size
    if get_model_replica_group().world_size != size or get_world_group().world_size != get_dit_world_size():
        return False
    # A replica's ranks follow one another, branch by branch, each in the order of its sequence-parallel group.
    group_ranks = [list(range(start, start + size)) for start in range(0, get_dit_world_size(), size)]
    hosts = [None] * get_dit_world_size()
    torch.distributed.all_gather_object(hosts, socket.gethostname(), group=get_world_group().cpu_group)
    if any(len({hosts[rank] for rank in ranks}) > 1 for ranks in group_ranks):
        return False
    backend = torch.distributed.get_backend(sp.device_group)
    ulysses_group, ring_group = _new_sequence_parallel_subgroups(group_ranks, size, 1, backend)
    _SHARED_SP = init_model_parallel_group(
        group_ranks=group_ranks,
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="sequence",
        ulysses_group=ulysses_group,
        ring_group=ring_group,
    )
    return True


@contextlib.contextmanager
def shared_sequence_parallel(enabled: bool = True):
    """Inside, the sequence-parallel getters above answer for the group ``init_shared_sp_group`` made: what runs there is
    sharded over the ranks of every guidance branch and computed once for all of them."""
    global _SP
    if not enabled:
        yield
        return
    assert _SHARED_SP is not None, "init_shared_sp_group made no group"
    branch, _SP = _SP, _SHARED_SP
    try:
        yield
    finally:
        _SP = branch


# DP
def get_dp_group() -> GroupCoordinator:
    assert _DP is not None, "pipeline model parallel group is not initialized"
    return _DP


def get_data_parallel_world_size():
    """Return world size for the data parallel group."""
    return get_dp_group().world_size


def get_data_parallel_rank():
    """Return my rank for the data parallel group."""
    return get_dp_group().rank_in_group


# FS (Fully Shard)
def get_fs_group() -> GroupCoordinator:
    assert _FS is not None, "fully sharding group is not initialized"
    return _FS


def get_fully_shard_world_size():
    """Return world size for the fully shard group."""
    return get_fs_group().world_size


def get_fully_shard_rank():
    """Return my rank for the fully shard group."""
    return get_fs_group().rank_in_group


def is_dp_last_group():
    """Return True if in the last data parallel group, False otherwise."""
    return (
        get_sequence_parallel_rank() == (get_sequence_parallel_world_size() - 1)
        and get_classifier_free_guidance_rank() == (get_classifier_free_guidance_world_size() - 1)
        and get_pipeline_parallel_rank() == (get_pipeline_parallel_world_size() - 1)
    )


def get_dit_world_size():
    """Return world size for the DiT model (excluding VAE)."""
    return (
        get_data_parallel_world_size()
        * get_classifier_free_guidance_world_size()
        * get_sequence_parallel_world_size()
        * get_pipeline_parallel_world_size()
        * get_tensor_model_parallel_world_size()
    )


# Add VAE getter functions
def get_vae_parallel_group() -> GroupCoordinator:
    assert _VAE is not None, "VAE parallel group is not initialized"
    return _VAE


def get_vae_parallel_world_size():
    """Return world size for the VAE parallel group."""
    return get_vae_parallel_group().world_size


def get_vae_parallel_rank():
    """Return my rank for the VAE parallel group."""
    return get_vae_parallel_group().rank_in_group


# * SET


def init_world_group(ranks: List[int], local_rank: int, backend: str) -> GroupCoordinator:
    return GroupCoordinator(
        group_ranks=[ranks],
        local_rank=local_rank,
        torch_distributed_backend=backend,
    )


def init_distributed_environment(
    world_size: int = -1,
    rank: int = -1,
    distributed_init_method: str = "env://",
    local_rank: int = -1,
    backend: Optional[str] = None,
):
    if backend is None:
        backend = envs.get_torch_distributed_backend()
    logger.debug(
        "world_size=%d rank=%d local_rank=%d distributed_init_method=%s backend=%s",
        world_size,
        rank,
        local_rank,
        distributed_init_method,
        backend,
    )
    # set the local rank
    # local_rank is not available in torch ProcessGroup,
    # see https://github.com/pytorch/pytorch/issues/122816
    if local_rank == -1:
        # local rank not set, this usually happens in single-node
        # setting, where we can use rank as local rank
        if distributed_init_method == "env://":
            local_rank = envs.LOCAL_RANK
        else:
            local_rank = rank
    # Set the device BEFORE init_process_group so that NCCL communicators
    # (both the default group and subsequent new_group() subgroups) bind
    # to the correct device. Passing device_id= to init_process_group()
    # instead causes NCCL to use device-side rendezvous, which breaks
    # new_group() calls used by pipefusion and ulysses (NCCL Error 1).
    if envs.get_device_name() in ["cuda", "musa", "npu"]:
        set_device(local_rank)
    if not torch.distributed.is_initialized():
        assert distributed_init_method is not None, (
            "distributed_init_method must be provided when initializing distributed environment"
        )
        # this backend is used for WORLD
        torch.distributed.init_process_group(
            backend=backend,
            init_method=distributed_init_method,
            world_size=world_size,
            rank=rank,
        )
    global _WORLD
    if _WORLD is None:
        ranks = list(range(torch.distributed.get_world_size()))
        _WORLD = init_world_group(ranks, local_rank, backend)
    else:
        assert _WORLD.world_size == torch.distributed.get_world_size(), (
            "world group already initialized with a different world size"
        )


def model_parallel_is_initialized():
    """Check if tensor and pipeline parallel groups are initialized."""
    return (
        _MODEL_REPLICA is not None
        and _DP is not None
        and _CFG is not None
        and _SP is not None
        and _PP is not None
        and _TP is not None
    )


def init_model_parallel_group(
    group_ranks: List[List[int]],
    local_rank: int,
    backend: str,
    parallel_mode: str,
    **kwargs,
) -> GroupCoordinator:
    assert parallel_mode in [
        "data",
        "pipeline",
        "tensor",
        "sequence",
        "classifier_free_guidance",
        "fully_shard",
        "vae",
        "model_replica",
    ], f"parallel_mode {parallel_mode} is not supported"
    if parallel_mode == "pipeline":
        return PipelineGroupCoordinator(
            group_ranks=group_ranks,
            local_rank=local_rank,
            torch_distributed_backend=backend,
        )
    elif parallel_mode == "sequence":
        return SequenceParallelGroupCoordinator(
            group_ranks=group_ranks,
            local_rank=local_rank,
            torch_distributed_backend=backend,
            **kwargs,
        )
    else:
        return GroupCoordinator(
            group_ranks=group_ranks,
            local_rank=local_rank,
            torch_distributed_backend=backend,
        )


def init_dit_group(
    dit_parallel_size: int,
    backend: str,
):
    global _DIT
    _DIT = torch.distributed.new_group(ranks=list(range(dit_parallel_size)), backend=backend)


def get_dit_group():
    assert _DIT is not None, "DIT group is not initialized"
    return _DIT


def init_vae_group(
    dit_parallel_size: int,
    vae_parallel_size: int,
    backend: str,
):
    # Initialize VAE group first
    global _VAE
    assert _VAE is None, "VAE parallel group is already initialized"
    vae_ranks = list(range(dit_parallel_size, dit_parallel_size + vae_parallel_size))
    _VAE = torch.distributed.new_group(ranks=vae_ranks, backend=backend)


def initialize_model_parallel(
    data_parallel_degree: int = 1,
    classifier_free_guidance_degree: int = 1,
    sequence_parallel_degree: Optional[int] = None,
    ulysses_degree: int = 1,
    ring_degree: int = 1,
    tensor_parallel_degree: int = 1,
    pipeline_parallel_degree: int = 1,
    fully_shard_degree: int = 1,
    vae_parallel_size: int = 0,
    use_parallel_vae: bool = False,
    backend: Optional[str] = None,
    attn2d_row_degree: int = 1,
    attn2d_col_degree: int = 1,
) -> None:
    if backend is None:
        backend = envs.get_torch_distributed_backend()
    """
    Initialize model parallel groups.

    Arguments:
        data_parallel_degree: number of data parallelism groups.
        classifier_free_guidance_degree: number of GPUs used for Classifier Free Guidance (CFG)
        sequence_parallel_degree: product of Ulysses, Ring and Attention2D degrees.
        ulysses_degree: number of GPUs used for ulysses sequence parallelism.
        ring_degree: number of GPUs used for ring sequence parallelism.
        attn2d_row_degree: Attention2D query-sequence partition count.
        attn2d_col_degree: Attention2D key/value-sequence partition count.
        tensor_parallel_degree: number of GPUs used for tensor parallelism.
        pipeline_parallel_degree: number of GPUs used for pipeline parallelism.
        backend: distributed backend of pytorch collective comm.

    Let's say we have a total of 16 GPUs denoted by g0 ... g15 and we
    use 2 groups to parallelize the batch dim(dp), 2 groups to parallelize
    splited batch caused by CFG, and 2 GPUs to parallelize sequence.

    dp_degree (2) * cfg_degree (2) * sp_degree (2) * pp_degree (2) = 16.

    The present function will create 8 data-parallel groups,
    8 CFG group, 8 pipeline-parallel group, and
    8 sequence-parallel groups:
        8 data-parallel groups:
            [g0, g8], [g1, g9], [g2, g10], [g3, g11],
            [g4, g12], [g5, g13], [g6, g14], [g7, g15]
        8 CFG-parallel groups:
            [g0, g4], [g1, g5], [g2, g6], [g3, g7],
            [g8, g12], [g9, g13], [g10, g14], [g11, g15]
        8 sequence-parallel groups:
            [g0, g1], [g2, g3], [g4, g5], [g6, g7],
            [g8, g9], [g10, g11], [g12, g13], [g14, g15]
        8 pipeline-parallel groups:
            [g0, g2], [g4, g6], [g8, g10], [g12, g14],
            [g1, g3], [g5, g7], [g9, g11], [g13, g15]
    Note that for efficiency, the caller should make sure adjacent ranks
    are on the same DGX box. For example if we are using 2 DGX-1 boxes
    with a total of 16 GPUs, rank 0 to 7 belong to the first box and
    ranks 8 to 15 belong to the second box.
    """
    # Get world size and rank. Ensure some consistencies.
    assert torch.distributed.is_initialized()
    world_size: int = torch.distributed.get_world_size()
    backend = backend or torch.distributed.get_backend(get_world_group().device_group)

    if min(ulysses_degree, ring_degree, attn2d_row_degree, attn2d_col_degree) < 1:
        raise ValueError("Sequence-parallel degrees must be greater than or equal to 1")
    attention2d_degree = attn2d_row_degree * attn2d_col_degree
    if attention2d_degree > 1 and ring_degree > 1:
        raise ValueError("Attention2D and Ring parallelism cannot be enabled together")
    expected_sequence_parallel_degree = ring_degree * ulysses_degree * attention2d_degree
    if sequence_parallel_degree is None:
        sequence_parallel_degree = expected_sequence_parallel_degree
        logger.info(
            f"sequence_parallel_degree is not provided, using the product of sequence-parallel degrees = "
            f"{sequence_parallel_degree}"
        )

    if sequence_parallel_degree != expected_sequence_parallel_degree:
        raise ValueError(
            f"sequence_parallel_degree ({sequence_parallel_degree}) must equal Ulysses ({ulysses_degree}) "
            f"x Ring ({ring_degree}) x Attention2D ({attn2d_row_degree} x {attn2d_col_degree})"
        )

    # FIXME: Since the async p2p communication operation of NPU is not same as cuda in torch,
    # the pipefusion is not ready for npu yet
    if envs._is_npu():
        assert pipeline_parallel_degree == 1, "Current pipefusion is not ready for NPU"

    dit_parallel_size = (
        data_parallel_degree
        * classifier_free_guidance_degree
        * sequence_parallel_degree
        * pipeline_parallel_degree
        * tensor_parallel_degree
    )

    if world_size < dit_parallel_size:
        raise RuntimeError(
            f"world_size ({world_size}) is less than "
            f"tensor_parallel_degree ({tensor_parallel_degree}) x "
            f"pipeline_parallel_degree ({pipeline_parallel_degree}) x"
            f"sequence_parallel_degree ({sequence_parallel_degree}) x"
            f"classifier_free_guidance_degree "
            f"({classifier_free_guidance_degree}) x"
            f"data_parallel_degree ({data_parallel_degree})"
        )

    rank_generator: RankGenerator = RankGenerator(
        tensor_parallel_degree,
        sequence_parallel_degree,
        pipeline_parallel_degree,
        classifier_free_guidance_degree,
        data_parallel_degree,
        fully_shard_degree,
        "tp-sp-pp-cfg-dp",
    )

    global _MODEL_REPLICA
    assert _MODEL_REPLICA is None
    _MODEL_REPLICA = init_model_parallel_group(
        group_ranks=rank_generator.get_ranks("tp-sp-pp-cfg"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="model_replica",
    )

    global _DP
    assert _DP is None, "data parallel group is already initialized"
    _DP = init_model_parallel_group(
        group_ranks=rank_generator.get_ranks("dp"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="data",
    )

    global _CFG
    assert _CFG is None, "classifier_free_guidance group is already initialized"
    _CFG = init_model_parallel_group(
        group_ranks=rank_generator.get_ranks("cfg"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="classifier_free_guidance",
    )
    global _PP
    assert _PP is None, "pipeline model parallel group is already initialized"
    _PP = init_model_parallel_group(
        group_ranks=rank_generator.get_ranks("pp"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="pipeline",
    )

    global _SP
    assert _SP is None, "sequence parallel group is already initialized"

    # Make the Ulysses and ring groups from the sequence-parallel groups,
    # so that they agree when other parallel degrees, for example the
    # tensor-parallel degree, put the sequence-parallel ranks apart.
    sp_group_ranks = rank_generator.get_ranks("sp")
    attention2d_row_group = attention2d_col_group = None
    if attention2d_degree > 1:
        ulysses_group, ring_group, attention2d_row_group, attention2d_col_group = _new_attention2d_subgroups(
            sp_group_ranks, ulysses_degree, attn2d_row_degree, attn2d_col_degree, backend
        )
    else:
        ulysses_group, ring_group = _new_sequence_parallel_subgroups(
            sp_group_ranks, ulysses_degree, ring_degree, backend
        )
    _SP = init_model_parallel_group(
        group_ranks=sp_group_ranks,
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="sequence",
        ulysses_group=ulysses_group,
        ring_group=ring_group,
        attention2d_row_group=attention2d_row_group,
        attention2d_col_group=attention2d_col_group,
    )

    global _TP
    assert _TP is None, "Tensor parallel group is already initialized"
    _TP = init_model_parallel_group(
        group_ranks=rank_generator.get_ranks("tp"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="tensor",
    )

    global _FS
    assert _FS is None, "fully sharding group is already initialized"
    _FS = init_model_parallel_group(
        group_ranks=rank_generator.get_ranks("fs", independent_ranks=True),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="fully_shard",
    )

    global _VAE
    assert _VAE is None, "VAE parallel group is already initialized"
    if vae_parallel_size > 0:
        init_vae_group(dit_parallel_size, vae_parallel_size, backend)
    else:
        if use_parallel_vae:
            _VAE = init_model_parallel_group(
                group_ranks=rank_generator.get_ranks("tp-sp-pp-cfg"),
                local_rank=get_world_group().local_rank,
                backend=backend,
                parallel_mode="vae",
            )

    init_dit_group(dit_parallel_size, backend)


def destroy_model_parallel():
    """Set the groups to none and destroy them."""
    _release_sdma()

    global _MODEL_REPLICA
    if _MODEL_REPLICA:
        _MODEL_REPLICA.destroy()
    _MODEL_REPLICA = None

    global _DP
    if _DP:
        _DP.destroy()
    _DP = None

    global _CFG
    if _CFG:
        _CFG.destroy()
    _CFG = None

    global _SP
    if _SP:
        _SP.destroy()
    _SP = None

    global _SHARED_SP
    if _SHARED_SP:
        _SHARED_SP.destroy()
    _SHARED_SP = None

    global _TP
    if _TP:
        _TP.destroy()
    _TP = None

    global _PP
    if _PP:
        _PP.destroy()
    _PP = None

    global _FS
    if _FS:
        _FS.destroy()
    _FS = None

    global _VAE
    if _VAE:
        _VAE.destroy()
    _VAE = None


def _release_sdma():
    """Release the SDMA peer groups while their process groups still work.

    Collective: every rank of a group calls destroy_model_parallel. If no SDMA call
    made a peer group in this process, it does nothing: it does not load the
    transport library and runs no collective.
    """
    ulysses = sys.modules.get("xfuser.core.distributed.sdma.ulysses")
    if ulysses is not None:
        ulysses.reset()
    transport = sys.modules.get("xfuser.core.distributed.sdma.transport")
    if transport is not None:
        transport.close_all()


def destroy_distributed_environment():
    global _WORLD
    if _WORLD:
        _WORLD.destroy()
    _WORLD = None
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    _evict_l2()


# The data that _evict_l2 streams through the caches.
_L2_EVICT_BYTES = 256 << 20


def _evict_l2():
    """Stream _L2_EVICT_BYTES through the L2 of each XCD after the communicators are destroyed.

    Workaround for the issue class of ROCm/rocm-systems#16355 (one XCD's writes lost
    after hipFree and hipMalloc), seen on MI355X (gfx950): when a kernel reads
    uncached VRAM that is then freed, the L2 of its XCD can keep lines that
    buffer_wbl2/buffer_inv do not write back or invalidate. RCCL's P2P transport reads
    such buffers and frees them when a communicator is destroyed. A process that then
    sets up the distributed environment again (a test rank pool, a long-lived runner)
    can get wrong data or a hung collective. Eviction clears these lines. It does not
    help with frees and allocations while the environment is set up. ROCm only.
    Remove it when a ROCm version with a fix is the minimum supported version.

    The buffer goes back to the caching allocator, which reuses it for later tensors.
    """
    if torch.version.hip is None or not torch.cuda.is_initialized():
        return
    try:
        buffer = torch.zeros(_L2_EVICT_BYTES // 4, dtype=torch.int32, device="cuda")
    except torch.cuda.OutOfMemoryError:
        logger.warning("No device memory to evict the L2 caches after the communicators were destroyed")
        return
    buffer.add_(1)
    torch.cuda.synchronize()
    del buffer
