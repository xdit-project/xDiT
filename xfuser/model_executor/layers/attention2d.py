"""Query/KV context parallel attention with a stable reduce-scatter merge."""

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as ft_c


def _wait(tensor):
    if isinstance(tensor, ft_c.AsyncCollectiveTensor):
        return tensor.wait()
    return tensor


def _gather(tensor, dim, group):
    if dist.get_world_size(group) == 1:
        return tensor
    return _wait(ft_c.all_gather_tensor(tensor.contiguous(), dim, group))


def attention2d_attn(
    attention_function,
    query,
    key,
    value,
    *,
    row_group,
    col_group,
    attention_kwargs=None,
    joint_attn_kwargs=None,
):
    """Attend over a row-major context grid after the Ulysses input exchange.

    A rank at ``(r, c)`` holds the contiguous sequence shard ``r * C + c``.
    Rows gather queries over their C columns. Columns gather keys and values
    over their R rows. Each backend returns normalized output and natural-log
    softmax LSE. A row-wide MAX gives a common exponent shift, then a SUM
    reduce-scatter merges weighted outputs and denominators onto the original
    query owners. Replicated joint keys are inserted only by column zero.
    """
    kwargs = dict(attention_kwargs or {})
    for name in ("attn_mask", "indices_q", "indices_k", "cu_seqlens_q", "cu_seqlens_k"):
        if kwargs.get(name) is not None:
            raise NotImplementedError(f"Attention2D does not support {name}")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)):
        raise NotImplementedError("Attention2D currently supports inference only")
    if query.ndim != 4 or key.ndim != 4 or value.shape != key.shape:
        raise ValueError("Attention2D requires BHSD queries and matching BHSD keys and values")

    rows = dist.get_world_size(col_group)
    columns = dist.get_world_size(row_group)
    column = dist.get_rank(row_group)
    shard_len = key.shape[2]
    valid_len = kwargs.pop("valid_kv_len", None)
    if valid_len is not None and not 0 < valid_len <= shard_len * rows * columns:
        raise ValueError("Attention2D valid_kv_len must fit the global main sequence")

    gathered_query = _gather(query, 2, row_group)
    gathered_kv = _gather(torch.stack((key, value)), 3, col_group)
    gathered_key, gathered_value = gathered_kv.unbind(0)
    if valid_len is not None:
        pieces = []
        for row in range(rows):
            count = min(shard_len, max(0, valid_len - (row * columns + column) * shard_len))
            pieces.append(slice(row * shard_len, row * shard_len + count))
        gathered_key = torch.cat([gathered_key[:, :, piece] for piece in pieces], dim=2)
        gathered_value = torch.cat([gathered_value[:, :, piece] for piece in pieces], dim=2)

    if joint_attn_kwargs is not None:
        strategy = joint_attn_kwargs.get("joint_strategy")
        if strategy not in ("front", "rear"):
            raise ValueError("Attention2D joint_strategy must be front or rear")
        if column == 0:
            joint_key = joint_attn_kwargs["joint_key"]
            joint_value = joint_attn_kwargs["joint_value"]
            keys = (joint_key, gathered_key) if strategy == "front" else (gathered_key, joint_key)
            values = (joint_value, gathered_value) if strategy == "front" else (gathered_value, joint_value)
            gathered_key, gathered_value = torch.cat(keys, dim=2), torch.cat(values, dim=2)

    if gathered_key.shape[2] == 0:
        output = torch.zeros_like(gathered_query)
        lse = torch.full(gathered_query.shape[:-1], -torch.inf, device=query.device, dtype=torch.float32)
    else:
        output, lse = attention_function(
            gathered_query,
            gathered_key,
            gathered_value,
            dropout_p=0.0,
            is_causal=False,
            joint_attn_kwargs=None,
            attention_kwargs=kwargs,
        )
        if lse is None:
            raise ValueError("Attention2D needs a backend that returns softmax log-sum-exp")
        lse = lse.float()[..., : gathered_query.shape[2]]
        if lse.shape != gathered_query.shape[:-1]:
            raise ValueError("Attention2D backend LSE must have shape [batch, heads, queries]")

    if columns == 1:
        return output
    maximum = _wait(ft_c.all_reduce(lse.contiguous(), "max", row_group))
    maximum = torch.where(torch.isfinite(maximum), maximum, 0.0)
    weights = torch.exp(lse - maximum)
    numerator = torch.where(weights.unsqueeze(-1) > 0, output.float(), 0.0) * weights.unsqueeze(-1)
    combined = torch.cat((numerator, weights.unsqueeze(-1)), dim=-1)
    reduced = _wait(ft_c.reduce_scatter_tensor(combined.contiguous(), "sum", 2, row_group))
    denominator = reduced[..., -1:].clamp_min(torch.finfo(torch.float32).tiny)
    return (reduced[..., :-1] / denominator).to(query.dtype)
