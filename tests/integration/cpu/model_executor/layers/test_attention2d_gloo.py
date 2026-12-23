"""The 2D collectives reproduce full attention, including padding and joint tokens."""

import pytest

pytestmark = pytest.mark.gloo


def _cpu_attention(query, key, value, **kwargs):
    import torch

    return torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
        query, key, value, dropout_p=kwargs["dropout_p"], is_causal=kwargs["is_causal"]
    )[:2]


def _worker(rank, world_size, init_method, results, rows, columns):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    from xfuser.model_executor.layers.attention2d import attention2d_attn

    dist.init_process_group("gloo", rank=rank, world_size=world_size, init_method=init_method)
    row_group = col_group = None
    for row in range(rows):
        members = list(range(row * columns, (row + 1) * columns))
        group = dist.new_group(members, backend="gloo")
        if rank in members:
            row_group = group
    for column in range(columns):
        members = list(range(column, world_size, columns))
        group = dist.new_group(members, backend="gloo")
        if rank in members:
            col_group = group

    generator = torch.Generator().manual_seed(924)
    length, chunk = world_size * 3, 3
    main = [torch.randn(2, 3, length, 8, generator=generator) for _ in range(3)]
    text = [torch.randn(2, 3, 2, 8, generator=generator) for _ in range(3)]
    reports = []
    for dtype in (torch.float32, torch.bfloat16):
        for valid_len in (length, length - 2, 1):
            for strategy, joint_query in ((None, False), ("front", True), ("rear", True), ("front", False)):
                query, key, value = [x.to(dtype) for x in main]
                # Different KV partitions have very different softmax statistics.
                key = key * 15
                local_query = query[:, :, rank * chunk : (rank + 1) * chunk].contiguous()
                local_key = key[:, :, rank * chunk : (rank + 1) * chunk].contiguous()
                local_value = value[:, :, rank * chunk : (rank + 1) * chunk].contiguous()
                ref_key, ref_value = key[:, :, :valid_len], value[:, :, :valid_len]
                joint = None
                if strategy:
                    joint_q, joint_k, joint_v = [x.to(dtype) for x in text]
                    joint = dict(joint_strategy=strategy, joint_key=joint_k, joint_value=joint_v)
                    if joint_query:
                        parts = (joint_q, local_query) if strategy == "front" else (local_query, joint_q)
                        local_query = torch.cat(parts, dim=2)
                    parts = (joint_k, ref_key) if strategy == "front" else (ref_key, joint_k)
                    ref_key = torch.cat(parts, dim=2)
                    parts = (joint_v, ref_value) if strategy == "front" else (ref_value, joint_v)
                    ref_value = torch.cat(parts, dim=2)
                actual = attention2d_attn(
                    _cpu_attention,
                    local_query,
                    local_key,
                    local_value,
                    row_group=row_group,
                    col_group=col_group,
                    attention_kwargs={"valid_kv_len": valid_len},
                    joint_attn_kwargs=joint,
                )
                expected = F.scaled_dot_product_attention(local_query.float(), ref_key.float(), ref_value.float())
                tolerance = 0.02 if dtype == torch.bfloat16 else 2e-5
                torch.testing.assert_close(actual.float(), expected, atol=tolerance, rtol=tolerance)
                assert torch.isfinite(actual).all()
                reports.append(float((actual.float() - expected).abs().max()))
    results.put(("returned", rank, max(reports)))


@pytest.mark.parametrize("rows,columns", [(2, 2), (1, 4), (4, 1), (2, 3)])
def test_attention2d_matches_unpartitioned_attention(tmp_path, run_spawned, rows, columns):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    reports = run_spawned(
        _worker,
        f"file://{tmp_path / 'attention2d-init'}",
        world_size=rows * columns,
        args=(rows, columns),
        timeout=180,
    )
    assert len(reports) == rows * columns
