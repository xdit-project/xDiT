"""LTX-2 clears video SP padding while preserving its replicated audio stream."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("diffusers.models.transformers.transformer_ltx2")

from xfuser.core.attention.spec import AttentionBackendType  # noqa: E402
from xfuser.model_executor.models.transformers import transformer_ltx2 as ltx2  # noqa: E402
from xfuser.model_executor.models.transformers import transformers_utils  # noqa: E402


def _tiny_model(perturbed_attn=False):
    return ltx2.xFuserLTX2VideoTransformer3DWrapper(
        in_channels=4,
        out_channels=4,
        num_attention_heads=2,
        attention_head_dim=8,
        cross_attention_dim=16,
        audio_in_channels=4,
        audio_out_channels=4,
        audio_num_attention_heads=2,
        audio_attention_head_dim=8,
        audio_cross_attention_dim=16,
        num_layers=2,
        caption_channels=16,
        perturbed_attn=perturbed_attn,
    ).eval()


@pytest.mark.parametrize("perturbed_attn", [False, True])
@torch.no_grad()
def test_each_block_clears_only_video_padding_and_resets_on_a_divisible_forward(monkeypatch, perturbed_attn):
    model = _tiny_model(perturbed_attn)
    monkeypatch.setattr(ltx2, "get_sequence_parallel_rank", lambda: 1)
    monkeypatch.setattr(ltx2, "get_sequence_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        transformers_utils,
        "get_sp_group",
        lambda: SimpleNamespace(all_gather=lambda x, dim: torch.cat([x, x], dim=dim)),
    )
    observed = []
    for block in model.transformer_blocks:
        raw = []

        def forward(*args, _raw=raw, **kwargs):
            # Model the upstream block's biased outputs, including the pad rows.
            output = kwargs["hidden_states"] + 1, kwargs["audio_hidden_states"] + 2
            _raw[:] = [x.clone() for x in output]
            return output

        monkeypatch.setattr(block, "forward", forward)

        def observe(module, args, output, _raw=raw):
            observed.append((model._self_attn_kwargs["valid_kv_len"], [x.clone() for x in output], list(_raw)))

        block.register_forward_hook(observe)

    for length in (3, 4):
        observed.clear()
        model(
            hidden_states=torch.ones(1, length, 4),
            audio_hidden_states=torch.ones(1, 2, 4),
            encoder_hidden_states=torch.ones(1, 1, 16),
            audio_encoder_hidden_states=torch.ones(1, 1, 16),
            timestep=torch.ones(1),
            num_frames=1,
            height=1,
            width=length,
            audio_num_frames=2,
        )
        assert len(observed) == 2
        for valid_kv_len, (video, audio), (raw_video, raw_audio) in observed:
            if length == 3:
                assert valid_kv_len == 3
                assert not video[:, -1:].any()
                assert raw_video[:, -1:].abs().sum() > 0
                torch.testing.assert_close(video[:, :-1], raw_video[:, :-1])
            else:
                assert valid_kv_len is None
                torch.testing.assert_close(video, raw_video)
            torch.testing.assert_close(audio, raw_audio)


@pytest.mark.parametrize("masked", [False, True], ids=["sharded keys", "gathered for a mask"])
@pytest.mark.parametrize(
    "processor_cls", [ltx2.xFuserLTX2AudioVideoAttnProcessor, ltx2.xFuserLTX2PerturbedAttnProcessor]
)
@pytest.mark.parametrize("rope_type", ["interleaved", "split"])
# 12 video tokens on 4 ranks: none padded, the last rank's half, and the whole of the last rank's.
@pytest.mark.parametrize("valid_len", [12, 11, 9])
@pytest.mark.parametrize("max_scores", [ltx2._MAX_SCORES, 1], ids=["at once", "query by query"])
@torch.no_grad()
def test_the_audio_attends_over_the_video_of_every_rank_without_its_padding(
    monkeypatch, processor_cls, rope_type, masked, valid_len, max_scores
):
    monkeypatch.setattr(ltx2, "_MAX_SCORES", max_scores)
    world, shard = 4, 3
    generator = torch.Generator().manual_seed(3)
    queries = torch.randn(2, 2, 16, generator=generator)
    video = 3 * torch.randn(2, world * shard, 16, generator=generator)
    video[:, valid_len:] = 50
    shape = (2, world * shard, 16) if rope_type == "interleaved" else (2, 2, world * shard, 4)
    angles = torch.randn(shape, generator=generator)
    if rope_type == "interleaved":
        angles = angles[..., ::2].repeat_interleave(2, dim=-1)
    cos, sin = angles.cos(), angles.sin()

    # The ranks run in turn: a first round records what each one sends, a second one receives it.
    rank, sent, received = 0, [], None

    def all_gather(x, dim):
        sent[-1].append(x.clone())
        if received is None:
            return torch.cat([x] * world, dim=dim)
        return torch.cat([calls[len(sent[-1]) - 1] for calls in received], dim=dim)

    monkeypatch.setattr(ltx2, "get_sp_group", lambda: SimpleNamespace(all_gather=all_gather))
    monkeypatch.setattr(ltx2, "get_sequence_parallel_world_size", lambda: world)
    monkeypatch.setattr(ltx2, "get_sequence_parallel_rank", lambda: rank)
    monkeypatch.setattr(
        "xfuser.model_executor.layers.usp.get_runtime_state",
        lambda: SimpleNamespace(attention_backend=AttentionBackendType.SDPA_MATH),
    )
    kwargs = {"valid_kv_len": None if valid_len == world * shard else valid_len}
    processor = processor_cls(use_parallel_attention=False, gather_kv=True, attention_kwargs=kwargs)
    attn = SimpleNamespace(
        heads=2,
        rope_type=rope_type,
        to_gate_logits=None,
        to_q=torch.nn.Identity(),
        to_k=torch.nn.Identity(),
        to_v=torch.nn.Identity(),
        norm_q=torch.nn.Identity(),
        norm_k=torch.nn.Identity(),
        to_out=[torch.nn.Identity(), torch.nn.Identity()],
        prepare_attention_mask=lambda mask, length, batch: mask,
    )
    mask = torch.zeros(4, 2, valid_len) if masked else None
    query_rotary_emb = (cos[..., :2, :], sin[..., :2, :])
    for _ in range(2):
        received, sent = sent or None, []
        outputs = []
        for rank in range(world):
            sent.append([])
            rows = slice(rank * shard, (rank + 1) * shard)
            outputs.append(
                processor(
                    attn,
                    queries,
                    encoder_hidden_states=video[:, rows],
                    attention_mask=mask,
                    query_rotary_emb=query_rotary_emb,
                    key_rotary_emb=(cos[..., rows, :], sin[..., rows, :]),
                )
            )
    expected = processor_cls(use_parallel_attention=False)(
        attn,
        queries,
        encoder_hidden_states=video[:, :valid_len],
        query_rotary_emb=query_rotary_emb,
        key_rotary_emb=(cos[..., :valid_len, :], sin[..., :valid_len, :]),
    )
    for output in outputs:
        torch.testing.assert_close(output, expected)
        assert torch.equal(output, outputs[0])  # the ranks' audio streams stay the same
    if not masked:
        # The outputs and their weights, not the video.
        assert [tuple(x.shape) for x in sent[0]] == [(1, 2, 2, 2, 8 + 1)]
