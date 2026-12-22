"""Kandinsky 6 shards and pads only its video stream, and keeps the released config through the wrapper."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("diffusers.models.transformers.transformer_kandinsky6")

from diffusers.models.transformers.transformer_kandinsky6 import Kandinsky6Transformer3DModel  # noqa: E402

from xfuser.model_executor.models.transformers import transformer_kandinsky6 as k6  # noqa: E402
from xfuser.model_executor.models.transformers import transformers_utils  # noqa: E402

# The released transformer/config.json of Kandinsky-6.0-Pro-distill-5s-Diffusers, minus the
# `is_multimodal` key diffusers ignores.
_RELEASED = dict(
    audio_freqs_scaling=0.144,
    axes_dims=[32, 48, 48],
    axes_dims_a=[32, 48, 48],
    ca_rope=True,
    cross_gates=True,
    ff_dim=16384,
    ff_dim_a=7168,
    fix_modulation=True,
    in_audio_dim=40,
    in_text_dim=3584,
    in_text_dim2=768,
    in_visual_dim=16,
    model_dim=4096,
    model_dim_a=2048,
    num_text_blocks=4,
    num_visual_blocks=60,
    out_audio_dim=400,
    out_visual_dim=160,
    patch_size=[1, 2, 2],
    scale_factor=[1.0, 2.0, 2.0],
    text_token_padding=True,
    time_dim=1024,
    time_dim_a=1024,
    visual_cond=True,
    visual_token_type_num_embeddings=2,
)


def test_wrapper_keeps_every_released_config_key():
    with torch.device("meta"):
        reference = Kandinsky6Transformer3DModel.from_config(_RELEASED)
        wrapper = k6.xFuserKandinsky6Transformer3DWrapper.from_config(_RELEASED)

    assert dict(wrapper.config) == dict(reference.config)
    assert {k: tuple(v.shape) for k, v in wrapper.state_dict().items()} == {
        k: tuple(v.shape) for k, v in reference.state_dict().items()
    }


def _tiny_model():
    return k6.xFuserKandinsky6Transformer3DWrapper(
        in_visual_dim=2,
        out_visual_dim=4,
        in_text_dim=8,
        in_text_dim2=4,
        time_dim=8,
        model_dim=16,
        ff_dim=16,
        num_text_blocks=1,
        num_visual_blocks=2,
        axes_dims=(2, 2, 4),
        in_audio_dim=3,
        out_audio_dim=6,
        model_dim_a=8,
        ff_dim_a=8,
        ca_rope=True,
        cross_gates=True,
        fix_modulation=True,
    ).eval()


@torch.no_grad()
def test_each_block_clears_only_video_padding_and_resets_on_a_divisible_forward(monkeypatch):
    model = _tiny_model()
    # Rank 1 of 2: with an odd token count it holds the single pad row.
    monkeypatch.setattr(k6, "get_sequence_parallel_rank", lambda: 1)
    monkeypatch.setattr(k6, "get_sequence_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        transformers_utils,
        "get_sp_group",
        lambda: SimpleNamespace(all_gather=lambda x, dim: torch.cat([x, x], dim=dim)),
    )
    for block in (*model.video_text_transformer_blocks, *model.audio_text_transformer_blocks):
        monkeypatch.setattr(block, "forward", lambda x, *args: x)
    observed = []
    for block in model.visual_transformer_blocks:
        raw = []

        def forward(vis, aud, *args, _raw=raw):
            # Model the upstream block's biased outputs, including the pad rows.
            output = vis + 1, aud + 2
            _raw[:] = [x.clone() for x in output]
            return output

        monkeypatch.setattr(block, "forward", forward)

        def observe(module, args, output, _raw=raw):
            observed.append((model._sp_state["valid_kv_len"], [x.clone() for x in output], list(_raw)))

        block.register_forward_hook(observe)

    for frames in (3, 4):
        observed.clear()
        # frames x (2/2) x (2/2) video tokens: 3 is padded to 4, 4 is not.
        video, audio = model(
            hidden_states=torch.ones(1, frames, 2, 2, 5),
            audio_hidden_states=torch.ones(1, 2, 3),
            encoder_hidden_states=torch.ones(1, 3, 8),
            pooled_projections=torch.ones(1, 4),
            timestep=torch.ones(1),
            return_dict=False,
        )
        assert video.shape == (1, frames, 2, 2, 4)
        assert audio.shape == (1, 2, 6)
        assert len(observed) == 2
        for valid_kv_len, (vis, aud), (raw_vis, raw_aud) in observed:
            assert vis.shape[1] == 2  # this rank's half of the padded sequence
            torch.testing.assert_close(aud, raw_aud)
            if frames == 3:
                assert valid_kv_len == 3
                assert not vis[:, -1:].any()
                assert raw_vis[:, -1:].abs().sum() > 0
                torch.testing.assert_close(vis[:, :-1], raw_vis[:, :-1])
            else:
                assert valid_kv_len is None
                torch.testing.assert_close(vis, raw_vis)


def test_audio_queries_gather_the_video_keys_and_drop_the_pad(monkeypatch):
    model = _tiny_model()
    block = model.visual_transformer_blocks[0]
    processor = block.av_cross_attention.processor
    assert processor.mode == k6.GATHER_KV
    assert block.video_dec_block.self_attention.processor.mode == k6.USP_SHARDED
    assert block.va_cross_attention.processor.mode == k6.LOCAL

    monkeypatch.setattr(k6, "get_sequence_parallel_world_size", lambda: 2)
    # The other rank's shard is a copy; with 3 real tokens of 4 the gathered pad row is dropped.
    monkeypatch.setattr(
        k6, "get_sp_group", lambda: SimpleNamespace(all_gather=lambda x, dim: torch.cat([x, x], dim=dim))
    )
    seen = {}

    def fake_attention(query, key, value, **kwargs):
        seen["kv"] = key.shape[2]
        return torch.zeros_like(query)

    monkeypatch.setattr(k6, "attention", fake_attention)
    monkeypatch.setattr(k6, "masked_attention_backend", lambda *args: None)
    model._sp_state["valid_kv_len"] = 3
    with torch.no_grad():
        block.av_cross_attention(torch.ones(1, 5, 8), encoder_hidden_states=torch.ones(1, 2, 16))
    assert seen["kv"] == 3
