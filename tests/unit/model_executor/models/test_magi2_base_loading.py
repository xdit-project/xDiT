"""MAGI-2's request geometry, token sequence and checkpoint loading, on CPU."""

import json

import pytest
import torch
from safetensors.torch import save_file

from xfuser.model_executor.models.customized.magi2_base import loading, parallel
from xfuser.model_executor.models.customized.magi2_base.config import ModelConfig, MoEConfig
from xfuser.model_executor.models.customized.magi2_base.pipeline import latent_lengths, sample_noise
from xfuser.model_executor.models.customized.magi2_base.sequence import Sequence
from xfuser.model_executor.models.customized.magi2_base.transformer import AUDIO, TEXT, VIDEO, Magi2Transformer

TINY = ModelConfig(
    num_layers=3,
    hidden_size=64,
    head_dim=16,
    num_heads_q=8,
    num_heads_kv=8,
    video_in_channels=48,
    text_in_channels=32,
    intermediate_size=32,
    mm_layers=(0,),
    moe=MoEConfig(
        num_experts=4,
        top_k=2,
        num_heads=3,
        moe_layers=(1,),
        expert_intermediate_size=8,
        shared_expert_intermediate_size=8,
        modality_specific_expert_intermediate_size=8,
        split_merge_intermediate_size=48,
    ),
)


def _ranks(monkeypatch, world_size, rank=0):
    monkeypatch.setattr(parallel, "world_size", lambda: world_size)
    monkeypatch.setattr(parallel, "rank", lambda: rank)


@pytest.mark.parametrize(
    ("num_frames", "fps", "video", "decoded"),
    # The release's own examples: 10 s is 63 latents at 25 fps (249 frames and a copy of the last) and 32 at 12.5.
    [
        (250, 25.0, 63, 250),
        (125, 12.5, 32, 125),
        (1, 12.5, 1, 1),
        (2, 25.0, 1, 2),
        (3, 25.0, 2, 6),
        (126, 12.5, 33, 129),
    ],
)
def test_clip_covers_the_requested_frames(num_frames, fps, video, decoded):
    latents, audio = latent_lengths(num_frames, fps)
    assert latents == video
    # The audio covers the saved clip with less than one latent to spare.
    assert (audio - 1) * 1024 / 44100 < decoded / fps <= audio * 1024 / 44100


def test_noise_streams_depend_on_the_seed_and_the_stream():
    video = sample_noise((4, 8), seed=42, stream="base_video", device="cpu")
    assert torch.equal(video, sample_noise((4, 8), seed=42, stream="base_video", device="cpu"))
    assert not torch.equal(video, sample_noise((4, 8), seed=42, stream="base_audio", device="cpu"))
    assert not torch.equal(video, sample_noise((4, 8), seed=43, stream="base_video", device="cpu"))


@pytest.mark.parametrize("world_size", [1, 4, 8])
def test_sequence_pads_text_rows_to_the_world_size(monkeypatch, world_size):
    _ranks(monkeypatch, world_size)
    text = torch.ones(5, 32)
    seq = Sequence(grid=(2, 3, 5), fps=25.0, audio_len=4, text=text, device="cpu")
    assert (seq.V, seq.A, seq.valid) == (30, 4, 39)
    assert seq.total % world_size == 0 and seq.total - seq.valid < world_size
    assert seq.modality.tolist() == [VIDEO] * 30 + [AUDIO] * 4 + [TEXT] * (seq.total - 34)
    assert seq.coords.shape == (seq.total, 10)
    assert torch.equal(seq.text[:5], text) and not seq.text[5:].any()
    # Text order axis: the video and the audio take one position each, the text one per token.
    assert seq.coords[:39, 0].tolist() == [0] * 30 + [1] * 4 + [2, 3, 4, 5, 6]


def test_local_order_keeps_blocks_of_video_compact(monkeypatch):
    """Every video row once, the other rows in place, and 128 rows in a row spread over few latent pixels."""
    _ranks(monkeypatch, 4)
    seq = Sequence(grid=(8, 16, 32), fps=25.0, audio_len=4, text=torch.ones(5, 32), device="cpu")
    order, V = seq.local_order, seq.V
    assert torch.equal(order[:V].sort().values, torch.arange(V))
    assert torch.equal(order[V:], torch.arange(V, seq.total))
    positions = torch.stack(torch.unravel_index(order[:V], seq.grid), dim=1).float().view(-1, 128, 3)
    in_rows = torch.stack(torch.unravel_index(torch.arange(V), seq.grid), dim=1).float().view(-1, 128, 3)
    assert positions.std(1).norm(dim=-1).mean() < 0.6 * in_rows.std(1).norm(dim=-1).mean()


def test_steps_share_the_layout_and_the_rope_of_a_request(monkeypatch):
    """They follow from the request, and working them out waits for the GPU."""
    _ranks(monkeypatch, 1)
    seq = Sequence(grid=(2, 2, 2), fps=25.0, audio_len=3, text=torch.ones(4, 32), device="cpu")
    made, used = [], []

    class Model:
        def context(self, *args):
            made.append(object())
            return made[-1]

        def __call__(self, x, time_features, context):
            used.append(context(False))
            return x

    for _ in range(3):
        seq.forward(Model(), torch.zeros(48, 2, 2, 2), torch.zeros(2), torch.zeros(3, 64), 0.5)
    assert len(made) == 1 and used == made * 3


def test_video_and_audio_share_the_time_axis(monkeypatch):
    _ranks(monkeypatch, 1)
    seq = Sequence(grid=(3, 1, 1), fps=12.5, audio_len=31, text=torch.ones(1, 32), device="cpu")
    video, audio = seq.coords[:3, 1], seq.coords[3:34, 1]
    clip = max(9 / 12.5, 31 / 43.066) * 5.0
    assert video[0] == 0 and 0 < video[1] < video[2] < clip
    assert torch.all(audio.diff() > 0) and 0 < audio[0] and audio[-1] < clip


def _checkpoint(path, config):
    """A random checkpoint in the release's layout: every MoE head, gate and up rows in one tensor, transposed."""
    with torch.device("meta"):
        model = Magi2Transformer(config)
    moe, d = config.moe, config.moe.split_merge_intermediate_size // config.moe.num_heads
    experts, f = moe.num_heads * moe.num_experts, moe.expert_intermediate_size
    tensors = {}
    for name, value in model.state_dict().items():
        prefix, sep, local = name.partition(".moe_mlp.")
        if sep and local.startswith("W_"):
            tensors[prefix + sep + "W_gate_up"] = torch.randn(experts, 2 * f, d).bfloat16()
            tensors[prefix + sep + "W_down"] = torch.randn(experts, d, f).bfloat16()
        elif sep:
            tensors[name] = torch.randn(experts, *value.shape[1:])
        else:
            tensors[name] = torch.randn(value.shape).to(value.dtype)
    save_file(tensors, path / "model-00001-of-00001.safetensors")
    index = {"weight_map": dict.fromkeys(tensors, "model-00001-of-00001.safetensors")}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return tensors


@pytest.mark.parametrize(
    ("world_size", "rank", "first", "real"), [(1, 0, 0, 3), (2, 0, 0, 2), (2, 1, 2, 1), (8, 5, 5, 0)]
)
def test_each_rank_loads_its_moe_heads(monkeypatch, tmp_path, world_size, rank, first, real):
    """3 MoE heads pad to a multiple of the ranks; padded heads are zeros, and the router holds every head."""
    _ranks(monkeypatch, 1)
    saved = _checkpoint(tmp_path, TINY)
    _ranks(monkeypatch, world_size, rank)
    model = loading.load_model(TINY, str(tmp_path), torch.device("cpu"))

    moe, E, f = model.block.layers[1].mlp.moe_mlp, 4, 8
    rows, prefix = slice(first * E, (first + real) * E), "block.layers.1.mlp.moe_mlp."
    gate_up = saved[prefix + "W_gate_up"][rows]
    assert torch.equal(moe.W_gate_up[: real * E, 0::2], gate_up[:, :f])
    assert torch.equal(moe.W_gate_up[: real * E, 1::2], gate_up[:, f:])
    assert not moe.W_gate_up[real * E :].any()
    for weight, expected in ((moe.W_down, saved[prefix + "W_down"][rows]),):
        assert torch.equal(weight[: real * E], expected)
        assert not weight[real * E :].any()
    router = saved[prefix + "router.weight"]
    assert torch.equal(moe.router.weight[: 3 * E], router) and not moe.router.weight[3 * E :].any()
    assert torch.equal(model.block.layers[0].attention.sinks, saved["block.layers.0.attention.sinks"])


@pytest.mark.parametrize("change", ["missing", "unexpected"])
def test_checkpoint_must_match_the_model(monkeypatch, tmp_path, change):
    _ranks(monkeypatch, 1)
    _checkpoint(tmp_path, TINY)
    index = tmp_path / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    if change == "missing":
        del weight_map["block.layers.1.mlp.moe_mlp.W_gate_up"]
    else:
        weight_map["block.layers.0.extra"] = "model-00001-of-00001.safetensors"
    index.write_text(json.dumps({"weight_map": weight_map}))
    with pytest.raises(ValueError, match=f"1 .*{change}"):
        loading.load_model(TINY, str(tmp_path), torch.device("cpu"))


@pytest.mark.parametrize("rows", [-4, 4], ids=["one head short", "one head more"])
@pytest.mark.parametrize("tensor", ["W_gate_up", "W_down", "router.weight", "router.expert_bias"])
def test_checkpoint_tensors_must_have_every_head_and_no_more(monkeypatch, tmp_path, tensor, rows):
    """Rank 0 of 4 reads the first head only, so it would not notice the last one missing or an extra one."""
    _ranks(monkeypatch, 1)
    tensors = _checkpoint(tmp_path, TINY)
    name = "block.layers.1.mlp.moe_mlp." + tensor
    value = tensors[name]
    tensors[name] = value[:rows].clone() if rows < 0 else torch.cat([value, value[:rows]])
    save_file(tensors, tmp_path / "model-00001-of-00001.safetensors")
    _ranks(monkeypatch, 4, 0)
    with pytest.raises(ValueError, match=rf"{tensor}: checkpoint \({12 + rows},.*model \(12,"):
        loading.load_model(TINY, str(tmp_path), torch.device("cpu"))


def test_prompt_features_come_from_the_same_layer_as_a_full_capture():
    """The transformer was trained on hidden_states[-3] of a capture of every layer. Transformers releases differ in how
    they select and return single hidden states."""
    from xfuser.model_executor.models.customized.magi2_base import text_encoder

    qwen = pytest.importorskip("transformers.models.qwen3_5")
    text = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["full_attention"] * 64,
    )
    vision = dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=32)
    torch.manual_seed(0)
    encoder = text_encoder.PromptEncoder.__new__(text_encoder.PromptEncoder)
    encoder.model = qwen.Qwen3_5Model(qwen.Qwen3_5Config(text_config=text, vision_config=vision)).eval()
    ids = torch.randint(0, 64, (1, 9))
    with torch.no_grad():
        feature = encoder._feature(input_ids=ids, use_cache=False)
        every = encoder.model(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states
    assert len(every) == 65  # the embeddings and every layer
    assert torch.equal(feature, every[-3])
    assert not torch.equal(feature, every[-2]) and not torch.equal(feature, every[-4])


class _WordTokenizer:
    """One id per whitespace-separated word or newline, so that a prompt's tokens are easy to follow."""

    def __init__(self):
        self.ids = {"<|im_end|>": 0}

    def encode(self, text, add_special_tokens=False):
        return [self.ids.setdefault(word, len(self.ids)) for word in text.replace("\n", " \n ").split(" ") if word]

    def convert_tokens_to_ids(self, token):
        return self.ids[token]


def test_prompt_tokens_follow_the_label_unmerged():
    """The chat template trims the prompt; the encoder puts back the tokens of the prompt as given, after one newline."""
    from types import SimpleNamespace

    from xfuser.model_executor.models.customized.magi2_base.text_encoder import RULES, PromptEncoder

    tokenizer = _WordTokenizer()
    trimmed = tokenizer.encode(RULES + "User Prompt:\na fox") + [0, 99]

    def apply_chat_template(messages, **kwargs):
        return {
            "input_ids": torch.tensor([trimmed]),
            "attention_mask": torch.ones(1, len(trimmed), dtype=torch.int64),
            "mm_token_type_ids": torch.zeros(1, len(trimmed), dtype=torch.int64),
        }

    encoder = PromptEncoder.__new__(PromptEncoder)
    encoder.processor = SimpleNamespace(tokenizer=tokenizer, apply_chat_template=apply_chat_template)
    prompt = "a fox\n"
    inputs, start = encoder._inputs(prompt)
    ids, expected = inputs["input_ids"][0].tolist(), tokenizer.encode(prompt)
    assert ids[start : start + len(expected)] == expected
    assert ids[start - 1] == tokenizer.ids["\n"]
    assert ids[start + len(expected) :] == [0, 99]
    assert inputs["attention_mask"].tolist() == [[1] * len(ids)]
    assert inputs["mm_token_type_ids"].tolist() == [[0] * len(ids)]
    with pytest.raises(ValueError, match="prompt tokens"):
        encoder._inputs("")


def _window_decoder():
    """TurboVAED with a decoder whose frames depend on the whole window it gets, first frame rule included."""
    from types import SimpleNamespace

    def decoder(z, is_first_chunk):
        frames = z.repeat_interleave(4, dim=2)[:, :3]
        frames = frames[:, :, 3:] if is_first_chunk else frames
        return frames + torch.linspace(0, 0.1, frames.shape[2]).view(1, 1, -1, 1, 1) + is_first_chunk * 0.05

    scale = [torch.linspace(-0.2, 0.2, 48), torch.linspace(1.0, 2.0, 48)]
    return SimpleNamespace(
        decoder=decoder, scale=scale, z_dim=48, first_chunk_size=7, step_size=7, temporal_compression_ratio=4
    )


@pytest.mark.parametrize("latents", [1, 7, 8, 14, 20, 32, 63])
@pytest.mark.parametrize("world_size", [1, 4, 8])
def test_decode_windows_cover_the_clip_like_the_whole_decode(latents, world_size):
    from xfuser.model_executor.models.magi2.model.turbo_vaed import TurboVAED
    from xfuser.model_executor.models.customized.magi2_base.pipeline import decode_windows

    vae, latent = _window_decoder(), torch.rand(48, latents, 2, 3) - 0.5
    expected = TurboVAED._sliding_window_decode(vae, latent[None])[0]
    expected = expected.mul(0.5).add(0.5).clamp(0, 1).mul(255).permute(1, 2, 3, 0).to(torch.uint8)
    windows = {}
    for rank in range(world_size):
        mine = decode_windows(vae, latent, rank, world_size)
        assert not windows.keys() & mine.keys()
        windows.update(mine)
    frames = torch.cat([windows[i] for i in sorted(windows)])
    length = 1 + 4 * (latents - 1)
    assert len(expected) == length
    assert torch.equal(frames[:length], expected)
