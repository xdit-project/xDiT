"""What the steps of a Z-Image call share, and what its ranks exchange.

The caption stream takes no timestep, so it runs once per call. Between the refiners and the
joint blocks a rank receives only the image rows its chunk lacks, and the final layer runs on a
rank's own tokens, before the gather. The ranks here are threads, and the blocks are stubs that
mix no tokens, so every difference comes from how the sequence is split and joined.
"""

import threading
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("diffusers.models.transformers.transformer_z_image")

from xfuser.model_executor.models.transformers import transformer_z_image as z_image  # noqa: E402
from xfuser.model_executor.models.transformers import transformers_utils  # noqa: E402

pytestmark = pytest.mark.not_npu(reason="torch_npu routes RMSNorm to npu_rms_norm, which has no CPU backend")

STEPS = 3


class _Ranks:
    """``world`` threads that exchange tensors where the ranks of a group would."""

    def __init__(self, world):
        self.world = world
        self.local = threading.local()
        self.barrier = threading.Barrier(world)
        self.posted = [None] * world
        self.gathered, self.exchanged = [], []  # rank 0's gathers (shapes) and rows received, per all-to-all

    @property
    def rank(self):
        return getattr(self.local, "rank", 0)

    def _swap(self, value):
        self.posted[self.rank] = value
        self.barrier.wait()
        everyone = list(self.posted)
        self.barrier.wait()
        return everyone

    def all_gather(self, x, dim):
        if self.rank == 0:
            self.gathered.append(tuple(x.shape))
        return torch.cat(self._swap(x), dim=dim)

    def all_to_all_single(self, output, input, output_split_sizes, input_split_sizes, group):
        everyone = self._swap(input.split(input_split_sizes))
        output.copy_(torch.cat([sent[self.rank] for sent in everyone]))
        self.exchanged.append(output.shape[0])

    def run(self, call):
        results, errors = [None] * self.world, []

        def body(rank):
            self.local.rank = rank
            try:
                with torch.no_grad():
                    results[rank] = call(self.models[rank])
            except BaseException as error:  # noqa: BLE001 - reported by the main thread
                errors.append(error)
                self.barrier.abort()

        threads = [threading.Thread(target=body, args=(rank,)) for rank in range(self.world)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        return results


def _model(ranks, caption_runs):
    torch.manual_seed(0)
    model = z_image.xFuserZImageTransformer2DWrapper(
        in_channels=2,
        dim=16,
        n_layers=2,
        n_refiner_layers=2,
        n_heads=2,
        n_kv_heads=2,
        cap_feat_dim=8,
        axes_dims=[2, 2, 4],
        axes_lens=[256, 64, 64],
    ).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter, std=0.3)

    def forward(hidden_states, attn_mask, freqs_cis, adaln_input=None):
        if adaln_input is None:
            caption_runs.append(ranks.rank)
            return hidden_states * 1.5 + freqs_cis.sum(-1, keepdim=True)
        shift = adaln_input.mean(-1)[:, None, None]
        if attn_mask is not None:
            # The mask covers every rank's keys, in rank order; it is None for rows of one length.
            rows = hidden_states.shape[1]
            assert attn_mask.shape[1] == rows * ranks.world
            hidden_states = hidden_states * attn_mask[:, rows * ranks.rank : rows * (ranks.rank + 1), None]
        return hidden_states + freqs_cis.sum(-1, keepdim=True) + shift

    for layer in [*model.noise_refiner, *model.context_refiner, *model.layers]:
        layer.forward = forward
    return model


@pytest.fixture
def build(monkeypatch):
    def _build(world):
        ranks = _Ranks(world)
        caption_runs = []
        ranks.models = [_model(ranks, caption_runs) for _ in range(world)]
        monkeypatch.setattr(z_image, "_stack_is_pipelinable", lambda layers: False)
        # The [batch, keys] mask itself, not the form the selected attention backend takes.
        monkeypatch.setattr(z_image, "key_padding_mask", lambda cache, key, build_mask, *extra: build_mask(key, *extra))
        monkeypatch.setattr(z_image, "get_sequence_parallel_rank", lambda: ranks.rank)
        monkeypatch.setattr(z_image, "get_sequence_parallel_world_size", lambda: world)
        monkeypatch.setattr(z_image, "get_classifier_free_guidance_world_size", lambda: 1)
        monkeypatch.setattr(z_image, "get_classifier_free_guidance_rank", lambda: 0)
        group = SimpleNamespace(all_gather=ranks.all_gather, device_group=None)
        monkeypatch.setattr(transformers_utils, "get_sp_group", lambda: group)
        monkeypatch.setattr(transformers_utils.dist, "all_to_all_single", ranks.all_to_all_single)
        return ranks, caption_runs

    return _build


def _call(model, captions, release_every_step=False):
    generator = torch.Generator().manual_seed(1)
    outputs = []
    for step in range(STEPS):
        latents = [torch.randn(2, 1, 64, 64, generator=generator) for _ in captions]
        # As the pipeline: a new list of the same tensors on every step.
        outputs.append(torch.stack(model(latents, torch.full((len(captions),), step / STEPS), list(captions))[0]))
        if release_every_step:
            model.release_step_constants()
    model.release_step_constants()
    return torch.stack(outputs)


# 1024 image tokens. The caption lengths round up to multiples of 32: equal, and a long prompt
# with a short negative one.
@pytest.mark.parametrize("lengths", [(20,), (70, 5)], ids=["one caption", "two lengths"])
@pytest.mark.parametrize("world", [2, 4, 8])
def test_the_ranks_match_one_rank_and_run_the_caption_once_per_call(build, world, lengths):
    captions = [torch.randn(n, 8, generator=torch.Generator().manual_seed(n)) for n in lengths]
    ranks, _ = build(1)
    (expected,) = ranks.run(lambda model: _call(model, captions))

    ranks, caption_runs = build(world)
    actual = ranks.run(lambda model: _call(model, captions))
    gathered = list(ranks.gathered)
    refiners = len(ranks.models[0].context_refiner)
    assert sorted(caption_runs) == sorted(list(range(world)) * refiners)
    assert any(ranks.exchanged)
    caption_runs.clear()
    every_step = ranks.run(lambda model: _call(model, captions, release_every_step=True))
    assert len(caption_runs) == STEPS * world * refiners

    for rank in range(world):
        assert torch.equal(actual[rank], every_step[rank])
        torch.testing.assert_close(actual[rank], expected)
    # One gather of the captions per call, and per step only the projected output.
    assert [shape[-1] for shape in gathered] == [16] + [2 * 2 * 2] * STEPS


@pytest.mark.parametrize(
    ("world", "length"), [(3, 20), (8, 200)], ids=["an SP pad", "a caption longer than the next rank's shard"]
)
def test_the_image_is_gathered_where_the_next_ranks_rows_do_not_suffice(build, world, length):
    captions = [torch.ones(length, 8)]
    ranks, _ = build(1)
    (expected,) = ranks.run(lambda model: _call(model, captions))
    ranks, _ = build(world)
    actual = ranks.run(lambda model: _call(model, captions))
    assert not ranks.exchanged
    for output in actual:
        torch.testing.assert_close(output, expected)


def test_the_caption_stream_runs_on_every_step_under_a_schedule(build, monkeypatch):
    ranks, caption_runs = build(1)
    monkeypatch.setattr(z_image, "runtime_state_is_initialized", lambda: True)
    monkeypatch.setattr(z_image, "get_runtime_state", lambda: SimpleNamespace(step_counter=torch.tensor(0)))
    ranks.run(lambda model: _call(model, [torch.ones(20, 8)]))
    assert len(caption_runs) == STEPS * len(ranks.models[0].context_refiner)
