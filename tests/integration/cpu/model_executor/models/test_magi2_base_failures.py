"""An error while encoding or decoding a MAGI-2 request ends it on every rank, not only on the one that has it."""

import pytest

pytestmark = [pytest.mark.gloo, pytest.mark.slow]


def _worker(rank, world_size, init_method, results, failing, failing_rank):
    import torch
    import torch.distributed as dist

    from xfuser.core.distributed import init_distributed_environment, initialize_model_parallel
    from xfuser.model_executor.models.customized.magi2_base.pipeline import Magi2BasePipeline

    init_distributed_environment(world_size, rank, init_method, rank, backend="gloo")
    initialize_model_parallel(sequence_parallel_degree=world_size, ulysses_degree=world_size, backend="gloo")

    bad = lambda name: failing == name and rank == failing_rank and Part.prompt == "bad"  # noqa: E731

    class Part:
        """The text encoder and the decoders; ``failing`` names the one that raises, on ``failing_rank``."""

        first_chunk_size, step_size, temporal_compression_ratio = 1, 1, 4
        scale = (torch.zeros(48), torch.ones(48))

        def encode(self, prompt):
            if bad("encoder"):
                raise ValueError("no such words")
            return torch.ones(3, 8)

        def decoder(self, latent, is_first_chunk):
            if bad("video decoder"):
                raise torch.OutOfMemoryError("video")
            frames = 4 * latent.shape[2] - 3 * is_first_chunk
            return torch.zeros(1, 3, frames, 16 * latent.shape[3], 16 * latent.shape[4])

        def __call__(self, audio):
            if bad("audio decoder"):
                raise ValueError("audio")
            return torch.zeros(2, 1024 * len(audio))

    class Transformer:
        def context(self, *args):
            return None

        def __call__(self, x, *args):
            return x

    main, spread = rank == world_size - 1, failing_rank != world_size - 1
    part = Part() if main else None
    video_decoder = Part() if main or spread else None
    pipe = Magi2BasePipeline(
        Transformer(), part, None, video_decoder, part, torch.device("cpu"), parallel_decode=spread
    )

    def request(prompt):
        Part.prompt = prompt
        return pipe(prompt, height=32, width=32, num_frames=13, fps=25.0, num_inference_steps=1, seed=0)

    try:
        request("bad")
        outcome = "returned"
    except Exception as error:
        outcome = f"{type(error).__name__}: {error}"
    # The ranks still agree on what comes next.
    dist.barrier()
    clip = request("good")
    results.put(("returned", rank, (outcome, clip is not None)))


@pytest.mark.parametrize(
    ("failing", "failing_rank", "error"),
    [
        ("encoder", 2, "ValueError: no such words"),
        ("video decoder", 2, "OutOfMemoryError: video"),
        ("audio decoder", 2, "ValueError: audio"),
        ("video decoder", 1, "OutOfMemoryError: video"),  # with --use_parallel_vae
    ],
)
def test_a_failure_on_one_rank_reaches_every_rank(tmp_path, run_spawned, failing, failing_rank, error):
    returned = run_spawned(
        _worker, f"file://{tmp_path / 'init'}", world_size=3, timeout=120, args=(failing, failing_rank)
    )
    where = "failed on the last rank" if failing_rank == 2 else "failed to decode on rank 1"
    for _, rank, (outcome, has_clip) in returned:
        assert outcome == (error if rank == failing_rank else f"RuntimeError: MAGI-2 {where}: {error}")
        assert has_clip == (rank == 2)  # the next request runs
