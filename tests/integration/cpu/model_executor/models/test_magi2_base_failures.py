"""An error on the rank that encodes and decodes MAGI-2's requests ends them on every rank."""

import pytest

pytestmark = [pytest.mark.gloo, pytest.mark.slow]


def _worker(rank, world_size, init_method, results, failing):
    import torch
    import torch.distributed as dist

    from xfuser.core.distributed import init_distributed_environment, initialize_model_parallel
    from xfuser.model_executor.models.customized.magi2_base.pipeline import Magi2BasePipeline

    init_distributed_environment(world_size, rank, init_method, rank, backend="gloo")
    initialize_model_parallel(sequence_parallel_degree=world_size, ulysses_degree=world_size, backend="gloo")

    class Part:
        """Every part the last rank holds; ``failing`` names the one that raises, once."""

        def encode(self, prompt):
            if failing == "encoder" and prompt == "bad":
                raise ValueError("no such words")
            return torch.ones(3, 8)

        def decode(self, latent):
            if failing == "video decoder" and Part.prompt == "bad":
                raise torch.OutOfMemoryError("video")
            return torch.zeros(1, 3, 1 + 4 * (latent.shape[2] - 1), 16 * latent.shape[3], 16 * latent.shape[4])

        def __call__(self, audio):
            if failing == "audio decoder" and Part.prompt == "bad":
                raise ValueError("audio")
            return torch.zeros(2, 1024 * len(audio))

    main = rank == world_size - 1
    part = Part() if main else None
    pipe = Magi2BasePipeline(lambda x, *args: x, part, None, part, part, torch.device("cpu"))

    def request(prompt):
        Part.prompt = prompt
        return pipe(prompt, height=32, width=32, num_frames=2, fps=25.0, num_inference_steps=1, seed=0)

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
    ("failing", "error"),
    [
        ("encoder", "ValueError: no such words"),
        ("video decoder", "OutOfMemoryError: video"),
        ("audio decoder", "ValueError: audio"),
    ],
)
def test_a_failure_on_the_last_rank_reaches_every_rank(tmp_path, run_spawned, failing, error):
    returned = run_spawned(_worker, f"file://{tmp_path / 'init'}", world_size=3, timeout=120, args=(failing,))
    outcomes = {rank: value for _, rank, value in returned}
    assert outcomes[2] == (error, True)
    for rank in (0, 1):
        assert outcomes[rank] == (f"RuntimeError: MAGI-2 failed on the last rank: {error}", False)
