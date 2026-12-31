"""The fake runner: a runner on CPU for the tests that start ranks (harness_tests.md: 6).

`XDITTEST_RUNNER_FACTORY=harness.testing.fake_runner:FakeRunner` selects it. A test that needs other content extends
`FakeRunner` and does not add a second fake runner.
"""

import logging
import types
from typing import Any

import torch

# Not from xfuser.runner, which changes os.environ at its import if RANK is absent or empty.
from xfuser.config.args import xFuserArgs


logger = logging.getLogger(__name__)


class Block(torch.nn.Module):
    """A block with a weight, which returns ``2 * x + 1``. The input must have the dtype of the weight.

    The dtype is ``bfloat16``, so that B with the reference dtype ``float32`` must cast the weight and the inputs of A:
    one missing cast makes the call raise, and two missing casts give ``bfloat16`` outputs (harness_tests.md: 6.3).
    """

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3, 3, dtype=torch.bfloat16)
        # Fixed values, because each rank process has another random seed.
        with torch.no_grad():
            self.linear.weight.copy_(2 * torch.eye(3))
            self.linear.bias.fill_(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class NoiseBlock(torch.nn.Module):
    """A block that draws from the default CPU generator, so a replay gives the same output only if the rank restores
    the random-number state."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.rand_like(x)


class Transformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block(), NoiseBlock()])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class Vae(torch.nn.Module):
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return latents / 2


class Pipeline:
    """A callable object that is not a module, as a diffusers pipeline. ``components`` become its attributes."""

    def __init__(self, **components: Any) -> None:
        vars(self).update(components)

    def __call__(self, latents: torch.Tensor) -> torch.Tensor:
        return self.transformer(latents)


class FakeRunner:
    """A runner that follows the contract of instance_a_2_2.md: 2.2.6.1. The class is the factory.

    As in the xDiT runner, ``model`` gets its pipelines in ``initialize()``, and ``cleanup()`` removes them.
    """

    def __init__(self, args: dict[str, Any]) -> None:
        self.config = xFuserArgs.from_runner_args(args)
        self.model = types.SimpleNamespace()

    def print_args(self, args: dict[str, Any]) -> None:
        logger.info("Fake runner arguments: %s", args)

    def preprocess_args(self, args: dict[str, Any]) -> dict[str, Any]:
        return dict(args)

    def initialize(self, input_args: dict[str, Any]) -> None:
        # Exactly this backend selects CPU mode (_facts/get-backend-string-forms.md). The rank number and the world
        # size come from the environment.
        torch.distributed.init_process_group(backend="gloo")
        transformer = Transformer()
        self.model.pipe = Pipeline(transformer=transformer, vae=Vae())
        self.model.second_pipe = Pipeline(transformer=transformer)

    def run(self, input_args: dict[str, Any]) -> tuple[torch.Tensor, list[float]]:
        """Make the calls of harness_tests.md: 6.2, and return the output and no timings.

        Each call of a pipeline gets the output of the previous one, so that the calls have different inputs.
        """
        # The dtype at the time of the run, as in a diffusers pipeline: B casts the weight after the load.
        latents = torch.ones(2, 3, dtype=self.model.pipe.transformer.blocks[0].linear.weight.dtype)
        for _ in range(2):
            latents = self.model.pipe(latents)
        latents = self.model.second_pipe(latents)
        return self.model.pipe.vae.decode(latents), []

    def cleanup(self) -> None:
        del self.model.pipe, self.model.second_pipe
        torch.distributed.destroy_process_group()
