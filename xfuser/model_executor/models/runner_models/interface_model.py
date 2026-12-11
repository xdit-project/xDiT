"""Base class for models that declare a typed interface (v2 config).

Such a model takes a typed request and returns a ``ModelOutput``, instead of a flat
argument dictionary and a ``DiffusionOutput``. It keeps the config validation,
parallel groups and loading helpers of ``xFuserModel``, but not the diffusion pipeline
steps (VAE, step schedules, prompt splitting).
"""

import abc
from pathlib import Path
from typing import Any, Optional, Type

import torch
from pydantic import BaseModel, ConfigDict

from xfuser.config.args import xFuserArgs
from xfuser.core.utils.runner_utils import log
from xfuser.interface.contract import ModelInterface
from xfuser.interface.outputs import ModelOutput
from xfuser.interface.request import GenerationRequest, Request
from xfuser.model_executor.models.runner_models.base_model import xFuserModel


class NoOptions(BaseModel):
    """This model has no model-specific options."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class xFuserInterfaceModel(xFuserModel):
    """A model with a declared request type, output types and, optionally, sessions.

    Subclasses set ``interface`` and ``options_type`` and implement ``_load_model``,
    ``infer`` and ``example_request``. A model with sessions also implements
    ``open_session`` and ``step``.
    """

    interface: ModelInterface
    # Deployment options of this model, from ``model_options`` in the v2 config.
    options_type: Type[BaseModel] = NoOptions
    config_versions = frozenset({2})

    def __init__(self, config: xFuserArgs, options: Optional[dict] = None) -> None:
        super().__init__(config)
        self.options = self.options_type.model_validate(options or {})

    @torch.inference_mode()
    def initialize(self, input_args: Optional[dict] = None) -> None:
        """Set up the parallel groups and the runtime state, then load the model."""
        from xfuser.core.distributed import initialize_runtime_state
        from xfuser.core.distributed.parallel_state import (
            init_distributed_environment,
            initialize_model_parallel,
            model_parallel_is_initialized,
        )

        backend = torch.distributed.get_backend() if torch.distributed.is_initialized() else None
        init_distributed_environment(backend=backend)
        self.engine_config, _ = self.config.create_config()
        parallel = self.engine_config.parallel_config
        if not model_parallel_is_initialized():
            initialize_model_parallel(
                data_parallel_degree=parallel.dp_degree,
                classifier_free_guidance_degree=parallel.cfg_degree,
                sequence_parallel_degree=parallel.sp_degree,
                ulysses_degree=parallel.ulysses_degree,
                ring_degree=parallel.ring_degree,
                tensor_parallel_degree=parallel.tp_degree,
                pipeline_parallel_degree=parallel.pp_degree,
                fully_shard_degree=parallel.fs_degree,
                backend=torch.distributed.get_backend(),
            )
        initialize_runtime_state(None, self.engine_config)
        log(f"Loading {self.settings.model_name}...")
        self.pipe = self._load_model_checked()
        self._post_load()
        self._set_eval_mode()

    def _post_load(self) -> None:
        """Hook that runs after loading, before the first request."""
        pass

    @abc.abstractmethod
    def infer(self, request: Request) -> ModelOutput:
        """Run one self-contained request."""

    def open_session(self, options: Request) -> Any:
        """Create the state of a new session. Only models with sessions implement this."""
        raise NotImplementedError(f"{type(self).__name__} has no sessions")

    def step(self, state: Any, request: Request) -> ModelOutput:
        """Run one call within a session, updating ``state`` in place."""
        raise NotImplementedError(f"{type(self).__name__} has no sessions")

    def close_session(self, state: Any) -> None:
        """Release the resources of a session.

        It runs without collectives: when a session opens on some ranks only, the ranks
        that opened it close it, and the other ranks do not call this.
        """
        pass

    @classmethod
    @abc.abstractmethod
    def example_request(cls, directory: Path) -> dict:
        """Write a valid example request into ``directory`` and return it as a dictionary.

        Files the request refers to (images, arrays) are written next to it, with paths
        relative to ``directory``. If the model has sessions, the dictionary may also have
        ``session`` (options) and ``steps`` (a list of step requests); see ``xdit run``.
        """

    def _run_pipe(self, input_args: dict):
        raise NotImplementedError(f"{type(self).__name__} runs typed requests through infer()")

    def _validate_args(self, input_args: dict) -> None:
        pass

    @property
    def device(self) -> torch.device:
        """The accelerator of this process, or the CPU when there is none."""
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def make_generator(self, seed: Optional[int]) -> torch.Generator:
        """A generator on this process's device, seeded with ``seed`` or the run seed."""
        return torch.Generator(device=self.device).manual_seed(self.config.seed if seed is None else seed)


class TypedDiffusionModel:
    """Mixin for an ``xFuserModel`` diffusion runner that also runs with a v2 config.

    Put it before the runner class: ``class M(TypedDiffusionModel, xFuserSomeModel)``. The
    runner keeps its flag interface and its ``DiffusionOutput``; with a v2 config, the
    engine builds it with the model options, calls ``initialize()`` without arguments, and
    sends typed requests to ``infer``. The default ``infer`` runs a ``GenerationRequest``
    through the flag path and converts the result with ``DiffusionOutput.to_model_output``,
    so a runner with an interface built by ``generation_interface`` needs no other code.
    Subclasses set ``interface`` and ``options_type`` and implement ``example_request``.
    """

    interface: ModelInterface
    options_type: Type[BaseModel] = NoOptions
    config_versions = frozenset({1, 2})

    def __init__(self, config: xFuserArgs, options: Optional[dict] = None) -> None:
        super().__init__(config)
        self.options = self.options_type.model_validate(options or {})

    def initialize(self, input_args: Optional[dict] = None) -> None:
        if input_args is None:
            from xfuser.core.distributed.parallel_state import init_distributed_environment

            if torch.distributed.is_initialized():
                init_distributed_environment(backend=torch.distributed.get_backend())
            input_args = self.preprocess_args(self._initial_args())
        super().initialize(input_args)

    def _initial_args(self) -> dict:
        """The flat arguments that loading and warmup use, from the config and the model options."""
        args = dict(vars(self.config))
        if not args.get("prompt"):
            args["prompt"] = ""
        return args

    def infer(self, request: Request) -> ModelOutput:
        """Run a ``GenerationRequest`` through the flag path of the runner."""
        if not isinstance(request, GenerationRequest):
            raise NotImplementedError(f"{type(self).__name__} has no typed path for {type(request).__name__}")
        args = self._initial_args()
        for key, value in request.model_dump(exclude={"seed"}).items():
            if value is not None:
                args[key] = value
        if request.seed is not None:
            args["seed"] = request.seed
        args = self.preprocess_args(args)
        self.prepare_run(args)
        return self._run_pipe(args).to_model_output(fps=self.settings.fps)

    def open_session(self, options: Request) -> Any:
        raise NotImplementedError(f"{type(self).__name__} has no sessions")

    def step(self, state: Any, request: Request) -> ModelOutput:
        raise NotImplementedError(f"{type(self).__name__} has no sessions")

    def close_session(self, state: Any) -> None:
        pass

    @classmethod
    def example_request(cls, directory: Path) -> Any:
        raise NotImplementedError


def generation_interface(summary: str, output_type: str) -> ModelInterface:
    """The interface of a runner that takes a ``GenerationRequest`` and returns one image or video."""
    from xfuser.interface.contract import OutputSpec
    from xfuser.interface.outputs import ImageOutput, VideoOutput

    output = (
        OutputSpec("image", ImageOutput, "Generated image.")
        if output_type == "image"
        else (OutputSpec("video", VideoOutput, "Generated video."))
    )
    return ModelInterface(summary=summary, request_type=GenerationRequest, outputs=(output,))
