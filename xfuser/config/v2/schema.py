"""Version 2 deployment config.

A v2 config describes one deployment of one model: what to load, how to parallelize
and run it, and how to serve it. What to compute is not part of it; that is the
request (see ``xfuser.interface``).

The ``parallel``, ``runtime`` and ``run`` sections use the names of the runner flags
and are lowered to them (see ``lowering.py``), so a v2 option behaves exactly as the
flag of the same name. A value left out keeps the flag's default.
"""

import copy
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field

from xfuser.config.args import TINY_VAE_VARIANT_HELP, USE_TINY_VAE_HELP


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class ParallelSection(_Section):
    """How the model is split over the processes. The product of the degrees (doubled
    with use_cfg_parallel) is the number of processes."""

    ulysses_degree: Optional[int] = Field(None, ge=1, description="Ulysses sequence parallel degree.")
    ring_degree: Optional[int] = Field(None, ge=1, description="Ring attention sequence parallel degree.")
    data_parallel_degree: Optional[int] = Field(None, ge=1, description="Model replicas, each serving whole requests.")
    tensor_parallel_degree: Optional[int] = Field(None, ge=1, description="Tensor parallel degree.")
    fully_shard_degree: Optional[int] = Field(None, ge=1, description="FSDP degree for sharding weights.")
    use_cfg_parallel: Optional[bool] = Field(None, description="Run the two guidance branches on separate processes.")
    text_encoder_tp_degree: Optional[int] = Field(
        None, ge=1, description="Tensor parallel degree of the text encoder, on the same processes."
    )


class RuntimeSection(_Section):
    """How each process runs the model."""

    attention_backend: Optional[str] = Field(None, description="Attention backend; None uses the model default.")
    gemm_quantization: Optional[str] = Field(None, description="GEMM precision: none, fp8, fp4, fp6, a6w4, int8.")
    use_torch_compile: Optional[bool] = Field(None, description="Compile the model with torch.compile.")
    use_parallel_vae: Optional[bool] = Field(None, description="Split the VAE decode over the processes.")
    use_tiny_vae: Optional[bool] = Field(None, description=USE_TINY_VAE_HELP)
    tiny_vae_variant: Optional[str] = Field(None, description=TINY_VAE_VARIANT_HELP)
    seed: Optional[int] = Field(None, description="Seed for requests that do not set one.")


class RunSection(_Section):
    """Repetition, profiling and output for `xdit run`."""

    num_iterations: Optional[int] = Field(None, ge=1, description="Timed repetitions of the request file.")
    warmup_calls: Optional[int] = Field(
        None, ge=0, description="Untimed passes over the entire request file before timed repetitions."
    )
    output_directory: Optional[str] = Field(None, description="Directory for outputs, timings and profiles.")
    profile: Optional[bool] = Field(None, description="Profile with torch.profiler instead of timing.")
    profile_wait: Optional[int] = Field(None, ge=0, description="Profiler schedule: calls to skip.")
    profile_warmup: Optional[int] = Field(None, ge=0, description="Profiler schedule: warmup calls.")
    profile_active: Optional[int] = Field(None, ge=1, description="Profiler schedule: recorded calls.")
    profile_with_stack: Optional[bool] = Field(None, description="Record Python stacks in the profile.")


class ServeSection(_Section):
    """`xdit serve` settings. They are not lowered to runner flags."""

    host: str = Field("127.0.0.1", description="Address to listen on.")
    port: int = Field(8000, ge=1, le=65535, description="Port to listen on.")
    allow_local_paths: bool = Field(
        False,
        description=(
            "Allow requests to name files on the server instead of sending the data inline. A request can "
            "then read any file that the server process can read; there is no directory limit."
        ),
    )
    max_sessions: int = Field(16, ge=1, description="Open sessions at most; opening one more fails.")
    session_idle_timeout_s: float = Field(
        600.0, gt=0, description="Close a session after this many seconds without a call."
    )
    warmup: bool = Field(True, description="Run the model's example request once before accepting requests.")
    heartbeat_s: float = Field(
        30.0, gt=0, description="While idle, wake the other processes this often so their collectives do not time out."
    )
    stream_max_mb: float = Field(
        500.0,
        gt=0,
        description="Disk space for the HLS segments of one session's stream, in MB; the stream ends when it is full.",
    )


class DeploymentConfig(_Section):
    """One deployment of one model."""

    version: Literal[2] = Field(2, description="Config format version.")
    model: str = Field(description="Registered model name or Hugging Face repository id.")
    model_options: Dict[str, Any] = Field(
        default_factory=dict, description="Model-specific options; `xdit describe <model>` lists them."
    )
    parallel: ParallelSection = Field(default_factory=ParallelSection)
    runtime: RuntimeSection = Field(default_factory=RuntimeSection)
    run: RunSection = Field(default_factory=RunSection)
    serve: ServeSection = Field(default_factory=ServeSection)

    def num_processes(self) -> int:
        """Processes that the parallel degrees need."""
        parallel = self.parallel
        product = 1
        for degree in (
            parallel.ulysses_degree,
            parallel.ring_degree,
            parallel.data_parallel_degree,
            parallel.tensor_parallel_degree,
        ):
            product *= degree or 1
        return product * (2 if parallel.use_cfg_parallel else 1)


def load_config(source: Union[str, Path, dict], overrides: Optional[Dict[str, Any]] = None) -> DeploymentConfig:
    """Load a v2 config from a YAML or JSON file (or a dictionary).

    ``overrides`` maps dotted keys to values, for example ``{"run.num_iterations": 5}``.
    A dictionary ``source`` stays as it is.
    """
    if isinstance(source, dict):
        data = copy.deepcopy(source)
    else:
        data = yaml.safe_load(Path(source).read_text())
        if data is None:
            data = {}  # An empty file; validation reports the missing keys.
        if not isinstance(data, dict):
            raise ValueError(f"{source}: a config file holds a mapping, not {type(data).__name__}")
    for dotted, value in (overrides or {}).items():
        target = data
        *parents, leaf = dotted.split(".")
        for key in parents:
            target = target.setdefault(key, {})
            if not isinstance(target, dict):
                raise ValueError(f"Override {dotted}: {key} is not a section")
        target[leaf] = value
    return DeploymentConfig.model_validate(data)


def parse_override(text: str) -> tuple:
    """Parse ``key.path=value``; the value is read as YAML, so numbers and booleans keep their type."""
    if "=" not in text:
        raise ValueError(f"An override is key.path=value, got {text!r}")
    key, value = text.split("=", 1)
    return key.strip(), yaml.safe_load(value)
