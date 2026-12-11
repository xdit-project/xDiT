"""The `xdit` subcommands for models with a typed interface (v2 config).

- ``xdit run --config C --request R``: run a request file, save outputs and timings.
- ``xdit serve --config C``: serve the model over HTTP.
- ``xdit describe MODEL [--schema]``: what the model takes and returns.
- ``xdit models``: the models that run with a v2 config.
- ``xdit example MODEL DIR``: write a config and a request that run as written.

``run`` and ``serve`` check the config (and the request file) in this process, then
start torchrun with the processes that the config's parallel degrees need.
"""

import argparse
import importlib.util
import json
import os
import signal
import sys
import tempfile
import threading
from pathlib import Path
from typing import List, Optional

import yaml

from xfuser.cli import TORCHRUN_ARGS, launch_torchrun
from xfuser.config.v2.schema import DeploymentConfig, load_config, parse_override


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="v2 deployment config (YAML or JSON).")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, for example --set run.num_iterations=5. Repeatable.",
    )
    launcher = parser.add_argument_group("launcher options", "Options for torchrun.")
    for flag in ("--nnodes", "--node_rank", "--master_addr", "--master_port", "--nproc_per_node"):
        launcher.add_argument(flag, default=TORCHRUN_ARGS[flag])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="xdit", description="xDiT with a v2 deployment config.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Run a request file and save outputs and timings.")
    _add_config_args(run)
    run.add_argument("--request", required=True, help="Request file: one request, a list, or a session episode.")

    serve = commands.add_parser("serve", help="Serve the model over HTTP.")
    _add_config_args(serve)

    describe = commands.add_parser("describe", help="Show what a model takes and returns.")
    describe.add_argument("model")
    describe.add_argument("--schema", action="store_true", help="Print the JSON Schema of the request types.")

    commands.add_parser("models", help="List the models that run with a v2 config.")

    example = commands.add_parser("example", help="Write a config and a request for a model.")
    example.add_argument("model")
    example.add_argument("directory")
    return parser


def _load(args: argparse.Namespace) -> DeploymentConfig:
    overrides = dict(parse_override(text) for text in args.overrides)
    return load_config(args.config, overrides)


def _check(config: DeploymentConfig, request_path: Optional[str]) -> None:
    """Check the config, the model options and the request file before starting processes.

    The config goes through the same lowering and runner argument checks as on each
    process, so an option that the runner refuses stops the command here.
    """
    from xfuser.engine.engine import resolve_model_class, runner_args
    from xfuser.engine.plan import load_plan

    model_cls = resolve_model_class(config.model)
    runner_args(config)
    model_cls.options_type.model_validate(config.model_options)
    if request_path is not None:
        load_plan(request_path, model_cls.interface)


def _processes_per_node(total: int, nnodes: str) -> int:
    """``total`` processes split evenly over ``nnodes`` nodes."""
    try:
        count = int(nnodes)
    except ValueError:
        count = 0
    if count < 1:
        raise ValueError(f"--nnodes must be a positive number of nodes to split {total} processes, got {nnodes!r}")
    if total % count:
        raise ValueError(f"{total} processes do not divide over {count} nodes")
    return total // count


# Rank 0 of `xdit serve` writes its process id to this file, so the launcher can ask it
# to stop the deployment cleanly.
SERVE_PIDFILE_ENV = "XDIT_SERVE_PIDFILE"
# Seconds to wait for a clean stop before the process group gets SIGTERM.
STOP_TIMEOUT_S = 60


def _terminate_group(process) -> None:
    """Send SIGTERM to the process group of ``process``, when it still exists."""
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except ProcessLookupError:
        pass


def _stop_server(pidfile: Path):
    """A stop callback that sends SIGTERM to rank 0 and kills the group if it does not exit in time."""

    def stop(process) -> None:
        try:
            os.kill(int(pidfile.read_text()), signal.SIGTERM)
        except (OSError, ValueError):
            _terminate_group(process)
            return

        def deadline() -> None:
            if process.poll() is None:
                print(f"xdit serve did not stop within {STOP_TIMEOUT_S}s; terminating all processes")
                _terminate_group(process)

        timer = threading.Timer(STOP_TIMEOUT_S, deadline)
        timer.daemon = True
        timer.start()

    return stop


def _check_serve_dependencies() -> None:
    missing = [name for name in ("fastapi", "uvicorn") if importlib.util.find_spec(name) is None]
    if missing:
        sys.exit(f"xdit serve needs {', '.join(missing)}: pip install 'xfuser[serve]'")


def _launch(command: str, args: argparse.Namespace, config: DeploymentConfig, extra: List[str]) -> None:
    torchrun_values = {flag: getattr(args, flag[2:]) for flag in TORCHRUN_ARGS}
    if torchrun_values["--nproc_per_node"] is None:
        total = config.num_processes()
        torchrun_values["--nproc_per_node"] = str(_processes_per_node(total, str(torchrun_values["--nnodes"])))
    module_args = [command, "--config", str(Path(args.config).resolve())]
    for text in args.overrides:
        module_args += ["--set", text]
    if command != "serve":
        launch_torchrun(torchrun_values, "xfuser.engine.main", module_args + extra)
        return
    # launch_torchrun exits with the code of the job; the directory goes when it does.
    with tempfile.TemporaryDirectory(prefix="xdit-serve-") as directory:
        pidfile = Path(directory) / "rank0.pid"
        os.environ[SERVE_PIDFILE_ENV] = str(pidfile)
        launch_torchrun(torchrun_values, "xfuser.engine.main", module_args + extra, stop=_stop_server(pidfile))


def _registry() -> dict:
    from xfuser.model_executor.models.runner_models.base_model import MODEL_REGISTRY

    return MODEL_REGISTRY


def _v2_models() -> dict:
    """Registered v2 models, one entry per class, under its Hugging Face id when it has one."""
    names: dict = {}
    for name, model_cls in _registry().items():
        if 2 not in getattr(model_cls, "config_versions", ()):
            continue
        if model_cls not in names or ("/" in name and "/" not in names[model_cls]):
            names[model_cls] = name
    return {name: model_cls for model_cls, name in names.items()}


def _example(model_name: str, directory: Path) -> None:
    from xfuser.engine.engine import resolve_model_class

    model_cls = resolve_model_class(model_name)
    directory.mkdir(parents=True, exist_ok=True)
    request = model_cls.example_request(directory)
    (directory / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    config = {"version": 2, "model": model_name, "run": {"output_directory": str(directory / "outputs")}}
    (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Wrote {directory / 'config.yaml'} and {directory / 'request.json'}")
    print(f"Run it: xdit run --config {directory / 'config.yaml'} --request {directory / 'request.json'}")


def main(argv: List[str]) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command in ("run", "serve"):
            config = _load(args)
            if args.command == "serve":
                _check_serve_dependencies()
            _check(config, args.request if args.command == "run" else None)
            extra = ["--request", str(Path(args.request).resolve())] if args.command == "run" else []
            _launch(args.command, args, config, extra)
        elif args.command == "describe":
            from xfuser.engine.engine import resolve_model_class
            from xfuser.interface.contract import describe

            model_cls = resolve_model_class(args.model)
            if args.schema:
                print(json.dumps(model_cls.interface.json_schemas(), indent=2))
            else:
                print(describe(args.model, model_cls), end="")
                options = model_cls.options_type.model_fields
                if options:
                    print("\nModel options (model_options in the config):")
                    for name, field_info in options.items():
                        default = "required" if field_info.is_required() else f"default {field_info.default!r}"
                        print(f"  {name}  ({default})\n      {field_info.description}")
        elif args.command == "models":
            for name, model_cls in _v2_models().items():
                sessions = ", sessions" if model_cls.interface.supports_sessions else ""
                print(f"{name}{sessions}\n    {model_cls.interface.summary}")
        elif args.command == "example":
            _example(args.model, Path(args.directory))
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"xdit {args.command}: {e}")
