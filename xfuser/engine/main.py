"""Process entry point of `xdit run` and `xdit serve`, started by torchrun on every rank."""

import argparse
import faulthandler
import logging
import os
import sys

from xfuser.config.v2.schema import load_config, parse_override


# Seconds after which every process writes the Python stacks of all its threads to stderr,
# and again at that interval; for finding where a hung deployment waits.
DUMP_STACKS_ENV = "XDIT_DUMP_STACKS_AFTER"


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    seconds = os.environ.get(DUMP_STACKS_ENV)
    if seconds:
        faulthandler.dump_traceback_later(float(seconds), repeat=True, file=sys.stderr)
    parser = argparse.ArgumentParser(prog="python -m xfuser.engine.main")
    parser.add_argument("command", choices=("run", "serve"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--request")
    parser.add_argument("--pidfile")
    args = parser.parse_args()
    config = load_config(args.config, dict(parse_override(text) for text in args.overrides))

    # Importing the registry registers the models.
    import xfuser.model_executor.models.runner_models.base_model  # noqa: F401

    if args.command == "run":
        from xfuser.engine.run import run_main

        run_main(config, args.request)
    else:
        from xfuser.engine.server import serve_main

        serve_main(config, pidfile=args.pidfile)


if __name__ == "__main__":
    main()
