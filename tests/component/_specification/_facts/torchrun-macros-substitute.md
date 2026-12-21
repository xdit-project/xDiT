# `torchrun` `macros.substitute()` mutates worker CLI arguments

## Facts

In torch `2.13.0+git3369fa2` (Python `3.12.3`):

1. `torch.distributed.run` passes `training_script_args` into `WorkerSpec.args`
   ([run.py:963](/venv/lib/python3.12/site-packages/torch/distributed/run.py#L963-L963),
   [api.py:341](/venv/lib/python3.12/site-packages/torch/distributed/launcher/api.py#L341-L341)).
2. Before spawning each worker, `local_elastic_agent.py` runs
   `worker_args = macros.substitute(worker_args, str(local_rank))`
   ([local_elastic_agent.py:451-452](/venv/lib/python3.12/site-packages/torch/distributed/elastic/agent/server/local_elastic_agent.py#L451-L452)),
   which executes `string.Template(arg).safe_substitute(local_rank=local_rank)` on every argument
   ([api.py:53-62](/venv/lib/python3.12/site-packages/torch/distributed/elastic/utils/api.py#L53-L62)).
3. Any `$$` in a worker CLI argument silently collapses to `$`, and any `$local_rank` or `${local_rank}` silently
   expands to the worker's decimal local rank string.
4. The probe called `macros.substitute()` directly, not through a `torchrun` launch; item: facts 1-2 (the path from
   `torchrun` to that call) come from reading the source only.

## Consequences

1. A `torchrun` worker argument with arbitrary text, for example JSON with user text or paths, arrives changed in the
   worker when it contains `$$`, `$local_rank` or `${local_rank}`.
2. A launcher must escape each `$` as `$$` (and check `MAX_ARG_STRLEN` after the escape), or pass such data in a form
   without `$`, for example base64 or an environment variable.

## How the facts were established

Source inspection and CPU probe on 2026-12-09 with `/venv/bin/python` (Python `3.12.3`, torch `2.13.0+git3369fa2`):
`macros.substitute(['{"p": "$$ $local_rank ${local_rank}"}', '--x'], "3")` returned `['{"p": "$ 3 3"}', '--x']`.
