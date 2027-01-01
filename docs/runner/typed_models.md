# Typed models: `xdit run` and `xdit serve`

Some models do not fit the image and video flags of the runner, for example driving
and robot policies. These models declare a typed interface instead:

- a **request type**: the fields of one call, with shapes, units and coordinate frames;
- **output types**: trajectories, action chunks, text, images, video or audio;
- optionally, **sessions** for closed-loop use: the engine keeps state between steps.

You run them with a version 2 (v2) deployment config and a request file, not with
runner flags. `xdit models` lists them. A model that has only a typed interface refuses
the runner flags (`xdit --model ...`), and v2 commands refuse models that only run with
flags. Some models, such as Cosmos3, run both ways.

## Find out what a model needs

```bash
xdit models
xdit describe nvidia/Cosmos3-Super           # fields, shapes, units, frames, outputs, options
xdit describe nvidia/Cosmos3-Super --schema  # JSON Schema of the request types
xdit example nvidia/Cosmos3-Super ./example  # a config and a request that run as written
```

`xdit example` writes `config.yaml`, `request.json` and the files that the request
refers to. The example inputs are synthetic; they show the format, but their outputs
have no meaning.

## The v2 deployment config

A v2 config describes one deployment: what to load, how to run it and how to serve it.
What to compute is in the request, not in the config.

```yaml
version: 2
model: nvidia/Cosmos3-Super
model_options: {}       # model-specific; xdit describe lists them
parallel: {}            # ulysses_degree, ring_degree, tensor_parallel_degree, ...
runtime:
  seed: 42              # attention_backend, gemm_quantization, use_torch_compile
run:
  num_iterations: 5     # warmup_calls, output_directory, profile, ...
serve:                  # used by xdit serve
  host: 127.0.0.1
  port: 8000
```

The `parallel`, `runtime` and `run` sections use the names of the
[runner flags](cli.md) and go through the same parser, so each option has the default,
checks and effect of its flag. A model can refuse an option it does not support, as with
flags. Unknown keys are errors. `--set key.path=value` overrides one value, for example
`--set run.num_iterations=10`.

`xdit run` and `xdit serve` check the config with the runner's own checks, then start
the number of processes that the parallel degrees need. `data_parallel_degree` above 1
is not supported; run one deployment per replica.

## Request files and `xdit run`

```bash
xdit run --config config.yaml --request request.json
```

A request file (JSON or YAML) holds one of:

- one request: a mapping with the fields of the request type;
- a list of requests, run in order;
- a session episode: `{"session": {...options...}, "steps": [...]}`.

Arrays are nested lists, `{"dtype", "shape", "data"}` objects with base64 data, or paths
to `.npy` files, with one of the dtypes `bool`, `uint8`, `int8` to `int64`, or `float16`
to `float64`. Images are paths or `{"data": <base64 PNG or JPEG>}`. Paths are relative
to the request file. Every request is checked before any process starts: a wrong shape,
an unknown field or a missing file stops the command with the field name.

`xdit run` saves the outputs of the last iteration in `run.output_directory`, one
`<name>.json` index per call with its metadata and output files, and `timings.json`
with one time per model call. Calls that return no outputs, such as session steps that
only collect history, are not timed. `run.warmup_calls` runs that many untimed passes
over the entire request file (every request in a list or a full session episode) before
the `run.num_iterations` timed passes, unlike the v1 runner flag `--warmup_calls`,
which counts individual pipeline calls. With `run.profile`, the profiler starts after the
warmup passes, so `profile_wait`, `profile_warmup` and `profile_active` count the timed
calls only.

[Action tasks (Cosmos3)](examples.md#action-tasks-cosmos3) shows a complete run with real
inputs and reference outputs.

An error on any process reaches rank 0 and stops the call with the error of each
process; the deployment keeps running. When a session step fails, the engine closes that
session on every process so the ranks cannot drift apart, and the caller must reopen it.
This works when the failing process gets to the end of the call. A process that fails
before a collective that the other processes already wait in (for example, an exception
before an all-reduce in the model) leaves them waiting until the collective times out.
Set `XDIT_DUMP_STACKS_AFTER=<seconds>` to make every process write the stacks of all its
threads after that time, and again at that interval, to find where a hung run waits.

## Serve a model

```bash
pip install "xfuser[serve]"
xdit serve --config config.yaml
```

The server takes its port, loads the model, runs the model's example once
(`serve.warmup`), then accepts requests. If the port is in use, it stops before it loads
the model. Rank 0 runs the HTTP server and sends each call to all processes; calls run
one at a time. Rank 0 closes sessions that have had no call for
`serve.session_idle_timeout_s` seconds, and while no call comes, it wakes the other
processes every `serve.heartbeat_s` seconds.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | `{"status": "loading" \| "warming" \| "ready" \| "stopping"}`; status 503 unless ready |
| `GET /v1/models` | The served model, its summary and whether it has sessions |
| `GET /v1/models/<name>/schema` | JSON Schema of the request types, and the outputs |
| `POST /v1/infer` | One request; returns the outputs |
| `POST /v1/sessions` | Open a session with options; returns `session_id` |
| `POST /v1/sessions/<id>/step` | One call within a session |
| `DELETE /v1/sessions/<id>` | Close a session |
| `GET /v1/sessions`, `GET /v1/sessions/<id>` | Open sessions and their stream status |
| `GET /v1/sessions/<id>/stream.m3u8` | HLS playlist of the video that the session's steps returned |
| `POST /v1/sessions/<id>/live` | `{"live": true}`: the server runs the steps by itself; `false` pauses them |
| `POST /v1/sessions/<id>/prompt` | `{"prompt": "..."}`: the next step steers to this prompt |
| `GET /` | Viewer page: start a stream, watch it, steer it |

A response is `{"outputs": {<name>: {...}}, "metadata": {...}}`. Arrays in outputs use
the `{"dtype", "shape", "data"}` form; `metadata.time_s` is the model time of the call.

By default, requests must send their data inline. `serve.allow_local_paths: true` lets
them name files on the server: a request can then read any file that the server process
can read, so use it only when you trust every client. `serve.max_sessions` limits open
sessions (status 429 above it). An invalid request returns status 422 with the field
errors, a session that is not open returns status 404, and an error in the model returns
status 500 with the error of each process. Until the server is ready, and after it
starts to stop, the calls that need the model return status 503.

Ctrl-C stops the server cleanly: rank 0 finishes the current call, stops the other
processes, and all of them exit with code 0. Calls that still wait get status 503. While
the model loads, Ctrl-C stops at once: rank 0 exits with code 1 and torchrun stops the
other processes. A second Ctrl-C, or no exit within 60 seconds, terminates all processes.

### Watch and steer a stream

Each session step that returns video adds its chunk to the session's HLS playlist, as
segments of at most 2 seconds, with an AAC audio track when the step also returns audio.
The playlist keeps every segment and ends when the last chunk is written, so a player can
start at the beginning while the stream still grows. Open it in VLC (Media, Open Network
Stream) or in a browser, or open the viewer page at `/`: it starts a stream from the
model's example options, plays it, and has a box for a new prompt. The page loads
hls.js from cdn.jsdelivr.net when the browser cannot play HLS itself; without internet
access, open the playlist in VLC.

The segments are in the temporary directory of rank 0 (`TMPDIR`, usually `/tmp`), and
`serve.stream_max_mb` (500 MB by default) limits each stream: a stream that reaches it
ends, with an error in its status. Closing a session, and stopping the server, removes
its segments.

A live session advances by itself, one step at a time, while no other request waits.
Live mode needs a step type whose fields are all optional, and steering needs a `prompt`
field in the step type. A new prompt goes with the next step that runs, and only with
that one. When generation is slower than playback, the player waits between segments;
let a few segments build up before you press play.

To watch a server on a remote node, forward its port first:

```bash
ssh -L 8000:127.0.0.1:8000 <node>
```

`tests/e2e/stream_session.py` drives a live, steered stream through the HTTP API and
records it from the playlist with ffmpeg, as a player reads it.

To replay a request file against a server and measure the latency of each call:

```bash
python -m xfuser.engine.client --model nvidia/Cosmos3-Super \
  --url http://127.0.0.1:8000 --request request.json --repeat 10 --wait 1200
```

## Give a model a typed interface

A new model subclasses `xFuserInterfaceModel`
(`xfuser/model_executor/models/runner_models/interface_model.py`): it sets `interface`
(request, output and optional session types) and `options_type`, and implements
`_load_model`, `infer`, `example_request` and, with sessions, `open_session` and `step`.
Array inputs and video frames are read-only, because one request can run more than once
(warmup and timed passes); copy them before you change them. `close_session` must not
run collectives: the engine calls it on the processes that opened a partially failed
session, and on every process after a failed session step.

An existing flag-based runner can also run with a v2 config: put `TypedDiffusionModel`
before the runner class. The runner keeps its flags and its `DiffusionOutput`; the
default `infer` runs a `GenerationRequest` through the flag path and converts the result
with `DiffusionOutput.to_model_output`. `cosmos3_interface.py` does this for Cosmos3 and
replaces the default `infer` to add the action tasks.
`tests/unit/interface/test_interface_contract.py` checks that every registered v2 model
documents its fields and has a valid example.
