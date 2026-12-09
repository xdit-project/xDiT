# Typed models and `xdit run`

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

A v2 config describes one deployment: what to load and how to run it. What to compute
is in the request, not in the config.

```yaml
version: 2
model: nvidia/Cosmos3-Super
model_options: {}       # model-specific; xdit describe lists them
parallel: {}            # ulysses_degree, ring_degree, tensor_parallel_degree, ...
runtime:
  seed: 42              # attention_backend, gemm_quantization, use_torch_compile
run:
  num_iterations: 5     # warmup_calls, output_directory, profile, ...
```

The `parallel`, `runtime` and `run` sections use the names of the
[runner flags](cli.md) and go through the same parser, so each option has the default,
checks and effect of its flag. A model can refuse an option it does not support, as with
flags. Unknown keys are errors. `--set key.path=value` overrides one value, for example
`--set run.num_iterations=10`.

`xdit run` starts the number of processes that the parallel degrees need.
`data_parallel_degree` above 1 is not supported; run one deployment per replica.

## Request files and `xdit run`

```bash
xdit run --config config.yaml --request request.json
```

A request file (JSON or YAML) holds one of:

- one request: a mapping with the fields of the request type;
- a list of requests, run in order;
- a session episode: `{"session": {...options...}, "steps": [...]}`.

Arrays are nested lists, `{"dtype", "shape", "data"}` objects with base64 data, or paths
to `.npy` files. Images are paths or `{"data": <base64 PNG or JPEG>}`. Paths are relative
to the request file. Every request is checked before any process starts: a wrong shape,
an unknown field or a missing file stops the command with the field name.

`xdit run` saves the outputs of the last iteration in `run.output_directory`, one
`<name>.json` index per call with its metadata and output files, and `timings.json`
with one time per model call. Calls that return no outputs, such as session steps that
only collect history, are not timed.

Set `XDIT_DUMP_STACKS_AFTER=<seconds>` to make every process write the stacks of all its
threads after that time, and again at that interval, to find where a hung run waits.

## Cosmos3 action tasks

Cosmos3-Super and Cosmos3-Nano run with the runner flags as before, and also with a v2
config. With a v2 config, the `task` field of a request selects one of:

| Task | Input | Output |
| --- | --- | --- |
| `generate` | prompt, optional first frame | video |
| `policy` | first frame | video and an action chunk |
| `forward_dynamics` | first frame and an action chunk | video |
| `inverse_dynamics` | video of `chunk_size + 1` frames | action chunk |

An action task also sets `embodiment` (for example `av`, `camera_pose`, `droid_lerobot`,
`agibotworld`), `chunk_size`, `fps`, `resolution_tier` and `view_point`. The embodiment
sets the action width, and requests with a different width or a different number of steps
are refused. `xdit describe nvidia/Cosmos3-Super` lists every field.

Actions are in the model's space, not in physical units: row t is the motion from frame t
to frame t+1 in the frame-t coordinates, a pose block is a translation followed by the
first two columns of the rotation matrix, and most embodiments were trained with
per-dataset quantile normalization. Convert to and from physical units with the
statistics of the dataset that you use.

```json
{"task": "inverse_dynamics", "prompt": "You are an autonomous vehicle planning system.",
 "embodiment": "av", "chunk_size": 60, "fps": 10, "resolution_tier": 480,
 "video": "clip.mp4", "num_inference_steps": 30, "guidance_scale": 1.0, "seed": 0}
```

`tests/e2e/cosmos3_action_assets.py` runs the action examples that ship with the
checkpoint and compares the results with the reference outputs in the checkpoint:

```bash
python tests/e2e/cosmos3_action_assets.py prepare ./cosmos3
xdit run --config ./cosmos3/config.yaml --request ./cosmos3/requests.json
python tests/e2e/cosmos3_action_assets.py compare ./cosmos3
```

## Give a model a typed interface

A new model subclasses `xFuserInterfaceModel`
(`xfuser/model_executor/models/runner_models/interface_model.py`): it sets `interface`
(request, output and optional session types) and `options_type`, and implements
`_load_model`, `infer`, `example_request` and, with sessions, `open_session` and `step`.

An existing flag-based runner can also run with a v2 config: put `TypedDiffusionModel`
before the runner class. The runner keeps its flags and its `DiffusionOutput`; the
default `infer` runs a `GenerationRequest` through the flag path and converts the result
with `DiffusionOutput.to_model_output`. `cosmos3_interface.py` does this for Cosmos3 and
replaces the default `infer` to add the action tasks.
`tests/unit/interface/test_interface_contract.py` checks that every registered v2 model
documents its fields and has a valid example.
