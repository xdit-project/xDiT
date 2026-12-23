# Optimist Orbax → torch state dict

`CMU-AIRe/Optimist` @ `6670ff0ff292b6f6ed653d32a97a7099605aa971` publishes the
policy as an Orbax tree, `policy/99999`. That is the JAX checkpoint: nested
leaves under `critic/params/backbone` and `pdd_heads`, linear kernels stored
as `(in, out)`.

`xdit run` loads a single torch `.pt` whose keys match `OptimistPolicy`
(`JointLtxDiT` + `PddHeads`). `export_state_dict.py` is the conversion:

- drop the leading `critic/params/` and a trailing NNX `value`
- `kernel` on a linear becomes `weight` and is transposed to `(out, in)`
- `pdd_heads/kernel` stays `kernel` and is not transposed
- `scale` becomes `weight`; biases and tables keep their names

The numbers are the Orbax leaves. The file is about 32 GB and about 2,772
leaves. It is not a second set of weights and it is not on the Hub. Keep it
next to the run, not in the git checkout.

The xDiT GPU image has PyTorch and does not have JAX or Orbax, so the bench
points `model_options.checkpoint` at the `.pt`. A process that does have
Orbax can pass the `policy/99999` directory instead; the runner calls this
same mapping.

## Requirements

CPU is enough. The script sets `JAX_PLATFORMS=cpu` when that variable is
unset, and it does not set `CUDA_VISIBLE_DEVICES`.

```bash
python -m pip install torch numpy jax orbax-checkpoint
```

`huggingface_hub` is only needed for `--download`. A token, when the repo
asks for one, is read from `HF_TOKEN` in the environment.

Run the script from a checkout that contains
`xfuser/model_executor/models/runner_models/optimist_orbax.py`. On another
machine, copy that checkout (the four `optimist_*.py` modules and this
script) and pass `--xdit` if the script is not at `scripts/optimist/` inside
the checkout.

## From a snapshot already on the machine

A snapshot root, `policy/99999`, or `policy/99999/params` all work.

```bash
python scripts/optimist/export_state_dict.py \
  --checkpoint /path/to/snapshots/6670ff0ff292b6f6ed653d32a97a7099605aa971 \
  --out /path/to/optimist_state_dict.pt
```

The write goes to `optimist_state_dict.pt.partial` and is renamed into place
when it finishes. A sibling `optimist_state_dict.pt.manifest.json` records
the source path, leaf count, key count, dtypes, and size. `--force` replaces
an existing `.pt`.

## From the Hub

Download into the node's shared Hub cache, then convert. Do not pass
`--local-dir` into a home directory.

```bash
python scripts/optimist/export_state_dict.py \
  --download \
  --revision 6670ff0ff292b6f6ed653d32a97a7099605aa971 \
  --cache-dir /data/huggingface/hub \
  --out /path/to/optimist_state_dict.pt
```

## Use it with xdit run

```yaml
version: 2
model: CMU-AIRe/Optimist
model_options:
  checkpoint: /path/to/optimist_state_dict.pt
```

`checkpoint` may also be the Orbax `policy/99999` directory when that
process can import `orbax.checkpoint`.
