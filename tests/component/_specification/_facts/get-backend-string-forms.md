# `torch.distributed.get_backend()` returns `gloo` only if the group was initialized with exactly that backend

## Facts

1. `torch.distributed.get_backend()` returns the backend string that `init_process_group()` got, in lower case. It does not return the backend that runs the collectives. With torch 2.13.0 on the CPU, for a 1-rank default process group:

   | `backend` argument | `get_backend()` | equal to `"gloo"` |
   |---|---|---|
   | `"gloo"`, `"GLOO"` | `gloo` | yes |
   | `None` (no argument) | `undefined` | no |
   | `"cpu:gloo"` | `cpu:gloo` | no |
   | `"cpu:gloo,cuda:gloo"` | `cpu:gloo,cuda:gloo` | no |

2. `torch.distributed.barrier()` succeeded in each case of item: fact 1, so a group that is not equal to `"gloo"` still works on the CPU.
3. Limits: no CUDA device was visible in the run. The run did not cover `None` with a visible CUDA device.

## Consequences

1. A test of `get_backend() == "gloo"`, such as the one for CPU mode ([instance_a_2_8.md](../instance_a_2_8.md): 2.8.1), selects GPU mode for a CPU-only group that was initialized without a backend or with a device form. `configure_mode()` then calls `torch.cuda.current_device()`, which raises `No CUDA GPUs are available` on a machine without a visible GPU, and initializes CUDA on a machine with one.
2. A fake runner on CPU passes `backend="gloo"` explicitly.

## How the facts were established

Run on 2026-12-22 with `torch.__version__ == "2.13.0+git3369fa2"`, `CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` empty: for each value, `init_process_group(value, init_method="file://<new file>", rank=0, world_size=1)`, `barrier()`, `get_backend()`, `destroy_process_group()`. `configure_mode()` of `harness/device.py` was run for `None` and `"cpu:gloo"` and raised the error of item: consequence 1; the CUDA initialization with a visible GPU comes from reading `current_device()` ([\_\_init\_\_.py:1213-1216](/venv/lib/python3.12/site-packages/torch/cuda/__init__.py#L1213-L1216)).

Source: `init_process_group()` replaces `None` by `undefined` ([distributed_c10d.py:1838-1846](/venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L1838-L1846)), and `Backend.__new__()` returns an unknown name in lower case ([distributed_c10d.py:330-338](/venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py#L330-L338)).
