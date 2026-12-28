# Each process gets another random seed for the default CPU generator

## Facts

In torch `2.13.0+git3369fa2`, in a process that calls neither `torch.manual_seed()` nor `torch.set_rng_state()`:

1. The default CPU generator gets a nondeterministic seed when it is made ([CPUGeneratorImpl.cpp:55-58](/app/_my_src/pytorch/aten/src/ATen/CPUGeneratorImpl.cpp#L55-L58)). Three new processes gave three different values of `torch.initial_seed()` and of `torch.rand(2)`.
2. Two ranks that torchrun started, with a component that adds `torch.rand_like(x)` to its input, made the same calls in the same order, but the inputs of the calls differed between the ranks.

Limits: the seed of a CUDA generator was not examined.

## Consequences

1. A test cannot compare the values of such a component between two ranks or two runs, unless each rank sets the seed or restores a saved state.
2. A replay in the same or in another process gives the same values if it restores the saved random-number state first.
3. A failure that depends on the drawn values does not occur again in the next run with certainty. The saved random-number state reproduces it.

## How the facts were established

CPU probes on 2026-12-28, Python 3.12.3, no visible GPU, and the cited source (commit `3369fa23f83`). item: fact 1: `python -c "import torch; print(torch.initial_seed(), torch.rand(2).tolist())"`, three times. item: fact 2: `torchrun --nproc_per_node=2` with `harness.testing.fake_runner:FakeRunner`; `all_gather_object()` of the call identifiers gave equal lists, and of the call identifiers with the input values gave different lists. item: consequence 2 for another process comes from reading, not from a run.
