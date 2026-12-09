"""Engine for models with a typed interface, used by `xdit run`.

Every process runs the same ``InferenceEngine``. Rank 0 decides what to run and sends
each command to the other ranks over a CPU (Gloo) group; then every rank runs it, and
rank 0 returns the result.
"""
