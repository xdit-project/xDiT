"""Engine for models with a typed interface: `xdit run` and `xdit serve`.

Every process runs the same ``InferenceEngine``. Rank 0 decides what to run and sends
each command to the other ranks over a CPU (Gloo) group; then every rank runs it, and
rank 0 returns the result. The CLI and the server both drive the engine this way.
"""
