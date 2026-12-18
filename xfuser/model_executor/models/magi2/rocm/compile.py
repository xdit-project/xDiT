"""Stand-in for SandAI MagiCompiler: every decorator is a pass-through, so MAGI-2 runs eager.

xDiT applies torch.compile itself where it wants it; MagiCompiler is CUDA-only.
"""


def _passthrough(*args, **kwargs):
    if len(args) == 1 and not kwargs and callable(args[0]):
        return args[0]

    def deco(fn):
        return fn

    return deco


magi_compile = _passthrough
magi_register_custom_op = _passthrough


class CompileConfig:
    def __init__(self, *args, **kwargs):
        self.__dict__.update(kwargs)

    def __getattr__(self, name):
        return None
