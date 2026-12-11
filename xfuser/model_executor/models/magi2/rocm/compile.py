"""Stand-in for SandAI MagiCompiler: every decorator is a pass-through, so MAGI-2 runs eager.

(torch.compile of the transformer blocks was measured slower than the eager path with the fused ROCm
kernels, and Inductor does not trace their custom ops, so it is not offered.)
"""


def magi_compile(*args, **kwargs):
    def deco(obj):
        return obj

    if len(args) == 1 and not kwargs and callable(args[0]):
        return deco(args[0])
    return deco


def magi_register_custom_op(*args, **kwargs):
    def deco(fn):
        return fn

    if len(args) == 1 and not kwargs and callable(args[0]):
        return deco(args[0])
    return deco


class CompileConfig:
    def __init__(self, *args, **kwargs):
        self.__dict__.update(kwargs)

    def __getattr__(self, name):
        return None
