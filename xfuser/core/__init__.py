from .cache_manager import CacheManager
from .utils import gpu_timer_decorator

__all__ = [
    "CacheManager",
    "xFuserLongContextAttention",
    "gpu_timer_decorator",
]


def __getattr__(name):
    # Import the long-context attention on first use. It imports yunchang,
    # which imports AITER, and that initializes the GPU runtime. Thus each
    # import of a module in this package would do so (#1041).
    if name == "xFuserLongContextAttention":
        from .long_ctx_attention import xFuserLongContextAttention

        return xFuserLongContextAttention
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
