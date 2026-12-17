"""Typed model interface: request types, output types and the contract a model declares.

A model that declares a ``ModelInterface`` takes one typed request per call and returns
a ``ModelOutput``. The CLI (``xdit run``), the server (``xdit serve``) and the tools that
describe a model (``xdit describe``, ``xdit example``) all read the same declaration.
"""

from xfuser.compat import lazy_exports

__getattr__, __dir__ = lazy_exports(
    globals(),
    {
        ".arrays": ("decode_array", "encode_array"),
        ".fields": ("ArrayInput", "ImageInput", "VideoInput", "array_field"),
        ".request": ("Request", "GenerationRequest", "read_request_file"),
        ".outputs": (
            "OutputItem",
            "ImageOutput",
            "VideoOutput",
            "AudioOutput",
            "TrajectoryOutput",
            "ActionChunkOutput",
            "TextOutput",
            "ModelOutput",
        ),
        ".contract": ("ModelInterface", "OutputSpec", "describe", "documentation_problems"),
    },
)
