"""The xDiT metadata that the support checks read (instance_a_3_4.md: 3.4).

`xdit_runner.py` makes the objects of this module from the attention registry of xDiT. Thus the code that reads them
needs no import of xfuser (instance_a_3_4.md: 3.4.2.2). The rank imports this module before `process_setup()`, and
benchmarks can use it, so it imports no torch, no xfuser, no rank log code and no pytest
(instance_a_2_3.md: 2.3, 2.3.3-2.3.4).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class BackendFacts:
    """What xDiT declares about one selected attention backend.

    `name` is the member name of `AttentionBackendType`, for example `"SDPA_EFFICIENT"`.
    `sparsity` is the member name of `Sparsity`, for example `"H3"`, or `None` if the `Spec` declares none.
    `fallback` is the member name of the backend that `Spec.fallback` names, or `None` if there is no fallback.
    `unavailable` is the result of `Spec.unavailable()`: the cause, or `None` if this process meets the requirements of
    the backend.
    """

    name: str
    sparsity: str | None
    fallback: str | None
    unavailable: str | None


@dataclass(frozen=True)
class SupportFacts:
    """The facts of the attention backends that the settings select.

    A field is `None` if its setting is `None`, or if the setting is not the name of a member of
    `AttentionBackendType`, without regard to case. `None` is never a reason for UNSUPPORTED
    (instance_a_3_4.md: 3.4.2.2.2).
    """

    self_attention_backend: BackendFacts | None
    cross_attention_backend: BackendFacts | None
