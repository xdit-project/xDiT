"""`InstanceB`: the steps of B at the extension points of the rank program (instance_b_new.md).

The rank imports this module before `process_setup()`, also in A, so it imports no torch and no xfuser at module level
(instance_a_2_3.md: 2.3.3).
"""

import sys

from harness.extension_points import ExtensionPoints
from harness.rank_input import RankInput
from harness.reference_dtype import read_reference


# The top-level names of the vendor packages. instance_b_new.md: 2.1 gives the reasons for the list, and for the
# packages that are not in it because xDiT or torch needs them.
_BLOCKED_PACKAGES = (
    "aiter",
    "flash_attn",
    "flash_attn_interface",
    "flex_block_attn",
    "sageattention",
    "sol_attn",
    "transformer_engine",
    "spas_sage_attn",
    "flashinfer",
    "flydsl",
    "mori",
)


class InstanceB(ExtensionPoints):
    """The extension points with the work of B. The base class gives the contract of each method.

    The construction raises `ValueError` if `rank_input.reference` breaks a rule of `read_reference()`.
    """

    def __init__(self, rank_input: RankInput) -> None:
        super().__init__(rank_input)
        self._reference_dtype = read_reference(rank_input.reference)

    def process_setup(self) -> None:
        """Block the vendor packages, import torch, and force full fp32 matrix precision if the reference is fp32.

        Raises `RuntimeError`, and blocks nothing, if a vendor package is already loaded.
        """
        _block_vendor_packages()

        # Not before the block: torch itself can import installed packages (instance_a_2_3.md: 2.3.3.1).
        import torch

        if self._reference_dtype == "float32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")


def _block_vendor_packages() -> None:
    """Make each import of a package of `_BLOCKED_PACKAGES` fail in this process, as if it were not installed."""
    # A block after an import does not remove the references that other modules already hold. A value of None is a
    # block that exists already.
    if loaded := [name for name in _BLOCKED_PACKAGES if sys.modules.get(name) is not None]:
        raise RuntimeError(
            f"B cannot block the vendor packages {', '.join(loaded)}, because they were imported before process_setup()"
        )
    # The import system raises ModuleNotFoundError for a None entry (_facts/sys-modules-none-block.md).
    sys.modules.update(dict.fromkeys(_BLOCKED_PACKAGES))
