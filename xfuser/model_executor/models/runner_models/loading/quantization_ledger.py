"""The record of what the load quantized, so that the conversion after the load does not repeat it.

Each load route that quantizes a component during the load writes here, and the conversion after
the load reads here. A path that is not recorded gets quantized a second time, and a path that is
recorded but not quantized stays in full precision. The routes get the ledger as an argument.

The ledger keeps two things. The described pairs say which quantization plans the log already
has. The streamed paths say which module paths hold quantized weights after the load.
"""

from dataclasses import dataclass, field


def component_target_paths(component_name, targets):
    """Change component-relative targets into pipeline paths."""

    return {component_name if not target else f"{component_name}.{target}" for target in targets}


@dataclass
class QuantizationLedger:
    """What the load quantized, for each component and each module path."""

    # The (component, format) pairs whose plan the log already has.
    described: set = field(default_factory=set)
    # The pipeline paths that the load quantized, for each format.
    streamed: dict = field(default_factory=dict)

    def describe(self, component_name, *, format_name):
        """Record that the log has the plan of this component for one format."""

        self.described.add((component_name, format_name))

    def claim_description(self, component_name, *, format_name):
        """Return True one time for each component and format: when the log does not have the plan yet."""

        if (component_name, format_name) in self.described:
            return False
        self.described.add((component_name, format_name))
        return True

    def record_streamed(self, component_name, targets, *, format_name):
        """Record the module paths that hold quantized weights when this load route finishes."""

        self.streamed.setdefault(format_name, set()).update(component_target_paths(component_name, targets))

    def already_quantized(self):
        """The paths that a conversion after the load must not touch, for all formats."""

        return set().union(*self.streamed.values())

    def streamed_at(self, format_name):
        """The paths that the load quantized to one format."""

        return set(self.streamed.get(format_name, ()))
