"""The base of the nodes that combine two Booleans."""

from __future__ import annotations

import labdag as ld


class Gate(ld.Node):
    """Combines two Booleans into one."""

    a = ld.In(ld.Bool, is_required=True)
    b = ld.In(ld.Bool, is_required=True)
    out = ld.Out(ld.Bool)

    def evaluate(self) -> bool:
        """Returns the output for the current inputs."""
        raise NotImplementedError

    def update(self, _ports: set[str]):
        self.out = self.evaluate()
