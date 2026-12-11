"""The base of the nodes that combine two Booleans."""

from __future__ import annotations

import labdag as ld


class LogicGate(ld.Node):
    """Combines two Booleans into one."""

    first = ld.In(ld.Bool, is_required=True)
    second = ld.In(ld.Bool, is_required=True)
    out = ld.Out(ld.Bool)

    def is_true(self) -> bool:
        """Returns the output for the current inputs."""
        raise NotImplementedError

    def update(self, _ports: set[str]):
        self.out = self.is_true()
