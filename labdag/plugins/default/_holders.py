"""The base of the nodes that hold a value of one type."""

from __future__ import annotations

from typing import Generic

import labdag as ld
from labdag.ports import Value


class Holder(ld.Node, Generic[Value]):
    """Holds a value of one type and sends it on."""

    value: ld.In[Value | None]
    out: ld.Out[Value]

    def update(self, _ports: set[str]):
        self.out = self.value
