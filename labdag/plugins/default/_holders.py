"""The base of the nodes that hold a value of one type."""

from __future__ import annotations

from typing import Generic

import labdag as ld
from labdag.ports import ValueT


class Holder(ld.Node, Generic[ValueT]):
    """Holds a value of one type and sends it on."""

    value: ld.In[ValueT | None]
    out: ld.Out[ValueT]

    def update(self, _ports: set[str]):
        self.out = self.value
