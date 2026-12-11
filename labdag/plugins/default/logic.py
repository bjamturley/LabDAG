"""Conditions and the logic that combines them."""

from __future__ import annotations

import operator

import labdag as ld
from labdag.plugins.default._gates import Gate

TESTS = {
    ">": operator.gt,
    "≥": operator.ge,
    "<": operator.lt,
    "≤": operator.le,
    "=": operator.eq,
    "≠": operator.ne,
}
# A value of any type from a link, or a Number or a Text by hand.
VALUE = ld.Number | ld.Text | ld.Any


class IF(ld.Node):
    """Tests one value against another."""

    KIND = "labdag.if"
    a = ld.In(VALUE, is_required=True)
    test = ld.In(ld.Text, ">", choices=tuple(TESTS), is_required=True)
    b = ld.In(VALUE, is_required=True)
    out = ld.Out(ld.Bool)

    def update(self, _ports: set[str]):
        try:
            self.out = bool(TESTS[self.test](self.a, self.b))
        except TypeError:
            raise ValueError(f"{self.kind('a')} and {self.kind('b')} are incomparable.") from None

    def kind(self, port: str) -> str:
        """Names the type of the value on an input."""
        if self.is_wired(port):
            return self.graph.resolve(self, port).name
        return (ld.Number if isinstance(getattr(self, port), float) else ld.Text).name


class AND(Gate):
    """Is true when both inputs are true."""

    KIND = "labdag.and"

    def evaluate(self) -> bool:
        return self.a and self.b


class OR(Gate):
    """Is true when either input is true."""

    KIND = "labdag.or"

    def evaluate(self) -> bool:
        return self.a or self.b


class XOR(Gate):
    """Is true when exactly one input is true."""

    KIND = "labdag.xor"

    def evaluate(self) -> bool:
        return self.a != self.b


class NAND(Gate):
    """Is true when at least one input is false."""

    KIND = "labdag.nand"

    def evaluate(self) -> bool:
        return not (self.a and self.b)


class NOR(Gate):
    """Is true when both inputs are false."""

    KIND = "labdag.nor"

    def evaluate(self) -> bool:
        return not (self.a or self.b)


class XNOR(Gate):
    """Is true when both inputs are equal."""

    KIND = "labdag.xnor"

    def evaluate(self) -> bool:
        return self.a == self.b


class NOT(ld.Node):
    """Is true when its input is false."""

    KIND = "labdag.not"
    value = ld.In(ld.Bool, is_required=True)
    out = ld.Out(ld.Bool, like="value")

    def update(self, _ports: set[str]):
        self.out = not self.value
