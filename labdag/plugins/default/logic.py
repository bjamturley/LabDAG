"""Conditions and the logic that combines them."""

from __future__ import annotations

import operator
from collections.abc import Callable

import labdag as ld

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
    a = ld.In(VALUE)
    test = ld.In(ld.Text, ">", choices=tuple(TESTS))
    b = ld.In(VALUE)
    out = ld.Out(ld.Bool)

    def update(self: ld.Node, _ports: set[str]):
        try:
            self.out = bool(TESTS[self.test](self.a, self.b))
        except TypeError:
            raise ValueError(f"{self.kind('a')} and {self.kind('b')} are incomparable.") from None

    def kind(self: ld.Node, port: str):
        """Names the type of the value on an input."""
        if self.is_wired(port):
            return self.graph.resolve(self, port).name
        return (ld.Number if isinstance(getattr(self, port), float) else ld.Text).name


def binary_gate(kind_id: str, name: str, evaluate: Callable[[bool, bool], bool], description: str):
    def update(self: ld.Node, _ports: set[str]) -> None:
        self.out = evaluate(self)

    return type(
        name,
        (ld.Node,),
        {
            "KIND": kind_id,
            "__doc__": description,
            "a": ld.In(ld.Bool),
            "b": ld.In(ld.Bool),
            "out": ld.Out(ld.Bool),
            "update": update,
        },
    )


AND = binary_gate("labdag.and", "AND", lambda gate: gate.a and gate.b, "Is true when both inputs are true.")
OR = binary_gate("labdag.or", "OR", lambda gate: gate.a or gate.b, "Is true when either input is true.")
XOR = binary_gate("labdag.xor", "XOR", lambda gate: gate.a != gate.b, "Is true when exactly one input is true.")
NAND = binary_gate(
    "labdag.nand",
    "NAND",
    lambda gate: not (gate.a and gate.b),
    "Is true when at least one input is false.",
)
NOR = binary_gate("labdag.nor", "NOR", lambda gate: not (gate.a or gate.b), "Is true when both inputs are false.")
XNOR = binary_gate("labdag.xnor", "XNOR", lambda gate: gate.a == gate.b, "Is true when both inputs are equal.")


class NOT(ld.Node):
    """Is true when its input is false."""

    KIND = "labdag.not"
    value = ld.In(ld.Bool)
    out = ld.Out(ld.Bool, like="value")

    def update(self: ld.Node, _ports: set[str]):
        self.out = not self.value
