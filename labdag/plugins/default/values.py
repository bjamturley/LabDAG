"""Nodes for primitive values."""

from __future__ import annotations

import labdag as ld


def holder(kind_id: str, kind: ld.DataType, *, drop_files: tuple[str, ...] = ()):
    """Builds the node that holds a value of a type and sends it on."""

    def update(self: ld.Node, _ports: set[str]) -> None:
        self.out = self.value

    return type(
        kind.name,
        (ld.Node,),
        {
            "KIND": kind_id,
            "__doc__": f"Holds a value of type {kind.name} and sends it on.",
            "value": ld.In(kind, drop_files=drop_files),
            "out": ld.Out(kind, like="value"),
            "update": update,
        },
    )


Number = holder("labdag.number", ld.Number)
Text = holder("labdag.text", ld.Text)
Bool = holder("labdag.bool", ld.Bool)
Color = holder("labdag.color", ld.Color)
Path = holder("labdag.path", ld.Path, drop_files=("*",))


class Textfield(ld.Node):
    """Edit multiline text and send it to connected nodes."""

    KIND = "labdag.note"
    resizable_field = "text"
    text = ld.In(ld.Text, is_multiline=True)
    out = ld.Out(ld.Text, like="text")

    def update(self: ld.Node, _ports: set[str]):
        self.out = self.text
