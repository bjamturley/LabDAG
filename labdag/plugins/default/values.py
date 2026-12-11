"""Nodes for primitive values."""

from __future__ import annotations

import labdag as ld
from labdag.plugins.default._holders import Holder


class Number(Holder[float]):
    """Holds a value of type Number and sends it on."""

    KIND = "labdag.number"
    value = ld.In(ld.Number)
    out = ld.Out(ld.Number, like="value")


class Text(Holder[str]):
    """Holds a value of type Text and sends it on."""

    KIND = "labdag.text"
    value = ld.In(ld.Text)
    out = ld.Out(ld.Text, like="value")


class Bool(Holder[bool]):
    """Holds a value of type Bool and sends it on."""

    KIND = "labdag.bool"
    value = ld.In(ld.Bool)
    out = ld.Out(ld.Bool, like="value")


class Color(Holder[str]):
    """Holds a value of type Color and sends it on."""

    KIND = "labdag.color"
    value = ld.In(ld.Color)
    out = ld.Out(ld.Color, like="value")


class Path(Holder[str]):
    """Holds a value of type Path and sends it on."""

    KIND = "labdag.path"
    value = ld.In(ld.Path, drop_files=("*",))
    out = ld.Out(ld.Path, like="value")


class Textfield(ld.Node):
    """Edit multiline text and send it to connected nodes."""

    KIND = "labdag.textfield"
    resizable_field = "text"
    text = ld.In(ld.Text, is_multiline=True)
    out = ld.Out(ld.Text, like="text")

    def update(self, _ports: set[str]):
        self.out = self.text
