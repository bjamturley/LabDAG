"""Functions that transform, test, and route values."""

import functools
import operator
from string import ascii_lowercase

import numpy as np
from PyQt6.QtGui import QImage

import labdag as ld
from labdag.audio import Audio, AudioType
from labdag.geometry import Point, Shape
from labdag.images import Image, ImageType, pixels
from labdag.video import ImageBuffer, ImageBufferType, Video, VideoType

OPERATIONS = {
    "+": operator.add,
    "−": operator.sub,  # noqa: RUF001
    "×": operator.mul,  # noqa: RUF001
    "÷": operator.truediv,
    "^": operator.pow,
    "mod": operator.mod,
    "min": np.minimum,
    "max": np.maximum,
}
# A number, or an array, which takes part item by item.
VALUE = ld.Number | ld.Array


def truth(value):
    """Reads a truth value. Text holds the word true or the word false, in any case."""
    if not isinstance(value, str):
        return bool(value)
    if value.lower() not in ("true", "false"):
        raise ValueError(f"{value!r} is neither true nor false.")
    return value.lower() == "true"


def listed(value):
    """Lists shape vertices, frames, or collection items. A scalar becomes a list of one item."""
    if isinstance(value, (Point, Shape)):
        return value.to_list()
    if isinstance(value, ImageBuffer):
        return list(value.frames)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return [*value] if isinstance(value, list) else [value]


def array(value):
    if isinstance(value, Audio):
        return value.samples
    if isinstance(value, QImage):
        return pixels(value)
    return np.atleast_1d(np.asarray(value, float))


def image(value):
    if isinstance(value, Video):
        if value.image is None:
            raise ValueError("Play the video to convert its current frame.")
        return value.image
    return Image.from_array(value)


# The types that Convert sends, and the function that makes a value of each.
CONVERSIONS = {
    "Number": float,
    "Text": str,
    "Bool": truth,
    "Array": array,
    "List": listed,
    "Image": image,
    "Shape": Shape.from_list,
}


def convert(value, target):
    """Makes a value of the type of a name."""
    if target in CONVERSIONS:
        return CONVERSIONS[target](value)
    return ld.CONVERTIBLE[target].convert(value)


def conversion_choices(kind, value, selected=None):
    """Lists the targets for a source type and, when available, its value.

    A type whose `convert` takes the value follows the built-in targets.
    """
    targets = built_in_choices(kind, value, selected)
    for name, target in ld.CONVERTIBLE.items():
        try:
            if value is not None:
                target.convert(value)
        except (TypeError, ValueError, OverflowError):
            continue
        targets += (name,)
    return targets


def built_in_choices(kind, value, selected):
    if kind == AudioType or isinstance(value, Audio):
        return ("Text", "Array", "List")
    if kind == ImageType or isinstance(value, QImage):
        return ("Text", "Bool", "Array", "List")
    if kind == VideoType or isinstance(value, Video):
        return ("Text", "List", "Image")
    if kind == ImageBufferType or isinstance(value, ImageBuffer):
        return ("Text", "List")
    if kind == ld.Array or isinstance(value, np.ndarray):
        targets = ("Text", "Array", "List", "Image")
        if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
            return targets
    elif kind == ld.List or isinstance(value, list):
        targets = ("Text", "Bool", "Array", "List", "Shape")
    elif kind == ld.Any and value is None:
        return tuple(CONVERSIONS)
    elif value is not None or kind in (ld.Number, ld.Text, ld.Bool, ld.Trigger):
        targets = ("Number", "Text", "Bool", "Array", "List")
    else:
        targets = ("Text", "List") if kind == ld.Path else ("Text", "Bool", "List")

    if value is None or isinstance(value, (bool, float, np.integer, np.floating, np.bool_)):
        return targets
    supported = []
    for name in targets:
        # Keep an explicit Shape target so malformed lists report the offending input.
        if name in ("Number", "Bool", "Array") or (name == "Shape" and selected != "Shape"):
            try:
                CONVERSIONS[name](value)
            except (TypeError, ValueError, OverflowError):
                continue
        supported.append(name)
    return tuple(supported)


class Operation(ld.Node):
    """Combines two or more values from left to right once each row has a value.

    With an array among the values, the result is an array. With +, texts join end to end.
    """

    KIND = "labdag.operation"
    operation = ld.In(ld.Text, "+", choices=tuple(OPERATIONS))
    numbers = ld.Stack(minimum=2, value=ld.In(ld.Number | ld.Text | ld.Array, None))
    out = ld.Out(ld.Any)

    def update(self, ports):
        values = [entry.value for entry in self.numbers]
        if any(value is None for value in values):
            return
        try:
            self.out = functools.reduce(OPERATIONS[self.operation], values)
        except ZeroDivisionError:
            raise ValueError("Division by zero.") from None
        except ValueError:
            raise ValueError("The arrays differ in length.") from None
        except TypeError:
            raise ValueError("Text only joins text, with +.") from None


class Python(ld.Node):
    """Runs Python code when the code or an argument changes.

    The code reads the arguments as a, b, c, and so on in row order, and NumPy as np. It
    assigns its result to out.
    """

    KIND = "labdag.python"
    code = ld.In(ld.Text, "out = a", multiline=True)
    args = ld.Stack(minimum=1, value=ld.In(ld.Any))
    out = ld.Out(ld.Any)

    def update(self, ports):
        values = (row.value for row in self.args)
        scope = {"np": np} | dict(zip(ascii_lowercase, values, strict=False))
        exec(self.code, scope)
        self.out = scope.get("out")


class Round(ld.Node):
    """Rounds a number, or each item of an array, to a count of digits after the point."""

    KIND = "labdag.round"
    value = ld.In(VALUE)
    digits = ld.In(ld.Number)
    out = ld.Out(ld.Any, beside="value")

    def update(self, ports):
        self.out = np.round(self.value, int(self.digits))


class Counter(ld.Node):
    """Passes each input value through and adds the interval to the count.

    If reset fires, the count returns to zero even when a value arrives at the same time.
    """

    KIND = "labdag.counter"
    value = ld.In(ld.Any)
    value_out = ld.Out(ld.Any, like="value")
    interval = ld.In(ld.Number, 1.0)
    reset = ld.In(ld.Trigger)
    out = ld.Out(ld.Number)

    def update(self, ports):
        if "value" in ports and "reset" not in ports:
            self.out = self.sent.get("out", 0.0) + self.interval
        elif "reset" in ports or "out" not in self.sent:
            self.out = 0.0
        if "value" in ports:
            self.value_out = self.value


class Type(ld.Node):
    """Sends the name of the input's type as text."""

    KIND = "labdag.type"
    value = ld.In(ld.Any)
    out = ld.Out(ld.Text, beside="value", show_value=True)

    def update(self, ports):
        if "value" in ports:
            kind = self.graph.input_type(self, "value")
            if kind == ld.Any:
                kind = ld.value_type(self.value, None)
            self.out = kind.name if kind is not None else type(self.value).__name__


class TypeCheck(ld.Node):
    """Tests whether all inputs in use carry the same type. Zero or one input returns true."""

    KIND = "labdag.type_check"
    items = ld.Stack(value=ld.In(ld.Any))
    out = ld.Out(ld.Bool)

    def matches(self):
        kinds = set()
        for port, value in self.values.items():
            kind = self.graph.input_type(self, port)
            if kind == ld.Any:
                if value is None and not self.wired(port):
                    continue
                kind = ld.value_type(value, type(value))
            kinds.add(kind)
        return len(kinds) <= 1

    def relinked(self):
        if self.matches() != self.sent.get("out"):
            self.touch()

    def update(self, ports):
        self.out = self.matches()


class Convert(ld.Node):
    """Sends its value as a value of the chosen type."""

    KIND = "labdag.convert"
    value = ld.In(ld.Any)
    to = ld.In(ld.Text, "Number", choices=tuple(CONVERSIONS))
    out = ld.Out(ld.Any)
    # The output that feeds the value, and the type that it carries.
    source = None
    source_type = ld.Any

    def __init__(self, graph):
        super().__init__(graph)
        self.inputs["to"].choices += tuple(ld.CONVERTIBLE)

    def relinked(self):
        source = next(iter(self.graph.sources(self, "value")), None)
        kind = self.graph.resolve(*source) if source else ld.Any
        if (source, kind) == (self.source, self.source_type):
            return
        self.source, self.source_type = source, kind
        value = source[0].sent.get(source[1]) if source else None
        self.set_targets(value)

    def set_targets(self, value):
        choices = conversion_choices(self.source_type, value, self.to)
        self.set_choices("to", choices, self.to if self.to in choices else choices[0])

    def update(self, ports):
        if self.value is not None:
            self.set_targets(self.value)
            self.out = convert(self.value, self.to)


class Gate(ld.Node):
    """Opening the Gate sends each current value. Later updates go to their matching outputs."""

    KIND = "labdag.gate"
    enabled = ld.In(ld.Bool)
    items = ld.Stack(value=ld.In(ld.Any), out=ld.Out(ld.Any, like="value"))

    was_enabled = False

    def update(self, ports):
        opened = self.enabled and not self.was_enabled
        self.was_enabled = self.enabled
        if self.enabled:
            for item in self.items:
                if opened or f"{item.prefix}.value" in ports:
                    item.out = item.value


class Merge(ld.Node):
    """Forwards each updated input. Simultaneous updates follow stack order."""

    KIND = "labdag.merge"
    items = ld.Stack(value=ld.In(ld.Any))
    out = ld.Out(ld.Any)

    def update(self, ports):
        for item in self.items:
            port = f"{item.prefix}.value"
            if port in ports:
                self.emit("out", item.value, self.graph.input_type(self, port))
