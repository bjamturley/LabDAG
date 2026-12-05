"""Functions that transform, test, and route values."""

import functools
import operator
from dataclasses import replace
from string import ascii_lowercase

import numpy as np
from PyQt6.QtGui import QImage

import labdag as ld
from labdag.geometry import BoxType, EllipseType, LineType, Point, PointType, Shape, ShapeType
from labdag.graph import number_text
from labdag.images import Image, ImageType, pixels
from labdag.signals import Signal, SignalType
from labdag.tables import Table, TableType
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


def absolute(value):
    """Return an exact unsigned magnitude for signed integer samples."""
    if type(value) is int:
        return abs(value)
    data = np.asarray(value)
    if data.dtype.kind == "i":
        # The unsigned representation also holds the magnitude of the most negative value.
        return np.abs(data).view(f"u{data.itemsize}")
    return np.abs(value)


UNARY_OPERATIONS = {
    "Abs": absolute,
    "√": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "floor": np.floor,
    "ceil": np.ceil,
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


def text(value):
    """Writes a value as text. A whole number has no fraction, as on a wire into a Text input."""
    return number_text(value) if isinstance(value, float) else str(value)


def listed(value):
    """Lists shape vertices, frames, samples, table rows, or collection items.

    A table row is a record. A scalar becomes a list of one item.
    """
    if isinstance(value, (Point, Shape)):
        return value.to_list()
    if isinstance(value, ImageBuffer):
        return list(value.frames)
    if isinstance(value, Signal):
        return value.samples.tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return [*value] if isinstance(value, (list, Table)) else [value]


def array(value):
    """Reads samples, pixels, x and y of each vertex, the cells of numeric columns, or numbers."""
    if isinstance(value, Signal):
        return value.samples
    if isinstance(value, QImage):
        return pixels(value)
    if isinstance(value, Point):
        return np.array([value.x, value.y])
    if isinstance(value, Shape):
        if value.other_rings:
            raise ValueError("A compound shape has several lists of points.")
        return np.array([(p.x, p.y) for p in value.to_list()]).reshape(-1, 2)
    if isinstance(value, Table):
        return np.asarray(list(value.columns.values()), float).T
    return np.atleast_1d(np.asarray(value, float))


def image(value):
    if isinstance(value, Video):
        if value.image is None:
            raise ValueError("Play the video to convert its current frame.")
        return value.image
    return Image.from_array(value)


def shape(value):
    """Reads the vertices of a shape from a list of points or the rows of an array."""
    if isinstance(value, np.ndarray):
        if value.ndim != 2 or value.shape[1] != 2:
            raise ValueError("Shape conversion requires an array with a row of x, y per point.")
        value = value.tolist()
    return Shape.from_list(value)


def point(value):
    """Reads a point from text of the form x, y, or from two numbers."""
    try:
        if isinstance(value, str):
            return Point.parse(value)
        if np.size(value) == 2:
            return Point(*np.asarray(value, float).tolist())
    except (TypeError, ValueError):
        pass
    raise ValueError("Point conversion requires two finite numbers.")


def table(value):
    """Reads rows from a list of records or one record, or columns from an array."""
    if isinstance(value, np.ndarray):
        columns = np.atleast_2d(value.T)
        return Table({f"Column {number}": cells for number, cells in enumerate(columns, 1)})
    return Table.from_records([value] if isinstance(value, dict) else value)


# The types that Convert sends, and the function that makes a value of each.
CONVERSIONS = {
    "Number": float,
    "Text": text,
    "Bool": truth,
    "Array": array,
    "List": listed,
    "Image": image,
    "Shape": shape,
    "Point": point,
    "Table": table,
}
SCALAR = ("Number", "Text", "Bool", "Array", "List")
# The targets that fit only some values of a type that offers them. A selected one stays
# listed, so a value that fails reports the reason.
STRICT = ("Shape", "Point", "Table")
GEOMETRY = (PointType, ShapeType, BoxType, EllipseType, LineType)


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
    if kind == SignalType or isinstance(value, Signal):
        return ("Text", "Array", "List")
    if kind == ImageType or isinstance(value, QImage):
        return ("Text", "Bool", "Array", "List")
    if kind == VideoType or isinstance(value, Video):
        return ("Text", "List", "Image")
    if kind == ImageBufferType or isinstance(value, ImageBuffer):
        return ("Text", "List")
    if kind == TableType or kind in GEOMETRY or isinstance(value, (Table, Point, Shape)):
        return ("Text", "Array", "List")
    checked = ("Number", "Bool", "Array")
    if kind == ld.Array or isinstance(value, np.ndarray):
        targets = ("Text", "Array", "List", "Image", "Shape", "Point", "Table")
        if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
            checked = ()
    elif kind == ld.List or isinstance(value, list):
        targets = ("Text", "Bool", "Array", "List", "Shape", "Point", "Table")
    elif kind == ld.Any and value is None:
        return tuple(CONVERSIONS)
    elif isinstance(value, (bool, float, np.integer, np.floating, np.bool_)):
        return SCALAR
    elif value is not None:
        targets = (*SCALAR, "Point", "Table")
    elif kind in (ld.Number, ld.Bool, ld.Trigger):
        return SCALAR
    elif kind == ld.Text:
        return (*SCALAR, "Point")
    elif kind == ld.Record:
        return ("Text", "Bool", "List", "Table")
    else:
        return ("Text", "List") if kind == ld.Path else ("Text", "Bool", "List")

    if value is None:
        return targets
    supported = []
    for name in targets:
        if name in checked or (name in STRICT and selected != name):
            try:
                CONVERSIONS[name](value)
            except (TypeError, ValueError, OverflowError):
                continue
        supported.append(name)
    return tuple(supported)


class Operation(ld.Node):
    """Combines its rows from left to right. With +, texts join end to end.

    Abs, √, exp, log, log10, sin, cos, tan, floor, and ceil use the first row and apply to
    each element of an array. Log is the natural log. Angles are in radians.
    Median uses all elements of a single array, or takes the median across input rows at
    each position. Empty, unwired rows are optional for median.
    A signal takes part by its samples. A result of the same layout is a signal of the same
    rate and channels.
    """

    KIND = "labdag.operation"
    operation = ld.In(ld.Text, "+", choices=(*OPERATIONS, *UNARY_OPERATIONS, "median"))
    numbers = ld.Stack(minimum=2, value=ld.In(ld.Number | ld.Text | ld.Array | SignalType, None))
    out = ld.Out(ld.Any)

    def update(self, ports):
        signals = [row.value for row in self.numbers if isinstance(row.value, Signal)]
        if len({signal.sample_rate for signal in signals}) > 1:
            raise ValueError("Signals must have the same sample rate. Resample them first.")
        result = self.result(ports)
        if result is None:
            return
        if signals and np.shape(result) == signals[0].samples.shape:
            result = replace(signals[0], samples=result)
        self.out = result

    def result(self, ports):
        """Computes the operation, or returns None while a row it needs is empty."""
        rows = self.numbers
        values = [row.value.samples if isinstance(row.value, Signal) else row.value for row in rows]
        if self.operation in UNARY_OPERATIONS:
            first = values[0]
            if first is None or (
                ports and ports.isdisjoint(("operation", "numbers", f"{rows[0].prefix}.value"))
            ):
                return None
            if isinstance(first, str):
                raise ValueError(f"{self.operation} requires a number or an array.")
            with np.errstate(divide="raise", invalid="raise"):
                result = UNARY_OPERATIONS[self.operation](first)
            return np.asarray(result) if isinstance(first, np.ndarray) else result
        if self.operation == "median":
            values = [
                value
                for row, value in zip(rows, values, strict=True)
                if value is not None or self.wired(f"{row.prefix}.value")
            ]
            if not values or any(value is None for value in values):
                return None
            if len(values) > 1:
                return np.median(np.broadcast_arrays(*values), axis=0)
            return np.median(values[0]) if np.size(values[0]) else None
        if any(value is None for value in values):
            return None
        try:
            return functools.reduce(OPERATIONS[self.operation], values)
        except ZeroDivisionError:
            raise ValueError("Division by zero.") from None
        except ValueError:
            raise ValueError("The arrays differ in length.") from None
        except TypeError:
            raise ValueError("Text only joins text, with +.") from None


def argument_name(index):
    return ascii_lowercase[index] if index < len(ascii_lowercase) else f"arg{index + 1}"


class Python(ld.Node):
    """Runs Python code when the code or an argument changes.

    Each input shows its name in the code. Row order sets the names from a through z,
    then arg27, arg28, and so on. Use np for NumPy and assign the result to out.
    """

    KIND = "labdag.python"
    code = ld.In(ld.Text, "out = a", multiline=True)
    args = ld.Stack(minimum=1, value=ld.In(ld.Any, row_label=argument_name))
    out = ld.Out(ld.Any, show_label=True)

    def update(self, ports):
        scope = {"np": np} | {argument_name(i): row.value for i, row in enumerate(self.args)}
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
    """Sends its value as a value of the chosen type. The choices follow the value.

    Array reads signal samples, image pixels, the x and y of a point or of each vertex, and
    the cells of numeric table columns. List holds signal samples, array items, shape vertices,
    buffer frames, or one record per table row. Table takes a list of records, one record, or
    the columns of an array. Point takes text of the form x, y, or two numbers. Shape takes a
    list of points or an array of x, y rows.
    """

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
    """Forwards each enabled input. Opening the Gate sends each current value.

    While open, the Gate forwards each updated value to its matching output.
    """

    KIND = "labdag.gate"
    enabled = ld.In(ld.Bool)
    out = ld.Out(ld.Bool, beside="enabled")
    items = ld.Stack(value=ld.In(ld.Any), out=ld.Out(ld.Any, like="value"))

    was_enabled = False

    def update(self, ports):
        opened = self.enabled and not self.was_enabled
        self.was_enabled = self.enabled
        if "enabled" in ports:
            self.out = self.enabled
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
