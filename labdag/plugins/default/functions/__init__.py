"""Functions that transform, test, and route values."""

import functools
import operator
from collections.abc import Callable
from dataclasses import replace
from string import ascii_lowercase

import numpy as np

import labdag as ld
from labdag.geometry import POINT_DIMENSIONS, BoxType, EllipseType, LineType, Point, PointType, Shape, ShapeType
from labdag.signals import Signal, SignalType
from labdag.tables import Table, TableType
from labdag.types import MATRIX_DIMENSIONS, NUMERIC_DTYPE_KINDS, find_converters, find_registered_type, format_number

# Each operation takes two operands of the types that it supports.
OPERATIONS: dict[str, Callable[..., object]] = {
    "+": operator.add,
    "−": operator.sub,
    "×": operator.mul,
    "÷": operator.truediv,
    "^": operator.pow,
    "mod": operator.mod,
    "min": np.minimum,
    "max": np.maximum,
}


def take_absolute(value: object) -> object:
    """Returns an exact unsigned magnitude for signed integer samples."""
    if type(value) is int:
        return abs(value)
    elements = np.asarray(value)
    if elements.dtype.kind == "i":
        # The unsigned representation also holds the magnitude of the most negative value.
        return np.abs(elements).view(f"u{elements.itemsize}")
    return np.abs(value)


UNARY_OPERATIONS = {
    "Abs": take_absolute,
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


def to_bool(value: object) -> bool:
    """Reads a truth value. Text holds the word true or the word false, in any case."""
    if not isinstance(value, str):
        return bool(value)
    if value.lower() not in ("true", "false"):
        raise ValueError(f"{value!r} is neither true nor false.")
    return value.lower() == "true"


def to_text(value: object) -> str:
    """Writes a value as text. A whole number takes integer form, as on a wire into a Text input."""
    return format_number(value) if isinstance(value, float) else str(value)


def to_list(value: object) -> list:
    """Lists shape vertices, frames, samples, table rows, or collection items.

    A table row is a record. A scalar becomes a list of one item.
    """
    if isinstance(value, (Point, Shape)):
        return value.to_list()
    if isinstance(value, Signal):
        return value.samples.tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return [*value] if isinstance(value, (list, Table)) else [value]


def to_array(value: object) -> np.ndarray:
    """Reads samples, pixels, x and y of each vertex, the cells of numeric columns, or numbers."""
    if isinstance(value, Signal):
        return value.samples
    if isinstance(value, Point):
        return np.array([value.x, value.y])
    if isinstance(value, Shape):
        if value.other_rings:
            raise ValueError("A compound shape has several lists of points.")
        return np.array([(vertex.x, vertex.y) for vertex in value.trace_outline()]).reshape(-1, POINT_DIMENSIONS)
    if isinstance(value, Table):
        return np.asarray(list(value.columns.values()), float).T
    return np.atleast_1d(np.asarray(value, float))


def to_shape(value: object) -> Shape:
    """Reads the vertices of a shape from a list of points or the rows of an array."""
    if isinstance(value, np.ndarray):
        if value.ndim != MATRIX_DIMENSIONS or value.shape[1] != POINT_DIMENSIONS:
            raise ValueError("Shape conversion requires an array with a row of x, y per point.")
        value = value.tolist()
    return Shape.from_list(value)


def to_point(value: object) -> Point:
    """Reads a point from text of the form x, y, or from two numbers."""
    try:
        if isinstance(value, str):
            return Point.parse(value)
        if np.size(value) == POINT_DIMENSIONS:
            return Point(*np.asarray(value, float).tolist())
    except (TypeError, ValueError):
        pass
    raise ValueError("Point conversion requires two finite numbers.")


def to_table(value: object) -> Table:
    """Reads rows from a list of records or one record, or columns from an array."""
    if isinstance(value, np.ndarray):
        columns = np.atleast_2d(value.T)
        return Table({f"Column {number}": cells for number, cells in enumerate(columns, 1)})
    return Table.from_records(value if isinstance(value, list) else [value])


# Convert offers a target when its source type has a registered conversion.
SCALARS = (ld.Number, ld.Text, ld.Bool, ld.Trigger)
GEOMETRY = (PointType, ShapeType, BoxType, EllipseType, LineType)
TARGET_ORDER = ("Number", "Text", "Bool", "Array", "List", "Image", "Shape", "Point", "Table")
ld.register_converter(ld.Number, float, SCALARS)
ld.register_converter(ld.Text, to_text)
ld.register_converter(ld.Bool, to_bool, (*SCALARS, ld.List, ld.Record))
ld.register_converter(ld.Array, to_array, (*SCALARS, ld.Array, ld.List, SignalType, TableType, *GEOMETRY))
ld.register_converter(ld.List, to_list)
ld.register_converter(ShapeType, to_shape, (ld.Array, ld.List))
ld.register_converter(PointType, to_point, (ld.Array, ld.List, ld.Text))
ld.register_converter(TableType, to_table, (ld.Array, ld.List, ld.Record))


def list_targets(wire_type: ld.DataType, value: object, selected: str | None = None) -> tuple[str, ...]:
    """Lists registered targets and checks value-dependent built-in conversions."""
    source = ld.find_value_type(value) if wire_type is ld.Any else wire_type
    choices = find_converters(None if source is ld.Any and value is None else source)
    ordered = [name for name in TARGET_ORDER if name in choices]
    ordered.extend(sorted(choices.keys() - TARGET_ORDER))
    if value is None:
        return tuple(ordered)
    checked = set()
    if source is ld.Text:
        checked.update((float, to_bool, to_array))
    elif source is ld.List or (
        source is ld.Array and not (isinstance(value, np.ndarray) and value.dtype.kind in NUMERIC_DTYPE_KINDS)
    ):
        checked.add(to_array)
    if source in (ld.Array, ld.List, ld.Text):
        checked.update((to_shape, to_point, to_table))
    supported = []
    for name in ordered:
        convert = choices[name]
        if convert in checked and (convert not in (to_shape, to_point, to_table) or selected != name):
            try:
                convert(value)
            except (TypeError, ValueError, OverflowError):
                continue
        supported.append(name)
    return tuple(supported)


class Operation(ld.Node):
    """Combines the operands in row order. With +, texts join end to end.

    Abs, √, exp, log, log10, sin, cos, tan, floor, and ceil use the first operand and apply to
    each element of an array. Log is the natural log. Angles are in radians.
    Median uses all elements of a single array, or takes the median across operands at
    each position. Median skips empty, unwired operands.
    A signal takes part by its samples. A result of the same layout is a signal of the same
    rate and channels.
    """

    KIND = "labdag.operation"
    operation = ld.In(ld.Text, "+", choices=(*OPERATIONS, *UNARY_OPERATIONS, "median"), is_required=True)
    operands = ld.Stack(minimum=2, value=ld.In(ld.Number | ld.Text | ld.Array | SignalType, None))
    out = ld.Out(ld.Any)

    def update(self, ports: set[str]):
        signals = [entry.value for entry in self.operands if isinstance(entry.value, Signal)]
        if len({signal.sample_rate for signal in signals}) > 1:
            raise ValueError("Signals must have the same sample rate. Resample them first.")
        value = self.compute(ports)
        if value is None:
            return
        if signals and np.shape(value) == signals[0].samples.shape:
            value = replace(signals[0], samples=value)
        self.out = value

    def compute(self, ports: set[str]) -> object:
        """Computes the operation, or returns None while an operand it needs is empty."""
        entries = self.operands
        values = [entry.value.samples if isinstance(entry.value, Signal) else entry.value for entry in entries]
        if self.operation in UNARY_OPERATIONS:
            first = values[0]
            if first is None or (
                ports and not ports & {"operation", "operands"} and not entries[0].has_changed(ports, "value")
            ):
                return None
            if isinstance(first, str):
                raise ValueError(f"{self.operation} requires a number or an array.")
            with np.errstate(divide="raise", invalid="raise"):
                applied = UNARY_OPERATIONS[self.operation](first)
            return np.asarray(applied) if isinstance(first, np.ndarray) else applied
        if self.operation == "median":
            values = [
                value
                for entry, value in zip(entries, values, strict=True)
                if value is not None or entry.is_wired("value")
            ]
            if not values or any(value is None for value in values):
                return None
            arrays = [np.asarray(value) for value in values]
            if len(arrays) > 1:
                return np.median(np.broadcast_arrays(*arrays), axis=0)
            return np.median(arrays[0]) if arrays[0].size else None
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


def name_argument(index: int) -> str:
    """Returns the name of the argument in the row at index."""
    return ascii_lowercase[index] if index < len(ascii_lowercase) else f"arg{index + 1}"


class Python(ld.Node):
    """Runs Python code when the code or an argument changes.

    Each input shows its name in the code. Row order sets the names from a through z,
    then arg27, arg28, and so on. Use np for NumPy and assign the result to out.
    """

    KIND = "labdag.python"
    code = ld.In(ld.Text, "out = a", is_multiline=True, is_required=True)
    arguments = ld.Stack(minimum=1, value=ld.In(ld.Any, row_label=name_argument))
    out = ld.Out(ld.Any, should_show_label=True)

    def update(self, _ports: set[str]):
        scope = {"np": np} | {name_argument(i): entry.value for i, entry in enumerate(self.arguments)}
        exec(self.code, scope)  # noqa: S102 - The Python node runs the user-authored code in this graph.
        if "out" not in scope:
            raise ValueError("Assign the result to out.")
        self.out = scope["out"]


class Round(ld.Node):
    """Rounds a number, or each item of an array, to a count of digits after the point."""

    KIND = "labdag.round"
    value = ld.In(ld.Number | ld.Array, is_required=True)
    digits = ld.In(ld.Number, is_required=True)
    out = ld.Out(ld.Any, beside="value")

    def update(self, _ports: set[str]):
        self.out = np.round(self.value, int(self.digits))


class Counter(ld.Node):
    """Passes each input value through and adds the interval to the count.

    If reset fires, the count returns to zero even when a value arrives at the same time.
    """

    KIND = "labdag.counter"
    value = ld.In(ld.Any)
    value_out = ld.Out(ld.Any, like="value")
    interval = ld.In(ld.Number, 1.0, is_required=True)
    reset = ld.In(ld.Trigger)
    out = ld.Out(ld.Number)

    def update(self, ports: set[str]):
        if "value" in ports and "reset" not in ports:
            self.out = (self.out or 0.0) + self.interval
        elif "reset" in ports or "out" not in self.sent:
            self.out = 0.0
        if "value" in ports:
            self.value_out = self.value


class Type(ld.Node):
    """Sends the name of the input's type as text."""

    KIND = "labdag.type"
    value = ld.In(ld.Any)
    out = ld.Out(ld.Text, beside="value", should_show_value=True)

    def update(self, ports: set[str]):
        if "value" in ports:
            wire_type = self.graph.resolve_input_type(self, "value")
            if wire_type == ld.Any:
                wire_type = ld.find_value_type(self.value, None)
            self.out = wire_type.name if wire_type is not None else type(self.value).__name__


class TypeCheck(ld.Node):
    """Tests whether all inputs in use carry the same type. Zero or one input returns true."""

    KIND = "labdag.type_check"
    entries = ld.Stack(value=ld.In(ld.Any))
    out = ld.Out(ld.Bool)

    def is_uniform(self) -> bool:
        wire_types = set()
        for port, value in self.values.items():
            wire_type = self.graph.resolve_input_type(self, port)
            if wire_type == ld.Any:
                if value is None and not self.is_wired(port):
                    continue
                wire_type = ld.find_value_type(value, type(value))
            wire_types.add(wire_type)
        return len(wire_types) <= 1

    def rewired(self):
        if self.is_uniform() != self.out:
            self.touch()

    def update(self, _ports: set[str]):
        self.out = self.is_uniform()


class Convert(ld.Node):
    """Sends its value as a value of the chosen type. The choices follow the value.

    Array reads signal samples, image pixels, the x and y of a point or of each vertex, and
    the cells of numeric table columns. List holds signal samples, array items, shape vertices,
    buffer frames, or one record per table row. Table takes a list of records, one record, or
    the columns of an array. Point takes text of the form x, y, or two numbers. Shape takes a
    list of points or an array of x, y rows.
    """

    KIND = "labdag.convert"
    value = ld.In(ld.Any, is_required=True)
    to = ld.In(ld.Text, "Number", is_required=True)
    out = ld.Out(ld.Any)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.source = None
        self.source_type = ld.Any
        self.inputs["to"].choices = tuple(find_converters())

    def rewired(self):
        source = next(iter(self.graph.find_sources(self, "value")), None)
        wire_type = self.graph.resolve(*source) if source else ld.Any
        if (source, wire_type) == (self.source, self.source_type):
            return
        self.source, self.source_type = source, wire_type
        value = source[0].sent.get(source[1]) if source else None
        self.set_targets(wire_type, value)

    def set_targets(self, wire_type: ld.DataType, value: object):
        choices = list_targets(wire_type, value, self.to)
        self.set_choices("to", choices, self.to if self.to in choices else choices[0])

    def update(self, _ports: set[str]):
        source = self.graph.resolve_input_type(self, "value")
        if source is ld.Any:
            source = ld.find_value_type(self.value)
        self.set_targets(source, self.value)
        convert = find_converters(source)[self.to]
        self.emit("out", convert(self.value), find_registered_type(self.to))


class Gate(ld.Node):
    """Forwards each enabled input. Opening the Gate sends each current value.

    While open, the Gate forwards each updated value to its matching output.
    """

    KIND = "labdag.gate"
    enabled = ld.In(ld.Bool)
    out = ld.Out(ld.Bool, beside="enabled")
    entries = ld.Stack(value=ld.In(ld.Any), out=ld.Out(ld.Any, like="value"))

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.is_open = False

    def update(self, ports: set[str]):
        has_opened = self.enabled and not self.is_open
        self.is_open = self.enabled
        if "enabled" in ports:
            self.out = self.enabled
        if self.enabled:
            for entry in self.entries:
                if has_opened or entry.has_changed(ports, "value"):
                    entry.out = entry.value


class Merge(ld.Node):
    """Forwards each updated input. Simultaneous updates follow stack order."""

    KIND = "labdag.merge"
    entries = ld.Stack(value=ld.In(ld.Any))
    out = ld.Out(ld.Any)

    def update(self, ports: set[str]):
        for entry in self.entries:
            if entry.has_changed(ports, "value"):
                self.emit("out", entry.value, entry.resolve_input_type("value"))
