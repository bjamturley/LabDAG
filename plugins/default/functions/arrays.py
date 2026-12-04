"""Functions for arrays and lists."""

from itertools import chain

import numpy as np

import labdag as ld
from labdag.tables import Table, TableType

COLLECTION = ld.Array | ld.List
SEQUENCE = COLLECTION | TableType


def sequence(value):
    """Treat a scalar array as one item and a table as a sequence of rows."""
    if isinstance(value, list | Table):
        return value
    if isinstance(value, np.ndarray):
        return np.atleast_1d(value)
    raise ValueError("Expected a list, array, or table.")


def function(name, kind, apply, summary, *, accepts=COLLECTION, numeric=False, filled=False):
    """Builds a collection function. Numeric functions reduce all elements."""

    class Function(ld.Node):
        array = ld.In(accepts)
        out = ld.Out(kind, like="array" if kind == ld.Any else None)

        def update(self, ports):
            if self.array is None:
                return
            values = sequence(self.array)
            if numeric and isinstance(values, list):
                values = np.asarray(values)
                if values.dtype.kind not in "biuf":
                    raise ValueError(f"{name} expects a list of numbers.")
            if filled and not values.size:
                return
            result = apply(values)
            self.out = float(result) if kind == ld.Number else result

    Function.__name__ = name
    Function.__doc__ = summary
    return Function


Length = function(
    "Length",
    ld.Number,
    lambda values: values.size if isinstance(values, np.ndarray) else len(values),
    "Counts table rows, top-level list items, or all elements of an array.",
    accepts=SEQUENCE,
)


class Iterator(ld.Node):
    """Iterate over list items, array rows, table rows, or dict keys in Python order.

    For a dict, key sends each field name and value sends its matching cell. Connect two Iterators
    to walk a table row by row, then field by field. Step advances once per trigger.
    Disable to pause. Loop repeats the input. A new input starts at the first item.
    """

    items = ld.In(SEQUENCE, python_types=(dict,))
    enabled = ld.In(ld.Bool, True)
    loop = ld.In(ld.Bool)
    step = ld.In(ld.Bool)
    trigger = ld.In(ld.Trigger)
    out = ld.Out(ld.Any)
    key = ld.Out(ld.Any)
    value = ld.Out(ld.Any)

    index = 0
    continuation = None

    def hidden_ports(self):
        hidden = {"out"} if isinstance(self.items, dict) else {"key", "value"}
        if not self.step:
            hidden.add("trigger")
        return hidden

    def start(self):
        self.graph.touch(self)

    def stop(self):
        self.continuation = None

    def update(self, ports):
        if "items" in ports:
            self.index = 0
            self.cursor = None
            self.continuation = None
        items = self.items
        if not self.enabled or items is None:
            self.continuation = None
            return
        if self.step:
            self.continuation = None
            if "trigger" not in ports:
                return
        elif self.continuation is not None or ports == {"trigger"}:
            return

        if not isinstance(items, dict):
            items = sequence(items)
        if self.index >= len(items) and self.loop:
            self.index = 0
        if self.index >= len(items):
            return
        if self.index == 0:
            self.cursor = iter(items)
        item = next(self.cursor)
        if isinstance(items, dict):
            self.value = items[item]
            self.key = item
        else:
            self.out = item
        self.index += 1
        if self.step or (self.index == len(items) and not self.loop):
            return

        def advance():
            self.continuation = None
            self.graph.touch(self)

        self.continuation = advance
        self.graph.queue(
            advance,
            self,
            active=lambda: self.continuation is advance,
            depth_first=True,
            next_flush=self.index == len(items),
        )


class Get(ld.Node):
    """Read a list item, array row, or table row. Negative indices count from the end."""

    array = ld.In(SEQUENCE)
    index = ld.In(ld.Number)
    out = ld.Out(ld.Any)

    def update(self, ports):
        if self.array is not None:
            values = sequence(self.array)
            if -len(values) <= self.index < len(values):
                self.out = values[int(self.index)]


class Slice(ld.Node):
    """Sends `count` items from `first`. A negative `first` counts from the end."""

    array = ld.In(SEQUENCE)
    first = ld.In(ld.Number)
    count = ld.In(ld.Number, 1.0)
    out = ld.Out(ld.Any, like="array")

    def update(self, ports):
        if self.array is not None:
            values = sequence(self.array)
            first, _, _ = slice(int(self.first), None).indices(len(values))
            self.out = values[first : first + max(int(self.count), 0)]


class Pop(ld.Node):
    """Sends the last item and the remaining list or array."""

    array = ld.In(COLLECTION)
    item = ld.Out(ld.Any)
    rest = ld.Out(ld.Any, like="array")

    def update(self, ports):
        if self.array is not None:
            values = sequence(self.array)
            if len(values):
                self.item = values[-1]
                self.rest = values[:-1]


class Join(ld.Node):
    """Joins the stack in order. A list input makes the result a list."""

    arrays = ld.Stack(array=ld.In(COLLECTION))
    out = ld.Out(ld.Any)

    def update(self, ports):
        blocks = [sequence(entry.array) for entry in self.arrays if entry.array is not None]
        if any(isinstance(block, list) for block in blocks):
            self.out = list(chain.from_iterable(blocks))
        else:
            self.out = np.concatenate(blocks) if blocks else np.empty(0)


Sort = function(
    "Sort",
    ld.Any,
    lambda values: sorted(values) if isinstance(values, list) else np.sort(values),
    "Sorts comparable list items or sorts an array along its last axis.",
)
Reverse = function(
    "Reverse", ld.Any, lambda values: values[::-1], "Reverses list items or array rows."
)
Sum = function("Sum", ld.Number, np.sum, "Sums numeric elements.", numeric=True)
Mean = function("Mean", ld.Number, np.mean, "Averages numeric elements.", numeric=True, filled=True)
