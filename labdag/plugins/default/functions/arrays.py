"""Functions for arrays and lists."""

from __future__ import annotations

from collections.abc import Callable
from itertools import chain

import numpy as np

import labdag as ld
from labdag.tables import Name, Table, TableType

COLLECTION = ld.Array | ld.List
SEQUENCE = COLLECTION | TableType


def sequence(value: object) -> list | Table | np.ndarray:
    """Treat a scalar array as one item and a table as a sequence of rows."""
    if isinstance(value, list | Table):
        return value
    if isinstance(value, np.ndarray):
        return np.atleast_1d(value)
    raise ValueError("Expected a list, array, or table.")


def function(
    kind_id: str,
    name: str,
    kind: ld.DataType,
    apply: Callable,
    summary: str,
    *,
    accepts: ld.DataType = COLLECTION,
    numeric: bool = False,
    filled: bool = False,
) -> type[ld.Node]:
    """Builds a collection function. Numeric functions reduce all elements."""

    class Function(ld.Node):
        KIND = kind_id
        array = ld.In(accepts, is_required=True)
        out = ld.Out(kind, like="array" if kind == ld.Any else None)

        def update(self, _ports: set[str]) -> None:
            values = sequence(self.array)
            if numeric and isinstance(values, list):
                values = np.asarray(values)
                if values.dtype.kind not in "biuf":
                    raise ValueError(f"{name} expects a list of numbers.")
            if filled and isinstance(values, np.ndarray) and not values.size:
                return
            result = apply(values)
            self.out = float(result) if kind == ld.Number else result

    Function.__name__ = name
    Function.__doc__ = summary
    return Function


Length = function(
    "labdag.length",
    "Length",
    ld.Number,
    lambda values: values.size if isinstance(values, np.ndarray) else len(values),
    "Counts table rows, top-level list items, or all elements of an array.",
    accepts=SEQUENCE,
)


class Iterator(ld.Node):
    """Iterate over list items, array rows, table rows, or record fields in Python order.

    For a record, key sends each field name and value sends its matching cell. Connect two
    Iterators to walk a table row by row, then field by field. Step advances once per trigger.
    Disable to pause. Loop repeats the input. A new input starts at the first item.
    """

    KIND = "labdag.iterator"
    items = ld.In(SEQUENCE | ld.Record)
    enabled = ld.In(ld.Bool, default=True)
    loop = ld.In(ld.Bool)
    step = ld.In(ld.Bool)
    trigger = ld.In(ld.Trigger, place="header")
    out = ld.Out(ld.Any)
    key = ld.Out(ld.Any)
    value = ld.Out(ld.Any)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.index = 0

    def hidden_ports(self) -> set[str]:
        hidden = {"out"} if isinstance(self.items, dict) else {"key", "value"}
        if not self.step:
            hidden.add("trigger")
        return hidden

    def start(self):
        self.touch()

    def update(self, ports: set[str]):
        if "items" in ports:
            self.index = 0
        items = self.items
        if not self.enabled or items is None:
            return
        if "trigger" not in ports if self.step else ports == {"trigger"}:
            return
        keys = list(items) if isinstance(items, dict) else None
        rows = list(items.values()) if isinstance(items, dict) else sequence(items)
        if self.index >= len(rows) and self.loop:
            self.index = 0
        while self.index < len(rows):
            item = rows[self.index]
            if keys is not None:
                self.value = item
                self.key = keys[self.index]
            else:
                self.out = item
            self.index += 1
            if self.step:
                return
            yield
        if self.loop and len(rows):
            # The next pass starts in the next flush.
            self.graph.queue(self.touch, self, should_defer=True)


class Get(ld.Node):
    """Read a list item, array row, table row, or record field.

    Negative indexes count from the end. Field offers the text names of a record.
    """

    KIND = "labdag.get"
    array = ld.In(SEQUENCE | ld.Record)
    index = ld.In(ld.Number)
    field = Name()
    out = ld.Out(ld.Any)

    def hidden_ports(self) -> set[str]:
        return {"index"} if isinstance(self.array, dict) else {"field"}

    def update(self, _ports: set[str]):
        if isinstance(self.array, dict):
            names = tuple(name for name in self.array if isinstance(name, str))
            chosen = names[0] if names and self.field is None else self.field
            self.set_choices("field", names or ("",), chosen)
            if names:
                if self.field not in names:
                    raise ValueError(f"Unknown field {self.field!r}.")
                self.out = self.array[self.field]
        elif self.array is not None and self.index is not None:
            values = sequence(self.array)
            if -len(values) <= self.index < len(values):
                self.out = values[int(self.index)]


class Slice(ld.Node):
    """Sends `count` items from `first`. A negative `first` counts from the end."""

    KIND = "labdag.slice"
    array = ld.In(SEQUENCE, is_required=True)
    first = ld.In(ld.Number, is_required=True)
    count = ld.In(ld.Number, 1.0, is_required=True)
    out = ld.Out(ld.Any, like="array")

    def update(self, _ports: set[str]):
        values = sequence(self.array)
        first, _, _ = slice(int(self.first), None).indices(len(values))
        self.out = values[first : first + max(int(self.count), 0)]


class Pop(ld.Node):
    """Sends the last item and the remaining list or array."""

    KIND = "labdag.pop"
    array = ld.In(COLLECTION, is_required=True)
    item = ld.Out(ld.Any)
    rest = ld.Out(ld.Any, like="array")

    def update(self, _ports: set[str]):
        values = sequence(self.array)
        if len(values):
            self.item = values[-1]
            self.rest = values[:-1]


class Join(ld.Node):
    """Joins the stack in order. A list input makes the result a list."""

    KIND = "labdag.join"
    arrays = ld.Stack(array=ld.In(COLLECTION))
    out = ld.Out(ld.Any)

    def update(self, _ports: set[str]):
        blocks = [sequence(entry.array) for entry in self.arrays if entry.array is not None]
        if any(isinstance(block, list) for block in blocks):
            self.out = list(chain.from_iterable(blocks))
        else:
            self.out = np.concatenate(blocks) if blocks else np.empty(0)


Sort = function(
    "labdag.sort_array",
    "Sort",
    ld.Any,
    lambda values: sorted(values) if isinstance(values, list) else np.sort(values),
    "Sorts comparable list items or sorts an array along its last axis.",
)
Reverse = function(
    "labdag.reverse",
    "Reverse",
    ld.Any,
    lambda values: values[::-1],
    "Reverses list items or array rows.",
)
Sum = function("labdag.sum", "Sum", ld.Number, np.sum, "Sums numeric elements.", numeric=True)
Mean = function(
    "labdag.mean",
    "Mean",
    ld.Number,
    np.mean,
    "Averages numeric elements.",
    numeric=True,
    filled=True,
)
