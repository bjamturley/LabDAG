"""Nodes that collect values and group them."""

from __future__ import annotations

import datetime as dt
import pathlib
import sqlite3
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np

import labdag as ld
from labdag import signals, tables
from labdag.geometry import Point
from labdag.ports import EMPTY_CHOICES
from labdag.signals import SAMPLE_RATE, SignalType
from labdag.tables import (
    SQLITE_SUFFIXES,
    TABLE_SUFFIXES,
    LogColumn,
    Name,
    TablePreview,
    TableType,
    deduplicate_names,
    read_relation,
    read_table_file,
)

if TYPE_CHECKING:
    from labdag.previews import RecordView
    from labdag.ui.chart import Chart
    from labdag.ui.table_view import TableView

# Classes of cells that keep their value, so a log of them keeps its earlier rows intact.
IMMUTABLE = (np.integer, np.floating, np.bool_, dt.date, dt.time, Point)


class CollectionInput(ld.In):
    def check(self, value: object):
        if value is None or isinstance(value, np.ndarray):
            return
        if self.type != ld.List or not isinstance(value, list):
            raise ValueError(f"{self.name} expects {self.type.name} values.")


def keep_newest(collection: list | np.ndarray | None, size: float | None) -> list | np.ndarray | None:
    if size is None or collection is None:
        return collection
    values = collection if isinstance(collection, list) else np.atleast_1d(collection)
    if len(values) <= size:
        return collection
    kept = values[len(values) - int(size) :]
    return kept.copy() if isinstance(kept, np.ndarray) else kept


def make_collector(
    kind: str, wire_type: ld.DataType, element_type: ld.DataType, empty: list | np.ndarray, add: Callable
) -> type[ld.ObjectNode]:
    """Returns a node class that builds a collection from single arrivals or accepts a whole collection."""

    class Collector(ld.ObjectNode):
        KIND = kind
        value = CollectionInput(wire_type)
        append = ld.In(element_type)
        size = ld.In(ld.Number, None)
        clear = ld.In(ld.Trigger)
        out = ld.Out(wire_type, like="value", should_show_value=True)

        def __init__(self, graph: ld.Graph):
            super().__init__(graph)
            self.collected = empty.copy()
            self.last_size = None

        def find_hidden_ports(self) -> set[str]:
            return {"append", "clear"} if self.is_value_supplied else set()

        def update(self, ports: set[str]):
            is_supplied = self.is_value_supplied
            size = self.size
            should_send = (
                "out" not in self.sent
                or "value" in ports
                or size != self.last_size
                or (not is_supplied and bool(ports & {"clear", "append"}))
            )
            if not should_send:
                return
            self.last_size = size
            if size is not None and (not float(size).is_integer() or size < 0):
                raise ValueError("Size must be blank or a nonnegative whole number.")
            if not is_supplied:
                if "clear" in ports:
                    self.collected = empty.copy()
                if "append" in ports:
                    self.collected = add(self.collected, self.append)
            self.collected = keep_newest(self.collected, size)
            collection = keep_newest(self.value, size) if is_supplied else self.collected
            if isinstance(collection, np.ndarray) and wire_type == ld.List:
                collection = np.atleast_1d(collection).tolist()
            self.out = collection

    Collector.__name__ = wire_type.name
    Collector.__doc__ = (
        f"Accepts {wire_type.name} values on value. Each value on append adds to the local collection. "
        "Size keeps the newest items. Leave it blank for no cap."
    )
    return Collector


List = make_collector("labdag.list", ld.List, ld.Any, [], lambda collected, value: [*collected, value])
Array = make_collector("labdag.array", ld.Array, ld.Number, np.zeros(0), np.append)


class Record(ld.Node["RecordView"]):
    """Show and send the record from its input wire or selected JSON file.

    The figure lists each field beside its value. A field that holds a record or a list opens
    to show its parts.
    """

    KIND = "labdag.record"
    value = ld.In(ld.Record, drop_files=(".json",))
    out = ld.Out(ld.Record, like="value")

    def update(self, _ports: set[str]):
        if self.value is not None and not isinstance(self.value, dict):
            raise ValueError("Record.value expects a dictionary.")
        if self.value is not None or self.sent:
            self.out = self.value

    def make_figure(self) -> RecordView:
        from labdag.widgets import RecordView  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

        return RecordView()

    def draw(self, figure: RecordView):
        figure.display(self.out)


class TableInput(ld.In):
    def read_file(self, node: ld.Node, path: str) -> tables.Table | None:
        # Only the Table node declares this input.
        return cast("Table", node).read_path(path)

    def receive(self, value: object) -> object:
        if isinstance(value, list):
            return tables.Table.from_records(value)
        if value is not None and not isinstance(value, (tables.Table, str)):
            raise ValueError(f"{self.name} expects a table, a list of records, or a file path.")
        return value


class Table(TablePreview, ld.ObjectNode):
    """Accept a table or a list of records on value, or open a CSV, TSV, or SQLite file.

    Wire a file name to value to open successive files. Fire reload to reread the current file.
    Disconnect the wire to return to the selected file. Choose a table or view for SQLite.
    Without a value or file, each column event logs one row. Fire clear to empty the log.
    Give each column a label or use its wire type.
    """

    KIND = "labdag.table"
    value = TableInput(
        TableType.combine(ld.List, ld.Path, takes=(ld.Text,)),
        drop_files=TABLE_SUFFIXES,
    )
    reload = ld.In(ld.Trigger)
    table = Name()
    clear = ld.In(ld.Trigger)
    columns = ld.Stack(value=ld.In(ld.Any), label=ld.In(ld.Text, beside="value"))
    out = ld.Out(TableType, like="value")

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.history = {}
        self.log_id = object()
        self.cleared_rows = 0
        self.log_token = object()
        self.row_count = 0

    @property
    def is_value_supplied(self) -> bool:
        return super().is_value_supplied or "value" in self.files

    def read_path(self, path: str) -> tables.Table | None:
        table = read_table_file(path, read_sqlite=self.read_sqlite)
        if pathlib.Path(path).suffix.lower() not in SQLITE_SUFFIXES:
            self.set_choices("table", EMPTY_CHOICES, None)
        return table

    def read_sqlite(self, db: sqlite3.Connection, names: tuple[str, ...]) -> tables.Table | None:
        selected = self.table if self.table is not None and self.table in names else names[0]
        self.set_choices("table", names, selected)
        try:
            return read_relation(db, selected)
        except sqlite3.Error as error:
            self.report(f"Cannot read SQLite table or view {selected!r}: {error}")
            return None

    def find_hidden_ports(self) -> set[str]:
        path = self.value if self.is_value_wired else self.files.get("value", self.value)
        hidden = {"clear", "columns"} if self.is_value_supplied else set()
        if not isinstance(path, str) or not path:
            hidden.update(("reload", "table"))
        elif pathlib.Path(path).suffix.lower() not in SQLITE_SUFFIXES:
            hidden.add("table")
        return hidden

    def update(self, ports: set[str]):
        if isinstance(self.value, str):
            if ports & {"value", "reload", "table"} or "out" not in self.sent:
                self.out = self.read_path(self.value) if self.value else None
            return
        if self.is_value_supplied:
            if not self.is_value_wired and "value" in self.files and ports & {"table", "reload"}:
                self.graph.set_file(self, "value", self.files["value"])
            elif "value" in ports or "out" not in self.sent:
                self.out = self.value
            return
        if "clear" in ports:
            self.log_token = object()
            self.history.clear()
            self.cleared_rows += self.row_count
            self.row_count = 0
        should_append = any(entry.has_changed(ports, "value") for entry in self.columns)
        history, columns = {}, {}
        entries = self.columns
        labels = []
        for entry in entries:
            label = entry.label
            if not isinstance(label, str) or not label:
                label = self.graph.resolve(self, entry.format_port("value")).name
            labels.append(label)
        for entry, name in zip(entries, deduplicate_names(labels), strict=True):
            log = self.history.get(entry.key) or LogColumn(self.row_count)
            if should_append:
                log.append(entry.value)
            history[entry.key] = log
            columns[name] = log.take_snapshot()
        if tuple(history) != tuple(self.history):
            self.log_token = object() if not self.row_count else None
        self.history = history
        if should_append:
            self.row_count += 1
        if should_append and any(
            type(entry.value) not in (int, float, bool, str, bytes, type(None))
            and not isinstance(entry.value, IMMUTABLE)
            for entry in entries
        ):
            self.log_token = None
        self.out = tables.Table(
            columns,
            row_count=self.row_count,
            log_token=self.log_token,
            log_position=(self.log_id, self.cleared_rows),
        )

    def draw(self, figure: TableView):
        super().draw(figure)
        if not self.is_value_supplied:
            figure.scrollToBottom()


class Signal(ld.Node["Chart"]):
    """Holds a signal. The sample rate input sets the rate for sample arrays.

    The waveform shows the first channel against time in seconds.
    """

    KIND = "labdag.signal"
    value = ld.In(SignalType, drop_files=("audio",))
    sample_rate = ld.In(ld.Number, SAMPLE_RATE, is_required=True)
    out = ld.Out(SignalType, like="value")

    def update(self, ports: set[str]):
        if isinstance(self.value, signals.Signal):
            if "value" in ports or not self.sent:
                self.out = self.value
        elif self.value is not None:
            self.out = signals.Signal(self.value, self.sample_rate)
        elif self.out is not None:
            self.out = None

    def make_figure(self) -> Chart:
        from labdag.widgets import Chart  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

        return Chart(has_bars=False, has_dots=False)

    def draw(self, figure: Chart):
        from labdag.widgets import plot_waveform  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

        plot_waveform(figure, self.out)


class Bundle(ld.Node):
    """A trigger on the input sends all entries together through their value outputs."""

    KIND = "labdag.bundle"
    trigger = ld.In(ld.Trigger, place="header")
    entries = ld.Stack(value=ld.In(ld.Any), out=ld.Out(ld.Any, like="value"))

    def update(self, ports: set[str]):
        if "trigger" in ports:
            for entry in self.entries:
                entry.out = entry.value
