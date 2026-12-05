"""Nodes that collect values and group them."""

import sqlite3
from dataclasses import replace
from pathlib import Path

import numpy as np

import labdag as ld
from labdag.images import Image as ImageValue
from labdag.images import ImagePreview, ImageType
from labdag.preview import RecordView
from labdag.signals import SAMPLE_RATE, SignalType
from labdag.signals import Signal as SignalValue
from labdag.tables import (
    SQLITE_SUFFIXES,
    TABLE_SUFFIXES,
    Name,
    TablePreview,
    TableType,
    column_labels,
    distinct_names,
    labeled_columns,
    read_relation,
    read_table_file,
)
from labdag.tables import Table as TableValue
from labdag.video import GraphicsNode, ImageBufferType, VideoType, animated_file, check_frame_rate
from labdag.video import ImageBuffer as BufferValue

from .functions.arrays import sequence


class CollectionInput(ld.In):
    def check(self, value):
        if value is None or isinstance(value, np.ndarray):
            return
        if self.type != ld.List or not isinstance(value, list):
            raise ValueError(f"{self.name} expects {self.type.name} values.")


def newest(collection, size):
    if size is None or collection is None:
        return collection
    values = sequence(collection)
    if len(values) <= size:
        return collection
    kept = values[len(values) - int(size) :]
    return kept.copy() if isinstance(kept, np.ndarray) else kept


def collector(kind_id, kind, item_type, empty, add):
    """Builds a collection from individual arrivals or accepts a whole collection."""

    class Collector(ld.ObjectNode):
        KIND = kind_id
        value = CollectionInput(kind)
        append = ld.In(item_type)
        size = ld.In(ld.Number, None)
        clear = ld.In(ld.Trigger)
        out = ld.Out(kind, like="value", show_value=True)
        items = empty
        last_size = None

        def hidden_ports(self):
            return {"append", "clear"} if self.uses_value else set()

        def update(self, ports):
            supplied = self.uses_value
            size = self.size
            changed = (
                "out" not in self.sent
                or "value" in ports
                or size != self.last_size
                or (not supplied and bool(ports & {"clear", "append"}))
            )
            if not changed:
                return
            self.last_size = size
            if size is not None and (not float(size).is_integer() or size < 0):
                raise ValueError("Size must be blank or a nonnegative whole number.")
            if not supplied:
                if "clear" in ports:
                    self.items = empty
                if "append" in ports:
                    self.items = add(self.items, self.append)
            self.items = newest(self.items, size)
            collection = newest(self.value, size) if supplied else self.items
            if isinstance(collection, np.ndarray) and kind == ld.List:
                collection = sequence(collection).tolist()
            self.out = collection

    Collector.__name__ = kind.name
    Collector.__doc__ = (
        f"Accepts {kind.name} values on value. Each value on append adds to the local collection. "
        "Size keeps the newest items. Leave it blank for no cap."
    )
    return Collector


List = collector("labdag.list", ld.List, ld.Any, [], lambda items, value: [*items, value])
Array = collector("labdag.array", ld.Array, ld.Number, np.zeros(0), np.append)


class Record(ld.Node):
    """Show and send the record from its input wire or selected JSON file.

    The figure lists each field beside its value. A field that holds a record or a list opens
    to show its parts.
    """

    KIND = "labdag.record"
    value = ld.In(ld.Record, drop_files=(".json",))
    out = ld.Out(ld.Record, like="value")

    def update(self, ports):
        if self.value is not None and not isinstance(self.value, dict):
            raise ValueError("Record.value expects a dictionary.")
        if self.value is not None or self.sent:
            self.out = self.value

    def figure(self):
        return RecordView()

    def draw(self, figure):
        figure.display(self.sent.get("out"))


class TableInput(ld.In):
    def read_file(self, node, path):
        return node.read_path(path)

    def receive(self, value):
        if isinstance(value, list):
            return TableValue.from_records(value)
        if value is not None and not isinstance(value, (TableValue, str)):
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
        replace(
            TableType,
            name="Table or List or Path",
            takes=(TableType, ld.List, ld.Path, ld.Text),
            is_union=True,
        ),
        drop_files=TABLE_SUFFIXES,
    )
    reload = ld.In(ld.Trigger)
    table = Name()
    clear = ld.In(ld.Trigger)
    columns = labeled_columns()
    out = ld.Out(TableType, like="value")

    def __init__(self, graph):
        super().__init__(graph)
        self.history = {}
        self.log_id = object()
        self.cleared_rows = 0
        self.log_token = object()
        self.row_count = 0

    @property
    def uses_value(self):
        return super().uses_value or "value" in self.files

    def read_path(self, path):
        table = read_table_file(path, read_sqlite=self.read_sqlite)
        if Path(path).suffix.lower() not in SQLITE_SUFFIXES:
            self.set_choices("table", ("",), None)
        return table

    def read_sqlite(self, db, names):
        selected = self.table if self.table in names else names[0]
        self.set_choices("table", names, selected)
        try:
            return read_relation(db, selected)
        except sqlite3.Error as error:
            self.report(f"Cannot read SQLite table or view {selected!r}: {error}")
            return None

    def hidden_ports(self):
        path = self.value if self.value_wired else self.files.get("value", self.value)
        hidden = {"clear", "columns"} if self.uses_value else set()
        if not isinstance(path, str) or not path:
            hidden.update(("reload", "table"))
        elif Path(path).suffix.lower() not in SQLITE_SUFFIXES:
            hidden.add("table")
        return hidden

    def update(self, ports):
        if isinstance(self.value, str):
            if ports & {"value", "reload", "table"} or "out" not in self.sent:
                self.out = self.read_path(self.value) if self.value else None
            return
        if self.uses_value:
            if not self.value_wired and "value" in self.files and ports & {"table", "reload"}:
                self.graph.set_file(self, "value", self.files["value"])
            elif "value" in ports or "out" not in self.sent:
                self.out = self.value
            return
        if "clear" in ports:
            self.log_token = object()
            self.history.clear()
            self.cleared_rows += self.row_count
            self.row_count = 0
        append = any(port.endswith(".value") for port in ports)
        history, columns = {}, {}
        entries = self.columns
        for entry, name in zip(entries, distinct_names(column_labels(entries)), strict=True):
            cells = self.history.get(entry.prefix)
            if cells is None:
                cells = [None] * self.row_count
            if append:
                cells.append(entry.value)
            history[entry.prefix] = columns[name] = cells
        if tuple(history) != tuple(self.history):
            self.log_token = object() if not self.row_count else None
        self.history = history
        if append:
            self.row_count += 1
        if append and any(
            type(entry.value) not in (int, float, bool, str, bytes, type(None))
            and not isinstance(entry.value, np.integer | np.floating | np.bool_)
            for entry in entries
        ):
            self.log_token = None
        self.out = TableValue(
            columns,
            row_count=self.row_count,
            log_token=self.log_token,
            log_position=(self.log_id, self.cleared_rows),
        )

    def draw(self, figure):
        super().draw(figure)
        if not self.uses_value:
            figure.scrollToBottom()


class Image(ImagePreview, ld.Node):
    """Shows and sends the image from its input wire or selected file."""

    KIND = "labdag.image"
    value = ld.In(ImageType, drop_files=("image",))
    out = ld.Out(ImageType, like="value")

    def update(self, ports):
        if self.value is not None or self.sent:
            self.out = self.value


class ImageBuffer(ld.Node):
    """Keeps the latest images in arrival order. Capacity sets the maximum frame count.

    Each image sends a snapshot, even before the buffer fills. FPS sets the playback and
    export rate. A clear trigger empties the buffer.
    """

    KIND = "labdag.image_buffer"
    image = ld.In(ImageType)
    capacity = ld.In(ld.Number, 30)
    fps = ld.In(ld.Number, 30)
    clear = ld.In(ld.Trigger)
    out = ld.Out(ImageBufferType)

    def update(self, ports):
        if not float(self.capacity).is_integer() or self.capacity < 1:
            raise ValueError("Capacity must be a positive whole number.")
        check_frame_rate(self.fps)
        previous = self.sent.get("out")
        frames = previous.frames if previous is not None and "clear" not in ports else ()
        if "image" in ports and self.image is not None:
            if self.image.isNull():
                raise ValueError("The image is empty.")
            frames = (*frames, ImageValue(self.image.copy()))
        if frames or "clear" in ports:
            self.out = BufferValue(frames[-int(self.capacity) :], self.fps)


class Video(GraphicsNode):
    """Plays a file or an image buffer, or shows the current frame from another Video.

    Image inputs receive each frame. Video inputs receive the clip with its playback position.
    """

    KIND = "labdag.video"
    value = ld.In(VideoType, drop_files=("video", animated_file))
    out = ld.Out(VideoType, like="value")


class Signal(ld.Node):
    """Holds a signal. The sample rate input sets the rate for sample arrays.

    The waveform shows the first channel against time in seconds.
    """

    KIND = "labdag.signal"
    value = ld.In(SignalType, drop_files=("audio",))
    sample_rate = ld.In(ld.Number, SAMPLE_RATE)
    out = ld.Out(SignalType, like="value")

    def update(self, ports):
        if isinstance(self.value, SignalValue):
            if "value" in ports or not self.sent:
                self.out = self.value
        elif self.value is not None:
            self.out = SignalValue(self.value, self.sample_rate)
        elif self.sent and self.sent["out"] is not None:
            self.out = None

    def figure(self):
        from .figures import Chart

        return Chart(bars=False, dots=False)

    def draw(self, figure):
        from .figures import plot_waveform

        plot_waveform(figure, self.sent.get("out"))


class Bundle(ld.Node):
    """A trigger on the input sends all items together through their value outputs."""

    KIND = "labdag.bundle"
    trigger = ld.In(ld.Trigger, place="header")
    items = ld.Stack(value=ld.In(ld.Any), out=ld.Out(ld.Any, like="value"))

    def update(self, ports):
        if "trigger" in ports:
            for item in self.items:
                item.out = item.value
