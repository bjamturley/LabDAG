"""Nodes that collect values and group them."""

import numpy as np

import labdag as ld
from labdag.audio import SAMPLE_RATE, AudioType
from labdag.audio import Audio as AudioValue
from labdag.images import Image as ImageValue
from labdag.images import ImagePreview, ImageType
from labdag.tables import Table as TableValue
from labdag.tables import TablePreview, TableType, column_labels, distinct_names, labeled_columns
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


class TableInput(ld.In):
    def receive(self, value):
        if isinstance(value, list):
            return TableValue.from_records(value)
        if value is not None and not isinstance(value, TableValue):
            raise ValueError(f"{self.name} expects a Table or a list of records.")
        return value


class Table(TablePreview, ld.ObjectNode):
    """Show and send a Table or a list of records on value.

    Without a value, each column event logs one row with the latest cells.
    Give each column a label or use its wire type. Fire clear to empty the log.
    """

    KIND = "labdag.table"
    value = TableInput(
        ld.DataType(
            "Table or List", color=TableType.color, takes=(TableType, ld.List), is_union=True
        )
    )
    clear = ld.In(ld.Trigger)
    columns = labeled_columns()
    out = ld.Out(TableType, like="value", show_value=True)

    def __init__(self, graph):
        super().__init__(graph)
        self.history = {}
        self.row_count = 0

    def hidden_ports(self):
        return {"clear", "columns"} if self.uses_value else set()

    def update(self, ports):
        if self.uses_value:
            if "value" in ports or "out" not in self.sent:
                self.out = self.value
            return
        if "clear" in ports:
            self.history.clear()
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
        self.history = history
        if append:
            self.row_count += 1
        self.out = TableValue(columns, row_count=self.row_count)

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


class Audio(ld.Node):
    """Holds an audio clip. The sample rate input sets the rate for sample arrays.

    The waveform shows the first channel against time in seconds.
    """

    KIND = "labdag.audio"
    value = ld.In(AudioType, drop_files=("audio",))
    sample_rate = ld.In(ld.Number, SAMPLE_RATE)
    out = ld.Out(AudioType, like="value")

    def update(self, ports):
        if isinstance(self.value, AudioValue):
            if "value" in ports or not self.sent:
                self.out = self.value
        elif self.value is not None:
            self.out = AudioValue(self.value, self.sample_rate)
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
