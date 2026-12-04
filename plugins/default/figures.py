"""Plots and tables that show values on their nodes."""

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QWidget

import labdag as ld
from labdag.graph import ObjectNode
from labdag.images import Image, ImageType, drawing_application
from labdag.preview import FIGURE, SMALLEST, form
from labdag.tables import Table as TableValue
from labdag.tables import TablePreview, TableType, column_labels, distinct_names, labeled_columns

INK = QColor("#4c9be8")
RULE = QColor("#dddddd")
# The width of an x axis label, in pixels.
LABEL = 70
AXIS_HEIGHT = 22


def ticks(low, high):
    """Lists round values that span a range in at most six steps."""
    step = 10 ** np.floor(np.log10((high - low) / 5))
    step *= next(scale for scale in (1, 2, 5, 10) if (high - low) / (step * scale) <= 5)
    return np.arange(np.ceil(low / step), np.floor(high / step) + 1) * step


def thin(y, columns):
    """Picks the places and the values to draw of an array, for a plot some pixels wide.

    A long array keeps the low and the high of each stretch that shares a pixel.
    """
    size = y.size // max(columns, 1)
    if size < 2:
        return np.arange(y.size), y
    starts = np.arange(0, y.size, size)
    edges = np.column_stack([np.minimum.reduceat(y, starts), np.maximum.reduceat(y, starts)])
    return np.repeat(starts, 2), edges.ravel()


class Chart(QWidget):
    """Shows one Y series with a row of labels for each X axis."""

    resized = pyqtSignal(QSize)

    def __init__(self, bars, dots):
        super().__init__()
        self.bars, self.dots = bars, dots
        self.axes, self.y = [], np.zeros(0)
        self.share_scale = False

    def plot(self, axes, y, *, share_scale=False):
        self.axes, self.y = axes, y
        self.share_scale = share_scale
        self.update()

    def resizeEvent(self, event):
        self.resized.emit(event.size())

    def paintEvent(self, event):
        with QPainter(self) as painter:
            paint_chart(
                painter,
                self.rect(),
                self.palette(),
                self.axes,
                self.y,
                self.bars,
                self.dots,
                self.share_scale,
            )


def numeric_positions(values):
    """Reads a one-dimensional numeric axis."""
    try:
        positions = np.asarray(values, float)
    except (TypeError, ValueError):
        return None
    return positions if positions.ndim == 1 else None


def sample_ticks(places, valid, spacing):
    """Picks samples in X order with enough space between their labels."""
    indices = np.flatnonzero(valid)
    indices = indices[np.argsort(places[indices], kind="stable")]
    ordered = places[indices]
    i = 0
    while i < len(indices):
        yield indices[i]
        i = max(i + 1, ordered.searchsorted(ordered[i] + spacing))


def paint_chart(painter, rect, palette, axes, y, bars, dots, share_scale):
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.fillRect(rect, palette.base())
    if not y.size or rect.isEmpty():
        return
    axes = axes or [("", [])]
    shared = share_scale and len(axes) > 1
    # Fit every axis when the user shrinks the preview.
    extra = (len(axes) - 1) * AXIS_HEIGHT
    scale = min(1.0, rect.height() / (SMALLEST.height() + extra))
    painter.scale(scale, scale)
    bounds = QRectF(0, 0, rect.width() / scale, rect.height() / scale)
    metrics = painter.fontMetrics()
    names = min(max(metrics.horizontalAdvance(name) for name, _ in axes) + 1, bounds.width() / 4)
    frame = bounds.adjusted(max(52, names + LABEL / 2 + 6), 10, -LABEL / 2, -24 - extra)
    places = numeric_positions(axes[0][1]) if shared or not bars else None
    numbered = places is not None and places.shape == y.shape
    valid = np.isfinite(y)
    if numbered:
        valid &= np.isfinite(places)
    if not valid.any() or frame.isEmpty():
        return
    visible = y[valid]
    low, high = float(visible.min()), float(visible.max())
    if bars:
        low, high = min(low, 0.0), max(high, 0.0)
    if low == high:
        pad = max(1, abs(low) * 0.01)
        low, high = low - pad, high + pad
    if numbered:
        left, right = float(places[valid].min()), float(places[valid].max())
    else:
        places = np.arange(y.size)
        left, right = 0.0, float(y.size - 1 if bars or shared else max(y.size - 1, 1))
    bar_step = 1.0
    if bars:
        if numbered:
            gaps = np.diff(np.unique(places[valid]))
            if gaps.size:
                bar_step = gaps.min()
        left -= bar_step / 2
        right += bar_step / 2

    rows = [(places, valid)] * len(axes)
    if shared:
        for row, (_, values) in enumerate(axes[1:], 1):
            positions = numeric_positions(values[: y.size]) if len(values) else np.arange(y.size)
            if positions is None:
                continue
            finite = valid[: len(positions)] & np.isfinite(positions)
            rows[row] = positions, finite
            if finite.any():
                visible = positions[finite]
                left = min(left, float(visible.min()))
                right = max(right, float(visible.max()))
    if left == right:
        pad = max(1, abs(left) * 0.01)
        left, right = left - pad, right + pad

    def across(place):
        return frame.left() + (place - left) / (right - left) * frame.width()

    def up(value):
        return frame.bottom() - (value - low) / (high - low) * frame.height()

    text = palette.text().color()
    side = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    for tick in ticks(low, high):
        painter.setPen(RULE)
        painter.drawLine(QPointF(frame.left(), up(tick)), QPointF(frame.right(), up(tick)))
        painter.setPen(text)
        painter.drawText(QRectF(0, up(tick) - 10, frame.left() - 6, 20), side, f"{tick:g}")

    spacing = LABEL * (right - left) / frame.width()
    if not numbered and not shared:
        shown = max(int(frame.width() // LABEL), 1)
        indices = range(0, y.size, -(-y.size // shown))
    elif len(axes) > 1:
        indices = list(sample_ticks(places, valid, spacing))
    for row, (name, values) in enumerate(axes):
        top = frame.bottom() + row * AXIS_HEIGHT
        painter.setPen(text)
        caption = metrics.elidedText(name, Qt.TextElideMode.ElideRight, int(names))
        painter.drawText(QRectF(0, top + 3, names, 18), side, caption)
        if numbered and len(axes) == 1:
            marks = [(tick, f"{tick:g}") for tick in ticks(left, right)]
        else:
            positions, finite = rows[row]
            tick_indices = (
                indices if positions is places else sample_ticks(positions, finite, spacing)
            )
            if not len(values):
                values = range(y.size)
            marks = [
                (positions[i], form(values[i]) if i < len(values) else str(i))
                for i in tick_indices
                if row == 0 or i < len(values)
            ]
        for place, label in marks:
            pos = across(place)
            painter.drawLine(QPointF(pos, top), QPointF(pos, top + 3))
            below = QRectF(pos - LABEL / 2, top + 4, LABEL, 18)
            label = metrics.elidedText(label, Qt.TextElideMode.ElideRight, LABEL - 2)
            painter.drawText(below, Qt.AlignmentFlag.AlignHCenter, label)

    edges = np.flatnonzero(np.diff(valid, prepend=False, append=False))
    for start, end in edges.reshape(-1, 2):
        samples = y[start:end]
        chosen, values = (
            (np.arange(samples.size), samples) if dots else thin(samples, int(frame.width()))
        )
        points = QPolygonF(
            [QPointF(across(places[start + i]), up(v)) for i, v in zip(chosen, values, strict=True)]
        )
        if bars:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(INK)
            half = max(0.4 * bar_step * frame.width() / (right - left), 0.5)
            for point in points:
                corners = QPointF(point.x() - half, point.y()), QPointF(point.x() + half, up(0))
                painter.drawRect(QRectF(*corners).normalized())
        elif dots or len(points) == 1:
            painter.setPen(QPen(INK, 6 if dots else 2, cap=Qt.PenCapStyle.RoundCap))
            painter.drawPoints(points)
        else:
            painter.setPen(QPen(INK, 2))
            painter.drawPolyline(points)


def plot(name, bars=False, dots=False):
    """Builds a plot node with a shared Y series and an image output."""

    class Plot(ld.Node):
        """Plots one Y series. Add X axes to label the same samples in different units.

        The first X axis sets positions for lines and dots when it supplies one number per
        sample. Bars and categorical axes use sample order by default. With two or more axes,
        turn on Share scale to place equal numeric X values at the same horizontal position.
        Clear empties the plot and its image output until the next X or Y value arrives.
        """

        clear = ld.In(ld.Trigger)
        y = ld.In(ld.Array)
        share_scale = ld.In(ld.Bool)
        axes = ld.Stack(x=ld.In(ld.List), label=ld.In(ld.Text, beside="x"))
        image = ld.Out(ImageType)
        blank = False
        image_size = FIGURE

        def hidden_ports(self):
            return {"share_scale"} if len(self.stacks["axes"]) < 2 else set()

        def update(self, ports):
            if "y" in ports or any(port.endswith(".x") for port in ports):
                self.blank = False
            elif "clear" in ports:
                self.blank = True
            axes, y = self.data()
            if not y.size:
                self.image = None
                return
            self.app = drawing_application()
            image = Image(self.image_size, QImage.Format.Format_RGB32)
            with QPainter(image) as painter:
                paint_chart(
                    painter, image.rect(), self.app.palette(), axes, y, bars, dots, self.share_scale
                )
            self.image = image

        def data(self):
            if self.blank or self.y is None:
                return [], np.empty(0)
            axes = [(axis.label, axis.x if axis.x is not None else []) for axis in self.axes]
            return axes, np.asarray(self.y, float).ravel()

        def figure(self):
            chart = Chart(bars, dots)
            chart.resized.connect(self.resize_image)
            return chart

        def resize_image(self, size):
            if size != self.image_size:
                self.image_size = size
                self.graph.touch(self)

        def draw(self, figure):
            figure.plot(*self.data(), share_scale=self.share_scale)

    Plot.__name__ = name
    return Plot


LinePlot = plot("LinePlot")
BarPlot = plot("BarPlot", bars=True)
ScatterPlot = plot("ScatterPlot", dots=True)


class TableInput(ld.In):
    def receive(self, value):
        if isinstance(value, list):
            return TableValue.from_records(value)
        if value is not None and not isinstance(value, TableValue):
            raise ValueError(f"{self.name} expects a Table or a list of records.")
        return value


class Table(TablePreview, ObjectNode):
    """Show and send a Table or a list of records on value.

    Without a value, each column event logs one row with the latest cells.
    Give each column a label or use its wire type. Fire clear to empty the log.
    """

    value = TableInput(
        ld.DataType("Table or List", color=TableType.color, takes=(TableType, ld.List))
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
