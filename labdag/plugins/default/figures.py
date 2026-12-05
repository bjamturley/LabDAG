"""Plots that show values on their nodes."""

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QLinearGradient, QPainter, QPen, QPolygonF

import labdag as ld
from labdag.images import Image
from labdag.preview import PREVIEWS, SMALLEST, form
from labdag.signals import SignalType

from ._figure import INK, FigureNode, FigureView, Series, SeriesPlot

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


class Chart(FigureView):
    """A single-series chart for array and signal previews."""

    def __init__(self, bars, dots):
        super().__init__(paint_chart)
        self.bars, self.dots = bars, dots
        self.y = np.empty(0)

    def plot(self, axes, y):
        self.y = y
        super().plot(axes, [Series(y, "", QColor(INK))], self.bars, self.dots, False)


def plot_waveform(chart, signal):
    """Plots the first channel of a signal against time in seconds."""
    if signal is None:
        chart.plot([], np.empty(0))
        return
    data = signal.samples if signal.samples.ndim == 1 else signal.samples[:, 0]
    positions, levels = thin(data, chart.width())
    chart.plot([("s", positions / signal.sample_rate)], levels)


def line_preview():
    """Builds a line chart of the items of an array."""
    chart = Chart(bars=False, dots=False)
    return chart, lambda y: chart.plot([], np.asarray([] if y is None else y, float).ravel())


def waveform_preview():
    chart = Chart(bars=False, dots=False)
    return chart, lambda signal: plot_waveform(chart, signal)


PREVIEWS.update({ld.Array: line_preview, SignalType: waveform_preview})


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


def paint_chart(painter, rect, palette, axes, series, bars, dots, share_scale, bin_edges=None):
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    size = max(item.values.size for item in series)
    if not size or rect.isEmpty():
        return
    axes = axes or [("", [])]
    shared = share_scale and len(axes) > 1
    # Fit every axis when the user shrinks the preview.
    extra = (len(axes) - 1) * AXIS_HEIGHT
    columns = max(1, rect.width() // (LABEL + 16))
    legend_rows = (len(series) + columns - 1) // columns if len(series) > 1 else 0
    legend_height = legend_rows * AXIS_HEIGHT
    scale = min(1.0, rect.height() / (SMALLEST.height() + extra + legend_height))
    painter.scale(scale, scale)
    bounds = QRectF(0, 0, rect.width() / scale, rect.height() / scale)
    metrics = painter.fontMetrics()
    names = min(max(metrics.horizontalAdvance(name) for name, _ in axes) + 1, bounds.width() / 4)
    frame = bounds.adjusted(
        max(52, names + LABEL / 2 + 6), 10 + legend_height, -LABEL / 2, -24 - extra
    )
    places = numeric_positions(axes[0][1]) if shared or not bars or bin_edges is not None else None
    numbered = places is not None and places.size == size
    if not numbered:
        places = np.arange(size)
    valid = np.zeros(size, bool)
    masks = []
    low, high = np.inf, -np.inf
    for item in series:
        y = item.values
        mask = np.isfinite(y) & np.isfinite(places[: y.size])
        masks.append(mask)
        valid[: y.size] |= mask
        if mask.any():
            visible = y[mask]
            low = min(low, float(visible.min()))
            high = max(high, float(visible.max()))
    if not valid.any() or frame.isEmpty():
        return
    if bars:
        low, high = min(low, 0.0), max(high, 0.0)
    if low == high:
        pad = max(1, abs(low) * 0.01)
        low, high = low - pad, high + pad
    if numbered:
        left, right = float(places[valid].min()), float(places[valid].max())
    else:
        left, right = 0.0, float(size - 1 if bars or shared else max(size - 1, 1))
    bar_step = 1.0
    if bin_edges is not None:
        left, right = bin_edges[0], bin_edges[-1]
        bar_step = bin_edges[1] - left
    elif bars:
        if numbered:
            gaps = np.diff(np.unique(places[valid]))
            if gaps.size:
                bar_step = gaps.min()
        left -= bar_step / 2
        right += bar_step / 2

    rows = [(places, valid)] * len(axes)
    if shared:
        for row, (_, values) in enumerate(axes[1:], 1):
            positions = numeric_positions(values[:size]) if len(values) else np.arange(size)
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
    if legend_rows:
        width = bounds.width() / min(columns, len(series))
        for index, item in enumerate(series):
            row, column = divmod(index, columns)
            x, top = column * width + 4, row * AXIS_HEIGHT
            painter.fillRect(QRectF(x, top + 6, 10, 10), item.color)
            painter.setPen(text)
            label = metrics.elidedText(item.label, Qt.TextElideMode.ElideRight, int(width - 20))
            painter.drawText(
                QRectF(x + 14, top, width - 20, AXIS_HEIGHT), Qt.AlignmentFlag.AlignVCenter, label
            )
    side = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    for tick in ticks(low, high):
        painter.setPen(RULE)
        painter.drawLine(QPointF(frame.left(), up(tick)), QPointF(frame.right(), up(tick)))
        painter.setPen(text)
        painter.drawText(QRectF(0, up(tick) - 10, frame.left() - 6, 20), side, f"{tick:g}")

    spacing = LABEL * (right - left) / frame.width()
    if not numbered and not shared:
        shown = max(int(frame.width() // LABEL), 1)
        indices = range(0, size, -(-size // shown))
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
                values = range(size)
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

    group_width = bar_step * frame.width() / (right - left) * (1 if bin_edges is not None else 0.8)
    width = group_width / len(series)
    for index, (item, mask) in enumerate(zip(series, masks, strict=True)):
        offset = (index + 0.5) * width - group_width / 2
        paint_series(painter, item, places, mask, across, up, frame, bars, dots, width, offset)


def paint_series(painter, item, places, valid, across, up, frame, bars, dots, width, offset):
    edges = np.flatnonzero(np.diff(valid, prepend=False, append=False))
    for start, end in edges.reshape(-1, 2):
        samples = item.values[start:end]
        chosen, values = (
            (np.arange(samples.size), samples) if dots else thin(samples, int(frame.width()))
        )
        points = QPolygonF(
            [QPointF(across(places[start + i]), up(v)) for i, v in zip(chosen, values, strict=True)]
        )
        if bars:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(item.color)
            for point in points:
                left = point.x() + offset - width / 2
                painter.drawRect(QRectF(left, point.y(), width, up(0) - point.y()).normalized())
        elif dots or len(points) == 1:
            painter.setPen(QPen(item.color, 6 if dots else 2, cap=Qt.PenCapStyle.RoundCap))
            painter.drawPoints(points)
        else:
            painter.setPen(QPen(item.color, 2))
            painter.drawPolyline(points)


def plot(kind_id, name, bars=False, dots=False):
    class Plot(SeriesPlot):
        """Plot one or more Y series on the same axes. Add a series and label it in the legend.

        Supply one X value per sample in the longest series. Shorter series use its prefix.
        Lines and dots use numeric X positions. Bars and categorical axes use sample order.
        Add X axes to label samples in other units. Share scale aligns equal numeric X values.
        Clear empties the figure until the next X or Y input.
        """

        KIND = kind_id
        paint = staticmethod(paint_chart)
        share_scale = ld.In(ld.Bool)
        axes = ld.Stack(x=ld.In(ld.List), label=ld.In(ld.Text, beside="x"))

        def hidden_ports(self):
            return {"share_scale"} if len(self.stacks["axes"]) < 2 else set()

        def data(self):
            items = self.read_series()
            axes = [(axis.label, axis.x if axis.x is not None else []) for axis in self.axes]
            return (axes, items, bars, dots, self.share_scale) if items else ()

    Plot.__name__ = name
    return Plot


LinePlot = plot("labdag.line_plot", "LinePlot")
BarPlot = plot("labdag.bar_plot", "BarPlot", bars=True)
ScatterPlot = plot("labdag.scatter_plot", "ScatterPlot", dots=True)


class Histogram(SeriesPlot):
    """Count finite samples in equal-width bins. Groups share bin edges and appear side by side.

    Bins sets the number of intervals. The last interval includes its upper edge.
    Clear empties the figure until the next Y input.
    """

    KIND = "labdag.histogram"
    paint = staticmethod(paint_chart)
    bins = ld.In(ld.Number, 20, low=1)

    def data(self):
        groups = []
        for item in self.read_series():
            samples = item.values[np.isfinite(item.values)]
            if samples.size:
                groups.append(item._replace(values=samples))
        if not groups:
            return ()
        if not float(self.bins).is_integer():
            raise ValueError("Bins requires a positive whole number.")
        limits = [
            min(item.values.min() for item in groups),
            max(item.values.max() for item in groups),
        ]
        edges = np.histogram_bin_edges(limits, bins=int(self.bins))
        centers = edges[:-1] + np.diff(edges) / 2
        counts = [item._replace(values=np.histogram(item.values, bins=edges)[0]) for item in groups]
        return [("", centers)], counts, True, False, False, edges


# Sequential colors from low to high. Missing cells use the figure background.
HEAT_COLORS = ("#440154", "#3b528b", "#21918c", "#5ec962", "#fde725")


def paint_heatmap(painter, rect, palette, cells, low, high):
    bounds = QRectF(rect)
    metrics = painter.fontMetrics()
    label_width = max(metrics.horizontalAdvance(f"{v:g}") for v in (low, high))
    frame = bounds.adjusted(6, 10, -label_width - 28, -10)
    if frame.isEmpty():
        return
    painter.drawImage(frame, cells)
    bar = QRectF(frame.right() + 6, frame.top(), 10, frame.height())
    gradient = QLinearGradient(bar.bottomLeft(), bar.topLeft())
    for i, color in enumerate(HEAT_COLORS):
        gradient.setColorAt(i / (len(HEAT_COLORS) - 1), QColor(color))
    painter.fillRect(bar, gradient if high != low else QColor(HEAT_COLORS[2]))
    painter.setPen(palette.text().color())
    labels = QRectF(bar.right() + 3, bar.top(), label_width + 2, bar.height())
    painter.drawText(labels, Qt.AlignmentFlag.AlignTop, f"{high:g}")
    if low != high:
        painter.drawText(labels, Qt.AlignmentFlag.AlignBottom, f"{low:g}")


class Heatmap(FigureNode):
    """Map a 2D array to color. Row zero starts at the top and column zero starts at the left.

    The color scale spans the finite values. Missing cells show the background.
    Clear empties the figure until the next matrix arrives.
    """

    KIND = "labdag.heatmap"
    matrix = ld.In(ld.Array)
    data_inputs = ("matrix",)
    paint = staticmethod(paint_heatmap)

    def data(self):
        if self.matrix is None:
            return ()
        data = np.asarray(self.matrix, float)
        if data.ndim != 2:
            raise ValueError("Heatmap requires a two-dimensional array.")
        valid = np.isfinite(data)
        if not valid.any():
            return ()
        values = data[valid]
        low, high = values.min(), values.max()
        stops = [QColor(color).getRgb()[:3] for color in HEAT_COLORS]
        levels = np.linspace(low, high, len(stops)) if low != high else None
        rgba = np.zeros((*data.shape, 4), dtype=np.uint8)
        for channel, shades in enumerate(zip(*stops, strict=True)):
            rgba[..., channel][valid] = (
                np.interp(values, levels, shades) if levels is not None else shades[len(stops) // 2]
            )
        rgba[..., 3][valid] = 255
        return Image.from_array(rgba), low, high
