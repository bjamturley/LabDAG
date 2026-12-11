"""Plots that show values on their nodes."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple, overload

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPaintEvent, QPalette, QPen, QPolygonF, QResizeEvent
from PyQt6.QtWidgets import QWidget

from labdag.previews import SMALLEST_FIGURE, format_value
from labdag.signals import Signal

# The most intervals between the ticks of an axis.
TICK_INTERVALS = 5
# The multiples of a power of ten that a tick step takes.
TICK_MULTIPLES = (1, 2, 5, 10)
# The color of a chart with one series.
INK = "#4c9be8"
# The color of the grid lines.
RULE = QColor("#dddddd")
# The width of an x axis label, and the space between neighboring labels, in pixels.
LABEL = 70
LABEL_SPACING = 2
# The height of an x axis row and of a legend row, in pixels.
AXIS_HEIGHT = 22
# The height of the box of an x axis label or an axis name, and of a y axis label, in pixels.
LABEL_HEIGHT = 18
Y_LABEL_HEIGHT = 20
# The length of a tick below an x axis, in pixels.
TICK_LENGTH = 3
# The distance from an x axis down to its labels and down to its name, in pixels.
LABEL_TOP = 4
NAME_TOP = 3
# The gap between the y axis labels and the plot, in pixels.
LABEL_GAP = 6
# The narrowest margin left of the plot, the margin above it, and the margin below it, in pixels.
PLOT_LEFT = 52
PLOT_TOP = 10
PLOT_BOTTOM = 24
# The largest share of the chart width that the axis names take.
NAME_SHARE = 0.25
# The side of a legend swatch, and the gap before and after it, in pixels.
SWATCH = 10
SWATCH_GAP = 4
# The width that a legend column adds to a label, and the width of a legend column outside its text, in pixels.
LEGEND_ROOM = 16
LEGEND_MARGIN = 20
# The share of the value of a flat range that pads it on each side, and the smallest pad.
FLAT_PAD = 0.01
FLAT_PAD_MIN = 1
# The share of the space between neighboring bars that one group of bars fills.
BAR_FILL = 0.8
# The width of a dot and of a line, in pixels.
DOT_WIDTH = 6
LINE_WIDTH = 2


class Series(NamedTuple):
    values: np.ndarray
    label: str
    color: QColor


class FigureView(QWidget):
    resized = pyqtSignal(QSize, arguments=["size"])

    def __init__(self, paint: Callable):
        super().__init__()
        self.paint = paint
        self.args = ()

    def set_plot(self, *args: object):
        self.args = args
        self.update()

    def resizeEvent(self, event: QResizeEvent | None):
        if event is None:
            return
        self.resized.emit(event.size())

    def paintEvent(self, _event: QPaintEvent | None):
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), self.palette().base())
            if self.args:
                self.paint(painter, self.rect(), self.palette(), *self.args)


def list_ticks(low: float, high: float) -> np.ndarray:
    """Lists round values across a range. The range spans at most TICK_INTERVALS steps."""
    step = 10 ** np.floor(np.log10((high - low) / TICK_INTERVALS))
    step *= next(scale for scale in TICK_MULTIPLES if (high - low) / (step * scale) <= TICK_INTERVALS)
    return np.arange(np.ceil(low / step), np.floor(high / step) + 1) * step


def thin(y: np.ndarray, columns: int) -> tuple[np.ndarray, np.ndarray]:
    """Picks the places and the values of an array to draw in a plot some pixels wide.

    A long array keeps the low and the high of each stretch that shares a pixel.
    """
    stride = y.size // max(columns, 1)
    if stride <= 1:
        return np.arange(y.size), y
    starts = np.arange(0, y.size, stride)
    edges = np.column_stack([np.minimum.reduceat(y, starts), np.maximum.reduceat(y, starts)])
    return np.repeat(starts, 2), edges.ravel()


class Chart(FigureView):
    """A single-series chart for array and signal previews."""

    def __init__(self, *, has_bars: bool, has_dots: bool):
        super().__init__(paint_chart)
        self.has_bars, self.has_dots = has_bars, has_dots
        self.samples = np.empty(0)

    def plot(self, axes: Sequence[tuple[str, Sequence[object] | np.ndarray]], y: np.ndarray):
        self.samples = y
        self.set_plot(axes, [Series(y, "", QColor(INK))], self.has_bars, self.has_dots, False)


def plot_waveform(chart: Chart, signal: Signal | None):
    """Plots the first channel of a signal against time in seconds."""
    if signal is None:
        chart.plot([], np.empty(0))
        return
    channel = signal.samples if signal.samples.ndim == 1 else signal.samples[:, 0]
    positions, levels = thin(channel, chart.width())
    chart.plot([("s", positions / signal.sample_rate)], levels)


def make_line_preview() -> tuple[Chart, Callable[[object], None]]:
    """Builds a line chart of the values of an array."""
    chart = Chart(has_bars=False, has_dots=False)
    return chart, lambda y: chart.plot([], np.asarray([] if y is None else y, float).ravel())


def make_waveform_preview() -> tuple[Chart, Callable[[Signal | None], None]]:
    chart = Chart(has_bars=False, has_dots=False)
    return chart, lambda signal: plot_waveform(chart, signal)


def read_numeric_positions(values: Sequence | np.ndarray) -> np.ndarray | None:
    """Reads a one-dimensional numeric axis."""
    try:
        positions = np.asarray(values, float)
    except (TypeError, ValueError):
        return None
    return positions if positions.ndim == 1 else None


def pick_tick_samples(places: np.ndarray, valid: np.ndarray, spacing: float) -> Iterator[int]:
    """Picks samples in X order with enough space between their labels."""
    indexes = np.flatnonzero(valid)
    indexes = indexes[np.argsort(places[indexes], kind="stable")]
    ordered = places[indexes]
    i = 0
    while i < len(indexes):
        yield indexes[i]
        i = max(i + 1, ordered.searchsorted(ordered[i] + spacing))


def paint_chart(
    painter: QPainter,
    rect: QRectF,
    palette: QPalette,
    axes: Sequence[tuple[str, Sequence | np.ndarray]],
    series: Sequence[Series],
    has_bars: bool,  # noqa: FBT001 - FigureView passes the series options by position.
    has_dots: bool,  # noqa: FBT001 - FigureView passes the series options by position.
    should_share_scale: bool,  # noqa: FBT001 - FigureView passes the series options by position.
    bin_edges: np.ndarray | None = None,
):
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    size = max(trace.values.size for trace in series)
    if not size or rect.isEmpty():
        return
    axes = axes or [("", [])]
    is_shared = should_share_scale and len(axes) > 1
    # Fit every axis when the user shrinks the preview.
    extra = (len(axes) - 1) * AXIS_HEIGHT
    columns = max(1, rect.width() // (LABEL + LEGEND_ROOM))
    legend_rows = (len(series) + columns - 1) // columns if len(series) > 1 else 0
    legend_height = legend_rows * AXIS_HEIGHT
    scale = min(1.0, rect.height() / (SMALLEST_FIGURE.height() + extra + legend_height))
    painter.scale(scale, scale)
    bounds = QRectF(0, 0, rect.width() / scale, rect.height() / scale)
    metrics = painter.fontMetrics()
    name_width = min(max(metrics.horizontalAdvance(name) for name, _ in axes) + 1, bounds.width() * NAME_SHARE)
    frame = bounds.adjusted(
        max(PLOT_LEFT, name_width + LABEL / 2 + LABEL_GAP),
        PLOT_TOP + legend_height,
        -LABEL / 2,
        -PLOT_BOTTOM - extra,
    )
    places = read_numeric_positions(axes[0][1]) if is_shared or not has_bars or bin_edges is not None else None
    is_numbered = places is not None and places.size == size
    if not is_numbered:
        places = np.arange(size)
    valid = np.zeros(size, bool)
    masks = []
    low, high = np.inf, -np.inf
    for trace in series:
        y = trace.values
        mask = np.isfinite(y) & np.isfinite(places[: y.size])
        masks.append(mask)
        valid[: y.size] |= mask
        if mask.any():
            visible = y[mask]
            low = min(low, float(visible.min()))
            high = max(high, float(visible.max()))
    if not valid.any() or frame.isEmpty():
        return
    if has_bars:
        low, high = min(low, 0.0), max(high, 0.0)
    if low == high:
        pad = max(FLAT_PAD_MIN, abs(low) * FLAT_PAD)
        low, high = low - pad, high + pad
    if is_numbered:
        left, right = float(places[valid].min()), float(places[valid].max())
    else:
        left, right = 0.0, float(size - 1 if has_bars or is_shared else max(size - 1, 1))
    bar_step = 1.0
    if bin_edges is not None:
        left, right = bin_edges[0], bin_edges[-1]
        bar_step = bin_edges[1] - left
    elif has_bars:
        if is_numbered:
            gaps = np.diff(np.unique(places[valid]))
            if gaps.size:
                bar_step = gaps.min()
        left -= bar_step / 2
        right += bar_step / 2

    rows = [(places, valid)] * len(axes)
    if is_shared:
        for row, (_, values) in enumerate(axes[1:], 1):
            positions = read_numeric_positions(values[:size]) if len(values) else np.arange(size)
            if positions is None:
                continue
            finite = valid[: len(positions)] & np.isfinite(positions)
            rows[row] = positions, finite
            if finite.any():
                visible = positions[finite]
                left = min(left, float(visible.min()))
                right = max(right, float(visible.max()))
    if left == right:
        pad = max(FLAT_PAD_MIN, abs(left) * FLAT_PAD)
        left, right = left - pad, right + pad

    @overload
    def across(place: float) -> float: ...
    @overload
    def across(place: np.ndarray) -> np.ndarray: ...
    def across(place: float | np.ndarray) -> float | np.ndarray:
        return frame.left() + (place - left) / (right - left) * frame.width()

    @overload
    def up(value: float) -> float: ...
    @overload
    def up(value: np.ndarray) -> np.ndarray: ...
    def up(value: float | np.ndarray) -> float | np.ndarray:
        return frame.bottom() - (value - low) / (high - low) * frame.height()

    text = palette.text().color()
    if legend_rows:
        width = bounds.width() / min(columns, len(series))
        for index, trace in enumerate(series):
            row, column = divmod(index, columns)
            x, top = column * width + SWATCH_GAP, row * AXIS_HEIGHT
            painter.fillRect(QRectF(x, top + (AXIS_HEIGHT - SWATCH) / 2, SWATCH, SWATCH), trace.color)
            painter.setPen(text)
            label = metrics.elidedText(trace.label, Qt.TextElideMode.ElideRight, int(width - LEGEND_MARGIN))
            painter.drawText(
                QRectF(x + SWATCH + SWATCH_GAP, top, width - LEGEND_MARGIN, AXIS_HEIGHT),
                Qt.AlignmentFlag.AlignVCenter,
                label,
            )
    side = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    for tick in list_ticks(low, high):
        painter.setPen(RULE)
        painter.drawLine(QPointF(frame.left(), up(tick)), QPointF(frame.right(), up(tick)))
        painter.setPen(text)
        box = QRectF(0, up(tick) - Y_LABEL_HEIGHT / 2, frame.left() - LABEL_GAP, Y_LABEL_HEIGHT)
        painter.drawText(box, side, f"{tick:g}")

    spacing = LABEL * (right - left) / frame.width()
    if not is_numbered and not is_shared:
        shown = max(int(frame.width() // LABEL), 1)
        indexes = range(0, size, -(-size // shown))
    elif len(axes) > 1:
        indexes = list(pick_tick_samples(places, valid, spacing))
    for row, (name, values) in enumerate(axes):
        top = frame.bottom() + row * AXIS_HEIGHT
        painter.setPen(text)
        caption = metrics.elidedText(name, Qt.TextElideMode.ElideRight, int(name_width))
        painter.drawText(QRectF(0, top + NAME_TOP, name_width, LABEL_HEIGHT), side, caption)
        if is_numbered and len(axes) == 1:
            marks = [(tick, f"{tick:g}") for tick in list_ticks(left, right)]
        else:
            positions, finite = rows[row]
            tick_indexes = indexes if positions is places else pick_tick_samples(positions, finite, spacing)
            labels = values if len(values) else range(size)
            marks = [
                (positions[i], format_value(labels[i]) if i < len(labels) else str(i))
                for i in tick_indexes
                if row == 0 or i < len(labels)
            ]
        for place, label in marks:
            pos = across(place)
            painter.drawLine(QPointF(pos, top), QPointF(pos, top + TICK_LENGTH))
            below = QRectF(pos - LABEL / 2, top + LABEL_TOP, LABEL, LABEL_HEIGHT)
            caption = metrics.elidedText(label, Qt.TextElideMode.ElideRight, LABEL - LABEL_SPACING)
            painter.drawText(below, Qt.AlignmentFlag.AlignHCenter, caption)

    group_width = bar_step * frame.width() / (right - left) * (1 if bin_edges is not None else BAR_FILL)
    width = group_width / len(series)
    for index, (trace, mask) in enumerate(zip(series, masks, strict=True)):
        offset = (index + 0.5) * width - group_width / 2
        paint_series(
            painter,
            trace,
            places,
            mask,
            across,
            up,
            frame,
            has_bars=has_bars,
            has_dots=has_dots,
            width=width,
            offset=offset,
        )


def paint_series(
    painter: QPainter,
    trace: Series,
    places: np.ndarray,
    valid: np.ndarray,
    across: Callable,
    up: Callable,
    frame: QRectF,
    *,
    has_bars: bool,
    has_dots: bool,
    width: float,
    offset: float,
):
    edges = np.flatnonzero(np.diff(valid, prepend=False, append=False))
    for start, end in edges.reshape(-1, 2):
        samples = trace.values[start:end]
        chosen, values = (np.arange(samples.size), samples) if has_dots else thin(samples, int(frame.width()))
        xs = across(places[start:end][chosen]).tolist()
        ys = up(values).tolist()
        if has_bars:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(trace.color)
            left, base = offset - width / 2, up(0)
            painter.drawRects([QRectF(x + left, y, width, base - y).normalized() for x, y in zip(xs, ys, strict=True)])
        elif has_dots or len(xs) == 1:
            painter.setPen(QPen(trace.color, DOT_WIDTH if has_dots else LINE_WIDTH, cap=Qt.PenCapStyle.RoundCap))
            painter.drawPoints(QPolygonF([QPointF(x, y) for x, y in zip(xs, ys, strict=True)]))
        else:
            # Separate segments rasterize several times faster than one joined polyline.
            painter.setPen(QPen(trace.color, LINE_WIDTH, cap=Qt.PenCapStyle.RoundCap))
            painter.drawLines([QLineF(*line) for line in zip(xs, ys, xs[1:], ys[1:], strict=False)])
