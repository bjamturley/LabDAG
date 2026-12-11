"""Plots that show values on their nodes."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple, overload

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPaintEvent, QPalette, QPen, QPolygonF, QResizeEvent
from PyQt6.QtWidgets import QWidget

from labdag.preview import SMALLEST, form
from labdag.signals import Signal

TICK_INTERVALS = 5

INK = "#4c9be8"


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

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        if event is None:
            return
        self.resized.emit(event.size())

    def paintEvent(self, _event: QPaintEvent | None) -> None:
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), self.palette().base())
            if self.args:
                self.paint(painter, self.rect(), self.palette(), *self.args)


RULE = QColor("#dddddd")
# The width of an x axis label, in pixels.
LABEL = 70
AXIS_HEIGHT = 22


def ticks(low: float, high: float) -> np.ndarray:
    """Lists round values that span a range in at most six steps."""
    step = 10 ** np.floor(np.log10((high - low) / TICK_INTERVALS))
    step *= next(scale for scale in (1, 2, 5, 10) if (high - low) / (step * scale) <= TICK_INTERVALS)
    return np.arange(np.ceil(low / step), np.floor(high / step) + 1) * step


def thin(y: np.ndarray, columns: int) -> tuple[np.ndarray, np.ndarray]:
    """Picks the places and the values to draw of an array, for a plot some pixels wide.

    A long array keeps the low and the high of each stretch that shares a pixel.
    """
    size = y.size // max(columns, 1)
    if size <= 1:
        return np.arange(y.size), y
    starts = np.arange(0, y.size, size)
    edges = np.column_stack([np.minimum.reduceat(y, starts), np.maximum.reduceat(y, starts)])
    return np.repeat(starts, 2), edges.ravel()


class Chart(FigureView):
    """A single-series chart for array and signal previews."""

    def __init__(self, *, has_bars: bool, has_dots: bool) -> None:
        super().__init__(paint_chart)
        self.has_bars, self.has_dots = has_bars, has_dots
        self.samples = np.empty(0)

    def plot(self, axes: Sequence[tuple[str, Sequence[object] | np.ndarray]], y: np.ndarray) -> None:
        self.samples = y
        self.set_plot(axes, [Series(y, "", QColor(INK))], self.has_bars, self.has_dots, False)


def plot_waveform(chart: Chart, signal: Signal | None) -> None:
    """Plots the first channel of a signal against time in seconds."""
    if signal is None:
        chart.plot([], np.empty(0))
        return
    data = signal.samples if signal.samples.ndim == 1 else signal.samples[:, 0]
    positions, levels = thin(data, chart.width())
    chart.plot([("s", positions / signal.sample_rate)], levels)


def line_preview() -> tuple[Chart, Callable[[object], None]]:
    """Builds a line chart of the items of an array."""
    chart = Chart(has_bars=False, has_dots=False)
    return chart, lambda y: chart.plot([], np.asarray([] if y is None else y, float).ravel())


def waveform_preview() -> tuple[Chart, Callable[[Signal | None], None]]:
    chart = Chart(has_bars=False, has_dots=False)
    return chart, lambda signal: plot_waveform(chart, signal)


def numeric_positions(values: Sequence | np.ndarray) -> np.ndarray | None:
    """Reads a one-dimensional numeric axis."""
    try:
        positions = np.asarray(values, float)
    except (TypeError, ValueError):
        return None
    return positions if positions.ndim == 1 else None


def sample_ticks(places: np.ndarray, valid: np.ndarray, spacing: float) -> Iterator[int]:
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
    share_scale: bool,  # noqa: FBT001 - FigureView passes the series options by position.
    bin_edges: np.ndarray | None = None,
):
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
    frame = bounds.adjusted(max(52, names + LABEL / 2 + 6), 10 + legend_height, -LABEL / 2, -24 - extra)
    places = numeric_positions(axes[0][1]) if shared or not has_bars or bin_edges is not None else None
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
    if has_bars:
        low, high = min(low, 0.0), max(high, 0.0)
    if low == high:
        pad = max(1, abs(low) * 0.01)
        low, high = low - pad, high + pad
    if numbered:
        left, right = float(places[valid].min()), float(places[valid].max())
    else:
        left, right = 0.0, float(size - 1 if has_bars or shared else max(size - 1, 1))
    bar_step = 1.0
    if bin_edges is not None:
        left, right = bin_edges[0], bin_edges[-1]
        bar_step = bin_edges[1] - left
    elif has_bars:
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
        for index, item in enumerate(series):
            row, column = divmod(index, columns)
            x, top = column * width + 4, row * AXIS_HEIGHT
            painter.fillRect(QRectF(x, top + 6, 10, 10), item.color)
            painter.setPen(text)
            label = metrics.elidedText(item.label, Qt.TextElideMode.ElideRight, int(width - 20))
            painter.drawText(QRectF(x + 14, top, width - 20, AXIS_HEIGHT), Qt.AlignmentFlag.AlignVCenter, label)
    side = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    for tick in ticks(low, high):
        painter.setPen(RULE)
        painter.drawLine(QPointF(frame.left(), up(tick)), QPointF(frame.right(), up(tick)))
        painter.setPen(text)
        painter.drawText(QRectF(0, up(tick) - 10, frame.left() - 6, 20), side, f"{tick:g}")

    spacing = LABEL * (right - left) / frame.width()
    if not numbered and not shared:
        shown = max(int(frame.width() // LABEL), 1)
        indexes = range(0, size, -(-size // shown))
    elif len(axes) > 1:
        indexes = list(sample_ticks(places, valid, spacing))
    for row, (name, values) in enumerate(axes):
        top = frame.bottom() + row * AXIS_HEIGHT
        painter.setPen(text)
        caption = metrics.elidedText(name, Qt.TextElideMode.ElideRight, int(names))
        painter.drawText(QRectF(0, top + 3, names, 18), side, caption)
        if numbered and len(axes) == 1:
            marks = [(tick, f"{tick:g}") for tick in ticks(left, right)]
        else:
            positions, finite = rows[row]
            tick_indexes = indexes if positions is places else sample_ticks(positions, finite, spacing)
            labels = values if len(values) else range(size)
            marks = [
                (positions[i], form(labels[i]) if i < len(labels) else str(i))
                for i in tick_indexes
                if row == 0 or i < len(labels)
            ]
        for place, label in marks:
            pos = across(place)
            painter.drawLine(QPointF(pos, top), QPointF(pos, top + 3))
            below = QRectF(pos - LABEL / 2, top + 4, LABEL, 18)
            caption = metrics.elidedText(label, Qt.TextElideMode.ElideRight, LABEL - 2)
            painter.drawText(below, Qt.AlignmentFlag.AlignHCenter, caption)

    group_width = bar_step * frame.width() / (right - left) * (1 if bin_edges is not None else 0.8)
    width = group_width / len(series)
    for index, (item, mask) in enumerate(zip(series, masks, strict=True)):
        offset = (index + 0.5) * width - group_width / 2
        paint_series(
            painter,
            item,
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
    item: Series,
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
        samples = item.values[start:end]
        chosen, values = (np.arange(samples.size), samples) if has_dots else thin(samples, int(frame.width()))
        xs = across(places[start:end][chosen]).tolist()
        ys = up(values).tolist()
        if has_bars:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(item.color)
            left, base = offset - width / 2, up(0)
            painter.drawRects([QRectF(x + left, y, width, base - y).normalized() for x, y in zip(xs, ys, strict=True)])
        elif has_dots or len(xs) == 1:
            painter.setPen(QPen(item.color, 6 if has_dots else 2, cap=Qt.PenCapStyle.RoundCap))
            painter.drawPoints(QPolygonF([QPointF(x, y) for x, y in zip(xs, ys, strict=True)]))
        else:
            # Separate segments rasterize several times faster than one joined polyline.
            painter.setPen(QPen(item.color, 2, cap=Qt.PenCapStyle.RoundCap))
            painter.drawLines([QLineF(*line) for line in zip(xs, ys, xs[1:], ys[1:], strict=False)])
