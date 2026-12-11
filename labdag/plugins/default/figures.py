"""Plots that show values on their nodes."""

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPalette

import labdag as ld
from labdag.media.images import Image
from labdag.ui.chart import paint_chart

from ._figure import FigureNode, SeriesPlot

HEATMAP_DIMENSIONS = 2


def plot(kind_id: str, name: str, *, has_bars: bool = False, has_dots: bool = False) -> type[SeriesPlot]:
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

        def hidden_ports(self) -> set[str]:
            return {"share_scale"} if len(self.stacks["axes"]) <= 1 else set()

        def data(self) -> tuple:
            items = self.read_series()
            axes = [(axis.label, axis.x if axis.x is not None else []) for axis in self.axes]
            return (axes, items, has_bars, has_dots, self.share_scale) if items else ()

    Plot.__name__ = name
    return Plot


LinePlot = plot("labdag.line_plot", "LinePlot")
BarPlot = plot("labdag.bar_plot", "BarPlot", has_bars=True)
ScatterPlot = plot("labdag.scatter_plot", "ScatterPlot", has_dots=True)


class Histogram(SeriesPlot):
    """Count finite samples in equal-width bins. Groups share bin edges and appear side by side.

    Bins sets the number of intervals. The last interval includes its upper edge.
    Clear empties the figure until the next Y input.
    """

    KIND = "labdag.histogram"
    paint = staticmethod(paint_chart)
    bins = ld.In(ld.Number, 20, low=1, is_required=True)

    def data(self) -> tuple:
        groups = []
        for item in self.read_series():
            samples = item.values[np.isfinite(item.values)]
            if samples.size:
                groups.append(item._replace(values=samples))
        if not groups:
            return ()
        if self.bins is None or not float(self.bins).is_integer():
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


def paint_heatmap(painter: QPainter, rect: QRectF, palette: QPalette, cells: QImage, low: float, high: float):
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

    def data(self) -> tuple:
        if self.matrix is None:
            return ()
        data = np.asarray(self.matrix, float)
        if data.ndim != HEATMAP_DIMENSIONS:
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
