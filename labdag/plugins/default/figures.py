"""Plots that show values on their nodes."""

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPalette

import labdag as ld
from labdag.media.images import RGBA_CHANNELS, Image
from labdag.ui.chart import paint_chart

from ._figure import FigureNode, SeriesPlot

# A heatmap takes a matrix of rows and columns.
HEATMAP_DIMENSIONS = 2
# Viridis colors at equal steps from low to high. Missing cells use the figure background.
HEAT_COLORS = ("#440154", "#3b528b", "#21918c", "#5ec962", "#fde725")
# The space left of the matrix and between the matrix and the color bar, in pixels.
HEATMAP_GAP = 6
# The space above and below the matrix and the color bar, in pixels.
HEATMAP_MARGIN = 10
# The width of the heatmap color bar, in pixels.
COLOR_BAR_WIDTH = 10
# The space between the color bar and its labels, in pixels.
LABEL_GAP = 3
# The width that the color bar labels add to their text, in pixels.
LABEL_PADDING = 2
# The space right of the color bar labels, in pixels.
HEATMAP_RIGHT_MARGIN = 7


def make_plot(kind_id: str, name: str, *, has_bars: bool = False, has_dots: bool = False) -> type[SeriesPlot]:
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

        def has_plot_input(self, ports: set[str]) -> bool:
            return super().has_plot_input(ports) or any(row.has_changed(ports, "x") for row in self.axes)

        def read_plot(self) -> tuple:
            series = self.read_series()
            axes = [(axis.label, axis.x if axis.x is not None else []) for axis in self.axes]
            return (axes, series, has_bars, has_dots, self.share_scale) if series else ()

    Plot.__name__ = name
    return Plot


LinePlot = make_plot("labdag.line_plot", "LinePlot")
BarPlot = make_plot("labdag.bar_plot", "BarPlot", has_bars=True)
ScatterPlot = make_plot("labdag.scatter_plot", "ScatterPlot", has_dots=True)


class Histogram(SeriesPlot):
    """Count finite samples in equal-width bins. Groups share bin edges and appear side by side.

    Bins sets the number of intervals. The last interval includes its upper edge.
    Clear empties the figure until the next Y input.
    """

    KIND = "labdag.histogram"
    paint = staticmethod(paint_chart)
    bins = ld.In(ld.Number, 20, low=1, is_required=True)

    def read_plot(self) -> tuple:
        groups = []
        for series in self.read_series():
            samples = series.values[np.isfinite(series.values)]
            if samples.size:
                groups.append(series._replace(values=samples))
        if not groups:
            return ()
        if self.bins is None or not float(self.bins).is_integer():
            raise ValueError("Bins requires a positive whole number.")
        limits = [
            min(group.values.min() for group in groups),
            max(group.values.max() for group in groups),
        ]
        edges = np.histogram_bin_edges(limits, bins=int(self.bins))
        centers = edges[:-1] + np.diff(edges) / 2
        counts = [group._replace(values=np.histogram(group.values, bins=edges)[0]) for group in groups]
        return [("", centers)], counts, True, False, False, edges


def paint_heatmap(painter: QPainter, rect: QRectF, palette: QPalette, cells: QImage, low: float, high: float):
    metrics = painter.fontMetrics()
    label_width = max(metrics.horizontalAdvance(f"{value:g}") for value in (low, high))
    scale_width = HEATMAP_GAP + COLOR_BAR_WIDTH + LABEL_GAP + label_width + LABEL_PADDING + HEATMAP_RIGHT_MARGIN
    frame = QRectF(rect).adjusted(HEATMAP_GAP, HEATMAP_MARGIN, -scale_width, -HEATMAP_MARGIN)
    if frame.isEmpty():
        return
    painter.drawImage(frame, cells)
    bar = QRectF(frame.right() + HEATMAP_GAP, frame.top(), COLOR_BAR_WIDTH, frame.height())
    gradient = QLinearGradient(bar.bottomLeft(), bar.topLeft())
    for i, color in enumerate(HEAT_COLORS):
        gradient.setColorAt(i / (len(HEAT_COLORS) - 1), QColor(color))
    painter.fillRect(bar, gradient if high != low else QColor(HEAT_COLORS[len(HEAT_COLORS) // 2]))
    painter.setPen(palette.text().color())
    labels = QRectF(bar.right() + LABEL_GAP, bar.top(), label_width + LABEL_PADDING, bar.height())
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
    paint = staticmethod(paint_heatmap)

    def has_plot_input(self, ports: set[str]) -> bool:
        return "matrix" in ports

    def read_plot(self) -> tuple:
        if self.matrix is None:
            return ()
        matrix = np.asarray(self.matrix, float)
        if matrix.ndim != HEATMAP_DIMENSIONS:
            raise ValueError("Heatmap requires a two-dimensional array.")
        is_finite = np.isfinite(matrix)
        if not is_finite.any():
            return ()
        values = matrix[is_finite]
        low, high = values.min(), values.max()
        # Each stop holds the red, green, blue, and opaque alpha of a color.
        stops = [QColor(color).getRgb() for color in HEAT_COLORS]
        levels = np.linspace(low, high, len(stops)) if low != high else None
        rgba = np.zeros((*matrix.shape, RGBA_CHANNELS), dtype=np.uint8)
        for channel, shades in enumerate(zip(*stops, strict=True)):
            rgba[..., channel][is_finite] = (
                np.interp(values, levels, shades) if levels is not None else shades[len(stops) // 2]
            )
        return Image.from_array(rgba), low, high
