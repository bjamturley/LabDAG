"""Shared preview and image output for resizable figures."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PyQt6.QtCore import QSize
from PyQt6.QtGui import QColor, QImage, QPainter

import labdag as ld
from labdag.media.images import Image, ImageType, ensure_drawing_application
from labdag.previews import FIGURE
from labdag.ui.chart import INK, FigureView, Series

# The golden angle as a fraction of a turn: (3 - √5) / 2, about 137.5 degrees. Stepping by it spreads
# successive hues around the color circle.
GOLDEN_ANGLE = (3 - math.sqrt(5)) / 2
# Degrees in the HSV hue circle.
HUE_DEGREES = 360
# The lowest saturation, out of 255, of a color that a later series derives from the base color.
MIN_SERIES_SATURATION = 145
# The lowest brightness (HSV value), out of 255, of a color that a later series derives from the base color.
MIN_SERIES_BRIGHTNESS = 160


class FigureNode(ld.Node[FigureView]):
    """Paints the plot of a subclass in its figure and sends the painting as an image.

    A subclass supplies the function that paints, the method that reads the plot from its inputs,
    and the predicate that tells which ports change the plot.
    """

    clear = ld.In(ld.Trigger)
    image = ld.Out(ImageType)
    # Takes a painter, the rectangle to fill, the palette, and the arguments that read_plot returns.
    paint: Callable[..., None]

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.is_blank = False
        self.image_size = FIGURE

    def has_plot_input(self, ports: set[str]) -> bool:
        """Returns whether the ports include an input that the plot reads."""
        raise NotImplementedError

    def read_plot(self) -> tuple:
        """Returns the arguments of paint after the palette, or an empty tuple for a blank figure."""
        raise NotImplementedError

    def update(self, ports: set[str]):
        if self.has_plot_input(ports):
            self.is_blank = False
        elif "clear" in ports:
            self.is_blank = True
        args = () if self.is_blank else self.read_plot()
        if not args:
            self.image = None
            return
        image = Image(self.image_size, QImage.Format.Format_RGB32)
        palette = ensure_drawing_application().palette()
        image.fill(palette.base().color())
        with QPainter(image) as painter:
            self.paint(painter, image.rect(), palette, *args)
        self.image = image

    def make_figure(self) -> FigureView:
        view = FigureView(self.paint)
        view.resized.connect(self.resize_image)
        return view

    def resize_image(self, size: QSize):
        if size != self.image_size:
            self.image_size = size
            self.touch()

    def draw(self, figure: FigureView):
        args = () if self.is_blank else self.read_plot()
        figure.set_plot(*args)


class SeriesPlot(FigureNode):
    """Draw named Y series on a shared scale. Each series takes one array."""

    series = ld.Stack(minimum=1, y=ld.In(ld.Array), label=ld.In(ld.Text, beside="y"))
    color = ld.In(ld.Color, INK)

    def has_plot_input(self, ports: set[str]) -> bool:
        return any(entry.has_changed(ports, "y") for entry in self.series)

    def read_series(self) -> list[Series]:
        base = QColor(self.color)
        plotted = []
        for entry in self.series:
            if entry.y is None:
                continue
            y = np.asarray(entry.y, float).ravel()
            if not y.size:
                continue
            ink = base
            if entry.key:
                ink = QColor.fromHsv(
                    round(base.hsvHue() + GOLDEN_ANGLE * HUE_DEGREES * entry.key) % HUE_DEGREES,
                    max(MIN_SERIES_SATURATION, base.saturation()),
                    max(MIN_SERIES_BRIGHTNESS, base.value()),
                )
            label = entry.label
            plotted.append(Series(y, label if isinstance(label, str) and label else f"Y {entry.index + 1}", ink))
        return plotted
