"""Shared preview and image output for resizable figures."""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

import numpy as np
from PyQt6.QtCore import QSize
from PyQt6.QtGui import QColor, QImage, QPainter

import labdag as ld
from labdag.media.images import Image, ImageType, drawing_application
from labdag.preview import FIGURE
from labdag.ui.chart import INK, FigureView, Series


class FigureNode(ld.Node[FigureView]):
    """Paints the data of a subclass in its figure and sends the painting as an image.

    A subclass names the inputs that hold its data, the function that paints the data,
    and the method that reads the data.
    """

    clear = ld.In(ld.Trigger)
    image = ld.Out(ImageType)
    data_inputs: ClassVar[tuple[str, ...]]
    # Takes a painter, the rectangle to fill, the palette, and the data.
    paint: Callable[..., None]

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.app = None
        self.blank = False
        self.image_size = FIGURE

    def data_changed(self, ports: set[str]) -> bool:
        return bool(ports.intersection(self.data_inputs))

    def data(self) -> tuple:
        """Returns the arguments of paint after the palette, or nothing for a blank figure."""
        raise NotImplementedError

    def update(self, ports: set[str]) -> None:
        if self.data_changed(ports):
            self.blank = False
        elif "clear" in ports:
            self.blank = True
        args = () if self.blank else self.data()
        if not args:
            self.image = None
            return
        self.app = drawing_application()
        image = Image(self.image_size, QImage.Format.Format_RGB32)
        palette = self.app.palette()
        image.fill(palette.base().color())
        with QPainter(image) as painter:
            self.paint(painter, image.rect(), palette, *args)
        self.image = image

    def figure(self) -> FigureView:
        view = FigureView(self.paint)
        view.resized.connect(self.resize_image)
        return view

    def resize_image(self, size: QSize) -> None:
        if size != self.image_size:
            self.image_size = size
            self.touch()

    def draw(self, figure: FigureView) -> None:
        args = () if self.blank else self.data()
        figure.set_plot(*args)


class SeriesPlot(FigureNode):
    """Draw named Y series on a shared scale. Each series takes one array."""

    series = ld.Stack(minimum=1, y=ld.In(ld.Array), label=ld.In(ld.Text, beside="y"))
    color = ld.In(ld.Color, INK)

    def data_changed(self, ports: set[str]) -> bool:
        return any(row.has_changed(ports, "y") for row in self.series) or any(
            row.has_changed(ports, "x") for row in getattr(self, "axes", ())
        )

    def read_series(self) -> list[Series]:
        base = QColor(self.color)
        items = []
        for row in self.series:
            if row.y is None:
                continue
            y = np.asarray(row.y, float).ravel()
            if not y.size:
                continue
            ink = base
            if row.key:
                ink = QColor.fromHsv(
                    (base.hsvHue() + 137 * row.key) % 360,
                    max(145, base.saturation()),
                    max(160, base.value()),
                )
            label = row.label
            items.append(Series(y, label if isinstance(label, str) and label else f"Y {row.index + 1}", ink))
        return items
