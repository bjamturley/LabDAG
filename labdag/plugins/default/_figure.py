"""Shared preview and image output for resizable figures."""

from typing import NamedTuple

import numpy as np
from PyQt6.QtCore import QSize, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import QWidget

import labdag as ld
from labdag.images import Image, ImageType, drawing_application
from labdag.preview import FIGURE

INK = "#4c9be8"


class Series(NamedTuple):
    values: np.ndarray
    label: str
    color: QColor


class FigureView(QWidget):
    resized = pyqtSignal(QSize)

    def __init__(self, paint):
        super().__init__()
        self.paint = paint
        self.args = ()

    def plot(self, *args):
        self.args = args
        self.update()

    def resizeEvent(self, event):
        self.resized.emit(event.size())

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), self.palette().base())
            if self.args:
                self.paint(painter, self.rect(), self.palette(), *self.args)


class FigureNode(ld.Node):
    clear = ld.In(ld.Trigger)
    image = ld.Out(ImageType)
    image_size = FIGURE
    blank = False

    def update(self, ports):
        if any(port.rsplit(".", 1)[-1] in self.data_inputs for port in ports):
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

    def figure(self):
        view = FigureView(self.paint)
        view.resized.connect(self.resize_image)
        return view

    def resize_image(self, size):
        if size != self.image_size:
            self.image_size = size
            self.touch()

    def draw(self, figure):
        args = () if self.blank else self.data()
        figure.plot(*args)


class SeriesPlot(FigureNode):
    """Draw named Y series on a shared scale. Each series takes one array."""

    series = ld.Stack(minimum=1, y=ld.In(ld.Array), label=ld.In(ld.Text, beside="y"))
    color = ld.In(ld.Color, INK)
    data_inputs = ("x", "y")

    def read_series(self):
        base = QColor(self.color)
        items = []
        for index, (key, row) in enumerate(zip(self.stacks["series"], self.series, strict=True)):
            if row.y is None:
                continue
            y = np.asarray(row.y, float).ravel()
            if not y.size:
                continue
            ink = base
            if key:
                ink = QColor.fromHsv(
                    (base.hsvHue() + 137 * key) % 360,
                    max(145, base.saturation()),
                    max(160, base.value()),
                )
            items.append(Series(y, row.label or f"Y {index + 1}", ink))
        return items
