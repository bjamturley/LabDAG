"""Spatial transforms, color adjustments, and shape annotations for images and videos."""

from __future__ import annotations

from math import isfinite

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import (
    QColor,
    QImage,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QTransform,
)

import labdag as ld
from labdag.geometry import SEGMENT_VERTICES, BoxType, GeometryInput, Line, Point, Shape, ShapeType
from labdag.media import images
from labdag.media.images import Image, ImageType
from labdag.media.video import GraphicsNode, still

SMOOTH = Qt.TransformationMode.SmoothTransformation


class Dimensions(GraphicsNode):
    """Passes each frame through and reports its width and height in pixels."""

    KIND = "labdag.dimensions"
    width = ld.Out(ld.Number)
    height = ld.Out(ld.Number)

    def update(self, ports: set[str]):
        super().update(ports)
        image = still(self.current_frame)
        self.width = image.width() if image is not None else None
        self.height = image.height() if image is not None else None


class Crop(GraphicsNode):
    """Keeps the pixels that overlap the box. A missing box keeps the full frame.

    Wire a Box to select a rectangle in source pixels. A box outside the frame clears the output.
    """

    KIND = "labdag.crop"
    box = GeometryInput(BoxType)

    def transform(self, image: QImage) -> QImage | None:
        if self.box is None:
            return image
        region = self.box.bounds.intersected(QRectF(image.rect()))
        if region.isEmpty():
            return None
        return Image(image.copy(region.toAlignedRect()))


class Resize(GraphicsNode):
    """Scales each frame to the exact width and height in pixels."""

    KIND = "labdag.resize"
    width = ld.In(ld.Number, 640, is_required=True)
    height = ld.In(ld.Number, 480, is_required=True)

    def transform(self, image: QImage) -> Image:
        if not all(float(n).is_integer() and n > 0 for n in (self.width, self.height)):
            raise ValueError("Width and height must be positive whole numbers.")
        resized = image.scaled(int(self.width), int(self.height), transformMode=SMOOTH)
        if resized.isNull():
            raise ValueError("Could not resize the image to the requested dimensions.")
        return Image(resized)


class Rotate(GraphicsNode):
    """Rotates each frame clockwise by degrees and expands it to fit."""

    KIND = "labdag.rotate"
    degrees = ld.In(ld.Number, 90, is_required=True)

    def transform(self, image: QImage) -> Image:
        if not isfinite(self.degrees):
            raise ValueError("Rotation must be finite.")
        return Image(image.transformed(QTransform().rotate(self.degrees), SMOOTH))


class Flip(GraphicsNode):
    """Flips each frame horizontally, vertically, or both."""

    KIND = "labdag.flip"
    axis = ld.In(ld.Text, "Horizontal", choices=("Horizontal", "Vertical", "Both"))

    def transform(self, image: QImage) -> Image:
        return Image(image.mirrored(self.axis != "Vertical", self.axis != "Horizontal"))


class Grayscale(GraphicsNode):
    """Converts each frame to Rec. 601 grayscale and preserves alpha."""

    KIND = "labdag.grayscale"

    def transform(self, image: QImage) -> Image:
        rgba = images.pixels(image)
        luma = np.rint(rgba[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32))
        rgba[..., :3] = luma[..., None]
        return Image.from_array(rgba)


class Invert(GraphicsNode):
    """Inverts the RGB channels and preserves alpha."""

    KIND = "labdag.invert"

    def transform(self, image: QImage) -> Image:
        inverted = Image(image.convertToFormat(QImage.Format.Format_RGBA8888))
        inverted.invertPixels()
        return inverted


class Difference(GraphicsNode):
    """Shows the absolute RGB difference from a reference image of the same size.

    Equal colors produce black. The output keeps the source frame's alpha channel.
    """

    KIND = "labdag.difference"
    reference = ld.In(ImageType)

    def transform(self, image: QImage) -> Image | None:
        if self.reference is None:
            return None
        if image.size() != self.reference.size():
            raise ValueError("The frame and reference must have the same dimensions.")
        rgba = images.pixels(image)
        reference = images.pixels(self.reference)
        delta = np.subtract(rgba[..., :3], reference[..., :3], dtype=np.int16)
        rgba[..., :3] = np.abs(delta)
        return Image.from_array(rgba)


def pixel_path(shape: Point | Shape) -> QPainterPath:
    """Returns the filled region in frame pixels, with one-pixel points and lines."""
    if isinstance(shape, Point):
        shape = Shape((shape,))
    if not shape.points:
        return QPainterPath()
    bounds = shape.bounds
    if bounds.isNull():
        path = QPainterPath()
        path.addRect(bounds.x(), bounds.y(), 1, 1)
        return path
    segment = isinstance(shape, Line) or (type(shape) is Shape and len(shape.points) == SEGMENT_VERTICES)
    if bounds.isEmpty() or segment:
        path = QPainterPath()
        path.addPolygon(shape.vertices())
        return QPainterPathStroker().createStroke(path)
    return shape.path()


class Mask(GraphicsNode):
    """Keeps pixels inside the shape. Invert keeps the outside. A missing shape passes the frame."""

    KIND = "labdag.mask"
    shape = ld.In(ShapeType)
    invert = ld.In(ld.Bool)

    def transform(self, image: QImage) -> QImage:
        if self.shape is None:
            return image
        region = pixel_path(self.shape)
        if not self.invert:
            frame = QPainterPath()
            frame.addRect(QRectF(image.rect()))
            region = frame.subtracted(region)
        result = Image(image.convertToFormat(QImage.Format.Format_ARGB32))
        with QPainter(result) as painter:
            painter.scale(1 / result.devicePixelRatio(), 1 / result.devicePixelRatio())
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillPath(region, Qt.GlobalColor.black)
        return result


class Overlay(GraphicsNode):
    """Draws shape outlines in row order. Each row has a distinct color and an optional label."""

    KIND = "labdag.overlay"
    shapes = ld.Stack(shape=ld.In(ShapeType), label=ld.In(ld.Text))

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.app = None

    def transform(self, image: QImage) -> QImage:
        layers = [(row.key, shape, row.label) for row in self.shapes if isinstance(shape := row.shape, Point | Shape)]
        if not layers:
            return image
        if any(label for _, _, label in layers):
            self.app = images.drawing_application()
        result = Image(image.convertToFormat(QImage.Format.Format_ARGB32))
        frame = QRectF(result.rect())
        with QPainter(result) as painter:
            painter.scale(1 / result.devicePixelRatio(), 1 / result.devicePixelRatio())
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            for key, shape, label in layers:
                path = pixel_path(shape)
                # A golden-angle step separates the hues of consecutive rows.
                color = QColor.fromHsvF((0.1 + key * 0.61803398875) % 1, 0.75, 1)
                painter.strokePath(path, QPen(color, 2))
                visible = path.boundingRect().intersected(frame)
                if isinstance(label, str) and label and not visible.isEmpty():
                    images.draw_label(painter, result, visible.left(), visible.top(), label, color, above=True)
        return result
