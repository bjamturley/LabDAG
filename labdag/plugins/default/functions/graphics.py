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
from labdag.media.images import RGB_CHANNELS, Image, ImageType
from labdag.media.video import GraphicsNode, read_still
from labdag.plugins.default._figure import GOLDEN_ANGLE

SMOOTH = Qt.TransformationMode.SmoothTransformation
# Rec. 601 weights of red, green, and blue in luma.
REC_601_LUMA = (0.299, 0.587, 0.114)
# The hue of the first overlay row, as a fraction of the hue circle.
FIRST_HUE = 0.1
# The saturation of overlay outlines.
OUTLINE_SATURATION = 0.75
# The width of overlay outlines in pixels.
OUTLINE_WIDTH = 2


class Dimensions(GraphicsNode):
    """Passes each frame through and reports its width and height in pixels."""

    KIND = "labdag.dimensions"
    width = ld.Out(ld.Number)
    height = ld.Out(ld.Number)

    def update(self, ports: set[str]):
        super().update(ports)
        image = read_still(self.current_frame)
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
        if not all(float(size).is_integer() and size > 0 for size in (self.width, self.height)):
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
        rgba = images.read_pixels(image)
        luma = np.rint(rgba[..., :RGB_CHANNELS] @ np.array(REC_601_LUMA, np.float32))
        rgba[..., :RGB_CHANNELS] = luma[..., None]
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
        rgba = images.read_pixels(image)
        reference = images.read_pixels(self.reference)
        delta = np.subtract(rgba[..., :RGB_CHANNELS], reference[..., :RGB_CHANNELS], dtype=np.int16)
        rgba[..., :RGB_CHANNELS] = np.abs(delta)
        return Image.from_array(rgba)


def to_pixel_path(shape: Point | Shape) -> QPainterPath:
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
    is_segment = isinstance(shape, Line) or (type(shape) is Shape and len(shape.points) == SEGMENT_VERTICES)
    if bounds.isEmpty() or is_segment:
        path = QPainterPath()
        path.addPolygon(shape.list_vertices())
        return QPainterPathStroker().createStroke(path)
    return shape.build_path()


class Mask(GraphicsNode):
    """Keeps pixels inside the shape. Invert keeps the outside. A missing shape passes the frame."""

    KIND = "labdag.mask"
    shape = ld.In(ShapeType)
    invert = ld.In(ld.Bool)

    def transform(self, image: QImage) -> QImage:
        if self.shape is None:
            return image
        region = to_pixel_path(self.shape)
        if not self.invert:
            frame = QPainterPath()
            frame.addRect(QRectF(image.rect()))
            region = frame.subtracted(region)
        masked = Image(image.convertToFormat(QImage.Format.Format_ARGB32))
        with QPainter(masked) as painter:
            painter.scale(1 / masked.devicePixelRatio(), 1 / masked.devicePixelRatio())
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillPath(region, Qt.GlobalColor.black)
        return masked


class Overlay(GraphicsNode):
    """Draws shape outlines in row order. Each row has a distinct color and an optional label."""

    KIND = "labdag.overlay"
    shapes = ld.Stack(shape=ld.In(ShapeType), label=ld.In(ld.Text))

    def transform(self, image: QImage) -> QImage:
        layers = [
            (entry.key, entry.shape, entry.label) for entry in self.shapes if isinstance(entry.shape, Point | Shape)
        ]
        if not layers:
            return image
        if any(label for _, _, label in layers):
            images.ensure_drawing_application()
        annotated = Image(image.convertToFormat(QImage.Format.Format_ARGB32))
        frame = QRectF(annotated.rect())
        with QPainter(annotated) as painter:
            painter.scale(1 / annotated.devicePixelRatio(), 1 / annotated.devicePixelRatio())
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            for key, shape, label in layers:
                path = to_pixel_path(shape)
                color = QColor.fromHsvF((FIRST_HUE - key * GOLDEN_ANGLE) % 1, OUTLINE_SATURATION, 1)
                painter.strokePath(path, QPen(color, OUTLINE_WIDTH))
                visible = path.boundingRect().intersected(frame)
                if isinstance(label, str) and label and not visible.isEmpty():
                    images.draw_label(painter, annotated, visible.left(), visible.top(), label, color, is_above=True)
        return annotated
