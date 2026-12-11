"""Image values, pixel access, and previews in the editor."""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import cache
from typing import cast

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QPoint, QRect, QRectF, Qt
from PyQt6.QtGui import (
    QColor,
    QColorSpace,
    QGuiApplication,
    QImage,
    QImageReader,
    QPainter,
    QPaintEvent,
)
from PyQt6.QtWidgets import QApplication, QWidget

import labdag as ld

# A grayscale image array has a height axis and a width axis.
IMAGE_DIMENSIONS = 2
RGB_CHANNELS = 3
RGBA_CHANNELS = 4
# The pixels of padding around the text of an image label, summed over both sides.
LABEL_PADDING_WIDTH = 6
LABEL_PADDING_HEIGHT = 2
# The opacity of the black backing of an image label, from 0 to 255.
LABEL_ALPHA = 205


def read_pixels(image: QImage, *, is_bgr: bool = False) -> np.ndarray:
    """Copies the pixels into an RGBA array, or a three-channel BGR array."""
    channels = RGB_CHANNELS if is_bgr else RGBA_CHANNELS
    if image.isNull():
        return np.empty((0, 0, channels), np.uint8)
    frame = image.convertToFormat(QImage.Format.Format_BGR888 if is_bgr else QImage.Format.Format_RGBA8888)
    # Qt returns a pointer for every image that is not null.
    bits = cast("sip.voidptr", frame.constBits()).asarray(frame.sizeInBytes())
    return np.ndarray(
        (frame.height(), frame.width(), channels),
        np.uint8,
        bits,
        strides=(frame.bytesPerLine(), channels, 1),
    ).copy()


class Image(QImage):
    @classmethod
    def read(cls, path: str) -> Image:
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            raise ValueError(reader.errorString())
        return cls(image)

    def __str__(self) -> str:
        return f"{self.width()} x {self.height()} pixels"

    @classmethod
    def from_array(cls, array: np.ndarray, *, is_bgr: bool = False) -> Image:
        """Copies grayscale, RGB, or RGBA pixels. Set is_bgr for three-channel BGR input."""
        if not isinstance(array, np.ndarray):
            raise ValueError("Image conversion requires an array.")  # noqa: TRY004 - Port conversion reports invalid input with ValueError.
        if array.ndim == IMAGE_DIMENSIONS:
            encoding = QImage.Format.Format_Grayscale8
        elif array.ndim == IMAGE_DIMENSIONS + 1 and array.shape[-1] == RGB_CHANNELS:
            encoding = QImage.Format.Format_BGR888 if is_bgr else QImage.Format.Format_RGB888
        elif array.ndim == IMAGE_DIMENSIONS + 1 and array.shape[-1] == RGBA_CHANNELS:
            encoding = QImage.Format.Format_RGBA8888
        else:
            raise ValueError("Expected a height by width array of grayscale, RGB, or RGBA pixels.")
        if not array.size:
            raise ValueError("Image dimensions must be positive.")
        if array.dtype != np.uint8:
            if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
                raise ValueError("Pixel values must be finite real numbers.")
            array = np.rint(np.clip(array, 0, np.iinfo(np.uint8).max)).astype(np.uint8)
        array = np.ascontiguousarray(array)
        height, width = array.shape[:IMAGE_DIMENSIONS]
        # Qt accepts a contiguous byte buffer. Its Python stub specifies bytes.
        buffer = cast("bytes", array.data)
        return cls(QImage(buffer, width, height, array.strides[0], encoding).copy())

    def __reduce__(self) -> tuple:
        if self.isNull():
            return type(self), ()
        bits = cast("sip.voidptr", self.constBits()).asstring(self.sizeInBytes())
        layout = self.width(), self.height(), self.bytesPerLine(), self.format()
        text = {key: self.text(key) for key in self.textKeys()}
        return type(self).from_pixels, (
            bits,
            layout,
            self.colorTable(),
            bytes(self.colorSpace().iccProfile()),
            self.dotsPerMeterX(),
            self.dotsPerMeterY(),
            self.devicePixelRatio(),
            self.offset(),
            text,
        )

    @classmethod
    def from_pixels(
        cls,
        bits: bytes,
        layout: tuple[int, int, int, QImage.Format],
        color_table: list[int],
        profile: bytes,
        dots_per_meter_x: int,
        dots_per_meter_y: int,
        pixel_ratio: float,
        offset: QPoint,
        text: dict[str, str],
    ) -> Image:
        image = cls(QImage(bits, *layout).copy())
        if color_table:
            image.setColorTable(color_table)
        if profile:
            image.setColorSpace(QColorSpace.fromIccProfile(profile))
        image.setDotsPerMeterX(dots_per_meter_x)
        image.setDotsPerMeterY(dots_per_meter_y)
        image.setDevicePixelRatio(pixel_ratio)
        image.setOffset(offset)
        for key, value in text.items():
            image.setText(key, value)
        return image


class ImageView(QWidget):
    def __init__(self):
        super().__init__()
        self.image: QImage | None = None
        self.image_key: int | None = None

    def set_image(self, image: QImage | None):
        self.image = image
        key = image.cacheKey() if image is not None else None
        if key != self.image_key:
            self.image_key = key
            self.update()

    def fit_image_rect(self) -> QRect:
        if self.image is None:
            return QRect()
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRect(self.rect().topLeft(), size)
        target.moveCenter(self.rect().center())
        return target

    def paintEvent(self, _event: QPaintEvent | None):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if self.image is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(self.fit_image_rect(), self.image)


def make_image_preview() -> tuple[ImageView, Callable[[QImage | None], None]]:
    """Builds a view of an image, and returns it with the function that shows an image in it."""
    view = ImageView()
    return view, view.set_image


IMAGE_PATTERNS = "*.png *.jpeg *.jpg *.bmp *.gif *.webp *.tif *.tiff"

ImageType: ld.DataType[Image] = ld.DataType(
    "Image",
    color="#db799e",
    load_file=Image.read,
    file_filter=f"Images ({IMAGE_PATTERNS});;All files (*)",
)
ld.register_python_type(QImage, ImageType)
ld.register_converter(ld.Array, read_pixels, sources=(ImageType,))
ld.register_converter(ld.Bool, bool, sources=(ImageType,))
ld.register_converter(ImageType, Image.from_array, sources=(ld.Array,))


@cache
def ensure_drawing_application() -> QGuiApplication:
    """Provides Qt fonts and a palette for drawing text on images.

    Creates the application if none exists, and keeps it until the process exits.
    """
    app = QApplication.instance()
    if app is None:
        # Windows and macOS supply system fonts through their native Qt platforms.
        args = [] if sys.platform in {"win32", "darwin"} else ["-platform", "offscreen"]
        app = QApplication(["labdag", *args])
    if not isinstance(app, QGuiApplication):
        raise TypeError("Drawing text on images requires a QGuiApplication.")
    return app


def draw_label(
    painter: QPainter,
    image: QImage,
    x: float,
    y: float,
    label: str,
    color: QColor | Qt.GlobalColor,
    *,
    is_above: bool = False,
):
    """Draws a label at a source pixel and keeps it inside the image."""
    metrics = painter.fontMetrics()
    width = metrics.horizontalAdvance(label) + LABEL_PADDING_WIDTH
    height = metrics.height() + LABEL_PADDING_HEIGHT
    x = max(0, min(x, image.width() - width))
    y = max(0, min(y - height if is_above else y, image.height() - height))
    tag = QRectF(x, y, width, height)
    painter.fillRect(tag, QColor(0, 0, 0, LABEL_ALPHA))
    painter.setPen(color)
    painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)


class ImagePreview:
    """Shows the latest image from a node's `out` port."""

    out: object

    def make_figure(self) -> ImageView:
        return ImageView()

    def draw(self, figure: ImageView, /):
        # The `out` port of a node with this preview sends images.
        figure.set_image(cast("QImage | None", self.out))
