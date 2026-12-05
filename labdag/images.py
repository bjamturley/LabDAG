"""Image values, pixel access, and previews in the editor."""

import sys

import numpy as np
from PyQt6.QtCore import QRect, QRectF, Qt
from PyQt6.QtGui import (
    QColor,
    QColorSpace,
    QGuiApplication,
    QImage,
    QImageReader,
    QPainter,
)
from PyQt6.QtWidgets import QApplication, QWidget

from labdag.graph import VALUE_TYPES, DataType


def pixels(image, *, bgr=False):
    """Copies the pixels into an RGBA array, or a three-channel BGR array."""
    channels = 3 if bgr else 4
    if image.isNull():
        return np.empty((0, 0, channels), np.uint8)
    frame = image.convertToFormat(
        QImage.Format.Format_BGR888 if bgr else QImage.Format.Format_RGBA8888
    )
    data = frame.constBits().asarray(frame.sizeInBytes())
    return np.ndarray(
        (frame.height(), frame.width(), channels),
        np.uint8,
        data,
        strides=(frame.bytesPerLine(), channels, 1),
    ).copy()


class Image(QImage):
    @classmethod
    def read(cls, path):
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            raise ValueError(reader.errorString())
        return cls(image)

    def __str__(self):
        return f"{self.width()} x {self.height()} pixels"

    @classmethod
    def from_array(cls, data, *, bgr=False):
        """Copies grayscale, RGB, or RGBA pixels. Set bgr for three-channel BGR input."""
        if not isinstance(data, np.ndarray):
            raise ValueError("Image conversion requires an array.")
        if data.ndim == 2:
            encoding = QImage.Format.Format_Grayscale8
        elif data.ndim == 3 and data.shape[2] == 3:
            encoding = QImage.Format.Format_BGR888 if bgr else QImage.Format.Format_RGB888
        elif data.ndim == 3 and data.shape[2] == 4:
            encoding = QImage.Format.Format_RGBA8888
        else:
            raise ValueError("Expected a height by width array of grayscale, RGB, or RGBA pixels.")
        if not data.size:
            raise ValueError("Image dimensions must be positive.")
        if data.dtype != np.uint8:
            if data.dtype.kind not in "iuf" or not np.isfinite(data).all():
                raise ValueError("Pixel values must be finite real numbers.")
            data = np.rint(np.clip(data, 0, 255)).astype(np.uint8)
        data = np.ascontiguousarray(data)
        height, width = data.shape[:2]
        return cls(QImage(data.data, width, height, data.strides[0], encoding).copy())

    def __reduce__(self):
        if self.isNull():
            return type(self), ()
        pixels = self.constBits().asstring(self.sizeInBytes())
        layout = self.width(), self.height(), self.bytesPerLine(), self.format()
        text = {key: self.text(key) for key in self.textKeys()}
        return type(self).from_pixels, (
            pixels,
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
    def from_pixels(cls, pixels, layout, table, profile, dpm_x, dpm_y, ratio, offset, text):
        image = cls(QImage(pixels, *layout).copy())
        if table:
            image.setColorTable(table)
        if profile:
            image.setColorSpace(QColorSpace.fromIccProfile(profile))
        image.setDotsPerMeterX(dpm_x)
        image.setDotsPerMeterY(dpm_y)
        image.setDevicePixelRatio(ratio)
        image.setOffset(offset)
        for key, value in text.items():
            image.setText(key, value)
        return image


class ImageView(QWidget):
    image = None
    image_key = None

    def set_image(self, image):
        self.image = image
        key = image.cacheKey() if image is not None else None
        if key != self.image_key:
            self.image_key = key
            self.update()

    def image_rect(self):
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRect(self.rect().topLeft(), size)
        target.moveCenter(self.rect().center())
        return target

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if self.image is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(self.image_rect(), self.image)


def image_preview():
    """Builds a view of an image, and returns it with the function that shows an image in it."""
    view = ImageView()
    return view, view.set_image


IMAGE_PATTERNS = "*.png *.jpeg *.jpg *.bmp *.gif *.webp *.tif *.tiff"

ImageType = DataType(
    "Image",
    color="#db799e",
    load_file=Image.read,
    file_filter=f"Images ({IMAGE_PATTERNS});;All files (*)",
    preview=image_preview,
)
VALUE_TYPES[QImage] = ImageType


def drawing_application():
    """Provides Qt fonts and a palette for drawing text on images."""
    app = QApplication.instance()
    if app is None:
        # Windows and macOS supply system fonts through their native Qt platforms.
        args = [] if sys.platform in {"win32", "darwin"} else ["-platform", "offscreen"]
        app = QApplication(["labdag", *args])
    if not isinstance(app, QGuiApplication):
        raise RuntimeError("Drawing text on images requires a QGuiApplication.")
    return app


def draw_label(painter, image, x, y, label, color, *, above=False):
    """Draws a label at a source pixel and keeps it inside the image."""
    metrics = painter.fontMetrics()
    width, height = metrics.horizontalAdvance(label) + 6, metrics.height() + 2
    x = max(0, min(x, image.width() - width))
    y = max(0, min(y - height if above else y, image.height() - height))
    tag = QRectF(x, y, width, height)
    painter.fillRect(tag, QColor(0, 0, 0, 205))
    painter.setPen(color)
    painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)


class ImagePreview:
    """Shows the latest image from a node's `out` port."""

    def figure(self):
        return ImageView()

    def draw(self, figure):
        figure.set_image(self.sent.get("out"))
