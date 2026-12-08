"""Live images from a selected camera."""

from __future__ import annotations

from typing import TYPE_CHECKING

import labdag as ld
from labdag.media.images import Image, ImagePreview, ImageType
from labdag.plugins.default._devices import CaptureSource

if TYPE_CHECKING:
    from PyQt6.QtMultimedia import QCameraDevice, QVideoFrame

MENU = "system"


class Camera(ImagePreview, CaptureSource):
    """Shows and sends images from the selected camera while the graph plays."""

    KIND = "labdag.camera"
    out = ld.Out(ImageType, should_keep_latest=True)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.active = None
        self.session = None

    def available_devices(self):
        from PyQt6.QtMultimedia import QMediaDevices  # noqa: PLC0415 - Load the multimedia backend on device access.

        for device in sorted(QMediaDevices.videoInputs(), key=lambda device: bytes(device.id())):
            yield device.description(), device

    def device_key(self, _label: str, device: QCameraDevice):
        return bytes(device.id()).hex()

    def capture(self, frame: QVideoFrame):
        if frame.isValid():
            image = frame.toImage()
            if not image.isNull():
                self.out = Image(image)

    def media_error(self, _error: object, message: str):
        self.active = None
        self.report(message)

    def start(self):
        self.stop()
        from PyQt6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaDevices, QVideoSink  # noqa: PLC0415 - Load the multimedia backend on device access.

        device = self.selected_device()
        if device is None:
            device = QMediaDevices.defaultVideoInput()
        if device.isNull():
            raise ValueError("No camera available.")
        session = QMediaCaptureSession()
        camera = QCamera(device, session)
        sink = QVideoSink(session)
        session.setCamera(camera)
        session.setVideoSink(sink)
        camera.errorOccurred.connect(self.media_error)
        sink.videoFrameChanged.connect(self.capture)
        self.session = session
        self.active = self.device
        try:
            camera.start()
        except Exception:
            self.stop()
            raise

    def update(self, ports: set[str]):
        if "device" in ports and self.device != self.active:
            self.graph.call(self.start)

    def stop(self):
        self.active = None
        if self.session is not None:
            self.session.videoSink().videoFrameChanged.disconnect(self.capture)
            self.session.camera().stop()
            self.session = None
