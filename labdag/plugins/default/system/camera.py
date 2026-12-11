"""Live images from a selected camera."""

from __future__ import annotations

from typing import TYPE_CHECKING

import labdag as ld
from labdag.media.images import Image, ImagePreview, ImageType
from labdag.plugins.default._devices import CaptureSource

if TYPE_CHECKING:
    from collections.abc import Iterator

    from PyQt6.QtMultimedia import QCamera, QCameraDevice, QMediaCaptureSession, QVideoFrame, QVideoSink

MENU = "system"


class Camera(ImagePreview, CaptureSource["QCameraDevice"]):
    """Shows and sends images from the selected camera while the graph plays."""

    KIND = "labdag.camera"
    out = ld.Out(ImageType, should_keep_latest=True)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        # The value of the device input that started the camera.
        self.active_device = None
        # The capture session of the current run, with its camera and video sink.
        self.session: tuple[QMediaCaptureSession, QCamera, QVideoSink] | None = None

    def list_devices(self) -> Iterator[tuple[str, QCameraDevice]]:
        from PyQt6.QtMultimedia import QMediaDevices

        for device in sorted(QMediaDevices.videoInputs(), key=lambda device: bytes(device.id())):
            yield device.description(), device

    def identify_device(self, _label: str, device: QCameraDevice) -> str:
        return bytes(device.id()).hex()

    def capture(self, frame: QVideoFrame):
        if frame.isValid():
            image = frame.toImage()
            if not image.isNull():
                self.out = Image(image)

    def report_media_error(self, _error: object, message: str):
        self.active_device = None
        self.report(message)

    def start(self):
        self.stop()
        from PyQt6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaDevices, QVideoSink

        device = self.resolve_device()
        if device is None:
            device = QMediaDevices.defaultVideoInput()
        if device.isNull():
            raise ValueError("No camera available.")
        session = QMediaCaptureSession()
        camera = QCamera(device, session)
        sink = QVideoSink(session)
        session.setCamera(camera)
        session.setVideoSink(sink)
        camera.errorOccurred.connect(self.report_media_error)
        sink.videoFrameChanged.connect(self.capture)
        self.session = session, camera, sink
        self.active_device = self.device
        camera.start()

    def update(self, ports: set[str]):
        if "device" in ports and self.device != self.active_device:
            self.graph.call(self.start)

    def stop(self):
        self.active_device = None
        if self.session is not None:
            _, camera, sink = self.session
            sink.videoFrameChanged.disconnect(self.capture)
            camera.stop()
            self.session = None
