"""Live images from a selected camera."""

import labdag as ld
from labdag.devices import CaptureSource
from labdag.images import Image, ImagePreview, ImageType

MENU = "system"


class Camera(ImagePreview, CaptureSource):
    """Shows and sends images from the selected camera while the graph plays."""

    KIND = "labdag.camera"
    out = ld.Out(ImageType, latest=True)
    session = None

    def available_devices(self):
        from PyQt6.QtMultimedia import QMediaDevices

        for device in sorted(QMediaDevices.videoInputs(), key=lambda device: bytes(device.id())):
            yield device.description(), device

    def device_key(self, label, device):
        return bytes(device.id()).hex()

    def capture(self, frame):
        if frame.isValid():
            image = frame.toImage()
            if not image.isNull():
                self.out = Image(image)

    def media_error(self, error, message):
        self.report(message)

    def start(self):
        self.touch("device")

    def update(self, ports):
        if "device" not in ports or (self.session is not None and self.device == self.active):
            return
        self.stop()
        from PyQt6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaDevices, QVideoSink

        device = self.selected_device()
        if device is None:
            device = QMediaDevices.defaultVideoInput()
        if device.isNull():
            raise ValueError("No camera available.")
        self.session = QMediaCaptureSession()
        camera = QCamera(device, self.session)
        sink = QVideoSink(self.session)
        self.session.setCamera(camera)
        self.session.setVideoSink(sink)
        camera.errorOccurred.connect(self.media_error)
        sink.videoFrameChanged.connect(self.capture)
        camera.start()
        self.active = self.device

    def stop(self):
        if self.session is not None:
            self.session.videoSink().videoFrameChanged.disconnect(self.capture)
            self.session.camera().stop()
            self.session = None
