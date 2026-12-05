"""Live images from the default camera."""

import labdag as ld
from labdag.images import Image, ImagePreview, ImageType

MENU = "system"


class Camera(ImagePreview, ld.Node):
    """Shows and sends images from the default camera while the graph plays."""

    KIND = "labdag.camera"
    out = ld.Out(ImageType, latest=True)
    session = None

    def capture(self, frame):
        if frame.isValid():
            image = frame.toImage()
            if not image.isNull():
                self.out = Image(image)

    def media_error(self, error, message):
        self.report(message)

    def start(self):
        from PyQt6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaDevices, QVideoSink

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

    def stop(self):
        if self.session is not None:
            self.session.videoSink().videoFrameChanged.disconnect(self.capture)
            self.session.camera().stop()
            self.session = None
