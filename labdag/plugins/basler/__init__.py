"""Image acquisition from Basler cameras through the optional pypylon SDK."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import labdag as ld
from labdag.media.images import Image, ImagePreview, ImageType

if TYPE_CHECKING:
    from pypylon import pylon

# Frame fields that require the camera to append a data chunk.
CHUNKS = {
    "Frame ID": "FrameID",
    "Exposure (us)": "ExposureTime",
    "Gain": "Gain",
    "Line status": "LineStatusAll",
}


class BaslerCamera(ImagePreview, ld.Node):
    """Captures 2D images from a Basler camera. Install with `uv sync --extra basler`.

    Leave serial blank to use the only connected camera. Choose Continuous for a live stream,
    Software to take one frame per capture trigger, or Hardware to trigger on the chosen line.
    A blank pixel format keeps the camera format. Set exposure_us or gain to -1 to keep the
    camera's current setting. A manual value turns off the corresponding automatic control.

    out shows an 8-bit preview. raw carries the original pixel values as a NumPy array.
    Block ID identifies the transport block. Timestamp uses camera ticks (0 if unavailable).
    Other metadata requires support for the selected camera chunk. Line status is a bit mask.
    frame_ready fires after all outputs for a frame arrive.
    """

    KIND = "labdag.basler.camera"
    serial = ld.In(ld.Text)
    mode = ld.In(ld.Text, "Continuous", choices=("Continuous", "Software", "Hardware"))
    line = ld.In(ld.Text, "Line1")
    capture = ld.In(ld.Trigger)
    exposure_us = ld.In(ld.Number, -1.0)
    gain = ld.In(ld.Number, -1.0)
    pixel_format = ld.In(ld.Text)
    metadata = ld.Stack(
        field=ld.In(ld.Text, "Block ID", choices=("Block ID", "Timestamp (ticks)", *CHUNKS)),
        out=ld.Out(ld.Number),
    )
    connected = ld.Out(ld.Bool)
    out = ld.Out(ImageType)
    raw = ld.Out(ld.Array)
    frame_ready = ld.Out(ld.Trigger)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.camera = None
        self.settings = None
        self.thread = None

    def hidden_ports(self):
        if self.mode == "Hardware":
            return {"capture"}
        if self.mode == "Software":
            return {"line"}
        return {"line", "capture"}

    def configuration(self):
        chunks = frozenset(CHUNKS[m.field] for m in self.metadata if m.field in CHUNKS)
        line = self.line if self.mode == "Hardware" else ""
        return self.serial, self.mode, line, self.pixel_format, chunks

    def start(self):
        self.stop()
        self.settings = self.configuration()
        self.connected = False
        self.open_camera(self.settings[-1])
        self.connected = True

    def update(self, ports: set[str]):
        if self.camera is None or self.configuration() != self.settings:
            self.graph.call(self.start)
        elif ports & {"exposure_us", "gain"}:
            self.set_controls(self.camera, ports)

        if "capture" in ports and self.mode == "Software" and self.camera is not None:
            from pypylon import pylon  # noqa: PLC0415 - Load the optional camera SDK on device access.

            camera = self.camera
            if camera.CanWaitForFrameTriggerReady() and not camera.WaitForFrameTriggerReady(
                10, pylon.TimeoutHandling_Return
            ):
                raise RuntimeError("Camera was busy when capture fired.")
            camera.ExecuteSoftwareTrigger()

    def open_camera(self, chunks: frozenset[str]):
        try:
            from pypylon import pylon  # noqa: PLC0415 - Load the optional camera SDK on device access.
        except ModuleNotFoundError as error:
            if error.name != "pypylon":
                raise
            raise RuntimeError("Install the Basler SDK with 'uv sync --extra basler'.") from error

        factory = pylon.TlFactory.GetInstance()
        devices = {device.GetSerialNumber(): device for device in factory.EnumerateDevices()}
        if not devices:
            raise ValueError("No Basler camera found.")
        if self.serial in devices:
            device = devices[self.serial]
        elif not self.serial and len(devices) == 1:
            device = next(iter(devices.values()))
        else:
            raise ValueError(f"Select a camera by serial number. Available: {', '.join(devices)}.")

        camera = pylon.InstantCamera(factory.CreateDevice(device))
        try:
            camera.Open()
            if self.pixel_format:
                camera.PixelFormat.Value = self.pixel_format
            if self.mode != "Continuous":
                camera.TriggerSelector.Value = "FrameStart"
                camera.TriggerMode.Value = "On"
                camera.TriggerSource.Value = "Software" if self.mode == "Software" else self.line
            self.set_controls(camera, {"exposure_us", "gain"})
            if chunks:
                if not camera.ChunkModeActive.TrySetValue(True):  # noqa: FBT003 - The SDK takes the feature value by position.
                    raise ValueError("Camera does not support frame metadata chunks.")  # noqa: TRY301 - Close the camera if configuration fails.
                for chunk in sorted(chunks):
                    if not camera.ChunkSelector.TrySetValue(chunk):
                        raise ValueError(f"Camera lacks metadata: {chunk}.")  # noqa: TRY301 - Close the camera if configuration fails.
                    camera.ChunkEnable.Value = True
            converter = pylon.ImageFormatConverter()
            converter.OutputPixelFormat = pylon.PixelType_RGB8packed
            camera.StartGrabbing(pylon.GrabStrategy_OneByOne)
            self.camera = camera
            self.thread = threading.Thread(target=self.grab, args=(camera, converter), daemon=True)
            self.thread.start()
        except Exception:
            self.camera = None
            camera.Close()
            raise

    def set_controls(self, camera: pylon.InstantCamera, ports: set[str]):
        from pypylon import genicam  # noqa: PLC0415 - Load the optional camera SDK on device access.

        for port, feature, auto in (
            ("exposure_us", "ExposureTime", "ExposureAuto"),
            ("gain", "Gain", "GainAuto"),
        ):
            value = self.values[port]
            if port in ports and value != -1:
                nodes = camera.GetNodeMap()
                automatic = nodes.GetNode(auto)
                if genicam.IsReadable(automatic) and automatic.Value != "Off":
                    automatic.Value = "Off"
                nodes.GetNode(feature).Value = value

    def grab(self, camera: pylon.InstantCamera, converter: pylon.ImageFormatConverter):
        """Queues each SDK buffer for one graph turn. The SDK bounds the number of buffers."""
        from pypylon import pylon  # noqa: PLC0415 - Load the optional camera SDK on device access.

        def current() -> bool:
            return self.camera is camera

        try:
            while current():
                result = camera.RetrieveResult(50, pylon.TimeoutHandling_Return)
                if result:
                    self.post(self.publish, result, converter, active=current)
                elif camera.IsCameraDeviceRemoved() or not camera.IsGrabbing():
                    self.post(
                        self.disconnect, RuntimeError("Camera disconnected or acquisition stopped."), active=current
                    )
                    return
        except Exception as error:  # noqa: BLE001 - Report backend failures to the graph thread.
            self.post(self.disconnect, error, active=current)

    def publish(self, result: pylon.GrabResult, converter: pylon.ImageFormatConverter):
        with result:
            if not result.GrabSucceeded():
                raise RuntimeError(result.GetErrorDescription())
            values = []
            for entry in self.metadata:
                if entry.field == "Block ID":
                    value = result.GetBlockID()
                elif entry.field == "Timestamp (ticks)":
                    value = result.GetTimeStamp()
                else:
                    value = result.GetChunkNode("Chunk" + CHUNKS[entry.field]).Value
                values.append((entry, value))
            raw = result.Array
            image = Image.from_array(converter.Convert(result).Array)
        self.raw = raw
        self.out = image
        for entry, value in values:
            entry.out = value
        self.frame_ready = True

    def disconnect(self, error: Exception):
        self.stop()
        self.connected = False
        raise error

    def stop(self):
        if self.camera is not None:
            camera, self.camera = self.camera, None
            self.thread.join()
            camera.Close()
