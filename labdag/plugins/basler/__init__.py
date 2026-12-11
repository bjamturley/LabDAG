"""Image acquisition from Basler cameras through the optional pypylon SDK."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
from dataclasses import replace
from ipaddress import IPv4Address
from pathlib import Path
from typing import TYPE_CHECKING

import labdag as ld
from labdag.media.images import Image, ImagePreview, ImageType, ImageView
from labdag.plugins.basler._settings import (
    SEARCHING,
    USE_CAMERA,
    CameraChoice,
    CameraNumber,
    DeviceInput,
    Features,
    FrameRate,
    Limits,
)
from labdag.ports import EMPTY_CHOICES

if TYPE_CHECKING:
    import numpy as np
    from pypylon import pylon

# Frame fields that every camera supplies without a data chunk.
FRAME_FIELDS = ("Block ID", "Timestamp (ticks)")
# Frame fields that require the camera to append a data chunk.
CHUNKS = {
    "Frame ID": "FrameID",
    "Exposure (us)": "ExposureTime",
    "Gain": "Gain",
    "Line status": "LineStatusAll",
}
# The names that older GigE cameras give some of the chunks.
LEGACY_CHUNKS = {"FrameID": "Framecounter", "Gain": "GainAll"}
AUTO = {"": "Auto (one camera)"}
CURRENT = {"": "Keep current pixel format"}
MODES = ("Continuous", "Software", "Hardware")
FIELDS = (*FRAME_FIELDS, *CHUNKS)
# The prefix of the MAC address of a Basler device, from the IEEE identifier of Basler AG.
BASLER_MAC_PREFIX = b"00-30-53-"
# The seconds that the lookup in the Windows ARP cache can take.
ARP_TIMEOUT = 2
# The milliseconds that a software capture waits for the camera to accept a frame trigger.
TRIGGER_READY_TIMEOUT_MS = 10
# The milliseconds between the packets that keep a GigE stream open through a stateful firewall.
FIREWALL_TRAVERSAL_MS = 1000
# The milliseconds that the grab thread waits for a frame before it checks whether the camera
# closed.
RETRIEVE_TIMEOUT_MS = 50


def read_cached_addresses() -> list[str]:
    """Returns the IPv4 addresses of the Basler devices in the Windows ARP cache.

    Discovery tries these addresses when a firewall drops the replies to its broadcast.
    """
    if sys.platform != "win32":
        return []
    arp = Path(os.environ["SYSTEMROOT"]) / "System32" / "arp.exe"
    try:
        listing = subprocess.run(
            [str(arp), "-a"],
            capture_output=True,
            check=True,
            timeout=ARP_TIMEOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    addresses = {}
    for row in listing.stdout.splitlines():
        match row.lower().split():
            case [address, mac, *_] if mac.startswith(BASLER_MAC_PREFIX):
                addresses[address.decode("ascii")] = None
    return list(addresses)


def find_gige_device(transport: pylon.GigETransportLayer, address: str) -> pylon.DeviceInfo | None:
    is_found, device = transport.AnnounceRemoteDevice(address)
    if not is_found:
        return None
    transport.RenounceRemoteDevice(address)
    return device


def discover_devices(factory: pylon.TlFactory, serial: str = "") -> dict[str, pylon.DeviceInfo]:
    devices = {device.GetSerialNumber(): device for device in factory.EnumerateDevices()}
    if not serial or serial not in devices:
        known = {device.GetIpAddress() for device in devices.values() if device.GetDeviceClass() == "BaslerGigE"}
        for address in read_cached_addresses():
            if address in known:
                continue
            device = find_gige_device(factory.CreateTl("BaslerGigE"), address)
            if device is not None:
                devices[device.GetSerialNumber()] = device
                if serial in devices:
                    break
    return devices


def label_devices(devices: dict[str, pylon.DeviceInfo]) -> dict[str, str]:
    return AUTO | {serial: f"{serial} · {device.GetModelName()}" for serial, device in sorted(devices.items())}


def convert_frame(grab_result: pylon.GrabResult, converter: pylon.ImageFormatConverter) -> tuple[np.ndarray, Image]:
    """Copies the raw pixels of a grabbed frame and converts them to an 8-bit image.

    Raises the failure of the grab or of the conversion.
    """
    if not grab_result.GrabSucceeded():
        raise RuntimeError(grab_result.GetErrorDescription())
    return grab_result.Array, Image.from_array(converter.Convert(grab_result).Array)


class BaslerCamera(ImagePreview, ld.Node[ImageView]):
    """Captures 2D images from a Basler camera. Install with `uv sync --extra basler`.

    Leave ip_address blank for automatic discovery. Choose Auto for a single camera
    or select a serial. Refresh scans again and reads the camera's settings. For a direct GigE
    connection, enter an IPv4 address. A supplied serial must match that camera.
    Close the camera in pylon Viewer before you play the graph.
    Choose Continuous for a live stream,
    Software to take one frame per capture trigger, or Hardware to trigger on the chosen line.
    A blank pixel format keeps the camera format. Exposure, gain, and frame rate show the
    camera's settings until you drag a slider or type an override. Use camera clears an
    override. A manual exposure or gain turns off the matching automatic control.
    Cameras with GainRaw in place of Gain take integer gain values in camera units.
    In Continuous mode, frame_rate limits frames per second. Use camera restores the
    original rate setting. Longer exposures can lower the maximum rate.

    out shows an 8-bit preview. raw carries the original pixel values as a NumPy array.
    Block ID identifies the transport block. Timestamp uses camera ticks (0 if unavailable).
    Other metadata needs a camera that supplies its chunk. Line status is a bit mask.
    frame_ready fires after all outputs for a frame arrive.
    """

    KIND = "labdag.basler.camera"
    serial = DeviceInput(ld.Text, choices=AUTO, should_sort_choices=False)
    ip_address = DeviceInput(ld.Text)
    mode = ld.In(ld.Text, "Continuous", choices=MODES, should_sort_choices=False)
    line = CameraChoice(ld.Text, "Line1", choices=EMPTY_CHOICES)
    capture = ld.In(ld.Trigger)
    exposure_us = CameraNumber(ld.Number, USE_CAMERA, is_required=True)
    gain = CameraNumber(ld.Number, USE_CAMERA, is_required=True)
    frame_rate = CameraNumber(ld.Number, USE_CAMERA, is_required=True)
    pixel_format = CameraChoice(ld.Text, choices=CURRENT, should_sort_choices=False)
    metadata = ld.Stack(
        field=ld.In(ld.Text, "Block ID", choices=FIELDS),
        out=ld.Out(ld.Number),
    )
    connected = ld.Out(ld.Bool)
    out = ld.Out(ImageType)
    raw = ld.Out(ld.Array)
    frame_ready = ld.Out(ld.Trigger)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.camera: pylon.InstantCamera | None = None
        self.rate: FrameRate | None = None
        # The settings that the open camera took at start.
        self.settings = None
        # The thread that grabs the frames of the open camera.
        self.thread: threading.Thread | None = None
        # The name that the camera gives each enabled chunk.
        self.chunk_names: dict[str, str] = {}
        # The serial and the address of the latest scan.
        self.selection: tuple[str | None, str | None] | None = None
        # The number of the latest scan. A probe with another number discards its findings.
        self.scan = 0
        self.probe_lock = threading.Lock()
        # The node's own copies of its inputs, whose editors show the camera list and SDK limits.
        self.device_inputs = {name: port for name, port in self.inputs.items() if isinstance(port, DeviceInput)}
        self.camera_numbers = {name: port for name, port in self.inputs.items() if isinstance(port, CameraNumber)}
        for port in self.device_inputs.values():
            port.refresh = self.refresh_devices
        # The camera numbers that the camera lacks.
        self.unsupported: set[str] = set()

    def apply_features(self, features: Features | None):
        """Sets the choices and the limits of the editors from the features of a camera.

        None restores the editors of an offline camera, and each saved value stays.
        """
        lines = tuple(source for source in features.sources if source.startswith("Line")) if features else ()
        modes = ["Continuous"]
        if not features or "Software" in features.sources:
            modes.append("Software")
        if not features or lines:
            modes.append("Hardware")
        self.set_choices("mode", tuple(modes))
        self.set_choices("line", lines or EMPTY_CHOICES)
        formats = features.formats if features else ()
        self.set_choices("pixel_format", CURRENT | {name: name for name in formats})
        self.set_limits("exposure_us", features.exposure if features else None)
        self.set_limits("gain", features.gain if features else None)
        self.set_limits("frame_rate", features.frame_rate if features else None)
        if features is None:
            self.unsupported.clear()
        fields = FIELDS
        if features:
            fields = FRAME_FIELDS + tuple(
                field
                for field, name in CHUNKS.items()
                if name in features.chunks or LEGACY_CHUNKS.get(name) in features.chunks
            )
        self.stack_choices["metadata", "field"] = fields, "Block ID"
        for entry in self.metadata:
            self.set_choices(entry.format_port("field"), fields)

    def set_limits(self, name: str, limits: Limits | None):
        port = self.camera_numbers[name]
        port.limits = limits
        port.is_bounded = limits is not None
        if limits is None:
            port.low, port.high = -math.inf, math.inf
            self.unsupported.add(name)
        else:
            port.low, port.high = limits.low, limits.high
            self.unsupported.discard(name)
        self.graph.changed(self, name)

    def refresh_devices(self, *, should_force: bool = False):
        selection = self.serial, self.ip_address
        if not should_force and self.selection == selection:
            return
        self.selection = selection
        if self.graph.is_playing and not should_force:
            return
        self.scan += 1
        request = self.scan
        self.device_inputs["serial"].status = SEARCHING
        self.graph.changed(self, "serial")
        if self.camera is None:
            self.apply_features(None)

        def probe():
            labels, features, status = AUTO, None, ""
            try:
                from pypylon import pylon

                factory = pylon.TlFactory.GetInstance()
                serial, address = selection
                devices = discover_devices(factory)
                if address:
                    direct = find_gige_device(factory.CreateTl("BaslerGigE"), str(IPv4Address(address.strip())))
                    if direct is not None:
                        devices[direct.GetSerialNumber()] = direct
                    device = direct if direct and (not serial or direct.GetSerialNumber() == serial) else None
                else:
                    device = devices.get(serial) if serial or len(devices) != 1 else next(iter(devices.values()))
                labels = label_devices(devices)
                if device is None:
                    status = "Select a camera" if devices else "No cameras found"
                elif request == self.scan and self.camera is None:
                    with self.probe_lock:
                        if request != self.scan:
                            return
                        camera = pylon.InstantCamera(factory.CreateDevice(device))
                        # Suppress pylon's default configuration writes during inspection.
                        camera.RegisterConfiguration(
                            pylon.ConfigurationEventHandler(), pylon.RegistrationMode_ReplaceAll, pylon.Cleanup_Delete
                        )
                        try:
                            camera.Open()
                            features = Features.read(camera)
                        finally:
                            camera.Close()
            except Exception as error:  # noqa: BLE001 - The serial editor shows the failure, and editing goes on.
                status = str(error)

            def finish():
                if request != self.scan or selection != (self.serial, self.ip_address):
                    return
                self.device_inputs["serial"].status = status
                self.set_choices("serial", labels)
                self.graph.changed(self, "serial")
                if self.camera is None:
                    self.apply_features(features)

            self.graph.queue(finish, self, is_active=lambda: self in self.graph.rank)

        threading.Thread(target=probe, daemon=True).start()

    def find_hidden_ports(self) -> set[str]:
        # An unsupported control with an override stays visible, so the user can clear it.
        hidden = {name for name in self.unsupported if self.values[name] == USE_CAMERA}
        if self.mode == "Hardware":
            return {"capture", "frame_rate"} | hidden
        if self.mode == "Software":
            return {"line", "frame_rate"} | hidden
        return {"line", "capture"} | hidden

    def read_settings(self) -> tuple[str | None, str | None, str | None, str | None, str | None, frozenset[str]]:
        """Returns the settings that take effect only when the camera opens."""
        fields = {entry.field for entry in self.metadata}
        chunks = frozenset(chunk for field, chunk in CHUNKS.items() if field in fields)
        if "Timestamp (ticks)" in fields:
            chunks |= {"Timestamp"}
        line = self.line if self.mode == "Hardware" else ""
        return self.serial, self.ip_address, self.mode, line, self.pixel_format, chunks

    def start(self):
        self.stop()
        self.scan += 1
        self.device_inputs["serial"].status = ""
        self.graph.changed(self, "serial")
        self.settings = self.read_settings()
        self.connected = False
        with self.probe_lock:
            self.open_camera(self.settings[-1])
        self.connected = True

    def update(self, ports: set[str]):
        if self.camera is None or self.read_settings() != self.settings:
            self.graph.call(self.start)
        elif ports & {"exposure_us", "gain", "frame_rate"}:
            self.set_controls(self.camera, ports)

        if "capture" in ports and self.mode == "Software" and self.camera is not None:
            from pypylon import pylon

            camera = self.camera
            if camera.CanWaitForFrameTriggerReady() and not camera.WaitForFrameTriggerReady(
                TRIGGER_READY_TIMEOUT_MS, pylon.TimeoutHandling_Return
            ):
                raise RuntimeError("Camera was busy when capture fired.")
            camera.ExecuteSoftwareTrigger()

    def find_device(self, factory: pylon.TlFactory) -> pylon.DeviceInfo:
        if self.ip_address:
            address = str(IPv4Address(self.ip_address.strip()))
            transport = factory.CreateTl("BaslerGigE")
            device = find_gige_device(transport, address)
            if device is None:
                # The network can drop a discovery datagram right after a stream closes.
                device = find_gige_device(transport, address)
            if device is None:
                raise ValueError(f"No Basler GigE camera found at {address}.")
            if self.serial and device.GetSerialNumber() != self.serial:
                raise ValueError(f"Camera at {address} has serial {device.GetSerialNumber()}, expected {self.serial}.")
            return device

        devices = discover_devices(factory, self.serial or "")
        self.set_choices("serial", label_devices(devices))
        if not devices:
            raise ValueError("No Basler camera found. For GigE, try entering the camera's ip_address.")
        if self.serial in devices:
            return devices[self.serial]
        if not self.serial and len(devices) == 1:
            return next(iter(devices.values()))
        raise ValueError(f"Select a camera by serial number. Available: {', '.join(devices)}.")

    def open_camera(self, chunks: frozenset[str]):
        try:
            from pypylon import pylon
        except ModuleNotFoundError as error:
            if error.name != "pypylon":
                raise
            raise RuntimeError("Install the Basler SDK with 'uv sync --extra basler'.") from error

        factory = pylon.TlFactory.GetInstance()
        device = self.find_device(factory)
        camera = pylon.InstantCamera(factory.CreateDevice(device))
        try:
            camera.Open()
            self.apply_features(Features.read(camera))
            if self.ip_address:
                # A direct connection adds its camera to the cameras that discovery found.
                found = self.device_inputs["serial"].choices
                labels = label_devices({device.GetSerialNumber(): device})
                self.set_choices("serial", found | labels if isinstance(found, dict) else labels)
            if device.GetDeviceClass() == "BaslerGigE":
                # Keep the UDP stream reachable through stateful firewalls.
                keepalive = camera.GetStreamGrabberNodeMap().GetNode("FirewallTraversalInterval")
                if keepalive is not None:
                    keepalive.TrySetValue(FIREWALL_TRAVERSAL_MS)
            if self.pixel_format:
                camera.PixelFormat.Value = self.pixel_format
            if self.mode == "Continuous":
                self.rate = FrameRate(camera)
            else:
                camera.TriggerSelector.Value = "FrameStart"
                camera.TriggerMode.Value = "On"
                camera.TriggerSource.Value = "Software" if self.mode == "Software" else self.line
            self.set_controls(camera, {"exposure_us", "gain", "frame_rate"})
            self.chunk_names = {}
            if "Timestamp" in chunks:
                # Some GigE cameras omit the transport timestamp in chunk mode.
                chunks = chunks - {"Timestamp"}
                if (
                    device.GetDeviceClass() == "BaslerGigE"
                    and camera.ChunkModeActive.TrySetValue(True)
                    and camera.ChunkSelector.TrySetValue("Timestamp")
                    and camera.ChunkEnable.TrySetValue(True)
                ):
                    self.chunk_names["Timestamp"] = "Timestamp"
            if chunks:
                if not camera.ChunkModeActive.TrySetValue(True):
                    raise ValueError("Camera lacks frame metadata chunks.")
                for chunk in sorted(chunks):
                    name = chunk
                    if not camera.ChunkSelector.TrySetValue(name):
                        name = LEGACY_CHUNKS.get(chunk)
                        if not name or not camera.ChunkSelector.TrySetValue(name):
                            raise ValueError(f"Camera lacks metadata: {chunk}.")
                    camera.ChunkEnable.Value = True
                    self.chunk_names[chunk] = name
            converter = pylon.ImageFormatConverter()
            converter.OutputPixelFormat = pylon.PixelType_RGB8packed
            camera.StartGrabbing(pylon.GrabStrategy_OneByOne)
            self.camera = camera
            thread = threading.Thread(target=self.grab, args=(camera, converter), daemon=True)
            thread.start()
            self.thread = thread
        except Exception:
            self.camera = None
            self.close_camera(camera)
            raise

    def set_controls(self, camera: pylon.InstantCamera, ports: set[str]):
        from pypylon import genicam

        for port, value, feature, legacy, auto in (
            ("exposure_us", self.exposure_us, "ExposureTime", "ExposureTimeAbs", "ExposureAuto"),
            ("gain", self.gain, "Gain", "GainRaw", "GainAuto"),
        ):
            # Start calls this without the check that holds updates while an input is empty.
            if port not in ports or value is None:
                continue
            nodes = camera.GetNodeMap()
            control = nodes.GetNode(feature)
            is_legacy = not genicam.IsAvailable(control)
            if is_legacy:
                control = nodes.GetNode(legacy)
            if value != USE_CAMERA:
                if port in self.unsupported:
                    raise ValueError(f"This camera lacks {port}. Select Use camera to continue.")
                self.camera_numbers[port].check(value)
                automatic = nodes.GetNode(auto)
                if genicam.IsReadable(automatic) and automatic.Value != "Off":
                    automatic.Value = "Off"
                if is_legacy and legacy == "GainRaw":
                    if not float(value).is_integer():
                        raise ValueError("This camera requires an integer raw gain.")
                    control.Value = int(value)
                else:
                    control.Value = value
            limits = self.camera_numbers[port].limits
            if limits is not None and genicam.IsReadable(control):
                self.set_limits(port, replace(limits, current=control.Value))

        if self.rate is not None and self.frame_rate is not None and ports & {"exposure_us", "frame_rate"}:
            if "exposure_us" in ports:
                # The camera's own rate lets the measurement find the new sensor ceiling.
                self.rate.restore()
                limits = self.rate.read_limits(should_measure=self.frame_rate != USE_CAMERA)
                self.set_limits("frame_rate", limits)
                if limits and self.frame_rate > limits.high and not self.is_wired("frame_rate"):
                    self.set_local("frame_rate", limits.high)
            self.camera_numbers["frame_rate"].check(self.frame_rate)
            self.rate.set_rate(self.frame_rate)
            if self.frame_rate == USE_CAMERA and "exposure_us" not in ports:
                self.set_limits("frame_rate", self.rate.read_limits())

    def grab(self, camera: pylon.InstantCamera, converter: pylon.ImageFormatConverter):
        """Converts each frame and queues its SDK buffer for one graph turn.

        The SDK bounds the number of buffers.
        """
        from pypylon import pylon

        def is_current() -> bool:
            return self.camera is camera

        try:
            while is_current():
                grab_result = camera.RetrieveResult(RETRIEVE_TIMEOUT_MS, pylon.TimeoutHandling_Return)
                if grab_result:
                    try:
                        pixels = convert_frame(grab_result, converter)
                    except Exception as error:  # noqa: BLE001 - publish raises the failure of this frame, and the grab goes on.
                        pixels = error
                    self.post(self.publish, grab_result, pixels, is_active=is_current)
                elif camera.IsCameraDeviceRemoved() or not camera.IsGrabbing():
                    self.post(
                        self.disconnect,
                        RuntimeError("Camera disconnected or acquisition stopped."),
                        is_active=is_current,
                    )
                    return
        except Exception as error:  # noqa: BLE001 - Report backend failures to the graph thread.
            self.post(self.disconnect, error, is_active=is_current)

    def publish(self, grab_result: pylon.GrabResult, pixels: tuple[np.ndarray, Image] | Exception):
        """Sends the outputs of one frame, or raises the failure of its grab or conversion."""
        with grab_result:
            if isinstance(pixels, Exception):
                raise pixels
            values = []
            for entry in self.metadata:
                field = entry.field
                # A row without a field clears its output.
                value = None
                if field == "Block ID":
                    value = grab_result.GetBlockID()
                elif field == "Timestamp (ticks)":
                    value = grab_result.GetTimeStamp()
                    if not value and "Timestamp" in self.chunk_names:
                        value = grab_result.GetChunkNode("ChunkTimestamp").Value
                elif isinstance(field, str):
                    chunk = CHUNKS[field]
                    value = grab_result.GetChunkNode("Chunk" + self.chunk_names.get(chunk, chunk)).Value
                values.append((entry, value))
        self.raw, self.out = pixels
        for entry, value in values:
            entry.out = value
        self.frame_ready = True

    def disconnect(self, error: Exception):
        self.stop()
        self.connected = False
        raise error

    def close_camera(self, camera: pylon.InstantCamera):
        rate, self.rate = self.rate, None
        try:
            if rate is not None:
                rate.restore()
        finally:
            camera.Close()

    def stop(self):
        camera, self.camera = self.camera, None
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if camera is not None:
            self.close_camera(camera)
