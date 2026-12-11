from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import TypeVar
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QComboBox, QLabel, QLineEdit, QPushButton, QSlider, QWidget

import labdag as ld
from labdag.graph import Graph
from labdag.loader import load
from labdag.media.images import read_pixels
from labdag.node import Node
from labdag.plugins.basler import BaslerCamera, convert_frame
from labdag.plugins.basler._settings import CameraNumber, DeviceInput, Features, FrameRate, Limits
from labdag.ui.editors import make_port_editor
from labdag.ui.scene import Scene

assert load()["basler"] == [BaslerCamera]

# The kind of widget that a test looks for in an editor.
ChildT = TypeVar("ChildT", bound=QWidget)


@pytest.fixture
def emulated(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PYLON_CAMEMU", "1")
    pylon = pytest.importorskip("pypylon.pylon")
    devices = [
        device
        for device in pylon.TlFactory.GetInstance().EnumerateDevices()
        if device.GetDeviceClass() == "BaslerCamEmu"
    ]
    assert devices, "The pylon installation needs camera emulation support."
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(BaslerCamera)
    node.serial = devices[0].GetSerialNumber()
    try:
        yield graph, node, errors
    finally:
        graph.pause()


def wait_for(graph: Graph, condition: Callable):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        graph.flush(should_limit_to_pending=True)
        if condition():
            return
        time.sleep(0.005)
    pytest.fail("Timed out waiting for the Basler camera.")


def find_child(widget: QWidget, kind: type[ChildT]) -> ChildT:
    """Returns the first widget of a kind inside an editor."""
    found = widget.findChild(kind)
    assert found is not None
    return found


def read_editor_limits(node: BaslerCamera, name: str) -> Limits:
    """Returns the limits that the editor of a camera number shows."""
    port = node.inputs[name]
    assert isinstance(port, CameraNumber)
    limits = port.limits
    assert limits is not None
    return limits


def test_basler_reports_optional_sdk_only_on_play(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "pypylon", None)
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(BaslerCamera)
    assert not errors
    graph.play()
    graph.flush()
    assert errors == ["BaslerCamera: Install the Basler SDK with 'uv sync --extra basler'."]
    assert node.sent == {"connected": False}
    graph.pause()


def test_automatic_discovery_selects_only_camera_or_matching_serial(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys.modules[BaslerCamera.__module__], "read_cached_addresses", list)
    node = Graph().add(BaslerCamera)
    factory = Mock()
    first, second = Mock(), Mock()
    first.GetSerialNumber.return_value = "123"
    second.GetSerialNumber.return_value = "456"
    factory.EnumerateDevices.return_value = [first]
    assert node.find_device(factory) is first

    factory.EnumerateDevices.return_value = [first, second]
    with pytest.raises(ValueError, match="Available: 123, 456"):
        node.find_device(factory)
    node.serial = "456"
    node.graph.flush()
    assert node.find_device(factory) is second
    factory.CreateTl.assert_not_called()


@pytest.mark.usefixtures("app")
def test_camera_sliders_track_manual_values_and_updated_limits():
    node = Graph().add(BaslerCamera)
    port = node.inputs["exposure_us"]
    assert isinstance(port, CameraNumber)
    sent = []
    widget, show = make_port_editor(port, sent.append)
    slider = find_child(widget, QSlider)
    edit = find_child(widget, QLineEdit)
    show(-1)
    assert not slider.isEnabled()
    assert not edit.text()
    port.limits = Limits(80, 1000000, None, 5000)
    show(-1)
    assert slider.isEnabled()
    assert slider.minimum() < slider.value() < slider.maximum()
    assert edit.text() == "5000"
    assert not find_child(widget, QPushButton).isEnabled()
    assert not sent
    slider.setValue(slider.minimum())
    slider.setValue(slider.maximum())
    assert sent == [80, 1000000]
    show(sent[-1])
    assert edit.text() == "1000000"
    edit.setText("1234.56789")
    edit.returnPressed.emit()
    show(sent[-1])
    assert edit.text() == "1234.56789"
    assert sent == [80, 1000000, 1234.56789]
    assert 0 < slider.value() < slider.maximum() // 2
    port.limits = Limits(10, 500, 5, 100)
    show(-1)
    assert slider.value() == 18
    slider.setValue(19)
    assert sent[-1] == 105
    show(105)
    edit.setText("106")
    edit.returnPressed.emit()
    assert edit.text() == "105"
    assert len(sent) == 4
    port.limits = Limits(10, 10, 1, 10)
    show(-1)
    assert not slider.isEnabled()
    assert len(sent) == 4
    port.limits = Limits(80, 1000000, 1, 5000)
    show(-1)
    slider.setValue(4000)
    assert sent[-1] == 3482


@pytest.mark.usefixtures("app")
def test_paused_editor_switches_camera_features_and_refreshes(monkeypatch: pytest.MonkeyPatch):
    module = sys.modules[BaslerCamera.__module__]
    devices = {"111": Mock(), "222": Mock()}
    for serial, device in devices.items():
        device.GetModelName.return_value = f"Model {serial}"
    monkeypatch.setattr(module, "discover_devices", lambda _factory: devices.copy())
    sdk = Mock()
    monkeypatch.setitem(sys.modules, "pypylon", SimpleNamespace(pylon=sdk))
    first = Features(
        ("Mono8", "Mono10"),
        ("Line1", "Software", "Line3"),
        ("GainAll", "Framecounter"),
        Limits(80, 1000000, None, 5000),
        Limits(136, 542, 1, 136),
        Limits(0.1, 80, None, 80),
    )
    second = Features(("Mono12",), ("Software",), (), Limits(10, 2500, 5), None)
    read = Mock(side_effect=[first, second])
    monkeypatch.setattr(module.Features, "read", read)
    scene = Scene({"basler": [BaslerCamera]})
    node = scene.add(BaslerCamera, QPointF())
    assert node is not None
    serial_input, exposure = node.inputs["serial"], node.inputs["exposure_us"]
    assert isinstance(serial_input, DeviceInput)
    assert isinstance(exposure, CameraNumber)

    def find_field(name: str) -> QWidget:
        return scene.node_items[node].fields[node, name][0]

    def settle():
        scene.graph.flush()
        scene.refresh()
        wait_for(scene.graph, lambda: serial_input.status != "Searching…")
        scene.refresh()

    def choose(serial: str):
        picker = find_child(find_field("serial"), QComboBox)
        picker.setCurrentIndex(picker.findData(serial))
        picker.textActivated.emit(picker.currentText())
        settle()

    try:
        settle()
        assert not scene.graph.is_playing
        assert tuple(node.inputs["serial"].choices) == ("", "111", "222")
        read.assert_not_called()
        choose("111")
        assert node.serial == "111"
        assert node.inputs["line"].choices == ("Line1", "Line3")
        fps_widget = find_field("frame_rate")
        fps_slider = find_child(fps_widget, QSlider)
        fps_edit = find_child(fps_widget, QLineEdit)
        assert fps_slider.value() == fps_slider.maximum()
        assert fps_edit.text() == "80"
        assert find_child(find_field("exposure_us"), QLineEdit).text() == "5000"
        saved = scene.graph.dump()["nodes"][0]["values"]
        assert all(saved[name] == -1 for name in ("frame_rate", "gain", "exposure_us"))
        assert node.frame_rate == -1
        fps_slider.setValue(fps_slider.maximum() // 2)
        settle()
        assert node.frame_rate == pytest.approx(40.05)
        fps_edit.setText("29.97")
        fps_edit.returnPressed.emit()
        settle()
        assert node.frame_rate == pytest.approx(29.97)
        assert fps_slider.value() == round((29.97 - 0.1) / 79.9 * fps_slider.maximum())
        for outside in (0, 81):
            with pytest.raises(ValueError, match="frame_rate"):
                node.inputs["frame_rate"].receive(outside)
        find_child(fps_widget, QPushButton).click()
        settle()
        assert node.frame_rate == -1
        assert fps_edit.text() == "80"
        assert fps_slider.value() == fps_slider.maximum()
        assert tuple(node.inputs["pixel_format"].choices) == ("", "Mono8", "Mono10")
        assert node.inputs["metadata.0.field"].choices == ("Block ID", "Timestamp (ticks)", "Frame ID", "Gain")
        assert "136 to 542" in find_child(find_field("gain"), QLabel).text()
        widget = find_field("gain")
        slider = find_child(widget, QSlider)
        edit = find_child(widget, QLineEdit)
        assert edit.text() == "136"
        slider.setValue(slider.maximum())
        settle()
        assert node.gain == 542
        assert edit.text() == "542"
        edit.setText("150")
        edit.returnPressed.emit()
        settle()
        assert slider.value() == 14
        assert node.gain == 150
        find_child(widget, QPushButton).click()
        settle()
        assert node.gain == -1
        assert edit.text() == "136"
        assert slider.value() == 0
        gain = node.inputs["gain"]
        for value in (-1, 136, 542):
            assert gain.receive(value) == value
        for value in (0, 136.5, 543):
            with pytest.raises(ValueError, match="gain"):
                gain.receive(value)
        choose("222")
        assert node.inputs["mode"].choices == ("Continuous", "Software")
        assert tuple(node.inputs["pixel_format"].choices) == ("", "Mono12")
        assert "gain" in node.find_hidden_ports()
        assert "frame_rate" in node.find_hidden_ports()
        scene.graph.push(node, "metadata")
        assert node.inputs["metadata.1.field"].choices == ("Block ID", "Timestamp (ticks)")
        assert node.inputs["exposure_us"].receive(15) == 15
        with pytest.raises(ValueError, match="step 5"):
            node.inputs["exposure_us"].receive(16)
        assert sdk.InstantCamera.return_value.Close.call_count == 2
        devices.clear()
        find_child(find_field("serial"), QPushButton).click()
        settle()
        assert node.serial == "222"
        assert tuple(node.inputs["serial"].choices) == ("",)
        assert exposure.limits is None
        saved = scene.graph.dump()
        (restored,) = Graph().load(saved, [BaslerCamera])
        assert isinstance(restored, BaslerCamera)
        assert restored.serial == "222"
    finally:
        scene.graph.close()


def test_cached_gige_discovery_ignores_stale_entries_and_verifies_serials(monkeypatch: pytest.MonkeyPatch):
    module = sys.modules[BaslerCamera.__module__]
    monkeypatch.setattr(module, "read_cached_addresses", lambda: ["192.0.2.1", "192.0.2.2", "192.0.2.3"])
    node = Graph().add(BaslerCamera)
    factory = Mock()
    factory.EnumerateDevices.return_value = []
    transport = factory.CreateTl.return_value
    first, second = Mock(), Mock()
    first.GetSerialNumber.return_value = "123"
    second.GetSerialNumber.return_value = "456"
    replies = [(False, None), (True, first), (True, second)]
    transport.AnnounceRemoteDevice.side_effect = replies * 2
    with pytest.raises(ValueError, match="Available: 123, 456"):
        node.find_device(factory)
    node.serial = "456"
    node.graph.flush()
    assert node.find_device(factory) is second
    assert transport.RenounceRemoteDevice.call_count == 4


def test_direct_gige_lookup_retries_and_checks_serial():
    node = Graph().add(BaslerCamera)
    node.ip_address = "192.0.2.1"
    node.serial = "123"
    node.graph.flush()
    factory = Mock()
    transport = factory.CreateTl.return_value
    device = Mock()
    device.GetSerialNumber.return_value = "123"
    transport.AnnounceRemoteDevice.side_effect = [(False, None), (True, device), (True, device)]
    assert node.find_device(factory) is device
    factory.CreateTl.assert_called_once_with("BaslerGigE")
    transport.AnnounceRemoteDevice.assert_called_with(node.ip_address)
    transport.RenounceRemoteDevice.assert_called_once_with(node.ip_address)
    factory.EnumerateDevices.assert_not_called()

    node.serial = "456"
    node.graph.flush()
    with pytest.raises(ValueError, match="has serial 123, expected 456"):
        node.find_device(factory)
    assert transport.RenounceRemoteDevice.call_count == 2


def test_direct_gige_lookup_fails_for_a_silent_address():
    node = Graph().add(BaslerCamera)
    node.ip_address = "192.0.2.2"
    node.graph.flush()
    factory = Mock()
    factory.CreateTl.return_value.AnnounceRemoteDevice.return_value = False, None
    with pytest.raises(ValueError, match="No Basler GigE camera found"):
        node.find_device(factory)
    factory.EnumerateDevices.assert_not_called()


def test_camera_defaults_read_controls_without_writing(monkeypatch: pytest.MonkeyPatch):
    node = Graph().add(BaslerCamera)
    genicam = SimpleNamespace(IsReadable=bool, IsAvailable=bool)
    monkeypatch.setitem(sys.modules, "pypylon", SimpleNamespace(genicam=genicam))
    camera = Mock()
    nodes = {
        "ExposureTimeAbs": SimpleNamespace(Value=2750),
        "GainRaw": SimpleNamespace(Value=141),
        "ExposureAuto": SimpleNamespace(Value="Continuous"),
        "GainAuto": SimpleNamespace(Value="Continuous"),
        "AcquisitionFrameRateEnable": SimpleNamespace(Value=True),
        "AcquisitionFrameRateAbs": SimpleNamespace(Value=50, Min=0.1, Max=120, HasInc=lambda: False),
        "ResultingFrameRateAbs": SimpleNamespace(Value=49.98),
    }
    camera.GetNodeMap.return_value.GetNode.side_effect = nodes.get
    before = {name: parameter.Value for name, parameter in nodes.items()}
    node.set_limits("exposure_us", Limits(80, 1000000, 1))
    node.set_limits("gain", Limits(136, 542, 1))
    node.rate = FrameRate(camera)
    node.set_controls(camera, {"exposure_us", "gain", "frame_rate"})
    assert read_editor_limits(node, "exposure_us").current == 2750
    assert read_editor_limits(node, "gain").current == 141
    assert read_editor_limits(node, "frame_rate").current == 49.98
    assert {name: parameter.Value for name, parameter in nodes.items()} == before


def test_continuous_frame_rate_changes_live_and_resets(emulated: tuple):
    graph, node, errors = emulated
    graph.play()
    graph.flush()
    camera = node.camera
    original = camera.AcquisitionFrameRate.Value
    enabled = camera.AcquisitionFrameRateEnable.Value
    node.frame_rate = 29.97
    graph.flush()
    assert node.camera is camera
    assert camera.AcquisitionFrameRateEnable.Value
    assert camera.AcquisitionFrameRate.Value == pytest.approx(29.97)
    node.frame_rate = -1
    graph.flush()
    assert camera.AcquisitionFrameRate.Value == original
    assert camera.AcquisitionFrameRateEnable.Value == enabled
    for mode in ("Software", "Hardware"):
        node.mode = mode
        graph.flush()
        assert "frame_rate" in node.find_hidden_ports()
    assert not errors


def test_legacy_frame_rate_tracks_sensor_ceiling_and_restores_camera(monkeypatch: pytest.MonkeyPatch):
    control = SimpleNamespace(Value=50, Min=0.001, Max=1000000, HasInc=lambda: False)
    enable = SimpleNamespace(Value=False)
    resulting_rate = SimpleNamespace(Value=81.41)
    nodes = {
        "AcquisitionFrameRateAbs": control,
        "AcquisitionFrameRateEnable": enable,
        "ResultingFrameRateAbs": resulting_rate,
    }
    camera = Mock()
    camera.GetNodeMap.return_value.GetNode.side_effect = nodes.get
    monkeypatch.setitem(sys.modules, "pypylon", SimpleNamespace(genicam=SimpleNamespace(IsReadable=bool)))
    rate = FrameRate(camera)
    measured = rate.read_limits()
    assert measured is not None
    assert measured.high == pytest.approx(81.41)
    rate.set_rate(30)
    assert enable.Value
    assert control.Value == 30
    rate.restore()
    assert not enable.Value
    assert control.Value == 50
    resulting_rate.Value = 19.97
    lowered = rate.read_limits()
    assert lowered is not None
    assert lowered.high == pytest.approx(19.97)


def test_software_capture_publishes_one_complete_frame_per_trigger(emulated: tuple):
    graph, node, errors = emulated
    node.mode = "Software"
    node.pixel_format = "Mono12"
    node.exposure_us, node.gain = 1500, 2
    graph.push(node, "metadata")
    node.metadata[1].field = "Timestamp (ticks)"
    source = graph.add(type("Source", (ld.Node,), {"out": ld.Out(ld.Trigger)}))
    graph.connect(source, "out", node, "capture")
    frames = []

    def changed(owner: Node, port: str):
        if owner is node and port == "frame_ready":
            frames.append(dict(node.sent))

    graph.changed = changed
    graph.play()
    graph.flush()
    assert not errors
    assert node.sent == {"connected": True}
    camera = node.camera
    assert camera.ExposureTime.Value == pytest.approx(1500)
    assert camera.Gain.Value == pytest.approx(2, abs=0.001)

    for count in (1, 2):
        source.out = True
        wait_for(graph, lambda count=count: len(frames) == count)
    first, second = frames
    assert second["metadata.0.out"] == first["metadata.0.out"] + 1
    assert "metadata.1.out" in first
    raw = first["raw"]
    assert raw.dtype == np.uint16
    assert raw.max() > 255
    np.testing.assert_array_equal(read_pixels(first["out"])[:, :, 0], raw >> 4)
    assert not np.shares_memory(raw, second["raw"])

    node.exposure_us = 2500
    graph.flush()
    assert node.camera is camera
    assert camera.ExposureTime.Value == pytest.approx(2500)
    assert not errors


def test_mode_change_discards_queued_frames_and_releases_camera(emulated: tuple):
    graph, node, errors = emulated
    modes = []

    def changed(owner: Node, port: str):
        if owner is node and port == "frame_ready":
            modes.append(node.mode)

    graph.changed = changed
    graph.play()
    wait_for(graph, lambda: "frame_ready" in node.sent)
    old = node.camera
    node.mode = "Hardware"
    # A continuous frame queues behind the mode change while the graph waits.
    deadline = time.monotonic() + 5
    while graph.pending.qsize() < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert graph.pending.qsize() >= 2
    graph.flush()
    assert not old.IsOpen()
    assert node.camera.TriggerSource.Value == "Line1"
    assert set(modes) == {"Continuous"}
    assert not errors
    node.capture = True
    graph.flush()
    assert not errors
    hardware = node.camera
    graph.pause()
    assert not hardware.IsOpen()
    node.mode = "Software"
    graph.play()
    graph.flush()
    reopened = node.camera
    assert reopened.IsGrabbing()
    graph.remove(node)
    assert not reopened.IsOpen()


def test_unsupported_chunk_releases_camera_and_recovers(emulated: tuple):
    graph, node, errors = emulated
    node.metadata[0].field = "Line status"
    graph.play()
    graph.flush()
    assert errors
    assert "LineStatusAll" in errors[-1]
    assert node.camera is None
    assert node.sent == {"connected": False}
    node.metadata[0].field = "Block ID"
    wait_for(graph, lambda: "frame_ready" in node.sent)
    assert node.sent["connected"]


def test_capture_retries_after_camera_becomes_available(monkeypatch: pytest.MonkeyPatch):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(BaslerCamera)
    node.mode = "Software"
    camera = Mock()
    camera.CanWaitForFrameTriggerReady.return_value = False
    monkeypatch.setitem(sys.modules, "pypylon", SimpleNamespace(pylon=Mock()))
    available = False

    def open_camera(_chunks: frozenset):
        if not available:
            raise ValueError("Camera offline")
        node.camera, node.thread = camera, Mock()

    monkeypatch.setattr(node, "open_camera", open_camera)
    graph.play()
    try:
        node.fire("capture")
        graph.flush()
        assert errors == ["BaslerCamera: Camera offline"]
        available = True
        node.fire("capture")
        graph.flush()
        camera.ExecuteSoftwareTrigger.assert_called_once_with()
        assert node.connected
    finally:
        graph.pause()


def test_conversion_error_fails_only_its_frame(monkeypatch: pytest.MonkeyPatch):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(BaslerCamera)
    monkeypatch.setitem(sys.modules, "pypylon", SimpleNamespace(pylon=SimpleNamespace(TimeoutHandling_Return=0)))
    camera = Mock()
    camera.IsCameraDeviceRemoved.return_value = False
    camera.IsGrabbing.return_value = True
    frames = []
    for block in range(3):
        grab_result = MagicMock()
        grab_result.GrabSucceeded.return_value = True
        grab_result.GetBlockID.return_value = block
        grab_result.Array = np.full((2, 2), block, dtype=np.uint8)
        frames.append(grab_result)
    camera.RetrieveResult.side_effect = lambda *_args: frames.pop(0) if frames else None
    converted = SimpleNamespace(Array=np.zeros((2, 2), dtype=np.uint8))
    converter = Mock()
    converter.Convert.side_effect = [converted, RuntimeError("Unsupported pixel format"), converted]

    def open_camera(_chunks: frozenset):
        node.camera = camera
        node.thread = threading.Thread(target=node.grab, args=(camera, converter))
        node.thread.start()

    monkeypatch.setattr(node, "open_camera", open_camera)
    blocks = []

    def changed(owner: Node, port: str):
        if owner is node and port == "frame_ready":
            blocks.append(node.sent["metadata.0.out"])

    graph.changed = changed
    graph.play()
    try:
        wait_for(graph, lambda: len(blocks) == 2)
        assert blocks == [0, 2]
        assert errors == ["BaslerCamera: Unsupported pixel format"]
        assert not graph.copy_failures()
        assert node.camera is camera
        assert node.connected
    finally:
        graph.pause()


def test_chunk_values_come_from_the_grab_result(monkeypatch: pytest.MonkeyPatch):
    graph = Graph()
    node = graph.add(BaslerCamera, {"metadata": [0, 1, 2, 3]})
    monkeypatch.setattr(node, "open_camera", lambda _chunks: None)
    for entry, field in zip(node.metadata, ("Frame ID", "Exposure (us)", "Gain", "Line status"), strict=True):
        entry.field = field
    graph.play()
    chunks = {
        "ChunkFrameID": 271,
        "ChunkExposureTime": 357.5,
        "ChunkGain": 2,
        "ChunkLineStatusAll": 5,
    }

    grab_result = Mock()
    grab_result.__enter__ = Mock(return_value=grab_result)
    grab_result.__exit__ = Mock(return_value=False)
    grab_result.GrabSucceeded.return_value = True
    grab_result.GetChunkNode.side_effect = lambda key: SimpleNamespace(Value=chunks[key])
    grab_result.Array = np.zeros((2, 2), dtype=np.uint8)
    graph.queue(
        lambda: node.publish(grab_result, convert_frame(grab_result, Mock(Convert=lambda grabbed: grabbed))), node
    )
    graph.flush()
    assert [node.sent[f"metadata.{i}.out"] for i in range(4)] == list(chunks.values())
    assert node.sent["frame_ready"]


def test_legacy_gige_frame_counter_gain_and_timestamp(monkeypatch: pytest.MonkeyPatch):
    graph = Graph()
    node = graph.add(BaslerCamera, {"metadata": [0, 1, 2]})
    monkeypatch.setattr(node, "open_camera", lambda _chunks: None)
    for entry, field in zip(node.metadata, ("Frame ID", "Gain", "Timestamp (ticks)"), strict=True):
        entry.field = field
    graph.play()
    node.chunk_names = {"FrameID": "Framecounter", "Gain": "GainAll", "Timestamp": "Timestamp"}
    grab_result = Mock()
    grab_result.__enter__ = Mock(return_value=grab_result)
    grab_result.__exit__ = Mock(return_value=False)
    grab_result.GrabSucceeded.return_value = True
    grab_result.GetTimeStamp.return_value = 0
    chunks = {"ChunkFramecounter": 42, "ChunkGainAll": 150, "ChunkTimestamp": 12345}
    grab_result.GetChunkNode.side_effect = lambda key: SimpleNamespace(Value=chunks[key])
    grab_result.Array = np.zeros((2, 2), dtype=np.uint8)
    graph.queue(
        lambda: node.publish(grab_result, convert_frame(grab_result, Mock(Convert=lambda grabbed: grabbed))), node
    )
    graph.flush()
    assert [node.sent[f"metadata.{i}.out"] for i in range(3)] == [42, 150, 12345]
