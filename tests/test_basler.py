from __future__ import annotations

import sys
import time
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import labdag as ld
from labdag.graph import Graph
from labdag.loader import load
from labdag.media.images import pixels
from labdag.node import Node

(BaslerCamera,) = load()["basler"]


@pytest.fixture
def emulated(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PYLON_CAMEMU", "1")
    pylon = pytest.importorskip("pypylon.pylon")
    devices = [
        info for info in pylon.TlFactory.GetInstance().EnumerateDevices() if info.GetDeviceClass() == "BaslerCamEmu"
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

    def changed(owner: Node, port: str) -> None:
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
    np.testing.assert_array_equal(pixels(first["out"])[:, :, 0], raw >> 4)
    assert not np.shares_memory(raw, second["raw"])

    node.exposure_us = 2500
    graph.flush()
    assert node.camera is camera
    assert camera.ExposureTime.Value == pytest.approx(2500)
    assert not errors


def test_mode_change_discards_queued_frames_and_releases_camera(emulated: tuple):
    graph, node, errors = emulated
    modes = []

    def changed(owner: Node, port: str) -> None:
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

    def open_camera(_chunks: frozenset) -> None:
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

    class Result:
        Array = np.zeros((2, 2), dtype=np.uint8)

        def __enter__(self):
            return self

        def __exit__(self, *_: object):
            pass

        def GrabSucceeded(self) -> bool:
            return True

        def GetChunkNode(self, key: str) -> SimpleNamespace:
            return SimpleNamespace(Value=chunks[key])

    graph.queue(lambda: node.publish(Result(), SimpleNamespace(Convert=lambda r: r)), node)
    graph.flush()
    assert [node.sent[f"metadata.{i}.out"] for i in range(4)] == list(chunks.values())
    assert node.sent["frame_ready"]
