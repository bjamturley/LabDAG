"""The rules that every node of every plugin meets, and the names that plugins build on."""

import json
import sys
import threading
import time
from unittest.mock import Mock

import pytest
from PyQt6 import QtMultimedia

import labdag as ld
from labdag.graph import Failure, Graph
from labdag.loader import load

PLUGINS = load()
NODES = [cls for classes in PLUGINS.values() for cls in classes]
# The members of a node that a plugin calls or defines.
MEMBERS = (
    "start",
    "update",
    "stop",
    "relinked",
    "hidden_ports",
    "figure",
    "draw",
    "touch",
    "wired",
    "emit",
    "set_choices",
    "report",
    "post",
    "background",
)


@pytest.fixture
def no_devices(monkeypatch):
    """Leaves the camera, the microphone, and the speakers of the computer alone."""
    devices = Mock()
    devices.videoInputs.return_value = []
    devices.defaultVideoInput.return_value.isNull.return_value = True
    monkeypatch.setattr(QtMultimedia, "QMediaDevices", devices)
    driver = Mock()
    driver.query_devices.return_value = []
    monkeypatch.setitem(sys.modules, "sounddevice", driver)


@pytest.mark.parametrize("cls", NODES, ids=lambda cls: cls.KIND)
def test_node_describes_itself_loads_again_and_stops_its_threads(app, no_devices, cls):
    assert cls.__doc__
    failures = []
    graph = Graph(failed=failures.append)
    node = graph.add(cls)
    assert node.hidden_ports() <= {*node.inputs, *node.outputs, *node.stacks}

    data = json.loads(json.dumps(graph.dump()))
    assert data["nodes"][0]["kind"] == cls.KIND
    copy = Graph()
    (restored,) = copy.load(data, NODES)
    assert type(restored) is cls
    assert copy.dump() == data

    before = set(threading.enumerate())
    graph.play()
    graph.flush()
    graph.pause()
    deadline = time.monotonic() + 5
    while set(threading.enumerate()) - before and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not set(threading.enumerate()) - before
    assert all(isinstance(failure, Failure) and failure.node is node for failure in failures)


def test_plugins_find_the_names_they_build_on():
    assert sorted(ld.__all__) == [
        "Any",
        "Array",
        "BACKLOG",
        "Bool",
        "CONVERTIBLE",
        "Color",
        "DataType",
        "FileInput",
        "In",
        "List",
        "Node",
        "Number",
        "ObjectNode",
        "Out",
        "Path",
        "Record",
        "Stack",
        "Text",
        "Trigger",
        "VALUE_TYPES",
        "value_type",
    ]
    assert all(hasattr(ld, name) for name in ld.__all__)
    assert all(callable(getattr(ld.Node, name)) for name in MEMBERS)
