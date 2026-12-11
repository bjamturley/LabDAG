"""The rules that every node of every plugin meets, and the names that plugins build on."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import threading
import time
from collections.abc import MutableMapping, MutableSequence, MutableSet
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PyQt6 import QtMultimedia

import labdag as ld
from labdag.graph import Failure, Graph
from labdag.loader import list_optional_plugins, load
from labdag.plugins.default.functions import Convert

IMPORT_ERRORS = {}
PLUGINS = load(failed=IMPORT_ERRORS)
NODES = [cls for classes in PLUGINS.values() for cls in classes]
# The members of a node that a plugin calls or defines.
MEMBERS = (
    "start",
    "update",
    "stop",
    "rewired",
    "find_hidden_ports",
    "make_figure",
    "draw",
    "touch",
    "fire",
    "has_required_values",
    "set_stack_choices",
    "is_wired",
    "emit",
    "set_choices",
    "report",
    "post",
    "run_in_background",
)


@pytest.fixture
def no_devices(monkeypatch: pytest.MonkeyPatch):
    """Leaves the camera, the microphone, and the speakers of the computer alone."""
    sdk = Mock()
    sdk.pylon.TlFactory.GetInstance.return_value.EnumerateDevices.return_value = []
    monkeypatch.setitem(sys.modules, "pypylon", sdk)
    monkeypatch.setattr("labdag.plugins.basler.read_cached_addresses", list)
    devices = Mock()
    devices.videoInputs.return_value = []
    devices.defaultVideoInput.return_value.isNull.return_value = True
    monkeypatch.setattr(QtMultimedia, "QMediaDevices", devices)
    driver = Mock()
    driver.query_devices.return_value = []
    driver.default.device = (-1, -1)
    monkeypatch.setitem(sys.modules, "sounddevice", driver)


@pytest.mark.parametrize("cls", NODES, ids=lambda cls: cls.KIND)
@pytest.mark.usefixtures("app")
@pytest.mark.usefixtures("no_devices")
def test_node_describes_itself_loads_again_and_stops_its_threads(cls: type[ld.Node]):
    assert cls.__doc__
    failures = []
    graph = Graph(failed=failures.append)
    node = graph.add(cls)
    assert node.find_hidden_ports() <= {*node.inputs, *node.outputs, *node.stacks}

    saved = json.loads(json.dumps(graph.dump()))
    assert saved["nodes"][0]["kind"] == cls.KIND
    copy = Graph()
    (restored,) = copy.load(saved, NODES)
    assert type(restored) is cls
    assert copy.dump() == saved

    attributes = set(vars(node))
    before = set(threading.enumerate())
    try:
        graph.play()
        assert not vars(node).keys() - attributes
        graph.flush()
        assert not vars(node).keys() - attributes
        assert node.find_hidden_ports() <= {*node.inputs, *node.outputs, *node.stacks}
    finally:
        graph.pause()
    deadline = time.monotonic() + 5
    while set(threading.enumerate()) - before and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not set(threading.enumerate()) - before
    hardware_errors = {
        "labdag.camera": ["Camera: No camera available."],
        "labdag.basler.camera": [
            "BaslerCamera: No Basler camera found. For GigE, try entering the camera's ip_address."
        ],
        "labdag.speakers": ["Speakers: No available audio output for ''."],
    }
    assert failures == hardware_errors.get(cls.KIND, [])
    assert all(isinstance(failure, Failure) and failure.node is node for failure in failures)


def test_installed_plugins_load_for_contract_checks():
    unavailable = {plugin.name for plugin in list_optional_plugins() if plugin.missing}
    assert not {module: error for module, error in IMPORT_ERRORS.items() if module.partition(".")[0] not in unavailable}


def test_plugins_find_the_names_they_build_on():
    assert sorted(ld.__all__) == [
        "Any",
        "Array",
        "BACKLOG",
        "Bool",
        "Color",
        "DataType",
        "Entry",
        "FileInput",
        "Graph",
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
        "find_value_type",
        "register_cast",
        "register_converter",
        "register_python_type",
        "register_type",
        "ui",
    ]
    assert all(hasattr(ld, name) for name in ld.__all__)
    assert all(callable(getattr(ld.Node, name)) for name in MEMBERS)


@pytest.mark.parametrize("cls", NODES, ids=lambda cls: cls.KIND)
def test_node_keeps_mutable_state_on_the_instance(cls: type[ld.Node]):
    for base in cls.__mro__:
        for name, value in vars(base).items():
            if name in {"ports", "__annotations__", "__annotations_cache__"} or (base is ld.Node and name == "USED"):
                continue
            assert not isinstance(value, (MutableMapping, MutableSequence, MutableSet, np.ndarray)), (
                f"{base.__name__}.{name} shares mutable state across node instances"
            )


def test_mutable_input_defaults_belong_to_each_node_and_row():
    class Samples(ld.Node):
        values_in = ld.In(ld.List, [[]])
        rows = ld.Stack(fields=ld.In(ld.Record, {"tags": []}))

    graph = Graph()
    first, second = graph.add(Samples), graph.add(Samples)
    graph.push(first, "rows")
    values = first.values_in
    assert values is not None
    values[0].append(1)
    fields = first.rows[0].fields
    assert isinstance(fields, dict)
    fields["tags"].append("a")
    assert second.values_in == [[]]
    assert Samples.values_in.default == [[]]
    assert second.rows[0].fields == first.rows[1].fields == {"tags": []}


@pytest.mark.parametrize(
    "name", ["node", "stack", "key", "index", "has_changed", "is_wired", "resolve_input_type", "format_port"]
)
def test_stack_rejects_names_reserved_by_entries(name: str):
    with pytest.raises(TypeError, match=name):
        ld.Stack(minimum=0, **{name: ld.In(ld.Number)})


def test_entry_has_only_the_ports_of_its_stack():
    class Rows(ld.Node):
        rows = ld.Stack(value=ld.In(ld.Number))

    graph = Graph()
    node = graph.add(Rows)
    graph.push(node, "rows")
    entry = node.rows[0]
    assert hasattr(entry, "value")
    assert not hasattr(entry, "label")


def test_node_waits_for_required_inputs_and_fires_triggers():
    class Adder(ld.Node):
        value = ld.In(ld.Number, None, is_required=True)
        rows = ld.Stack(value=ld.In(ld.Number, None, is_required=True))
        trigger = ld.In(ld.Trigger)
        pulse = ld.Out(ld.Trigger)
        out = ld.Out(ld.Number)

        def __init__(self, graph: Graph):
            super().__init__(graph)
            self.calls = []

        def update(self, ports: set[str]):
            self.calls.append(ports)
            total = self.value
            for entry in self.rows:
                value = entry.value
                assert isinstance(value, int | float)
                total += value
            self.out = total

    class PulseSink(ld.Node):
        level = ld.In(ld.Bool)

    levels = []
    graph = ld.Graph()
    node, sink = graph.add(Adder), graph.add(PulseSink)
    graph.connect(node, "pulse", sink, "level")
    graph.changed = lambda owner, _port: levels.append(sink.level) if owner is sink else None
    graph.play()
    graph.flush()
    assert isinstance(Adder.out, ld.Out)
    assert node.out is None
    assert not node.calls
    assert node.value is None
    row = node.rows[0]
    node.value, row.value = 4, 2
    graph.flush()
    assert node.value == 4
    assert node.out == 6
    assert row.has_changed(node.calls[-1], "value")
    node.fire("trigger")
    graph.fire(node, "trigger")
    graph.flush()
    assert node.calls[-2:] == [{"trigger"}, {"trigger"}]
    graph.fire(node, "pulse")
    graph.flush()
    assert levels[-2:] == [True, False]
    assert node.pulse is True
    graph.pop(node, "rows", row.key)
    graph.flush()
    assert node.out == 4
    with pytest.raises(ValueError, match="Trigger"):
        graph.fire(node, "out")


def test_headless_graph_propagates_the_original_exception():
    class Broken(ld.Node):
        def update(self, _ports: set[str]):
            raise LookupError("missing sample")

    graph = ld.Graph()
    graph.add(Broken)
    graph.play()
    with pytest.raises(LookupError, match="missing sample"):
        graph.flush()


@pytest.mark.usefixtures("isolated_types")
def test_custom_type_casts_converts_and_round_trips_inside_a_union(tmp_path: pathlib.Path):

    @dataclass
    class Sample:
        count: int

    wire_type = ld.register_type(
        ld.DataType(
            "Contract sample",
            color="#238963",
            encode=lambda sample: sample.count,
            decode=Sample,
            load_file=lambda path: Sample(int(Path(path).read_text())),
            file_filter="Samples (*.sample)",
        )
    )
    ld.register_python_type(Sample, wire_type)
    union = ld.Record | wire_type
    ld.register_cast(wire_type, ld.Array, lambda sample: np.array([sample.count]))
    widget = Mock()
    ld.ui.register_preview(wire_type, widget)

    class Source(ld.Node):
        KIND = "test.contract_sample"
        value = ld.In(union)
        out = ld.Out(wire_type)

        def update(self, _ports: set[str]):
            value = self.value
            assert value is None or isinstance(value, Sample)
            self.out = value

    class Sink(ld.Node):
        value = ld.In(ld.Array)

    graph = ld.Graph()
    source, sink, convert = graph.add(Source), graph.add(Sink), graph.add(Convert)
    graph.connect(source, "out", sink, "value")
    graph.connect(source, "out", convert, "value")
    path = tmp_path / "reading.sample"
    path.write_text("5")
    assert union.load_file is not None
    assert union.load_file(str(path)) == Sample(5)
    assert union.file_filter.endswith("All files (*)")
    assert ld.ui.find_preview(union, Sample(5)) is widget
    source.value, convert.to = Sample(7), "Array"
    graph.play()
    graph.flush()
    assert graph.resolve(source, "out").color == "#238963"
    assert graph.resolve(sink, "value") is ld.Array
    np.testing.assert_array_equal(sink.value, [7])
    np.testing.assert_array_equal(convert.out, [7])
    (copy,) = ld.Graph().load(json.loads(json.dumps(graph.dump([source]))), [Source])
    assert isinstance(copy, Source)
    assert copy.value == Sample(7)


def test_pure_data_graph_runs_without_qt():
    source = """
import sys
sys.modules["PyQt6"] = None

import labdag as ld
from labdag.geometry import Ellipse, Point, Shape, is_intersecting, offset
from labdag.mesh import Mesh
from labdag.plugins.default.events import Button
from labdag.plugins.default.generators import Stopwatch
from labdag.plugins.default.system import Date
from labdag.signals import Signal
from labdag.tables import Table

class RowCount(ld.Node):
    table = ld.In(Table.wire_type, is_required=True)
    out = ld.Out(ld.Number)

    def update(self, ports):
        self.out = len(self.table)

graph = ld.Graph()
node = graph.add(RowCount)
date = graph.add(Date)
button, stopwatch = graph.add(Button), graph.add(Stopwatch)
graph.connect(button, "out", stopwatch, "trigger")
node.table = Table({"value": [1, 2]})
graph.play()
graph.flush()
assert node.out == 2
assert date.out == date.value
button.fire("out")
graph.flush()
assert stopwatch.elapsed >= 0
assert Shape((Point(0, 0), Point(2, 0))).find_center() == Point(1, 0)
circle = Ellipse((Point(0, 0), Point(2, 2)))
assert is_intersecting(circle, offset(circle, 1))
graph.pause()
"""
    readme = (pathlib.Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    example = readme.split("### Build a graph", 1)[1].split("```python\n", 1)[1].split("```", 1)[0]
    run = subprocess.run([sys.executable, "-c", source + example], check=True, capture_output=True)
    assert run.stdout.strip() == b"25.0"


def test_entry_inspection_follows_row_moves_and_wires():
    class Source(ld.Node):
        out = ld.Out(ld.Number)

    class Rows(ld.Node):
        fields = ld.Stack(value=ld.In(ld.Any))

    graph = ld.Graph()
    source, rows = graph.add(Source), graph.add(Rows)
    graph.push(rows, "fields")
    entry = rows.fields[1]
    graph.connect(source, "out", rows, entry.format_port("value"))
    graph.move(rows, "fields", entry.key, 0)
    assert (entry.index, entry.key) == (0, 1)
    assert entry.is_wired("value")
    assert entry.resolve_input_type("value") is ld.Number
    assert entry.has_changed({entry.format_port("value")}, "value")
    assert not rows.fields[1].has_changed({entry.format_port("value")}, "value")


def test_failed_start_releases_resources_and_keeps_the_running_graph():
    events = []

    class Broken(ld.Node):
        def start(self):
            events.append("start")
            raise LookupError("device unavailable")

        def stop(self):
            events.append("stop")

    graph = ld.Graph()
    existing = graph.add(ld.Node)
    graph.play()
    with pytest.raises(LookupError, match="device unavailable"):
        graph.add(Broken)
    assert graph.nodes == [existing]
    assert graph.is_playing
    assert events == ["start", "stop"]
    graph.close()
