from __future__ import annotations

import csv
import datetime as dt
import json
import pathlib
import sys
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PyQt6.QtCore import QBuffer, QByteArray, QIODevice
from PyQt6.QtGui import QImage
from PyQt6.QtSerialPort import QSerialPort

import labdag as ld
from labdag import loader
from labdag.graph import Graph
from labdag.loader import load
from labdag.node import Node, raise_failure
from labdag.plugins.default import _tickers
from labdag.plugins.default._figure import SeriesPlot
from labdag.plugins.default.events import Button, Clock, Delay, Scheduler
from labdag.plugins.default.functions import Convert, Counter, Gate, Merge, Operation, Python, Round, Type, TypeCheck
from labdag.plugins.default.functions.arrays import Get, Iterator, Join, Slice
from labdag.plugins.default.generators import Random, Stopwatch, Timer, Waveform
from labdag.plugins.default.objects import Bundle
from labdag.plugins.default.objects import Signal as SignalNode
from labdag.plugins.default.outputs import Speakers
from labdag.plugins.default.system import Datetime
from labdag.plugins.default.system.serial_port import Serial
from labdag.plugins.default.values import Number, Path, Text
from labdag.signals import Signal as SignalValue
from labdag.tables import Table as TableValue
from labdag.types import find_converters

PLUGINS = load()
NODES = {cls.__name__: cls for classes in PLUGINS.values() for cls in classes}
ARRAY_NODES = {cls.__name__: cls for cls in PLUGINS["functions.arrays"]}


def play_graph(failed: Callable[[str], None] = raise_failure) -> Graph:
    graph = Graph(failed=failed)
    graph.play()
    return graph


def collection(node: Node) -> list | np.ndarray:
    """Returns the collection that a List or Array node sends."""
    collected = node.sent["out"]
    assert isinstance(collected, list | np.ndarray)
    return collected


def sent_array(node: Node, port: str = "out") -> np.ndarray:
    """Returns the array that the node last sent on the port."""
    array = node.sent[port]
    assert isinstance(array, np.ndarray)
    return array


def sent_table(node: Node) -> TableValue:
    """Returns the table that the node last sent."""
    table = node.sent["out"]
    assert isinstance(table, TableValue)
    return table


def press(graph: Graph, button: Node):
    button.fire("value")
    graph.flush()


def test_loader_finds_components_in_menu_order():
    # The MNE plugin loads only where its extra is installed.
    found = {name: sorted(cls.__name__ for cls in classes) for name, classes in PLUGINS.items() if name != "MNE"}
    assert list(found.items()) == [
        ("values", ["Bool", "Color", "Number", "Path", "Text", "Textfield"]),
        (
            "objects",
            [
                "Array",
                "Bundle",
                "Image",
                "ImageBuffer",
                "List",
                "Record",
                "Signal",
                "Table",
                "Video",
            ],
        ),
        (
            "geometry",
            ["Box", "Cube", "Ellipse", "Line", "Mesh", "Point", "Point3D", "Shape", "Sphere"],
        ),
        ("generators", ["Random", "Stopwatch", "Timer", "Waveform"]),
        (
            "functions",
            [
                "Convert",
                "Counter",
                "Gate",
                "Merge",
                "Operation",
                "Python",
                "Round",
                "Type",
                "TypeCheck",
            ],
        ),
        (
            "functions.arrays",
            [
                "Get",
                "Iterator",
                "Join",
                "Length",
                "Mean",
                "Pop",
                "Reverse",
                "Slice",
                "Sort",
                "Sum",
            ],
        ),
        (
            "functions.geometry",
            ["Center", "Contains", "Distance", "Grow", "Intersects", "Project", "Shrink"],
        ),
        (
            "functions.graphics",
            [
                "Crop",
                "Difference",
                "Dimensions",
                "Flip",
                "Grayscale",
                "Invert",
                "Mask",
                "Overlay",
                "Resize",
                "Rotate",
            ],
        ),
        (
            "functions.signals",
            ["FrequencyFilter", "Gain", "Level", "Mix", "Peaks", "Resample", "Spectrum"],
        ),
        (
            "functions.stats",
            [
                "BinomialTest",
                "ChiSquareGoodnessOfFit",
                "ChiSquareIndependence",
                "Correlation",
                "FisherExact",
                "Friedman",
                "IndependentTTest",
                "KolmogorovSmirnov",
                "KruskalWallis",
                "Levene",
                "MannWhitneyU",
                "OneSampleTTest",
                "OneWayANOVA",
                "PairedTTest",
                "Percentile",
                "PercentileRank",
                "ShapiroWilk",
                "StandardDeviation",
                "WilcoxonSignedRank",
            ],
        ),
        ("functions.table", ["Column", "Filter", "SortTable", "Transpose"]),
        ("functions.text", ["Format", "Match", "ParseJSON", "Split"]),
        ("logic", ["AND", "IF", "NAND", "NOR", "NOT", "OR", "XNOR", "XOR"]),
        ("events", ["Button", "Clock", "Delay", "Listener", "Scheduler"]),
        (
            "system",
            [
                "Camera",
                "Console",
                "Date",
                "Datetime",
                "Directory",
                "Microphone",
                "Serial",
                "Time",
            ],
        ),
        ("networking", ["HTTP", "TCP", "UDP", "Webhook"]),
        ("figures", ["BarPlot", "Heatmap", "Histogram", "LinePlot", "ScatterPlot"]),
        (
            "outputs",
            [
                "Email",
                "Notification",
                "SaveAudio",
                "SaveImage",
                "SaveRaw",
                "SaveTable",
                "SaveVideo",
                "Speakers",
            ],
        ),
        ("basler", ["BaslerCamera"]),
        ("MATLAB", ["MATLABFunction"]),
        ("MouseLite", ["MouseLite"]),
        ("ponemah", ["Ponemah"]),
    ]


def test_outputs_load_without_portaudio(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    monkeypatch.delitem(sys.modules, NODES["Speakers"].__module__)
    outputs = load()["outputs"]
    nodes = {cls.__name__: cls for cls in outputs}
    assert set(nodes) == {
        "Speakers",
        "Email",
        "Notification",
        "SaveAudio",
        "SaveImage",
        "SaveRaw",
        "SaveTable",
        "SaveVideo",
    }
    # The reloaded module defines a class of its own, so the test reads the attribute directly.
    assert vars(Graph().add(nodes["Speakers"]))["devices"] == {}


def test_each_concrete_default_data_type_has_a_node():
    wire_types = set()
    for classes in PLUGINS.values():
        for cls in classes:
            if not cls.__module__.startswith("labdag.plugins.default."):
                continue
            for port in cls.ports.values():
                ports = port.ports.values() if isinstance(port, ld.Stack) else (port,)
                for field in ports:
                    wire_type = field.type
                    wire_types.update(taken for taken in (wire_type, *wire_type.takes) if " or " not in taken.name)
    for wire_type in wire_types - {ld.Any}:
        cls = NODES["Button" if wire_type == ld.Trigger else wire_type.name]
        out = cls.ports["out"]
        assert isinstance(out, ld.Out)
        assert out.type == wire_type


def test_single_entry_bundle_sends_the_current_value_only_on_each_trigger():
    graph = play_graph()
    source, bundle, sink = graph.add(NODES["Text"]), graph.add(NODES["Bundle"]), graph.add(NODES["List"])
    assert isinstance(source, Text)
    button = graph.add(NODES["Button"])
    graph.connect(source, "out", bundle, "entries.0.value")
    graph.connect(button, "out", bundle, "trigger")
    graph.connect(bundle, "entries.0.out", sink, "append")
    assert graph.resolve(bundle, "entries.0.out") == ld.Text

    source.value = "first"
    graph.flush()
    assert "entries.0.out" not in bundle.sent
    press(graph, button)
    source.value = "second"
    graph.flush()
    assert bundle.sent["entries.0.out"] == "first"
    press(graph, button)
    press(graph, button)
    assert collection(sink) == ["first", "second", "second"]


def test_gate_sends_current_values_on_open_and_updates_while_enabled():
    graph = play_graph()
    source, gate, sink = graph.add(NODES["Text"]), graph.add(NODES["Gate"]), graph.add(NODES["List"])
    assert isinstance(source, Text)
    assert isinstance(gate, Gate)
    graph.connect(source, "out", gate, "entries.0.value")
    graph.connect(gate, "entries.0.out", sink, "append")
    assert graph.resolve(gate, "entries.0.out") == ld.Text
    states = graph.add(NODES["List"])
    graph.connect(gate, "out", states, "append")
    assert graph.resolve(gate, "out") == ld.Bool

    graph.push(gate, "entries")
    number = graph.add(NODES["Number"])
    assert isinstance(number, Number)
    numbers = graph.add(NODES["List"])
    graph.connect(number, "out", gate, "entries.1.value")
    graph.connect(gate, "entries.1.out", numbers, "append")
    assert graph.resolve(gate, "entries.1.out") == ld.Number

    number.value = 89
    source.value = "first"
    gate.enabled = True
    graph.flush()
    assert collection(sink) == ["first"]
    assert collection(numbers) == [89]

    gate.enabled = True
    source.value = ""
    source.value = ""
    gate.enabled = False
    source.value = "latest"
    gate.enabled = True
    number.value = 2
    source.value = "next"
    graph.flush()
    assert collection(sink) == ["first", "", "", "latest", "next"]
    assert collection(numbers) == [89, 89, 2]
    assert collection(states) == [True, True, False, True]


def test_merge_forwards_simultaneous_updates_in_stack_order():
    graph = play_graph()
    bundle, merge, sink = graph.add(NODES["Bundle"]), graph.add(NODES["Merge"]), graph.add(NODES["List"])
    assert isinstance(bundle, Bundle)
    assert isinstance(merge, Merge)
    for node in (bundle, merge):
        graph.push(node, "entries")
    for key in (0, 1):
        graph.connect(bundle, f"entries.{key}.out", merge, f"entries.{key}.value")
    graph.connect(merge, "out", sink, "append")
    graph.move(merge, "entries", 1, 0)
    bundle.entries[0].value, bundle.entries[1].value = "one", 2
    graph.flush()
    assert collection(sink) == []
    bundle.trigger = True
    bundle.trigger = False
    bundle.trigger = True
    graph.flush()
    assert collection(sink) == [2, "one", 2, "one"]
    merge.entries[0].value = None
    graph.pop(merge, "entries", 0)
    graph.flush()
    assert collection(sink) == [2, "one", 2, "one", None]


def test_merge_preserves_each_trigger_through_a_gate():
    graph = play_graph()
    button, merge, gate = graph.add(NODES["Button"]), graph.add(NODES["Merge"]), graph.add(NODES["Gate"])
    assert isinstance(merge, Merge)
    assert isinstance(gate, Gate)
    sink = graph.add(Sink)
    graph.push(merge, "entries")
    for entry in merge.entries:
        graph.connect(button, "out", merge, entry.format_port("value"))
    graph.connect(merge, "out", gate, "entries.0.value")
    graph.connect(gate, "entries.0.out", sink, "trigger")
    gate.enabled = True
    press(graph, button)
    assert sink.fired == 2


def test_type_reports_each_input_type_as_text():
    graph = play_graph()
    path, merge, kind = graph.add(NODES["Path"]), graph.add(NODES["Merge"]), graph.add(NODES["Type"])
    assert isinstance(path, Path)
    assert isinstance(merge, Merge)
    assert isinstance(kind, Type)
    graph.push(merge, "entries")
    graph.connect(path, "out", merge, "entries.0.value")
    graph.connect(merge, "out", kind, "value")
    assert graph.resolve(kind, "out") == ld.Text

    path.value = "sample"
    graph.flush()
    assert kind.sent["out"] == "Path"
    for value, expected in [("sample", "Text"), (False, "Bool"), (0, "Number"), ({}, "Record")]:
        merge.entries[1].value = value
        graph.flush()
        assert kind.sent["out"] == expected


def test_type_check_compares_wire_types_on_rewire_and_merge_updates():
    graph = play_graph()
    path, text, merge, check = (
        graph.add(NODES["Path"]),
        graph.add(NODES["Text"]),
        graph.add(NODES["Merge"]),
        graph.add(NODES["TypeCheck"]),
    )
    assert isinstance(path, Path)
    assert isinstance(text, Text)
    assert isinstance(check, TypeCheck)
    graph.push(check, "entries")
    graph.push(merge, "entries")
    graph.connect(path, "out", check, "entries.0.value")
    graph.connect(path, "out", merge, "entries.0.value")
    graph.connect(text, "out", merge, "entries.1.value")
    graph.connect(merge, "out", check, "entries.1.value")
    graph.flush()
    path.value = "same"
    graph.flush()
    assert check.sent["out"] is True
    text.value = "same"
    graph.flush()
    assert check.sent["out"] is False
    graph.disconnect(path, "out", check, "entries.0.value")
    graph.flush()
    assert check.sent["out"] is True
    graph.pop(check, "entries", 1)
    graph.flush()
    assert check.sent["out"] is True


def test_type_check_reads_values_from_any_outputs():
    graph = play_graph()
    rounding, number, check = graph.add(NODES["Round"]), graph.add(NODES["Number"]), graph.add(NODES["TypeCheck"])
    assert isinstance(rounding, Round)
    graph.push(check, "entries")
    graph.connect(rounding, "out", check, "entries.0.value")
    graph.connect(number, "out", check, "entries.1.value")
    rounding.value = 3.5
    graph.flush()
    assert check.sent["out"] is True
    rounding.value = np.array([3.5])
    graph.flush()
    assert check.sent["out"] is False


def test_convert_extracts_signal_samples():
    graph = play_graph()
    signal, convert = graph.add(NODES["Signal"]), graph.add(NODES["Convert"])
    assert isinstance(signal, SignalNode)
    assert isinstance(convert, Convert)
    graph.connect(signal, "out", convert, "value")
    convert.to = "Array"
    samples = np.array([[1, 0.25], [-1, -0.25]], dtype=np.float32)
    signal.value = SignalValue(samples, 22050)
    graph.flush()
    np.testing.assert_array_equal(convert.sent["out"], samples, strict=True)


def test_speakers_play_each_incoming_signal(monkeypatch: pytest.MonkeyPatch):
    heard, errors = [], []

    class Speaker:
        def __init__(self, _device: int, _channels: int):
            self.stream = self

        def queue(self, sound: SignalValue):
            heard.append(sound)

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "sounddevice", None)
    monkeypatch.setattr(sys.modules[NODES["Speakers"].__module__], "Speaker", Speaker)
    graph = Graph(failed=errors.append)
    tone, audio = graph.add(NODES["Waveform"]), graph.add(NODES["Speakers"])
    assert isinstance(tone, Waveform)
    assert isinstance(audio, Speakers)
    audio.devices = {"": (0, 1)}
    graph.play()
    graph.flush()
    assert heard == []
    graph.connect(tone, "out", audio, "sound")
    graph.flush()
    tone.frequency = 200.0
    tone.frequency = 200.0
    graph.flush()
    assert [sound.samples.shape for sound in heard] == [(48000,)] * 3
    assert errors == []
    np.testing.assert_array_equal(heard[1].samples, heard[2].samples)
    graph.pause()


@pytest.mark.parametrize("is_running", [False, True], ids=["before-play", "during-play"])
@pytest.mark.parametrize(
    ("name", "inputs", "expected"),
    [
        ("IF", {"first": 2.0, "second": 1.0}, True),
        ("IF", {"first": 2.0, "second": 1.0, "test": "<"}, False),
        ("IF", {"first": "run", "second": "run", "test": "="}, True),
        ("IF", {"first": dt.time(9), "second": dt.time(17), "test": "≤"}, True),
        ("AND", {"first": True, "second": False}, False),
        ("AND", {"first": True, "second": True}, True),
        ("OR", {"first": True, "second": False}, True),
        ("XOR", {"first": True, "second": False}, True),
        ("XOR", {"first": True, "second": True}, False),
        ("NAND", {"first": True, "second": False}, True),
        ("NAND", {"first": True, "second": True}, False),
        ("NOR", {}, True),
        ("NOR", {"first": True, "second": False}, False),
        ("XNOR", {"first": True, "second": True}, True),
        ("XNOR", {"first": True, "second": False}, False),
        ("NOT", {}, True),
        ("Number", {"value": 3.5}, 3.5),
        ("Text", {"value": "hello"}, "hello"),
        ("Textfield", {"text": "first\nsecond"}, "first\nsecond"),
        ("Bool", {"value": True}, True),
        ("Path", {"value": "data.csv"}, "data.csv"),
        ("Convert", {"value": True}, 1.0),
        ("Convert", {"value": "2.5"}, 2.5),
        ("Convert", {"to": "Text", "value": 2.5}, "2.5"),
        ("Convert", {"to": "Bool", "value": 0.0}, False),
        ("Convert", {"to": "Bool", "value": "TRUE"}, True),
        ("Convert", {"to": "List", "value": 3.0}, [3.0]),
    ],
)
def test_component_sends_the_expected_output(
    *, name: str, inputs: dict, expected: bool | float | list | str, is_running: bool
):
    errors = []
    graph = play_graph(failed=errors.append) if is_running else Graph(failed=errors.append)
    node = graph.add(NODES[name])
    for port, value in inputs.items():
        graph.send(node, port, value)
    graph.play()
    graph.flush()
    assert node.sent.get("out") == expected
    # After the first live edit the other operand still holds its numeric default.
    if is_running and name == "IF" and isinstance(inputs["first"], (str, dt.time)):
        assert len(errors) == 1
        assert errors[0].node is node
        assert "incomparable" in errors[0]
    else:
        assert not errors
    assert not graph.copy_failures()


class Sink(ld.Node):
    value = ld.In(ld.Any)
    trigger = ld.In(ld.Trigger)

    def start(self):
        self.fired = 0

    def update(self, ports: set[str]):
        self.fired += "trigger" in ports


def received_signal(sink: Sink) -> SignalValue:
    """Returns the signal that the sink holds."""
    signal = sink.value
    assert isinstance(signal, SignalValue)
    return signal


def test_waveform_sends_its_shape_when_its_inputs_change():
    graph = play_graph()
    wave, sink = graph.add(NODES["Waveform"]), graph.add(Sink)
    graph.connect(wave, "out", sink, "value")
    graph.flush()
    assert received_signal(sink).samples.shape == (48000,)
    assert received_signal(sink).sample_rate == 48000
    graph.send(wave, "frequency", 2.0)
    graph.send(wave, "sample_rate", 8.0)
    for shape, expected in (
        ("Sine", [0, 1, 0, -1]),
        ("Triangle", [0, 1, 0, -1]),
        ("Square", [1, 1, -1, -1]),
        ("Sawtooth", [-1, -0.5, 0, 0.5]),
    ):
        graph.send(wave, "shape", shape)
        graph.flush()
        assert received_signal(sink).samples.shape == (8,)
        assert received_signal(sink).sample_rate == 8
        np.testing.assert_allclose(received_signal(sink).samples[:4], expected, atol=1e-6)
    graph.send(wave, "phase", 90.0)
    graph.flush()
    np.testing.assert_allclose(received_signal(sink).samples[:4], [-0.5, 0, 0.5, -1], atol=1e-6)


def test_if_reports_values_without_an_order():
    errors = []
    graph = Graph(failed=errors.append)
    test = graph.add(NODES["IF"])
    graph.send(test, "first", "run")
    graph.play()
    graph.flush()
    assert errors == ["IF: Text and Number are incomparable."]
    clock = graph.add(NODES["Time"])
    graph.connect(clock, "out", test, "second")
    graph.send(test, "first", 3.0)
    graph.flush()
    assert errors[1:] == [f"IF: {kind} and Time are incomparable." for kind in ("Text", "Number")]


def test_array_and_list_collect_values_until_cleared():
    graph = play_graph()
    number, array, history = graph.add(NODES["Number"]), graph.add(NODES["Array"]), graph.add(NODES["List"])
    graph.flush()
    assert sent_array(array).tolist() == []
    assert history.sent["out"] == []
    graph.connect(number, "out", array, "append")
    graph.connect(array, "out", history, "append")
    for value in (2.0, 2.0, 5.0):
        graph.send(number, "value", value)
        graph.flush()
    assert sent_array(array).tolist() == [0.0, 2.0, 2.0, 5.0]
    assert [snapshot.tolist() for snapshot in collection(history)][-2:] == [[0, 2, 2], [0, 2, 2, 5]]
    graph.send(array, "clear", value=True)
    graph.send(array, "append", 7.0)
    graph.flush()
    assert sent_array(array).tolist() == [7.0]
    graph.pause()
    graph.play()
    graph.flush()
    assert sent_array(array).tolist() == [7.0]
    assert [snapshot.tolist() for snapshot in collection(history)] == [
        [0],
        [0, 2],
        [0, 2, 2],
        [0, 2, 2, 5],
        [],
        [7],
    ]


@pytest.mark.parametrize("name", ["List", "Array"])
def test_collection_size_keeps_newest_items(name: str):
    graph = Graph(failed=pytest.fail)
    node = graph.add(NODES[name])
    graph.play()
    graph.send(node, "size", 2)
    for value in (1, 2, 3):
        graph.send(node, "append", value)
    graph.flush()
    assert list(collection(node)) == [2, 3]

    graph.send(node, "size", 1)
    graph.flush()
    assert list(collection(node)) == [3]
    graph.send(node, "size", 0)
    graph.send(node, "append", 4)
    graph.flush()
    assert list(collection(node)) == []

    graph.send(node, "size", None)
    for value in (5, 6, 7):
        graph.send(node, "append", value)
    graph.flush()
    assert list(collection(node)) == [5, 6, 7]


@pytest.mark.parametrize("name", ["List", "Array"])
def test_collection_size_wire_limits_rows_of_a_supplied_array(name: str):
    graph = Graph(failed=pytest.fail)
    node, size = graph.add(NODES[name]), graph.add(NODES["Number"])
    assert isinstance(size, Number)
    data = np.arange(12, dtype=np.int16).reshape(4, 3)
    graph.send(node, "value", data)
    size.value = 2
    graph.connect(size, "out", node, "size")
    graph.play()
    graph.flush()
    if name == "Array":
        np.testing.assert_array_equal(node.sent["out"], data[-2:], strict=True)
    else:
        assert node.sent["out"] == data[-2:].tolist()

    size.value = 0
    graph.flush()
    assert len(collection(node)) == 0
    graph.disconnect(size, "out", node, "size")
    graph.flush()
    np.testing.assert_array_equal(node.sent["out"], data)


@pytest.mark.parametrize("size", [-1, 0.5, np.nan, np.inf])
def test_collection_rejects_invalid_size(size: float):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(NODES["List"])
    graph.play()
    graph.send(node, "append", "first")
    graph.send(node, "size", size)
    graph.flush()
    assert errors == ["List: Size must be blank or a nonnegative whole number."]
    assert node.sent["out"] == ["first"]


def test_array_preserves_dimensions():
    graph = Graph(failed=pytest.fail)
    array = graph.add(NODES["Array"])
    data = np.arange(12, dtype=np.int16).reshape(3, 4)
    graph.send(array, "value", data)
    graph.play()
    graph.flush()
    assert array.sent["out"] is data
    graph.send(array, "value", np.array(7))
    graph.flush()
    scalar = array.sent["out"]
    assert scalar is array.values["value"]
    assert isinstance(scalar, np.ndarray)
    assert scalar.ndim == 0


def test_list_accepts_an_array_wire_and_preserves_nested_list_items():
    graph = Graph(failed=pytest.fail)
    array, list_node = graph.add(NODES["Array"]), graph.add(NODES["List"])
    graph.connect(array, "out", list_node, "value")
    graph.send(array, "value", np.arange(4).reshape(2, 2))
    graph.play()
    graph.flush()
    assert list_node.sent["out"] == [[0, 1], [2, 3]]
    graph.disconnect(array, "out", list_node, "value")
    nested = [1, "two"]
    supplied = [nested, None]
    graph.send(list_node, "value", supplied)
    graph.flush()
    assert list_node.sent["out"] is supplied


def test_table_adds_a_line_when_a_column_receives_a_value():
    graph = play_graph()
    number, timer, table = graph.add(NODES["Number"]), graph.add(NODES["Text"]), graph.add(NODES["Table"])
    graph.push(table, "columns")
    graph.flush()
    assert len(sent_table(table)) == 0
    graph.connect(number, "out", table, "columns.0.value")
    graph.connect(timer, "out", table, "columns.1.value")
    graph.flush()
    for value in (1.0, 2.0):
        graph.send(number, "value", value)
        graph.flush()
    graph.send(table, "columns.0.label", "map")
    graph.flush()
    assert [list(row.values()) for row in sent_table(table)] == [
        [0.0, None],
        [0.0, ""],
        [1.0, ""],
        [2.0, ""],
    ]
    graph.pause()
    graph.play()
    graph.flush()
    assert len(sent_table(table)) == 4
    graph.send(table, "clear", value=True)
    graph.send(number, "value", 3.0)
    graph.flush()
    assert list(sent_table(table)) == [{"map": 3.0, "Text": ""}]


@pytest.mark.usefixtures("app")
def test_plot_stays_empty_from_its_clear_trigger_to_the_next_value():
    graph = play_graph()
    plot = graph.add(NODES["ScatterPlot"])
    assert isinstance(plot, SeriesPlot)
    graph.send(plot, "axes.0.x", [1, 2])
    graph.send(plot, "series.0.y", np.array([3.0, 4.0]))
    graph.flush()
    drawn = plot.sent["image"]
    assert isinstance(drawn, QImage)
    assert not drawn.isNull()
    graph.send(plot, "clear", value=True)
    graph.flush()
    assert plot.sent["image"] is None
    graph.send(plot, "axes.0.label", "Time")
    graph.flush()
    figure = plot.make_figure()
    plot.draw(figure)
    assert figure.args == ()
    assert plot.image is None
    graph.send(plot, "series.0.y", np.array([5.0, 6.0]))
    graph.flush()
    plot.draw(figure)
    axes, series, *_ = figure.args
    assert axes == [("Time", [1, 2])]
    image = plot.image
    assert image is not None
    assert not image.isNull()
    np.testing.assert_array_equal(series[0].values, [5.0, 6.0])


def test_mod_requires_a_divisor():
    graph = play_graph()
    node = graph.add(NODES["Operation"])
    assert isinstance(node, Operation)
    dividend, divisor = node.operands
    node.operation = "mod"
    dividend.value = 23.0
    graph.flush()
    assert "out" not in node.sent
    with pytest.raises(ValueError, match="requires at least 2 entries"):
        graph.pop(node, "operands", 1)
    divisor.value = 10.0
    graph.flush()
    assert node.sent["out"] == 3.0


def test_operation_combines_its_values_in_order():
    errors = []
    graph = Graph(failed=errors.append)
    graph.play()
    node = graph.add(NODES["Operation"])
    assert isinstance(node, Operation)
    graph.push(node, "operands")
    for entry, value in zip(node.operands, (20.0, 4.0, 2.0), strict=True):
        entry.value = value
    expected = {"+": 26, "−": 14, "×": 160, "÷": 2.5, "^": 20**8, "mod": 0, "min": 2, "max": 20}
    for operation, result in expected.items():
        graph.send(node, "operation", operation)
        graph.flush()
        assert node.sent["out"] == result
    node.operands[2].value = 0.0
    graph.send(node, "operation", "÷")
    graph.flush()
    assert errors == ["Operation: Division by zero."]
    node.operands[2].value = np.array([1.0, 2.0])
    graph.flush()
    assert sent_array(node).tolist() == [5.0, 2.5]
    node.operands[0].value = np.array([1.0, 2.0, 3.0])
    graph.flush()
    assert errors[1:] == ["Operation: The arrays differ in length."]


@pytest.mark.parametrize(("operation", "value", "expected"), [("Abs", -3.0, 3.0), ("log", np.e, 1.0)])
def test_unary_operation_uses_only_the_first_row(operation: str, value: float, expected: float):
    graph = play_graph()
    node, history = graph.add(NODES["Operation"]), graph.add(NODES["List"])
    assert isinstance(node, Operation)
    graph.connect(node, "out", history, "append")
    first, second = node.operands
    node.operation = operation
    first.value = value
    graph.flush()
    assert collection(history) == pytest.approx([expected])
    second.value = 2.0
    graph.flush()
    assert len(collection(history)) == 1
    first.value = np.full((2, 3), value)
    graph.flush()
    np.testing.assert_allclose(sent_array(node), np.full((2, 3), expected))
    node.operation = "+"
    graph.flush()
    np.testing.assert_allclose(sent_array(node), np.full((2, 3), value + 2))


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_operation_abs_preserves_integer_magnitudes(dtype: type[np.signedinteger]):
    graph = play_graph()
    node = graph.add(NODES["Operation"])
    assert isinstance(node, Operation)
    node.operation = "Abs"
    limits = np.iinfo(dtype)
    node.operands[0].value = np.array([limits.min, -1, 0, limits.max], dtype=dtype)
    graph.flush()
    assert sent_array(node).tolist() == [-limits.min, 1, 0, limits.max]
    node.operands[0].value = dtype(limits.min)
    graph.flush()
    magnitude = node.sent["out"]
    assert isinstance(magnitude, np.integer)
    assert int(magnitude) == -limits.min


def test_operation_median_uses_one_array_or_multiple_rows():
    graph = play_graph()
    node = graph.add(NODES["Operation"])
    assert isinstance(node, Operation)
    first, second = node.operands
    node.operation = "median"
    first.value = np.array([])
    graph.flush()
    assert "out" not in node.sent
    first.value = np.array([[1, 9], [3, 2]])
    graph.flush()
    assert node.sent["out"] == 2.5
    second.value = 5.0
    graph.flush()
    np.testing.assert_array_equal(node.sent["out"], [[3, 7], [4, 3.5]])
    graph.push(node, "operands")
    node.operands[2].value = np.array([3, 2])
    graph.flush()
    np.testing.assert_array_equal(node.sent["out"], [[3, 5], [3, 2]])
    first.value, node.operands[2].value = 1.0, 9.0
    graph.flush()
    assert node.sent["out"] == 5.0


def test_operation_median_waits_for_a_wired_row():
    graph = play_graph()
    node, source = graph.add(NODES["Operation"]), graph.add(NODES["Get"])
    assert isinstance(node, Operation)
    assert isinstance(source, Get)
    graph.connect(source, "out", node, "operands.1.value")
    node.operation = "median"
    node.operands[0].value = np.array([2, 6])
    graph.flush()
    assert "out" not in node.sent
    source.array = [4.0]
    graph.flush()
    np.testing.assert_array_equal(node.sent["out"], [3, 5])


def test_round_takes_a_number_or_an_array():
    graph = play_graph()
    node = graph.add(NODES["Round"])
    graph.send(node, "value", 2.567)
    graph.send(node, "digits", 1.0)
    graph.flush()
    assert node.sent["out"] == 2.6
    graph.send(node, "value", np.array([0.44, 0.46]))
    graph.flush()
    assert sent_array(node).tolist() == [0.4, 0.5]


def test_counter_sends_the_count_for_each_value_and_reset():
    graph = play_graph()
    text, counter, history = graph.add(NODES["Text"]), graph.add(NODES["Counter"]), graph.add(NODES["List"])
    assert isinstance(text, Text)
    assert isinstance(counter, Counter)
    values = graph.add(NODES["List"])
    graph.connect(counter, "out", history, "append")
    graph.connect(counter, "value_out", values, "append")
    graph.flush()
    assert collection(history) == [0.0]
    assert collection(values) == []

    graph.connect(text, "out", counter, "value")
    assert graph.resolve(counter, "value_out") == ld.Text
    text.value = "repeat"
    text.value = "repeat"
    counter.interval = -0.5
    text.value = ""
    counter.reset = True
    text.value = "again"
    graph.flush()
    assert collection(history) == [0.0, 1.0, 2.0, 3.0, 2.5, 0.0, -0.5]
    assert collection(values) == ["", "repeat", "repeat", "", "again"]


def test_counter_reset_takes_priority_over_a_simultaneous_value():
    graph = play_graph()
    button, counter = graph.add(NODES["Button"]), graph.add(NODES["Counter"])
    graph.connect(button, "out", counter, "value")
    sink = graph.add(Sink)
    graph.connect(counter, "value_out", sink, "trigger")
    press(graph, button)
    assert counter.sent["out"] == 1.0
    assert sink.fired == 1
    graph.connect(button, "out", counter, "reset")
    press(graph, button)
    assert counter.sent["out"] == 0.0
    assert sink.fired == 2


def test_array_functions_send_their_outputs():
    graph = play_graph()
    made = {name: graph.add(cls) for name, cls in ARRAY_NODES.items()}
    graph.flush()
    assert all(node.sent == {} for name, node in made.items() if name != "Join")
    array = np.array([3.0, 1.0, 2.0])
    for name, node in made.items():
        graph.send(node, {"Join": "arrays.0.array", "Iterator": "sequence"}.get(name, "array"), array)
    graph.push(made["Join"], "arrays")
    graph.send(made["Join"], "arrays.1.array", np.array([9.0]))
    graph.send(made["Get"], "index", -1.0)
    graph.send(made["Slice"], "first", 1.0)
    graph.send(made["Slice"], "count", 5.0)
    graph.flush()
    sent = {name: node.sent.get("out") for name, node in made.items()}
    assert (sent["Length"], sent["Get"], sent["Sum"], sent["Mean"]) == (3, 2, 6, 2)
    assert sent_array(made["Sort"]).tolist() == [1, 2, 3]
    assert sent_array(made["Reverse"]).tolist() == [2, 1, 3]
    assert sent_array(made["Slice"]).tolist() == [1, 2]
    assert sent_array(made["Join"]).tolist() == [3, 1, 2, 9]
    assert made["Pop"].sent["last"] == 2
    assert sent_array(made["Pop"], "rest").tolist() == [3, 1]
    graph.send(made["Mean"], "array", np.zeros(0))
    graph.send(made["Length"], "array", np.zeros(0))
    graph.flush()
    assert made["Mean"].sent["out"] == 2
    assert made["Length"].sent["out"] == 0


def test_all_array_functions_accept_a_list_wire():
    errors = []
    graph = Graph(failed=errors.append)
    graph.play()
    source, received = graph.add(NODES["List"]), graph.add(NODES["List"])
    for value in (3, 1, 2):
        graph.send(source, "append", value)
    graph.flush()

    nodes = {name: graph.add(cls) for name, cls in ARRAY_NODES.items()}
    graph.connect(nodes["Iterator"], "out", received, "append")
    get, sliced = nodes["Get"], nodes["Slice"]
    assert isinstance(get, Get)
    assert isinstance(sliced, Slice)
    get.index = -1
    sliced.first, sliced.count = 1, 2
    for name, node in nodes.items():
        port = {"Join": "arrays.0.array", "Iterator": "sequence"}.get(name, "array")
        graph.connect(source, "out", node, port)
    graph.flush()

    assert nodes["Length"].sent["out"] == 3
    assert nodes["Get"].sent["out"] == 2
    assert nodes["Slice"].sent["out"] == [1, 2]
    assert nodes["Pop"].sent == {"last": 2, "rest": [3, 1]}
    assert nodes["Join"].sent["out"] == [3, 1, 2]
    assert nodes["Sort"].sent["out"] == [1, 2, 3]
    assert nodes["Reverse"].sent["out"] == [2, 1, 3]
    assert nodes["Sum"].sent["out"] == 6
    assert nodes["Mean"].sent["out"] == 2
    assert collection(received) == [3, 1, 2]
    assert not errors
    graph.send(source, "clear", value=True)
    graph.flush()
    assert nodes["Sum"].sent["out"] == nodes["Length"].sent["out"] == 0
    assert nodes["Mean"].sent["out"] == 2
    assert nodes["Join"].sent["out"] == []


def test_get_reports_an_index_outside_the_items_and_waits_on_an_empty_input():
    errors = []
    graph = play_graph(failed=errors.append)
    get = graph.add(ARRAY_NODES["Get"])
    assert isinstance(get, Get)
    get.array, get.index = np.array([3.0, 1.0, 2.0]), -3
    graph.flush()
    assert get.sent["out"] == 3
    for index in (3, -4, 0.5):
        get.index = index
        graph.flush()
        assert errors.pop() == "Get: Choose a whole index from -3 to 2."
        assert get.sent["out"] == 3
        # An index in range clears the failure, so the next miss reports again.
        get.index = 0
        graph.flush()
    get.index = 1
    graph.flush()
    assert get.sent["out"] == 1
    get.array = []
    graph.flush()
    assert get.sent["out"] == 1
    assert not errors
    assert not graph.copy_failures()


def test_list_operations_preserve_items_and_use_python_sort_order():
    graph = play_graph()
    source = graph.add(NODES["List"])
    get, pop, length, sort = (
        graph.add(ARRAY_NODES["Get"]),
        graph.add(ARRAY_NODES["Pop"]),
        graph.add(ARRAY_NODES["Length"]),
        graph.add(ARRAY_NODES["Sort"]),
    )
    assert isinstance(get, Get)
    for node in (get, pop, length):
        graph.connect(source, "out", node, "array")
    marker = [None, "nested"]
    graph.send(source, "append", "first")
    graph.send(source, "append", marker)
    get.index = -1
    graph.flush()
    assert length.sent["out"] == 2
    assert get.sent["out"] is pop.sent["last"] is marker
    assert pop.sent["rest"] == ["first"]
    assert collection(source) == ["first", marker]
    graph.send(sort, "array", ["z", "aa", "a"])
    graph.flush()
    assert sort.sent["out"] == ["a", "aa", "z"]
    assert sort.values["array"] == ["z", "aa", "a"]


@pytest.mark.parametrize(("name", "expected"), [("Sum", 10), ("Mean", 2.5)])
def test_list_reductions_accept_numeric_rows_and_reject_text(name: str, expected: float):
    errors = []
    graph = Graph(failed=errors.append)
    graph.play()
    node = graph.add(NODES[name])
    graph.send(node, "array", [["1", "2"]])
    graph.flush()
    assert errors
    assert not node.sent
    graph.send(node, "array", [[1, 2], [3, 4]])
    graph.flush()
    assert node.sent["out"] == expected


def test_join_returns_an_array_after_replacing_its_list_input():
    graph = play_graph()
    join = graph.add(NODES["Join"])
    assert isinstance(join, Join)
    graph.push(join, "arrays")
    words = ["first", ["nested"]]
    numbers = np.array([1, 2], dtype=np.int16)
    join.arrays[0].array, join.arrays[1].array = words, numbers
    graph.flush()
    assert join.sent["out"] == ["first", ["nested"], 1, 2]
    join.arrays[0].array = numbers
    graph.flush()
    np.testing.assert_array_equal(join.sent["out"], np.tile(numbers, 2), strict=True)


def test_collection_output_can_be_wired_first_and_follows_its_source():
    class ArraySink(ld.Node):
        value = ld.In(ld.Array)

    graph = play_graph()
    reverse, numbers, words = graph.add(NODES["Reverse"]), graph.add(NODES["Array"]), graph.add(NODES["List"])
    sink = graph.add(ArraySink)
    graph.connect(reverse, "out", sink, "value")
    graph.connect(numbers, "out", reverse, "array")
    assert graph.resolve(reverse, "out") == ld.Array
    graph.send(numbers, "append", 7)
    graph.flush()
    np.testing.assert_array_equal(sink.value, [7])
    graph.disconnect(numbers, "out", reverse, "array")
    with pytest.raises(ValueError, match="List -> Array input mismatch"):
        graph.connect(words, "out", reverse, "array")
    graph.disconnect(reverse, "out", sink, "value")
    graph.connect(words, "out", reverse, "array")
    assert graph.resolve(reverse, "out") == ld.List


def test_iterator_sends_each_item_on_its_own_downstream_turn():
    graph = play_graph()
    iterator, sink = graph.add(NODES["Iterator"]), graph.add(NODES["List"])
    assert isinstance(iterator, Iterator)
    graph.connect(iterator, "out", sink, "append")
    iterator.sequence = ["one", None, [2, 3], "one"]
    graph.flush()
    assert collection(sink) == ["one", None, [2, 3], "one"]
    matrix = np.arange(6).reshape(2, 3)
    iterator.sequence = matrix
    graph.flush()
    np.testing.assert_array_equal(collection(sink)[4:], matrix)
    iterator.sequence = np.array(7)
    graph.flush()
    assert collection(sink)[-1] == 7
    iterator.sequence = []
    iterator.loop = True
    graph.flush()
    assert len(collection(sink)) == 7
    assert graph.deferred.empty()


def test_iterator_finishes_each_list_from_a_single_update():
    class Lists(ld.Node):
        out = ld.Out(ld.List)

        def update(self, _ports: set[str]):
            self.out = [1, 2]
            self.out = [3, 4]

    graph = play_graph()
    lists, iterator, sink = graph.add(Lists), graph.add(NODES["Iterator"]), graph.add(NODES["List"])
    graph.connect(lists, "out", iterator, "sequence")
    graph.connect(iterator, "out", sink, "append")
    graph.flush(should_limit_to_pending=True)
    assert collection(sink) == [1]
    graph.flush()
    assert collection(sink) == [1, 2, 3, 4]


def test_iterator_steps_pauses_wraps_and_restarts_with_new_input():
    graph = play_graph()
    iterator, button, sink = graph.add(NODES["Iterator"]), graph.add(NODES["Button"]), graph.add(NODES["List"])
    assert isinstance(iterator, Iterator)
    graph.connect(button, "out", iterator, "trigger")
    graph.connect(iterator, "out", sink, "append")
    iterator.step = True
    iterator.sequence = ["a", "b"]
    graph.flush()
    assert collection(sink) == []
    press(graph, button)
    iterator.enabled = False
    press(graph, button)
    iterator.enabled = True
    press(graph, button)
    press(graph, button)
    assert collection(sink) == ["a", "b"]
    iterator.loop = True
    press(graph, button)
    iterator.sequence = ["c", "d"]
    press(graph, button)
    assert collection(sink) == ["a", "b", "a", "c"]
    iterator.loop = iterator.step = False
    graph.flush()
    press(graph, button)
    assert collection(sink) == ["a", "b", "a", "c", "d"]


def test_automatic_iterator_yields_between_loops_and_cancels_queued_work():
    graph = play_graph()
    iterator, sink = graph.add(NODES["Iterator"]), graph.add(NODES["List"])
    assert isinstance(iterator, Iterator)
    graph.connect(iterator, "out", sink, "append")
    iterator.loop = True
    iterator.sequence = [1, 2]
    graph.flush(0.1)
    assert collection(sink) == [1, 2]
    graph.flush()
    assert collection(sink) == [1, 2, 1, 2]
    iterator.step = True
    graph.flush()
    assert collection(sink) == [1, 2, 1, 2]
    iterator.sequence = [3, 4, 5]
    iterator.step = False
    graph.flush(should_limit_to_pending=True)
    assert collection(sink)[-1] == 3
    wires = graph.remove(iterator)
    graph.readmit([iterator], wires)
    graph.flush()
    assert collection(sink)[-3:] == [3, 4, 5]
    graph.pause()
    iterator.enabled = False
    graph.play()
    graph.flush()
    assert collection(sink) == [1, 2, 1, 2, 3, 4, 5]


def test_random_sends_a_number_in_its_range_when_triggered():
    graph = play_graph()
    button, random = graph.add(NODES["Button"]), graph.add(NODES["Random"])
    graph.connect(button, "out", random, "trigger")
    graph.send(random, "low", 5.0)
    graph.send(random, "high", 6.0)
    graph.flush()
    assert random.sent == {}
    drawn = set()
    for _ in range(20):
        press(graph, button)
        number = random.sent["out"]
        assert isinstance(number, float)
        drawn.add(number)
    assert len(drawn) > 1
    assert all(5.0 <= number <= 6.0 for number in drawn)


def test_random_nodes_repeat_the_seeded_sequence_independently():
    graph = play_graph()
    original = graph.add(NODES["Random"])
    assert isinstance(original, Random)
    original.seed = 0
    graph.flush()
    (copy,) = graph.load(graph.dump([original]), [NODES["Random"]])
    button = graph.add(NODES["Button"])
    for node in (original, copy):
        graph.connect(button, "out", node, "trigger")
    graph.flush()
    assert original.sent == copy.sent == {}

    draws = []
    for _ in range(3):
        press(graph, button)
        assert original.sent["out"] == copy.sent["out"]
        draws.append(original.sent["out"])
    assert len(set(draws)) == 3

    original.seed = np.int64(0)
    graph.flush()
    assert original.sent["out"] == draws[-1]
    press(graph, button)
    assert original.sent["out"] == draws[0]
    assert copy.sent["out"] != draws[0]


@pytest.mark.parametrize("is_running", [False, True], ids=["before-play", "during-play"])
def test_bundle_delivers_one_row_to_save_table(*, tmp_path: pathlib.Path, is_running: bool):
    graph = play_graph() if is_running else Graph()
    button, number, date, tone, bundle, table, save = (
        graph.add(NODES[name]) for name in ("Button", "Number", "Date", "Waveform", "Bundle", "Table", "SaveTable")
    )
    for _ in range(2):
        graph.push(bundle, "entries")
        graph.push(table, "columns")
    graph.send(save, "path", str(tmp_path / "log.csv"))
    graph.flush()
    graph.connect(table, "out", save, "table")
    graph.send(tone, "duration", 4 / 48000)
    graph.send(tone, "frequency", 12000.0)
    graph.send(date, "value", dt.date(2001, 2, 3))
    graph.send(date, "format", "DD.MM.YYYY")
    for column, source in enumerate((number, date, tone)):
        graph.connect(source, "out", bundle, f"entries.{column}.value")
        graph.connect(bundle, f"entries.{column}.out", table, f"columns.{column}.value")
    graph.send(table, "columns.0.label", "map")
    graph.connect(button, "out", bundle, "trigger")
    assert set(bundle.outputs) == {f"entries.{i}.out" for i in range(3)}
    assert graph.resolve(bundle, "entries.1.out").name == "Date"
    graph.play()
    graph.flush()
    for value in (101.5, 99.0):
        graph.send(number, "value", value)
        press(graph, button)
    graph.pause()
    with (tmp_path / "log.csv").open(newline="") as file:
        header, first, second = csv.reader(file)
    assert header == ["map", "Date", "Signal"]
    assert first[:2] == ["101.5", "2001-02-03"]
    assert second[:2] == ["99.0", "2001-02-03"]
    np.testing.assert_allclose(json.loads(first[2]), [0, 1, 0, -1], atol=1e-6)


def test_date_follows_trigger_and_format():
    graph = play_graph()
    button, date = graph.add(NODES["Button"]), graph.add(NODES["Date"])
    graph.connect(button, "out", date, "trigger")
    graph.flush()
    assert date.values["value"] == dt.date.today()
    graph.send(date, "value", dt.date(2001, 2, 3))
    graph.send(date, "format", "MM/DD/YYYY")
    graph.flush()
    assert str(date.values["value"]) == str(date.sent["out"]) == "02/03/2001"
    parse = date.inputs["value"].type.parse
    assert parse is not None
    assert parse("03.02.2001") == dt.date(2001, 2, 3)
    with pytest.raises(ValueError, match="tomorrow"):
        parse("tomorrow")
    press(graph, button)
    assert date.sent["out"] == dt.date.today()
    assert str(date.sent["out"]) == dt.date.today().strftime("%m/%d/%Y")


def test_time_round_trip_keeps_precision_with_a_short_display_format():
    graph = play_graph()
    clock = graph.add(NODES["Time"])
    value = dt.time(12, 34, 56, 789000)
    graph.send(clock, "value", value)
    graph.send(clock, "format", "HH:MM")
    graph.flush()
    saved = json.loads(json.dumps(graph.dump()))
    restored = Graph()
    restored.load(saved, NODES.values())
    restored.flush()
    assert str(restored.nodes[0].values["value"]) == "12:34"
    restored.play()
    restored.flush()
    clock = restored.nodes[0]
    assert clock.values["value"] == value
    assert str(clock.values["value"]) == "12:34"


def test_paste_restores_timer_inputs_and_delivers_the_initial_count_once():
    graph = Graph()
    timer, array = graph.add(NODES["Timer"]), graph.add(NODES["Array"])
    assert isinstance(timer, Timer)
    timer.time, timer.enabled = 60.0, False
    graph.connect(timer, "out", array, "append")
    graph.flush()
    copy = play_graph()
    try:
        timer, array = copy.load(graph.dump(), NODES.values())
        copy.flush()
        assert timer.sent["out"] == 60
        assert sent_array(array).tolist() == [60]
    finally:
        copy.pause()


def test_disconnect_clears_join_output_and_downstream_length():
    graph = play_graph()
    wave, join, length = graph.add(NODES["Waveform"]), graph.add(NODES["Join"]), graph.add(NODES["Length"])
    graph.connect(wave, "out", join, "arrays.0.array")
    graph.connect(join, "out", length, "array")
    graph.flush()
    assert length.sent["out"] == 48000
    graph.disconnect(wave, "out", join, "arrays.0.array")
    graph.flush()
    assert sent_array(join).size == 0
    assert length.sent["out"] == 0


def test_datetime_joins_date_and_time():
    graph = play_graph()
    date, clock, joined = (
        graph.add(NODES["Date"]),
        graph.add(NODES["Time"]),
        graph.add(NODES["Datetime"]),
    )
    graph.connect(date, "out", joined, "date")
    graph.connect(clock, "out", joined, "time")
    graph.send(date, "value", dt.date(2001, 2, 3))
    graph.send(clock, "value", dt.time(4, 5, 6))
    graph.send(joined, "format", "MM/DD/YYYY HH:MM")
    graph.flush()
    assert joined.sent["out"] == dt.datetime(2001, 2, 3, 4, 5, 6)
    assert str(joined.sent["out"]) == "02/03/2001 04:05"
    assert graph.resolve(joined, "out").name == "Datetime"


def test_scheduler_fires_each_row_with_its_previous_and_next_datetimes():
    graph = Graph()
    scheduler, source, sink = graph.add(NODES["Scheduler"]), graph.add(NODES["Datetime"]), graph.add(NODES["List"])
    assert isinstance(scheduler, Scheduler)
    assert isinstance(source, Datetime)
    graph.push(scheduler, "times")
    graph.push(scheduler, "times")
    first = dt.datetime.now() + dt.timedelta(milliseconds=200)
    last = first + dt.timedelta(milliseconds=50)
    scheduler.times[0].datetime = last
    source.date, source.time = first.date(), first.time()
    for entry in scheduler.times[1:]:
        graph.connect(source, "out", scheduler, entry.format_port("datetime"))
    graph.connect(scheduler, "out", sink, "append")
    signals = []

    def changed(node: Node, port: str):
        if node is scheduler and port == "out":
            signals.append((node.sent["previous"], node.sent["next"], dt.datetime.now()))

    graph.changed = changed
    ready = threading.Event()
    graph.wake = lambda: ready.set() if threading.get_ident() != graph.owner else None
    graph.play()
    try:
        graph.flush()
        assert scheduler.sent["next"] == first
        assert scheduler.sent.get("previous") is None
        while len(signals) < 3:
            assert ready.wait(2)
            ready.clear()
            graph.flush()
        assert [(previous, upcoming) for previous, upcoming, _ in signals] == [
            (first, first),
            (first, last),
            (last, None),
        ]
        assert all(previous <= observed for previous, _, observed in signals)
        assert collection(sink) == [True, True, True]
        assert all(entry.datetime is None for entry in scheduler.times)
        scheduler.clear = True
        graph.flush()
        assert scheduler.sent["previous"] is None
    finally:
        graph.pause()


def test_scheduler_edits_removal_clear_and_saved_rows():
    graph = play_graph()
    scheduler = graph.add(NODES["Scheduler"])
    assert isinstance(scheduler, Scheduler)
    graph.push(scheduler, "times")
    first = dt.datetime.now(dt.UTC) + dt.timedelta(days=1)
    last = first + dt.timedelta(days=1)
    scheduler.times[0].datetime, scheduler.times[1].datetime = first, last
    graph.flush()
    try:
        assert scheduler.sent["next"] == first
        scheduler.times[0].datetime = last + dt.timedelta(hours=1)
        graph.flush()
        assert scheduler.sent["next"] == last
        graph.pop(scheduler, "times", 1)
        graph.flush()
        assert scheduler.sent["next"] == scheduler.times[0].datetime
        (copy,) = graph.load(graph.dump(), [NODES["Scheduler"]])
        assert isinstance(copy, Scheduler)
        graph.flush()
        assert copy.sent["next"] == scheduler.times[0].datetime
        copy.clear = True
        graph.flush()
        assert copy.sent == {"next": None, "previous": None}
        assert copy.times[0].datetime is None
        assert graph.dump([copy])["nodes"][0]["values"] == {}
    finally:
        graph.pause()


@pytest.mark.parametrize("action", ["clear", "pause", "remove", "resend"])
def test_scheduler_handles_changes_before_a_queued_signal(action: str, monkeypatch: pytest.MonkeyPatch):
    graph = play_graph()
    scheduler, sink = graph.add(NODES["Scheduler"]), graph.add(Sink)
    assert isinstance(scheduler, Scheduler)
    graph.connect(scheduler, "out", sink, "trigger")
    clock = Mock()
    now = dt.datetime.now(dt.UTC)
    clock.now.return_value = now
    monkeypatch.setattr(sys.modules[type(scheduler).__module__], "datetime", clock)
    due = now + dt.timedelta(minutes=5)
    try:
        scheduler.times[0].datetime = due
        graph.flush()
        if action == "clear":
            scheduler.clear = True
        elif action == "resend":
            scheduler.times[0].datetime = due.replace()
        clock.now.return_value = due + dt.timedelta(seconds=1)
        alarm = scheduler.alarm
        assert alarm is not None
        alarm.function()
        if action == "pause":
            graph.pause()
            graph.play()
        elif action == "remove":
            wires = graph.remove(scheduler)
            graph.readmit([scheduler], wires)
        graph.flush()
        assert scheduler.sent["next"] is None
        assert scheduler.sent.get("previous") == (due if action == "resend" else None)
        assert sink.fired == (1 if action == "resend" else 0)
    finally:
        graph.pause()


def test_listener_passes_each_input_through_and_fires_once():
    graph = play_graph()
    listener, sink = graph.add(NODES["Listener"]), graph.add(Sink)
    graph.connect(listener, "out", sink, "value")
    graph.connect(listener, "trigger", sink, "trigger")
    graph.flush()
    assert sink.fired == 0

    array = np.arange(3)
    for count, value in enumerate((array, array, False, None), 1):
        graph.send(listener, "value", value)
        graph.flush()
        assert sink.value is value
        assert sink.fired == count


def test_delay_fires_once_per_trigger_after_its_duration():
    graph = play_graph()
    button, delay, sink = graph.add(NODES["Button"]), graph.add(NODES["Delay"]), graph.add(Sink)
    assert isinstance(delay, Delay)
    graph.connect(button, "out", delay, "trigger")
    graph.connect(delay, "out", sink, "trigger")
    try:
        delay.unit = "minutes"
        press(graph, button)
        delay.unit, delay.duration = "milliseconds", 25.0
        started = time.monotonic()
        press(graph, button)
        press(graph, button)
        delay.duration = 10000.0
        graph.flush()
        while sink.fired < 2 and time.monotonic() - started < 2:
            graph.flush()
            if sink.fired:
                assert time.monotonic() - started >= 0.025
            time.sleep(0.001)
        assert sink.fired == 2
    finally:
        graph.pause()


@pytest.mark.parametrize("restart", ["pause", "remove"])
def test_delay_discards_queued_triggers_on_restart(restart: str):
    graph = play_graph()
    delay, sink = graph.add(NODES["Delay"]), graph.add(Sink)
    assert isinstance(delay, Delay)
    wire = (delay, "out", sink, "trigger")
    graph.connect(*wire)
    delay.duration = 0
    graph.flush()
    ready = threading.Event()
    graph.wake = lambda: ready.set() if threading.get_ident() != graph.owner else None
    try:
        delay.trigger = True
        graph.flush(should_limit_to_pending=True)
        assert ready.wait(2)
        if restart == "pause":
            graph.pause()
            graph.play()
        else:
            graph.remove(delay)
            graph.readmit([delay], [wire])
        graph.flush()
        assert sink.fired == 0
        ready.clear()
        delay.trigger = False
        delay.trigger = True
        graph.flush(should_limit_to_pending=True)
        assert ready.wait(2)
        graph.flush()
        assert sink.fired == 1
    finally:
        graph.pause()


def test_clock_fires_at_its_interval_while_enabled():
    errors = []
    graph = Graph(failed=errors.append)
    graph.play()
    clock, sink = graph.add(NODES["Clock"]), graph.add(Sink)
    assert isinstance(clock, Clock)
    unit = graph.add(NODES["Text"])
    assert isinstance(unit, Text)
    graph.connect(unit, "out", clock, "unit")
    graph.connect(clock, "out", sink, "trigger")
    graph.send(clock, "every", 20.0)
    graph.flush()
    assert errors
    assert clock.unit == "seconds"
    unit.value = "milliseconds"
    graph.flush()
    time.sleep(1.0)
    graph.send(clock, "enabled", value=False)
    graph.flush()
    fired = sink.fired
    assert 30 <= fired <= 55
    time.sleep(0.3)
    graph.flush()
    assert sink.fired == fired
    graph.pause()


def test_stopwatch_measures_from_play_from_reset_and_from_the_trigger_before(monkeypatch: pytest.MonkeyPatch):
    now = 100.0
    monkeypatch.setattr(time, "perf_counter", lambda: now)
    graph = play_graph()
    watch = graph.add(NODES["Stopwatch"])
    assert isinstance(watch, Stopwatch)

    def fire(port: str, at: float):
        nonlocal now
        now = at
        graph.send(watch, port, value=True)
        graph.send(watch, port, value=False)
        graph.flush()

    graph.flush()
    assert not watch.sent
    fire("trigger", 101.5)
    assert watch.sent == {"elapsed": 1.5, "interval": 1.5}
    fire("trigger", 102.0)
    assert watch.sent == {"elapsed": 2.0, "interval": 0.5}
    fire("reset", 110.0)
    assert watch.sent == {"elapsed": 2.0, "interval": 0.5}
    watch.unit = "milliseconds"
    fire("trigger", 110.25)
    assert watch.sent == pytest.approx({"elapsed": 250, "interval": 250})
    graph.pause()
    now = 500.0
    graph.play()
    fire("trigger", 501.0)
    assert watch.sent == pytest.approx({"elapsed": 1000, "interval": 1000})
    graph.pause()


def test_timer_counts_down_to_zero_and_up_from_a_new_time():
    graph = play_graph()
    timer, sink = graph.add(NODES["Timer"]), graph.add(Sink)
    assert isinstance(timer, Timer)
    graph.connect(timer, "out", sink, "value")
    graph.send(timer, "time", 60.0)
    graph.send(timer, "count", "count down")
    graph.send(timer, "every", 20.0)
    graph.send(timer, "unit", "milliseconds")
    graph.flush()
    assert sink.value == 60.0
    time.sleep(0.3)
    graph.flush()
    assert sink.value == 0.0
    graph.send(timer, "count", "count up")
    graph.flush()
    time.sleep(0.3)
    graph.send(timer, "enabled", value=False)
    graph.flush()
    counted = sink.value
    assert isinstance(counted, float)
    assert 160.0 <= counted <= 340.0
    assert counted % 20 == 0
    time.sleep(0.1)
    graph.flush()
    assert sink.value == counted
    graph.pause()
    graph.play()
    graph.flush()
    assert sink.value == counted
    timer.reset = True
    graph.flush()
    assert sink.value == 60.0
    assert not timer.enabled
    graph.send(timer, "time", 5.0)
    graph.flush()
    assert sink.value == 5.0
    graph.pause()


def test_timer_reset_restores_the_start_time_and_discards_pending_ticks():
    graph = Graph()
    button, timer, sink = graph.add(NODES["Button"]), graph.add(NODES["Timer"]), graph.add(Sink)
    assert isinstance(button, Button)
    assert isinstance(timer, Timer)
    graph.connect(button, "out", timer, "reset")
    graph.connect(timer, "out", sink, "value")
    timer.time, timer.every, timer.unit = 10.0, 50.0, "milliseconds"
    tick = threading.Event()
    graph.wake = lambda: tick.set() if threading.get_ident() != graph.owner else None
    graph.play()
    try:
        for _ in range(2):
            tick.clear()
            assert tick.wait(2)
            graph.flush(should_limit_to_pending=True)
            count, start = sink.value, timer.time
            assert count is not None
            assert start is not None
            assert count > start

            button.value = True
            button.value = False
            tick.clear()
            assert tick.wait(2)
            graph.flush(should_limit_to_pending=True)
            assert sink.value == timer.time
    finally:
        graph.pause()


def test_timer_ignores_a_tick_that_runs_before_an_empty_every_reaches_its_update(monkeypatch: pytest.MonkeyPatch):
    errors = []
    graph = Graph(failed=errors.append)
    number, timer = graph.add(Number), graph.add(NODES["Timer"])
    assert isinstance(timer, Timer)
    graph.connect(number, "out", timer, "time")
    number.value, timer.count = 5.0, "count down"
    monkeypatch.setattr(_tickers, "threading", SimpleNamespace(Thread=Mock()))
    graph.play()
    graph.flush()
    paced = timer.paced
    # The unfinished upstream update holds the Timer's own update, so the queued tick runs first.
    graph.wait_for_update(number, is_waiting=True)
    timer.every = None
    timer.post(timer.tick, is_active=lambda: timer.paced is paced)
    graph.flush()
    assert timer in graph.blocked
    assert timer.sent["out"] == 5.0
    assert not errors
    graph.pause()


def test_convert_sends_arrays_and_lists_and_rejects_an_unavailable_target():
    errors = []
    graph = Graph(failed=errors.append)
    graph.play()
    node = graph.add(NODES["Convert"])
    assert isinstance(node, Convert)
    graph.flush()
    assert node.sent == {}
    graph.send(node, "to", "Array")
    graph.send(node, "value", [1, 2])
    graph.flush()
    assert sent_array(node).tolist() == [1.0, 2.0]
    assert sent_array(node).dtype == float
    graph.send(node, "value", 4.0)
    graph.flush()
    assert sent_array(node).tolist() == [4.0]
    graph.send(node, "to", "List")
    graph.send(node, "value", np.array([1.0, 2.0]))
    graph.flush()
    assert node.sent["out"] == [1.0, 2.0]
    assert errors == []
    graph.send(node, "to", "Text")
    graph.send(node, "value", "maybe")
    graph.send(node, "to", "Bool")
    graph.flush()
    assert node.sent["out"] == "maybe"
    assert node.to == "Text"
    assert errors == ["Convert.to expects one of ('Text', 'List'), received 'Bool'."]


def test_operation_joins_texts_with_plus():
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(NODES["Operation"])
    assert isinstance(node, Operation)
    read = node.inputs["operands.0.value"].type.parse
    assert read is not None
    assert (read("3"), read("Mouse_")) == (3.0, "Mouse_")
    node.operands[0].value, node.operands[1].value = "Mouse_", "1"
    graph.play()
    graph.flush()
    assert node.sent["out"] == "Mouse_1"
    assert errors == []
    node.operands[1].value = 1.0
    graph.flush()
    assert errors == ["Operation: Text only joins text, with +."]


def test_clock_keeps_its_schedule_when_an_input_receives_the_value_it_has(monkeypatch: pytest.MonkeyPatch):
    graph = Graph()
    clock, sink = graph.add(NODES["Clock"]), graph.add(Sink)
    assert isinstance(clock, Clock)
    graph.connect(clock, "out", sink, "trigger")
    clock.every = 10.0
    monotonic = Mock(return_value=0.0)
    monkeypatch.setattr(_tickers, "time", SimpleNamespace(monotonic=monotonic))
    monkeypatch.setattr(_tickers, "threading", SimpleNamespace(Thread=Mock()))

    def wait(seconds: float) -> bool:
        # Deliver an unchanged interval halfway through each wait.
        assert seconds == 10.0
        monotonic.return_value += seconds / 2
        clock.every = 10.0
        graph.flush()
        is_changed = clock.changed.is_set()
        if not is_changed:
            monotonic.return_value += seconds / 2
        if monotonic.return_value >= 50.0:
            clock.stopped.set()
        return is_changed

    monkeypatch.setattr(clock.changed, "wait", wait)
    graph.play()
    try:
        clock.run()
        graph.flush()
        assert sink.fired == 5
    finally:
        graph.pause()


def write_plugins(folder: pathlib.Path, **modules: str):
    folder.mkdir()
    for name, source in modules.items():
        (folder / f"{name}.py").write_text(source, encoding="utf-8")


NODE = """import labdag as ld


class {name}(ld.Node):
    KIND = "rig.{name}"
    value = ld.In(ld.Number)
"""


def test_loader_skips_private_modules_and_records_why_a_plugin_failed(tmp_path: pathlib.Path):
    write_plugins(
        tmp_path / "lab_rig",
        scale=NODE.format(name="Scale"),
        _base=NODE.format(name="Base"),
        scope="import vendor_sdk_that_is_absent\n",
        imaging='import labdag as ld\n\nImageType = ld.DataType("Image")\n' + NODE[20:].format(name="Frame"),
    )
    failed = {}
    plugins = load(tmp_path / "lab_rig", failed)
    assert {place: [cls.__name__ for cls in classes] for place, classes in plugins.items()} == {"scale": ["Scale"]}
    assert failed == {
        "scope": "No module named 'vendor_sdk_that_is_absent'",
        "imaging": "labdag defines another type named Image.",
    }


def test_loader_loads_the_default_folder_and_the_plugins_that_enabled_names(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    built_in = set(load(enabled=set()))
    assert {menu.partition(".")[0] for menu in built_in} == set(loader.ORDER)
    assert set(load(enabled={"ponemah"})) == built_in | {"ponemah"}
    write_plugins(tmp_path / "lab_rig", values=NODE.format(name="Probe"))
    write_plugins(tmp_path / "lab_rig" / "default", scale=NODE.format(name="Scale"))
    points = [SimpleNamespace(name="sensors", value="lab_rig.values", dist=None)]
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(loader, "entry_points", lambda **_filters: points)
    assert set(load(tmp_path / "lab_rig", enabled=set())) == {"scale"}
    assert set(load(tmp_path / "lab_rig", enabled={"values", "sensors"})) == {
        "scale",
        "values",
        "sensors",
    }


def test_optional_lists_bundled_and_registered_plugins(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    plugins = {plugin.name: plugin for plugin in loader.list_optional_plugins()}
    assert list(plugins) == ["basler", "matlab", "mne", "mouselite", "ponemah"]
    assert [plugin.title for plugin in plugins.values()] == [
        "Basler",
        "MATLAB",
        "MNE",
        "MouseLite",
        "Ponemah",
    ]
    assert plugins["mne"].extra == "mne"
    assert plugins["mne"].packages == ("mne", "scikit-learn")
    assert plugins["mne"].summary.startswith("Read, clean, epoch")
    assert plugins["ponemah"].extra is None
    assert plugins["ponemah"].packages == ()
    monkeypatch.setattr(loader, "is_installed", lambda package: package == "mne")
    assert plugins["mne"].missing == ["scikit-learn"]
    write_plugins(
        tmp_path / "lab_rig",
        _base="",
        gauges='"""Gauges of the rig.\n\nMore."""\nMENU = "Rig Gauges"\n',
    )
    write_plugins(tmp_path / "lab_rig" / "default", __init__="", scale=NODE.format(name="Scale"))
    points = [SimpleNamespace(name="sensors", value="lab_sensors", dist=None)]
    monkeypatch.setattr(loader, "entry_points", lambda **_filters: points)
    found = loader.list_optional_plugins(tmp_path / "lab_rig")
    assert [(plugin.name, plugin.module, plugin.title, plugin.summary, plugin.extra) for plugin in found] == [
        ("gauges", "lab_rig.gauges", "Rig Gauges", "Gauges of the rig.", None),
        ("sensors", "lab_sensors", "Sensors", "", None),
    ]


def test_install_command_syncs_the_present_extras_in_a_uv_checkout(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(loader.shutil, "which", lambda _name: "/bin/uv")
    monkeypatch.setattr(loader, "read_extras", lambda: {"basler": ("pypylon",), "mne": ("mne", "scikit-learn")})
    monkeypatch.setattr(loader, "is_installed", lambda package: package == "pypylon")
    command, folder = loader.build_install_command("mne")
    assert command == ["/bin/uv", "sync", "--extra", "basler", "--extra", "mne"]
    assert folder == str(loader.BUNDLED.parents[1])
    monkeypatch.setattr(loader.shutil, "which", lambda _name: None)
    command, folder = loader.build_install_command("mne")
    assert command == [sys.executable, "-m", "pip", "install", "labdag[mne]"]
    assert folder is None


def test_loader_finds_the_plugins_that_distributions_register(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    package = tmp_path / "site" / "lab_sensor"
    package.parent.mkdir()
    write_plugins(package, __init__=NODE.format(name="Probe"), pressure=NODE.format(name="Gauge"))
    write_plugins(tmp_path / "lab_empty")
    monkeypatch.syspath_prepend(str(package.parent))
    points = [SimpleNamespace(name="sensors", value="lab_sensor", dist=None)]
    monkeypatch.setattr(loader, "entry_points", lambda group: points if group == loader.GROUP else [])
    plugins = load(tmp_path / "lab_empty")
    assert {place: [cls.__name__ for cls in classes] for place, classes in plugins.items()} == {
        "sensors": ["Probe"],
        "sensors.pressure": ["Gauge"],
    }
    assert plugins["sensors"][0].__module__ == "lab_sensor"


def test_loader_isolates_failure_in_parent_of_registered_module(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    write_plugins(tmp_path / "unavailable_rig", __init__="raise RuntimeError('SDK unavailable')")
    write_plugins(tmp_path / "working_rig", __init__=NODE.format(name="Probe"))
    folder = tmp_path / "entry_point_test"
    folder.mkdir()
    points = [
        SimpleNamespace(name="broken", value="unavailable_rig.sensor", dist=None),
        SimpleNamespace(name="working", value="working_rig", dist=None),
    ]
    monkeypatch.setattr(loader, "entry_points", lambda **_filters: points)
    failed = {}
    plugins = load(folder, failed)
    assert failed == {"broken": "SDK unavailable"}
    assert [cls.__name__ for cls in plugins["working"]] == ["Probe"]


@pytest.mark.usefixtures("isolated_types")
def test_rejected_plugin_cannot_register_converters(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    folder = tmp_path / "converter_test"
    folder.mkdir()
    vendor = tmp_path / "sensor_vendor"
    vendor.mkdir()
    unit = 'Unit = ld.DataType("Rig unit")\nld.register_converter(Unit, lambda n: n / 10)'
    write_plugins(vendor / "first_rig", __init__=NODE.format(name="Gauge") + unit)
    write_plugins(
        vendor / "second_rig",
        __init__=NODE.format(name="Sensor")
        + 'Extra = ld.DataType("Rejected unit")\nld.register_converter(Extra, str)\n'
        + unit.replace("n / 10", "n * 10"),
    )
    points = [
        SimpleNamespace(name=name, value=f"sensor_vendor.{name}", dist=None) for name in ("first_rig", "second_rig")
    ]
    monkeypatch.setattr(loader, "entry_points", lambda **_filters: points)
    original = find_converters()
    for _ in range(2):
        failed = {}
        assert set(load(folder, failed)) == {"first_rig"}
        assert failed == {"second_rig": "sensor_vendor.first_rig defines another type named Rig unit."}
        registered = find_converters()
        assert registered.pop("Rig unit")(5) == 0.5
        assert registered == original


@pytest.mark.usefixtures("isolated_types")
def test_loader_retries_registrations_from_a_rejected_import(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    folder = tmp_path / "registration_retry"
    (tmp_path / "shared_sensor_units.py").write_text(
        "import labdag as ld\n"
        'Unit = ld.register_type(ld.DataType("Sample unit"))\n'
        "ld.register_converter(Unit, int, sources=(ld.Number,))\n"
        "ld.ui.register_preview(Unit, lambda: (None, print))\n"
    )
    write_plugins(
        folder,
        instrument=(
            "from pathlib import Path\nfrom . import samples\n"
            + NODE.format(name="Instrument")
            + 'Unit = ld.register_type(ld.DataType("Instrument unit"))\n'
            + 'if not Path(__file__).with_suffix(".ready").exists():\n'
            + '    raise RuntimeError("missing device")\n'
        ),
        samples=NODE.format(name="Samples") + "from shared_sensor_units import Unit\n",
    )
    monkeypatch.setattr(loader, "entry_points", lambda **_filters: [])
    failed = {}
    assert set(load(folder, failed)) == {"samples"}
    assert failed == {"instrument": "missing device"}
    samples = sys.modules["registration_retry.samples"]
    assert find_converters(ld.Number)["Sample unit"](2.5) == 2
    assert ld.ui.find_preview(samples.Unit) is not None
    (folder / "instrument.ready").touch()
    assert set(load(folder, failed)) == {"instrument", "samples"}
    assert not failed
    instrument = sys.modules["registration_retry.instrument"]
    assert instrument.samples is samples


@pytest.mark.usefixtures("isolated_types")
def test_plugins_can_register_a_cached_external_dependency_after_a_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    vendor = tmp_path / "vendor"
    write_plugins(
        vendor,
        external_units=(
            "import labdag as ld\n"
            'Unit = ld.DataType("External unit")\n'
            "calls = []\n"
            "def register():\n"
            "    calls.append(Unit)\n"
            "    ld.register_converter(Unit, int, sources=(ld.Number,))\n"
        ),
    )
    local = tmp_path / "local"
    local.mkdir()
    folder = local / "external_registration"
    register = "import external_units\nexternal_units.register()\n"
    write_plugins(
        folder,
        broken=register + 'raise RuntimeError("missing instrument")',
        working=register + NODE.format(name="Probe"),
    )
    monkeypatch.syspath_prepend(str(vendor))
    monkeypatch.setattr(loader, "entry_points", lambda **_filters: [])
    failed = {}
    assert set(load(folder, failed)) == {"working"}
    assert failed == {"broken": "missing instrument"}
    external_units = sys.modules["external_units"]
    assert external_units.calls == [external_units.Unit, external_units.Unit]
    assert find_converters(ld.Number)["External unit"](2.5) == 2


def test_loader_reports_both_classes_that_claim_a_kind(tmp_path: pathlib.Path):
    folder = tmp_path / "rig_collision"
    write_plugins(
        folder,
        first=NODE.format(name="Scale"),
        second=NODE.format(name="Other").replace("rig.Other", "rig.Scale"),
        third=NODE.format(name="Probe"),
    )
    failed = {}
    plugins = load(folder, failed)
    assert set(plugins) == {"first", "third"}
    assert failed == {
        "second": "rig_collision.first.Scale and rig_collision.second.Other both declare KIND 'rig.Scale'."
    }


def test_python_runs_its_code_on_the_arguments_and_reports_a_failure():
    errors = []
    graph = play_graph(failed=errors.append)
    node = graph.add(NODES["Python"])
    assert isinstance(node, Python)
    graph.push(node, "arguments")
    first, second = node.arguments
    first.value, second.value = np.array([1.0, 2.0]), 3
    node.code = "total = np.sum(a)\nout = float(total * b)"
    graph.flush()
    assert node.sent["out"] == 9.0
    assert not graph.copy_failures()
    node.code = "out = a +"
    graph.flush()
    assert errors == [graph.copy_failures()[node, "update"]]
    assert "invalid syntax" in errors[0]
    node.code = "total = a"
    graph.flush()
    assert errors[-1] == graph.copy_failures()[node, "update"] == "Python: Assign the result to out."


@pytest.mark.usefixtures("app")
def test_serial_reads_complete_lines_and_writes_utf8(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(QSerialPort, "open", Mock(return_value=True))
    graph = play_graph()
    node = graph.add(NODES["Serial"])
    assert isinstance(node, Serial)
    sink = graph.add(Sink)
    graph.connect(node, "out", sink, "value")
    graph.connect(node, "received", sink, "trigger")
    node.port = "COM3"
    node.baud_rate = 19200
    node.enabled = True
    graph.flush()
    connection = node.connection
    assert connection is not None
    assert node.sent["connected"]
    assert (connection.portName(), connection.baudRate()) == ("COM3", 19200)
    received = QByteArray()
    incoming = QBuffer(received)
    assert incoming.open(QIODevice.OpenModeFlag.ReadOnly)
    connection.canReadLine, connection.readLine = incoming.canReadLine, incoming.readLine
    connection.close = Mock()

    lines = []

    def record(wire: tuple):
        if wire[3] == "trigger":
            lines.append(sink.value)

    graph.carried = record
    received.append(b"10 \xc2")
    connection.readyRead.emit()
    graph.flush()
    assert lines == []
    assert "out" not in node.sent
    received.append(b"\xb5A\r\n20 mA\n")
    connection.readyRead.emit()
    graph.flush()
    assert lines == ["10 µA", "20 mA"]
    assert sink.fired == 2

    connection.write = Mock(return_value=7)
    node.message = "10 µA"
    node.send = True
    graph.flush()
    connection.write.assert_called_once_with(b"10 \xc2\xb5A\n")
    received.append(b"late\n")
    connection.readyRead.emit()
    graph.pause()
    graph.flush()
    connection.close.assert_called_once_with()
    assert node.connection is None
    assert lines == ["10 µA", "20 mA"]


@pytest.mark.usefixtures("app")
def test_serial_reports_open_errors_and_device_loss(monkeypatch: pytest.MonkeyPatch):
    errors = []
    graph = play_graph(failed=errors.append)
    node = graph.add(NODES["Serial"])
    assert isinstance(node, Serial)
    node.enabled = True
    graph.flush()
    empty = graph.copy_failures()[node, "start"]
    assert "Enter a port." in empty
    port = "LabDAG-missing-serial-port"
    node.port = port
    graph.flush()
    missing = graph.copy_failures()[node, "start"]
    assert port in missing
    assert node.connection is None
    assert node.sent["connected"] is False

    monkeypatch.setattr(QSerialPort, "open", Mock(return_value=True))
    node.port = "COM3"
    graph.flush()
    connection = node.connection
    assert connection is not None
    connection.close = Mock()
    connection.errorOccurred.emit(QSerialPort.SerialPortError.NoError)
    graph.flush()
    assert node.sent["connected"]
    assert not graph.copy_failures()
    connection.setErrorString("Device disconnected")
    connection.errorOccurred.emit(QSerialPort.SerialPortError.ResourceError)
    graph.flush()
    connection.close.assert_called_once_with()
    assert node.connection is None
    assert node.sent["connected"] is False
    lost = graph.copy_failures()[node, "disconnect"]
    assert "Device disconnected" in lost
    assert errors == [empty, missing, lost]
