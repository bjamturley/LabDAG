from __future__ import annotations

import numpy as np
import pytest

import labdag as ld
from labdag import geometry as geo
from labdag.graph import Graph
from labdag.plugins.default import objects
from labdag.plugins.default.functions import Convert, Operation, list_targets
from labdag.plugins.default.functions.signals import Gain
from labdag.plugins.default.functions.table import Column
from labdag.plugins.default.geometry import Point as PointNode
from labdag.signals import Signal, SignalType
from labdag.tables import Table, TableType
from labdag.types import DataType


def convert_value(value: object, to: str) -> object:
    graph = Graph(failed=pytest.fail)
    node = graph.add(Convert)
    node.to, node.value = to, value
    graph.play()
    graph.flush()
    assert node.to == to
    return node.sent["out"]


def test_convert_reads_table_rows_and_cells():
    table = Table({"trial": [1, 2], "score": [0.5, 1.5]})
    assert convert_value(table, "List") == [{"trial": 1, "score": 0.5}, {"trial": 2, "score": 1.5}]
    cells = convert_value(table, "Array")
    np.testing.assert_array_equal(cells, [[1, 0.5], [2, 1.5]], strict=True)


@pytest.mark.parametrize(
    ("value", "columns"),
    [
        ([{"a": 1, "b": "x"}, {"a": 2}], {"a": [1, 2], "b": ["x", None]}),
        ({"a": 1, "b": "x"}, {"a": [1], "b": ["x"]}),
        (np.array([[1, 2], [3, 4], [5, 6]]), {"Column 1": [1, 3, 5], "Column 2": [2, 4, 6]}),
        (np.array([1.5, 2.5]), {"Column 1": [1.5, 2.5]}),
    ],
)
def test_convert_builds_a_table_from_records_or_array_columns(value: dict | list | np.ndarray, columns: dict):
    table = convert_value(value, "Table")
    assert isinstance(table, Table)
    assert {name: cells.tolist() for name, cells in table.columns.items()} == columns


def test_converted_table_feeds_table_nodes():
    graph = Graph(failed=pytest.fail)
    convert, column = graph.add(Convert), graph.add(Column)
    graph.connect(convert, "out", column, "table")
    convert.to, convert.value = "Table", np.array([[1, 2], [3, 4]])
    column.column = "Column 2"
    graph.play()
    graph.flush()
    cells = column.sent["out"]
    assert isinstance(cells, np.ndarray)
    assert cells.tolist() == [2, 4]


@pytest.mark.parametrize("value", ["3, -1.5", [3, -1.5], np.array([3, -1.5])])
def test_convert_reads_a_point_and_feeds_geometry(value: list | str | np.ndarray):
    graph = Graph(failed=pytest.fail)
    convert, point = graph.add(Convert), graph.add(PointNode)
    graph.connect(convert, "out", point, "value")
    convert.to, convert.value = "Point", value
    graph.play()
    graph.flush()
    assert point.sent["out"] == geo.Point(3, -1.5)


def test_convert_exchanges_geometry_and_arrays():
    np.testing.assert_array_equal(convert_value(geo.Point(3, 4), "Array"), [3, 4], strict=True)
    corners = np.array([[0.0, 0], [4, 0], [4, 2]])
    triangle = convert_value(corners, "Shape")
    assert triangle == geo.Shape(tuple(geo.Point(x, y) for x, y in corners))
    np.testing.assert_array_equal(convert_value(triangle, "Array"), corners, strict=True)
    box = geo.Box((geo.Point(0, 0), geo.Point(2, 1)))
    vertices = convert_value(box, "Array")
    assert isinstance(vertices, np.ndarray)
    assert vertices.tolist() == [[0, 0], [2, 0], [2, 1], [0, 1]]
    empty = convert_value(geo.Shape(()), "Array")
    assert isinstance(empty, np.ndarray)
    assert empty.shape == (0, 2)


@pytest.mark.parametrize(
    ("to", "value", "message"),
    [
        ("Point", [1, 2, 3], "Point conversion requires two finite numbers."),
        ("Point", "1; 2", "Point conversion requires two finite numbers."),
        ("Shape", np.zeros((2, 3)), "Shape conversion requires an array with a row of x, y"),
        ("Table", [1, 2], "Expected a list of records."),
        (
            "Array",
            geo.Shape.from_list([[(0, 0), (9, 0), (9, 9)], [(1, 1), (2, 1), (2, 2)]]),
            "A compound shape has several lists of points.",
        ),
    ],
)
def test_selected_strict_target_reports_a_value_that_fails(
    to: str, value: list | str | geo.Shape | np.ndarray, message: str
):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(Convert)
    node.to, node.value = to, value
    graph.play()
    graph.flush()
    assert node.to == to
    assert not node.sent
    assert len(errors) == 1
    assert message in errors[0]


def test_convert_lists_signal_samples_and_writes_whole_numbers_as_wires_do():
    assert convert_value(Signal(np.array([[1, 0.5], [0, -1]]), 8000), "List") == [[1, 0.5], [0, -1]]
    assert convert_value(3.0, "Text") == "3"
    assert convert_value(2.5, "Text") == "2.5"


@pytest.mark.parametrize(
    ("wire_type", "value", "expected"),
    [
        (TableType, None, ("Text", "Array", "List")),
        (geo.BoxType, None, ("Text", "Array", "List")),
        (ld.Record, None, ("Text", "Bool", "List", "Table")),
        (ld.Text, None, ("Number", "Text", "Bool", "Array", "List", "Point")),
        (ld.Number, None, ("Number", "Text", "Bool", "Array", "List")),
        (ld.Any, {"a": 1}, ("Text", "Bool", "List", "Table")),
        (ld.Any, "1, 2", ("Text", "List", "Point")),
        (ld.Any, [{"a": 1}], ("Text", "Bool", "List", "Table")),
        (ld.Any, np.zeros((3, 2)), ("Text", "Array", "List", "Image", "Shape", "Table")),
        (ld.Any, np.zeros(2), ("Text", "Array", "List", "Image", "Point", "Table")),
        (ld.Array, [1.0, 2.0], ("Text", "Array", "List")),
    ],
)
def test_conversion_choices_follow_the_source(wire_type: DataType, value: object, expected: tuple):
    assert list_targets(wire_type, value)[: len(expected)] == expected


@pytest.mark.parametrize(
    ("operation", "value", "expected"),
    [
        ("√", 9.0, 3.0),
        ("exp", 0.0, 1.0),
        ("log10", 1000.0, 3.0),
        ("sin", np.pi / 2, 1.0),
        ("cos", 0.0, 1.0),
        ("tan", 0.0, 0.0),
        ("floor", -1.5, -2.0),
        ("ceil", -1.5, -1.0),
    ],
)
def test_unary_operation_maps_numbers_and_arrays(operation: str, value: float, expected: float):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(Operation)
    node.operation, node.operands[0].value = operation, value
    graph.play()
    graph.flush()
    assert node.sent["out"] == pytest.approx(expected)
    node.operands[0].value = np.array([value, value])
    graph.flush()
    applied = node.sent["out"]
    assert isinstance(applied, np.ndarray)
    np.testing.assert_allclose(applied, [expected, expected])
    node.operands[0].value = "text"
    graph.flush()
    assert errors == [f"Operation: {operation} requires a number or an array."]


def test_square_root_reports_a_negative_number():
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(Operation)
    node.operation, node.operands[0].value = "√", -1.0
    graph.play()
    graph.flush()
    assert len(errors) == 1
    assert "out" not in node.sent


def test_operation_keeps_a_signal_through_arithmetic():
    errors = []
    graph = Graph(failed=errors.append)
    source, node, gain = graph.add(objects.Signal), graph.add(Operation), graph.add(Gain)
    graph.connect(source, "out", node, "operands.0.value")
    graph.connect(node, "out", gain, "signal")
    stereo = Signal(np.array([[1, -1], [0.5, -0.5]]), 8000, ("left", "right"))
    source.value = stereo
    node.operation, node.operands[1].value = "×", 2.0
    graph.play()
    graph.flush()
    doubled = node.sent["out"]
    assert isinstance(doubled, Signal)
    assert node.sent_types["out"] == SignalType
    assert (doubled.sample_rate, doubled.channels) == (8000, ("left", "right"))
    np.testing.assert_array_equal(doubled.samples, stereo.samples * 2)
    gained = gain.sent["out"]
    assert isinstance(gained, Signal)
    assert gained.sample_rate == 8000

    node.operation = "Abs"
    graph.flush()
    absolute = node.sent["out"]
    assert isinstance(absolute, Signal)
    np.testing.assert_array_equal(absolute.samples, np.abs(stereo.samples))
    node.operation = "+"
    node.operands[1].value = Signal(np.ones((2, 2)), 8000)
    graph.flush()
    total = node.sent["out"]
    assert isinstance(total, Signal)
    np.testing.assert_array_equal(total.samples, stereo.samples + 1)
    graph.disconnect(node, "out", gain, "signal")
    node.operation = "median"
    node.operands[1].value = None
    graph.flush()
    assert node.sent["out"] == 0.0
    assert errors == []

    node.operands[1].value = Signal(np.ones((2, 2)), 16000)
    graph.flush()
    assert errors == ["Operation: Signals must have the same sample rate. Resample them first."]
