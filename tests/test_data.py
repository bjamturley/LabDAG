from __future__ import annotations

import collections.abc
import csv
import json
import pathlib
import sqlite3
import threading
import time
from contextlib import closing
from unittest.mock import Mock, patch

import numpy as np
import pytest
from openpyxl import load_workbook

import labdag as ld
import labdag.table_export as export
from labdag import tables
from labdag.geometry import Point
from labdag.graph import Graph
from labdag.node import Node
from labdag.plugins.default.functions import Convert, Counter, Python
from labdag.plugins.default.functions.arrays import Get, Iterator, Length, Mean, Slice
from labdag.plugins.default.functions.geometry import Center
from labdag.plugins.default.functions.table import Column, Filter, SortTable, Transpose
from labdag.plugins.default.logic import IF
from labdag.plugins.default.networking.http import HTTP
from labdag.plugins.default.objects import Array, List, Record
from labdag.plugins.default.objects import Table as TableNode
from labdag.plugins.default.outputs import SaveTable
from labdag.plugins.default.values import Number, Path
from labdag.table_export import TableExport
from labdag.tables import LogColumn, Table, TableType, build_column
from labdag.types import DataType, find_value_type


def sent_table(node: Node) -> Table:
    """Returns the table that the node last sent."""
    table = node.sent["out"]
    assert isinstance(table, Table)
    return table


def settle(graph: Graph):
    """Runs the graph until the worker threads handed over their results."""
    deadline = time.monotonic() + 30
    graph.flush()
    while any(node.background_jobs for node in graph.nodes):
        assert time.monotonic() < deadline, "Timed out waiting for a worker thread"
        time.sleep(0.002)
        graph.flush()


@pytest.mark.parametrize("step", [False, True])
def test_nested_iterators_follow_python_table_and_dict_order(*, step: bool):
    class CellSink(ld.Node):
        name = ld.In(ld.Text)
        value = ld.In(ld.Any)

        def update(self, ports: set[str]):
            if ports:
                assert ports == {"name", "value"}
                received.append((self.name, self.value))

    graph = Graph(failed=pytest.fail)
    rows, cells, sink = graph.add(Iterator), graph.add(Iterator), graph.add(CellSink)
    graph.connect(rows, "out", cells, "sequence")
    graph.connect(cells, "key", sink, "name")
    graph.connect(cells, "value", sink, "value")
    table = Table(
        {
            "Survey item": ["Work variety", "New interests"],
            "Domain": ["M", "M"],
            "Overall": [43, 67],
        }
    )
    rows.step = cells.step = step
    rows.sequence = table
    received = []
    graph.play()
    graph.flush()
    if step:
        assert received == []
        for row in table:
            rows.trigger = True
            rows.trigger = False
            graph.flush()
            assert rows.sent["out"] == row
            for key in row:
                cells.trigger = True
                cells.trigger = False
                graph.flush()
                assert received[-1] == (key, row[key])
    assert received == [pair for row in table for pair in row.items()]
    assert cells.sent_types == {"key": ld.Text, "value": ld.Number}


def test_loop_waits_for_the_last_rows_cells_across_flushes():
    table = Table({f"col {i}": [i, i + 10] for i in range(6)})
    values = []

    def changed(node: Node, port: str):
        if node is cells and port == "value":
            values.append(node.sent[port])

    graph = Graph(changed=changed, failed=pytest.fail)
    rows, cells = graph.add(Iterator), graph.add(Iterator)
    graph.connect(rows, "out", cells, "sequence")
    rows.loop = True
    rows.sequence = table
    graph.play()
    expected = [value for row in table for value in row.values()] * 2
    for _ in range(50):
        graph.flush(should_limit_to_pending=True)
        if len(values) >= len(expected):
            break
    graph.pause()
    assert values[: len(expected)] == expected


def test_dict_iteration_restarts_on_new_input_and_wraps_in_key_order():
    graph = Graph(failed=pytest.fail)
    cells = graph.add(Iterator)
    cells.step = cells.loop = True
    graph.play()
    for row in ({"b": 2, "a": 1}, {}, {"c": 3}):
        cells.sequence = row
        graph.flush()
        assert cells.find_hidden_ports() == {"out"}
        for key in [*row, *row]:
            cells.trigger = True
            cells.trigger = False
            graph.flush()
            assert cells.sent == {"key": key, "value": row[key]}
    cells.sequence = [42]
    graph.flush()
    assert cells.find_hidden_ports() == {"key", "value"}


def test_dump_saves_json_records_and_rejects_table_rows(tmp_path: pathlib.Path):
    graph = Graph(failed=pytest.fail)
    row, compare = graph.add(Get), graph.add(IF)
    graph.connect(row, "out", compare, "first")
    compare.test = "="
    path = tmp_path / "trials.csv"
    path.write_text("trial\n7\n", encoding="utf-8")
    graph.set_file(row, "array", str(path))
    graph.play()
    graph.flush()
    row_value = compare.first
    assert isinstance(row_value, dict)
    assert isinstance(row_value["trial"], np.integer)
    saved = json.loads(json.dumps(graph.dump()))
    assert "first" not in saved["nodes"][1]["values"]
    assert saved["wires"] == [[0, "out", 1, "first"]]
    graph.disconnect(row, "out", compare, "first")
    graph.flush()
    with pytest.raises(ValueError, match=r"Cannot save labdag\.if\.first: .*not JSON serializable"):
        graph.dump()

    graph.connect(row, "out", compare, "first")
    row.array = [{"trial": [7, None]}]
    graph.flush()
    saved = json.loads(json.dumps(graph.dump([compare])))
    (copy,) = Graph().load(saved, [IF])
    assert isinstance(copy, IF)
    assert copy.first == {"trial": [7, None]}
    assert copy.test == "="


def test_union_storage_preserves_text_and_the_codec_of_an_accepted_type():
    graph = Graph()
    compare, center, iterator = graph.add(IF), graph.add(Center), graph.add(Iterator)
    compare.first = "007"
    center.shape = Point(3, 4)
    iterator.sequence = {"type": "Point", "value": {"x": 2, "y": 5}}
    graph.flush()
    saved = json.loads(json.dumps(graph.dump()))
    compare, center, iterator = Graph().load(saved, (IF, Center, Iterator))
    assert isinstance(compare, IF)
    assert isinstance(center, Center)
    assert isinstance(iterator, Iterator)
    assert compare.first == "007"
    assert center.shape == Point(3, 4)
    assert iterator.sequence == {"type": "Point", "value": {"x": 2, "y": 5}}


def test_union_reports_the_input_with_an_unserializable_record():
    graph = Graph()
    iterator = graph.add(Iterator)
    iterator.sequence = {"samples": np.array([1, 2])}
    graph.flush()
    with pytest.raises(ValueError, match=r"Cannot save labdag\.iterator\.sequence: .*ndarray"):
        graph.dump()


@pytest.mark.parametrize("wire_type", [ld.List, ld.Any])
def test_local_list_round_trips_and_reports_an_unserializable_element(wire_type: DataType):
    class Samples(ld.Node):
        KIND = "test.samples"
        readings = ld.In(wire_type)

    graph = Graph()
    node = graph.add(Samples)
    node.readings = [1, {"trial": 2}]
    graph.flush()
    (restored,) = Graph().load(json.loads(json.dumps(graph.dump())), [Samples])
    assert isinstance(restored, Samples)
    assert restored.readings == [1, {"trial": 2}]

    node.readings = [np.array([3])]
    graph.flush()
    with pytest.raises(ValueError, match=r"Cannot save test\.samples\.readings: .*ndarray"):
        graph.dump()


@pytest.mark.usefixtures("isolated_types")
def test_union_preserves_an_untagged_record_and_a_text_subclass():
    class Packet(dict):
        pass

    class Label(str):
        __slots__ = ()

    packet = ld.register_type(ld.DataType("Packet"))
    label = ld.register_type(ld.DataType("Label", parse=Label))
    ld.register_python_type(Packet, packet)
    ld.register_python_type(Label, label)
    union = packet | label | Point.wire_type
    encode, decode = union.encode, union.decode
    assert encode is not None
    assert decode is not None
    for value in (Packet(type="Point", value={"x": 2, "y": 5}), Packet(type=None, value="007")):
        restored = decode(json.loads(json.dumps(encode(value))))
        assert restored == value
    restored = decode(json.loads(json.dumps(encode(Label("007")))))
    assert isinstance(restored, Label)
    assert restored == "007"


@pytest.mark.usefixtures("isolated_types")
def test_union_preview_follows_the_accepted_value_type():
    point_preview, path_preview, text_preview = Mock(), Mock(), Mock()
    ld.ui.register_preview(Point.wire_type, point_preview)
    assert ld.ui.find_preview(Center.shape.type, Point(1, 3)) is point_preview
    assert ld.ui.find_preview(Center.shape.type, "not geometry") is None
    ld.ui.register_preview(ld.Path, path_preview)
    ld.ui.register_preview(ld.Text, text_preview)
    union = ld.Path | ld.Text
    encode, decode = union.encode, union.decode
    assert encode is not None
    assert decode is not None
    assert decode(encode("007")) == "007"
    assert ld.ui.find_preview(union, "007") is text_preview


def test_equivalent_union_ports_accept_each_other():
    class Source(ld.Node):
        out = ld.Out(ld.Text | ld.Number)

    class Sink(ld.Node):
        value = ld.In(ld.Number | ld.Text)

    graph = Graph()
    source, sink = graph.add(Source), graph.add(Sink)
    graph.connect(source, "out", sink, "value")
    graph.play()
    for value in ("007", 8):
        source.out = value
        graph.flush()
        assert sink.value == value


@pytest.mark.parametrize("value", [{}, {"subject": "M-104", "trials": [1, None, {"ok": True}]}])
def test_local_record_survives_save_and_load(value: dict):
    graph = Graph(failed=pytest.fail)
    record = graph.add(Record)
    record.value = value
    graph.play()
    graph.flush()
    saved = json.loads(json.dumps(graph.dump()))
    assert saved["nodes"][0]["values"]["value"] == value
    restored = Graph(failed=pytest.fail)
    (copy,) = restored.load(saved, [Record])
    restored.play()
    restored.flush()
    assert copy.sent["out"] == value


def test_get_reads_a_record_field_by_name_and_offers_its_names():
    errors = []
    graph = Graph(failed=errors.append)
    row, get = graph.add(Get), graph.add(Get)
    graph.connect(row, "out", get, "array")
    trials = [{"trial": 7, "side": "left"}, {"trial": 8, "side": "right"}]
    row.array = Table.from_records(trials)
    graph.play()
    graph.flush()
    assert row.sent_types["out"] == ld.Record
    assert find_value_type({}) == ld.Record
    assert row.find_hidden_ports() == {"field"}
    assert get.find_hidden_ports() == {"index"}
    assert get.inputs["field"].choices == ("trial", "side")
    assert get.field == "trial"
    assert get.sent["out"] == 7

    get.field = "side"
    row.index = 1
    graph.flush()
    assert get.sent["out"] == "right"
    with pytest.raises(ValueError, match=r"Cannot save labdag\.get\.array: .*Table"):
        graph.dump()
    row.array = trials
    graph.flush()
    saved = json.loads(json.dumps(graph.dump()))
    assert saved["nodes"][1]["values"]["field"] == "side"
    restored = Graph()
    _, restored_get = restored.load(saved, [Get])
    assert isinstance(restored_get, Get)
    restored.play()
    restored.flush()
    assert restored_get.field == "side"
    assert restored_get.out == "right"

    row.array, row.index = [{"trial": 9}], 0
    graph.flush()
    # The one-row array arrives first, while the index still points at a second row.
    assert errors == ["Get: Choose a whole index from -1 to 0.", "Get: Unknown field 'side'."]
    assert get.sent["out"] == "right"


def test_record_outputs_wire_to_get_and_iterator_and_refuse_a_sequence_input():
    graph = Graph(failed=pytest.fail)
    request, get, step, length = graph.add(HTTP), graph.add(Get), graph.add(Iterator), graph.add(Length)
    graph.connect(request, "response_headers", get, "array")
    graph.connect(request, "response_headers", step, "sequence")
    assert graph.resolve(get, "array") == graph.resolve(step, "sequence") == ld.Record
    with pytest.raises(ValueError, match="Record -> Array or List or Table input mismatch"):
        graph.connect(request, "response_headers", length, "array")


@pytest.mark.usefixtures("isolated_types")
def test_convert_restores_a_registered_target():
    distance = ld.register_type(ld.DataType("Centimeters"))
    ld.register_converter(distance, lambda meters: meters * 100, sources=(ld.Number,))
    graph = Graph(failed=pytest.fail)
    number, convert = graph.add(Number), graph.add(Convert)
    graph.connect(number, "out", convert, "value")
    number.value, convert.to = 2, distance.name
    graph.play()
    graph.flush()
    assert convert.sent["out"] == 200

    restored = Graph(failed=pytest.fail)
    _, copy = restored.load(graph.dump(), [Number, Convert])
    assert isinstance(copy, Convert)
    restored.play()
    restored.flush()
    assert copy.to == distance.name
    assert copy.sent["out"] == 200


def test_table_connects_to_lists_of_records_and_rejects_array_wires():
    graph = Graph(failed=pytest.fail)
    array, records, table = graph.add(Array), graph.add(List), graph.add(TableNode)
    with pytest.raises(ValueError, match="Array -> Table or List or Path input mismatch"):
        graph.connect(array, "out", table, "value")
    graph.connect(records, "out", table, "value")
    graph.send(records, "value", [{"trial": 1}, {"trial": 2}])
    graph.play()
    graph.flush()
    assert list(sent_table(table)) == records.values["value"]


def test_record_opens_and_reloads_a_json_object(tmp_path: pathlib.Path):
    errors = []
    graph = Graph(failed=errors.append)
    load = graph.add(Record)
    graph.play()
    graph.flush()
    assert not errors
    assert not load.sent

    path = tmp_path / "sample.json"
    path.write_text('{"samples": [null, true, 1.5]}', encoding="utf-8")
    graph.set_file(load, "value", str(path))
    graph.flush()
    assert load.sent["out"] == {"samples": [None, True, 1.5]}
    assert graph.resolve(load, "out") == ld.Record
    path.write_text("[", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        graph.set_file(load, "value", str(path))
    assert load.value == {"samples": [None, True, 1.5]}
    path.write_text('{"samples":[0,false]}', encoding="utf-8")
    graph.set_file(load, "value", str(path))
    graph.flush()
    assert load.sent["out"] == {"samples": [0, False]}
    saved = json.loads(json.dumps(graph.dump(folder=tmp_path)))
    assert saved["nodes"][0]["files"] == {"value": path.name}
    copy = Graph(failed=pytest.fail)
    (record,) = copy.load(saved, [Record], folder=tmp_path)
    copy.play()
    copy.flush()
    assert record.sent["out"] == load.sent["out"]


@pytest.mark.parametrize("content", ["[]", "false", "0", '"value"', "null"])
def test_record_requires_a_json_object(tmp_path: pathlib.Path, content: str):
    path = tmp_path / "value.json"
    path.write_text(content, encoding="utf-8")
    graph = Graph(failed=pytest.fail)
    record = graph.add(Record)
    with pytest.raises(ValueError, match="JSON object"):
        graph.set_file(record, "value", str(path))
    assert not record.files


def test_record_restores_its_file_after_a_value_wire_disconnects(tmp_path: pathlib.Path):
    path = tmp_path / "trial.json"
    path.write_text('{"trial":7}', encoding="utf-8")
    graph = Graph(failed=pytest.fail)
    record, other = graph.add(Record), graph.add(Record)
    graph.set_file(record, "value", str(path))
    other.value = {"trial": 9}
    graph.play()
    graph.flush()
    graph.connect(other, "out", record, "value")
    graph.flush()
    assert record.sent["out"] is other.sent["out"]
    assert record.files == {"value": str(path)}
    graph.disconnect(other, "out", record, "value")
    graph.flush()
    assert record.sent["out"] == {"trial": 7}
    assert not record.find_hidden_ports()
    graph.set_file(record, "value", "")
    graph.flush()
    assert record.sent["out"] is None


@pytest.mark.parametrize(
    ("content", "columns", "rows"),
    [
        ("", [], []),
        ("x,y\r\n", ["x", "y"], []),
        (
            'µ,µ\r\n"line 1\nline 2","a,b"\r\n007,\r\n',
            ["µ", "µ 2"],
            [["line 1\nline 2", "a,b"], ["007", ""]],
        ),
    ],
)
def test_table_reads_csv_headers_and_fields(tmp_path: pathlib.Path, content: str, columns: list, rows: list):
    path = tmp_path / "sample.csv"
    path.write_bytes(content.encode("utf-8-sig"))
    graph = Graph()
    load = graph.add(TableNode)
    graph.set_file(load, "value", str(path))
    graph.play()
    graph.flush()
    table = sent_table(load)
    assert set(load.outputs) == {"out"}
    assert load.outputs["out"].type == TableType
    assert list(table.columns) == columns
    assert [list(row.values()) for row in table] == rows


@pytest.mark.parametrize("file_format", ["CSV", "SQLite", "XLSX"])
def test_save_table_replaces_all_rows_and_columns(tmp_path: pathlib.Path, file_format: str):
    path = tmp_path / "sample"
    graph = Graph(failed=pytest.fail)
    save = graph.add(SaveTable)
    save.path = str(path)
    save.overwrite = True
    save.format = file_format
    graph.play()
    graph.flush()
    assert not path.exists()

    for columns in ({"old": [1, 2, 3]}, {'field "a"': [42], "text": ["=sample"]}, {"empty": []}):
        table = Table(columns)
        save.table = table
        settle(graph)
        expected = [tuple(columns), *(tuple(row.values()) for row in table)]
        if file_format == "CSV":
            with path.open(encoding="utf-8", newline="") as file:
                assert list(csv.reader(file)) == [list(map(str, row)) for row in expected]
        elif file_format == "SQLite":
            with closing(sqlite3.connect(path)) as db:
                cursor = db.execute("SELECT * FROM data")
                assert [field[0] for field in cursor.description] == list(columns)
                assert cursor.fetchall() == expected[1:]
        else:
            with (
                path.open("rb") as file,
                closing(load_workbook(file, read_only=True, data_only=True)) as workbook,
            ):
                assert list(workbook.active.values) == expected


@pytest.mark.parametrize("file_format", ["CSV", "SQLite", "XLSX"])
def test_save_table_resumes_and_rejects_edits_until_overwrite(tmp_path: pathlib.Path, file_format: str):
    path = tmp_path / "export"
    errors = []
    graph = Graph(failed=errors.append)
    save = graph.add(SaveTable)
    save.path, save.format = str(path), file_format
    assert save.overwrite is False
    graph.play()

    def send(values: list):
        save.table = Table({"value": values})
        settle(graph)

    send(["first"])
    graph.pause()
    graph.play()
    send(["first", "first", "third"])
    stamp = path.stat().st_mtime_ns
    send(["first", "first", "third"])
    assert path.stat().st_mtime_ns == stamp
    assert not errors

    for values in (["first", "edit", "third"], ["first"], ["edit", "first", "third", "fourth"]):
        send(values)
        assert "overwrite" in errors.pop()
        assert path.stat().st_mtime_ns == stamp
    send(["first", "first", "third", "fourth"])
    assert not errors
    graph.pause()
    graph.play()
    # The disk prefix must include the fourth row and both copies of the first.
    send(["first", "first", "third"])
    assert "Row 4" in errors.pop()
    save.overwrite = True
    settle(graph)
    graph.pause()
    graph.play()
    save.overwrite = False
    send(["first", "first", "third", "new fourth"])
    assert not errors
    graph.pause()


@pytest.mark.parametrize("file_format", ["CSV", "SQLite", "XLSX"])
def test_save_table_log_only_serializes_new_rows(tmp_path: pathlib.Path, file_format: str):
    graph = Graph(failed=pytest.fail)
    log, save = graph.add(TableNode), graph.add(SaveTable)
    save.path, save.format = str(tmp_path / "values"), file_format
    log.columns[0].label = "value"
    graph.connect(log, "out", save, "table")
    graph.play()
    serialized = []
    export_rows = export.export_rows

    def serialize(table: Table, start: int = 0) -> collections.abc.Iterator:
        for row in export_rows(table, start):
            serialized.append(row)
            yield row

    with patch.object(export, "export_rows", serialize):
        for value in range(30):
            log.columns[0].value = value
            graph.flush()
        settle(graph)
        assert len(serialized) == 30
    graph.pause()


@pytest.mark.parametrize("file_format", ["CSV", "SQLite", "XLSX"])
def test_save_table_log_takes_a_number_after_empty_cells(tmp_path: pathlib.Path, file_format: str):
    graph = Graph(failed=pytest.fail)
    log, save = graph.add(TableNode), graph.add(SaveTable)
    path = tmp_path / "values"
    save.path, save.format = str(path), file_format
    graph.push(log, "columns")
    first, second = log.columns
    first.label, second.label = "a", "b"
    graph.connect(log, "out", save, "table")
    graph.play()
    for value in (1, 2):
        first.value = value
        graph.flush()
    second.value = 0.5
    graph.flush()
    assert sent_table(log)["b"].tolist()[2] == 0.5
    assert len(sent_table(log)) == 3
    graph.pause()
    if file_format == "CSV":
        assert path.read_text(encoding="utf-8").splitlines() == ["a,b", "1,", "2,", "2,0.5"]


def has_same_cells(grown: np.ndarray, expected: np.ndarray) -> bool:
    if expected.dtype != object:
        return grown.dtype == expected.dtype and np.array_equal(grown, expected, equal_nan=True)
    return grown.dtype == object and all(
        cell is other
        or cell == other
        or (
            isinstance(cell, (float, np.floating))
            and isinstance(other, (float, np.floating))
            and np.isnan(cell)
            and np.isnan(other)
        )
        for cell, other in zip(grown, expected, strict=True)
    )


@pytest.mark.parametrize(
    "cells",
    [
        [None, None, 1, 2.5, None, 3],
        [1, 2, True, None, 4.5],
        [True, False, 3],
        [None, "a", 1, None, 2.5],
        [1.5, "text", None, 2],
        [np.float32(1), np.float32(2), 3.0, None],
        [np.float16(40000), np.float16(40000), None],
        [np.complex64(1j), None],
        [0.5, np.timedelta64(1, "D"), 3],
        [1, 2**70, 3.5, None],
        [[1, 2], None, 3],
        [1, 1j, None],
        [*range(40), None, "end"],
    ],
)
@pytest.mark.parametrize("empty_count", [0, 2])
def test_log_column_grows_into_the_column_of_its_cells(cells: list, empty_count: int):
    log, seen, snapshots = LogColumn(empty_count), [None] * empty_count, []
    for value in cells:
        log.append(value)
        seen.append(value)
        grown = log.take_snapshot()
        assert has_same_cells(grown, build_column(seen)), seen
        snapshots.append((grown, grown.copy()))
    assert all(has_same_cells(view, copy) and not view.flags.writeable for view, copy in snapshots)


def test_table_log_adds_a_row_in_place_and_keeps_its_snapshots():
    graph = Graph(failed=pytest.fail)
    log = graph.add(TableNode)
    graph.push(log, "columns")
    first, second = log.columns
    first.label, second.label = "number", "text"
    graph.play()
    graph.flush()
    with patch.object(tables, "build_column", wraps=tables.build_column) as build:
        for value in range(200):
            first.value, second.value = value, str(value)
            graph.flush()
            if value == 9:
                early = sent_table(log)
        rebuilt = [call for call in build.call_args_list if isinstance(call.args[0], list)]
    table = sent_table(log)
    assert len(rebuilt) <= 4
    assert len(table) == 400
    assert table["number"].dtype.kind == "i"
    assert table["number"][-3:].tolist() == [198, 199, 199]
    assert table["text"][-2:].tolist() == ["198", "199"]
    assert len(early) == 20
    assert early["number"].tolist()[-2:] == [9, 9]
    graph.pause()


@pytest.mark.parametrize("file_format", ["CSV", "SQLite", "XLSX"])
def test_counter_clears_tracking_table_without_losing_saved_rows(tmp_path: pathlib.Path, file_format: str):
    class Tracker(ld.Node):
        tick = ld.In(ld.Number)
        time_s = ld.Out(ld.Number)
        center = ld.Out(ld.Any)

        def update(self, ports: set[str]):
            if "tick" in ports and self.tick is not None:
                self.time_s = self.tick
                self.center = Point(self.tick, self.tick)

    graph = Graph(failed=pytest.fail)
    source, log, count, every_ten, save = (
        graph.add(Tracker),
        graph.add(TableNode),
        graph.add(Counter),
        graph.add(Python),
        graph.add(SaveTable),
    )
    path = tmp_path / "tracking"
    save.path, save.format = str(path), file_format
    graph.push(log, "columns")
    log.columns[0].label, log.columns[1].label = "Time", "XY"
    every_ten.code = "out = a % 10 == 0"
    graph.connect(source, "time_s", log, "columns.0.value")
    graph.connect(source, "center", log, "columns.1.value")
    graph.connect(source, "time_s", count, "value")
    graph.connect(count, "out", every_ten, "arguments.0.value")
    graph.connect(every_ten, "out", log, "clear")
    graph.connect(log, "out", save, "table")
    graph.play()
    for tick in range(1, 36):
        source.tick = tick
        graph.flush()
        assert len(sent_table(log)) <= 10
        if tick == 24:
            graph.pause()
            graph.play()
    graph.pause()
    if file_format == "CSV":
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            assert next(reader) == ["Time", "XY"]
            saved = [(int(seconds), xy) for seconds, xy in reader]
    elif file_format == "SQLite":
        with closing(sqlite3.connect(path)) as db:
            saved = db.execute("SELECT Time, XY FROM data").fetchall()
    else:
        with path.open("rb") as stream, closing(load_workbook(stream, read_only=True)) as book:
            values = iter(book.active.values)
            assert next(values) == ("Time", "XY")
            saved = list(values)
    assert saved == [(i, f"{i}, {i}") for i in range(1, 36)]


def test_clear_between_samples_appends_duplicate_rows_without_reading_history(tmp_path: pathlib.Path):
    graph = Graph(failed=pytest.fail)
    log, save = graph.add(TableNode), graph.add(SaveTable)
    path = tmp_path / "samples.csv"
    save.path = str(path)
    log.columns[0].label = "sample"
    graph.connect(log, "out", save, "table")
    graph.play()
    log.columns[0].value = 42
    settle(graph)
    with patch("labdag.table_export.check_prefix", side_effect=AssertionError("read old rows")):
        for _ in range(3):
            log.clear = True
            log.clear = False
            settle(graph)
            assert len(sent_table(log)) == 0
            log.columns[0].value = 42
            settle(graph)
    graph.pause()
    assert path.read_text().splitlines() == ["sample", "42", "42", "42", "42"]


def test_save_table_writes_on_a_worker_thread_and_skips_snapshots_that_wait(tmp_path: pathlib.Path):
    graph = Graph(failed=pytest.fail)
    log, save = graph.add(TableNode), graph.add(SaveTable)
    path = tmp_path / "rows.csv"
    save.path = str(path)
    log.columns[0].label = "row"
    graph.connect(log, "out", save, "table")
    graph.play()
    settle(graph)
    started, release, threads, saved = threading.Event(), threading.Event(), [], []
    write = save.export.save

    def held(table: Table, path: str, file_format: str, *, should_overwrite: bool):
        threads.append(threading.get_ident())
        started.set()
        assert release.wait(5)
        write(table, path, file_format, should_overwrite=should_overwrite)
        saved.append(len(table))

    def log_rows(*values: object):
        for value in values:
            log.columns[0].value = value
            graph.flush()

    with patch.object(save.export, "save", held):
        log_rows(0)
        assert started.wait(5)
        log_rows(1, 2, 3)
        log.clear = True
        log.clear = False
        graph.flush()
        log_rows(4, 5)
        release.set()
        settle(graph)
    # The first row, the rest of its batch, and the batch after the clear.
    assert saved == [1, 4, 2]
    assert threading.get_ident() not in threads
    assert path.read_text().splitlines() == ["row", "0", "1", "2", "3", "4", "5"]
    graph.pause()


@pytest.mark.parametrize("file_format", ["CSV", "SQLite", "XLSX"])
def test_save_table_pause_writes_the_rows_that_wait(tmp_path: pathlib.Path, file_format: str):
    graph = Graph(failed=pytest.fail)
    log, save = graph.add(TableNode), graph.add(SaveTable)
    path = tmp_path / "rows"
    save.path, save.format = str(path), file_format
    log.columns[0].label = "row"
    graph.connect(log, "out", save, "table")
    write = save.export.save

    def slow(table: Table, path: str, file_format: str, *, should_overwrite: bool):
        time.sleep(0.02)
        write(table, path, file_format, should_overwrite=should_overwrite)

    with patch.object(save.export, "save", slow):
        for start in (0, 5):
            graph.play()
            for value in range(start, start + 5):
                log.columns[0].value = value
                graph.flush()
            graph.pause()
    if file_format == "CSV":
        rows = [int(row) for row in path.read_text().splitlines()[1:]]
    elif file_format == "SQLite":
        with closing(sqlite3.connect(path)) as db:
            rows = [row for (row,) in db.execute("SELECT row FROM data")]
    else:
        with path.open("rb") as stream, closing(load_workbook(stream, read_only=True)) as book:
            rows = [row for (row,) in list(book.active.values)[1:]]
    assert rows == list(range(10))


def test_save_table_checks_edits_to_mutable_cells(tmp_path: pathlib.Path):
    errors = []
    graph = Graph(failed=errors.append)
    save = graph.add(SaveTable)
    path = tmp_path / "data.csv"
    save.path = str(path)
    values = [1, 2]
    table = Table({"samples": [values]})
    save.table = table
    graph.play()
    settle(graph)
    original = path.read_bytes()
    values[0] = 3
    save.table = table
    settle(graph)
    assert "Row 1" in errors.pop()
    assert path.read_bytes() == original


@pytest.mark.parametrize("file_format", ["CSV", "SQLite", "XLSX"])
def test_save_table_detects_another_writer_and_recovers(tmp_path: pathlib.Path, file_format: str):
    errors = []
    graph = Graph(failed=errors.append)
    first, second = graph.add(SaveTable), graph.add(SaveTable)
    for node in (first, second):
        node.path, node.format = str(tmp_path / "export"), file_format
    graph.play()
    first.table = Table({"x": [1]})
    settle(graph)
    second.overwrite = True
    second.table = Table({"x": [999]})
    settle(graph)
    first.table = Table({"x": [1, 2]})
    settle(graph)
    assert "Row 1" in errors.pop()
    first.table = Table({"x": [999, 2]})
    settle(graph)
    assert not errors
    graph.pause()


@pytest.mark.parametrize("file_format", ["CSV", "SQLite", "XLSX"])
def test_failed_append_leaves_no_partial_rows(tmp_path: pathlib.Path, file_format: str):
    errors = []
    graph = Graph(failed=errors.append)
    save = graph.add(SaveTable)
    save.path, save.format = str(tmp_path / "rows"), file_format
    graph.play()
    save.table = Table({"x": ["one"]})
    settle(graph)
    save.table = Table({"x": ["one", "partial", {"bad": object()}]})
    settle(graph)
    assert "JSON serializable" in errors.pop()
    save.table = Table({"x": ["one", "retry"]})
    settle(graph)
    assert not errors
    graph.pause()


def test_csv_log_appends_after_numeric_column_promotion(tmp_path: pathlib.Path):
    graph = Graph()
    log, save = graph.add(TableNode), graph.add(SaveTable)
    path = tmp_path / "samples.csv"
    save.path = str(path)
    graph.connect(log, "out", save, "table")
    log.columns[0].label = "sample"
    graph.play()
    try:
        for sample in (1, 2.5, 3 + 4j):
            log.columns[0].value = sample
            settle(graph)
    finally:
        graph.pause()
    assert path.read_text().splitlines() == ["sample", "1", "2.5", "(3+4j)"]


@pytest.mark.parametrize(
    ("stored", "current"),
    [("001", "1"), ("1", "1.0"), ("9007199254740993", 9007199254740992.0), ("missing", 1.0)],
)
def test_csv_append_rejects_changed_text_and_numbers(tmp_path: pathlib.Path, stored: str, current: float | str):
    path = tmp_path / "samples.csv"
    original = f"sample\n{stored}\n"
    path.write_text(original)
    with pytest.raises(ValueError, match="Row 1 differs"):
        TableExport().save(Table({"sample": [current, current]}), path, "CSV", should_overwrite=False)
    assert path.read_text() == original


def test_save_table_appends_after_csv_without_a_final_newline(tmp_path: pathlib.Path):
    path = tmp_path / "values.csv"
    path.write_bytes(b'value\n"a\nb"')
    graph = Graph(failed=pytest.fail)
    save = graph.add(SaveTable)
    save.path = str(path)
    save.table = Table({"value": ["a\nb", "two"]})
    graph.play()
    settle(graph)
    assert path.read_bytes() == b'value\n"a\nb"\r\ntwo\r\n'


def test_table_reads_sqlite_tables_and_views_without_creating_missing_files(tmp_path: pathlib.Path):
    path = tmp_path / "source.sqlite"
    errors = []
    graph = Graph(failed=errors.append)
    load = graph.add(TableNode)
    with pytest.raises(ValueError, match="Cannot open"):
        graph.set_file(load, "value", str(path))
    assert not path.exists()
    assert not load.files
    graph.play()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE data (payload BLOB)")
        db.execute("CREATE TABLE samples (value REAL)")
        db.execute("CREATE VIEW sample_count AS SELECT count(*) AS n FROM samples")
        db.execute("INSERT INTO data VALUES (?)", (b"\x00\xff",))
    graph.set_file(load, "value", str(path))
    graph.flush()
    assert set(load.outputs) == {"out"}
    assert load.outputs["out"].type == TableType
    assert load.inputs["table"].choices == ("data", "sample_count", "samples")
    assert load.table == "data"
    assert sent_table(load)[0] == {"payload": b"\x00\xff"}
    load.table = "sample_count"
    graph.flush()
    assert list(sent_table(load)) == [{"n": 0}]
    load.table = "samples"
    graph.flush()
    assert list(sent_table(load).columns) == ["value"]
    assert len(sent_table(load)) == 0
    restored = Graph()
    (copy,) = restored.load(json.loads(json.dumps(graph.dump())), [TableNode])
    assert isinstance(copy, TableNode)
    restored.play()
    restored.flush()
    assert copy.table == "samples"
    assert list(sent_table(copy).columns) == ["value"]
    load.table = "missing"
    graph.flush()
    assert "expects one of" in errors[-1]
    assert load.table == "samples"


@pytest.mark.parametrize("is_wired", [False, True])
def test_table_can_select_a_valid_relation_after_a_view_fails(*, tmp_path: pathlib.Path, is_wired: bool):
    path = tmp_path / "trials.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE VIEW a_broken AS SELECT * FROM missing")
        db.execute("CREATE TABLE trials (id INTEGER)")
        db.execute("INSERT INTO trials VALUES (7)")
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(TableNode)
    if is_wired:
        source = graph.add(Path)
        source.value = str(path)
        graph.connect(source, "out", node, "value")
    else:
        graph.set_file(node, "value", str(path))
    graph.play()
    graph.flush()
    assert len(errors) == 1
    assert "a_broken" in errors[0]
    assert "missing" in errors[0]
    assert node.sent["out"] is None
    assert node.inputs["table"].choices == ("a_broken", "trials")
    assert "table" not in node.find_hidden_ports()
    node.table = "trials"
    graph.flush()
    assert list(sent_table(node)) == [{"id": 7}]
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO trials VALUES (8)")
    node.reload = True
    graph.flush()
    assert list(sent_table(node)) == [{"id": 7}, {"id": 8}]


def test_save_table_rolls_back_a_failed_sqlite_replacement(tmp_path: pathlib.Path):
    path = tmp_path / "record.sqlite"
    errors = []
    graph = Graph(failed=errors.append)
    save = graph.add(SaveTable)
    save.path = str(path)
    save.format = "SQLite"
    save.overwrite = True
    save.table = Table({"original": [5]})
    graph.play()
    settle(graph)
    save.table = Table({"replacement": [1, object()]})
    settle(graph)
    assert len(errors) == 1
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT original FROM data").fetchall() == [(5,)]


def test_table_indexes_by_column_row_and_slice():
    times = np.arange(4, dtype=np.float32)
    table = Table({"time": times, "trial": ["a", "b", "c", "d"]})
    assert find_value_type(table) == TableType
    assert type(table.columns) is dict
    assert table.columns["time"] is table["time"] is times
    assert table[np.int64(-1)] == {"time": 3.0, "trial": "d"}
    assert list(table[3:0:-2]) == [table[3], table[1]]
    assert table[1:1]["time"].dtype == times.dtype
    with pytest.raises(ValueError, match="same length"):
        Table({"x": [1], "y": []})
    with pytest.raises(IndexError):
        _ = Table({})[0]
    with pytest.raises(KeyError):
        _ = table["absent"]
    assert list(Table.from_records([{}, {}])[:1]) == [{}]


def test_transpose_follows_table_updates():
    graph = Graph(failed=pytest.fail)
    source, transpose = graph.add(TableNode), graph.add(Transpose)
    graph.connect(source, "out", transpose, "table")
    source.value = [{"Start time": 3, "end": 7}, {"Start time": 5, "end": 11}]
    graph.play()
    graph.flush()
    assert list(sent_table(transpose).columns) == ["Row 1", "Row 2"]
    assert list(sent_table(transpose)) == [
        {"Row 1": 3, "Row 2": 5},
        {"Row 1": 7, "Row 2": 11},
    ]
    source.value = [{"Start time": 1, "end": 4}]
    graph.flush()
    assert list(sent_table(transpose)["Row 1"]) == [1, 4]
    graph.disconnect(source, "out", transpose, "table")
    graph.flush()
    assert transpose.sent["out"] is None


def test_transpose_preserves_mixed_cells_and_empty_dimensions():
    graph = Graph(failed=pytest.fail)
    transpose = graph.add(Transpose)
    time = np.datetime64("2026-12-03", "ns")
    transpose.table = Table(
        {
            "id": [2**53 + 1],
            "value": [0.5],
            "tag": ["007"],
            "xy": [[1, 2]],
            "time": np.array([time]),
        }
    )
    graph.play()
    graph.flush()
    assert sent_table(transpose)["Row 1"].tolist() == [2**53 + 1, 0.5, "007", [1, 2], time]
    transpose.table = Table({"x": [], "y": []})
    graph.flush()
    assert list(sent_table(transpose)) == [{}, {}]
    transpose.table = Table({}, row_count=3)
    graph.flush()
    assert list(sent_table(transpose).columns) == ["Row 1", "Row 2", "Row 3"]
    assert len(sent_table(transpose)) == 0


def test_sort_and_filter_whole_rows_follow_table_updates():
    graph = Graph(failed=pytest.fail)
    source, sort, keep = graph.add(TableNode), graph.add(SortTable), graph.add(Filter)
    graph.connect(source, "out", sort, "table")
    graph.connect(sort, "out", keep, "table")
    source.value = Table({"sample": ["a", "b", "c", "d", "e"], "score": [2, None, 3, 2, 1]})
    sort.column = keep.column = "score"
    keep.test, keep.value = "≥", 2
    graph.play()
    graph.flush()
    assert sort.inputs["column"].choices == ("sample", "score")
    assert list(sent_table(sort)["sample"]) == ["e", "a", "d", "c", "b"]
    assert list(sent_table(keep)["sample"]) == ["a", "d", "c"]
    sort.descending = True
    graph.flush()
    assert list(sent_table(sort)["sample"]) == ["c", "a", "d", "e", "b"]
    assert list(sent_table(keep)["sample"]) == ["c", "a", "d"]
    keep.value = 99
    graph.flush()
    assert list(sent_table(keep).columns) == ["sample", "score"]
    assert len(sent_table(keep)) == 0
    source.value = Table({"sample": ["f", "g"], "score": np.array([100, 1], dtype=np.int16)})
    graph.flush()
    assert list(sent_table(keep)) == [{"sample": "f", "score": 100}]
    assert sent_table(keep)["score"].dtype == np.int16
    graph.disconnect(source, "out", sort, "table")
    graph.flush()
    assert sort.sent["out"] is keep.sent["out"] is None


def test_sort_and_filter_change_cells_within_a_column():
    graph = Graph(failed=pytest.fail)
    sort, keep = graph.add(SortTable), graph.add(Filter)
    table = Table({"id": ["003", "001", "002"], "count": [2**53 + 1, 9, 5]})
    for node in (sort, keep):
        node.scope, node.table = "Column", table
    keep.column, keep.test, keep.value = "count", ">", 6
    graph.play()
    graph.flush()
    assert sort.column == "id"
    assert sort.find_hidden_ports() == {"row"}
    assert list(sent_table(sort)["id"]) == ["001", "002", "003"]
    assert sent_table(sort)["count"] is table["count"]
    assert sent_table(keep)["count"].tolist() == [2**53 + 1, 9, None]
    assert sent_table(keep)["id"] is table["id"]
    assert table["count"].tolist() == [2**53 + 1, 9, 5]
    keep.test, keep.column, keep.value = "=", "id", "002"
    graph.flush()
    assert sent_table(keep)["id"].tolist() == [None, None, "002"]


def test_sort_and_filter_within_a_row_preserve_other_cells():
    graph = Graph(failed=pytest.fail)
    sort, keep = graph.add(SortTable), graph.add(Filter)
    table = Table({"a": [2**53 + 1, 7], "b": [0.5, 2.5], "c": [4, 6]})
    for node in (sort, keep):
        node.table, node.scope, node.row = table, "Row", 2
    keep.test, keep.value = "≥", 6
    graph.play()
    graph.flush()
    assert keep.find_hidden_ports() == {"column"}
    assert list(sent_table(sort)) == [table[0], {"a": 2.5, "b": 6, "c": 7}]
    kept = sent_table(keep)
    assert kept[0] == table[0]
    assert kept[1]["a"] == 7
    assert kept[1]["c"] == 6
    np.testing.assert_array_equal(kept["b"], [0.5, np.nan])
    assert table[1] == {"a": 7, "b": 2.5, "c": 6}
    keep.row = 1
    graph.flush()
    kept = sent_table(keep)
    assert kept[1] == table[1]
    assert kept[0]["a"] == 2**53 + 1
    assert kept[0]["c"] is None
    assert np.isnan(kept[0]["b"])


@pytest.mark.parametrize("kind", [SortTable, Filter])
def test_table_scopes_handle_empty_tables_and_report_invalid_selectors(kind: type[SortTable | Filter]):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(kind)
    node.table, node.scope = Table({"reading": []}), "Row"
    graph.play()
    graph.flush()
    assert list(sent_table(node).columns) == ["reading"]
    assert len(sent_table(node)) == 0
    node.table = Table({"reading": [1, 2]})
    for row in (None, 0, 3, 1.5):
        node.row = row
        graph.flush()
        assert errors[-1].endswith("Choose a whole row number from 1 to 2.")
    node.scope, node.table = "Table", Table({"sample": [2]})
    graph.flush()
    assert errors[-1].endswith("Unknown column 'reading'.")
    node.column = "sample"
    node.table = Table({}, row_count=3)
    graph.flush()
    assert list(sent_table(node)) == [{}, {}, {}]


def test_table_parses_tsv_columns_and_reloads_the_file(tmp_path: pathlib.Path):
    path = tmp_path / "trials.TSV"
    path.write_text("latency\tid\tlatency\tlatency 2\n.25\t007\t1\t3\n.75\t008\t\t4\n")
    graph = Graph(failed=pytest.fail)
    load = graph.add(TableNode)
    graph.set_file(load, "value", str(path))
    graph.play()
    graph.flush()
    table = sent_table(load)
    assert load.find_hidden_ports() == {"clear", "columns", "table"}
    assert list(table.columns) == ["latency", "id", "latency 3", "latency 2"]
    assert np.isnan(table["latency 3"][1])
    np.testing.assert_array_equal(table["latency"], [0.25, 0.75])
    assert table["id"].tolist() == ["007", "008"]
    path.write_text("latency\tid\n1.25\t009\n")
    graph.set_file(load, "value", str(path))
    graph.flush()
    assert list(sent_table(load)) == [{"latency": 1.25, "id": "009"}]
    assert len(table) == 2


def test_csv_rejects_a_ragged_row_and_recovers_on_reload(tmp_path: pathlib.Path):
    path = tmp_path / "trials.csv"
    path.write_text("trial,id\n1,007\n2\n", encoding="utf-8")
    graph = Graph(failed=pytest.fail)
    load = graph.add(TableNode)
    with pytest.raises(ValueError, match="Expected 2 fields in row 3, found 1"):
        graph.set_file(load, "value", str(path))
    assert not load.files
    graph.play()
    path.write_text("trial,id\n9007199254740993,007\n", encoding="utf-8")
    graph.set_file(load, "value", str(path))
    graph.flush()
    assert sent_table(load)[0] == {"trial": 9007199254740993, "id": "007"}


def test_row_operations_read_a_table_of_json_records(tmp_path: pathlib.Path):
    path = tmp_path / "tracks.json"
    path.write_text('{"tracks":[{"id":4,"xy":[2,3]},{"id":7,"score":0.5,"xy":[4,5]}]}')
    graph = Graph(failed=pytest.fail)
    record, tracks, table, length, get, sliced, step = (
        graph.add(Record),
        graph.add(Get),
        graph.add(TableNode),
        graph.add(Length),
        graph.add(Get),
        graph.add(Slice),
        graph.add(Iterator),
    )
    graph.connect(record, "out", tracks, "array")
    graph.connect(tracks, "out", table, "value")
    for node in (length, get, sliced):
        graph.connect(table, "out", node, "array")
    graph.connect(table, "out", step, "sequence")
    step.step, get.index, sliced.first = True, -1, 1
    graph.set_file(record, "value", str(path))
    graph.play()
    graph.flush()
    records = sent_table(table)
    assert records["xy"].shape == (2,)
    assert records["xy"][0] == [2, 3]
    assert np.isnan(records["score"][0])
    assert length.sent["out"] == 2
    assert get.sent["out"] == {"id": 7, "xy": [4, 5], "score": 0.5}
    assert sliced.sent_types["out"] == TableType
    assert list(sent_table(sliced)) == [records[1]]
    for expected in (4, 7):
        step.trigger = True
        step.trigger = False
        graph.flush()
        row = step.sent["out"]
        assert isinstance(row, dict)
        assert row["id"] == expected


def test_table_restores_file_then_local_rows_when_sources_clear(tmp_path: pathlib.Path):
    path = tmp_path / "rows.csv"
    path.write_text("p\n12\n", encoding="utf-8")
    graph = Graph(failed=pytest.fail)
    table, other = graph.add(TableNode), graph.add(TableNode)
    table.columns[0].label = "p"
    table.columns[0].value = 3
    other.value = [{"p": 100}]
    graph.play()
    graph.flush()

    graph.set_file(table, "value", str(path))
    graph.flush()
    assert list(sent_table(table)) == [{"p": 12}]
    graph.connect(other, "out", table, "value")
    graph.flush()
    assert table.sent["out"] is other.sent["out"]
    graph.disconnect(other, "out", table, "value")
    graph.flush()
    assert list(sent_table(table)) == [{"p": 12}]

    previous = table.sent["out"]
    table.columns[0].value = 7
    table.clear = True
    graph.flush()
    assert table.sent["out"] is previous
    graph.set_file(table, "value", "")
    graph.flush()
    assert list(sent_table(table)) == [{"p": 3}]
    assert table.find_hidden_ports() == {"table", "reload"}


def test_table_disconnect_restores_local_log():
    graph = Graph(failed=pytest.fail)
    table, other = graph.add(TableNode), graph.add(TableNode)
    table.columns[0].label = "p"
    table.columns[0].value = 3
    other.value = [{"p": 100}]
    graph.play()
    graph.flush()
    table.columns[0].value = 7
    graph.flush()
    assert list(sent_table(table)["p"]) == [3, 7]
    graph.connect(other, "out", table, "value")
    graph.flush()
    table.columns[0].value = 500
    table.clear = True
    graph.flush()
    assert table.sent["out"] is other.sent["out"]
    graph.disconnect(other, "out", table, "value")
    graph.flush()
    assert list(sent_table(table)["p"]) == [3, 7]


def test_table_names_an_unlabeled_column_by_its_wire_type():
    class Mixed(ld.Node):
        out = ld.Out(ld.Any)

    graph = Graph(failed=pytest.fail)
    source, table = graph.add(Mixed), graph.add(TableNode)
    graph.connect(source, "out", table, "columns.0.value")
    graph.play()
    graph.flush()
    for value in (1.0, "two"):
        source.out = value
        graph.flush()
        assert list(sent_table(table).columns) == ["Any"]
    assert list(sent_table(table)["Any"])[-2:] == [1.0, "two"]


def test_column_sends_the_cells_of_the_chosen_column_as_an_array():
    errors = []
    graph = Graph(failed=errors.append)
    column, mean = graph.add(Column), graph.add(Mean)
    graph.connect(column, "out", mean, "array")
    graph.play()
    column.table = Table({"dose": [1.0, 3.0], "mouse": ["a", "b"]})
    graph.flush()
    assert column.inputs["column"].choices == ("dose", "mouse")
    assert column.column == "dose"
    assert mean.sent["out"] == 2.0
    column.column = "mouse"
    graph.flush()
    cells = column.sent["out"]
    assert isinstance(cells, np.ndarray)
    assert cells.tolist() == ["a", "b"]
    assert errors == [graph.copy_failures()[mean, "update"]]
    column.table = Table({"weight": [3.0]})
    graph.flush()
    assert graph.copy_failures()[column, "update"] == "Column: Unknown column 'mouse'."
    column.table = None
    graph.flush()
    assert column.sent["out"] is None
    assert column.inputs["column"].choices == ("",)
    column.table = Table({"mouse": [4.0, 6.0]})
    graph.flush()
    assert mean.sent.get("out") == 5.0
    assert [error.node for error in errors] == [mean, column]
    assert not graph.copy_failures()
