import json
import sqlite3
from contextlib import closing
from unittest.mock import patch

import numpy as np
import pytest

import labdag as ld
from labdag.graph import Graph, value_type
from labdag.plugins.default.functions import Convert
from labdag.plugins.default.functions.arrays import Get, Iterator, Length, Mean, Slice
from labdag.plugins.default.functions.table import Column, Filter, Sort, Transpose
from labdag.plugins.default.logic import IF
from labdag.plugins.default.networking.http import HTTP
from labdag.plugins.default.objects import Array, List, Record
from labdag.plugins.default.objects import Table as TableNode
from labdag.plugins.default.outputs import SaveSQLite
from labdag.plugins.default.system import Moment
from labdag.plugins.default.values import Number, Path
from labdag.tables import Table, TableType


@pytest.mark.parametrize("step", [False, True])
def test_nested_iterators_follow_python_table_and_dict_order(step):
    class CellSink(ld.Node):
        name = ld.In(ld.Text)
        value = ld.In(ld.Any)

        def update(self, ports):
            if ports:
                assert ports == {"name", "value"}
                received.append((self.name, self.value))

    graph = Graph(failed=pytest.fail)
    rows, cells, sink = (graph.add(kind) for kind in (Iterator, Iterator, CellSink))
    graph.connect(rows, "out", cells, "items")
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
    rows.items = table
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

    def changed(node, port):
        if node is cells and port == "value":
            values.append(node.sent[port])

    graph = Graph(changed=changed, failed=pytest.fail)
    rows, cells = graph.add(Iterator), graph.add(Iterator)
    graph.connect(rows, "out", cells, "items")
    rows.loop = True
    rows.items = table
    graph.play()
    expected = [value for row in table for value in row.values()] * 2
    for _ in range(50):
        graph.flush(through_current=True)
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
        cells.items = row
        graph.flush()
        assert cells.hidden_ports() == {"out"}
        for key in [*row, *row]:
            cells.trigger = True
            cells.trigger = False
            graph.flush()
            assert cells.sent == {"key": key, "value": row[key]}
    cells.items = [42]
    graph.flush()
    assert cells.hidden_ports() == {"key", "value"}


def test_saving_inputs_that_receive_table_rows_and_json_records():
    graph = Graph(failed=pytest.fail)
    row, compare = graph.add(Get), graph.add(IF)
    graph.connect(row, "out", compare, "a")
    compare.test = "="
    row.array = Table({"trial": [7]})
    graph.play()
    graph.flush()
    assert isinstance(compare.a["trial"], np.integer)
    saved = json.loads(json.dumps(graph.dump()))
    assert "a" not in saved["nodes"][1]["values"] and saved["links"] == [[0, "out", 1, "a"]]
    graph.disconnect(row, "out", compare, "a")
    graph.flush()
    assert "a" not in json.loads(json.dumps(graph.dump()))["nodes"][1]["values"]

    graph.connect(row, "out", compare, "a")
    row.array = [{"trial": [7, None]}]
    graph.flush()
    saved = json.loads(json.dumps(graph.dump([compare])))
    (copy,) = Graph().load(saved, [IF])
    assert copy.a == {"trial": [7, None]} and copy.test == "="


@pytest.mark.parametrize("value", [{}, {"subject": "M-104", "trials": [1, None, {"ok": True}]}])
def test_local_record_survives_save_and_load(value):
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
    row.array = Table({"trial": [7, 8], "side": ["left", "right"]})
    graph.play()
    graph.flush()
    assert row.sent_types["out"] == ld.Record and value_type({}) == ld.Record
    assert row.hidden_ports() == {"field"} and get.hidden_ports() == {"index"}
    assert get.inputs["field"].choices == ("trial", "side")
    assert get.field == "trial" and get.sent["out"] == 7

    get.field = "side"
    row.index = 1
    graph.flush()
    assert get.sent["out"] == "right"
    saved = json.loads(json.dumps(graph.dump()))
    assert saved["nodes"][1]["values"]["field"] == "side"
    assert Graph().load(saved, [Get])[1].field == "side"

    row.array, row.index = [{"trial": 9}], 0
    graph.flush()
    assert errors == ["Get: Unknown field 'side'."] and get.sent["out"] == "right"


def test_record_outputs_link_to_get_and_iterator_and_refuse_a_sequence_input():
    graph = Graph(failed=pytest.fail)
    request, get, step, length = (graph.add(cls) for cls in (HTTP, Get, Iterator, Length))
    graph.connect(request, "response_headers", get, "array")
    graph.connect(request, "response_headers", step, "items")
    assert graph.resolve(get, "array") == graph.resolve(step, "items") == ld.Record
    with pytest.raises(ValueError, match="Record -> Array or List or Table input mismatch"):
        graph.connect(request, "response_headers", length, "array")


def test_convert_restores_a_registered_target():
    with patch.dict(ld.CONVERTIBLE):
        distance = ld.DataType("Centimeters", convert=lambda meters: meters * 100)
        graph = Graph(failed=pytest.fail)
        number, convert = graph.add(Number), graph.add(Convert)
        graph.connect(number, "out", convert, "value")
        number.value, convert.to = 2, distance.name
        graph.play()
        graph.flush()
        assert convert.sent["out"] == 200

        restored = Graph(failed=pytest.fail)
        _, copy = restored.load(graph.dump(), [Number, Convert])
        restored.play()
        restored.flush()
        assert copy.to == distance.name and copy.sent["out"] == 200


def test_table_connects_to_lists_of_records_and_rejects_array_wires():
    graph = Graph(failed=pytest.fail)
    array, records, table = (graph.add(cls) for cls in (Array, List, TableNode))
    with pytest.raises(ValueError, match="Array -> Table or List or Path input mismatch"):
        graph.connect(array, "out", table, "value")
    graph.connect(records, "out", table, "value")
    records.value = [{"trial": 1}, {"trial": 2}]
    graph.play()
    graph.flush()
    assert list(table.sent["out"]) == records.value


def test_record_opens_and_reloads_a_json_object(tmp_path):
    errors = []
    graph = Graph(failed=errors.append)
    load = graph.add(Record)
    graph.play()
    graph.flush()
    assert not errors and not load.sent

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
def test_record_requires_a_json_object(tmp_path, content):
    path = tmp_path / "value.json"
    path.write_text(content, encoding="utf-8")
    graph = Graph(failed=pytest.fail)
    record = graph.add(Record)
    with pytest.raises(ValueError, match="JSON object"):
        graph.set_file(record, "value", str(path))
    assert not record.files


def test_record_restores_its_file_after_a_value_wire_disconnects(tmp_path):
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
    assert not record.hidden_ports()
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
def test_table_reads_csv_headers_and_fields(tmp_path, content, columns, rows):
    path = tmp_path / "sample.csv"
    path.write_bytes(content.encode("utf-8-sig"))
    graph = Graph()
    load = graph.add(TableNode)
    graph.set_file(load, "value", str(path))
    graph.play()
    graph.flush()
    table = load.sent["out"]
    assert set(load.outputs) == {"out"} and load.outputs["out"].type == TableType
    assert list(table.columns) == columns
    assert [list(row.values()) for row in table] == rows


def test_sqlite_round_trip_appends_by_column_name(tmp_path):
    path = tmp_path / "trial #1.sqlite"
    errors = []
    graph = Graph(failed=errors.append)
    save = graph.add(SaveSQLite)
    graph.push(save, "columns")
    number, note = save.columns
    save.path, save.table = str(path), 'trial "A"'
    number.label, note.label = "select", 'field "note"'
    graph.play()
    graph.flush()
    assert not path.exists()

    number.value = np.int32(42)
    graph.flush()
    graph.move(save, "columns", 1, 0)
    note.value = "mouse's trial"
    graph.flush()
    load = graph.add(TableNode)
    graph.set_file(load, "value", str(path))
    graph.flush()
    table = load.sent["out"]
    assert list(table.columns) == ["select", 'field "note"']
    assert list(table["select"]) == [42, 42]
    assert list(table['field "note"']) == [None, "mouse's trial"]
    note.value = np.array([3, 4])
    graph.flush()
    graph.set_file(load, "value", str(path))
    graph.flush()
    assert load.sent["out"][-1] == {"select": 42, 'field "note"': "[3, 4]"}
    assert len(load.sent["out"]) == 3 and not errors
    note.value = Moment(2026, 1, 2, 3, 4, 5)
    graph.flush()
    graph.set_file(load, "value", str(path))
    graph.flush()
    assert load.sent["out"][-1]['field "note"'] == "2026-01-02T03:04:05"


def test_table_reads_sqlite_tables_and_views_without_creating_missing_files(tmp_path):
    path = tmp_path / "source.sqlite"
    errors = []
    graph = Graph(failed=errors.append)
    load = graph.add(TableNode)
    with pytest.raises(ValueError, match="Cannot open"):
        graph.set_file(load, "value", str(path))
    assert not path.exists() and not load.files
    graph.play()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE data (payload BLOB)")
        db.execute("CREATE TABLE samples (value REAL)")
        db.execute("CREATE VIEW sample_count AS SELECT count(*) AS n FROM samples")
        db.execute("INSERT INTO data VALUES (?)", (b"\x00\xff",))
    graph.set_file(load, "value", str(path))
    graph.flush()
    assert set(load.outputs) == {"out"} and load.outputs["out"].type == TableType
    assert load.inputs["table"].choices == ("data", "sample_count", "samples")
    assert load.table == "data" and load.sent["out"][0] == {"payload": b"\x00\xff"}
    load.table = "sample_count"
    graph.flush()
    assert list(load.sent["out"]) == [{"n": 0}]
    load.table = "samples"
    graph.flush()
    assert list(load.sent["out"].columns) == ["value"] and len(load.sent["out"]) == 0
    restored = Graph()
    (copy,) = restored.load(json.loads(json.dumps(graph.dump())), [TableNode])
    restored.play()
    restored.flush()
    assert copy.table == "samples" and list(copy.sent["out"].columns) == ["value"]
    load.table = "missing"
    graph.flush()
    assert "expects one of" in errors[-1] and load.table == "samples"


@pytest.mark.parametrize("wired", [False, True])
def test_table_can_select_a_valid_relation_after_a_view_fails(tmp_path, wired):
    path = tmp_path / "trials.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE VIEW a_broken AS SELECT * FROM missing")
        db.execute("CREATE TABLE trials (id INTEGER)")
        db.execute("INSERT INTO trials VALUES (7)")
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(TableNode)
    if wired:
        source = graph.add(Path)
        source.value = str(path)
        graph.connect(source, "out", node, "value")
    else:
        graph.set_file(node, "value", str(path))
    graph.play()
    graph.flush()
    assert len(errors) == 1 and "a_broken" in errors[0] and "missing" in errors[0]
    assert node.sent["out"] is None
    assert node.inputs["table"].choices == ("a_broken", "trials")
    assert "table" not in node.hidden_ports()
    node.table = "trials"
    graph.flush()
    assert list(node.sent["out"]) == [{"id": 7}]
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO trials VALUES (8)")
    node.reload = True
    graph.flush()
    assert list(node.sent["out"]) == [{"id": 7}, {"id": 8}]


def test_save_sqlite_rolls_back_a_failed_row_and_recovers(tmp_path):
    path = tmp_path / "record.sqlite"
    errors = []
    graph = Graph(failed=errors.append)
    save = graph.add(SaveSQLite)
    save.path = str(path)
    column = save.columns[0]
    column.label = "signal"
    column.value = object()
    graph.play()
    graph.flush()
    assert errors[-1].startswith("SaveSQLite:")
    with closing(sqlite3.connect(path)) as db:
        assert not db.execute("SELECT name FROM sqlite_schema").fetchall()
    column.value = 5
    graph.flush()
    graph.push(save, "columns")
    save.columns[1].label = "Signal"
    save.columns[1].value = 9
    graph.flush()
    assert "distinct label" in errors[-1]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT * FROM data").fetchall() == [(5,)]


def test_table_columns_rows_and_slices():
    times = np.arange(4, dtype=np.float32)
    table = Table({"time": times, "trial": ["a", "b", "c", "d"]})
    assert value_type(table) == TableType and type(table.columns) is dict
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
    assert list(transpose.sent["out"].columns) == ["Row 1", "Row 2"]
    assert list(transpose.sent["out"]) == [
        {"Row 1": 3, "Row 2": 5},
        {"Row 1": 7, "Row 2": 11},
    ]
    source.value = [{"Start time": 1, "end": 4}]
    graph.flush()
    assert list(transpose.sent["out"]["Row 1"]) == [1, 4]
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
    assert transpose.sent["out"]["Row 1"].tolist() == [2**53 + 1, 0.5, "007", [1, 2], time]
    transpose.table = Table({"x": [], "y": []})
    graph.flush()
    assert list(transpose.sent["out"]) == [{}, {}]
    transpose.table = Table({}, row_count=3)
    graph.flush()
    assert list(transpose.sent["out"].columns) == ["Row 1", "Row 2", "Row 3"]
    assert len(transpose.sent["out"]) == 0


def test_sort_and_filter_whole_rows_follow_table_updates():
    graph = Graph(failed=pytest.fail)
    source, sort, keep = (graph.add(cls) for cls in (TableNode, Sort, Filter))
    graph.connect(source, "out", sort, "table")
    graph.connect(sort, "out", keep, "table")
    source.value = Table({"sample": ["a", "b", "c", "d", "e"], "score": [2, None, 3, 2, 1]})
    sort.column = keep.column = "score"
    keep.test, keep.value = "≥", 2
    graph.play()
    graph.flush()
    assert sort.inputs["column"].choices == ("sample", "score")
    assert list(sort.sent["out"]["sample"]) == ["e", "a", "d", "c", "b"]
    assert list(keep.sent["out"]["sample"]) == ["a", "d", "c"]
    sort.descending = True
    graph.flush()
    assert list(sort.sent["out"]["sample"]) == ["c", "a", "d", "e", "b"]
    assert list(keep.sent["out"]["sample"]) == ["c", "a", "d"]
    keep.value = 99
    graph.flush()
    assert list(keep.sent["out"].columns) == ["sample", "score"] and len(keep.sent["out"]) == 0
    source.value = Table({"sample": ["f", "g"], "score": np.array([100, 1], dtype=np.int16)})
    graph.flush()
    assert list(keep.sent["out"]) == [{"sample": "f", "score": 100}]
    assert keep.sent["out"]["score"].dtype == np.int16
    graph.disconnect(source, "out", sort, "table")
    graph.flush()
    assert sort.sent["out"] is keep.sent["out"] is None


def test_sort_and_filter_within_a_column():
    graph = Graph(failed=pytest.fail)
    sort, keep = graph.add(Sort), graph.add(Filter)
    table = Table({"id": ["003", "001", "002"], "count": [2**53 + 1, 9, 5]})
    for node in (sort, keep):
        node.scope, node.table = "Column", table
    keep.column, keep.test, keep.value = "count", ">", 6
    graph.play()
    graph.flush()
    assert sort.column == "id" and sort.hidden_ports() == {"row"}
    assert list(sort.sent["out"]["id"]) == ["001", "002", "003"]
    assert sort.sent["out"]["count"] is table["count"]
    assert keep.sent["out"]["count"].tolist() == [2**53 + 1, 9, None]
    assert keep.sent["out"]["id"] is table["id"]
    assert table["count"].tolist() == [2**53 + 1, 9, 5]
    keep.test, keep.column, keep.value = "=", "id", "002"
    graph.flush()
    assert keep.sent["out"]["id"].tolist() == [None, None, "002"]


def test_sort_and_filter_within_a_row_preserve_other_cells():
    graph = Graph(failed=pytest.fail)
    sort, keep = graph.add(Sort), graph.add(Filter)
    table = Table({"a": [2**53 + 1, 7], "b": [0.5, 2.5], "c": [4, 6]})
    for node in (sort, keep):
        node.table, node.scope, node.row = table, "Row", 2
    keep.test, keep.value = "≥", 6
    graph.play()
    graph.flush()
    assert keep.hidden_ports() == {"column"}
    assert list(sort.sent["out"]) == [table[0], {"a": 2.5, "b": 6, "c": 7}]
    kept = keep.sent["out"]
    assert kept[0] == table[0] and kept[1]["a"] == 7 and kept[1]["c"] == 6
    np.testing.assert_array_equal(kept["b"], [0.5, np.nan])
    assert table[1] == {"a": 7, "b": 2.5, "c": 6}
    keep.row = 1
    graph.flush()
    kept = keep.sent["out"]
    assert kept[1] == table[1] and kept[0]["a"] == 2**53 + 1 and kept[0]["c"] is None
    assert np.isnan(kept[0]["b"])


@pytest.mark.parametrize("kind", [Sort, Filter])
def test_table_scopes_handle_empty_tables_and_report_invalid_selectors(kind):
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(kind)
    node.table, node.scope = Table({"reading": []}), "Row"
    graph.play()
    graph.flush()
    assert list(node.sent["out"].columns) == ["reading"] and len(node.sent["out"]) == 0
    node.table = Table({"reading": [1, 2]})
    for row in (0, 3, 1.5):
        node.row = row
        graph.flush()
        assert errors[-1].endswith("Choose a whole row number from 1 to 2.")
    node.scope, node.table = "Table", Table({"sample": [2]})
    graph.flush()
    assert errors[-1].endswith("Unknown column 'reading'.")
    node.column = "sample"
    node.table = Table({}, row_count=3)
    graph.flush()
    assert list(node.sent["out"]) == [{}, {}, {}]


def test_csv_columns_and_reload(tmp_path):
    path = tmp_path / "trials.TSV"
    path.write_text("latency\tid\tlatency\tlatency 2\n.25\t007\t1\t3\n.75\t008\t\t4\n")
    graph = Graph(failed=pytest.fail)
    table = graph.add(TableNode)
    graph.set_file(table, "value", str(path))
    graph.play()
    graph.flush()
    result = table.sent["out"]
    assert table.hidden_ports() == {"clear", "columns", "table"}
    assert list(result.columns) == ["latency", "id", "latency 3", "latency 2"]
    assert np.isnan(result["latency 3"][1])
    np.testing.assert_array_equal(result["latency"], [0.25, 0.75])
    assert result["id"].tolist() == ["007", "008"]
    path.write_text("latency\tid\n1.25\t009\n")
    graph.set_file(table, "value", str(path))
    graph.flush()
    assert list(table.sent["out"]) == [{"latency": 1.25, "id": "009"}]
    assert len(result) == 2


def test_csv_rejects_a_ragged_row_and_recovers_on_reload(tmp_path):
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
    assert load.sent["out"][0] == {"trial": 9007199254740993, "id": "007"}


def test_json_records_and_table_row_operations(tmp_path):
    path = tmp_path / "tracks.json"
    path.write_text('{"tracks":[{"id":4,"xy":[2,3]},{"id":7,"score":0.5,"xy":[4,5]}]}')
    graph = Graph(failed=pytest.fail)
    record, tracks, table, length, get, sliced, step = (
        graph.add(cls) for cls in (Record, Get, TableNode, Length, Get, Slice, Iterator)
    )
    graph.connect(record, "out", tracks, "array")
    graph.connect(tracks, "out", table, "value")
    for node in (length, get, sliced):
        graph.connect(table, "out", node, "array")
    graph.connect(table, "out", step, "items")
    step.step, get.index, sliced.first = True, -1, 1
    graph.set_file(record, "value", str(path))
    graph.play()
    graph.flush()
    result = table.sent["out"]
    assert result["xy"].shape == (2,) and result["xy"][0] == [2, 3]
    assert np.isnan(result["score"][0]) and length.sent["out"] == 2
    assert get.sent["out"] == {"id": 7, "xy": [4, 5], "score": 0.5}
    assert sliced.sent_types["out"] == TableType and list(sliced.sent["out"]) == [result[1]]
    for expected in (4, 7):
        step.trigger = True
        step.trigger = False
        graph.flush()
        assert step.sent["out"]["id"] == expected


def test_table_restores_file_then_local_rows_when_sources_clear(tmp_path):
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
    assert list(table.sent["out"]) == [{"p": 12}]
    graph.connect(other, "out", table, "value")
    graph.flush()
    assert table.sent["out"] is other.sent["out"]
    graph.disconnect(other, "out", table, "value")
    graph.flush()
    assert list(table.sent["out"]) == [{"p": 12}]

    result = table.sent["out"]
    table.columns[0].value = 7
    table.clear = True
    graph.flush()
    assert table.sent["out"] is result
    graph.set_file(table, "value", "")
    graph.flush()
    assert list(table.sent["out"]) == [{"p": 3}]
    assert table.hidden_ports() == {"table", "reload"}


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
    assert list(table.sent["out"]["p"]) == [3, 7]
    graph.connect(other, "out", table, "value")
    graph.flush()
    table.columns[0].value = 500
    table.clear = True
    graph.flush()
    assert table.sent["out"] is other.sent["out"]
    graph.disconnect(other, "out", table, "value")
    graph.flush()
    assert list(table.sent["out"]["p"]) == [3, 7]


def test_column_sends_the_cells_of_the_chosen_column_as_an_array():
    graph = Graph()
    column, mean = graph.add(Column), graph.add(Mean)
    graph.connect(column, "out", mean, "array")
    graph.play()
    column.table = Table({"dose": [1.0, 3.0], "mouse": ["a", "b"]})
    graph.flush()
    assert column.inputs["column"].choices == ("dose", "mouse") and column.column == "dose"
    assert mean.sent["out"] == 2.0
    column.column = "mouse"
    graph.flush()
    assert column.sent["out"].tolist() == ["a", "b"]
    column.table = Table({"weight": [3.0]})
    graph.flush()
    assert "Unknown column 'mouse'" in graph.failing[column, "update"]
    column.table = None
    graph.flush()
    assert column.sent["out"] is None and column.inputs["column"].choices == ("",)
