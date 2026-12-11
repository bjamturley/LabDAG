import pathlib

import pytest
from PyQt6.QtCore import Qt

import labdag as ld
from labdag.graph import Graph
from labdag.plugins.default.functions import Convert
from labdag.plugins.default.functions.arrays import Get
from labdag.plugins.default.functions.text import Format, Match, ParseJSON, Split
from labdag.plugins.default.system.serial_port import Serial
from labdag.ui.window import Window


@pytest.mark.usefixtures("app")
def test_editor_finds_text_nodes_by_name():
    nodes = [Split, Format, Match, ParseJSON]
    window = Window({"functions.text": nodes})
    for cls in nodes:
        window.search.match(cls.__name__)
        assert window.search.results.count() == 1
        match = window.search.results.item(0)
        assert match is not None
        assert match.data(Qt.ItemDataRole.AccessibleDescriptionRole) == "Functions / Text"
        window.search.choose(match)
        assert type(window.scene.graph.nodes[-1]) is cls
    window.close()


def test_serial_fields_reach_numeric_nodes():
    errors = []
    graph = Graph(failed=errors.append)
    serial, split, get, convert = graph.add(Serial), graph.add(Split), graph.add(Get), graph.add(Convert)
    graph.connect(serial, "out", split, "text")
    graph.connect(split, "out", get, "array")
    graph.connect(get, "out", convert, "value")
    get.index = 1
    graph.play()
    for line, pressure in [("23.5,1013,0", 1013), ("24.0,1012,1", 1012)]:
        serial.receive((line + "\r\n").encode())
        graph.flush()
        assert split.sent["out"] == line.split(",")
        assert convert.sent["out"] == pressure
    graph.pause()
    assert not errors


def test_split_preserves_empty_fields_and_can_split_on_whitespace():
    graph = Graph()
    split = graph.add(Split)
    graph.play()
    split.separator = "||"
    split.text = "007||||0||"
    graph.flush()
    assert split.sent["out"] == ["007", "", "0", ""]
    split.separator = ""
    split.text = "  007\t 0\n"
    graph.flush()
    assert split.sent["out"] == ["007", "0"]


def test_format_uses_stack_order_and_reports_invalid_templates():
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(Format)
    graph.push(node, "arguments")
    graph.play()
    node.template = "{1} = {0:.1f} {{C}}"
    node.arguments[0].value = 23.54
    graph.flush()
    assert not node.sent
    assert not errors
    node.arguments[1].value = "T"
    graph.flush()
    assert node.sent["out"] == "T = 23.5 {C}"
    node.template = "{2}"
    graph.flush()
    assert len(errors) == 1
    assert errors[0].node is node
    graph.move(node, "arguments", 1, 0)
    node.template = "{}={}"
    graph.flush()
    assert node.sent["out"] == "T=23.54"


def test_match_updates_captures_and_flag_after_a_miss():
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(Match)
    graph.play()
    node.text = "sample T=23.5 C"
    node.pattern = "("
    graph.flush()
    assert len(errors) == 1
    assert errors[0].node is node
    node.pattern = r"(T)=(\d+\.\d+)"
    graph.flush()
    assert node.sent == {"out": "T=23.5", "groups": ["T", "23.5"], "matched": True}
    node.text = "offline"
    graph.flush()
    assert node.sent == {"out": "", "groups": [], "matched": False}


def test_parse_json_reports_invalid_text_and_sends_native_values():
    errors = []
    graph = Graph(failed=errors.append)
    node = graph.add(ParseJSON)
    graph.play()
    graph.flush()
    assert not node.sent
    assert not errors
    node.text = "{"
    graph.flush()
    assert len(errors) == 1
    assert errors[0].node is node
    assert "line 1 column" in errors[0]
    for text, expected, wire_type in [
        ('{"readings":[23.5,null]}', {"readings": [23.5, None]}, ld.Record),
        ("[0,1]", [0, 1], ld.List),
        ("23.5", 23.5, ld.Number),
        ('"007"', "007", ld.Text),
        ("false", False, ld.Bool),
        ("null", None, ld.Any),
    ]:
        node.text = text
        graph.flush()
        assert node.sent["out"] == expected
        assert node.sent_types["out"] == wire_type


def test_parse_json_reads_arrays_and_scalars_from_a_file(tmp_path: pathlib.Path):
    path = tmp_path / "values.json"
    path.write_text("[0, false]", encoding="utf-8")
    graph = Graph(failed=pytest.fail)
    node = graph.add(ParseJSON)
    node.text, node.path = '"local"', str(path)
    graph.play()
    graph.flush()
    assert node.sent["out"] == [0, False]
    assert node.sent_types["out"] == ld.List
    path.write_text("42", encoding="utf-8")
    node.reload = True
    graph.flush()
    assert node.sent["out"] == 42
    assert node.sent_types["out"] == ld.Number
    path.write_text("null", encoding="utf-8")
    node.reload = False
    node.reload = True
    graph.flush()
    assert node.sent["out"] is None
    assert node.sent_types["out"] == ld.Any
    node.path = ""
    graph.flush()
    assert node.sent["out"] == "local"
