from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest
import soundfile as sf
from PyQt6.QtCore import QEvent, QPointF, QSizeF, Qt
from PyQt6.QtGui import QColor, QContextMenuEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QColorDialog,
    QFileDialog,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QToolButton,
)

import labdag as ld
from labdag.loader import load
from labdag.node import Node
from labdag.plugins.default.functions import Convert
from labdag.plugins.default.functions.arrays import Length
from labdag.plugins.default.functions.signals import Gain
from labdag.plugins.default.objects import Array
from labdag.signals import Signal
from labdag.ui import chips as library
from labdag.ui.chips import Chip, Element
from labdag.ui.items import NodeItem
from labdag.ui.scene import LEAD, Scene
from labdag.ui.view import SWATCH
from labdag.ui.window import SETTLE, Window


class Feed(ld.Node):
    KIND = "test.feed"
    value = ld.In(ld.Number)
    out = ld.Out(ld.Number, like="value")

    def update(self, _ports: set[str]):
        self.out = self.value


class Sum(ld.Node):
    KIND = "test.sum"
    a = ld.In(ld.Number, is_required=True)
    b = ld.In(ld.Number, is_required=True)
    out = ld.Out(ld.Number)

    def update(self, _ports: set[str]):
        self.out = self.a + self.b


PLUGINS = {"values": [Feed, Sum]}


def build_adder(scene: Scene) -> tuple[Feed, Feed, Sum, Feed, Chip]:
    """Builds two feeds, a sum of the first feed, and a feed of the sum.

    Puts the first feed and the sum in a chip, and returns the nodes and the chip.
    """
    for cls, place in ((Feed, (0, 0)), (Feed, (0, 200)), (Sum, (300, 100)), (Feed, (600, 100))):
        scene.add(cls, QPointF(*place))
    first, second, total, last = scene.graph.nodes
    assert isinstance(first, Feed)
    assert isinstance(second, Feed)
    assert isinstance(total, Sum)
    assert isinstance(last, Feed)
    scene.graph.connect(first, "out", total, "a")
    scene.graph.connect(total, "out", last, "value")
    scene.sync_canvas()
    for node in (first, total):
        scene.node_items[node].setSelected(True)
    scene.chip_selection()
    chip = find_selected_element(scene)
    assert isinstance(chip, Chip)
    return first, second, total, last, chip


def find_selected_element(scene: Scene) -> Element:
    """Returns the node or the chip of the first selected item."""
    item = scene.selectedItems()[0]
    assert isinstance(item, NodeItem)
    return item.node


def list_chips(scene: Scene) -> list[Chip]:
    return [element for element in scene.styles if isinstance(element, Chip)]


@pytest.mark.usefixtures("app")
def test_create_chip_shows_for_selected_nodes_that_wires_join():
    window = Window(PLUGINS)
    window.show()
    scene, creator = window.scene, window.view.create_button
    for cls, place in ((Feed, (0, 0)), (Feed, (0, 200)), (Sum, (300, 100))):
        scene.add(cls, QPointF(*place))
    first, second, total = scene.graph.nodes
    scene.graph.connect(first, "out", total, "a")
    scene.node_items[first].setSelected(True)
    assert not creator.isVisible()
    scene.node_items[second].setSelected(True)
    assert not creator.isVisible()
    scene.node_items[total].setSelected(True)
    assert not creator.isVisible()
    scene.node_items[second].setSelected(False)
    assert creator.isVisible()
    creator.click()
    assert isinstance(find_selected_element(scene), Chip)
    assert not creator.isVisible()
    window.close()


@pytest.mark.usefixtures("app")
def test_chip_shows_the_ports_without_a_wire_and_those_wired_outside():
    scene = Scene(PLUGINS)
    first, second, total, last, chip = build_adder(scene)
    item = scene.node_items[chip]
    assert list(item.ports) == [(first, "value"), (total, "b"), (total, "out")]
    assert [label.text() for label in item.panel_widget.findChildren(QLabel)] == [
        "Feed",
        "Sum b",
        "Sum",
    ]
    assert [element for element, item in scene.node_items.items() if item.isVisible()] == [
        second,
        last,
        chip,
    ]
    assert list(scene.wire_items) == [(total, "out", last, "value")]
    assert scene.wire_items[total, "out", last, "value"].source is item.ports[total, "out"]
    scene.wire(scene.node_items[second].ports[second, "out"], item.ports[total, "b"])
    scene.sync_canvas()
    assert scene.graph.wires[-1] == (second, "out", total, "b")
    assert not item.fields[total, "b"][0].isEnabled()
    assert len(scene.wire_items) == 2
    scene.graph.connect(first, "out", total, "b")
    scene.sync_canvas()
    assert list(scene.node_items[chip].ports) == [(first, "value"), (total, "out")]
    assert list(scene.wire_items) == [(total, "out", last, "value")]


def test_right_click_locks_ports_and_keeps_values_and_external_wires(app: QApplication):
    window = Window(PLUGINS)
    window.show()
    scene, view = window.scene, window.view
    first, _, total, last, chip = build_adder(scene)
    scene.enter(chip)

    def right_click(name: str):
        handle = scene.node_items[total].ports[total, name]
        point = view.mapFromScene(handle.scenePos())
        event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, view.viewport_widget.mapToGlobal(point))
        app.sendEvent(view.viewport_widget, event)

    scene.graph.play()
    total.b = 89
    scene.graph.flush()
    right_click("b")
    right_click("out")
    assert total.locked == {"b", "out"}
    assert last.value == 89
    assert scene.list_exposed_ports(chip) == [(first, "value"), (total, "out")]

    restored = Scene.load(PLUGINS, scene.dump())
    copied = restored.graph.nodes[2]
    assert isinstance(copied, Sum)
    assert copied.locked == {"b", "out"}
    assert copied.b == 89
    assert (copied, "b") not in restored.list_exposed_ports(list_chips(restored)[0])

    scene.graph.disconnect(total, "out", last, "value")
    assert (total, "out") not in scene.list_exposed_ports(chip)
    right_click("b")
    assert (total, "b") in scene.list_exposed_ports(chip)
    scene.undo()
    assert (total, "b") not in scene.list_exposed_ports(chip)
    window.close()


@pytest.mark.usefixtures("app")
def test_chip_orders_exposed_rows_left_to_right_then_top_to_bottom():
    scene = Scene(PLUGINS)
    for cls, place in ((Sum, (400, 300)), (Sum, (400, 0)), (Feed, (0, 150))):
        scene.add(cls, QPointF(*place))
    lower, upper, left = scene.graph.nodes
    for target in (lower, upper):
        scene.graph.connect(left, "out", target, "a")
    chip = scene.create_chip([lower, upper, left], None)
    assert list(scene.node_items[chip].ports) == [
        (left, "value"),
        (upper, "b"),
        (lower, "b"),
        (upper, "out"),
        (lower, "out"),
    ]


@pytest.mark.usefixtures("app")
def test_value_set_on_a_chip_reaches_the_node_inside():
    scene = Scene(PLUGINS)
    first, _, total, last, chip = build_adder(scene)
    scene.graph.play()
    field = scene.node_items[chip].fields[first, "value"][0]
    assert isinstance(field, QLineEdit)
    field.setText("4")
    field.setModified(True)
    field.editingFinished.emit()
    scene.graph.flush()
    scene.refresh()
    assert first.value == 4.0
    assert last.value == 4.0
    shown = scene.node_items[chip].fields[total, "out"][0]
    assert isinstance(shown, QLineEdit)
    assert shown.text() == "4"
    inside = scene.node_items[first].fields[first, "value"][0]
    assert isinstance(inside, QLineEdit)
    assert inside.text() == "4"
    scene.graph.pause()


@pytest.mark.parametrize("has_remembered_file", [False, True])
@pytest.mark.usefixtures("app")
def test_chip_can_disconnect_an_array_source_from_a_signal_transform(
    *, tmp_path: pathlib.Path, has_remembered_file: bool
):
    scene = Scene(
        {
            "objects": [Array],
            "functions": [Convert],
            "functions.arrays": [Length],
            "functions.signals": [Gain],
        }
    )
    for x, cls in enumerate((Array, Gain, Convert, Length)):
        scene.add(cls, QPointF(300 * x, 0))
    source, gain, convert, length = scene.graph.nodes
    assert isinstance(gain, Gain)
    assert isinstance(convert, Convert)
    assert isinstance(length, Length)
    graph = scene.graph
    graph.connect(gain, "out", convert, "value")
    convert.to = "Array"
    graph.connect(convert, "out", length, "array")
    scene.sync_canvas()
    for node in (gain, convert, length):
        scene.node_items[node].setSelected(True)
    scene.chip_selection()
    chip = find_selected_element(scene)
    if has_remembered_file:
        path = tmp_path / "source.wav"
        sf.write(path, np.array([0.25, 0.5, 0.75]), 8000)
        scene.select_file(gain, "signal", str(path))
    output = scene.find_handle(source, "out")
    assert output is not None
    scene.wire(output, scene.find_handle(gain, "signal"))
    graph.play()
    graph.send(source, "append", 0.25)
    graph.flush()
    assert length.sent["out"] == 1
    graph.disconnect(source, "out", gain, "signal")
    graph.flush()
    scene.sync_canvas()
    assert graph.wires == [(gain, "out", convert, "value"), (convert, "out", length, "array")]
    signal = scene.find_handle(gain, "signal")
    assert signal is not None
    assert signal.parentItem() is scene.node_items[chip]
    assert graph.resolve(gain, "out").name == "Signal"
    if has_remembered_file:
        assert length.sent["out"] == 3
        sent = gain.sent["out"]
        assert isinstance(sent, Signal)
        assert sent.sample_rate == 8000
    else:
        assert gain.signal is None
    graph.pause()


def test_enter_shows_the_inside_of_a_chip_and_escape_leads_back(app: QApplication):
    window = Window(PLUGINS)
    window.show()
    scene, view = window.scene, window.view
    first, _, total, _, chip = build_adder(scene)
    assert view.save_button.isVisible()
    assert not view.pill.isVisible()
    scene.clearSelection()
    assert not view.save_button.isVisible()
    opener = scene.node_items[chip].opener
    assert opener is not None
    opener.click()
    QTest.qWait(20)
    assert scene.level is chip
    assert view.save_button.isVisible()
    assert [element for element, item in scene.node_items.items() if item.isVisible()] == [
        first,
        total,
    ]
    assert list(scene.wire_items) == [(first, "out", total, "a")]
    assert [wire_item.source.name for wire_item in scene.leads] == ["out"]
    assert view.pill.isVisible()
    assert view.pill.text() == "Chip"
    scene.add(Feed, QPointF(0, 300))
    assert scene.chips[scene.graph.nodes[-1]] is chip
    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert scene.level is None
    assert not view.pill.isVisible()
    scene.enter(chip)
    QTest.mouseClick(view.pill, Qt.MouseButton.LeftButton)
    QTest.qWait(app.doubleClickInterval() + 40)
    assert scene.level is None
    assert (scene.graph.nodes[-1], "value") in scene.node_items[chip].ports
    window.close()


@pytest.mark.usefixtures("app")
def test_chip_and_inner_node_flip_independently():
    scene = Scene(PLUGINS)
    first, second, total, _, chip = build_adder(scene)
    scene.graph.connect(second, "out", total, "b")
    scene.sync_canvas()
    shell = scene.node_items[chip]
    shell.flipper.click()
    assert shell.ports[total, "out"].x() == 0
    assert shell.ports[first, "value"].x() == shell.proxy.rect().width()

    scene.enter(chip)
    item = scene.node_items[total]
    assert not item.flipper.isChecked()
    item.flipper.click()
    leads = {wire_item.source.name: wire_item.path() for wire_item in scene.leads}
    inlet = item.ports[total, "b"].scenePos()
    outlet = item.ports[total, "out"].scenePos()
    assert leads["b"].pointAtPercent(0) == inlet + QPointF(LEAD, 0)
    assert leads["b"].currentPosition() == inlet
    assert leads["out"].pointAtPercent(0) == outlet
    assert leads["out"].currentPosition() == outlet - QPointF(LEAD, 0)


def test_pill_edits_only_the_current_chip_title(app: QApplication):
    window = Window(PLUGINS)
    window.show()
    scene, pill = window.scene, window.view.pill
    *_, last, inner = build_adder(scene)
    outer = scene.create_chip([inner, last], None)
    scene.styles[outer]["title"] = "Outer"
    scene.styles[inner].update(title="Inner", color="#235789")
    scene.enter(outer)
    scene.enter(inner)
    assert pill.breadcrumb.isVisible()
    assert pill.text() == "Outer / Inner"
    pill.selectAll()
    assert not pill.breadcrumb.isVisible()
    assert pill.selectedText() == "Outer / Inner"
    pill.deselect()
    assert pill.breadcrumb.isVisible()
    assert "#235789" in pill.styleSheet()

    QTest.mouseClick(pill, Qt.MouseButton.LeftButton)
    QTest.mouseDClick(pill, Qt.MouseButton.LeftButton)
    assert pill.selectedText() == "Inner"
    QTest.keyClicks(pill, "Zone")
    QTest.keyClick(pill, Qt.Key.Key_Return)
    QTest.qWait(app.doubleClickInterval() + 40)
    assert scene.level is inner
    assert pill.text() == "Outer / Zone"

    QTest.mouseDClick(pill, Qt.MouseButton.LeftButton)
    QTest.keyClicks(pill, "Discard")
    QTest.keyClick(pill, Qt.Key.Key_Escape)
    assert pill.isReadOnly()
    assert scene.read_title(inner) == "Zone"
    scene.enter(outer)
    assert scene.node_items[inner].title.text() == "Zone"
    assert scene.dump()["chips"][0]["title"] == "Zone"
    window.close()


@pytest.mark.usefixtures("app")
def test_failed_figure_blames_its_node_and_the_chip_still_opens(monkeypatch: pytest.MonkeyPatch):
    scene = Scene(PLUGINS)
    build_adder(scene)
    restored = Scene.load(PLUGINS, scene.dump())
    (chip,) = list_chips(restored)
    before = restored.dump()
    errors = []
    restored.failed.connect(errors.append)

    def fail(_node: Node):
        raise RuntimeError("figure failed")

    with monkeypatch.context() as patch:
        patch.setattr(Feed, "make_figure", fail)
        restored.enter(chip)
    assert restored.level is chip
    assert len(restored.wire_items) == 1
    assert errors == ["Feed: figure failed"]
    assert restored.dump() == before


@pytest.mark.usefixtures("app")
def test_chip_in_a_chip_returns_from_a_file_a_delete_and_a_copy():
    scene = Scene(PLUGINS)
    first, second, total, last, inner = build_adder(scene)
    for element in (inner, last):
        scene.node_items[element].setSelected(True)
    assert scene.is_selection_joined()
    scene.chip_selection()
    outer = find_selected_element(scene)
    assert isinstance(outer, Chip)
    assert scene.list_outer_chips(first) == [inner, outer]
    assert list(scene.node_items[outer].ports) == [(first, "value"), (total, "b"), (last, "out")]
    saved_graph = scene.dump()
    assert [node.get("chip") for node in saved_graph["nodes"]] == [0, None, 0, 1]
    assert [(chip["name"], chip.get("chip")) for chip in saved_graph["chips"]] == [
        (None, 1),
        (None, None),
    ]
    restored = Scene.load(PLUGINS, saved_graph)
    assert restored.dump() == saved_graph
    restored_inner, restored_outer = list_chips(restored)
    assert len(restored.node_items) == 2
    assert len(restored.node_items[restored_outer].ports) == 3
    restored.node_items[restored_outer].setSelected(True)
    restored.delete()
    restored.undo()
    assert restored.dump()["chips"] == saved_graph["chips"]
    restored.enter(restored_outer)
    assert len(restored.node_items[restored_inner].ports) == 3
    restored.enter(restored_inner)
    assert len(restored.wire_items) == 1

    scene.delete()
    assert scene.graph.nodes == [second]
    assert not list_chips(scene)
    scene.undo()
    assert scene.dump()["chips"] == saved_graph["chips"]
    assert len(scene.graph.wires) == 2
    assert scene.selectedItems() == [scene.node_items[outer]]
    scene.copy()
    scene.paste()
    assert len(scene.graph.nodes) == 7
    assert len(list_chips(scene)) == 4
    copy = find_selected_element(scene)
    assert copy is not outer
    assert len(scene.node_items[copy].ports) == 3
    scene.enter(outer)
    scene.node_items[inner].setSelected(True)
    scene.delete()
    assert scene.graph.nodes[:2] == [second, last]
    assert scene.chips[last] is outer
    scene.undo()
    assert scene.list_outer_chips(first) == [inner, outer]
    assert scene.node_items[inner].isVisible()


@pytest.mark.parametrize("has_saved_canvas", [False, True])
def test_save_shortcut_updates_the_open_chip(
    *, app: QApplication, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, has_saved_canvas: bool
):
    window = Window(PLUGINS)
    window.show()
    scene = window.scene
    first, _, _, _, chip = build_adder(scene)
    scene.save_chip(chip, "Adder")
    canvas = tmp_path / "canvas.dag"
    if has_saved_canvas:
        window.write(str(canvas))

    scene.enter(chip)
    app.processEvents()
    field = scene.node_items[first].fields[first, "value"][0]
    assert isinstance(field, QLineEdit)
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "42")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: ("", ""))
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args, **_kwargs: ("", False))
    QTest.keyClick(field, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)

    saved_graph = json.loads((library.CHIPS / "Adder.dag").read_text(encoding="utf-8"))
    assert len(saved_graph["nodes"]) == 2
    assert saved_graph["nodes"][0]["values"]["value"] == 42
    window.close()
    if has_saved_canvas:
        assert json.loads(canvas.read_text()) == scene.dump()
    else:
        assert window.file is None
        assert not canvas.exists()


@pytest.mark.usefixtures("app")
def test_save_names_the_open_chip_even_with_a_child_selected(monkeypatch: pytest.MonkeyPatch):
    window = Window(PLUGINS)
    scene = window.scene
    *_, last, child = build_adder(scene)
    parent = scene.create_chip([child, last], None)
    scene.enter(parent)
    scene.node_items[child].setSelected(True)
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args, **_kwargs: ("Outer", True))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: ("", ""))
    window.save()
    saved_graph = json.loads((library.CHIPS / "Outer.dag").read_text(encoding="utf-8"))
    assert parent.name == "Outer"
    assert child.name is None
    assert len(saved_graph["chips"]) == 1
    window.close()


@pytest.mark.usefixtures("app")
def test_open_packaged_example_saves_a_new_canvas(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    examples = tmp_path / "bundled"
    examples.mkdir()
    monkeypatch.setattr("labdag.ui.window.BUNDLED", examples)
    window = Window(PLUGINS)
    template = examples / "Example.dag"
    original = window.scene.dump()
    library.store(template, original)
    window.load(str(template))
    window.scene.add(Feed, QPointF())
    assert window.file is None
    assert not window.autosave_timer.isActive()
    copy = tmp_path / "My example.dag"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(copy), ""))
    window.save()
    assert json.loads(template.read_text()) == original
    assert json.loads(copy.read_text())["nodes"][0]["kind"] == Feed.KIND
    window.close()


@pytest.mark.usefixtures("app")
def test_chip_shelf_saves_and_loads_paths_relative_to_the_chip_file():
    class Record(ld.Node):
        KIND = "test.record"
        path = ld.In(ld.Path)

    plugins = {"test": [Record]}
    scene = Scene(plugins)
    record = scene.add(Record, QPointF())
    assert record is not None
    path = library.CHIPS / "samples.csv"
    scene.send(record, "path", str(path))
    chip = scene.create_chip([record], None)
    scene.save_chip(chip, "Reader")
    saved_graph = json.loads(library.find_chip_file("Reader").read_text())
    assert saved_graph["nodes"][0]["values"]["path"] == path.name
    reopened = Scene(plugins)
    reopened.insert_chip("Reader", QPointF())
    inserted = reopened.graph.nodes[0]
    assert isinstance(inserted, Record)
    assert inserted.path == str(path)


@pytest.mark.usefixtures("app")
def test_open_library_chip_requires_an_explicit_save(monkeypatch: pytest.MonkeyPatch):
    window = Window(PLUGINS)
    path = library.CHIPS / "Adder.dag"
    original = window.scene.dump() | {"style": {"color": "#235789"}}
    library.store(path, original)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(path), ""))
    window.open()
    window.scene.add(Feed, QPointF())
    QTest.qWait(SETTLE + 100)
    assert json.loads(path.read_text()) == original
    window.save()
    saved_graph = json.loads(path.read_text())
    assert len(saved_graph["nodes"]) == 1
    assert saved_graph["style"] == original["style"]
    window.scene.add(Feed, QPointF())
    assert window.close()
    assert json.loads(path.read_text()) == saved_graph


@pytest.mark.usefixtures("app")
def test_saving_a_nested_chip_leaves_its_library_parent_intact(tmp_path: pathlib.Path):
    window = Window(PLUGINS)
    scene = window.scene
    first, _, _, last, inner = build_adder(scene)
    scene.save_chip(inner, "Inner")
    outer = scene.create_chip([inner, last], None)
    scene.save_chip(outer, "Outer")
    canvas = tmp_path / "canvas.dag"
    window.write(str(canvas))
    path = library.CHIPS / "Outer.dag"
    original = path.read_bytes()
    scene.enter(inner)
    scene.rename(inner, "Local name")
    scene.send(first, "value", 12.0)
    window.save()
    assert window.close()
    assert path.read_bytes() == original
    assert json.loads((library.CHIPS / "Inner.dag").read_text())["nodes"][0]["values"]["value"] == 12.0
    assert json.loads(canvas.read_text()) == scene.dump()


def test_graph_autosave_keeps_chip_edits_local_to_the_canvas(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    window = Window(PLUGINS)
    window.show()
    scene, view = window.scene, window.view
    first, _, _, _, chip = build_adder(scene)
    canvas = tmp_path / "canvas.dag"
    window.write(str(canvas))
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args, **_options: ("Adder", True))
    view.save_button.click()
    file = library.CHIPS / "Adder.dag"
    saved_graph = json.loads(file.read_text(encoding="utf-8"))
    assert chip.name == "Adder"
    assert scene.node_items[chip].title.text() == "Adder"
    assert saved_graph["chips"] == []
    assert saved_graph["wires"] == [[0, "out", 1, "a"]]
    assert [node["position"] for node in saved_graph["nodes"]] == [[0.0, 0.0], [300.0, 100.0]]
    opened = Scene.load(PLUGINS, saved_graph)
    assert len(opened.graph.nodes) == 2
    assert all(item.isVisible() for item in opened.node_items.values())

    app.processEvents()
    panel = view.shelf.parentWidget()
    expanded = panel.size()
    assert view.chips_button.isChecked()
    assert view.shelf.isVisible()
    view.chips_button.click()
    QTest.qWait(20)
    assert not view.shelf.isVisible()
    assert panel.width() == expanded.width()
    assert panel.height() < expanded.height()
    view.chips_button.click()
    add, rename, color, delete = view.shelf.findChildren(QToolButton)
    assert view.shelf.isVisible()
    assert add.text() == "Adder"
    for button in (rename, color, delete):
        assert not button.text()
        assert not button.icon().pixmap(16, 16).isNull()
    add.click()
    copy = find_selected_element(scene)
    assert isinstance(copy, Chip)
    assert copy is not chip
    assert copy.name == "Adder"
    assert len(scene.graph.nodes) == 6
    assert len(scene.node_items[copy].ports) == 3
    assert scene.selectedItems()[0].isVisible()

    scene.send(first, "value", 5.0)
    scene.enter(copy)
    assert view.pill.text() == "Adder"
    scene.add(Feed, QPointF(0, 300))
    QTest.qWait(SETTLE + 200)
    assert json.loads(canvas.read_text()) == scene.dump()
    scene.enter(None)
    assert json.loads(file.read_text(encoding="utf-8")) == saved_graph
    assert len(scene.list_members(chip)) == 2
    assert len(scene.list_members(copy)) == 3

    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)
    delete.click()
    app.processEvents()
    assert not file.exists()
    assert not view.shelf.findChildren(QToolButton)
    assert chip.name is None
    assert scene.node_items[chip].title.text() == "Adder"
    window.close()


@pytest.mark.usefixtures("app")
def test_chip_menu_edits_saved_style(monkeypatch: pytest.MonkeyPatch):
    window = Window(PLUGINS)
    scene, view = window.scene, window.view
    *_, chip = build_adder(scene)
    scene.save_chip(chip, "Adder")
    original = scene.dump()
    scene.enter(chip)
    view.refresh_chip_shelf(is_open=True)

    def click(label: str):
        buttons = view.shelf.findChildren(QToolButton)
        next(button for button in buttons if button.accessibleName() == label).click()

    monkeypatch.setattr(QInputDialog, "getText", lambda *_args, **_kwargs: ("Sum", False))
    monkeypatch.setattr(QColorDialog, "getColor", lambda *_args: QColor())
    click("Rename Adder")
    click("Change color of Adder")
    path = library.CHIPS / "Adder.dag"
    assert "style" not in json.loads(path.read_text())

    monkeypatch.setattr(QInputDialog, "getText", lambda *_args, **_kwargs: ("Sum", True))
    monkeypatch.setattr(QColorDialog, "getColor", lambda *_args: QColor("#235789"))
    click("Rename Adder")
    click("Change color of Sum")
    assert view.pill.text() == "Sum"
    assert "#235789" in view.pill.styleSheet()
    assert scene.node_items[chip].color == QColor("#235789")
    scene.add(Feed, QPointF(0, 300))
    scene.enter(None)
    add = view.shelf.findChildren(QToolButton)[0]
    assert add.text() == "Sum"
    assert not add.icon().isNull()
    add.click()
    copy = find_selected_element(scene)
    assert isinstance(copy, Chip)
    assert len(scene.list_members(copy)) == 2
    assert scene.read_title(copy) == "Sum"
    assert scene.node_items[copy].color == QColor("#235789")

    restored = Scene.load(PLUGINS, original)
    item = restored.node_items[list_chips(restored)[0]]
    assert item.title.text() == "Sum"
    assert item.color == QColor("#235789")
    window.close()


@pytest.mark.usefixtures("app")
def test_chip_swatches_follow_the_pixel_ratio_of_the_view():
    window = Window(PLUGINS)
    scene, view = window.scene, window.view
    *_, chip = build_adder(scene)
    scene.save_chip(chip, "Adder")
    shelf = view.shelf
    QApplication.sendEvent(view, QEvent(QEvent.Type.DevicePixelRatioChange))
    assert view.shelf is not shelf
    (add,) = [button for button in view.shelf.findChildren(QToolButton) if button.text() == "Adder"]
    assert add.icon().availableSizes() == [(QSizeF(SWATCH) * view.devicePixelRatioF()).toSize()]
    window.close()


def test_new_chip_library_keeps_edits_and_deletions_in_user_copies(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(library, "CHIPS", tmp_path / "new_user" / "chips")
    files = library.list_configurations()
    assert set(files) == {"Counter Gate", "Input Switch", "Range"}
    for path in files.values():
        assert library.is_in_library(path)
        assert path.read_bytes() == (library.BUNDLED / path.name).read_bytes()
    original = (library.BUNDLED / "Range.dag").read_bytes()
    library.store(library.find_chip_file("Range"), {"title": "User edit"})
    library.find_chip_file("Input Switch").unlink()
    assert set(library.list_configurations()) == {"Counter Gate", "Range"}
    assert json.loads(library.find_chip_file("Range").read_text()) == {"title": "User edit"}
    assert (library.BUNDLED / "Range.dag").read_bytes() == original
    assert (library.BUNDLED / "Input Switch.dag").is_file()


@pytest.mark.usefixtures("app")
def test_range_chip_tells_whether_a_number_is_in_range(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(library, "CHIPS", tmp_path / "new_user" / "chips")
    scene = Scene(load())
    scene.insert_chip("Range", QPointF())
    (chip,) = list_chips(scene)
    item = scene.node_items[chip]
    assert item.title.text() == "Range"
    assert chip.name == "Range"
    assert [label.text() for label in item.panel_widget.findChildren(QLabel)] == [
        "Value",
        "Min",
        "Max",
        "Min test",
        "Max test",
        "In Range",
    ]
    labels = [label.text() for label in item.panel_widget.findChildren(QLabel)]
    ports = dict(zip(labels, item.ports, strict=True))
    scene.graph.play()
    for port, value in (("Min", 2.0), ("Max", 5.0)):
        scene.graph.send(*ports[port], value)
    for value, inside in ((3.0, True), (5.0, True), (5.5, False), (1.0, False), (2.0, True)):
        scene.graph.send(*ports["Value"], value)
        scene.graph.flush()
        assert ports["In Range"][0].sent["out"] is inside
    scene.graph.pause()


@pytest.mark.usefixtures("app")
def test_chip_save_requires_a_local_filename(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    scene = Scene(PLUGINS)
    *_, chip = build_adder(scene)
    errors = []
    scene.failed.connect(errors.append)
    writes = []
    monkeypatch.setattr("labdag.ui.chip_ops.store", lambda path, _saved_graph: writes.append(path))
    for name in ("group/child", r"group\child", str(tmp_path / "absolute")):
        scene.save_chip(chip, name)
    assert len(errors) == 3
    assert not writes
    assert chip.name is None
    scene.save_chip(chip, "Local name")
    assert writes == [library.CHIPS / "Local name.dag"]


@pytest.mark.usefixtures("app")
def test_failed_chip_import_restores_the_running_canvas(monkeypatch: pytest.MonkeyPatch):
    calls = []

    class Stream(Feed):
        KIND = "test.stream"

        def start(self):
            calls.append("start")

        def stop(self):
            calls.append("stop")

    def fail(*_args: object):
        raise ValueError("Unavailable chip")

    scene = Scene({"values": [Feed, Stream]})
    scene.add(Feed, QPointF())
    original = scene.graph.nodes[0]
    scene.node_items[original].setSelected(True)
    scene.graph.play()
    before = scene.dump()
    failures = []
    scene.failed.connect(failures.append)
    records = [before["nodes"][0] | {"kind": cls.KIND} for cls in (Stream, Feed)]
    broken = before | {"nodes": records}
    path = library.CHIPS / "Broken.dag"
    library.store(path, broken)
    with monkeypatch.context() as patch:
        patch.setattr(Scene, "create_chip", fail)
        scene.insert_chip("Broken", QPointF())
    assert "Unavailable chip" in failures[-1]
    assert calls == ["start", "stop"]
    for change, message in (
        ({"ties": [{"position": [0, 0], "wires": [[2, 0]]}]}, "wire index"),
        ({"ties": [{"position": [None, 5], "wires": []}]}, "coordinates"),
        ({"chips": [{"name": None, "position": [0, 0], "chip": -1}]}, "chip index"),
    ):
        library.store(path, broken | change)
        scene.insert_chip("Broken", QPointF())
        assert message in failures[-1]
        assert calls == ["start", "stop"]
    records[1]["position"] = [None, 10]
    library.store(path, broken)
    scene.insert_chip("Broken", QPointF())
    assert "coordinates" in failures[-1]
    assert calls == ["start", "stop"]
    assert scene.graph.is_playing
    assert scene.graph.nodes == [original]
    assert scene.dump() == before
    assert scene.list_selected_nodes() == [original]
    assert set(scene.node_items) == {original}
    scene.graph.pause()
