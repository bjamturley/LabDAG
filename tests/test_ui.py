from __future__ import annotations

import datetime as dt
import json
import pathlib
import sqlite3
import sys
import time
from contextlib import closing
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import Mock, call

import numpy as np
import pytest
from PyQt6 import sip
from PyQt6.QtCore import (
    QCoreApplication,
    QDate,
    QEvent,
    QLineF,
    QPoint,
    QPointF,
    QSize,
    Qt,
    QTime,
)
from PyQt6.QtGui import (
    QColor,
    QFocusEvent,
    QImage,
    QKeyEvent,
    QKeySequence,
    QRegion,
    QWheelEvent,
)
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QCalendarWidget,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGraphicsSceneHelpEvent,
    QGraphicsSceneMouseEvent,
    QGraphicsView,
    QLabel,
    QLineEdit,
    QListView,
    QMenuBar,
    QMessageBox,
    QPushButton,
    QSlider,
    QTimeEdit,
    QToolButton,
    QToolTip,
    QTreeWidgetItem,
)

import labdag as ld
from labdag import tables
from labdag.media.images import ImageView
from labdag.media.video import Video as Clip
from labdag.node import Node
from labdag.plugins.basler import BaslerCamera
from labdag.plugins.default import figures
from labdag.plugins.default.events import Button, Delay, Scheduler
from labdag.plugins.default.functions import Convert, Operation, Python, Round
from labdag.plugins.default.functions.arrays import Get, Iterator
from labdag.plugins.default.functions.geometry import Grow, Shrink
from labdag.plugins.default.functions.graphics import Invert, Overlay, Resize
from labdag.plugins.default.functions.signals import Gain
from labdag.plugins.default.functions.table import Filter, SortTable
from labdag.plugins.default.geometry import Box, Ellipse, Line, Point, Shape
from labdag.plugins.default.media import Image, ImageBuffer, Video
from labdag.plugins.default.objects import Array, Bundle, List, Record, Table
from labdag.plugins.default.outputs import Email, Notification, SaveVideo, Speakers
from labdag.plugins.default.system import Date, Datetime, Time
from labdag.plugins.default.system.camera import Camera
from labdag.plugins.default.system.microphone import Microphone
from labdag.plugins.default.values import Bool, Textfield
from labdag.plugins.mouselite import MouseLite
from labdag.previews import RecordView, format_value
from labdag.signals import SAMPLE_RATE, SignalType
from labdag.ui import chart as chart_module
from labdag.ui import chips as library
from labdag.ui.chips import Chip
from labdag.ui.editors import SLIDER, TextBox, Viewer
from labdag.ui.items import NodeItem, Panel, Port
from labdag.ui.scene import DIM, Scene
from labdag.ui.view import ZOOM
from labdag.ui.window import SETTLE, Window
from labdag.ui.wires import SPACING, WireItem
from labdag.widgets import Chart, TableView


@pytest.mark.usefixtures("app")
def test_viewer_lists_the_items_of_an_array():
    viewer = Viewer()
    viewer.display(np.arange(100000) / 4)
    assert viewer.text() == "[0, 0.25, 0.5, \u2026, 2.5e+04, 2.5e+04, 2.5e+04]"
    values = viewer.list.model()
    assert values is not None
    assert values.rowCount() == 100000
    assert values.data(values.index(99999, 0), Qt.ItemDataRole.DisplayRole) == "24999.75"
    viewer.display(np.ma.array(np.arange(8).reshape(2, 4), mask=False).T)
    assert viewer.text() == "[0, 4, 1, …, 6, 3, 7]"
    assert values.rowCount() == 8
    assert values.data(values.index(5, 0), Qt.ItemDataRole.DisplayRole) == "6"
    viewer.display(3.0)
    assert values.rowCount() == 0


@pytest.mark.parametrize("kind", [Array, List])
@pytest.mark.usefixtures("app")
def test_collection_viewer_and_get_follow_a_wire_and_reopen(kind: type[ld.ObjectNode]):
    carried = kind.ports["out"]
    assert isinstance(carried, ld.Out)

    class Source(ld.Node):
        KIND = "test.source"
        out = ld.Out(carried.type)

    plugins = {"objects": [kind, Source], "functions.arrays": [Get]}
    scene = Scene(plugins)
    for cls in (Source, kind, Get):
        scene.add(cls, QPointF())
    graph = scene.graph
    source, collection, get = graph.nodes
    assert isinstance(source, Source)
    assert isinstance(get, Get)
    assert not collection.stacks
    assert set(collection.outputs) == {"out"}
    get.index = -1
    graph.play()
    graph.send(collection, "append", 4.0)
    graph.flush()
    scene.refresh()
    item = scene.node_items[collection]
    row = item.anchors[collection, "value"]
    viewer = item.fields[collection, "out"][0]
    assert isinstance(viewer, Viewer)
    assert row is item.anchors[collection, "out"]
    row_layout = row.layout()
    assert row_layout is not None
    assert row_layout.count() == 1
    row_item = row_layout.itemAt(0)
    assert row_item is not None
    assert row_item.widget() is viewer
    assert viewer.text() == "[4]"
    graph.connect(source, "out", collection, "value")
    graph.connect(collection, "out", get, "array")
    scene.sync_canvas()
    for values in ([3, 18], [], None, [5, 21]):
        source.out = np.array(values) if kind is Array and values is not None else values
        graph.flush()
        scene.refresh()
        item = scene.node_items[collection]
        field = item.fields[collection, "out"][0]
        assert isinstance(field, Viewer)
        assert (collection, "append") not in item.ports
        assert (collection, "clear") not in item.ports
        assert field.text() == (str(values) if values is not None else "")
        if values:
            assert get.sent["out"] == values[-1]
    graph.send(collection, "size", 1)
    graph.flush()
    scene.refresh()
    field = scene.node_items[collection].fields[collection, "out"][0]
    assert isinstance(field, Viewer)
    assert field.text() == "[21]"
    restored = Scene.load(plugins, json.loads(json.dumps(scene.dump())))
    new_source, new_collection, new_get = restored.graph.nodes
    assert isinstance(new_source, Source)
    assert isinstance(new_get, Get)
    restored.graph.play()
    new_source.out = np.array([8, 9, 10]) if kind is Array else [8, 9, 10]
    restored.graph.flush()
    assert new_collection.values["size"] == 1
    assert new_get.index == -1
    assert new_get.sent["out"] == 10
    graph.disconnect(source, "out", collection, "value")
    graph.flush()
    scene.sync_canvas()
    assert get.sent["out"] == 4
    assert (collection, "append") in scene.node_items[collection].ports
    graph.pause()
    restored.graph.pause()
    scene.deleteLater()
    restored.deleteLater()


@pytest.mark.parametrize(
    ("node_type", "port", "valid"),
    [(Gain, "decibels", "7"), (Date, "value", "28.02.2032")],
)
@pytest.mark.usefixtures("app")
def test_rejected_edit_restores_the_value_and_reports_the_reason(node_type: type[Node], port: str, valid: str):
    scene = Scene({"tools": [node_type]})
    scene.add(node_type, QPointF())
    (node,) = scene.graph.nodes
    widget = scene.node_items[node].fields[node, port][0]
    field = widget if isinstance(widget, QLineEdit) else widget.findChild(QLineEdit)
    assert field is not None
    previous_value = node.values[port]
    previous_text = field.text()
    reasons = []
    scene.failed.connect(reasons.append)

    field.setText("invalid")
    field.setModified(True)
    field.returnPressed.emit()
    field.editingFinished.emit()
    assert field.text() == previous_text
    assert node.values[port] == previous_value
    assert len(reasons) == 1
    assert reasons[0]

    field.setText(valid)
    field.setModified(True)
    field.editingFinished.emit()
    scene.graph.flush()
    parse = node.inputs[port].type.parse
    assert parse is not None
    assert node.values[port] == parse(valid)
    assert len(reasons) == 1


@pytest.mark.usefixtures("app")
def test_operation_keeps_two_rows_and_waits_for_a_cleared_operand():
    scene = Scene({"functions": [Operation]})
    scene.add(Operation, QPointF())
    (node,) = scene.graph.nodes
    assert isinstance(node, Operation)
    item = scene.node_items[node]
    remove = [button for button in item.panel_widget.findChildren(QToolButton) if button.toolTip() == "Remove entry"]
    assert len(remove) == 2
    assert all(not button.isEnabled() for button in remove)
    divisor = item.fields[node, "operands.1.value"][0]
    assert isinstance(divisor, QLineEdit)
    node.operation = "mod"
    node.operands[0].value = 23.0
    divisor.setText("10")
    divisor.returnPressed.emit()
    scene.graph.play()
    scene.graph.flush()
    assert node.sent["out"] == 3.0
    divisor.clear()
    divisor.returnPressed.emit()
    node.operands[0].value = 19.0
    scene.graph.flush()
    assert node.operands[1].value is None
    assert node.sent["out"] == 3.0
    assert not scene.graph.copy_failures()


@pytest.mark.parametrize(
    ("node_type", "port", "typed", "picked"),
    [
        (Date, "value", "28.02.2032", "29.02.2032"),
        (Time, "value", "12:34:56.123456", "05:06:07.123456"),
        (Scheduler, "times.0.datetime", "02/28/2032 12:34", "02/29/2032 05:06"),
    ],
)
@pytest.mark.usefixtures("app")
def test_date_and_time_pickers_edit_typed_values(
    monkeypatch: pytest.MonkeyPatch, node_type: type[Node], port: str, typed: str, picked: str
):
    scene = Scene({"tools": [node_type]})
    scene.add(node_type, QPointF())
    (node,) = scene.graph.nodes
    field = scene.node_items[node].fields[node, port][0]
    line = field.findChild(QLineEdit)
    assert line is not None
    line.setText(typed)
    line.returnPressed.emit()
    initial = []

    def choose(dialog: QDialog) -> int:
        calendar = dialog.findChild(QCalendarWidget)
        clock = dialog.findChild(QTimeEdit)
        if calendar:
            initial.append(calendar.selectedDate())
            calendar.setSelectedDate(QDate(2032, 2, 29))
        if clock:
            initial.append(clock.time())
            clock.setTime(QTime(5, 6, 7))
        buttons = dialog.findChild(QDialogButtonBox)
        assert buttons is not None
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert ok is not None
        ok.click()
        return dialog.result()

    monkeypatch.setattr(QDialog, "exec", choose)
    picker = field.findChild(QToolButton)
    assert picker is not None
    picker.click()
    scene.graph.flush()
    scene.refresh()
    expected = {
        Date: [QDate(2032, 2, 28)],
        Time: [QTime(12, 34, 56)],
        Scheduler: [QDate(2032, 2, 28), QTime(12, 34)],
    }
    assert initial == expected[node_type]
    assert line.text() == str(node.values[port]) == picked
    if node_type is Scheduler:
        moment = node.values[port]
        assert isinstance(moment, dt.datetime)
        assert moment.second == 7
    restored = Scene.load(scene.plugins, scene.dump()).graph.nodes[0]
    assert restored.values[port] == node.values[port]
    assert str(restored.values[port]) == picked


@pytest.mark.usefixtures("app")
def test_empty_scheduler_picker_on_a_chip(monkeypatch: pytest.MonkeyPatch):
    scene = Scene({"tools": [Scheduler, Button, Datetime]})
    for node_type in (Scheduler, Button, Datetime):
        scene.add(node_type, QPointF())
    scheduler, button, source = scene.graph.nodes
    assert isinstance(scheduler, Scheduler)
    scene.graph.connect(button, "out", scheduler, "clear")
    chip = scene.create_chip([scheduler, button], None)
    fields = scene.node_items[chip].fields
    port = "times.0.datetime"
    picker = fields[scheduler, port][0].findChild(QToolButton)
    assert picker is not None
    assert picker.isEnabled()
    assert all(fields[scheduler, name][0].findChild(QToolButton) is None for name in ("next", "previous"))
    dates = []
    tomorrow = QDate.currentDate().addDays(1)

    def choose(dialog: QDialog) -> int:
        calendar = dialog.findChild(QCalendarWidget)
        assert calendar is not None
        dates.append(calendar.selectedDate())
        calendar.setSelectedDate(tomorrow)
        clock = dialog.findChild(QTimeEdit)
        assert clock is not None
        clock.setTime(QTime(9, 30))
        buttons = dialog.findChild(QDialogButtonBox)
        assert buttons is not None
        action = QDialogButtonBox.StandardButton
        choice = buttons.button(action.Cancel if len(dates) == 1 else action.Ok)
        assert choice is not None
        choice.click()
        return dialog.result()

    monkeypatch.setattr(QDialog, "exec", choose)
    picker.click()
    scene.graph.flush()
    assert scheduler.times[0].datetime is None
    picker.click()
    scene.graph.play()
    try:
        scene.graph.flush()
        moment = dt.datetime.combine(tomorrow.toPyDate(), dt.time(9, 30))
        assert dates == [tomorrow.addDays(-1)] * 2
        assert scheduler.sent["next"] == scheduler.times[0].datetime == moment
        scene.graph.connect(source, "out", scheduler, port)
        scene.sync_canvas()
        assert not picker.isEnabled()
        scene.graph.disconnect(source, "out", scheduler, port)
        scene.sync_canvas()
        assert picker.isEnabled()
    finally:
        scene.graph.pause()


class Number(ld.Node):
    KIND = "test.number"
    value = ld.In(ld.Number)


@pytest.mark.usefixtures("app")
def test_iterator_trigger_visibility_follows_its_wire_on_nodes_and_chips():
    scene = Scene({"tools": [Bool, Button, Iterator]})
    for kind in (Bool, Button, Iterator):
        scene.add(kind, QPointF())
    mode, button, iterator = scene.graph.nodes
    assert isinstance(mode, Bool)
    trigger = iterator, "trigger"
    assert scene.node_items[iterator].starter is None
    scene.graph.connect(mode, "out", iterator, "step")
    scene.graph.play()
    try:
        mode.value = True
        scene.graph.flush()
        scene.refresh()
        assert scene.node_items[iterator].starter is not None
        wire = button, "out", *trigger
        scene.graph.connect(*wire)
        chip = scene.create_chip([mode, iterator], None)
        assert trigger in scene.node_items[chip].ports
        assert wire in scene.wire_items
        mode.value = False
        scene.graph.flush()
        scene.refresh()
        assert trigger not in scene.list_exposed_ports(chip)
        assert wire not in scene.wire_items
        assert wire in scene.graph.wires
        restored = Scene.load(scene.plugins, scene.dump())
        restored_mode, restored_button, restored_iterator = restored.graph.nodes
        assert isinstance(restored_mode, Bool)
        restored_chip = restored.chips[restored_iterator]
        restored_wire = restored_button, "out", restored_iterator, "trigger"
        assert restored_wire in restored.graph.wires
        assert restored_wire not in restored.wire_items
        restored.graph.play()
        try:
            restored_mode.value = True
            restored.graph.flush()
            restored.refresh()
            assert restored_wire in restored.wire_items
            restored.enter(restored_chip)
            assert restored.node_items[restored_iterator].starter is not None
        finally:
            restored.graph.pause()
    finally:
        scene.graph.pause()


@pytest.mark.usefixtures("app")
def test_camera_and_video_show_controls_for_the_selected_input_while_paused():
    scene = Scene({"tools": [BaslerCamera, Image, ImageBuffer, SaveVideo]})
    for kind in (BaslerCamera, Image, ImageBuffer, SaveVideo):
        scene.add(kind, QPointF())
    camera, image, buffer, save = scene.graph.nodes
    assert isinstance(camera, BaslerCamera)
    for mode, expected in (
        ("Continuous", set()),
        ("Hardware", {"line"}),
        ("Software", {"capture"}),
    ):
        camera.mode = mode
        scene.graph.flush()
        scene.refresh()
        shown = {name for _, name in scene.node_items[camera].ports}
        assert shown & {"line", "capture"} == expected
    for source, shown in ((image, True), (buffer, False)):
        scene.graph.connect(source, "out", save, "frames")
        scene.sync_canvas()
        assert ((save, "fps") in scene.node_items[save].ports) == shown
        scene.graph.disconnect(source, "out", save, "frames")
        scene.sync_canvas()
        assert (save, "fps") in scene.node_items[save].ports


@pytest.mark.usefixtures("app")
def test_overlay_hides_loop_when_an_upstream_video_controls_playback():
    scene = Scene({"tools": [ImageBuffer, Video, Overlay]})
    for kind in (ImageBuffer, Video, Overlay):
        scene.add(kind, QPointF())
    buffer, video, overlay = scene.graph.nodes
    scene.graph.connect(buffer, "out", video, "value")
    scene.graph.connect(video, "out", overlay, "value")
    scene.sync_canvas()
    assert (video, "loop") in scene.node_items[video].fields
    assert (overlay, "loop") not in scene.node_items[overlay].fields
    assert (overlay, "loop") not in scene.node_items[overlay].ports

    restored = Scene.load(scene.plugins, scene.dump())
    buffer, video, overlay = restored.graph.nodes
    assert (overlay, "loop") not in restored.node_items[overlay].ports
    restored.graph.disconnect(video, "out", overlay, "value")
    restored.sync_canvas()
    assert (overlay, "loop") in restored.node_items[overlay].fields
    restored.graph.connect(buffer, "out", overlay, "value")
    restored.sync_canvas()
    assert (overlay, "loop") in restored.node_items[overlay].fields


@pytest.mark.usefixtures("app")
def test_plugin_can_hide_stack_fields_and_outputs_on_a_minimized_node():
    class Channels(ld.Node):
        details = ld.In(ld.Bool)
        rows = ld.Stack(
            value=ld.In(ld.Number),
            label=ld.In(ld.Text, beside="value"),
            out=ld.Out(ld.Number, like="value"),
        )

        def find_hidden_ports(self) -> set[str]:
            return set() if self.details else (self.inputs.keys() | self.outputs.keys()) - {"details"}

    scene = Scene({"tools": [Channels]})
    scene.add(Channels, QPointF())
    (node,) = scene.graph.nodes
    assert isinstance(node, Channels)
    row = node.rows[0]
    value, label, out = ((node, row.format_port(name)) for name in ("value", "label", "out"))
    assert value not in scene.node_items[node].fields
    assert out not in scene.node_items[node].ports
    node.details = True
    scene.graph.flush()
    scene.refresh()
    assert label in scene.node_items[node].fields
    assert out in scene.node_items[node].ports
    scene.styles[node]["minimized"] = True
    scene.rebuild(node)
    node.details = False
    scene.graph.flush()
    scene.refresh()
    assert value not in scene.node_items[node].ports
    assert out not in scene.node_items[node].ports


def test_save_shortcut_commits_the_active_field(app: QApplication, tmp_path: pathlib.Path):
    window = Window({"values": [Number]})
    window.show()
    app.processEvents()
    window.scene.add(Number, QPointF())
    node = window.scene.graph.nodes[0]
    field = window.scene.node_items[node].fields[node, "value"][0]
    assert isinstance(field, QLineEdit)
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "42")
    path = tmp_path / "edit.dag"
    window.adopt(str(path))
    QTest.keyClick(field, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    assert json.loads(path.read_text())["nodes"][0]["values"] == {"value": 42.0}
    window.close()


def test_find_shortcut_adds_a_plugin_at_the_center_of_the_open_chip(app: QApplication):
    window = Window({"values": [Number], "lab.sensors": [LevelMeter, Time]})
    scene = window.scene
    scene.add(Number, QPointF())
    (node,) = scene.graph.nodes
    chip = scene.create_chip([node], None)
    scene.enter(chip)
    window.resize(900, 600)
    window.show()
    app.processEvents()
    view = window.view
    view.scale(1.5, 1.5)
    field = scene.node_items[node].fields[node, "value"][0]
    field.setFocus()
    view.centerOn(500, 300)
    position = view.mapToScene(view.viewport_widget.rect().center())
    QTest.keySequence(field, QKeySequence(QKeySequence.StandardKey.Find))
    search = window.search
    assert search.query.hasFocus()
    center = view.viewport_widget.mapToGlobal(view.viewport_widget.rect().center())
    assert (search.query.mapToGlobal(search.query.rect().center()) - center).manhattanLength() <= 2
    QTest.keyClicks(search.query, "sEnSoRs")
    assert search.results.count() == 2
    row = search.results.item(1)
    assert row is not None
    assert row.text() == "Time"
    assert row.data(Qt.ItemDataRole.AccessibleDescriptionRole) == "Lab / Sensors"
    QTest.keyClick(search.query, Qt.Key.Key_Down)
    QTest.keyClick(search.query, Qt.Key.Key_Return)
    assert not search.isVisible()
    original, added = scene.graph.nodes
    assert original is node
    assert isinstance(added, Time)
    assert scene.chips[added] is chip
    item = scene.node_items[added]
    assert item.pos() == scene.snap_to_grid(position - item.boundingRect().center())
    window.close()


def test_find_cancels_an_empty_result_and_accepts_a_click(app: QApplication):
    window = Window({"values": [Number]})
    window.show()
    app.processEvents()
    scene, view = window.scene, window.view
    view.setFocus()
    find = QKeySequence(QKeySequence.StandardKey.Find)
    QTest.keySequence(view, find)
    search = window.search
    QTest.keyClicks(search.query, "missing")
    placeholder = search.results.item(0)
    assert placeholder is not None
    assert placeholder.text() == "No matching nodes"
    QTest.keyClick(search.query, Qt.Key.Key_Return)
    assert search.isVisible()
    QTest.keyClick(search.query, Qt.Key.Key_Escape)
    assert not search.isVisible()
    assert not scene.graph.nodes
    QTest.keySequence(view, find)
    assert not search.query.text()
    assert not search.results.isVisible()
    QTest.keyClicks(search.query, "num")
    row = search.results.item(0)
    assert row is not None
    assert row.text().startswith("Number")
    QTest.mouseClick(
        search.results.viewport(),
        Qt.MouseButton.LeftButton,
        pos=search.results.visualItemRect(row).center(),
    )
    (added,) = scene.graph.nodes
    assert not search.isVisible()
    assert isinstance(added, Number)
    window.close()


@pytest.mark.parametrize("size", [QSize(650, 380), QSize(1200, 800)])
def test_find_keeps_the_field_centered_as_results_change_and_reopen(app: QApplication, size: QSize):
    window = Window({"values": [Number, Bool, Array, Button, Time, Date, Datetime]})
    window.resize(size)
    window.show()
    app.processEvents()
    view, search = window.view, window.search
    find = QKeySequence(QKeySequence.StandardKey.Find)
    QTest.keySequence(view, find)
    app.processEvents()
    bar = search.geometry()
    middle = view.viewport_widget.mapToGlobal(view.viewport_widget.rect().center())
    assert (bar.center() - middle).manhattanLength() <= 2
    for query in ("val", "num", "no matches", "", "val"):
        search.query.selectAll()
        QTest.keyClick(search.query, Qt.Key.Key_Backspace)
        QTest.keyClicks(search.query, query)
        app.processEvents()
        field = search.query.mapToGlobal(search.query.rect().center())
        assert (field - middle).manhattanLength() <= 2
        assert search.geometry().height() >= bar.height()
        if not query:
            assert search.geometry() == bar
    QTest.keyClick(search.query, Qt.Key.Key_Escape)
    QTest.keySequence(view, find)
    app.processEvents()
    assert search.geometry() == bar
    window.close()


def test_graph_autosave_preserves_the_active_field(app: QApplication, tmp_path: pathlib.Path):
    window = Window({"values": [Number]})
    window.show()
    app.processEvents()
    scene = window.scene
    scene.add(Number, QPointF())
    path = tmp_path / "experiment.dag"
    window.write(str(path))
    (node,) = scene.graph.nodes
    item = scene.node_items[node]
    item.setPos(QPointF(100, 50))
    field = item.fields[node, "value"][0]
    assert isinstance(field, QLineEdit)
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "42")
    QTest.qWait(SETTLE + 100)
    assert json.loads(path.read_text())["nodes"][0]["position"] == [100, 50]
    assert field.hasFocus()
    assert field.text() == "42"
    QTest.keyClick(field, Qt.Key.Key_Return)
    QTest.qWait(SETTLE + 100)
    assert json.loads(path.read_text())["nodes"][0]["values"] == {"value": 42.0}
    window.close()


@pytest.mark.usefixtures("app")
def test_failed_save_as_keeps_the_previous_path(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    window = Window({"values": [Number]})
    original = tmp_path / "original.dag"
    window.adopt(str(original))
    window.save()
    window.scene.add(Number, QPointF())
    missing = tmp_path / "missing" / "new.dag"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(missing), ""))
    window.save_as()
    assert window.file == str(original)
    assert "original.dag" in window.windowTitle()
    assert "new.dag did not save" in window.view.message.text.text()
    assert json.loads(original.read_text())["nodes"] == []
    window.save()
    assert len(json.loads(original.read_text())["nodes"]) == 1


@pytest.mark.usefixtures("app")
def test_save_reports_an_invalid_record_and_preserves_the_file(tmp_path: pathlib.Path):
    window = Window({"objects": [Record]})
    window.scene.add(Record, QPointF())
    (record,) = window.scene.graph.nodes
    assert isinstance(record, Record)
    path = tmp_path / "record.dag"
    record.value = {"samples": [1]}
    assert window.write(str(path))
    saved = path.read_bytes()

    record.value = {"samples": np.array([2])}
    assert not window.write(str(path))
    assert "Cannot save labdag.record.value" in window.view.message.text.text()
    assert path.read_bytes() == saved

    record.value = {"samples": [2]}
    assert window.write(str(path))
    (restored,) = ld.Graph().load(json.loads(path.read_bytes()), [Record])
    assert isinstance(restored, Record)
    assert restored.value == {"samples": [2]}
    window.close()


@pytest.mark.parametrize(("has_bars", "has_dots"), [(False, False), (True, False), (False, True)])
@pytest.mark.usefixtures("app")
def test_plot_uses_only_finite_coordinates(*, monkeypatch: pytest.MonkeyPatch, has_bars: bool, has_dots: bool):
    chart = Chart(has_bars=has_bars, has_dots=has_dots)
    assert chart.y() == chart.pos().y()
    limits, errors = [], []
    list_ticks = chart_module.list_ticks

    def list_axis_ticks(low: float, high: float) -> np.ndarray:
        limits.append((low, high))
        return list_ticks(low, high)

    monkeypatch.setattr(chart_module, "list_ticks", list_axis_ticks)
    monkeypatch.setattr(sys, "excepthook", lambda *error: errors.append(error))
    chart.plot([("", [0, 1, np.inf, 3])], np.array([2, np.nan, -20, 4]))
    chart.grab()
    assert limits == ([(-20, 4)] if has_bars else [(2, 4), (0, 3)])
    limits.clear()
    chart.plot([], np.array([np.nan, -np.inf]))
    chart.grab()
    assert not limits
    assert not errors


def test_plot_reveals_share_scale_with_a_second_x_axis(app: QApplication):
    scene = Scene({"figures": [figures.LinePlot]})
    scene.add(figures.LinePlot, QPointF())
    (plot,) = scene.graph.nodes
    port = plot, "share_scale"
    assert port not in scene.node_items[plot].ports
    scene.push(plot, "axes")
    app.processEvents()
    assert port in scene.node_items[plot].fields
    assert not plot.values["share_scale"]
    scene.graph.send(plot, "share_scale", True)
    scene.graph.flush()
    restored = Scene.load(scene.plugins, scene.dump())
    (saved,) = restored.graph.nodes
    assert saved.values["share_scale"]
    assert (saved, "share_scale") in restored.node_items[saved].ports
    scene.pop(plot, "axes", 1)
    app.processEvents()
    assert port not in scene.node_items[plot].ports


def test_python_input_labels_follow_row_order(app: QApplication):
    scene = Scene({"functions": [Python]})
    scene.add(Python, QPointF())
    node = scene.graph.nodes[0]
    assert isinstance(node, Python)
    output = scene.node_items[node].anchors[node, "out"]
    assert "out" in [label.text() for label in output.findChildren(QLabel)]
    scene.push(node, "arguments")
    first, second = node.arguments
    first.value, second.value = 2, 5
    node.code = "out = a - b"
    scene.graph.play()
    scene.graph.flush()
    assert node.sent["out"] == -3
    scene.move(node, "arguments", 1, 0)
    app.processEvents()
    scene.graph.flush()
    assert node.sent["out"] == 3
    for entry, name in [(first, "b"), (second, "a")]:
        row = scene.node_items[node].anchors[node, entry.format_port("value")]
        assert name in [label.text() for label in row.findChildren(QLabel)]


def test_table_history_follows_columns_through_move_remove_and_add(app: QApplication):
    scene = Scene({"objects": [Table]})
    scene.add(Table, QPointF())
    table = scene.graph.nodes[0]
    assert isinstance(table, Table)
    scene.push(table, "columns")
    first, second = table.columns
    first.label, second.label = "pressure", "heart rate"
    first.value, second.value = 97, 415
    scene.graph.play()
    scene.graph.flush()
    scene.move(table, "columns", 1, 0)
    app.processEvents()
    view = scene.node_items[table].figure
    assert isinstance(view, TableView)
    model = view.model()
    assert model is not None
    assert model.headerData(0, Qt.Orientation.Horizontal) == "heart rate"
    assert [model.index(0, column).data() for column in (0, 1)] == ["415", "97"]
    scene.pop(table, "columns", 1)
    scene.push(table, "columns")
    app.processEvents()
    view = scene.node_items[table].figure
    assert isinstance(view, TableView)
    model = view.model()
    assert model is not None
    assert [model.index(0, column).data() for column in (0, 1)] == ["97", ""]


@pytest.mark.usefixtures("app")
def test_sqlite_dropdown_and_preview_reopen(tmp_path: pathlib.Path):
    path = tmp_path / "trial.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE animals (id INTEGER PRIMARY KEY AUTOINCREMENT)")
        db.execute("CREATE TABLE trials (label TEXT, latency_s REAL)")
        db.execute("INSERT INTO trials VALUES ('A', 0.25)")
    plugins = {"objects": [Table]}
    scene = Scene(plugins)
    scene.add(Table, QPointF())
    (loader,) = scene.graph.nodes
    scene.select_file(loader, "value", str(path))
    scene.graph.play()
    scene.graph.flush()
    scene.refresh()
    picker = scene.node_items[loader].fields[loader, "table"][0]
    assert isinstance(picker, QComboBox)
    assert [picker.itemText(i) for i in range(picker.count())] == ["animals", "trials"]
    picker.textActivated.emit("trials")
    scene.graph.flush()
    scene.refresh()
    view = scene.node_items[loader].figure
    assert isinstance(view, TableView)
    model = view.model()
    assert model is not None
    assert model.rowCount() == 1
    assert model.columnCount() == 2
    assert model.index(0, 1).data() == "0.25"
    restored = Scene.load(plugins, json.loads(json.dumps(scene.dump())))
    restored.graph.play()
    restored.graph.flush()
    (loader,) = restored.graph.nodes
    assert isinstance(loader, Table)
    assert loader.table == "trials"
    rows = loader.sent["out"]
    assert isinstance(rows, tables.Table)
    assert list(rows) == [{"label": "A", "latency_s": 0.25}]
    scene.graph.pause()
    restored.graph.pause()


@pytest.mark.usefixtures("app")
def test_table_scopes_in_preview_and_saved_graph(tmp_path: pathlib.Path):
    path = tmp_path / "readings.csv"
    path.write_text("left,right\n4,3\n1,2\n")
    plugins = {"objects": [Table], "functions.table": [SortTable, Filter]}
    scene = Scene(plugins)
    for cls in (Table, SortTable, Filter):
        scene.add(cls, QPointF())
    load, sort, keep = scene.graph.nodes
    assert isinstance(sort, SortTable)
    assert isinstance(keep, Filter)
    scene.select_file(load, "value", str(path))
    scene.graph.connect(load, "out", sort, "table")
    scene.graph.connect(sort, "out", keep, "table")
    sort.column, keep.column, keep.test, keep.value = "right", "left", ">", 2
    scene.graph.play()
    scene.graph.flush()
    scene.refresh()
    fields = scene.node_items[sort].fields
    column_box = fields[sort, "column"][0]
    assert isinstance(column_box, QComboBox)
    assert column_box.currentText() == "right"
    scope_box = fields[sort, "scope"][0]
    assert isinstance(scope_box, QComboBox)
    scope_box.textActivated.emit("Row")
    scene.graph.flush()
    scene.refresh()
    assert (sort, "row") in scene.node_items[sort].anchors
    assert (sort, "column") not in scene.node_items[sort].anchors
    rows = keep.sent["out"]
    assert isinstance(rows, tables.Table)
    assert list(rows) == [{"left": 3, "right": 4}]
    restored = Scene.load(plugins, json.loads(json.dumps(scene.dump())))
    restored.graph.play()
    restored.graph.flush()
    restored.refresh()
    _, sort, keep = restored.graph.nodes
    assert isinstance(sort, SortTable)
    assert isinstance(keep, Filter)
    assert sort.scope == "Row"
    assert sort.row == 1
    assert keep.column == "left"
    view = restored.node_items[keep].figure
    assert isinstance(view, TableView)
    model = view.model()
    assert model is not None
    assert model.rowCount() == 1
    assert model.index(0, 1).data() == "4"
    scene.graph.pause()
    restored.graph.pause()


def test_form_reads_a_record_as_named_values_and_keeps_six_of_many_fields():
    trial = {"cue": "left", "latency": 0.2537, "roi": [1, 2], "rig": {"fps": 120}, "note": None}
    assert format_value(trial) == "{cue: left, latency: 0.254, roi: [1, 2], rig: {fps: 120}, note: }"
    assert format_value(dict.fromkeys("abcdefgh", 1)) == "{a: 1, b: 1, c: 1, …, f: 1, g: 1, h: 1}"
    assert format_value([{"cue": "left"}, {}]) == "[{cue: left}, {}]"


@pytest.mark.usefixtures("app")
def test_record_figure_lists_fields_and_keeps_open_rows_as_records_arrive():
    def rows(item: QTreeWidgetItem) -> list[tuple[str, str]]:
        parts = map(item.child, range(item.childCount()))
        return [(part.text(0), part.text(1)) for part in parts]

    scene = Scene({"objects": [Record]})
    record = scene.add(Record, QPointF())
    assert record is not None
    record.value = {"subject": "M-104", "weight": 23.4, "rig": {"fps": 120, "roi": [40, 12]}}
    scene.graph.play()
    scene.graph.flush()
    scene.refresh()
    tree = scene.node_items[record].figure
    assert isinstance(tree, RecordView)
    root = tree.invisibleRootItem()
    assert root is not None
    assert rows(root) == [
        ("subject", "M-104"),
        ("weight", "23.4"),
        ("rig", "{fps: 120, roi: [40, 12]}"),
    ]
    rig = tree.topLevelItem(2)
    assert rig is not None
    assert tree.rootIsDecorated()
    assert not rig.childCount()
    rig.setExpanded(True)
    assert rows(rig) == [("fps", "120"), ("roi", "[40, 12]")]
    rig.child(1).setExpanded(True)
    assert rows(rig.child(1)) == [("0", "40"), ("1", "12")]
    record.value = {"subject": "M-105", "weight": 23.4, "rig": {"fps": 60, "roi": [8]}}
    scene.graph.flush()
    scene.refresh()
    assert rig.isExpanded()
    assert rows(rig) == [("fps", "60"), ("roi", "[8]")]
    assert rows(rig.child(1)) == [("0", "8")]
    record.value = {"rig": 4}
    scene.graph.flush()
    scene.refresh()
    assert rows(root) == [("rig", "4")]
    assert not tree.rootIsDecorated()
    top = tree.topLevelItem(0)
    assert top is not None
    assert not top.childCount()
    scene.graph.pause()


@pytest.mark.usefixtures("app")
def test_open_audio_with_a_missing_device_and_select_its_replacement(monkeypatch: pytest.MonkeyPatch):
    devices = [{"name": "Headphones", "hostapi": 0, "max_output_channels": 1}]
    driver = SimpleNamespace(default=SimpleNamespace(hostapi=0, device=(0, 0)), query_devices=lambda: devices)
    monkeypatch.setitem(sys.modules, "sounddevice", driver)
    scene = Scene({"outputs": [Speakers]})
    scene.add(Speakers, QPointF())
    devices[0]["name"] = "Speakers"
    restored = Scene.load(scene.plugins, scene.dump())
    audio = restored.graph.nodes[0]
    assert isinstance(audio, Speakers)
    box = restored.node_items[audio].fields[audio, "speakers.0.device"][0]
    assert isinstance(box, QComboBox)
    assert audio.speakers[0].device == "Headphones"
    assert box.currentIndex() == -1
    assert "Headphones" in box.placeholderText()
    box.textActivated.emit("Speakers")
    restored.graph.flush()
    restored.refresh()
    assert box.currentText() == audio.speakers[0].device == "Speakers"


@pytest.mark.parametrize(
    ("kind", "port"),
    [
        (Gain, "signal"),
        (Invert, "value"),
        (Round, "value"),
        (Shape, "value"),
        (Line, "value"),
        (Box, "value"),
        (Ellipse, "value"),
        (Point, "value"),
        (Array, "value"),
        (List, "value"),
        (Grow, "shape"),
        (Shrink, "shape"),
        (Delay, "trigger"),
    ],
)
@pytest.mark.usefixtures("app")
def test_transform_output_shares_the_input_row(kind: type[Node], port: str):
    scene = Scene({"tools": [kind]})
    scene.add(kind, QPointF())
    node = scene.graph.nodes[0]
    item = scene.node_items[node]
    assert item.anchors[node, "out"] is item.anchors[node, port]
    assert item.ports[node, "out"].is_output


@pytest.mark.usefixtures("app")
def test_convert_dropdown_tracks_wires_before_play_and_values_during_play():
    class Source(ld.Node):
        KIND = "test.source"
        out = ld.Out(ld.Any)

    plugins = {"functions": [Convert], "objects": [Array, Bundle, Source]}
    scene = Scene(plugins)
    for cls in (Convert, Convert, Array, Bundle, Source):
        scene.add(cls, QPointF())
    convert, other, array, bundle, source = scene.graph.nodes
    assert isinstance(convert, Convert)
    assert isinstance(source, Source)
    box = scene.node_items[convert].fields[convert, "to"][0]
    assert isinstance(box, QComboBox)
    errors = []
    scene.failed.connect(errors.append)

    def choices() -> list[str]:
        scene.refresh()
        assert isinstance(box, QComboBox)
        return [box.itemText(i) for i in range(box.count())]

    all_targets = choices()
    assert all_targets == sorted(other.inputs["to"].choices, key=str.casefold)
    scene.graph.connect(bundle, "entries.0.out", convert, "value")
    scene.graph.connect(array, "out", bundle, "entries.0.value")
    assert choices() == ["Array", "Image", "List", "Point", "Shape", "Table", "Text"]
    assert convert.to == box.currentText() == "Text"
    assert sorted(other.inputs["to"].choices, key=str.casefold) == all_targets

    box.textActivated.emit("List")
    scene.graph.flush()
    restored = Scene.load(plugins, scene.dump())
    saved = restored.graph.nodes[0]
    saved_box = restored.node_items[saved].fields[saved, "to"][0]
    assert isinstance(saved_box, QComboBox)
    assert saved_box.count() == 7
    assert saved_box.currentText() == "List"

    scene.graph.connect(source, "out", convert, "value")
    assert choices() == all_targets
    assert convert.to == "List"
    scene.graph.play()
    source.out = "2.5"
    scene.graph.flush()
    assert choices() == ["Array", "List", "Number", "Text"]
    box.textActivated.emit("Number")
    scene.graph.flush()
    assert convert.sent["out"] == 2.5
    source.out = "sample"
    scene.graph.flush()
    assert choices() == ["List", "Text"]
    assert box.currentText() == "Text"
    assert convert.sent["out"] == "sample"
    source.out = [1, 2]
    scene.graph.flush()
    assert choices() == ["Array", "Bool", "List", "Point", "Text"]
    box.textActivated.emit("Array")
    scene.graph.flush()
    np.testing.assert_array_equal(convert.sent["out"], [1, 2])
    source.out = [1, "sample"]
    scene.graph.flush()
    assert choices() == ["Bool", "List", "Text"]
    assert box.currentText() == "Text"
    scene.graph.disconnect(source, "out", convert, "value")
    assert choices() == all_targets
    assert errors == []


@pytest.mark.usefixtures("app")
def test_image_preview_repaints_after_pixel_changes_and_clears(monkeypatch: pytest.MonkeyPatch):
    view = ImageView()
    assert view.fit_image_rect().isEmpty()
    update = Mock()
    monkeypatch.setattr(view, "update", update)
    image = QImage(3, 2, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.red)
    view.set_image(image)
    copy = QImage(image)
    view.set_image(copy)
    assert view.image is copy
    update.assert_called_once_with()
    copy.fill(Qt.GlobalColor.blue)
    view.set_image(copy)
    view.set_image(None)
    view.set_image(None)
    assert update.call_count == 3
    assert view.image is None


@pytest.mark.usefixtures("app")
def test_camera_keeps_its_id_when_identical_devices_disconnect(monkeypatch: pytest.MonkeyPatch):
    media = pytest.importorskip("PyQt6.QtMultimedia")
    devices = Mock()
    first, second, third = (Mock() for _ in range(3))
    for camera, key in zip((first, second, third), (b"a", b"b", b"c"), strict=True):
        camera.id.return_value = key
        camera.description.return_value = "USB camera"
    devices.videoInputs.return_value = [first, second, third]
    monkeypatch.setattr(media, "QMediaDevices", devices)
    plugins = {"system": [Camera]}
    scene = Scene(plugins)
    node = scene.add(Camera, QPointF())
    assert node is not None
    picker = scene.node_items[node].fields[node, "device"][0]
    assert isinstance(picker, QComboBox)
    picker.setCurrentIndex(picker.findText("USB camera (2)"))
    picker.textActivated.emit(picker.currentText())
    scene.graph.flush()
    assert node.resolve_device() is second
    saved_graph = json.loads(json.dumps(scene.dump()))

    devices.videoInputs.return_value = [third, second]
    restored = Scene.load(plugins, saved_graph)
    (node,) = restored.graph.nodes
    assert isinstance(node, Camera)
    assert node.resolve_device() is second
    picker = restored.node_items[node].fields[node, "device"][0]
    assert isinstance(picker, QComboBox)
    assert picker.currentText() == "USB camera (1)"
    devices.videoInputs.return_value = [first, third]
    with pytest.raises(ValueError, match="unavailable"):
        node.resolve_device()


@pytest.mark.usefixtures("app")
def test_camera_sends_and_displays_frames_at_the_resized_aspect_ratio(monkeypatch: pytest.MonkeyPatch):
    media = pytest.importorskip("PyQt6.QtMultimedia")
    devices, session, camera = Mock(), Mock(), Mock()
    usb = Mock()
    usb.id.return_value = b"usb"
    usb.description.return_value = "USB camera"
    usb.isNull.return_value = False
    devices.videoInputs.return_value = [usb]
    devices.defaultVideoInput.return_value.isNull.return_value = False
    sink = media.QVideoSink()
    session.camera.return_value = camera
    session.videoSink.return_value = sink
    monkeypatch.setattr(media, "QMediaDevices", devices)
    monkeypatch.setattr(media, "QMediaCaptureSession", lambda: session)
    open_camera = Mock(return_value=camera)
    monkeypatch.setattr(media, "QCamera", open_camera)
    monkeypatch.setattr(media, "QVideoSink", lambda _parent: sink)
    scene = Scene({"system": [Camera]})
    scene.add(Camera, QPointF())
    node = scene.graph.nodes[0]
    assert isinstance(node, Camera)
    item = scene.node_items[node]
    assert item.ports[node, "out"].toolTip() == "Image"
    item.resize(QSize(200, 200))
    scene.graph.play()
    scene.graph.flush()
    scene.refresh()
    session.setVideoSink.assert_called_once_with(sink)
    camera.start.assert_called_once()
    open_camera.assert_called_once_with(devices.defaultVideoInput.return_value, session)
    picker = item.fields[node, "device"][0]
    assert isinstance(picker, QComboBox)
    assert picker.currentText() == "System default"
    picker.setCurrentIndex(picker.findText("USB camera"))
    picker.textActivated.emit("USB camera")
    scene.graph.flush()
    camera.stop.assert_called_once()
    open_camera.assert_called_with(usb, session)
    image = QImage(80, 40, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.red)
    sink.setVideoFrame(media.QVideoFrame(image))
    scene.graph.flush()
    scene.refresh()
    frame = node.sent["out"]
    assert isinstance(frame, QImage)
    assert frame.size() == image.size()
    figure = item.figure
    assert isinstance(figure, ImageView)
    preview = figure.grab().toImage()
    assert preview.pixelColor(100, 10) == QColor(Qt.GlobalColor.black)
    assert preview.pixelColor(100, 100) == QColor(Qt.GlobalColor.red)
    scene.graph.pause()
    assert camera.stop.call_count == 2
    assert node.session is None
    devices.videoInputs.return_value = []
    restored = Scene.load(scene.plugins, scene.dump())
    saved = restored.graph.nodes[0]
    assert isinstance(saved, Camera)
    picker = restored.node_items[saved].fields[saved, "device"][0]
    assert isinstance(picker, QComboBox)
    assert saved.device == b"usb".hex()
    assert "unavailable" in picker.placeholderText()
    errors = []
    restored.graph.failed = errors.append
    restored.graph.play()
    restored.graph.flush()
    assert errors == [f"Camera: Device {saved.device!r} is unavailable."]
    picker.setCurrentIndex(picker.findText("System default"))
    picker.textActivated.emit("System default")
    restored.graph.flush()
    open_camera.assert_called_with(devices.defaultVideoInput.return_value, session)
    restored.graph.pause()


@pytest.mark.usefixtures("app")
def test_image_object_opens_a_file_and_passes_its_pixels_through(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    pixels = QImage(3, 2, QImage.Format.Format_RGB32)
    pixels.fill(Qt.GlobalColor.green)
    path = tmp_path / "sample.png"
    assert pixels.save(str(path))
    scene = Scene({"objects": [Image]})
    scene.add(Image, QPointF())
    scene.add(Image, QPointF(400, 0))
    source, relay = scene.graph.nodes
    scene.graph.connect(source, "out", relay, "value")
    assert scene.graph.resolve(relay, "out").name == "Image"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(path), ""))
    field = scene.node_items[source].fields[source, "value"][0]
    browse = field.findChild(QToolButton)
    assert browse is not None
    browse.click()
    scene.graph.play()
    scene.graph.flush()
    scene.refresh()
    assert relay.sent["out"] == pixels
    figure = scene.node_items[source].figure
    assert isinstance(figure, ImageView)
    assert figure.image == pixels
    scene.graph.pause()


@pytest.mark.parametrize("source", [Video, Resize])
@pytest.mark.usefixtures("app")
def test_video_file_plays_through_a_wire_to_an_image_input(tmp_path: pathlib.Path, source: type[Video | Resize]):
    pytest.importorskip("PyQt6.QtMultimedia")
    path = tmp_path / "black-white.gif"
    # One black pixel, then one white pixel. The GIF shows each for 100 ms.
    screen = bytes.fromhex("01000100800000000000ffffff")
    frame = bytes.fromhex("21f904000a0000002c0000000001000100000202")
    path.write_bytes(b"GIF89a" + screen + frame + b"\x44\x01\0" + frame + b"\x4c\x01\0;")
    scene = Scene({"objects": [Video, Image], "functions.graphics": [Resize]})
    assert scene.find_file_node(path) == (Video, "value")
    for index, kind in enumerate((source, Video, Image)):
        scene.add(kind, QPointF(400 * index, 0))
    node, relay, sink = scene.graph.nodes
    scene.graph.connect(node, "out", relay, "value")
    scene.graph.connect(relay, "out", sink, "value")
    if source is Resize:
        assert isinstance(node, Resize)
        node.width, node.height = 8, 4
    scene.select_file(node, "value", str(path))
    scene.graph.flush()
    scene = Scene.load(scene.plugins, scene.dump())
    node, relay, sink = scene.graph.nodes
    assert isinstance(node, source)
    assert isinstance(relay, Video)
    assert scene.graph.resolve(node, "out").name == "Video"
    assert scene.node_items[node].anchors[node, "out"] is scene.node_items[node].anchors[node, "value"]
    frames = []
    scene.graph.changed = lambda sender, port: (
        frames.append(sender.sent[port]) if sender is sink and port == "out" else None
    )
    scene.graph.play()
    try:
        deadline = time.monotonic() + 4
        while len(frames) < 2 and time.monotonic() < deadline:
            QTest.qWait(10)
        assert [image.pixelColor(0, 0).red() for image in frames] == [0, 255]
        clip = relay.sent["out"]
        assert isinstance(clip, Clip)
        assert clip is node.sent["out"]
        assert clip.path == path
        assert clip.image == frames[-1]
        assert clip.position == pytest.approx(0.1)
        assert relay.player is None
        if source is Resize:
            assert isinstance(node, Resize)
            assert [(image.width(), image.height()) for image in frames] == [(8, 4), (8, 4)]
            still = tmp_path / "still.png"
            frame = clip.image
            assert frame is not None
            assert frame.save(str(still))
            with pytest.raises(ValueError, match="Image -> Video"):
                scene.graph.set_file(node, "value", str(still))
            assert node.files["value"] == str(path)
            assert isinstance(node.value, Clip)
            assert node.value.path == path
            node.width = 3
            scene.graph.flush()
            assert frames[-1].width() == 3
            moved = relay.sent["out"]
            assert isinstance(moved, Clip)
            assert moved.position == clip.position
    finally:
        scene.graph.pause()
    assert node.player is None


@pytest.mark.usefixtures("app")
def test_email_shows_the_password_and_restores_smtp_settings(monkeypatch: pytest.MonkeyPatch):
    window = Window({"outputs": [Email]})
    scene = window.scene
    scene.add(Email, QPointF())
    (node,) = scene.graph.nodes
    assert isinstance(node, Email)
    item = scene.node_items[node]
    settings = {
        "host": "mail.example.org",
        "port": "465",
        "sender": "alerts@example.org",
        "username": "alerts",
        "password": "example-password",
    }
    for name, value in settings.items():
        assert (node, name) in item.ports
        field = item.fields[node, name][0]
        assert isinstance(field, QLineEdit)
        field.setText(value)
        field.returnPressed.emit()
    scene.graph.flush()
    password = item.fields[node, "password"][0]
    assert isinstance(password, QLineEdit)
    assert node.password == settings["password"]
    assert password.displayText() == node.password
    tooltip = Mock()
    monkeypatch.setattr(QToolTip, "showText", tooltip)
    handle = scene.find_handle(node, "password")
    assert handle is not None
    scene.helpEvent(Mock(spec=QGraphicsSceneHelpEvent, scenePos=handle.scenePos, screenPos=QPoint))
    assert node.password in tooltip.call_args.args[1]
    scene.inspect(node, "password", QPoint())
    inspector = scene.inspector
    assert inspector is not None
    assert inspector.caption.text() == f"Text: {node.password}"
    assert inspector.body is None
    inspector.hide()

    saved_graph = json.loads(json.dumps(scene.dump()))
    restored = Scene.load(scene.plugins, saved_graph)
    (reopened,) = restored.graph.nodes
    assert isinstance(reopened, Email)
    assert reopened.host == settings["host"]
    assert reopened.port == 465
    assert reopened.sender == settings["sender"]
    assert reopened.username == settings["username"]
    assert reopened.password == settings["password"]
    window.close()


@pytest.mark.usefixtures("app")
def test_notification_shows_each_delivery(monkeypatch: pytest.MonkeyPatch):
    tray = Mock()
    monkeypatch.setattr(sys.modules[Notification.__module__], "QSystemTrayIcon", lambda _icon: tray)
    scene = Scene({"outputs": [Notification]})
    scene.add(Notification, QPointF())
    node = scene.graph.nodes[0]
    assert isinstance(node, Notification)
    assert set(node.inputs) == {"text"}
    scene.graph.play()
    scene.graph.flush()
    tray.showMessage.assert_not_called()
    for value in ("ready", "ready", 3):
        node.text = value
    scene.graph.flush()
    assert [call.args for call in tray.showMessage.call_args_list] == [
        ("LabDAG", "ready"),
        ("LabDAG", "ready"),
        ("LabDAG", "3"),
    ]
    scene.graph.pause()


@pytest.mark.usefixtures("app")
def test_microphone_shows_live_sound_and_audio_plays_every_block_in_order(monkeypatch: pytest.MonkeyPatch):
    driver = Mock()
    driver.default.hostapi, driver.default.device = 0, (0, 0)
    driver.query_devices.return_value = [
        {"name": "Speaker", "hostapi": 0, "max_output_channels": 1, "max_input_channels": 0}
    ]
    first, second, resumed = Mock(), Mock(), Mock()
    driver.InputStream.side_effect = [first, second, resumed]
    monkeypatch.setitem(sys.modules, "sounddevice", driver)
    scene = Scene({"system": [Microphone], "outputs": [Speakers]})
    scene.add(Microphone, QPointF())
    scene.add(Speakers, QPointF())
    mic, audio = scene.graph.nodes
    assert isinstance(mic, Microphone)
    assert isinstance(audio, Speakers)
    assert mic.outputs["out"].type == SignalType
    assert audio.inputs["sound"].type == SignalType
    assert SignalType.can_accept(ld.Array)
    scene.graph.connect(mic, "out", audio, "sound")
    scene.graph.play()
    scene.graph.flush()
    scene.refresh()
    capture = driver.InputStream.call_args.kwargs
    playback = driver.OutputStream.call_args.kwargs
    assert capture["samplerate"] == playback["samplerate"] == SAMPLE_RATE
    assert capture["blocksize"] == 1024
    mic.block_size = 4
    capture["callback"](np.zeros((1024, 1), np.float32), 1024, None, None)
    scene.graph.flush()
    first.close.assert_called_once()
    assert "out" not in mic.sent
    capture = driver.InputStream.call_args.kwargs
    assert capture["blocksize"] == 4
    buffer = np.zeros((4, 1), np.float32)
    for level in (0.25, 0.75):
        buffer.fill(level)
        capture["callback"](buffer, 4, None, None)
    buffer.fill(0)
    scene.graph.flush()
    scene.refresh()
    chart = scene.node_items[mic].figure
    assert isinstance(chart, Chart)
    np.testing.assert_array_equal(chart.samples, [0.75] * 4)
    played = np.empty((10, 1), np.float32)
    playback["callback"](played, len(played), None, None)
    np.testing.assert_array_equal(played[:, 0], [0.25] * 4 + [0.75] * 4 + [0, 0])
    scene.graph.pause()
    second.close.assert_called_once()
    mic.sample_rate = 24000
    scene.graph.play()
    scene.graph.flush()
    capture = driver.InputStream.call_args.kwargs
    assert capture["blocksize"] == 4
    assert capture["samplerate"] == 24000
    buffer[:, 0] = [0, 0.5, 1, 0.5]
    capture["callback"](buffer, 4, None, None)
    scene.graph.flush()
    sound = audio.sound
    assert sound is not None
    assert sound.sample_rate == 24000
    np.testing.assert_array_equal(sound.samples, buffer[:, 0], strict=True)
    played = np.empty((8, 1), np.float32)
    driver.OutputStream.call_args.kwargs["callback"](played, len(played), None, None)
    np.testing.assert_array_equal(played[::2], buffer)
    scene.graph.remove(mic)
    resumed.close.assert_called_once()
    scene.graph.pause()


@pytest.mark.usefixtures("app")
def test_microphone_recovers_from_invalid_inputs_and_saves_capture_settings(monkeypatch: pytest.MonkeyPatch):
    driver = Mock()
    driver.default.hostapi = 0
    driver.query_devices.return_value = [
        {"name": "Speaker", "hostapi": 0, "max_input_channels": 0},
        {"name": "USB mic", "hostapi": 0, "max_input_channels": 1},
    ]
    monkeypatch.setitem(sys.modules, "sounddevice", driver)
    scene = Scene({"system": [Microphone]})
    scene.add(Microphone, QPointF())
    mic = scene.graph.nodes[0]
    assert isinstance(mic, Microphone)
    errors = []
    scene.graph.failed = errors.append
    mic.block_size = 1.5
    scene.graph.play()
    scene.graph.flush()
    assert errors == ["Microphone: Block size must be a positive whole number."]
    driver.InputStream.assert_not_called()
    mic.block_size = 512
    scene.graph.flush()
    mic.sample_rate = 0
    scene.graph.flush()
    assert errors[-1] == "Microphone: Sample rate must be a positive, finite number."
    driver.InputStream.return_value.close.assert_called_once()
    mic.sample_rate = 44100
    scene.graph.flush()
    picker = scene.node_items[mic].fields[mic, "device"][0]
    assert isinstance(picker, QComboBox)
    assert [picker.itemText(i) for i in range(picker.count())] == ["System default", "USB mic"]
    picker.setCurrentIndex(picker.findText("USB mic"))
    picker.textActivated.emit("USB mic")
    scene.graph.flush()
    assert driver.InputStream.call_args.kwargs["device"] == 1
    assert driver.check_input_settings.call_args.kwargs["device"] == 1
    scene.graph.pause()
    driver.query_devices.return_value.reverse()
    restored = Scene.load(scene.plugins, scene.dump())
    saved = restored.graph.nodes[0]
    assert isinstance(saved, Microphone)
    assert (saved.block_size, saved.sample_rate, saved.device) == (512, 44100, "USB mic")
    restored.graph.play()
    restored.graph.flush()
    capture = driver.InputStream.call_args.kwargs
    assert (capture["blocksize"], capture["samplerate"], capture["device"]) == (512, 44100, 0)
    restored.graph.pause()


@pytest.mark.usefixtures("app")
def test_microphone_rejects_an_unsupported_rate_and_recovers_with_audio_connected(monkeypatch: pytest.MonkeyPatch):
    driver = Mock()
    driver.PortAudioError = RuntimeError
    driver.check_input_settings.side_effect = [None, RuntimeError("Invalid sample rate"), None]
    driver.default.hostapi, driver.default.device = 0, (0, 0)
    driver.query_devices.return_value = [
        {"name": "Speaker", "hostapi": 0, "max_output_channels": 1, "max_input_channels": 0}
    ]
    monkeypatch.setitem(sys.modules, "sounddevice", driver)
    window = Window({"system": [Microphone], "outputs": [Speakers]})
    scene = window.scene
    scene.add(Microphone, QPointF())
    scene.add(Speakers, QPointF(400, 0))
    mic, audio = scene.graph.nodes
    assert isinstance(mic, Microphone)
    window.play_button.setChecked(True)
    scene.graph.flush()
    mic.sample_rate = 1
    scene.graph.flush()
    outlet, inlet = scene.find_handle(mic, "out"), scene.find_handle(audio, "sound")
    assert outlet is not None
    assert inlet is not None
    scene.wire(outlet, inlet)
    scene.graph.flush()
    driver.check_input_settings.assert_called_with(device=None, samplerate=1, channels=1, dtype="float32")
    driver.InputStream.assert_called_once()
    assert mic.stream is None
    message = window.view.message.text.text()
    assert message == "Microphone: Cannot capture at 1 Hz: Invalid sample rate"

    mic.sample_rate = SAMPLE_RATE
    scene.graph.flush()
    samples = np.full((1024, 1), 0.25, np.float32)
    driver.InputStream.call_args.kwargs["callback"](samples, len(samples), None, None)
    scene.graph.flush()
    played = np.empty_like(samples)
    driver.OutputStream.call_args.kwargs["callback"](played, len(played), None, None)
    np.testing.assert_array_equal(played, samples)
    window.close()


@pytest.mark.usefixtures("app")
def test_new_canvas_starts_blank_and_saves_to_a_new_file(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    window = Window({"objects": [Number]})
    original = window.scene
    original.add(Number, QPointF())
    window.play_button.setChecked(True)
    previous = tmp_path / "previous.dag"
    window.write(str(previous))
    saved = previous.read_bytes()
    window.view.scale(2, 2)

    buttons = {button.accessibleName(): button for button in window.findChildren(QToolButton)}
    for name in ("Open", "Save", "New canvas"):
        assert not buttons[name].icon().pixmap(16, 16).isNull()
    buttons["New canvas"].click()
    assert window.scene is window.view.scene()
    assert not window.scene.graph.nodes
    assert not original.graph.is_playing
    assert not window.play_button.isChecked()
    assert window.view.transform().isIdentity()
    assert window.file is None
    assert window.windowTitle() == "LabDAG"

    path = tmp_path / "new.dag"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(path), ""))
    window.save()
    assert json.loads(path.read_text(encoding="utf-8"))["nodes"] == []
    assert previous.read_bytes() == saved


@pytest.mark.usefixtures("app")
def test_autosave_starts_after_the_first_successful_save(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    window = Window({"values": [Number]})
    window.show()
    prompt = Mock(return_value=QMessageBox.StandardButton.Cancel)
    monkeypatch.setattr(QMessageBox, "warning", prompt)
    dialog = Mock(return_value=("", ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", dialog)
    store = Mock(wraps=library.store)
    monkeypatch.setattr("labdag.ui.window.store", store)
    window.scene.add(Number, QPointF())
    QTest.qWait(SETTLE + 100)
    store.assert_not_called()
    dialog.assert_not_called()
    window.save()
    dialog.assert_called_once()
    store.assert_not_called()
    assert window.file is None

    path = tmp_path / "experiment.dag"
    dialog.return_value = (str(path), "")
    window.save()
    assert json.loads(path.read_text()) == window.scene.dump()
    (node,) = window.scene.graph.nodes
    window.scene.send(node, "value", 9.0)
    QTest.qWait(SETTLE + 100)
    assert json.loads(path.read_text())["nodes"][0]["values"] == {"value": 9.0}

    window.create_canvas()
    store.reset_mock()
    dialog.reset_mock()
    window.scene.add(Number, QPointF(100, 100))
    assert window.close()
    assert window.file is None
    store.assert_not_called()
    prompt.assert_not_called()
    dialog.assert_not_called()


@pytest.mark.usefixtures("app")
def test_failed_autosave_keeps_the_graph_open_for_save_as(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    window = Window({"values": [Number]})
    window.adopt(str(tmp_path / "missing" / "graph.dag"))
    scene = window.scene
    scene.add(Number, QPointF())
    window.play_button.setChecked(True)
    window.create_canvas()
    assert not window.close()
    assert window.scene is scene
    assert scene.graph.is_playing
    assert "graph.dag did not save" in window.view.message.text.text()
    path = tmp_path / "recovered.dag"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(path), ""))
    window.save_as()
    assert window.close()
    assert json.loads(path.read_text()) == scene.dump()


def test_saving_before_open_reads_the_saved_canvas(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    window = Window({"values": [Number]})
    window.show()
    app.processEvents()
    path = str(tmp_path / "current.dag")
    scene = window.scene
    scene.add(Number, QPointF())
    window.write(path)
    node = scene.graph.nodes[0]
    field = scene.node_items[node].fields[node, "value"][0]
    assert isinstance(field, QLineEdit)
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "7")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (path, ""))
    prompt = Mock(return_value=QMessageBox.StandardButton.Cancel)
    monkeypatch.setattr(QMessageBox, "warning", prompt)
    window.open()
    assert window.scene is not scene
    opened = window.scene.graph.nodes[0]
    assert isinstance(opened, Number)
    assert opened.value == 7
    assert window.close()
    prompt.assert_not_called()


@pytest.mark.usefixtures("app")
def test_open_replaces_the_scene_only_after_the_file_loads(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    window = Window({"objects": [Number]})
    original = window.scene
    original.add(Number, QPointF(10, 20))
    window.play_button.setChecked(True)
    node = original.graph.nodes[0]
    assert isinstance(node, Number)
    node.value = 7.0
    original.graph.flush()
    path = tmp_path / "new.dag"
    previous = tmp_path / "previous.dag"
    window.adopt(str(previous))
    window.save()
    saved_graph = json.loads(previous.read_text(encoding="utf-8"))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(path), ""))
    broken = json.loads(previous.read_text(encoding="utf-8"))
    broken["nodes"].append(broken["nodes"][0] | {"position": ["invalid", 20]})
    path.write_text(json.dumps(broken), encoding="utf-8")
    window.open()
    assert window.scene is original
    assert original.graph.is_playing
    assert window.file == str(previous)
    assert original.dump() == saved_graph
    assert window.view.message.text.text()

    path.write_text(json.dumps(saved_graph), encoding="utf-8")
    buttons = window.findChildren(QToolButton)
    next(button for button in buttons if button.accessibleName() == "Open").click()
    assert window.file == str(path)
    assert window.scene is window.view.scene()
    assert window.scene is not original
    assert not window.play_button.isChecked()
    assert not original.graph.is_playing
    assert window.scene.dump() == saved_graph
    menu = window.findChild(QMenuBar)
    menu.actions()[0].menu().actions()[0].trigger()
    assert len(window.scene.graph.nodes) == 2


def test_open_starts_at_normal_zoom(app: QApplication, tmp_path: pathlib.Path):
    window = Window({"values": [Number]})
    window.resize(900, 600)
    window.show()
    app.processEvents()
    for x in (-8000, 8000):
        window.scene.add(Number, QPointF(x, 4000))
    path = str(tmp_path / "distant.dag")
    window.write(path)
    window.view.scale(3, 3)
    window.load(path)
    assert window.view.transform().isIdentity()
    window.close()


class LevelMeter(ld.Node[QLabel]):
    KIND = "test.levelmeter"
    trigger = ld.In(ld.Trigger, place="header")
    levels = ld.Stack(value=ld.In(ld.Number))

    def start(self):
        self.fired = 0

    def update(self, ports: set[str]):
        self.fired += "trigger" in ports

    def make_figure(self) -> QLabel:
        return QLabel()

    def draw(self, figure: QLabel):
        figure.setText(str(getattr(self, "fired", "")))


def test_menu_shows_the_other_plugins_on_a_second_line(app: QApplication):
    window = Window(
        {
            "values": [Number],
            "ponemah": [LevelMeter],
            "functions.signals": [Gain],
            "functions.graphics": [Resize],
        }
    )
    window.show()
    app.processEvents()
    defaults, others = window.findChildren(QMenuBar)
    values, functions = defaults.actions()
    assert [values.text(), functions.text()] == ["Values", "Functions"]
    functions_menu = functions.menu()
    assert functions_menu is not None
    assert [action.text() for action in functions_menu.actions()] == ["Graphics", "Signals"]
    assert [action.text() for action in others.actions()] == ["Ponemah"]
    assert defaults.geometry().bottom() < others.mapTo(window, others.rect().topLeft()).y()
    # The second line stays for the button that manages plugins.
    _, empty = Window({"values": [Number]}).findChildren(QMenuBar)
    assert empty.actions() == []


@pytest.mark.usefixtures("app")
def test_nested_plugin_menus_create_and_reuse_parents():
    window = Window({"lab.sensors.pressure": [Number], "lab.sensors": [LevelMeter]})
    _, plugins = window.findChildren(QMenuBar)
    (lab,) = plugins.actions()
    lab_menu = lab.menu()
    assert lab_menu is not None
    (sensors,) = lab_menu.actions()
    sensors_menu = sensors.menu()
    assert sensors_menu is not None
    meter, pressure = sensors_menu.actions()
    assert [lab.text(), sensors.text(), pressure.text()] == ["Lab", "Sensors", "Pressure"]
    assert meter.data() is LevelMeter
    pressure_menu = pressure.menu()
    assert pressure_menu is not None
    (number,) = pressure_menu.actions()
    number.trigger()
    assert isinstance(window.scene.graph.nodes[0], Number)


@pytest.mark.usefixtures("app")
def test_plugin_menu_preserves_brand_names():
    window = Window({"MouseLite": [MouseLite], "MyPlugin": []})
    _, plugins = window.findChildren(QMenuBar)
    actions = plugins.actions()
    assert [action.text() for action in actions] == ["MouseLite", "MyPlugin"]
    brand_menu = actions[0].menu()
    assert brand_menu is not None
    (mouse_lite,) = brand_menu.actions()
    assert mouse_lite.text() == "MouseLite"
    assert mouse_lite.data() is MouseLite


@pytest.mark.usefixtures("app")
def test_figure_draw_error_preserves_the_scene_and_recovers():
    scene = Scene({"figures": [figures.LinePlot]})
    errors = []
    scene.failed.connect(errors.append)
    plot = scene.add(figures.LinePlot, QPointF())
    assert plot is not None
    scene.graph.play()
    plot.series[0].y = np.array(["low", "high"])
    scene.graph.flush()
    scene.refresh()
    assert {(plot, "update"), (plot, "draw")} <= scene.graph.copy_failures().keys()
    scene.place(plot, QPointF())
    assert len(errors) == 2
    plot.series[0].y = np.array([1.0, 2.0])
    scene.graph.flush()
    scene.refresh()
    assert not scene.graph.copy_failures()
    figure = scene.node_items[plot].figure
    assert isinstance(figure, chart_module.FigureView)
    series = figure.args[1]
    assert isinstance(series, list)
    np.testing.assert_array_equal(series[0].values, plot.series[0].y)
    scene.graph.pause()
    scene.deleteLater()


def test_textfield_corner_resizes_the_text_field_and_keeps_its_size(app: QApplication):
    plugins = {"values": [Textfield]}
    window = Window(plugins)
    window.resize(900, 600)
    window.show()
    scene, view = window.scene, window.view
    scene.add(Textfield, QPointF())
    (node,) = scene.graph.nodes
    scene.send(node, "text", "Trial one\nTrial two")
    item = scene.node_items[node]
    assert item.title.text() == "Textfield"
    view.centerOn(item)
    app.processEvents()
    field = item.fields[node, "text"][0]
    original = field.size()
    corner = item.corner
    assert corner is not None
    start = view.mapFromScene(corner.mapToScene(QPointF(-6, -6)))
    end = start + QPoint(90, 50)
    left = Qt.MouseButton.LeftButton
    QTest.mousePress(view.viewport(), left, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), left, pos=end)
    size = field.size()
    assert size.width() > original.width()
    assert size.height() > original.height()
    scene.undo()
    assert scene.node_items[node].fields[node, "text"][0].size() == original
    scene.redo()
    restored = Scene.load(plugins, scene.dump())
    (copy,) = restored.graph.nodes
    field = restored.node_items[copy].fields[copy, "text"][0]
    assert isinstance(field, TextBox)
    assert field.size() == size
    assert field.toPlainText() == "Trial one\nTrial two"
    restored.deleteLater()
    window.close()


@pytest.mark.usefixtures("app")
def test_figure_keeps_its_size_and_shows_the_node_after_each_update():
    window = Window({"figures": [LevelMeter]})
    scene = window.scene
    scene.add(LevelMeter, QPointF(0, 0))
    meter = scene.graph.nodes[0]
    bar = window.findChild(QMenuBar)
    assert bar is not None
    figures_menu = bar.actions()[0].menu()
    assert figures_menu is not None
    assert figures_menu.actions()[0].text() == "Level Meter"
    width = scene.node_items[meter].boundingRect().width()
    scene.node_items[meter].resize(QSize(400, 300))
    assert scene.node_items[meter].boundingRect().width() > width
    scene.push(meter, "levels")
    QTest.qWait(20)
    item = scene.node_items[meter]
    label = item.figure
    assert isinstance(label, QLabel)
    assert label.size() == QSize(400, 300)
    assert scene.dump()["nodes"][0]["size"] == [400, 300]
    window.play_button.setChecked(True)
    fire = item.top.findChild(QToolButton)
    assert fire is not None
    fire.click()
    scene.graph.flush()
    scene.refresh()
    assert label.text() == "1"
    scene.graph.pause()


@pytest.mark.usefixtures("app")
def test_node_keeps_its_style_and_snaps_to_the_grid():
    plugins = {"figures": [LevelMeter]}
    window = Window(plugins)
    scene = window.scene
    scene.add(LevelMeter, QPointF(0, 0))
    meter = scene.graph.nodes[0]
    title = scene.node_items[meter].title
    title.edit()
    title.setText("Levels")
    title.finish()
    scene.styles[meter]["color"] = "#2e7d32"
    QTest.qWait(20)
    assert scene.node_items[meter].title.text() == "Levels"
    saved_graph = scene.dump()
    assert saved_graph["nodes"][0]["title"] == "Levels"
    assert saved_graph["nodes"][0]["color"] == "#2e7d32"
    restored = Scene.load(plugins, saved_graph)
    item = restored.node_items[restored.graph.nodes[0]]
    assert item.title.text() == "Levels"
    color = item.color
    assert color is not None
    assert color.name() == "#2e7d32"
    scene.node_items[meter].setPos(QPointF(37, 61))
    assert scene.node_items[meter].pos() == QPointF(25, 50)
    window.view.snap_button.click()
    scene.node_items[meter].setPos(QPointF(37, 61))
    assert scene.node_items[meter].pos() == QPointF(37, 61)


@pytest.mark.usefixtures("app")
def test_copy_and_paste_add_the_selected_nodes_with_their_wires():
    window = Window({"values": [Number], "figures": [LevelMeter]})
    scene = window.scene
    scene.add(Number, QPointF(0, 0))
    scene.add(LevelMeter, QPointF(300, 0))
    scene.add(Number, QPointF(0, 300))
    first, meter, other = scene.graph.nodes
    assert isinstance(first, Number)
    first.value = 7.0
    scene.graph.flush()
    scene.styles[meter]["title"] = "Levels"
    for node in (first, meter):
        scene.node_items[node].setSelected(True)
    scene.copy()
    scene.paste()
    copies = scene.graph.nodes[3:]
    assert [type(node) for node in copies] == [Number, LevelMeter]
    first_copy = copies[0]
    assert isinstance(first_copy, Number)
    assert first_copy.value == 7.0
    selected = scene.selectedItems()
    list_selected_nodes = [item.node for item in selected if isinstance(item, NodeItem)]
    assert len(list_selected_nodes) == len(selected)
    assert list_selected_nodes == copies or len(selected) == 2
    assert scene.node_items[copies[1]].pos() == QPointF(350, 50)
    assert scene.styles[copies[1]] == {"title": "Levels"}
    assert not scene.node_items[other].isSelected()
    scene.pop(meter, "levels", 0)
    QTest.qWait(20)
    Window({"values": [Number], "figures": [LevelMeter]}).scene.paste()
    scene.paste()
    assert len(scene.graph.nodes) == 7
    assert scene.graph.nodes[-1].stacks == {"levels": [0]}


class Relay(ld.Node):
    KIND = "test.relay"
    value = ld.In(ld.Number)
    out = ld.Out(ld.Number)


@pytest.mark.usefixtures("app")
def test_plugin_can_name_a_trigger_output_trigger():
    class Pulse(ld.Node):
        trigger = ld.Out(ld.Trigger)

    scene = Scene({"events": [Pulse, Button]})
    scene.add(Pulse, QPointF())
    scene.add(Button, QPointF(500, 0))
    pulse, button = scene.graph.nodes
    assert isinstance(pulse, Pulse)
    assert scene.node_items[pulse].starter is None
    outlet, inlet = scene.find_handle(pulse, "trigger"), scene.find_handle(button, "value")
    assert outlet is not None
    assert inlet is not None
    scene.wire(outlet, inlet)
    scene.graph.play()
    pulse.trigger = True
    scene.graph.flush()
    assert button.sent["out"]
    scene.graph.pause()


def test_dragged_wire_keeps_its_input_until_the_replacement_is_valid(app: QApplication):
    scene = Scene({"values": [Relay, Bool]})
    for column, kind in enumerate((Relay, Relay, Bool, Relay)):
        scene.add(kind, QPointF(500 * column, 0))
    source, first, incompatible, last = scene.graph.nodes
    assert isinstance(source, Relay)
    assert isinstance(first, Relay)
    assert isinstance(last, Relay)
    scene.graph.connect(source, "out", first, "value")
    scene.graph.play()
    source.out = 17
    scene.graph.flush()
    scene.sync_canvas()
    errors, edits = [], []
    scene.failed.connect(errors.append)
    scene.edited.connect(lambda: edits.append(True))

    def drag(node: Node, position: QPointF):
        handle = scene.find_handle(node, "value")
        assert handle is not None
        handle.mousePressEvent(None)
        handle.mouseReleaseEvent(Mock(spec=QGraphicsSceneMouseEvent, scenePos=lambda: position))
        app.processEvents()

    def handle_position(node: Node, port: str) -> QPointF:
        handle = scene.find_handle(node, port)
        assert handle is not None
        return handle.scenePos()

    drag(first, handle_position(incompatible, "value"))
    drag(first, handle_position(source, "value"))
    drag(first, handle_position(last, "out"))
    assert len(errors) == 2
    assert not edits
    assert scene.graph.wires == [(source, "out", first, "value")]
    assert first.value == 17
    drag(first, handle_position(last, "value"))
    assert scene.graph.wires == [(source, "out", last, "value")]
    assert last.value == 17
    drag(last, QPointF(0, -1000))
    assert not scene.graph.wires
    assert len(edits) == 2
    scene.graph.pause()


def test_background_drop_preserves_a_wire_required_by_a_downstream_input(app: QApplication):
    class Forward(ld.Node):
        pulse = ld.In(ld.Trigger)
        out = ld.Out(ld.Any, like="pulse")

    class Sink(ld.Node):
        value = ld.In(ld.DataType("Pulse only", takes=(ld.Trigger,)))

    scene = Scene({"events": [Bool, Button, Forward, Sink]})
    for column, kind in enumerate((Bool, Button, Forward, Sink)):
        scene.add(kind, QPointF(500 * column, 0))
    switch, button, forward, sink = scene.graph.nodes
    scene.graph.connect(switch, "out", forward, "pulse")
    scene.graph.connect(button, "out", forward, "pulse")
    scene.graph.connect(forward, "out", sink, "value")
    scene.sync_canvas()
    before = list(scene.graph.wires)
    errors, edits = [], []
    scene.failed.connect(errors.append)
    scene.edited.connect(lambda: edits.append(True))

    handle = scene.find_handle(forward, "pulse")
    assert handle is not None
    handle.mousePressEvent(None)
    handle.mouseReleaseEvent(Mock(spec=QGraphicsSceneMouseEvent, scenePos=lambda: QPointF(0, -1000)))
    app.processEvents()
    assert errors == ["Bool -> Pulse only input mismatch"]
    assert not edits
    assert scene.graph.wires == before
    assert all(scene.wire_items[wire].isVisible() for wire in before)


@pytest.mark.parametrize("dispose", ["clear", "delete"])
@pytest.mark.usefixtures("app")
def test_value_runs_dashes_on_its_wire_until_the_lap_ends_or_the_wires_change(dispose: str):
    scene = Scene({"values": [Bool]})
    scene.add(Bool, QPointF())
    scene.add(Bool, QPointF(300, 0))
    source, sink = scene.graph.nodes
    assert isinstance(source, Bool)
    scene.graph.connect(source, "out", sink, "value")
    scene.sync_canvas()
    (wire_item,) = scene.wire_items.values()
    scene.graph.play()
    scene.graph.flush()
    scene.refresh()
    wire_item.flow_end = 0.0
    scene.flow()
    scene.refresh_timer.stop()
    assert wire_item.dash is None
    assert not scene.flowing
    assert not scene.flow_timer.isActive()

    source.value = True
    scene.graph.flush()
    assert scene.refresh_timer.isActive()
    scene.refresh()
    assert wire_item.dash is not None
    assert scene.flowing == {wire_item}
    assert scene.flow_timer.isActive()
    lap_end = wire_item.flow_end
    assert wire_item.flow(lap_end - 0.01)
    assert not wire_item.flow(lap_end)

    source.value = False
    scene.graph.flush()
    scene.refresh()
    assert wire_item.flow_end > lap_end
    assert wire_item.dash is not None

    scene.sync_canvas()
    assert not scene.flowing
    assert next(iter(scene.wire_items.values())).dash is None

    source.value = True
    scene.graph.flush()
    scene.refresh()
    (wire_item,) = scene.wire_items.values()
    flow_timer = scene.flow_timer
    assert scene.flowing == {wire_item}
    assert flow_timer.isActive()
    if dispose == "clear":
        scene.clear()
        assert not flow_timer.isActive()
        assert not scene.flowing
        scene.flow()
        scene.refresh()
    else:
        scene.deleteLater()
        QCoreApplication.sendPostedEvents(scene, QEvent.Type.DeferredDelete)
        assert sip.isdeleted(flow_timer)
    assert sip.isdeleted(wire_item)


@pytest.mark.usefixtures("app")
def test_standard_graphics_view_paints_node_widgets(monkeypatch: pytest.MonkeyPatch):
    scene = Scene({"values": [Bool]})
    scene.add(Bool, QPointF())
    view = QGraphicsView(scene)
    item = next(iter(scene.node_items.values()))
    painted = Mock(wraps=item.panel_widget.paintEvent)
    monkeypatch.setattr(item.panel_widget, "paintEvent", painted)
    view.centerOn(item)
    view.show()
    viewport = view.viewport()
    assert viewport is not None
    viewport.grab()
    assert painted.called
    view.close()


@pytest.mark.usefixtures("app")
def test_disconnecting_a_refused_wire_refreshes_the_outline():
    class Level(ld.Node):
        value = ld.In(ld.Number, 0, low=0)
        out = ld.Out(ld.Number)

    scene = Scene({"values": [Level]})
    source = scene.add(Level, QPointF())
    sink = scene.add(Level, QPointF(300, 0))
    assert source is not None
    assert sink is not None
    scene.graph.connect(source, "out", sink, "value")
    scene.graph.play()
    source.out = -1
    scene.graph.flush()
    scene.refresh()
    scene.refresh_timer.stop()
    assert sink in scene.failed_elements
    scene.graph.disconnect(source, "out", sink, "value")
    assert scene.refresh_timer.isActive()
    QTest.qWait(80)
    assert sink not in scene.failed_elements


@pytest.mark.usefixtures("app")
def test_dash_step_paints_the_wires_and_leaves_the_nodes(monkeypatch: pytest.MonkeyPatch):
    window = Window({"values": [Bool]})
    window.resize(900, 600)
    window.show()
    scene = window.scene
    scene.add(Bool, QPointF())
    scene.add(Bool, QPointF(300, 120))
    source, sink = scene.graph.nodes
    assert isinstance(source, Bool)
    scene.graph.connect(source, "out", sink, "value")
    scene.sync_canvas()
    (wire_item,) = scene.wire_items.values()
    scene.graph.play()
    source.value = True
    scene.graph.flush()
    scene.refresh()
    QTest.qWait(20)
    painted = []
    for kind in (NodeItem, Port, Panel, WireItem):
        paint = kind.paint
        monkeypatch.setattr(
            kind,
            "paint",
            lambda self, *args, kind=kind, paint=paint: (
                painted.append((kind, getattr(self, "dash", None))),
                paint(self, *args),
            )[1],
        )

    scene.flow()
    assert [kind for kind, _ in painted] == [WireItem]
    assert painted[0][1] is not None

    painted.clear()
    wire_item.flow_end = 0.0
    scene.flow()
    QTest.qWait(20)
    assert (WireItem, None) in painted
    assert (NodeItem, None) in painted
    window.close()


@pytest.mark.usefixtures("app")
def test_dash_step_after_a_move_paints_the_place_that_the_node_left(monkeypatch: pytest.MonkeyPatch):
    window = Window({"values": [Bool]})
    window.resize(900, 600)
    window.show()
    scene, view = window.scene, window.view
    scene.add(Bool, QPointF())
    scene.add(Bool, QPointF(150, 50))
    source, sink = scene.graph.nodes
    assert isinstance(source, Bool)
    scene.graph.connect(source, "out", sink, "value")
    scene.sync_canvas()
    scene.graph.play()
    source.value = True
    scene.graph.flush()
    scene.refresh()
    QTest.qWait(20)
    item = scene.node_items[sink]
    left = QRegion(view.mapFromScene(item.sceneBoundingRect()).boundingRect())
    left &= view.viewport_widget.rect()
    assert not left.isEmpty()
    paint = type(view).paintEvent
    painted = []
    monkeypatch.setattr(
        type(view),
        "paintEvent",
        lambda self, event: (painted.append(QRegion(event.region())), paint(self, event))[1],
    )

    item.setPos(item.pos() + QPointF(0, -150))
    scene.flow()
    QTest.qWait(20)
    for region in painted:
        left -= region
    assert painted
    assert left.isEmpty()
    window.close()


def test_flip_moves_ports_and_wires_and_survives_collapse_and_reload(app: QApplication):
    window = Window({"values": [Relay]})
    window.resize(1000, 500)
    window.show()
    scene, view = window.scene, window.view
    for x in (0, 500):
        scene.add(Relay, QPointF(x, 0))
    view.centerOn(350, 0)
    app.processEvents()
    source, target = scene.graph.nodes
    item = scene.node_items[target]
    left = Qt.MouseButton.LeftButton
    button = item.proxy.subWidgetRect(item.flipper).center()
    QTest.mouseClick(view.viewport(), left, pos=view.mapFromScene(item.proxy.mapToScene(button)))
    output = scene.find_handle(source, "out")
    inlet = scene.find_handle(target, "value")
    target_output = scene.find_handle(target, "out")
    assert output is not None
    assert inlet is not None
    assert target_output is not None
    assert inlet.x() == item.proxy.rect().width()
    assert target_output.x() == 0
    QTest.mousePress(view.viewport(), left, pos=view.mapFromScene(inlet.scenePos()))
    QTest.mouseMove(view.viewport(), view.mapFromScene(output.scenePos()))
    preview = inlet.wire_item.path()
    assert preview.currentPosition() == inlet.scenePos()
    assert preview.elementAt(2).x > inlet.scenePos().x()
    QTest.mouseRelease(view.viewport(), left, pos=view.mapFromScene(output.scenePos()))
    app.processEvents()
    (wire_item,) = scene.wire_items.values()
    path = wire_item.path()
    assert path.elementAt(1).x > output.scenePos().x()
    assert path.elementAt(2).x > inlet.scenePos().x()
    assert path.currentPosition() == inlet.scenePos()

    scene.node_items[source].flipper.click()
    assert output.x() == 0
    assert wire_item.path().elementAt(1).x < output.scenePos().x()
    item.minimizer.click()
    app.processEvents()
    restored = Scene.load(scene.plugins, scene.dump())
    source, target = restored.graph.nodes
    (wire_item,) = restored.wire_items.values()
    item = restored.node_items[target]
    restored_inlet = wire_item.target
    assert restored_inlet is not None
    assert item.is_minimized
    assert item.flipper.isChecked()
    assert wire_item.source.x() == 0
    assert restored_inlet.pos() == item.stubs[False].pos()
    assert item.stubs[True].x() == 0
    assert item.stubs[False].x() == item.proxy.rect().width()
    item.flipper.click()
    assert restored_inlet.x() == item.stubs[False].x() == 0
    assert item.stubs[True].x() == item.proxy.rect().width()
    assert wire_item.path().elementAt(2).x < restored_inlet.scenePos().x()
    assert restored.graph.wires == [(source, "out", target, "value")]
    window.close()


def require_crossing(wire_item: WireItem, stroke: QLineF) -> tuple[int, QPointF]:
    """Returns the place of a tie on the wire and the point where the stroke crosses the wire.

    Raises AssertionError when the stroke misses the wire.
    """
    hit = wire_item.find_crossing(stroke)
    assert hit is not None
    return hit


@pytest.mark.parametrize("should_use_button", [False, True], ids=["z-drag", "button"])
def test_zip_tie_gesture_move_save_and_delete(
    *, app: QApplication, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, should_use_button: bool
):
    touchpad = Mock(return_value=True)
    monkeypatch.setattr("labdag.ui.view.set_max_touchpad_sensitivity", touchpad)
    window = Window({"values": [Relay]})
    window.resize(900, 600)
    window.show()
    view, scene = window.view, window.scene
    for x, y in [(-350, -100), (-350, 50), (150, -100), (150, 50)]:
        scene.add(Relay, QPointF(x, y))
    for source, target in zip(scene.graph.nodes[:2], scene.graph.nodes[2:], strict=True):
        scene.graph.connect(source, "out", target, "value")
    scene.sync_canvas()
    view.centerOn(0, 0)
    app.processEvents()
    wires = scene.graph.wires.copy()
    centers = [wire_item.path().pointAtPercent(0.5) for wire_item in scene.wire_items.values()]
    start = view.mapFromScene(centers[0] - QPointF(0, 15))
    end = view.mapFromScene(centers[1] + QPointF(0, 15))
    left = Qt.MouseButton.LeftButton

    window.play_button.setFocus()
    keyboard = window.windowHandle()
    QTest.keyPress(keyboard, Qt.Key.Key_Z)
    assert view.tie_button.isChecked()
    QTest.mousePress(view.viewport(), left, pos=start)
    QTest.mouseRelease(view.viewport(), left, pos=view.mapFromScene(centers[0] + QPointF(0, 15)))
    assert not scene.ties
    assert view.tie_button.isChecked()
    QTest.keyRelease(keyboard, Qt.Key.Key_Z)
    assert not view.tie_button.isChecked()
    assert touchpad.call_args_list == [call(True), call(False)]
    touchpad.reset_mock()

    if should_use_button:
        assert view.tie_button.geometry().bottom() < view.snap_button.geometry().top()
        QTest.mouseClick(view.tie_button, left)
    else:
        source = scene.graph.nodes[0]
        field = scene.node_items[source].fields[source, "value"][0]
        assert isinstance(field, QLineEdit)
        view.setFocus()
        proxy = field.window().graphicsProxyWidget()
        assert proxy is not None
        proxy.setFocus()
        field.setFocus()
        original = field.text()
        QTest.mouseMove(view.viewport(), start)
        states = []
        view.tie_button.toggled.connect(states.append)
        QTest.keyPress(keyboard, Qt.Key.Key_Z)
        assert view.tie_button.isChecked()
    QTest.mousePress(view.viewport(), left, pos=start)
    if not should_use_button:
        for _ in range(8):
            for kind in (QEvent.Type.KeyRelease, QEvent.Type.KeyPress):
                repeat = QKeyEvent(kind, Qt.Key.Key_Z, Qt.KeyboardModifier.NoModifier, "z", True)
                QCoreApplication.sendEvent(keyboard, repeat)
        assert states == [True]
        assert field.text() == original
    QTest.mouseMove(view.viewport(), end)
    assert list(view.hits) == wires
    QTest.mouseRelease(view.viewport(), left, pos=end)
    if not should_use_button:
        assert view.tie_button.isChecked()
        QTest.keyRelease(keyboard, Qt.Key.Key_Z)
        assert states == [True, False]
    (tie,) = scene.ties
    assert list(tie.wires) == wires
    assert not view.tie_button.isChecked()
    assert touchpad.call_args_list == [call(True), call(False)]
    initial = tie.pos()
    destination = initial + QPointF(32, 48)
    QTest.mousePress(view.viewport(), left, pos=view.mapFromScene(initial))
    QTest.mouseMove(view.viewport(), view.mapFromScene(destination))
    QTest.mouseRelease(view.viewport(), left, pos=view.mapFromScene(destination))
    assert tie.pos() == destination
    for wire, (_, guide) in tie.list_guides():
        wire_item = scene.wire_items[wire]
        assert wire_item.sections[0][1].currentPosition() == guide
        x = guide.x() - 12
        _, crossing_point = require_crossing(wire_item, QLineF(x, guide.y() - 1, x, guide.y() + 1))
        assert crossing_point.y() == pytest.approx(guide.y())
    path = tmp_path / "ties.dag"
    window.write(str(path))
    saved_graph = scene.dump()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(path), ""))
    window.open()
    scene = window.scene
    assert scene.dump() == saved_graph
    (tie,) = scene.ties
    assert tie.pos() == destination
    assert list(tie.wires) == scene.graph.wires
    QTest.mouseClick(view.viewport(), left, pos=view.mapFromScene(destination))
    QTest.keyClick(view, Qt.Key.Key_Delete)
    assert not scene.ties
    assert len(scene.wire_items) == 2
    assert scene.dump()["wires"] == saved_graph["wires"]
    QTest.keyClick(view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert scene.dump() == saved_graph
    window.close()


def test_tie_shortcut_respects_text_edits_and_button_clicks(app: QApplication):
    window = Window({"values": [Relay]})
    window.scene.add(Relay, QPointF())
    window.show()
    app.processEvents()
    view = window.view
    view.setFocus()
    keyboard = window.windowHandle()
    title = next(iter(window.scene.node_items.values())).title
    title.edit()
    proxy = title.window().graphicsProxyWidget()
    assert proxy is not None
    position = proxy.mapToScene(proxy.subWidgetRect(title).center())
    view.centerOn(position)
    QTest.mouseMove(view.viewport(), view.mapFromScene(position))
    QTest.keyPress(keyboard, Qt.Key.Key_Z)
    assert title.text() == "z"
    assert not view.tie_button.isChecked()
    QTest.keyRelease(keyboard, Qt.Key.Key_Z)
    title.setReadOnly(True)
    QTest.keyPress(keyboard, Qt.Key.Key_Z)
    assert view.tie_button.isChecked()
    QTest.keyRelease(keyboard, Qt.Key.Key_Z)
    assert not view.tie_button.isChecked()

    QTest.mouseClick(view.tie_button, Qt.MouseButton.LeftButton)
    QTest.keyClick(keyboard, Qt.Key.Key_Z)
    assert view.tie_button.isChecked()
    QTest.keyClick(keyboard, Qt.Key.Key_Escape)
    assert not view.tie_button.isChecked()
    window.close()


@pytest.mark.parametrize("direction", [1, -1], ids=["right", "left"])
@pytest.mark.usefixtures("app")
def test_wires_from_one_port_run_parallel_to_the_first_tie(monkeypatch: pytest.MonkeyPatch, direction: int):
    scene = Scene({"values": [Relay]})
    for x, y in [(0, 0), (500, -100), (500, 100)]:
        scene.add(Relay, QPointF(direction * x, y))
        if direction < 0:
            scene.node_items[scene.graph.nodes[-1]].flipper.click()
    source, upper, lower = scene.graph.nodes
    for target in (upper, lower):
        scene.graph.connect(source, "out", target, "value")
    scene.sync_canvas()
    start = scene.node_items[source].ports[source, "out"].scenePos()
    x = start.x() + direction * 80
    stroke = QLineF(x, -500, x, 500)
    scene.tie_wires({wire: require_crossing(wire_item, stroke) for wire, wire_item in scene.wire_items.items()})
    (tie,) = scene.ties
    for dy in (2.5, -60):
        tie.setPos(x, start.y() + dy)
        for distance in (8, 20, 40, 70):
            x_sample = start.x() + direction * distance
            sample = QLineF(x_sample, -500, x_sample, 500)
            heights = [require_crossing(scene.wire_items[wire], sample)[1].y() for wire in tie.wires]
            assert heights[1] - heights[0] == pytest.approx(SPACING)

    moved, still = scene.wire_items.values()
    draw = Mock(wraps=still.draw)
    monkeypatch.setattr(still, "draw", draw)
    scene.node_items[upper].moveBy(100, 50)
    draw.assert_not_called()
    moved_inlet = moved.target
    assert moved_inlet is not None
    assert moved.path().currentPosition() == moved_inlet.scenePos()
    path = moved.path()
    scene.trace()
    assert moved.path() == path


@pytest.mark.usefixtures("app")
def test_ties_follow_wires_through_chips_rewire_and_undo():
    scene = Scene({"values": [Relay]})
    for x, y in [(0, 0), (500, -100), (500, 100)]:
        scene.add(Relay, QPointF(x, y))
    source, upper, lower = scene.graph.nodes
    for target in (upper, lower):
        scene.graph.connect(source, "out", target, "value")
    scene.sync_canvas()
    wire_item = next(iter(scene.wire_items.values()))
    inlet = wire_item.target
    assert inlet is not None
    start, end = wire_item.source.scenePos().x(), inlet.scenePos().x()
    for fraction in (0.7, 0.3):
        x = start + fraction * (end - start)
        stroke = QLineF(x, -500, x, 500)
        scene.tie_wires({wire: require_crossing(wire_item, stroke) for wire, wire_item in scene.wire_items.items()})
    later, earlier = scene.ties
    assert set(later.wires.values()) == {1}
    assert set(earlier.wires.values()) == {0}
    chip = scene.create_chip(scene.graph.nodes, None)
    assert all(tie.level is chip and not tie.isVisible() for tie in scene.ties)
    scene.enter(chip)
    assert all(tie.isVisible() for tie in scene.ties)
    saved_graph = scene.dump()
    scene.node_items[lower].setSelected(True)
    scene.delete()
    assert not scene.ties
    scene.undo()
    assert scene.dump() == saved_graph
    scene.enter(None)
    scene.node_items[chip].setSelected(True)
    scene.copy()
    scene.paste()
    pasted = scene.selectedItems()[0]
    assert isinstance(pasted, NodeItem)
    copy = pasted.node
    assert isinstance(copy, Chip)
    scene.enter(copy)
    assert [tie.level for tie in scene.ties if tie.isVisible()] == [copy, copy]
    restored = Scene.load(scene.plugins, scene.dump())
    assert restored.dump() == scene.dump()


@pytest.mark.usefixtures("app")
def test_undo_takes_back_each_edit_latest_first_and_redo_makes_it_again():
    window = Window({"values": [Relay], "figures": [LevelMeter]})
    window.show()
    scene = window.scene
    scene.add(Relay, QPointF(0, 0))
    scene.add(LevelMeter, QPointF(300, 0))
    relay, meter = scene.graph.nodes
    assert isinstance(meter, LevelMeter)
    scene.push(meter, "levels")
    QTest.qWait(20)
    wire = (relay, "out", meter, "levels.1.value")
    outlet, inlet = scene.find_handle(relay, "out"), scene.find_handle(meter, "levels.1.value")
    assert outlet is not None
    assert inlet is not None
    scene.wire(outlet, inlet)
    scene.send(meter, "levels.0.value", 4.0)
    scene.rename(relay, "Feed")
    scene.graph.flush()
    QTest.qWait(20)

    def undo():
        QTest.keyClick(window.view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        scene.graph.flush()

    def redo():
        held = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
        QTest.keyClick(window.view, Qt.Key.Key_Z, held)
        scene.graph.flush()

    def remove(place: int):
        buttons = scene.node_items[meter].panel_widget.findChildren(QToolButton)
        [button for button in buttons if button.accessibleName() == "Remove entry"][place].click()
        QTest.qWait(20)

    remove(0)
    remove(0)
    assert meter.stacks == {"levels": []}
    assert not scene.graph.wires
    assert not scene.wire_items
    scene.node_items[relay].setPos(QPointF(50, 75))
    scene.node_items[relay].setSelected(True)
    QTest.keyClick(window.view, Qt.Key.Key_Backspace)
    assert scene.graph.nodes == [meter]
    undo()
    item = scene.node_items[relay]
    assert scene.graph.nodes == [meter, relay]
    assert scene.selectedItems() == [item]
    assert item.pos() == QPointF(50, 75)
    assert item.title.text() == "Feed"
    assert not scene.graph.wires
    undo()
    assert meter.stacks == {"levels": [1]}
    assert list(scene.wire_items) == scene.graph.wires == [wire]
    undo()
    assert meter.stacks == {"levels": [0, 1]}
    assert meter.levels[0].value == 4.0
    assert (meter, "levels.0.value") in scene.node_items[meter].ports
    undo()
    assert scene.node_items[relay].title.text() == "Relay"
    undo()
    assert meter.levels[0].value == 0.0
    undo()
    assert not scene.graph.wires
    assert not scene.wire_items
    undo()
    assert meter.stacks == {"levels": [0]}
    undo()
    undo()
    assert not scene.graph.nodes
    assert not scene.node_items
    assert not scene.undos
    for _ in range(9):
        redo()
    assert scene.graph.nodes == [meter]
    assert meter.stacks == {"levels": []}
    assert not scene.redos
    undo()
    assert scene.graph.nodes == [meter, relay]
    assert scene.node_items[relay].title.text() == "Feed"
    scene.send(meter, "trigger", value=True)
    redo()
    assert scene.graph.nodes == [meter, relay]
    window.close()


@pytest.mark.usefixtures("app")
def test_undo_and_redo_restore_a_mouse_edit_to_a_bool():
    window = Window({"values": [Bool]})
    window.resize(900, 600)
    window.show()
    scene = window.scene
    node = scene.add(Bool, QPointF())
    assert node is not None
    item = scene.node_items[node]
    button = next(choice for choice in item.panel_widget.findChildren(QPushButton) if choice.text() == "TRUE")
    point = button.mapTo(item.panel_widget, button.rect().center())
    spot = window.view.mapFromScene(item.proxy.mapToScene(QPointF(point)))
    QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=spot)
    scene.graph.flush()
    assert node.value
    scene.undo()
    scene.graph.flush()
    assert scene.graph.nodes == [node]
    assert not node.value
    scene.redo()
    scene.graph.flush()
    assert node.value
    window.close()


@pytest.mark.usefixtures("app")
def test_undo_takes_back_a_move_a_look_and_a_chip():
    window = Window({"values": [Relay]})
    window.show()
    scene = window.scene
    first = scene.add(Relay, QPointF(0, 0))
    second = scene.add(Relay, QPointF(300, 0))
    assert first is not None
    assert second is not None
    outlet, inlet = scene.find_handle(first, "out"), scene.find_handle(second, "value")
    assert outlet is not None
    assert inlet is not None
    scene.wire(outlet, inlet)
    scene.sync_canvas()
    item = scene.node_items[first]
    spot = window.view.mapFromScene(item.mapToScene(item.header.center()))
    QTest.mousePress(window.view.viewport(), Qt.MouseButton.LeftButton, pos=spot)
    item.setPos(QPointF(-100, 50))
    QTest.mouseRelease(window.view.viewport(), Qt.MouseButton.LeftButton, pos=spot)
    assert not scene.is_dragging
    assert len(scene.undos) == 4
    item.flipper.click()
    for node in (first, second):
        scene.node_items[node].setSelected(True)
    scene.chip_selection()
    (chip,) = (element for element in scene.styles if isinstance(element, Chip))
    assert scene.chips == {first: chip, second: chip}
    scene.undo()
    assert not scene.chips
    assert chip not in scene.node_items
    assert all(scene.node_items[node].isVisible() for node in (first, second))
    assert len(scene.wire_items) == 1
    scene.undo()
    assert scene.styles[first] == {}
    assert not scene.node_items[first].flipper.isChecked()
    scene.undo()
    assert scene.node_items[first].pos() == QPointF(0, 0)
    for _ in range(3):
        scene.redo()
    assert scene.chips == {first: chip, second: chip}
    assert scene.node_items[chip].isVisible()
    assert scene.styles[first] == {"flipped": True}
    assert scene.find_position(first) == QPointF(-100, 50)
    window.close()


@pytest.mark.usefixtures("app")
def test_cut_duplicate_and_select_all_use_the_clipboard_and_the_selection():
    scene = Scene({"values": [Relay]})
    first = scene.add(Relay, QPointF(0, 0))
    second = scene.add(Relay, QPointF(300, 0))
    assert first is not None
    assert second is not None
    outlet, inlet = scene.find_handle(first, "out"), scene.find_handle(second, "value")
    assert outlet is not None
    assert inlet is not None
    scene.wire(outlet, inlet)
    scene.select_all()
    assert set(scene.list_selected_nodes()) == {first, second}
    scene.duplicate()
    assert len(scene.graph.nodes) == 4
    assert len(scene.graph.wires) == 2
    assert not {first, second} & set(scene.list_selected_nodes())
    scene.cut()
    assert scene.graph.nodes == [first, second]
    clipboard = QApplication.clipboard()
    assert clipboard is not None
    assert "nodes" in json.loads(clipboard.text())
    scene.paste()
    assert len(scene.graph.nodes) == 4
    assert len(scene.graph.wires) == 2
    clipboard.setText("plain text")
    scene.paste()
    assert len(scene.graph.nodes) == 4
    scene.undo()
    assert scene.graph.nodes == [first, second]


@pytest.mark.usefixtures("app")
def test_undo_keeps_the_wires_it_has_when_those_of_the_edit_close_a_loop_by_now():
    window = Window({"values": [Relay]})
    scene = window.scene
    for column in range(3):
        scene.add(Relay, QPointF(300 * column, 0))
    first, middle, last = scene.graph.nodes
    scene.graph.connect(first, "out", middle, "value")
    scene.graph.connect(middle, "out", last, "value")
    scene.node_items[middle].setSelected(True)
    scene.delete()
    scene.graph.connect(last, "out", first, "value")
    scene.undo()
    assert scene.graph.nodes == [first, last, middle]
    assert scene.graph.wires == [(last, "out", first, "value")]
    assert window.view.message.text.text() == "The wire closes a loop."


@pytest.mark.usefixtures("app")
def test_minimized_node_shows_its_header_and_one_point_for_its_wires():
    window = Window({"figures": [LevelMeter]})
    scene = window.scene
    scene.add(LevelMeter, QPointF(0, 0))
    meter = scene.graph.nodes[0]
    item = scene.node_items[meter]
    height = item.boundingRect().height()
    handles = set(item.ports)
    assert all(port.isVisible() for port in item.ports.values())
    assert not item.stubs
    item.minimizer.click()
    QTest.qWait(20)
    item = scene.node_items[meter]
    assert scene.styles[meter] == {"minimized": True}
    assert item.boundingRect().height() < height / 2
    assert item.ports.keys() == handles
    assert not item.fields
    assert item.figure is None
    assert not any(port.isVisible() for port in item.ports.values())
    assert list(item.stubs) == [False]
    assert all(port.pos() == item.stubs[False].pos() for port in item.ports.values())
    scene.graph.play()
    scene.send(meter, "levels.0.value", 42.0)
    starter = item.starter
    assert starter is not None
    starter.click()
    scene.graph.flush()
    item.minimizer.click()
    QTest.qWait(20)
    expanded = scene.node_items[meter]
    assert expanded.boundingRect().height() == height
    label = expanded.figure
    assert isinstance(label, QLabel)
    assert label.text() == "1"
    field = expanded.fields[meter, "levels.0.value"][0]
    assert isinstance(field, QLineEdit)
    assert field.text() == "42"
    scene.graph.pause()


@pytest.mark.usefixtures("app")
def test_failing_editor_hooks_of_a_plugin_show_a_message():
    class Hidden(ld.Node):
        KIND = "test.hidden"
        value = ld.In(ld.Number)

        def find_hidden_ports(self) -> NoReturn:
            raise RuntimeError("bad find_hidden_ports")

    class Figure(ld.Node):
        KIND = "test.figure"

        def make_figure(self):
            raise RuntimeError("bad figure")

    scene = Scene({"probe": [Hidden, Figure]})
    messages = []
    scene.failed.connect(messages.append)
    scene.add(Hidden, QPointF())
    scene.add(Figure, QPointF())
    hidden, figure = scene.graph.nodes
    assert messages == ["Hidden: bad find_hidden_ports", "Figure: bad figure"]
    assert (hidden, "value") in scene.node_items[hidden].ports
    assert scene.node_items[figure].figure is None


@pytest.mark.usefixtures("app")
def test_window_shows_an_error_that_no_code_handled():
    window = Window({})
    error = RuntimeError("slot failed")
    window.report(RuntimeError, error, None)
    assert window.view.message.text.text() == "RuntimeError: slot failed"


@pytest.mark.usefixtures("app")
def test_file_with_a_node_of_an_absent_plugin_opens_with_a_placeholder():
    plugins = {"values": [Bool]}
    scene = Scene(plugins)
    scene.add(Bool, QPointF(10, 20))
    scene.add(Bool, QPointF(300, 20))
    first, second = scene.graph.nodes
    outlet, inlet = scene.find_handle(first, "out"), scene.find_handle(second, "value")
    assert outlet is not None
    assert inlet is not None
    scene.wire(outlet, inlet)
    saved_graph = scene.dump()
    saved_graph["nodes"][0]["kind"] = "absent_plugin.Sensor"
    restored = Scene.load(plugins, json.loads(json.dumps(saved_graph)))
    messages = []
    restored.failed.connect(messages.append)
    restored.graph.flush()
    stand_in, _ = restored.graph.nodes
    assert messages == ["No plugin provides absent_plugin.Sensor."]
    assert restored.node_items[stand_in].title.text() == "Sensor (missing)"
    assert restored.find_handle(stand_in, "out") is not None
    assert len(restored.wire_items) == 1
    assert restored.dump() == saved_graph


class Ratio(ld.Node):
    KIND = "test.ratio"
    value = ld.In(ld.Number, 1.0, is_required=True)
    out = ld.Out(ld.Number)

    def update(self, _ports: set[str]):
        self.out = 1 / self.value


@pytest.mark.usefixtures("app")
def test_failing_node_shows_its_title_in_the_message_and_the_box_keeps_a_history():
    window = Window({"probe": [Ratio]})
    scene = window.scene
    node = scene.add(Ratio, QPointF())
    assert node is not None
    scene.rename(node, "Dose per mouse")
    window.play_button.setChecked(True)
    scene.graph.flush()
    scene.send(node, "value", 0.0)
    scene.graph.flush()
    scene.refresh()
    message = window.view.message
    assert message.text.text().startswith("Dose per mouse: ")
    assert node in scene.failed_elements
    scene.report("The wire closes a loop.")
    scene.send(node, "value", 2.0)
    scene.graph.flush()
    scene.refresh()
    assert node not in scene.failed_elements
    assert node.sent["out"] == 0.5
    message.list_history()
    earlier = [action.text().partition("  ")[2] for action in message.earlier.actions()]
    assert earlier[0] == "The wire closes a loop."
    assert earlier[1].startswith("Dose per mouse: ")
    window.play_button.setChecked(False)
    window.close()


@pytest.mark.parametrize("target", ["output", "input", "wire"])
def test_canvas_click_dismisses_inspector_without_opening_find(app: QApplication, target: str):
    window = Window({"values": [Relay]})
    window.resize(900, 500)
    window.show()
    scene, view = window.scene, window.view
    source = scene.add(Relay, QPointF())
    sink = scene.add(Relay, QPointF(400, 0))
    assert source is not None
    assert sink is not None
    scene.graph.connect(source, "out", sink, "value")
    scene.sync_canvas()
    view.centerOn(300, 0)
    app.processEvents()
    (wire_item,) = scene.wire_items.values()
    output, inlet = scene.find_handle(source, "out"), scene.find_handle(sink, "value")
    assert output is not None
    assert inlet is not None
    positions = {
        "output": output.scenePos(),
        "input": inlet.scenePos(),
        "wire": wire_item.path().pointAtPercent(0.5),
    }
    viewport = view.viewport_widget
    spot = viewport.mapTo(window, view.mapFromScene(positions[target]))
    canvas = viewport.mapTo(window, view.mapFromScene(QPointF(200, -100)))
    left = Qt.MouseButton.LeftButton
    QTest.mouseDClick(window.windowHandle(), left, pos=spot)
    inspector = scene.inspector
    assert inspector is not None
    assert inspector.isVisible()
    QTest.mouseClick(window.windowHandle(), left, pos=canvas)
    app.processEvents()
    assert not inspector.isVisible()
    assert scene.mouseGrabberItem() is None
    assert not window.search.isVisible()
    assert scene.graph.wires == [(source, "out", sink, "value")]
    window.close()


@pytest.mark.usefixtures("app")
def test_inspector_shows_the_latest_value_of_a_port_and_follows_it():
    window = Window({"objects": [Array], "values": [Bool]})
    window.show()
    scene = window.scene
    array, flag = scene.add(Array, QPointF()), scene.add(Bool, QPointF(400, 0))
    assert array is not None
    assert flag is not None
    window.play_button.setChecked(True)
    scene.send(array, "append", 4.0)
    scene.graph.flush()
    scene.refresh()
    scene.inspect(array, "out", window.mapToGlobal(window.rect().center()))
    inspector = scene.inspector
    assert inspector is not None
    assert inspector.isVisible()
    assert inspector.caption.text() == "Array: [4]"
    assert isinstance(inspector.body, Chart)
    assert list(inspector.body.samples) == [4.0]
    inspector.display = Mock(wraps=inspector.display)
    scene.refresh()
    scene.refresh()
    inspector.display.assert_not_called()
    scene.send(array, "append", 6.0)
    scene.graph.flush()
    scene.refresh()
    inspector.display.assert_called_once()
    assert inspector.caption.text() == "Array: [4, 6]"
    assert list(inspector.body.samples) == [4.0, 6.0]
    scene.inspect(flag, "out", window.mapToGlobal(window.rect().center()))
    assert inspector.caption.text() == "Bool: FALSE"
    assert inspector.body is None
    inspector.hide()
    window.play_button.setChecked(False)
    window.close()


@pytest.mark.usefixtures("app")
def test_inspector_follows_the_type_of_an_any_output_and_the_dtype_of_arrays():
    class Source(ld.Node):
        KIND = "test.source"
        out = ld.Out(ld.Any)

    window = Window({"test": [Source]})
    scene = window.scene
    source = scene.add(Source, QPointF())
    assert source is not None
    scene.graph.play()
    scene.inspect(source, "out", QPoint())
    inspector = scene.inspector
    assert inspector is not None
    assert inspector.caption.text() == "Any"
    assert inspector.body is None
    for value, widget in (
        (np.array([1, 2]), Chart),
        (np.array(["low", "high"]), QListView),
        (np.array([1j]), QListView),
        (np.array([{"label": "sample"}]), QListView),
        (np.array([True, False]), Chart),
        ({"label": "sample"}, RecordView),
        ("finished", type(None)),
    ):
        source.out = value
        scene.graph.flush()
        scene.refresh()
        body = inspector.body
        assert isinstance(body, widget)
        assert not scene.graph.copy_failures()
        if isinstance(body, QListView):
            assert isinstance(value, np.ndarray)
            model = body.model()
            assert model is not None
            assert model.data(model.index(0, 0), Qt.ItemDataRole.DisplayRole) == str(value[0])
    assert inspector.caption.text() == "Text: finished"
    scene.graph.pause()
    inspector.hide()
    window.close()


@pytest.mark.usefixtures("app")
def test_wire_let_go_on_the_background_offers_the_nodes_that_take_it():
    window = Window({"values": [Relay, Bool]})
    window.show()
    scene, search = window.scene, window.search
    relay = scene.add(Relay, QPointF())
    assert relay is not None
    scene.released.emit(scene.find_handle(relay, "out"), QPointF(300, 100))
    assert search.isVisible()
    assert search.results.count() == 1
    row = search.results.item(0)
    assert row is not None
    assert row.text() == "Relay"
    QTest.keyClick(search.query, Qt.Key.Key_Return)
    added = scene.graph.nodes[1]
    assert scene.graph.wires == [(relay, "out", added, "value")]
    assert len(scene.wire_items) == 1
    assert scene.node_items[added].pos() == QPointF(300, 100)
    scene.undo()
    assert scene.graph.nodes == [relay]
    assert not scene.graph.wires
    scene.released.emit(scene.find_handle(relay, "value"), QPointF(-300, 0))
    QTest.keyClick(search.query, Qt.Key.Key_Return)
    assert scene.graph.wires == [(scene.graph.nodes[1], "out", relay, "value")]
    window.close()


@pytest.mark.usefixtures("app")
def test_wire_search_uses_a_visible_port_or_leaves_the_canvas_unchanged():
    class Sink(ld.Node):
        KIND = "test.sink"
        hidden = ld.In(ld.Trigger)
        pulse = ld.In(ld.Trigger)

        def find_hidden_ports(self) -> set[str]:
            return {"hidden"}

    window = Window({"test": [Sink, Button, BaslerCamera]})
    window.show()
    scene, search = window.scene, window.search
    button = scene.add(Button, QPointF())
    assert button is not None
    outlet = scene.find_handle(button, "out")
    for query in ("Basler", "Sink"):
        scene.released.emit(outlet, QPointF(300, 100))
        QTest.keyClicks(search.query, query)
        QTest.keyClick(search.query, Qt.Key.Key_Return)
        if query == "Basler":
            assert scene.graph.nodes == [button]
            assert not scene.graph.wires
            assert "no visible port" in window.view.message.text.text()
    sink = scene.graph.nodes[1]
    assert scene.graph.wires == [(button, "out", sink, "pulse")]
    scene.undo()
    assert scene.graph.nodes == [button]
    assert not scene.graph.wires
    window.close()


@pytest.mark.usefixtures("app")
def test_search_shows_a_node_on_the_canvas():
    window = Window({"values": [Relay]})
    window.show()
    scene, search = window.scene, window.search
    scene.add(Relay, QPointF())
    second = scene.add(Relay, QPointF(2000, 1500))
    assert second is not None
    scene.rename(second, "Baseline")
    search.open()
    QTest.keyClicks(search.query, "basel")
    row = search.results.item(0)
    assert row is not None
    assert (row.text(), row.data(Qt.ItemDataRole.AccessibleDescriptionRole)) == (
        "Baseline",
        "On the canvas",
    )
    QTest.keyClick(search.query, Qt.Key.Key_Return)
    assert scene.list_selected_nodes() == [second]
    assert len(scene.graph.nodes) == 2
    window.close()


@pytest.mark.usefixtures("app")
def test_handles_that_take_no_wire_dim_while_the_user_drags_a_wire():
    scene = Scene({"values": [Relay, Bool]})
    relay, other, flag = scene.add(Relay, QPointF()), scene.add(Relay, QPointF()), scene.add(Bool, QPointF())
    assert relay is not None
    assert other is not None
    assert flag is not None
    origin = scene.find_handle(relay, "out")
    assert origin is not None
    scene.highlight(origin)
    assert origin.opacity() == 1
    inlet = scene.find_handle(other, "value")
    assert inlet is not None
    assert inlet.opacity() == 1
    ports = [(relay, "value"), (other, "out"), (flag, "value"), (flag, "out")]
    dimmed = [scene.find_handle(*port) for port in ports]
    assert all(handle is not None and handle.opacity() == DIM for handle in dimmed)
    scene.highlight(None)
    assert all(handle is not None and handle.opacity() == 1 for handle in dimmed)


@pytest.mark.usefixtures("app")
def test_wheel_zoom_stays_within_its_limits():
    window = Window({"values": [Relay]})
    window.resize(900, 600)
    window.show()
    view = window.view

    def wheel(steps: int) -> float:
        spot = QPointF(view.viewport_widget.rect().center())
        for _ in range(abs(steps)):
            view.wheelEvent(
                QWheelEvent(
                    spot,
                    view.viewport_widget.mapToGlobal(spot),
                    QPoint(),
                    QPoint(0, 120 if steps > 0 else -120),
                    Qt.MouseButton.NoButton,
                    Qt.KeyboardModifier.NoModifier,
                    Qt.ScrollPhase.NoScrollPhase,
                    False,
                )
            )
        return view.transform().m11()

    assert wheel(60) == pytest.approx(ZOOM[1])
    assert wheel(-90) == pytest.approx(ZOOM[0])
    window.close()


@pytest.mark.usefixtures("app")
def test_window_asks_before_it_drops_a_canvas_without_a_file(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    window = Window({"values": [Relay]})
    original = window.scene
    window.create_canvas()
    assert window.scene is not original
    original = window.scene
    original.add(Relay, QPointF())
    answers = [QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Discard]
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *args: asked.append(args[2]) or answers[len(asked) - 1])
    window.create_canvas()
    assert window.scene is original
    assert asked == ["Save this canvas?"]
    window.create_canvas()
    assert window.scene is not original
    assert len(asked) == 2
    path = tmp_path / "kept.dag"
    window.scene.add(Relay, QPointF())
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Save)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args, **_options: (str(path), ""))
    window.close()
    assert len(json.loads(path.read_text(encoding="utf-8"))["nodes"]) == 1


@pytest.mark.usefixtures("app")
def test_recent_files_list_the_latest_first_and_open(tmp_path: pathlib.Path):
    window = Window({"values": [Relay]})
    window.scene.add(Relay, QPointF())
    paths = [str(tmp_path / f"{name}.dag") for name in ("first", "second")]
    for path in paths:
        window.write(path)
    window.list_recent()
    listed = [action.text() for action in window.recents.actions()]
    assert listed[:2] == paths[::-1]
    window.scene.add(Relay, QPointF(300, 0))
    window.recents.actions()[1].trigger()
    assert window.file == paths[0]
    assert len(window.scene.graph.nodes) == 1
    second = (tmp_path / "second.dag").read_text(encoding="utf-8")
    assert len(json.loads(second)["nodes"]) == 2
    window.close()


@pytest.mark.usefixtures("app")
def test_inputs_show_the_editor_of_their_options():
    class Knobs(ld.Node):
        level = ld.In(ld.Number, 0.25, low=0, high=1, has_slider=True)
        notes = ld.In(ld.Text, is_multiline=True)
        ink = ld.In(ld.Color, "#336699")

    scene = Scene({"probe": [Knobs]})
    knobs = scene.add(Knobs, QPointF())
    assert knobs is not None
    scene.graph.flush()
    fields = scene.node_items[knobs].fields
    slider = fields[knobs, "level"][0].findChild(QSlider)
    assert slider is not None
    assert slider.value() == SLIDER // 4
    slider.setValue(SLIDER // 2)
    box = fields[knobs, "notes"][0]
    assert isinstance(box, TextBox)
    box.setPlainText("two\nlines")
    document = box.document()
    assert document is not None
    document.setModified(True)
    box.clearFocus()
    box.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut))
    scene.graph.flush()
    assert knobs.level == 0.5
    assert knobs.notes == "two\nlines"
    ink = fields[knobs, "ink"][0].findChild(QLineEdit)
    assert ink is not None
    for text, color in (("not a color", "#336699"), ("#FF8800", "#ff8800")):
        ink.setText(text)
        ink.returnPressed.emit()
        scene.graph.flush()
        scene.refresh()
        assert knobs.ink == ink.text() == color
    scene.send(knobs, "level", 3.0)
    scene.graph.flush()
    assert knobs.level == 0.5
    with pytest.raises(ValueError, match="slider"):
        ld.In(ld.Number, has_slider=True)


@pytest.mark.usefixtures("app")
def test_outputs_show_the_editor_of_their_type():
    class Lamp(ld.Node):
        lit = ld.Out(ld.Bool)
        ink = ld.Out(ld.Color)

        def update(self, _ports: set[str]):
            self.lit, self.ink = True, "#336699"

    scene = Scene({"probe": [Lamp]})
    lamp = scene.add(Lamp, QPointF())
    assert lamp is not None
    scene.graph.play()
    scene.graph.flush()
    scene.refresh()
    fields = scene.node_items[lamp].fields
    lit, ink = fields[lamp, "lit"][0], fields[lamp, "ink"][0]
    buttons = {button.text(): button for button in lit.findChildren(QPushButton)}
    assert buttons["TRUE"].isChecked()
    assert not buttons["FALSE"].isChecked()
    assert ink.findChild(QToolButton)
    ink_text = ink.findChild(QLineEdit)
    assert ink_text is not None
    assert ink_text.text() == "#336699"
    assert not lit.isEnabled()
    assert not ink.isEnabled()
    scene.graph.close()


@pytest.mark.usefixtures("app")
def test_dropped_file_goes_to_the_node_whose_test_takes_it(tmp_path: pathlib.Path):
    class Notebook(ld.Node):
        path = ld.In(ld.Path, drop_files=(lambda path: path.name.startswith("lab-"),))

    class Anything(ld.Node):
        path = ld.In(ld.Path, drop_files=("*",))

    scene = Scene({"probe": [Anything, Notebook]})
    for name in ("lab-notes.txt", "other.txt"):
        (tmp_path / name).write_text("")
    assert scene.find_file_node(tmp_path / "lab-notes.txt") == (Notebook, "path")
    assert scene.find_file_node(tmp_path / "other.txt") == (Anything, "path")


@pytest.mark.usefixtures("app")
def test_window_lists_a_plugin_that_failed_to_load():
    window = Window({"values": [Relay]}, {"scope": "No module named 'vendor_sdk'"})
    _, others = window.findChildren(QMenuBar)
    (menu,) = (action.menu() for action in others.actions() if action.text() == "Scope")
    assert menu is not None
    (reason,) = menu.actions()
    assert reason.text() == "No module named 'vendor_sdk'"
    assert not reason.isEnabled()
    window.search.open()
    QTest.keyClicks(window.search.query, "vendor")
    placeholder = window.search.results.item(0)
    assert placeholder is not None
    assert placeholder.text() == "No matching nodes"
    window.close()
