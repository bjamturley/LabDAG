from __future__ import annotations

import json
import pathlib
from collections.abc import Callable

import numpy as np
import pytest
from PyQt6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PyQt6.QtGui import QColor, QDragEnterEvent, QDragLeaveEvent, QDragMoveEvent, QDropEvent, QImage
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QLineEdit, QPushButton, QStackedWidget, QToolButton, QWidget

import labdag as ld
from labdag import tables
from labdag.graph import Graph
from labdag.loader import load
from labdag.mesh_preview import MeshPreview
from labdag.plugins.default.functions.arrays import Iterator
from labdag.plugins.default.functions.text import ParseJSON
from labdag.plugins.default.geometry import Mesh
from labdag.plugins.default.media import Image, Video
from labdag.plugins.default.objects import Record, Signal, Table
from labdag.plugins.default.system import Directory
from labdag.plugins.default.values import Path as PathNode
from labdag.plugins.matlab import MATLABFunction
from labdag.ports import In
from labdag.ui.editors import Viewer
from labdag.ui.scene import Scene
from labdag.ui.view import View
from labdag.ui.window import Window

Binary = ld.DataType("Binary", load_file=lambda path: pathlib.Path(path).read_bytes(), file_filter="Binary (*.bin)")


class BinarySource(ld.Node):
    KIND = "test.binarysource"
    out = ld.Out(Binary)


class BinarySink(ld.Node):
    KIND = "test.binarysink"
    value = ld.In(Binary)
    rows = ld.Stack(value=ld.In(Binary))

    def update(self, ports: set[str]):
        if "value" in ports:
            self.received = self.value


@pytest.mark.usefixtures("app")
@pytest.mark.usefixtures("isolated_types")
def test_custom_editor_accepts_files_and_local_edits(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    def factory(_port: In, send: Callable) -> tuple:
        button = QPushButton()
        button.clicked.connect(lambda: send(b"edited"))
        return button, lambda value: button.setText(value.decode() if value else "")

    ld.ui.register_editor(Binary, factory)
    scene = Scene({"objects": [BinarySink, BinarySource]})
    scene.add(BinarySink, QPointF())
    scene.add(BinarySource, QPointF(300, 0))
    sink, source = scene.graph.nodes
    assert isinstance(sink, BinarySink)
    field = scene.node_items[sink].fields[sink, "value"][0]
    button = field.findChild(QPushButton)
    assert button is not None
    browse = field.findChild(QToolButton)
    assert browse is not None
    path = tmp_path / "sample.bin"
    path.write_bytes(b"file")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(path), ""))
    browse.click()
    scene.refresh()
    assert sink.value == b"file"
    assert button.text() == "file"
    button.click()
    scene.graph.flush()
    assert sink.value == b"edited"
    assert not sink.files
    scene.graph.connect(source, "out", sink, "value")
    scene.sync_canvas()
    assert not field.isEnabled()
    scene.graph.close()


@pytest.mark.parametrize("should_snap", [False, True])
def test_desktop_files_preview_move_cancel_and_drop(*, app: QApplication, tmp_path: pathlib.Path, should_snap: bool):
    csv = tmp_path / "two rows.CSV"
    csv.write_text("name\nmouse\n", encoding="utf-8")
    picture = tmp_path / "pixel.png"
    pixel = QImage(1, 1, QImage.Format.Format_RGB32)
    pixel.fill(QColor("red"))
    assert pixel.save(str(picture))
    model = tmp_path / "triangle.OBJ"
    model.write_text("v 0 0 3\nv 2 0 3\nv 0 4 3\nf 1 2 3\n", encoding="ascii")
    other = tmp_path / "notes.txt"
    other.touch()
    mime = QMimeData()
    mime.setUrls(
        [QUrl.fromLocalFile(str(path)) for path in (csv, picture, model, other, tmp_path)]
        + [QUrl("https://example.com/image.png")]
    )
    plugins = {"objects": [Table, Image], "geometry": [Mesh], "values": [PathNode]}
    scene = Scene(plugins)
    view = View(scene)
    view.resize(800, 600)
    view.show()
    view.scale(1.5, 1.5)
    view.centerOn(350, -210)
    view.snap_button.setChecked(should_snap)
    scene.graph.play()
    edits = QSignalSpy(scene.edited)

    def drag(kind: type, point: QPoint | QPointF):
        event = kind(
            point,
            Qt.DropAction.CopyAction | Qt.DropAction.MoveAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        app.sendEvent(view.viewport(), event)
        assert event.isAccepted()
        assert event.dropAction() == Qt.DropAction.CopyAction

    start, end = QPoint(340, 120), QPoint(475, 210)
    drag(QDragEnterEvent, start)
    previews = list(scene.file_previews)
    assert [type(item.node) for item in previews] == [Table, Image, Mesh, PathNode]
    previewed_table, previewed_image, previewed_mesh = previews[0].node, previews[1].node, previews[2].node
    assert isinstance(previewed_table, Table)
    assert isinstance(previewed_image, Image)
    assert isinstance(previewed_mesh, Mesh)
    assert previewed_table.value is None
    assert previewed_table.files == {"value": str(csv)}
    assert previewed_image.value is None
    assert previewed_image.files == {"value": str(picture)}
    assert previewed_mesh.value is None
    assert previewed_mesh.files == {"value": str(model)}
    drag(QDragMoveEvent, end)
    first = previews[0]
    assert first.pos() == scene.snap_to_grid(view.mapToScene(end) - first.header.center())
    assert previews[1].y() > first.sceneBoundingRect().bottom()
    assert not scene.dump()["nodes"]
    assert not scene.graph.nodes
    assert not edits
    app.sendEvent(view.viewport(), QDragLeaveEvent())
    assert not scene.file_previews
    assert all(item.scene() is None for item in previews)
    assert not scene.graph.nodes
    assert not edits

    drag(QDragEnterEvent, start)
    drag(QDropEvent, QPointF(end))
    scene.graph.flush()
    table, image, mesh, path = scene.graph.nodes
    rows = table.sent["out"]
    assert isinstance(rows, tables.Table)
    frame = image.sent["out"]
    assert isinstance(frame, QImage)
    assert not scene.file_previews
    assert edits
    assert scene.find_position(table) == first.pos()
    assert table.files == {"value": str(csv)}
    assert list(rows) == [{"name": "mouse"}]
    assert frame.pixelColor(0, 0) == QColor("red")
    np.testing.assert_array_equal(mesh.sent["vertices_out"], [[0, 0, 3], [2, 0, 3], [0, 4, 3]])
    np.testing.assert_array_equal(mesh.sent["faces_out"], [[0, 1, 2]])
    assert path.sent["out"] == str(other)
    saved_graph = scene.dump()
    restored = Scene.load(plugins, saved_graph)
    assert restored.dump() == saved_graph
    restored_mesh = restored.graph.nodes[2]
    assert isinstance(restored_mesh, Mesh)
    preview = restored.node_items[restored_mesh].figure
    assert isinstance(preview, MeshPreview)
    assert preview.mesh is restored_mesh.value
    scene.graph.pause()
    view.close()


@pytest.mark.parametrize(
    ("kind", "filename", "content"),
    [(Record, "trial.json", '{"trial":7}'), (Table, "trials.csv", "trial\n7\n")],
)
@pytest.mark.usefixtures("app")
def test_value_picker_restores_the_file_after_a_wire(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: type[Record | Table], filename: str, content: str
):
    path = tmp_path / filename
    path.write_text(content, encoding="utf-8")
    scene = Scene({"objects": [kind]})
    scene.add(kind, QPointF())
    scene.add(kind, QPointF(400, 0))
    source, node = scene.graph.nodes
    assert isinstance(node, kind)

    def pick(_window: QWidget | None, _title: str, _directory: str, file_filter: str) -> tuple:
        assert f"*{path.suffix}" in file_filter
        return str(path), file_filter

    monkeypatch.setattr(QFileDialog, "getOpenFileName", pick)
    stack = scene.node_items[node].fields[node, "value"][0]
    assert isinstance(stack, QStackedWidget)
    picker = stack.currentWidget()
    assert picker is not None
    browse = picker.findChild(QToolButton)
    assert browse is not None
    browse.click()
    scene.graph.play()
    scene.graph.flush()
    scene.refresh()
    assert node.files == {"value": str(path)}
    assert node.sent["out"] is node.value
    scene.graph.connect(source, "out", node, "value")
    scene.sync_canvas()
    field = scene.node_items[node].fields[node, "value"][0]
    assert isinstance(field, QStackedWidget)
    assert isinstance(field.currentWidget(), Viewer)
    scene.graph.disconnect(source, "out", node, "value")
    scene.sync_canvas()
    scene.graph.flush()
    scene.refresh()
    stack = scene.node_items[node].fields[node, "value"][0]
    assert isinstance(stack, QStackedWidget)
    picker = stack.currentWidget()
    assert picker is not None
    line = picker.findChild(QLineEdit)
    assert line is not None
    assert line.text() == str(path)
    assert node.sent["out"] is node.value
    scene.graph.pause()


@pytest.mark.usefixtures("app")
def test_desktop_file_node_types(tmp_path: pathlib.Path):
    scene = Scene(load())
    for suffix, cls, port in (
        ("PNG", Image, "value"),
        ("mp4", Video, "value"),
        ("wav", Signal, "value"),
        ("GLB", Mesh, "value"),
        ("JSON", Record, "value"),
        ("m", MATLABFunction, "file"),
        ("csv", Table, "value"),
        ("tsv", Table, "value"),
        ("db", Table, "value"),
        ("sqlite", Table, "value"),
        ("sqlite3", Table, "value"),
        ("unknown", PathNode, "value"),
    ):
        assert scene.find_file_node(tmp_path / f"sample.{suffix}") == (cls, port)


@pytest.mark.usefixtures("app")
def test_directory_lists_files_on_selection_and_refresh(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    folder = tmp_path / "nested"
    folder.mkdir()
    first = tmp_path / "z.txt"
    second = folder / "a.csv"
    first.touch()
    second.touch()

    scene = Scene({"system": [Directory]})
    scene.add(Directory, QPointF())
    (node,) = scene.graph.nodes
    assert isinstance(node, Directory)
    scene.graph.play()
    scene.graph.flush()
    assert node.sent["out"] == []

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_args: str(tmp_path))
    item = scene.node_items[node]
    browse = item.fields[node, "path"][0].findChild(QToolButton)
    assert browse is not None
    browse.click()
    scene.graph.flush()
    assert node.sent["out"] == [str(second), str(first)]

    second.unlink()
    third = folder / "b.json"
    third.touch()
    refresh = next(
        button for button in item.panel_widget.findChildren(QToolButton) if button.toolTip() == "Fire refresh"
    )
    refresh.click()
    scene.graph.flush()
    assert node.sent["out"] == [str(third), str(first)]

    node.path = str(folder)
    scene.graph.flush()
    assert node.sent["out"] == [str(third)]
    scene.graph.pause()


def test_missing_plugin_keeps_its_selected_files_across_save_as(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    original = tmp_path / "original"
    original.mkdir()
    path = original / "sample.bin"
    path.write_bytes(b"recording")
    graph = Graph()
    sink = graph.add(BinarySink)
    graph.set_file(sink, "rows.0.value", str(path))
    saved_graph = graph.dump(folder=original)

    missing = Graph(failed=[].append)
    monkeypatch.chdir(tmp_path)
    missing.load(saved_graph, [], folder=original.name)
    monkeypatch.chdir(original)
    assert missing.dump(folder=original) == saved_graph
    assert missing.dump()["nodes"][0]["files"] == {"rows.0.value": str(path)}
    restored = Graph()
    (sink,) = restored.load(missing.dump(folder=tmp_path), [BinarySink], folder=tmp_path)
    assert isinstance(sink, BinarySink)
    assert sink.rows[0].value == b"recording"
    assert sink.files["rows.0.value"] == str(path)


def test_graph_keeps_file_separate_from_wire_across_save_and_load(tmp_path: pathlib.Path):
    graph = Graph()
    source, sink = graph.add(BinarySource), graph.add(BinarySink)
    path = tmp_path / "sample.bin"
    path.write_bytes(b"local")
    graph.set_file(sink, "value", str(path))
    graph.play()
    graph.flush()
    assert sink.received == b"local"
    with pytest.raises(ValueError, match=r"missing\.bin"):
        graph.set_file(sink, "value", str(tmp_path / "missing.bin"))
    assert sink.value == b"local"
    assert sink.files["value"] == str(path)
    graph.connect(source, "out", sink, "value")
    assert sink.value is None
    with pytest.raises(ValueError, match="unwired"):
        graph.set_file(sink, "value", str(path))
    source.out = b"from wire"
    graph.flush()
    assert sink.received == b"from wire"
    saved_graph = json.loads(json.dumps(graph.dump()))
    assert saved_graph["nodes"][1]["files"] == {"value": str(path)}
    path.unlink()
    errors = []
    restored = Graph(failed=errors.append)
    source, sink = restored.load(saved_graph, [BinarySource, BinarySink])
    restored.play()
    restored.flush()
    assert not errors
    assert sink.value is None
    path.write_bytes(b"restored local")
    restored.disconnect(source, "out", sink, "value")
    restored.flush()
    assert sink.received == b"restored local"
    restored.set_file(sink, "value", "")
    assert not sink.files
    assert sink.value is None


@pytest.mark.usefixtures("app")
def test_unwired_input_offers_a_picker_and_undo_restores_a_stack_selection(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    scene = Scene({"objects": [BinarySource, BinarySink]})
    scene.add(BinarySource, QPointF())
    scene.add(BinarySink, QPointF(400, 0))
    source, sink = scene.graph.nodes
    assert isinstance(source, BinarySource)
    assert isinstance(sink, BinarySink)
    field = scene.node_items[sink].fields[sink, "rows.0.value"][0]
    assert isinstance(field, QStackedWidget)
    picker = field.findChild(QToolButton)
    assert picker is not None
    shown = field.currentWidget()
    assert shown is not None
    line = shown.findChild(QLineEdit)
    assert line is not None
    path = tmp_path / "sample.bin"
    path.write_bytes(b"sample")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), args[-1]))
    picker.click()
    scene.refresh()
    assert line.text() == str(path)
    scene.graph.connect(source, "out", sink, "rows.0.value")
    scene.sync_canvas()
    assert not picker.isVisibleTo(field)
    assert field.isEnabled()
    scene.graph.play()
    source.out = b"live"
    scene.graph.flush()
    scene.refresh()
    viewer = field.currentWidget()
    assert isinstance(viewer, Viewer)
    assert "live" in viewer.text()
    scene.pop(sink, "rows", 0)
    scene.undo()
    scene.graph.flush()
    assert sink.rows[0].value == b"live"
    assert sink.files["rows.0.value"] == str(path)
    scene.graph.disconnect(source, "out", sink, "rows.0.value")
    scene.sync_canvas()
    scene.graph.flush()
    assert sink.rows[0].value == b"sample"
    scene.graph.pause()


@pytest.mark.usefixtures("app")
def test_wired_signal_input_opens_the_array_viewer_until_disconnected():
    class Source(ld.Node):
        out = ld.Out(ld.Array)

    window = Window({"objects": [Source, Signal]})
    window.show()
    scene = window.scene
    scene.add(Source, QPointF())
    scene.add(Signal, QPointF(400, 0))
    source, sink = scene.graph.nodes
    assert isinstance(source, Source)
    field = scene.node_items[sink].fields[sink, "value"][0]
    assert isinstance(field, QStackedWidget)
    picker = field.currentWidget()
    scene.graph.connect(source, "out", sink, "value")
    scene.sync_canvas()
    scene.graph.play()
    values = np.arange(6).reshape(3, 2)
    source.out = values
    scene.graph.flush()
    scene.refresh()
    viewer = field.currentWidget()
    assert isinstance(viewer, Viewer)
    assert viewer.isEnabled()
    QTest.mouseClick(viewer, Qt.MouseButton.LeftButton)
    assert viewer.popup.isVisible()
    np.testing.assert_array_equal(viewer.values.rows, values.ravel())
    viewer.popup.hide()
    scene.graph.disconnect(source, "out", sink, "value")
    scene.sync_canvas()
    assert field.currentWidget() is picker
    assert viewer.values.rowCount() == 0
    scene.graph.pause()
    window.close()


@pytest.mark.usefixtures("app")
def test_missing_saved_file_opens_in_editor_and_can_be_replaced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    plugins = {"objects": [BinarySink]}
    window = Window(plugins)
    window.scene.add(BinarySink, QPointF())
    missing = tmp_path / "gone.bin"
    missing.write_bytes(b"x")
    window.scene.graph.set_file(window.scene.graph.nodes[0], "value", str(missing))
    project = tmp_path / "files.dag"
    project.write_text(json.dumps(window.scene.dump()), encoding="utf-8")
    missing.unlink()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(project), ""))
    window.open()
    scene = window.scene
    scene.graph.flush()
    assert window.file == str(project)
    assert str(missing) in window.view.message.text.text()
    sink = scene.graph.nodes[0]
    assert isinstance(sink, BinarySink)
    assert sink.value is None
    assert sink.files == {"value": str(missing)}
    replacement = tmp_path / "found.bin"
    replacement.write_bytes(b"new")
    scene.select_file(sink, "value", str(replacement))
    scene.graph.play()
    scene.graph.flush()
    assert sink.received == b"new"
    scene.graph.pause()
    window.close()


def test_path_input_takes_text_from_an_iterator(tmp_path: pathlib.Path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.json").write_text(json.dumps(name))
    graph = Graph(failed=pytest.fail)
    folder, each, load = graph.add(Directory), graph.add(Iterator), graph.add(ParseJSON)
    graph.connect(folder, "out", each, "sequence")
    graph.connect(each, "out", load, "path")
    folder.path = str(tmp_path)
    graph.play()
    for _ in range(4):
        graph.flush()
    assert load.sent["out"] == "b"


def test_table_opens_each_wired_path_and_reloads_its_current_file(tmp_path: pathlib.Path):
    selected = tmp_path / "selected.csv"
    selected.write_text("trial\nlocal\n")
    trials = tmp_path / "trials"
    trials.mkdir()
    for name in ("a", "b"):
        (trials / f"{name}.csv").write_text(f"trial\n{name}\n")
    graph = Graph(failed=pytest.fail)
    folder, each, table = graph.add(Directory), graph.add(Iterator), graph.add(Table)
    graph.set_file(table, "value", str(selected))
    graph.connect(folder, "out", each, "sequence")
    graph.connect(each, "out", table, "value")
    each.step = True
    folder.path = str(trials)
    graph.play()
    for name in ("a", "b"):
        each.trigger = True
        each.trigger = False
        graph.flush()
        rows = table.sent["out"]
        assert isinstance(rows, tables.Table)
        assert list(rows) == [{"trial": name}]
    (trials / "b.csv").write_text("trial\nc\n")
    table.reload = True
    graph.flush()
    rows = table.sent["out"]
    assert isinstance(rows, tables.Table)
    assert list(rows) == [{"trial": "c"}]
    graph.disconnect(each, "out", table, "value")
    graph.flush()
    rows = table.sent["out"]
    assert isinstance(rows, tables.Table)
    assert list(rows) == [{"trial": "local"}]
