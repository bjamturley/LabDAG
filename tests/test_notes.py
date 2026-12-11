from __future__ import annotations

import json
import pathlib

import pytest
from PyQt6.QtCore import QCoreApplication, QEvent, QPointF, Qt
from PyQt6.QtGui import QColor, QContextMenuEvent, QKeyEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QColorDialog, QFileDialog, QLineEdit, QMenu

import labdag as ld
from labdag.ui import chips as library
from labdag.ui.chips import Chip
from labdag.ui.items import NOTE, NOTE_SIZES, NodeItem, Note
from labdag.ui.scene import Scene
from labdag.ui.view import View
from labdag.ui.window import Window

LEFT = Qt.MouseButton.LeftButton
CTRL = Qt.KeyboardModifier.ControlModifier


class Relay(ld.Node):
    KIND = "test.note_relay"
    value = ld.In(ld.Number)
    out = ld.Out(ld.Number)


PLUGINS = {"values": [Relay]}


@pytest.fixture
def window(app: QApplication):
    window = Window(PLUGINS)
    window.resize(900, 600)
    window.show()
    window.view.centerOn(0, 0)
    window.view.setFocus()
    app.processEvents()
    yield window
    window.close()


def write(window: Window, place: QPointF, text: str) -> Note:
    """Adds a note at a place with the N key, types its text, and leaves it."""
    view = window.view
    QTest.mouseMove(view.viewport(), view.mapFromScene(place))
    QTest.keyClick(view, Qt.Key.Key_N)
    note = window.scene.focusItem()
    assert isinstance(note, Note)
    QTest.keyClicks(view, text)
    QTest.keyClick(view, Qt.Key.Key_Escape)
    return note


def click(window: Window, place: QPointF, *, is_double: bool = False):
    """Clicks a place of the scene, as the window system does."""
    view = window.view
    spot = view.viewport_widget.mapTo(window, view.mapFromScene(place))
    (QTest.mouseDClick if is_double else QTest.mouseClick)(window.windowHandle(), LEFT, pos=spot)


def drag(view: View, start: QPointF, end: QPointF):
    QTest.mousePress(view.viewport(), LEFT, pos=view.mapFromScene(start))
    QTest.mouseMove(view.viewport(), view.mapFromScene(end))
    QTest.mouseRelease(view.viewport(), LEFT, pos=view.mapFromScene(end))


def test_n_adds_a_note_at_the_pointer_that_takes_text_and_undo(window: Window):
    view, scene = window.view, window.scene
    QTest.mouseMove(view.viewport(), view.mapFromScene(QPointF(104, 46)))
    QTest.keyClick(view, Qt.Key.Key_N)
    note = scene.focusItem()
    assert isinstance(note, Note)
    assert note.pos() == QPointF(100, 50)
    assert not scene.notes
    assert not window.is_modified
    held = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_N, Qt.KeyboardModifier.NoModifier, "n", True)
    QCoreApplication.sendEvent(view, held)
    assert note.toPlainText() == ""
    assert scene.focusItem() is note
    QTest.keyClick(window.windowHandle(), Qt.Key.Key_Z)
    QTest.keyClicks(view, "one")
    QTest.keyClick(view, Qt.Key.Key_Return)
    QTest.keyClick(view, Qt.Key.Key_N)
    assert note.toPlainText() == "zone\nn"
    assert not view.tie_button.isChecked()
    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert scene.notes == [note]
    assert scene.focusItem() is None
    assert window.is_modified
    assert scene.dump()["notes"] == [{**NOTE, "text": "zone\nn", "position": [100, 50]}]
    QTest.keyClick(view, Qt.Key.Key_Z, CTRL)
    assert not scene.notes
    assert note.scene() is None
    assert "notes" not in scene.dump()
    QTest.keyClick(view, Qt.Key.Key_Z, CTRL | Qt.KeyboardModifier.ShiftModifier)
    assert scene.notes == [note]
    assert note.scene() is scene
    assert note.toPlainText() == "zone\nn"


def test_note_without_text_leaves_the_canvas(window: Window):
    view, scene = window.view, window.scene
    QTest.mouseMove(view.viewport(), view.mapFromScene(QPointF(100, 50)))
    QTest.keyClick(view, Qt.Key.Key_N)
    blank = scene.focusItem()
    assert blank is not None
    QTest.keyClicks(view, "  ")
    click(window, QPointF(-300, 150))
    assert blank.scene() is None
    assert scene.focusItem() is None
    assert not scene.notes
    assert not scene.undos
    assert not window.is_modified

    note = write(window, QPointF(100, 50), "Keep")
    click(window, note.sceneBoundingRect().center(), is_double=True)
    assert scene.focusItem() is note
    assert note.textCursor().selectedText() == "Keep"
    QTest.keyClick(view, Qt.Key.Key_Delete)
    assert scene.notes == [note]
    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert not scene.notes
    assert note.scene() is None
    scene.undo()
    assert scene.notes == [note]
    assert note.toPlainText() == "Keep"
    assert note.scene() is scene


def test_note_button_places_a_note_at_the_next_click(window: Window):
    view, scene = window.view, window.scene
    assert view.note_button.geometry().bottom() < view.tie_button.geometry().top()
    QTest.mouseClick(view.note_button, LEFT)
    assert view.note_button.isChecked()
    assert view.viewport_widget.cursor().shape() == Qt.CursorShape.IBeamCursor
    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert not view.note_button.isChecked()
    QTest.mouseClick(view.note_button, LEFT)
    QTest.mouseClick(view.tie_button, LEFT)
    assert view.tie_button.isChecked()
    assert not view.note_button.isChecked()
    QTest.mouseClick(view.note_button, LEFT)
    assert view.note_button.isChecked()
    assert not view.tie_button.isChecked()
    QTest.mouseClick(view.viewport(), LEFT, pos=view.mapFromScene(QPointF(-100, -75)))
    note = scene.focusItem()
    assert isinstance(note, Note)
    assert note.pos() == QPointF(-100, -75)
    assert not view.note_button.isChecked()
    QTest.keyClicks(view, "Here")
    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert [note.style["text"] for note in scene.notes] == ["Here"]

    QTest.mouseMove(window.play_button)
    QTest.keyClick(view, Qt.Key.Key_N)
    assert view.note_button.isChecked()
    assert scene.focusItem() is None
    assert len(scene.notes) == 1
    QTest.keyClick(view, Qt.Key.Key_Escape)

    node = scene.add(Relay, QPointF(0, 100))
    assert node is not None
    field = scene.node_items[node].fields[node, "value"][0]
    assert isinstance(field, QLineEdit)
    proxy = field.window().graphicsProxyWidget()
    assert proxy is not None
    proxy.setFocus()
    field.setFocus()
    QTest.mouseMove(view.viewport(), view.mapFromScene(QPointF(-200, -200)))
    QTest.keyClick(view, Qt.Key.Key_N)
    assert "n" in field.text()
    assert len(scene.items()) == len(scene.notes) + 5
    assert not view.note_button.isChecked()


def test_note_moves_scales_recolors_and_reopens(
    window: Window, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    view, scene = window.view, window.scene
    note = write(window, QPointF(0, 0), "Stage one")
    center = note.sceneBoundingRect().center()
    drag(view, center, center + QPointF(60, 35))
    assert note.pos() == QPointF(50, 25)
    scene.undo()
    assert note.pos() == QPointF(0, 0)
    scene.redo()

    assert not note.corner.isVisible()
    click(window, note.sceneBoundingRect().center())
    assert note.isSelected()
    assert note.corner.isVisible()
    box = note.boundingRect()
    grip = note.corner.mapToScene(QPointF(-5, -5))
    drag(view, grip, grip + QPointF(box.width(), box.height()))
    assert note.style["size"] == pytest.approx(2 * NOTE["size"], rel=0.1)
    assert note.boundingRect().width() == pytest.approx(2 * box.width(), rel=0.1)
    grip = note.corner.mapToScene(QPointF(-5, -5))
    drag(view, grip, note.pos())
    assert note.style["size"] == NOTE_SIZES[0]
    scene.undo()
    assert note.style["size"] == pytest.approx(2 * NOTE["size"], rel=0.1)
    assert note.font().pointSizeF() == note.style["size"]

    monkeypatch.setattr(QMenu, "exec", lambda menu, *_args: menu.actions()[0].trigger())
    monkeypatch.setattr(QColorDialog, "getColor", lambda *_args: QColor("#235789"))
    point = view.mapFromScene(note.sceneBoundingRect().center())
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, view.viewport_widget.mapToGlobal(point))
    QCoreApplication.sendEvent(view.viewport(), event)
    assert note.style["color"] == "#235789"
    assert note.defaultTextColor() == QColor("#235789")

    click(window, note.sceneBoundingRect().center(), is_double=True)
    QTest.keyClicks(view, "Stage two")
    path = tmp_path / "notes.dag"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(path), ""))
    window.save_as()
    assert scene.focusItem() is None
    assert note.style["text"] == "Stage two"
    saved_graph = scene.dump()
    assert json.loads(path.read_text())["notes"] == saved_graph["notes"]
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(path), ""))
    window.open()
    scene = window.scene
    (reopened,) = scene.notes
    assert scene.dump() == saved_graph
    assert reopened.toPlainText() == "Stage two"
    assert reopened.pos() == QPointF(50, 25)
    assert reopened.defaultTextColor() == QColor("#235789")
    click(window, reopened.sceneBoundingRect().center())
    QTest.keyClick(view, Qt.Key.Key_Delete)
    assert not scene.notes
    assert reopened.scene() is None
    QTest.keyClick(view, Qt.Key.Key_Z, CTRL)
    assert scene.dump() == saved_graph


def test_notes_copy_with_the_selection_and_stay_at_their_level(window: Window):
    view, scene = window.view, window.scene
    first = scene.add(Relay, QPointF(0, 100))
    second = scene.add(Relay, QPointF(300, 100))
    assert first is not None
    assert second is not None
    scene.graph.connect(first, "out", second, "value")
    scene.sync_canvas()
    label = write(window, QPointF(0, 25), "Relays")
    other = write(window, QPointF(-300, -150), "Apart")

    QTest.keyClick(view, Qt.Key.Key_A, CTRL)
    assert label.isSelected()
    assert other.isSelected()
    other.setSelected(False)
    scene.copy()
    scene.paste()
    copy = scene.notes[-1]
    assert len(scene.notes) == 3
    assert len(scene.graph.nodes) == 4
    assert copy.isSelected()
    assert copy.pos() == QPointF(50, 75)
    assert copy.style == label.style
    assert copy.style is not label.style
    scene.undo()
    assert scene.notes == [label, other]
    assert copy.scene() is None

    scene.clearSelection()
    for item in (scene.node_items[first], scene.node_items[second], label):
        item.setSelected(True)
    scene.chip_selection()
    selected = scene.selectedItems()[0]
    assert isinstance(selected, NodeItem)
    chip = selected.node
    assert isinstance(chip, Chip)
    assert label.level is chip
    assert other.level is None
    assert not label.isVisible()
    assert other.isVisible()
    saved_graph = scene.dump()
    assert [(note["text"], note.get("chip")) for note in saved_graph["notes"]] == [
        ("Relays", 0),
        ("Apart", None),
    ]
    scene.enter(chip)
    assert label.isVisible()
    assert not other.isVisible()
    inside = write(window, QPointF(300, 25), "Inside")
    assert inside.level is chip
    scene.enter(None)
    assert not inside.isVisible()

    restored = Scene.load(PLUGINS, json.loads(json.dumps(scene.dump())))
    assert restored.dump() == scene.dump()
    assert [note.isVisible() for note in restored.notes] == [False, True, False]

    scene.save_chip(chip, "Pair")
    stored = json.loads((library.CHIPS / "Pair.dag").read_text())
    assert [note["text"] for note in stored["notes"]] == ["Relays", "Inside"]
    assert all("chip" not in note for note in stored["notes"])
    scene.insert_chip("Pair", QPointF(0, 300))
    selected = scene.selectedItems()[0]
    assert isinstance(selected, NodeItem)
    fetched = selected.node
    assert [note.style["text"] for note in scene.notes if note.level is fetched] == [
        "Relays",
        "Inside",
    ]

    scene.clearSelection()
    scene.node_items[chip].setSelected(True)
    scene.delete()
    assert label.scene() is None
    assert inside.scene() is None
    assert [note.style["text"] for note in scene.notes] == ["Apart", "Relays", "Inside"]
    scene.undo()
    assert label.level is chip
    assert inside.level is chip
    assert len(scene.notes) == 5
    scene.undo()
    assert len(scene.notes) == 3
    scene.undo()
    assert scene.notes == [label, other]
    assert inside.scene() is None
    scene.undo()
    assert label.level is None
    assert label.isVisible()
    assert scene.notes == [label, other]


@pytest.mark.usefixtures("app")
def test_canvas_file_requires_text_in_each_note():
    scene = Scene(PLUGINS)
    saved_graph = {"nodes": [], "wires": [], "chips": [], "notes": [{**NOTE, "position": [0, 0]}]}
    with pytest.raises(ValueError, match="A note requires text"):
        scene.insert(saved_graph, QPointF())
    saved_graph["notes"] = [{**NOTE, "text": "Kept", "position": [0, 0]}, {"text": "Bare"}]
    with pytest.raises(KeyError):
        scene.insert(saved_graph, QPointF())
    assert not scene.notes
    assert not scene.items()
    assert not scene.undos


def test_canvas_of_notes_asks_before_it_closes(app: QApplication, monkeypatch: pytest.MonkeyPatch):
    window = Window(PLUGINS)
    window.show()
    window.view.setFocus()
    app.processEvents()
    write(window, QPointF(0, 0), "Only a note")
    asked = []
    monkeypatch.setattr(
        "labdag.ui.window.QMessageBox.question",
        lambda *args: asked.append(args[2]) or args[3].__class__.Discard,
    )
    window.close()
    assert asked == ["Save this canvas?"]
