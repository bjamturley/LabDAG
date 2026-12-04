"""The node editor: a canvas that shows a graph and edits it."""

import ctypes
import json
import logging
import re
import sys
import threading
from collections import defaultdict
from datetime import datetime
from functools import partial
from graphlib import TopologicalSorter
from html import escape
from itertools import chain
from math import isfinite
from pathlib import Path as FilePath

import numpy as np
from PyQt6.QtCore import (
    QAbstractListModel,
    QDate,
    QEvent,
    QIODevice,
    QLineF,
    QMimeDatabase,
    QPointF,
    QRect,
    QRectF,
    QSaveFile,
    QSize,
    Qt,
    QTime,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QFontInfo,
    QFontMetrics,
    QIcon,
    QImageReader,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QTransform,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QAbstractScrollArea,
    QApplication,
    QCalendarWidget,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsProxyWidget,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMenuBar,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTimeEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from labdag.geometry import GeometryNode
from labdag.graph import Bool, FileInput, Graph, In, Node, Out, Path, Stack, Trigger
from labdag.loader import ORDER
from labdag.preview import FIGURE, SMALLEST, form
from labdag.video import animated_image
from labdag.wires import Wire, ZipTie

log = logging.getLogger(__name__)

# Windows can suppress touchpad drags during a letter keypress in the foreground app.
set_max_touchpad_sensitivity = (
    getattr(ctypes.WinDLL("user32", use_last_error=True), "SetMaxTouchpadSensitivity", None)
    if sys.platform == "win32"
    else None
)

PORT_RADIUS = 7
GRID = 25
FILES = "LabDAG (*.dag)"
ICONS = FilePath(__file__).with_name("icons")
PLUGIN_LABELS = {
    "freesurfer": "FreeSurfer", "matlab": "MATLAB", "mouselite": "MouseLite",
    "mne": "MNE",
}
# The folder that keeps the chip configurations. Each is a .dag file of the name of its chip,
# which describes the inside of the chip.
CHIPS = FilePath(__file__).parent.parent / "chips"
# The length of the wire that leads from a port inside a chip to a node outside the chip.
LEAD = 50
# The delay after a graph edit before autosave, in milliseconds.
SETTLE = 300
# The longest that the graph runs before the window handles its own events again, in seconds.
SLICE = 0.02
# The time between two refreshes of the values on the canvas, in milliseconds.
REFRESH = 33
# The size of the list that shows the items of an array.
LIST = QSize(160, 220)

PANEL = """
QLineEdit:disabled, QComboBox:disabled { color: palette(text); }
QLineEdit:read-only { background: palette(window); }
QPushButton[choice] { border: 1px solid palette(mid); padding: 2px 8px; background: palette(base); }
QPushButton[choice]:checked { background: palette(highlight); color: palette(highlighted-text); }
QToolButton { border: none; }
QLineEdit[title] { background: transparent; border: none; font-weight: bold; }
"""
BUTTON = """
QToolButton { border: none; border-radius: 4px; padding: 6px; background: #dcdcdc; }
QToolButton:hover { background: #cacaca; }
QToolButton:disabled { background: transparent; color: palette(text); font-weight: bold; }
QToolButton::menu-indicator { image: none; }
"""
SHELF = """
QFrame#chipPanel { background: palette(base); border: 1px solid palette(mid); border-radius: 7px; }
QFrame#chipRows { border-top: 1px solid palette(midlight); }
QLabel { border: none; color: palette(dark); padding: 4px; }
QPushButton, QToolButton { border: 1px solid transparent; border-radius: 4px;
    padding: 4px 6px; background: transparent; }
QPushButton { text-align: left; font-weight: bold; }
QPushButton:hover, QToolButton:hover { background: palette(alternate-base); }
QPushButton:focus, QToolButton:focus { border: 1px solid palette(highlight); }
"""
# The parts of the look of a node or a chip that a saved graph keeps.
LOOK = ("title", "color", "size", "minimized", "flipped")


class Chip:
    """A group of nodes and chips that the canvas shows as one node.

    The chip shows each port of the nodes inside it that has no link, or that has a link to a
    node outside the chip. A named chip keeps its own copy of a library configuration.
    """

    def __init__(self, name: str | None):
        self.name = name


def configurations() -> dict[str, FilePath]:
    """Finds the chip configurations, and gives the file of each by the name of its chip."""
    files = sorted(CHIPS.rglob("*.dag"), key=lambda file: file.stem.lower())
    root = CHIPS.resolve()
    return {file.stem: file for file in files if file.resolve().is_relative_to(root)}


def chip_file(name):
    """Resolve a chip name to a file inside the chip library."""
    if not name or name in {".", ".."} or re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
        raise ValueError("Use a filename without directory or reserved characters.")
    path = configurations().get(name, CHIPS / f"{name}.dag")
    if not path.resolve().is_relative_to(CHIPS.resolve()):
        raise ValueError("The chip file must stay inside the chips folder.")
    return path


def store(path, data: dict):
    """Write JSON to the chosen file atomically."""
    text = json.dumps(data, indent=2).encode("utf-8")
    file = QSaveFile(str(path))
    if not file.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(file.errorString())
    if file.write(text) != len(text) or not file.commit():
        raise OSError(file.errorString())


def title(cls) -> str:
    """Uses the node's title or adds spaces between words in its class name."""
    if label := getattr(cls, "TITLE", None):
        return label
    if cls.__name__ in PLUGIN_LABELS.values():
        return cls.__name__
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", cls.__name__)


def beside(*widgets):
    """Puts widgets side by side in one widget."""
    box = QWidget()
    layout = QHBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    return box


def icon(name):
    return QIcon(str(ICONS / f"{name}.svg"))


def icon_button(name, label, parent=None, **options):
    return QToolButton(parent, icon=icon(name), toolTip=label, accessibleName=label, **options)


# An editor factory takes a function that sends a value to the port. It returns the editor
# widget and a function that shows a value in it.


def line_editor(parse, send):
    """A text field that sends its content on Enter, or when it loses focus after an edit.

    The field returns to the value it showed when `parse` rejects the content.
    """
    edit = QLineEdit()
    edit.setMinimumWidth(110)
    latest = None

    def show(value):
        nonlocal latest
        latest = value
        if not edit.isModified():
            edit.setText(form(value))
            edit.setCursorPosition(0)

    def commit():
        edit.setModified(False)
        try:
            send(parse(edit.text()))
        except ValueError:
            show(latest)

    edit.returnPressed.connect(commit)
    edit.editingFinished.connect(lambda: edit.isModified() and commit())
    return edit, show


class Items(QAbstractListModel):
    """The items of an array or a list, one to a row."""

    rows = ()

    def rowCount(self, parent=None):
        return len(self.rows)

    def data(self, index, role):
        if role == Qt.ItemDataRole.DisplayRole:
            return str(self.rows[index.row()])
        return None


class Viewer(QLineEdit):
    """A field that only shows values. A click on an array or a list opens its items."""

    def __init__(self):
        super().__init__(readOnly=True)
        self.setMinimumWidth(110)
        self.items = Items()
        self.list = QListView()
        self.list.setModel(self.items)
        # A plain widget as the popup closes on a press outside it.
        self.popup = beside(self.list)
        self.popup.setParent(self, Qt.WindowType.Popup)

    def display(self, value):
        self.setText(form(value))
        self.setCursorPosition(0)
        self.items.beginResetModel()
        if isinstance(value, np.ndarray):
            value = value.ravel()
        self.items.rows = value if isinstance(value, np.ndarray | list) else ()
        self.items.endResetModel()

    def mousePressEvent(self, event):
        if len(self.items.rows):
            self.popup.setGeometry(QRect(self.mapToGlobal(self.rect().bottomLeft()), LIST))
            self.popup.show()


def path_editor(send, mode=QFileDialog.FileMode.AnyFile, file_filter=""):
    """A text field for a path, with a button that picks a file or folder."""
    edit, show = line_editor(str, send)
    folder = mode == QFileDialog.FileMode.Directory
    browse = icon_button("open", "Browse for a folder" if folder else "Browse for a file")

    def pick():
        window = QApplication.activeWindow()
        if folder:
            path = QFileDialog.getExistingDirectory(window, "Choose Folder", edit.text())
        elif mode == QFileDialog.FileMode.ExistingFile:
            path, _ = QFileDialog.getOpenFileName(window, "Open File", edit.text(), file_filter)
        else:
            options = QFileDialog.Option.DontConfirmOverwrite
            path, _ = QFileDialog.getSaveFileName(
                window, "Choose File", edit.text(), options=options
            )
        if path:
            send(path)

    browse.clicked.connect(pick)
    return beside(edit, browse), show


def datetime_editor(port, send):
    """Pairs text entry with a calendar, a time selector, or both."""
    kind = port.type.name
    label = "Choose " + ("date and time" if kind == "Datetime" else kind.lower())
    button = icon_button("clock" if kind == "Time" else "calendar", label)
    current = None

    def show(value):
        nonlocal current
        current = value
        display(value)

    def submit(value):
        show(value)
        send(value)

    edit, display = line_editor(port.type.parse, submit)

    def pick():
        value = current if current is not None else port.type.default
        initial = current if current is not None else datetime.now()
        dialog = QDialog(QApplication.activeWindow())
        dialog.setWindowTitle(label)
        layout = QFormLayout(dialog)
        if kind != "Time":
            calendar = QCalendarWidget()
            calendar.setDateRange(QDate(1, 1, 1), QDate(9999, 12, 31))
            calendar.setSelectedDate(QDate(initial.year, initial.month, initial.day))
            layout.addRow(calendar)
        if kind != "Date":
            clock = QTimeEdit(QTime(initial.hour, initial.minute, initial.second))
            clock.setDisplayFormat("HH:mm:ss")
            layout.addRow("&Time", clock)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            parts = {}
            if kind != "Time":
                day = calendar.selectedDate().toPyDate()
                parts.update(year=day.year, month=day.month, day=day.day)
            if kind != "Date":
                hour = clock.time().toPyTime()
                parts.update(hour=hour.hour, minute=hour.minute, second=hour.second)
            submit(value.replace(**parts))
        dialog.deleteLater()

    button.clicked.connect(pick)
    return beside(edit, button), show


def bool_editor(send):
    """Two buttons, of which the one for the value is down."""
    buttons = {value: QPushButton(form(value), checkable=True) for value in (True, False)}
    for value, button in buttons.items():
        button.setProperty("choice", True)
        button.setAutoExclusive(True)
        button.clicked.connect(lambda _, value=value: send(value))
    return beside(*buttons.values()), lambda value: buttons[bool(value)].setChecked(True)


def choice_editor(port, send):
    box = QComboBox()
    box.textActivated.connect(send)
    choices = ()

    def show(value):
        nonlocal choices
        if choices != port.choices:
            choices = port.choices
            box.clear()
            box.addItems(sorted(choices, key=str.casefold) if port.sort_choices else choices)
        index = box.findText(value)
        if index < 0:
            box.setPlaceholderText(f"{value} (unavailable)")
        box.setCurrentIndex(index)

    return box, show


EDITORS = {Bool: bool_editor, Path: path_editor}


def editor(port: In | Out, send):
    """Builds the editor that shows the values of a port."""
    if isinstance(port, FileInput):
        return path_editor(
            send,
            QFileDialog.FileMode.Directory if port.directory else QFileDialog.FileMode.ExistingFile,
        )
    if getattr(port, "choices", ()):
        return choice_editor(port, send)
    if isinstance(port, In) and port.type.name in {"Date", "Time", "Datetime"}:
        return datetime_editor(port, send)
    if port.type in EDITORS:
        return EDITORS[port.type](send)
    if port.type.parse:
        if isinstance(port, In) and port.default is None:
            edit, show = line_editor(lambda text: port.type.parse(text) if text else None, send)
        else:
            edit, show = line_editor(port.type.parse, send)
        if isinstance(port, In) and port.masked:
            edit.setEchoMode(QLineEdit.EchoMode.Password)
        return edit, show
    viewer = Viewer()
    return viewer, viewer.display


class Port(QGraphicsEllipseItem):
    """The handle of a port of a node, on the item of the node or on the item of a chip that
    holds the node. A drag from one port to another links them.

    A right click toggles the lock. A locked handle shows a padlock. An open output shows an arrow.
    """

    ARROW = (QLineF(-3.5, 0, 3.5, 0), QLineF(1, -2.5, 3.5, 0), QLineF(1, 2.5, 3.5, 0))

    def __init__(self, item, node, name):
        super().__init__(-PORT_RADIUS, -PORT_RADIUS, 2 * PORT_RADIUS, 2 * PORT_RADIUS, item)
        self.node, self.name, self.is_output = node, name, name in node.outputs
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)

    @property
    def direction(self):
        """Horizontal direction away from the node at this port."""
        return 1 if self.is_output != self.parentItem().look.get("flipped", False) else -1

    def paint(self, painter, option, widget):
        super().paint(painter, option, widget)
        painter.setPen(QPen(Qt.GlobalColor.white, 1.5))
        if self.name in self.node.locked:
            painter.drawArc(QRectF(-2, -4, 4, 5), 0, 180 * 16)
            painter.setBrush(Qt.GlobalColor.white)
            painter.drawRoundedRect(QRectF(-3, -1, 6, 4.5), 0.7, 0.7)
        elif self.is_output:
            painter.scale(self.direction, 1)
            painter.drawLines(self.ARROW)

    def mousePressEvent(self, event):
        """Starts a wire here. A linked input picks up its latest wire from the far end."""
        wires = reversed(self.scene().wires.values())
        self.linked = next((wire for wire in wires if wire.target is self), None)
        if self.linked:
            self.linked.hide()
        self.origin = self.linked.source if self.linked else self
        self.wire = Wire(self.origin)
        self.scene().addItem(self.wire)

    def mouseMoveEvent(self, event):
        self.wire.draw(event.scenePos())

    def mouseReleaseEvent(self, event):
        scene = self.scene()
        scene.removeItem(self.wire)
        hits = (item for item in scene.items(event.scenePos()) if isinstance(item, Port))
        target = next(hits, None)
        if target is not self:
            previous = (
                (self.origin.node, self.origin.name, self.node, self.name) if self.linked else None
            )
            scene.link(self.origin, target, replace=previous)
        # The canvas renews the item of a chip whose ports changed, once this event ends.
        QTimer.singleShot(0, scene.rewire)


class Grip(QLabel):
    """The handle of a stack entry.

    A drag calls `hover` with the height of the pointer as it moves, and `drop` with the height
    where it lets go.
    """

    def __init__(self, hover, drop):
        super().__init__(toolTip="Drag to reorder", accessibleName="Reorder entry")
        self.setPixmap(icon("grip").pixmap(QSize(14, 16), self.devicePixelRatioF()))
        self.hover, self.drop = hover, drop
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def height(self, event):
        return self.mapTo(self.window(), event.position().toPoint()).y()

    def mousePressEvent(self, event):
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        self.hover(self.height(event))

    def mouseReleaseEvent(self, event):
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.drop(self.height(event))


class Title(QLineEdit):
    """The title of a node. It takes text during an edit, which Enter or a click elsewhere ends."""

    # Carries the text when an edit ends.
    renamed = pyqtSignal(str)

    def __init__(self, text):
        super().__init__(text, readOnly=True, alignment=Qt.AlignmentFlag.AlignCenter)
        self.setProperty("title", True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setMinimumWidth(self.fontMetrics().horizontalAdvance(text) + 24)
        self.editingFinished.connect(self.finish)

    def edit(self):
        self.setReadOnly(False)
        self.selectAll()
        self.window().graphicsProxyWidget().setFocus()
        self.setFocus()

    def finish(self):
        if not self.isReadOnly():
            self.setReadOnly(True)
            self.renamed.emit(self.text())

    def mousePressEvent(self, event):
        if self.isReadOnly():
            event.ignore()
        else:
            super().mousePressEvent(event)


class Corner(QGraphicsPathItem):
    """The handle at the corner of a node that has a figure. A drag resizes the figure."""

    def __init__(self, item):
        super().__init__(item)
        mark = QPainterPath()
        mark.addPolygon(QPolygonF([QPointF(-3, -14), QPointF(-3, -3), QPointF(-14, -3)]))
        self.setPath(mark)
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setBrush(QColor("#b0b0b0"))
        self.setCursor(Qt.CursorShape.SizeFDiagCursor)

    def mousePressEvent(self, event):
        self.size = self.parentItem().figure.size()

    def mouseMoveEvent(self, event):
        moved = event.scenePos() - event.buttonDownScenePos(Qt.MouseButton.LeftButton)
        self.parentItem().resize(self.size + QSize(int(moved.x()), int(moved.y())))


class NodeItem(QGraphicsItem):
    """A node or a chip on the canvas.

    Below the title, each input has a row that shows its value: in an editor while the input has
    no link. An output that passes an input on has its handle on that input's row. Each other
    output has a row of its own. A Trigger input has a button that fires it, and the one named
    `trigger` has its handle beside the title. Each stack entry has a grip that reorders it and
    a button that removes it, and each stack ends in a button that adds an entry. A line shows
    where a dragged entry lands. The figure of a node that has one comes last, with a corner
    that resizes it.

    A double click on the header edits the title. The flip button swaps the sides of the inputs
    and outputs. The collapse button hides the body and brings the wires together at one point
    on each side.

    A chip has the rows of the ports it shows: the inputs of every node, then the outputs. Each
    label starts with the title of the node. The button at the left of the header enters the
    chip, as a double click below the header does.

    The item keeps its handles, its rows, and its fields by port: a node and the name of a port
    of the node.
    """

    def __init__(self, node, scene, look):
        super().__init__()
        self.node, self.look = node, look
        chip = isinstance(node, Chip)
        self.minimized = look.get("minimized", False)
        self.figure = None if chip or self.minimized else node.figure()
        self.editable_figure = hasattr(self.figure, "bind_editor")
        self.hidden = {
            owner: frozenset(owner.hidden_ports())
            for owner in (scene.members(node) if chip else [node])
            if type(owner).hidden_ports is not Node.hidden_ports
        }
        # The ports that a chip shows.
        self.shows = scene.exposed(node) if chip else []
        color = scene.appearance(node).get("color")
        self.color = QColor(color) if color else None
        # The widget that shows the value of each port, and the function that shows a value in it.
        self.fields = {}
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
            | QGraphicsItem.GraphicsItemFlag.ItemSendsScenePositionChanges
        )

        def fire(owner, name):
            """Builds the button that fires a Trigger input."""
            button = icon_button("trigger", f"Fire {name}")
            button.clicked.connect(
                lambda: [scene.graph.send(owner, name, value) for value in (True, False)]
            )
            return button

        def field(owner, name):
            port = owner.inputs.get(name) or owner.outputs[name]
            if port.type == Trigger:
                return fire(owner, name) if name in owner.inputs else None
            if isinstance(port, In) and port.type.load_file:
                picker, display = path_editor(
                    partial(scene.select_file, owner, name),
                    mode=QFileDialog.FileMode.ExistingFile,
                    file_filter=port.type.file_filter,
                )
                viewer = Viewer()
                widget = QStackedWidget()
                widget.addWidget(picker)
                widget.addWidget(viewer)

                def show(value):
                    if scene.graph.sources(owner, name):
                        widget.setCurrentWidget(viewer)
                        viewer.display(value)
                    else:
                        if widget.currentWidget() is viewer:
                            viewer.display(None)
                        widget.setCurrentWidget(picker)
                        display(owner.files.get(name, value))

                made = widget, show
            else:
                made = editor(port, partial(scene.send, owner, name))
            self.fields[owner, name] = made
            made[1](owner.values.get(name, owner.sent.get(name)))
            return made[0]

        def label(owner, name, named):
            """Builds the label of a port. On a chip, it starts with the title of the node."""
            name = name.replace("_", " ")
            if chip:
                return QLabel(f"{scene.title(owner)} {name}" if named else scene.title(owner))
            return QLabel(name) if named else None

        self.panel = QFrame()
        self.panel.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.panel.setStyleSheet(PANEL)
        column = QVBoxLayout(self.panel)
        column.setContentsMargins(16, 0, 16, 10)
        self.title = Title(scene.title(node))
        if not chip:
            self.title.setToolTip(type(node).__doc__ or "")
        if self.color:
            ink = "white" if self.color.lightness() < 128 else "black"
            self.title.setStyleSheet(f"color: {ink};")

        self.title.renamed.connect(partial(scene.rename, node))
        self.top = QWidget()
        top = QGridLayout(self.top)
        top.setContentsMargins(0, 8, 0, 8)
        top.addWidget(self.title, 0, 1)
        top.setColumnStretch(1, 1)
        # The ports of the node itself. The ports on a chip belong to the nodes inside it.
        own = {} if chip else node.ports
        head = (
            "trigger"
            if isinstance(trigger := own.get("trigger"), In)
            and trigger.type == Trigger
            and "trigger" not in self.hidden.get(node, ())
            else None
        )
        # The button that fires the trigger whose handle sits beside the title.
        self.starter = fire(node, head) if head else None
        if self.starter:
            top.addWidget(self.starter, 0, 0, Qt.AlignmentFlag.AlignLeft)
        # The button that enters a chip.
        self.opener = icon_button("enter", "Enter chip", self.top) if chip else None
        if self.opener:
            top.addWidget(self.opener, 0, 0, Qt.AlignmentFlag.AlignLeft)
            self.opener.clicked.connect(lambda: QTimer.singleShot(0, partial(scene.enter, node)))

        def flip(flipped):
            look["flipped"] = flipped
            self.arrange()
            scene.trace(self)
            scene.edited.emit()

        self.flipper = icon_button(
            "flip", "Flip port sides", self.top, checkable=True, checked=look.get("flipped", False)
        )
        self.flipper.toggled.connect(flip)

        def fold():
            look["minimized"] = not self.minimized
            scene.rebuild_later(node)

        self.folder = icon_button(
            "plus" if self.minimized else "minus",
            "Expand" if self.minimized else "Collapse",
            self.top,
        )
        self.folder.clicked.connect(fold)
        buttons = QHBoxLayout()
        buttons.setSpacing(2)
        buttons.addWidget(self.flipper)
        buttons.addWidget(self.folder)
        top.addLayout(buttons, 0, 2)
        top.setColumnMinimumWidth(0, buttons.sizeHint().width())
        column.addWidget(self.top)
        # The row of each port that has a handle.
        self.anchors = {(node, head): self.top} if head else {}

        def rows(owner, ports, prefix, outputs):
            """Lists the rows for the inputs, or for the outputs that pass no input on.

            The ports are those of a node or those of one stack entry. Each row is the list
            of its widgets and the list of the ports whose handles sit on it. An input has a
            label if its scope has more inputs and it has no choices to show. So does a Trigger
            input that no output passes on. The button of a Trigger input comes before its label.
            A chip has the rows of the ports it shows. An output has a row of its own there if
            the chip shows it without the input it passes on.
            """

            def shown(name):
                return not chip or (owner, prefix + name) in self.shows

            if owner in self.hidden:
                ports = {n: p for n, p in ports.items() if prefix + n not in self.hidden[owner]}
            inputs = [
                name for name, port in ports.items() if isinstance(port, In) and not port.beside
            ]
            passed = {
                port.beside: name
                for name, port in ports.items()
                if isinstance(port, Out) and port.beside in inputs and shown(port.beside)
            }
            if outputs:
                alone = [
                    name
                    for name, port in ports.items()
                    if isinstance(port, Out) and name not in passed.values()
                ]
                return [
                    ([label(owner, name, len(alone) > 1), field(owner, prefix + name)], [name])
                    for name in alone
                    if shown(name)
                ]
            if head and not prefix:
                inputs.remove(head)
                if head in passed:
                    self.anchors[owner, passed[head]] = self.top
            listed = []
            stack_outputs = prefix and any(isinstance(port, Out) for port in ports.values())
            for name in filter(shown, inputs):
                side = [
                    field(owner, prefix + other)
                    for other, port in ports.items()
                    if isinstance(port, In) and port.beside == name
                ]
                handles = [name]
                display = name
                out = passed.get(name)
                if out and shown(out):
                    handles.append(out)
                    if ports[out].show_value:
                        display = out
                named = (
                    len(inputs) > 1
                    or (self.editable_figure and not prefix)
                    or (stack_outputs and name not in passed and not side)
                    or (ports[name].type == Trigger and name not in passed)
                )
                if display != name and name == "value":
                    named = False
                tag = label(owner, name, named and not ports[name].choices)
                widgets = [tag, *side, field(owner, prefix + display)]
                listed.append((widgets[::-1] if ports[name].type == Trigger else widgets, handles))
            return listed

        def lay(owner, listed, prefix=""):
            """Adds rows to the panel and returns the first one."""
            first = None
            for widgets, names in listed:
                row = beside(*(widget for widget in widgets if widget is not None))
                row.setMinimumHeight(2 * PORT_RADIUS)
                column.addWidget(row)
                self.anchors.update({(owner, prefix + name): row for name in names})
                first = first or row
            return first

        def scopes(owner):
            """Lists the ports of a node outside its stacks, then those of each stack entry.

            Each scope comes with the start of the names of its ports on the node.
            """
            yield {n: port for n, port in owner.ports.items() if not isinstance(port, Stack)}, ""
            for stack, declared in owner.ports.items():
                if isinstance(declared, Stack):
                    for key in owner.stacks[stack]:
                        yield declared.ports, f"{stack}.{key}."

        def add_figure():
            size = QSize(*look["size"]) if "size" in look else getattr(node, "figure_size", FIGURE)
            self.figure.setFixedSize(size)
            column.addWidget(self.figure)
            scene.graph.call(node.draw, self.figure)

        if self.minimized:
            column.setContentsMargins(16, 0, 16, 0)
            handles = (
                self.shows
                if chip
                else (
                    (node, name)
                    for name, port in (node.inputs | node.outputs).items()
                    if (isinstance(port, Out) or not port.beside)
                    and name not in self.hidden.get(node, ())
                    and name.partition(".")[0] not in self.hidden.get(node, ())
                )
            )
            self.anchors.update(dict.fromkeys(handles, self.top))
        else:
            for outputs in (False, True) if chip else ():
                for owner in dict.fromkeys(owner for owner, _ in self.shows):
                    for ports, prefix in scopes(owner):
                        lay(owner, rows(owner, ports, prefix, outputs), prefix)
                    if not outputs and isinstance(owner, GeometryNode):
                        reference = self.anchors.get((owner, "reference"))
                        if reference is not None:
                            column.addWidget(reference)
            fixed = next(scopes(node))[0] if not chip else {}
            lay(node, rows(node, fixed, "", outputs=False))
            if self.editable_figure:
                lay(node, rows(node, fixed, "", outputs=True))
                self.figure.bind_editor(scene)
                add_figure()
            for stack, declared in own.items():
                if not isinstance(declared, Stack) or stack in self.hidden.get(node, ()):
                    continue
                # The key and first row of each entry, for the grips to find where they land.
                entries = []
                grow = icon_button("plus", "Add entry")
                grow.clicked.connect(lambda _, stack=stack: scene.push(node, stack))
                # The line that shows where a dragged entry lands.
                marker = QFrame(self.panel)
                marker.setStyleSheet("background: palette(highlight);")
                marker.hide()

                def land(key, height, entries=entries):
                    """Finds where an entry lands, and the rows of the other entries."""
                    others = [row for other, row in entries if other != key]
                    return sum(row.y() < height for row in others), others

                def hover(key, height, land=land, grow=grow, marker=marker):
                    place, others = land(key, height)
                    edge = others[place].y() if place < len(others) else grow.y()
                    marker.setGeometry(16, edge - 4, self.panel.width() - 32, 2)
                    marker.raise_()
                    marker.show()

                def drop(key, height, land=land, stack=stack):
                    scene.move(node, stack, key, land(key, height)[0])

                for key in node.stacks[stack]:
                    prefix = f"{stack}.{key}."
                    remove = icon_button("delete", "Remove entry")
                    remove.setEnabled(len(node.stacks[stack]) > declared.minimum)
                    remove.clicked.connect(
                        lambda _, stack=stack, key=key: scene.pop(node, stack, key)
                    )
                    listed = [
                        *rows(node, declared.ports, prefix, False),
                        *rows(node, declared.ports, prefix, True),
                    ] or [([], [])]
                    listed[0][0].insert(0, Grip(partial(hover, key), partial(drop, key)))
                    listed[0][0].append(remove)
                    entries.append((key, lay(node, listed, prefix)))
                column.addWidget(grow, alignment=Qt.AlignmentFlag.AlignHCenter)
            if isinstance(node, GeometryNode) and node.stacks and "reference" in fixed:
                column.addWidget(self.anchors[node, "reference"])
            if not self.editable_figure:
                lay(node, rows(node, fixed, "", outputs=True))
                if self.figure:
                    add_figure()
            for name in ("ready", "status"):
                if isinstance(own.get(name), Out) and (node, name) in self.anchors:
                    column.insertWidget(1, self.anchors[node, name])

        self.panel.ensurePolished()
        self.fit_panel()
        self.proxy = QGraphicsProxyWidget(self)
        self.proxy.setWidget(self.panel)
        self.ports = {port: Port(self, *port) for port in self.anchors}
        # The point on each side where the wires of a minimized node meet.
        self.stubs = {}
        for side in {port.is_output for port in self.ports.values()} if self.minimized else ():
            self.stubs[side] = QGraphicsEllipseItem(
                -PORT_RADIUS, -PORT_RADIUS, 2 * PORT_RADIUS, 2 * PORT_RADIUS, self
            )
            self.stubs[side].setBrush(QColor("#9e9e9e"))
        self.corner = Corner(self) if self.figure and not self.minimized else None
        self.arrange()

    def visibility_changed(self):
        return any(owner.hidden_ports() != hidden for owner, hidden in self.hidden.items())

    def fit_panel(self):
        """Keep rows at their preferred height even when a stack grows taller than the screen."""
        self.panel.layout().activate()
        self.panel.resize(self.panel.sizeHint())

    def arrange(self):
        """Fits the outline, the handles, and the corner to the panel."""
        self.prepareGeometryChange()
        frame = self.proxy.rect()
        self.outline = QPainterPath()
        self.outline.addRoundedRect(frame, 6, 6)
        self.header = QRectF(0, 0, frame.width(), self.top.geometry().bottom() + 1)
        for name, port in self.ports.items():
            row = self.top if self.minimized else self.anchors[name]
            port.setPos(frame.width() if port.direction > 0 else 0, row.geometry().center().y())
            port.setVisible(not self.minimized)
            if self.minimized:
                self.stubs[port.is_output].setPos(port.pos())
        if self.corner:
            self.corner.setPos(frame.bottomRight())

    def resize(self, size):
        """Gives the figure a size and fits the node to it."""
        self.figure.setFixedSize(size.expandedTo(SMALLEST))
        self.look["size"] = [self.figure.width(), self.figure.height()]
        self.fit_panel()
        self.arrange()
        self.scene().trace(self)
        self.scene().edited.emit()

    def boundingRect(self):
        return self.outline.boundingRect().adjusted(-1, -1, 1, 1)

    def paint(self, painter, option, widget):
        palette = option.palette
        painter.fillPath(self.outline, palette.base())
        painter.setClipPath(self.outline)
        painter.fillRect(self.header, self.color or palette.window().color().darker(110))
        painter.setClipping(False)
        chosen = self.color.darker(130) if self.color else palette.highlight().color()
        edge = chosen if self.isSelected() else palette.mid().color()
        painter.strokePath(self.outline, QPen(edge, 2))

    def mousePressEvent(self, event):
        """Takes the focus from the editors on a press outside them."""
        self.scene().setFocusItem(None)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        """Opens the title for an edit on a double click in the header.

        Enters a chip on a double click below its header.
        """
        if self.header.contains(event.pos()):
            self.title.edit()
        elif self.opener:
            self.opener.click()

    def offer(self, position):
        """Shows the menu of the node at a position on the screen."""
        menu = QMenu()
        menu.addAction("Color…", self.recolor)
        if self.opener:
            menu.addAction("Enter", self.opener.click)
        menu.addAction("Rename", self.title.edit)
        menu.exec(position)

    def recolor(self):
        """Asks the user for the color of the node."""
        start = self.color or QColor("#d0d0d0")
        color = QColorDialog.getColor(start, QApplication.activeWindow(), "Node Color")
        if color.isValid():
            self.look["color"] = color.name()
            self.scene().rebuild_later(self.node)

    def itemChange(self, change, value):
        """Moves the node in steps of the grid while the scene snaps, and keeps its wires on."""
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange and self.scene():
            return self.scene().grid(value)
        if (
            change == QGraphicsItem.GraphicsItemChange.ItemScenePositionHasChanged
            and self.scene().node_items.get(self.node) is self
        ):
            self.scene().trace(self)
            self.scene().edited.emit()
        return super().itemChange(change, value)


class Scene(QGraphicsScene):
    """Shows a graph as node items and wires, and edits it.

    A right click on the background adds a node. A right click on the header of a node renames
    or colors it. Delete removes the selected nodes. Ctrl+Z puts back what the user removed
    last: the nodes of a Delete, or a stack entry. Ctrl+C copies the selected nodes, with the
    links between them, and Ctrl+V adds the copies.

    A chip holds nodes and chips, and has an item as a node has. The canvas shows one level:
    the nodes and the chips that no chip holds, or those that one chip holds. The graph itself
    has no levels, so a link joins two nodes at any level. What the scene does to a node, it
    does to a chip with everything inside it.
    Escape returns from the inside of a chip to the top level.
    """

    woke = pyqtSignal()
    edited = pyqtSignal()
    # Carries the reason when the scene refuses what the user asks.
    failed = pyqtSignal(str)
    # Tells that the canvas shows another level.
    entered = pyqtSignal()
    # The description of the copied nodes, as JSON text. Every scene of the app shares it.
    copied = '{"nodes": [], "chips": [], "links": []}'

    def __init__(self, plugins):
        super().__init__(-10000, -10000, 20000, 20000)
        self.plugins = plugins
        self.file_nodes = {}
        self.folder_nodes = {}
        for cls in chain.from_iterable(plugins.values()):
            for name, port in cls.ports.items():
                if isinstance(port, In) and port.drop_files:
                    folders = isinstance(port, FileInput) and port.directory
                    targets = self.folder_nodes if folders else self.file_nodes
                    targets.update(dict.fromkeys(port.drop_files, (cls, name)))
        self.file_previews = []
        self.graph = Graph(
            self.wake,
            lambda node, port: self.stale.add((node, port)),
            lambda link: self.lit.add(link),
            lambda node: self.drawn.add(node),
            self.failed.emit,
            edited=self.edited.emit,
        )
        self.woke.connect(self.run, Qt.ConnectionType.QueuedConnection)
        # Set while a call of `run` waits in the event queue.
        self.waking = threading.Event()
        # Whether a node moves in steps of the grid.
        self.snap = True
        # Items on visited levels and positions inside unopened chips.
        self.node_items = {}
        self.unplaced = {}
        self.front_item = None
        # The look of each node and of each chip: the entries of `LOOK` that the user chose.
        self.looks = {}
        # The filename identifies a saved chip even when its display name changes.
        self.chip_styles = {}
        for name, path in configurations().items():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.chip_styles[name] = data.get("appearance", {})
            except (OSError, ValueError, AttributeError) as error:
                log.warning("Could not read the appearance of chip %s: %s", name, error)
        # The chip that holds each node and each chip that has one.
        self.chips = {}
        # The chip whose inside the canvas shows, if any.
        self.level = None
        # The wire of each link between two items on the canvas.
        self.wires = {}
        self.ties = []
        # The wires that lead from the ports on the canvas to nodes outside the level.
        self.leads = []
        # The ports whose values changed since the canvas last showed them.
        self.stale = set()
        # The links that carried a value since the canvas last showed them.
        self.lit = set()
        # The nodes that updated since the canvas last drew their figures.
        self.drawn = set()
        # The functions that put back what the user removed, latest last.
        self.undos = []
        self.refresher = QTimer(self, interval=REFRESH, timeout=self.refresh)
        self.refresher.start()

    def wake(self):
        """Asks for one call of `run`, from any thread."""
        if not self.waking.is_set():
            self.waking.set()
            self.woke.emit()

    def run(self):
        """Runs the graph for a slice of time, then lets the window handle its own events."""
        self.waking.clear()
        self.graph.flush(SLICE)

    def grid(self, point):
        """Moves a point to the grid while the scene snaps."""
        if not self.snap:
            return point
        return QPointF(round(point.x() / GRID) * GRID, round(point.y() / GRID) * GRID)

    def add(self, cls, position, *, centered=False):
        node = self.graph.add(cls)
        self.hold(node)
        self.place(node, self.grid(position))
        if centered:
            item = self.node_items[node]
            item.setPos(position - item.boundingRect().center())
        self.rewire()
        self.edited.emit()

    def hold(self, thing):
        """Puts a node or a chip at the level that the canvas shows."""
        if self.level:
            self.chips[thing] = self.level

    def place(self, node, position):
        """Puts a new item for a node in front on the canvas, in place of any item it has.

        The new item keeps the selection of the item it replaces.
        """
        item = NodeItem(node, self, self.looks.setdefault(node, {}))
        previous = self.node_items.get(node)
        selected = previous is not None and previous.isSelected()
        if previous is not None:
            self.removeItem(previous)
        self.node_items[node] = item
        item.setPos(position)
        self.addItem(item)
        item.setVisible(self.chips.get(node) is self.level)
        item.setSelected(selected)
        self.front(item)

    def arrange(self, level):
        """Builds the items at this level that the canvas has yet to show."""
        for thing, position in self.unplaced.copy().items():
            if self.chips.get(thing) is level:
                self.place(thing, position)
                del self.unplaced[thing]

    def position(self, thing):
        if thing in self.unplaced:
            return self.unplaced[thing]
        return self.node_items[thing].pos()

    def front(self, item):
        """Puts a node item in front of the others."""
        if self.front_item is not None:
            self.front_item.setZValue(0)
        item.setZValue(1)
        self.front_item = item

    def appearance(self, thing):
        """Combines a saved chip's defaults with the look of the item on the canvas."""
        if isinstance(thing, Chip):
            return self.chip_styles.get(thing.name, {}) | self.looks[thing]
        return self.looks.get(thing, {})

    def chip_title(self, name):
        return self.chip_styles.get(name, {}).get("title", name)

    def title(self, thing) -> str:
        """Gives the title of a node or a chip: the one the user chose, or the name it has."""
        named = (thing.name or "Chip") if isinstance(thing, Chip) else title(type(thing))
        return self.appearance(thing).get("title", named)

    def rename(self, thing, text):
        if text:
            self.looks[thing]["title"] = text
        else:
            self.looks[thing].pop("title", None)
        if thing is self.level:
            self.edited.emit()
        else:
            self.rebuild_later(thing)

    def path(self, thing) -> list[Chip]:
        """Lists the chips around a node or a chip, from the one that holds it outward."""
        chips = []
        while thing := self.chips.get(thing):
            chips.append(thing)
        return chips

    def within(self, things) -> list:
        """Lists the given nodes and chips, and everything inside those chips."""
        things = set(things)
        return [
            thing
            for thing in self.looks
            if thing in things or any(chip in things for chip in self.path(thing))
        ]

    def members(self, chip) -> list[Node]:
        """Lists the nodes inside a chip, at any depth, in the order of their places.

        Read nodes from left to right and break ties from top to bottom.
        The nodes inside a nested chip come at the place of that chip.
        """

        def place(thing):
            position = self.position(thing)
            return position.x(), position.y()

        held = [thing for thing, holder in self.chips.items() if holder is chip]
        return [
            node
            for thing in sorted(held, key=place)
            for node in (self.members(thing) if isinstance(thing, Chip) else [thing])
        ]

    def exposed(self, chip) -> list[tuple[Node, str]]:
        """Lists the ports that a chip shows, in the order of the nodes inside it.

        A chip shows each port that has a handle on its node, and that has no link or has a
        link to a node outside the chip.
        """
        inside = self.members(chip)
        members = set(inside)
        exposed = []
        for node in inside:
            hidden = node.hidden_ports()
            for name, port in node.inputs.items():
                if port.beside or name in hidden or name.partition(".")[0] in hidden:
                    continue
                sources = self.graph.sources(node, name)
                if (not sources and name not in node.locked) or any(
                    source not in members for source, _ in sources
                ):
                    exposed.append((node, name))
            for name in node.outputs:
                if name in hidden or name.partition(".")[0] in hidden:
                    continue
                links = self.graph.outgoing.get((node, name), ())
                if (not links and name not in node.locked) or any(
                    target not in members for _, _, target, _ in links
                ):
                    exposed.append((node, name))
        return exposed

    def handle(self, node, port) -> Port | None:
        """Finds the handle of a port at the level that the canvas shows.

        The handle sits on the item of the node, or on the item of the chip that holds the node
        and shows the port.
        """
        thing = node
        while (parent := self.chips.get(thing)) is not self.level:
            if parent is None:
                return None
            thing = parent
        return self.node_items[thing].ports.get((node, port))

    def selected_nodes(self):
        return [item.node for item in self.selectedItems() if isinstance(item, NodeItem)]

    def joined(self) -> bool:
        """Tells whether the selection holds two items or more that links join into one group."""
        picked = self.selected_nodes()
        if len(picked) < 2:
            return False
        home = {
            node: thing
            for node in self.graph.nodes
            for thing in [node, *self.path(node)]
            if thing in picked
        }
        groups = {thing: {thing} for thing in picked}
        for source, _, target, _ in self.graph.links:
            if source in home and target in home:
                merged = groups[home[source]] | groups[home[target]]
                groups.update(dict.fromkeys(merged, merged))
        return len(groups[picked[0]]) == len(picked)

    def chosen(self) -> Chip | None:
        """Finds the chip to save: the one selected item, or else the level of the canvas."""
        picked = self.selected_nodes()
        return picked[0] if len(picked) == 1 and isinstance(picked[0], Chip) else self.level

    def chip(self):
        """Moves the selected nodes and chips into a new chip, which takes their place."""
        nodes = self.selected_nodes()
        frame = QRectF()
        for node in nodes:
            frame |= self.node_items[node].sceneBoundingRect()
        chip = self.pack(nodes, None)
        size = self.node_items[chip].boundingRect().size()
        self.node_items[chip].setPos(frame.center() - QPointF(size.width(), size.height()) / 2)

    def pack(self, things, name) -> Chip:
        """Moves nodes and chips on the canvas into a new chip of a name, and selects it."""
        chip = Chip(name)
        self.hold(chip)
        contents = set(self.within(things))
        for tie in self.ties:
            if tie.level is self.level and all(
                s in contents and t in contents for s, _, t, _ in tie.links
            ):
                tie.level = chip
        for thing in things:
            self.chips[thing] = chip
            self.node_items[thing].hide()
        self.place(chip, QPointF())
        self.clearSelection()
        self.node_items[chip].setSelected(True)
        self.rewire()
        self.edited.emit()
        return chip

    def enter(self, chip):
        """Shows the inside of a chip on the canvas. Without a chip, shows the top level."""
        self.clear_file_previews()
        try:
            for thing, item in self.node_items.items():
                if isinstance(thing, Chip) and self.chips.get(thing) is chip:
                    self.place(thing, item.pos())
            self.arrange(chip)
        except Exception as error:
            log.exception("Could not show chip contents")
            self.failed.emit(f"Could not show chip contents: {error}")
            return
        self.clearSelection()
        self.level = chip
        for thing, item in self.node_items.items():
            item.setVisible(self.chips.get(thing) is chip)
        self.rewire()
        self.entered.emit()

    def send(self, node, port, value):
        """Gives an input the value that the user chose."""
        self.graph.send(node, port, value)
        self.edited.emit()

    def select_file(self, node, port, path):
        """Loads the selected file and reports a read error in the editor."""
        try:
            self.graph.set_file(node, port, path)
        except ValueError as error:
            self.failed.emit(str(error))
            self.stale.add((node, port))
        else:
            if node.inputs[port].type.is_union:
                self.rewire()
            self.edited.emit()

    def save(self, chip, name, display_name=None):
        """Save this chip's contents to the library under the given name."""
        self.graph.flush(through_current=True)
        held = [thing for thing, holder in self.chips.items() if holder is chip]
        style = self.chip_styles.get(name, {}).copy()
        if display_name is not None and display_name != name:
            style["title"] = display_name
        if name not in self.chip_styles and (color := self.appearance(chip).get("color")):
            style["color"] = color
        data = self.dump(held, chip)
        if style:
            data["appearance"] = style
        try:
            store(chip_file(name), data)
        except (OSError, ValueError) as error:
            log.exception("Chip %s failed to save", name)
            self.failed.emit(f"{name} did not save: {error}")
            return
        new = name not in self.chip_styles
        self.chip_styles[name] = style
        if name != chip.name:
            if new:
                self.looks[chip].pop("color", None)
            chip.name = name
            self.looks[chip].pop("title", None)
            self.edited.emit()
            self.rebuild(chip)

    def style_chip(self, name, **changes):
        """Updates a saved chip's appearance and refreshes its copies on the canvas."""
        try:
            path = chip_file(name)
            data = json.loads(path.read_text(encoding="utf-8"))
            style = data.get("appearance", {}) | changes
            data["appearance"] = style
            store(path, data)
        except (OSError, ValueError) as error:
            log.exception("Chip %s failed to update", name)
            self.failed.emit(f"{name} did not update: {error}")
            return
        self.chip_styles[name] = style
        for chip, item in self.node_items.items():
            if isinstance(chip, Chip) and chip.name == name:
                self.place(chip, item.pos())
        self.rewire()

    def forget(self, name):
        """Deletes the configuration of a name. The chips that follow it keep their title."""
        try:
            chip_file(name).unlink()
        except (OSError, ValueError) as error:
            log.exception("Chip %s failed to delete", name)
            self.failed.emit(f"{name} did not delete: {error}")
            return
        for chip in [thing for thing in self.looks if isinstance(thing, Chip)]:
            if chip.name == name:
                self.looks[chip].update(self.appearance(chip))
                self.looks[chip].setdefault("title", name)
                chip.name = None
                self.edited.emit()
        self.chip_styles.pop(name, None)

    def fetch(self, name, position):
        """Insert a copy of a library chip at the given position and select it."""
        try:
            data = json.loads(chip_file(name).read_text(encoding="utf-8"))
            self.insert(data, position, chip_name=name)
        except Exception as error:
            log.exception("Chip %s failed to load", name)
            self.failed.emit(f"{name} did not load: {error}")

    def undo(self):
        """Puts back the nodes, ties, or stack entry that the user removed last."""
        if self.undos:
            self.undos.pop()()

    def readmit(self, nodes, links):
        """Takes removed nodes and removed links back into the graph.

        A link takes the place of a link that its input took since. The nodes return without
        the links if the links close a loop or join ports whose types disagree.
        """
        try:
            self.graph.readmit(nodes, links)
        except ValueError as error:
            self.failed.emit(str(error))
            self.graph.readmit(nodes, [])

    def delete(self):
        """Removes the selected nodes, their links, and the selected ties."""
        things = self.within(self.selected_nodes())
        selected_ties = [item for item in self.selectedItems() if isinstance(item, ZipTie)]
        if not things and not selected_ties:
            return
        nodes = [thing for thing in things if isinstance(thing, Node)]
        try:
            links = self.graph.remove(*nodes)
        except ValueError as error:
            self.failed.emit(str(error))
            return
        places = {
            thing: (
                self.position(thing),
                self.looks.pop(thing),
                self.chips.pop(thing, None),
            )
            for thing in things
        }
        for thing in things:
            if thing in self.unplaced:
                del self.unplaced[thing]
            else:
                item = self.node_items.pop(thing)
                if item is self.front_item:
                    self.front_item = None
                self.removeItem(item)
        ties = self.affected_ties(links, selected_ties)
        for tie in selected_ties:
            self.remove_tie(tie)

        def restore():
            if nodes:
                self.readmit(nodes, links)
            self.clearSelection()
            for thing, (position, look, holder) in places.items():
                self.looks[thing] = look
                if holder:
                    self.chips[thing] = holder
                self.unplaced[thing] = position
            self.arrange(self.level)
            for thing in places:
                if thing in self.node_items:
                    self.node_items[thing].setSelected(True)
            self.restore_ties(ties)
            self.rewire()
            for tie in selected_ties:
                tie.setSelected(tie.isVisible())
            self.edited.emit()

        self.undos.append(restore)
        self.rewire()
        self.edited.emit()

    def push(self, node, stack):
        self.graph.push(node, stack)
        self.rebuild_later(node)

    def pop(self, node, stack, key):
        """Removes a stack entry with its links.

        `undo` puts the entry back in its place, with its links and the own value of each input.
        """
        place = node.stacks[stack].index(key)
        prefix = f"{stack}.{key}."
        values = {
            name: node.values[name]
            for name, port in node.inputs.items()
            if name.startswith(prefix) and port.type.default is not None
        }
        files = {name: path for name, path in node.files.items() if name.startswith(prefix)}
        locked = {name for name in node.locked if name.startswith(prefix)}
        links = list(self.graph.links)
        self.graph.pop(node, stack, key)
        remaining = set(self.graph.links)
        links = [link for link in links if link not in remaining]
        ties = self.affected_ties(links)

        def restore():
            self.graph.push(node, stack, key)
            self.graph.move(node, stack, key, place)
            for name, value in values.items():
                self.graph.send(node, name, value)
            node.locked.update(locked)
            node.files.update(files)
            self.readmit([], links)
            self.restore_ties(ties)
            for name in files:
                if not self.graph.sources(node, name):
                    self.graph.restore_file(node, name)
            self.edited.emit()
            self.rebuild(node)

        self.undos.append(restore)
        self.rebuild_later(node)

    def move(self, node, stack, key, place):
        self.graph.move(node, stack, key, place)
        self.rebuild_later(node)

    def rebuild_later(self, node):
        """Record the edit before the widget that made it yields to the canvas."""
        self.edited.emit()
        QTimer.singleShot(0, partial(self.rebuild, node))

    def rebuild(self, node):
        """Renews the item of a node whose stacks or look changed.

        A widget of the item calls it once its own click or edit ends.
        """
        if node in self.node_items:
            self.place(node, self.node_items[node].pos())
        self.rewire()

    def fill(self, menu, default):
        """Gives a menu a submenu for each default category, or for each other plugin.

        A plugin of a package goes below the package.
        """
        submenus = {}
        for plugin, classes in self.plugins.items():
            names = plugin.split(".")
            if (names[0] in ORDER) != default:
                continue
            parent = menu
            for name in names:
                key = parent, name
                if key not in submenus:
                    label = PLUGIN_LABELS.get(name, name.capitalize() if name.islower() else name)
                    submenus[key] = parent.addMenu(label)
                parent = submenus[key]
            for cls in classes:
                parent.addAction(title(cls)).setData(cls)
        for submenu in submenus.values():
            for action in sorted(submenu.actions(), key=lambda action: action.text().casefold()):
                submenu.addAction(action)

    def link(self, a: Port, b: Port | None, *, replace=None):
        """Connect a pair of ports or release a wire on the background."""
        try:
            if b is None and replace:
                self.graph.disconnect(*replace)
            elif b is not None and a.is_output != b.is_output:
                source, target = (a, b) if a.is_output else (b, a)
                self.graph.connect(
                    source.node, source.name, target.node, target.name, replace=replace
                )
            else:
                return
        except ValueError as error:
            self.failed.emit(str(error))
        else:
            self.edited.emit()

    def update_ports(self, item):
        for (node, name), port in item.ports.items():
            carries = self.graph.resolve(node, name)
            port.setBrush(QColor(carries.color))
            port.setToolTip(carries.name)
        for (node, name), (field, show) in item.fields.items():
            free = name in node.inputs and not self.graph.sources(node, name)
            if name in node.inputs and node.inputs[name].type.load_file:
                show(node.values[name])
            else:
                field.setEnabled(free or isinstance(field, Viewer))
            row = getattr(node.inputs.get(name), "beside", None) or name
            for line in [field, *field.findChildren(QLineEdit)]:
                if isinstance(line, QLineEdit):
                    line.setPlaceholderText(self.graph.resolve(node, row).name)

    def rewire(self):
        """Matches the level that the canvas shows to the links of the graph.

        Renews the item of each chip that shows other ports than before. Colors and names each
        port by the type it carries, and enables the editor of each input that has no link. An
        empty text field names the type that its row carries. Draws a wire for each link
        between two items, and a short dotted wire from a port to a node outside the level.
        """
        here = [item for item in self.node_items.values() if item.isVisible()]
        for item in here:
            if item.visibility_changed() or (
                isinstance(item.node, Chip) and item.shows != self.exposed(item.node)
            ):
                self.place(item.node, item.pos())
        for item in [item for item in self.node_items.values() if item.isVisible()]:
            self.update_ports(item)
        for wire in [*self.wires.values(), *self.leads]:
            self.removeItem(wire)
        self.wires, self.leads = {}, []
        for link in self.graph.links:
            source, target = self.handle(*link[:2]), self.handle(*link[2:])
            if source and target and source.parentItem() is not target.parentItem():
                self.wires[link] = Wire(source, target)
            for port, far in ((source, link[2]), (target, link[0])):
                if port and self.level and self.level not in self.path(far):
                    self.leads.append(Wire(port))
                    self.leads[-1].setPen(QPen(port.brush().color(), 2, Qt.PenStyle.DotLine))
        for wire in [*self.wires.values(), *self.leads]:
            self.addItem(wire)
        live = set(self.graph.links)
        for tie in self.ties.copy():
            if not live.issuperset(tie.links):
                tie.links = {link: order for link, order in tie.links.items() if link in live}
                if len(tie.links) < 2:
                    self.remove_tie(tie)
                    continue
                tie.resize()
            tie.setVisible(tie.level is self.level and not self.wires.keys().isdisjoint(tie.links))
        self.trace()

    def remove_tie(self, tie):
        self.ties.remove(tie)
        self.removeItem(tie)

    def affected_ties(self, links, selected=()):
        """Keeps the membership of ties that a delete or a stack edit touches for undo."""
        removed = set(links)
        return {
            tie: tie.links.copy()
            for tie in self.ties
            if tie in selected or not removed.isdisjoint(tie.links)
        }

    def restore_ties(self, ties):
        for tie, links in ties.items():
            tie.links = links.copy()
            tie.resize()
            if tie not in self.ties:
                self.ties.append(tie)
                self.addItem(tie)

    def tie_wires(self, hits):
        if len(hits) < 2:
            return
        lanes = sorted(hits, key=lambda link: (hits[link][1].y(), hits[link][1].x()))
        position = (hits[lanes[0]][1] + hits[lanes[-1]][1]) / 2
        links = {link: hits[link][0] for link in lanes}
        for tie in self.ties:
            if tie.level is self.level:
                for link in links.keys() & tie.links.keys():
                    if tie.links[link] >= links[link]:
                        tie.links[link] += 1
        tie = ZipTie(position, self.level, links)
        self.ties.append(tie)
        self.addItem(tie)
        self.clearSelection()
        tie.setSelected(True)
        self.trace()
        self.edited.emit()

    def trace(self, moved=None):
        """Draws wires that touch the moved item, or all wires when their routes change."""

        def touches(wire):
            return (
                moved is None
                or wire.source.parentItem() is moved
                or (wire.target is not None and wire.target.parentItem() is moved)
            )

        routes = defaultdict(list)
        for tie in self.ties:
            if tie.isVisible():
                for link, (order, point) in tie.guides():
                    routes[link].append((order, point, tie))
        bundles = defaultdict(list)
        for link, wire in self.wires.items():
            if guides := routes.get(link):
                guides.sort(key=lambda guide: guide[0])
                first_tie = guides[0][2]
                points = [(order, point) for order, point, _ in guides]
                bundles[wire.source, first_tie].append((wire, points))
            elif touches(wire):
                wire.draw()
        for (source, tie), bundle in bundles.items():
            lanes = [guides[0][1].y() for _, guides in bundle]
            half = (max(lanes) - min(lanes)) / 2
            center = min(lanes) + half
            width = max(PORT_RADIUS, half)
            gap = (tie.x() - source.scenePos().x()) * source.direction
            if gap > 0:
                width = min(width, gap / 3)
            width *= source.direction
            for wire, guides in bundle:
                if touches(wire):
                    fan = QPointF(width, guides[0][1].y() - center) if half else None
                    wire.draw(guides=guides, fan=fan)
        for wire in self.leads:
            if not touches(wire):
                continue
            wire.draw(wire.source.scenePos() + QPointF(LEAD * wire.source.direction, 0))

    def refresh(self):
        """Shows what changed: values in their fields, pulses on wires, and figures."""
        stale, self.stale = self.stale, set()
        conditional = set()
        for node, port in stale:
            item = self.node_items.get(node)
            interactive = item and item.figure and item.figure.property("canvasInput")
            if port in node.outputs or (item and item.editable_figure) or interactive:
                self.drawn.add(node)
            for thing in [node, *self.path(node)]:
                item = self.node_items.get(thing)
                if item and node in item.hidden and item.isVisible():
                    conditional.add(item)
                if item and (node, port) in item.fields:
                    item.fields[node, port][1](node.values.get(port, node.sent.get(port)))
        if any(item.visibility_changed() for item in conditional):
            self.rewire()
        lit, self.lit = self.lit, set()
        for link in lit & self.wires.keys():
            self.wires[link].pulse()
        drawn, self.drawn = self.drawn, set()
        for node in drawn & self.node_items.keys():
            if self.node_items[node].figure:
                self.graph.call(node.draw, self.node_items[node].figure)

    def dump(self, things=None, level=None) -> dict:
        """Describes the graph, the chips, and the position and the look of each node and of
        each chip, as JSON data.

        Given nodes and chips, describes those, everything inside those chips, and the links
        between the nodes. Each named chip keeps the name of its library configuration. Each node
        and each chip inside a described chip has the number of that chip.
        """
        kept = self.looks if things is None else dict.fromkeys(self.within(things))
        nodes = [node for node in self.graph.nodes if node in kept]
        chips = [thing for thing in kept if isinstance(thing, Chip)]
        chip_index = {chip: index for index, chip in enumerate(chips)}
        data = self.graph.dump(nodes)
        data["chips"] = [{"name": chip.name} for chip in chips]
        links = {
            (nodes[s], out, nodes[t], port): i for i, (s, out, t, port) in enumerate(data["links"])
        }
        for tie in self.ties:
            if things is not None and tie.level not in chip_index and tie.level is not level:
                continue
            if links.keys() >= tie.links.keys():
                saved = {
                    "position": [tie.x(), tie.y()],
                    "links": [[links[link], order] for link, order in tie.links.items()],
                }
                if tie.level in chip_index:
                    saved["chip"] = chip_index[tie.level]
                data.setdefault("ties", []).append(saved)
        described = zip([*nodes, *chips], [*data["nodes"], *data["chips"]], strict=True)
        for thing, saved in described:
            position = self.position(thing)
            saved.update(self.looks[thing], position=[position.x(), position.y()])
            if self.chips.get(thing) in chip_index:
                saved["chip"] = chip_index[self.chips[thing]]
        return data

    def insert(self, data: dict, shift: QPointF, *, chip_name=None) -> list:
        """Adds the nodes, the chips, and the links that data describes.

        Each node and each chip that the data puts in no chip lands at the level that the
        canvas shows, at its position in the data, moved by `shift`. Returns those.
        """
        chips = [Chip(saved["name"]) for saved in data["chips"]]
        offset = QPointF() if chip_name is not None else shift

        def layout(saved):
            x, y = saved["position"]
            if not all(isinstance(n, int | float) and isfinite(n) for n in (x, y)):
                raise ValueError("Canvas positions require two finite coordinates.")
            point = QPointF(x, y)
            if "chip" not in saved:
                return self.level, point + offset
            index = saved["chip"]
            if type(index) is not int or not 0 <= index < len(chips):
                raise ValueError("Invalid chip index.")
            return chips[index], point

        records = [*data["nodes"], *data["chips"]]
        places = [layout(saved) for saved in records]
        parents = places[len(data["nodes"]) :]
        hierarchy = {chip: (parent,) for chip, (parent, _) in zip(chips, parents, strict=True)}
        TopologicalSorter(hierarchy).prepare()
        ties = []
        for saved in data.get("ties", []):
            level, pos = layout(saved)
            lanes = {}
            for i, order in saved["links"]:
                if type(i) is not int or not 0 <= i < len(data["links"]):
                    raise ValueError("Invalid wire index in zip tie.")
                if type(order) is not int or order < 0:
                    raise ValueError("Invalid zip tie order.")
                lanes[i] = order
            if len(lanes) < 2:
                raise ValueError("A zip tie requires at least two wires.")
            ties.append((level, pos, lanes))
        first_node = len(self.graph.nodes)
        existing = set(self.looks)
        first_tie = len(self.ties)
        front = self.front_item
        selected = self.selectedItems()
        try:
            nodes = self.graph.load(data, chain.from_iterable(self.plugins.values()))
            things = [*nodes, *chips]
            roots = []
            for thing, saved, (parent, pos) in zip(things, records, places, strict=True):
                self.looks[thing] = {key: saved[key] for key in LOOK if key in saved}
                if parent is not None:
                    self.chips[thing] = parent
                self.unplaced[thing] = pos
                if "chip" not in saved:
                    roots.append(thing)
            self.arrange(self.level)
            links = [(nodes[s], out, nodes[t], port) for s, out, t, port in data["links"]]
            for level, pos, lanes in ties:
                tie = ZipTie(pos, level, {links[i]: order for i, order in lanes.items()})
                self.ties.append(tie)
                self.addItem(tie)
            if chip_name is not None:
                chip = self.pack(roots, chip_name)
                self.node_items[chip].setPos(shift)
                return [chip]
            self.rewire()
        except Exception:
            self.graph.remove(*self.graph.nodes[first_node:])
            for tie in self.ties[first_tie:]:
                self.remove_tie(tie)
            for thing in self.looks.keys() - existing:
                if item := self.node_items.pop(thing, None):
                    self.removeItem(item)
                self.unplaced.pop(thing, None)
                self.chips.pop(thing, None)
                del self.looks[thing]
            self.front_item = front
            if front is not None:
                front.setZValue(1)
            for item in selected:
                item.setSelected(True)
            self.rewire()
            raise
        self.edited.emit()
        return roots

    @classmethod
    def from_data(cls, plugins, data: dict):
        """Builds a complete scene before the window adopts it."""
        scene = cls(plugins)
        try:
            scene.insert(data, QPointF())
        except Exception:
            scene.deleteLater()
            raise
        return scene

    def copy(self):
        """Keeps a description of the selected nodes, and of the links between them, to paste."""
        Scene.copied = json.dumps(self.dump(self.selected_nodes(), self.level))

    def paste(self):
        """Adds the copied nodes, two grid steps down and right, and selects them."""
        try:
            copies = self.insert(json.loads(Scene.copied), QPointF(2 * GRID, 2 * GRID))
        except Exception as error:
            log.exception("Could not paste the selection")
            self.failed.emit(f"Could not paste the selection: {error}")
            return
        self.clearSelection()
        for node in copies:
            self.node_items[node].setSelected(True)

    def file_node(self, path):
        """Match a folder by its contents or a file by its suffix or media type."""
        if path.is_dir():
            return next(
                (node for marker, node in self.folder_nodes.items() if (path / marker).is_file()),
                None,
            )
        suffixes = path.suffixes
        for index in range(len(suffixes)):
            if match := self.file_nodes.get("".join(suffixes[index:]).lower()):
                return match
        mime = QMimeDatabase().mimeTypeForFile(str(path), QMimeDatabase.MatchMode.MatchExtension)
        category = mime.name().partition("/")[0]
        if category == "image" and animated_image(QImageReader(str(path))):
            category = "video"
        return self.file_nodes.get(category, self.file_nodes.get("*"))

    def clear_file_previews(self):
        for item in self.file_previews:
            self.removeItem(item)
        self.file_previews.clear()

    def move_file_previews(self, event):
        position = event.scenePos() - self.file_previews[0].header.center()
        for item in self.file_previews:
            item.setPos(position)
            position = item.pos() + QPointF(0, item.boundingRect().height() + GRID)
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def dragEnterEvent(self, event):
        self.clear_file_previews()
        if not event.mimeData().hasUrls():
            super().dragEnterEvent(event)
            return
        event.ignore()
        if not event.possibleActions() & Qt.DropAction.CopyAction:
            return
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            path = FilePath(url.toLocalFile())
            if not (path.is_file() or path.is_dir()) or not (target := self.file_node(path)):
                continue
            cls, port = target
            node = self.graph.create(cls)
            if node.inputs[port].type.load_file:
                node.files[port] = str(path)
            else:
                node.values[port] = str(path)
            item = NodeItem(node, self, {})
            self.update_ports(item)
            item.setOpacity(0.7)
            item.setZValue(2)
            self.addItem(item)
            self.file_previews.append(item)
        if self.file_previews:
            self.move_file_previews(event)

    def dragMoveEvent(self, event):
        if self.file_previews:
            self.move_file_previews(event)
        else:
            super().dragMoveEvent(event)

    def dragLeaveEvent(self, event):
        if self.file_previews:
            self.clear_file_previews()
            event.accept()
        else:
            super().dragLeaveEvent(event)

    def dropEvent(self, event):
        if not self.file_previews:
            super().dropEvent(event)
            return
        self.move_file_previews(event)
        items, self.file_previews = self.file_previews, []
        self.graph.attach([item.node for item in items])
        self.clearSelection()
        for item in items:
            self.hold(item.node)
            self.looks[item.node] = item.look
            self.node_items[item.node] = item
            item.setOpacity(1)
            item.setSelected(True)
            self.front(item)
        self.rewire()
        self.edited.emit()

    def drawBackground(self, painter, rect):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(rect, QColor("#e9e9e9"))
        painter.setPen(QPen(QColor("#d9d9d9"), 0))
        left, top = int(rect.left()) // GRID * GRID, int(rect.top()) // GRID * GRID
        across = range(left, int(rect.right()) + 1, GRID)
        down = range(top, int(rect.bottom()) + 1, GRID)
        painter.drawLines(
            [QLineF(x, rect.top(), x, rect.bottom()) for x in across]
            + [QLineF(rect.left(), y, rect.right(), y) for y in down]
        )

    def mousePressEvent(self, event):
        """Puts the node under the press in front of the other nodes."""
        hits = (item for item in self.items(event.scenePos()) if isinstance(item, NodeItem))
        if hit := next(hits, None):
            self.front(hit)
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):
        """Shows the menu of the node whose header is under the pointer.

        On the background, shows the menu that adds a node.
        """
        position = event.scenePos()
        port = self.itemAt(position, QTransform())
        if isinstance(port, Port):
            node, name = port.node, port.name

            def toggle():
                node.locked.symmetric_difference_update([name])
                self.rewire()
                self.update()
                self.edited.emit()

            self.undos.append(toggle)
            toggle()
            event.accept()
            return
        hits = (item for item in self.items(position) if isinstance(item, NodeItem))
        hit = next(hits, None)
        if hit and hit.header.contains(hit.mapFromScene(position)):
            hit.offer(event.screenPos())
        elif self.itemAt(position, QTransform()):
            super().contextMenuEvent(event)
        else:
            menu = QMenu()
            self.fill(menu, True)
            menu.addSeparator()
            self.fill(menu, False)
            if action := menu.exec(event.screenPos()):
                self.add(action.data(), position)

    def keyPressEvent(self, event):
        super().keyPressEvent(event)
        if event.isAccepted():
            return
        if event.key() == Qt.Key.Key_Delete:
            self.delete()
        elif event.matches(QKeySequence.StandardKey.Undo):
            self.undo()
        elif event.matches(QKeySequence.StandardKey.Copy):
            self.copy()
        elif event.matches(QKeySequence.StandardKey.Paste):
            self.paste()
        elif event.key() == Qt.Key.Key_Escape and self.level:
            self.enter(None)


class Message(QFrame):
    """A message that stays until the user dismisses it."""

    def __init__(self):
        super().__init__()
        self.setStyleSheet(
            "Message { background: palette(base); border: 1px solid #e0556a; border-radius: 6px; }"
        )
        self.text = QLabel()
        dismiss = icon_button("close", "Dismiss message", autoRaise=True)
        dismiss.clicked.connect(self.hide)
        layout = QHBoxLayout(self)
        layout.addWidget(self.text)
        layout.addWidget(dismiss)
        self.hide()

    def post(self, text):
        self.text.setText(text)
        self.show()


class ChipPill(QLineEdit):
    """Shows the chip path and edits its last title on a double-click."""

    leave = pyqtSignal()
    renamed = pyqtSignal(str)

    def __init__(self):
        super().__init__(readOnly=True, alignment=Qt.AlignmentFlag.AlignCenter)
        self.setAccessibleName("Current chip")
        self.setToolTip("Click to return to the top level. Double-click to edit the title.")
        self.setFixedHeight(28)
        self.breadcrumb = QLabel(
            self, textFormat=Qt.TextFormat.RichText, alignment=Qt.AlignmentFlag.AlignCenter
        )
        self.breadcrumb.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.path = []
        self.selectionChanged.connect(self.show_breadcrumb)
        self.click_timer = QTimer(self, singleShot=True, timerType=Qt.TimerType.PreciseTimer)
        self.click_timer.timeout.connect(self.leave)
        self.returnPressed.connect(self.finish)

    def display(self, path, color):
        self.click_timer.stop()
        self.path = path
        self.setReadOnly(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setText(" / ".join(path))
        ink = "white" if color.lightness() < 128 else "black"
        self.setStyleSheet(
            f"QLineEdit, QLabel {{ font-weight: bold; color: {ink}; background: {color.name()}; }}"
            "QLineEdit { border: 1px solid transparent; border-radius: 14px; padding: 0 12px; }"
            f"QLineEdit:!read-only {{ border-color: {ink}; }}"
        )
        url = QUrl.fromLocalFile(str(ICONS / "chevron-right.svg")).toString()
        arrow = f' <img src="{escape(url)}" width="12" height="12" style="vertical-align: middle"> '
        trail = arrow.join(map(escape, path))
        self.breadcrumb.setText(f'<span style="white-space: pre">{trail}</span>')
        self.setFixedWidth(max(72, self.breadcrumb.sizeHint().width() + 32))
        self.breadcrumb.setGeometry(self.rect().adjusted(12, 1, -12, -1))
        self.show_breadcrumb()
        self.setVisible(bool(path))

    def show_breadcrumb(self):
        self.breadcrumb.setVisible(
            self.isReadOnly() and len(self.path) > 1 and not self.hasSelectedText()
        )

    def mouseReleaseEvent(self, event):
        if self.isReadOnly() and event.button() == Qt.MouseButton.LeftButton:
            if self.rect().contains(event.position().toPoint()):
                self.click_timer.start(QApplication.doubleClickInterval())
        else:
            super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.isReadOnly() and event.button() == Qt.MouseButton.LeftButton:
            self.click_timer.stop()
            self.setReadOnly(False)
            self.breadcrumb.hide()
            self.setCursor(Qt.CursorShape.IBeamCursor)
            self.setFixedWidth(max(150, self.width()))
            self.setText(self.path[-1])
            self.setFocus()
            self.selectAll()
        else:
            super().mouseDoubleClickEvent(event)

    def finish(self):
        if not self.isReadOnly():
            self.renamed.emit(self.text().strip())

    def focusOutEvent(self, event):
        if event.reason() != Qt.FocusReason.PopupFocusReason:
            self.finish()
        super().focusOutEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and not self.isReadOnly():
            self.renamed.emit(self.path[-1])
        elif self.isReadOnly() and event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Return):
            self.leave.emit()
        else:
            super().keyPressEvent(event)


class NodeResult(QStyledItemDelegate):
    """Draws the component name above its menu path."""

    def __init__(self, parent):
        super().__init__(parent)
        self.name_font = QFont(parent.font())
        self.name_font.setPointSizeF(QFontInfo(self.name_font).pointSizeF() + 3)
        self.name_font.setBold(True)
        self.name_metrics = QFontMetrics(self.name_font, parent)

    def sizeHint(self, option, index):
        if not index.data(Qt.ItemDataRole.AccessibleDescriptionRole):
            return super().sizeHint(option, index)
        return QSize(0, 14 + self.name_metrics.height() + 2 + option.fontMetrics.height())

    def paint(self, painter, option, index):
        path = index.data(Qt.ItemDataRole.AccessibleDescriptionRole)
        if not path:
            super().paint(painter, option, index)
            return
        style = QStyleOptionViewItem(option)
        self.initStyleOption(style, index)
        name = style.text
        style.text = ""
        style.widget.style().drawControl(
            QStyle.ControlElement.CE_ItemViewItem, style, painter, style.widget
        )

        selected = style.state & QStyle.StateFlag.State_Selected
        ink = style.palette.highlightedText() if selected else style.palette.text()
        rect = style.rect.adjusted(12, 7, -12, -7)
        painter.save()
        painter.setPen(ink.color())
        painter.setFont(self.name_font)
        elide = Qt.TextElideMode.ElideRight
        painter.drawText(
            rect.left(), rect.top() + self.name_metrics.ascent(),
            self.name_metrics.elidedText(name, elide, rect.width()),
        )
        painter.setFont(style.font)
        if not selected:
            painter.setOpacity(0.72)
        painter.drawText(
            rect.left(), rect.top() + self.name_metrics.height() + 2 + style.fontMetrics.ascent(),
            style.fontMetrics.elidedText(path, elide, rect.width()),
        )
        painter.restore()


class NodeSearch(QWidget):
    """Finds a component menu action and adds its node to the canvas."""

    def __init__(self, view, menus):
        flags = Qt.WindowType
        super().__init__(
            view, flags.Popup | flags.FramelessWindowHint | flags.NoDropShadowWindowHint
        )
        self.view = view

        def entries(menu, path=()):
            for action in menu.actions():
                if submenu := action.menu():
                    yield from entries(submenu, (*path, action.text()))
                else:
                    yield action.text(), " / ".join(path), action

        self.entries = [entry for menu in menus for entry in entries(menu)]
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.panel = QFrame(objectName="nodeSearchPanel")
        self.setStyleSheet("""
            #nodeSearchPanel { background: palette(base); border: 1px solid palette(mid);
                border-radius: 12px; }
            QLineEdit { background: transparent; border: none; padding: 6px; font-size: 16pt; }
            QListWidget { background: transparent; border: none; }
            QListWidget::item { padding: 5px 8px; }
            QListWidget::item:selected { background: palette(highlight);
                color: palette(highlighted-text); border-radius: 5px; }
        """)
        self.query = QLineEdit(placeholderText="Search nodes to add…", accessibleName="Add a node")
        self.query.addAction(icon("find"), QLineEdit.ActionPosition.LeadingPosition)
        self.results = QListWidget(accessibleName="Matching nodes")
        self.results.setItemDelegate(NodeResult(self.results))
        self.results.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.results.hide()
        popup = QVBoxLayout(self)
        popup.setContentsMargins(0, 0, 0, 0)
        popup.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        popup.addWidget(self.panel)
        layout = QVBoxLayout(self.panel)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(2)
        layout.addWidget(self.query)
        layout.addWidget(self.results)
        self.query.textChanged.connect(self.match)
        self.query.returnPressed.connect(lambda: self.choose(self.results.currentItem()))
        self.results.itemClicked.connect(self.choose)

    def open(self):
        viewport = self.view.viewport()
        self.query.clear()
        self.panel.setFixedWidth(min(480, viewport.width()))
        self.fit_panel()
        self.move(viewport.mapToGlobal(viewport.rect().center()) - self.rect().center())
        self.show()
        self.query.setFocus()

    def match(self, text):
        self.results.clear()
        query = text.strip().casefold()
        if query:
            matches = [
                (name, path, action) for name, path, action in self.entries
                if query in name.casefold() or query in path.casefold()
                or query == getattr(action.data(), "ABBREVIATION", "").casefold()
            ]
            matches.sort(
                key=lambda hit: (not hit[0].casefold().startswith(query), hit[0].casefold())
            )
            for name, path, action in matches:
                row = QListWidgetItem(name, self.results)
                row.setData(Qt.ItemDataRole.AccessibleDescriptionRole, path)
                row.setData(Qt.ItemDataRole.UserRole, action)
            if self.results.count():
                self.results.setCurrentRow(0)
            else:
                row = QListWidgetItem("No matching nodes", self.results)
                row.setFlags(Qt.ItemFlag.ItemIsEnabled)
            row_height = self.results.sizeHintForRow(0)
            space = self.view.viewport().height() // 2 - self.query.height() // 2 - 12
            self.results.setFixedHeight(
                min(row_height * min(6, self.results.count()), max(row_height, space))
            )
        self.results.setVisible(bool(query))
        self.fit_panel()

    def fit_panel(self):
        self.panel.layout().activate()
        self.layout().activate()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down) and self.results.currentItem():
            step = 1 if event.key() == Qt.Key.Key_Down else -1
            row = max(0, min(self.results.count() - 1, self.results.currentRow() + step))
            self.results.setCurrentRow(row)
        else:
            super().keyPressEvent(event)

    def choose(self, row):
        if row is None or (action := row.data(Qt.ItemDataRole.UserRole)) is None:
            return
        self.hide()
        self.view.setFocus()
        action.trigger()


class View(QGraphicsView):
    """A window onto a scene. A drag on the background pans. The wheel zooms.

    While Ctrl is down, a click adds a node to the selection, and a drag on the background
    selects the nodes in a box.

    Over a list or a table, the wheel scrolls it.

    The top left corner holds the Chips button, which opens and closes the list of the chip
    configurations below it. A click on a name adds a chip from that configuration at the
    center of the view. The icons beside each name rename, recolor, or delete the chip. Save Chip
    follows the Chips button while one chip is selected or the canvas shows the inside of a
    chip.

    While the canvas shows the inside of a chip, the top center holds a pill with the title of
    the chip, after the titles of the chips around it. A click on the pill returns to the top
    level, as Escape does. A double-click edits the current chip's title.
    Create Chip comes below while the selection holds two items or more
    that links join into one group.

    The top right corner shows the reason when the scene refuses what the user asks. The bottom
    right holds the zip tie and grid buttons. Hold Z or click the zip tie, then drag across
    wires to tie them together.
    """

    def __init__(self, scene):
        super().__init__()
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setCacheMode(QGraphicsView.CacheModeFlag.CacheBackground)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.message = Message()
        mesh = QPixmap(16, 16)
        mesh.fill(Qt.GlobalColor.transparent)
        painter = QPainter(mesh)
        painter.setPen(QColor("#404040"))
        painter.drawLines(
            [QLineF(*line) for at in (2, 8, 14) for line in ((at, 0, at, 16), (0, at, 16, at))]
        )
        painter.end()
        self.snap = QToolButton(icon=QIcon(mesh), checkable=True, toolTip="Snap to grid")
        self.snap.setChecked(scene.snap)
        self.snap.setStyleSheet(BUTTON + "QToolButton:checked { background: #9db8d8; }")
        self.snap.toggled.connect(lambda on: setattr(self.scene(), "snap", on))
        strap = QPixmap(16, 16)
        strap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(strap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#404040"), 1.5))
        painter.setBrush(QColor("#afc0ce"))
        painter.drawRoundedRect(QRectF(6, 2, 4, 12), 1, 1)
        painter.end()
        self.tie_button = QToolButton(icon=QIcon(strap), checkable=True)
        self.tie_button.setAccessibleName("Zip tie")
        self.tie_button.setToolTip("Zip tie: drag across two or more wires (hold Z)")
        self.tie_button.setStyleSheet(self.snap.styleSheet())
        self.tie_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tie_button.clicked.connect(self.click_tie)
        self.tie_button.toggled.connect(self.allow_touchpad_drag)
        self.tie_clicked = False
        self.z_held = False
        self.typing_z = False
        self.stroke = None
        self.hits = {}
        self.chips = QPushButton("Chips", checkable=True, checked=True)
        self.chips.toggled.connect(self.shelve)
        self.shelf = QFrame(objectName="chipRows")
        rows = QVBoxLayout(self.shelf)
        rows.setContentsMargins(0, 4, 0, 0)
        rows.setSpacing(2)
        self.saver = QToolButton(text="Save Chip")
        self.saver.clicked.connect(lambda: self.keep(self.scene().chosen()))
        self.shelf_header = beside(self.chips, self.saver)
        self.shelf_header.layout().setStretch(0, 1)
        panel = QFrame(objectName="chipPanel")
        panel.setStyleSheet(SHELF)
        contents = QVBoxLayout(panel)
        contents.setSpacing(4)
        contents.setContentsMargins(6, 6, 6, 6)
        contents.addWidget(self.shelf_header)
        contents.addWidget(self.shelf)
        self.pill = ChipPill()
        self.pill.leave.connect(lambda: self.scene().enter(None))
        self.pill.renamed.connect(self.rename_current_chip)
        self.creator = QToolButton(text="Create Chip")
        self.creator.clicked.connect(lambda: self.scene().chip())
        self.creator.setStyleSheet(BUTTON)
        middle = QVBoxLayout()
        middle.addWidget(self.pill, 0, Qt.AlignmentFlag.AlignHCenter)
        middle.addWidget(self.creator, 0, Qt.AlignmentFlag.AlignHCenter)
        top, bottom = Qt.AlignmentFlag.AlignTop, Qt.AlignmentFlag.AlignBottom
        corner = QGridLayout(self)
        corner.addWidget(panel, 0, 0, top | Qt.AlignmentFlag.AlignLeft)
        corner.addLayout(middle, 0, 0, top | Qt.AlignmentFlag.AlignHCenter)
        corner.addWidget(self.message, 0, 0, top | Qt.AlignmentFlag.AlignRight)
        tools = QVBoxLayout()
        tools.addWidget(self.tie_button)
        tools.addWidget(self.snap)
        corner.addLayout(tools, 0, 0, bottom | Qt.AlignmentFlag.AlignRight)
        self.display(scene)

    def display(self, scene):
        """Shows a scene, and follows its messages, its selection, and its level."""
        self.cancel_stroke()
        self.setScene(scene)
        scene.snap = self.snap.isChecked()
        scene.failed.connect(self.message.post)
        scene.selectionChanged.connect(self.offer)
        scene.entered.connect(self.arrive)
        # The level that the view showed last.
        self.level = scene.level
        self.shelve(self.chips.isChecked())
        self.arrive()

    def shelve(self, on):
        """Opens or closes the list of the chip configurations, and renews its rows."""
        self.chips.setIcon(icon("chevron-down" if on else "chevron-right"))
        self.shelf.setVisible(on)
        rows = self.shelf.layout()
        while rows.count():
            row = rows.takeAt(0).widget()
            row.setParent(None)
            row.deleteLater()
        scene = self.scene()
        for name in sorted(configurations(), key=lambda key: scene.chip_title(key).casefold()):
            title = scene.chip_title(name)
            add = QToolButton(text=title)
            color = scene.chip_styles.get(name, {}).get("color")
            swatch = QPixmap(28, 28)
            swatch.setDevicePixelRatio(2)
            swatch.fill(Qt.GlobalColor.transparent)
            painter = QPainter(swatch)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(add.palette().mid().color(), 0.75))
            painter.setBrush(QColor(color) if color else add.palette().window().color().darker(110))
            painter.drawEllipse(QRectF(1, 3, 8, 8))
            painter.end()
            add.setIcon(QIcon(swatch))
            add.setIconSize(QSize(14, 14))
            add.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            add.clicked.connect(
                lambda _, name=name: self.scene().fetch(
                    name, self.mapToScene(self.viewport().rect().center())
                )
            )
            row = beside(add)
            layout = row.layout()
            layout.setSpacing(2)
            layout.addSpacing(8)
            layout.addStretch()
            for icon_name, label, callback in (
                ("rename", "Rename", self.rename_chip),
                ("color", "Change color of", self.color_chip),
                ("delete", "Delete", self.discard),
            ):
                hint = f"{label} {title}"
                button = icon_button(icon_name, hint)
                button.setIconSize(QSize(18, 18))
                button.setFixedSize(28, 28)
                button.clicked.connect(partial(callback, name))
                layout.addWidget(button)
            rows.addWidget(row)
        if not rows.count():
            rows.addWidget(QLabel("No chips"))
        self.shelf_header.setMinimumWidth(max(170, self.shelf.sizeHint().width()))

    def rename_current_chip(self, title):
        scene = self.scene()
        if title != scene.title(scene.level):
            scene.rename(scene.level, title)
        self.arrive()

    def rename_chip(self, name):
        scene = self.scene()
        current = scene.chip_title(name)
        title, ok = QInputDialog.getText(self, "Rename Chip", "Name:", text=current)
        title = title.strip()
        if not ok or not title or title == current:
            return
        if any(
            scene.chip_title(key).casefold() == title.casefold()
            for key in configurations()
            if key != name
        ):
            scene.failed.emit(f"A chip named {title} already exists.")
            return
        scene.style_chip(name, title=title)
        self.shelve(True)
        self.arrive()

    def color_chip(self, name):
        scene = self.scene()
        start = scene.chip_styles.get(name, {}).get("color", "#d0d0d0")
        color = QColorDialog.getColor(QColor(start), self, "Chip Color")
        if color.isValid():
            scene.style_chip(name, color=color.name())
            self.shelve(True)
            self.arrive()

    def discard(self, name):
        """Deletes the configuration of a name, once the user agrees."""
        title = self.scene().chip_title(name)
        answer = QMessageBox.question(self, "Delete Chip", f"Delete the chip {title} for good?")
        if answer == QMessageBox.StandardButton.Yes:
            self.scene().forget(name)
            self.shelve(True)

    def offer(self):
        """Shows the buttons that fit the selection and the level."""
        scene = self.scene()
        # A scene that Qt destroys reports the loss of its selection, as a plain scene by then.
        if isinstance(scene, Scene):
            self.creator.setVisible(scene.joined())
            self.saver.setVisible(scene.chosen() is not None)

    def arrive(self):
        """Names the chip around the canvas, and centers a new level in the view.

        The view centers on the chip that the user left, or else on what the level holds.
        """
        scene = self.scene()
        self.cancel_stroke()
        around = [*scene.path(scene.level)[::-1], scene.level] if scene.level else []
        color = scene.appearance(scene.level).get("color") if around else None
        self.pill.display(
            list(map(scene.title, around)),
            QColor(color) if color else self.palette().window().color().darker(110),
        )
        if scene.level is not self.level:
            left = [
                chip
                for chip in [self.level, *scene.path(self.level)]
                if chip and scene.chips.get(chip) is scene.level
            ]
            frame = QRectF()
            for thing, item in scene.node_items.items():
                if item.isVisible() and thing in (left or [thing]):
                    frame |= item.sceneBoundingRect()
            self.centerOn(frame.center())
        self.level = scene.level
        self.offer()

    def keep(self, chip):
        """Saves the open chip in place or asks for a name for a chip configuration."""
        scene = self.scene()
        self.pill.finish()
        scene.setFocusItem(None)
        if chip is scene.level and chip.name:
            scene.save(chip, chip.name)
            return
        name, named = QInputDialog.getText(self, "Save Chip", "Name:", text=scene.title(chip))
        name = name.strip()
        if not named or not name:
            return
        files = configurations()
        key = next(
            (key for key in files if scene.chip_title(key).casefold() == name.casefold()), None
        )
        if key is not None and key != chip.name:
            answer = QMessageBox.question(self, "Save Chip", f"Replace the chip {name}?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        if key is None:
            key = name
            suffix = 2
            stems = {stem.casefold() for stem in files}
            while key.casefold() in stems:
                key = f"{name} ({suffix})"
                suffix += 1
        scene.save(chip, key, name)
        self.shelve(self.chips.isChecked())
        self.arrive()

    def click_tie(self, checked):
        self.tie_clicked = checked
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.sync_tie()

    def allow_touchpad_drag(self, active):
        if set_max_touchpad_sensitivity is not None and not set_max_touchpad_sensitivity(active):
            error = ctypes.WinError(ctypes.get_last_error())
            log.warning("Windows could not update touchpad input for zip ties: %s", error)

    def tie_key(self, event):
        """Tracks a physical Z press through repeats and changes of widget focus."""
        if self.pill.hasFocus() and not self.pill.isReadOnly():
            return False
        if event.isAutoRepeat():
            return self.z_held and not self.typing_z
        if event.type() == QEvent.Type.KeyRelease:
            if not self.z_held:
                return False
            consumed = not self.typing_z
            self.z_held = self.typing_z = False
            self.sync_tie()
            return consumed
        if event.modifiers() != Qt.KeyboardModifier.NoModifier:
            return False
        proxy = self.scene().focusItem()
        field = proxy.widget().focusWidget() if isinstance(proxy, QGraphicsProxyWidget) else None
        self.z_held = True
        spot = self.viewport().mapFromGlobal(QCursor.pos())
        over_canvas = self.viewport().rect().contains(spot) and self.itemAt(spot) is not proxy
        self.typing_z = (
            self.hasFocus()
            and isinstance(field, QLineEdit)
            and not field.isReadOnly()
            and not over_canvas
        )
        self.sync_tie()
        return not self.typing_z

    def sync_tie(self):
        active = self.tie_clicked or (self.z_held and not self.typing_z) or self.stroke is not None
        self.tie_button.setChecked(active)
        if active:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.viewport().unsetCursor()

    def cancel_stroke(self):
        self.stroke = None
        self.hits.clear()
        self.z_held = self.typing_z = False
        self.tie_clicked = False
        self.sync_tie()
        self.viewport().update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self.tie_button.isChecked():
            self.cancel_stroke()
        else:
            super().keyPressEvent(event)

    def mousePressEvent(self, event):
        spot = event.position().toPoint()
        tie_held = self.z_held and not (
            self.typing_z and isinstance(self.itemAt(spot), QGraphicsProxyWidget)
        )
        if event.button() == Qt.MouseButton.LeftButton and (self.tie_clicked or tie_held):
            point = self.mapToScene(spot)
            self.stroke = QLineF(point, point)
            self.typing_z = False
            self.scene().setFocusItem(None)
            self.sync_tie()
            self.viewport().update()
            return
        held = event.modifiers() & Qt.KeyboardModifier.ControlModifier
        modes = QGraphicsView.DragMode
        if self.wheel_target_at(spot):
            self.setDragMode(modes.NoDrag)
        else:
            self.setDragMode(modes.RubberBandDrag if held else modes.ScrollHandDrag)
        super().mousePressEvent(event)

    def aim(self, event):
        self.stroke.setP2(self.mapToScene(event.position().toPoint()))
        self.hits = {
            link: hit
            for link, wire in self.scene().wires.items()
            if (hit := wire.crossing(self.stroke)) is not None
        }
        self.viewport().update()

    def mouseMoveEvent(self, event):
        if self.stroke is None:
            super().mouseMoveEvent(event)
        else:
            self.aim(event)

    def mouseReleaseEvent(self, event):
        if self.stroke is not None and event.button() == Qt.MouseButton.LeftButton:
            self.aim(event)
            self.scene().tie_wires(self.hits)
            self.stroke = None
            self.hits.clear()
            self.tie_clicked = False
            self.sync_tie()
            self.viewport().update()
        else:
            super().mouseReleaseEvent(event)

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if self.stroke is not None:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#2379ae"), 3))
            for link in self.hits.keys() & self.scene().wires.keys():
                painter.drawPath(self.scene().wires[link].path())
            painter.setPen(QPen(QColor("#384756"), 0, Qt.PenStyle.DashLine))
            painter.drawLine(self.stroke)

    def wheel_target_at(self, spot):
        item = self.itemAt(spot)
        if isinstance(item, QGraphicsProxyWidget):
            root = item.widget()
            local = item.mapFromScene(self.mapToScene(spot)).toPoint()
            under = root.childAt(local) or root
        else:
            return None
        child = under
        while under:
            if under.property("canvasInput"):
                return under
            if isinstance(under, QAbstractScrollArea):
                bars = (under.horizontalScrollBar(), under.verticalScrollBar())
                return child if child in bars else under.viewport()
            under = under.parentWidget()
        return None

    def wheelEvent(self, event):
        spot = event.position().toPoint()
        target = self.wheel_target_at(spot)
        if target:
            proxy = self.itemAt(spot)
            root = proxy.widget()
            local = proxy.mapFromScene(self.mapToScene(spot))
            wheel = QWheelEvent(
                target.mapFrom(root, local), event.globalPosition(), event.pixelDelta(),
                event.angleDelta(), event.buttons(), event.modifiers(), event.phase(),
                event.inverted(), device=event.pointingDevice(),
            )
            QApplication.sendEvent(target, wheel)
            event.accept()
        else:
            factor = 1.15 ** (event.angleDelta().y() / 120)
            self.scale(factor, factor)


class Window(QWidget):
    """The editor window: a bar above a view of the scene.

    From left to right, the bar holds the button that plays and pauses the graph, the menu of
    components, which adds a component at the center of the view, the file menu, Open, and
    New Canvas. The component menu shows the default categories on one line and the other plugins
    below a rule. The graph starts paused, and pauses when a file opens.
    """

    def __init__(self, plugins):
        super().__init__()
        self.scene = Scene(plugins)
        self.saver = QTimer(self, interval=SETTLE, singleShot=True, timeout=self.autosave)
        self.scene.edited.connect(self.schedule_save)
        self.modified = False
        self.adopt(None)
        self.view = View(self.scene)

        self.player = QToolButton(checkable=True)
        self.player.toggled.connect(self.play)
        self.play(False)
        defaults, others = QMenuBar(), QMenuBar()
        self.scene.fill(defaults, True)
        self.scene.fill(others, False)
        components = QVBoxLayout()
        components.setSpacing(2)
        components.addWidget(defaults, 0, Qt.AlignmentFlag.AlignHCenter)
        if others.actions():
            rule = QFrame()
            rule.setFixedHeight(1)
            rule.setStyleSheet("background: #d0d0d0;")
            components.addWidget(rule)
            components.addWidget(others, 0, Qt.AlignmentFlag.AlignHCenter)
        for line in (defaults, others):
            line.triggered.connect(
                lambda action: self.scene.add(
                    action.data(), self.view.mapToScene(self.view.viewport().rect().center()),
                    centered=True,
                )
            )
        self.search = NodeSearch(self.view, (defaults, others))
        self.addAction("Find a node to add…", self.search.open).setShortcut(
            QKeySequence.StandardKey.Find
        )
        files = QMenu(self)
        open_action = files.addAction(icon("open"), "Open…", self.open)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.setToolTip("Open")
        self.addAction(open_action)
        opener = QToolButton(accessibleName="Open")
        opener.setDefaultAction(open_action)
        for text, keys, act in (
            ("Save", QKeySequence.StandardKey.Save, self.save),
            ("Save As…", QKeySequence.StandardKey.SaveAs, self.save_as),
        ):
            action = files.addAction(text, act)
            action.setShortcut(keys)
            self.addAction(action)
        disk = icon_button("save", "Save", popupMode=QToolButton.ToolButtonPopupMode.InstantPopup)
        disk.setMenu(files)
        new = icon_button("plus", "New canvas")
        new.clicked.connect(self.new_canvas)
        for button in (self.player, disk, opener, new):
            button.setStyleSheet(BUTTON)

        bar = QGridLayout()
        bar.setContentsMargins(16, 14, 16, 6)
        bar.addWidget(self.player, 0, 0, Qt.AlignmentFlag.AlignLeft)
        bar.addLayout(components, 0, 0, Qt.AlignmentFlag.AlignHCenter)
        bar.addWidget(beside(disk, opener, new), 0, 0, Qt.AlignmentFlag.AlignRight)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(self.view)

    def showEvent(self, event):
        super().showEvent(event)
        self.windowHandle().installEventFilter(self)

    def eventFilter(self, watched, event):
        if watched is self.windowHandle():
            kind = event.type()
            if (
                kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
                and event.key() == Qt.Key.Key_Z
            ):
                return self.view.tie_key(event)
            if kind == QEvent.Type.FocusOut:
                self.view.cancel_stroke()
        return super().eventFilter(watched, event)

    def play(self, on):
        """Plays or pauses the graph. The button shows what a click does next."""
        icon = QStyle.StandardPixmap.SP_MediaPause if on else QStyle.StandardPixmap.SP_MediaPlay
        self.player.setIcon(self.style().standardIcon(icon))
        self.player.setToolTip("Pause" if on else "Play")
        if on:
            self.scene.graph.play()
        else:
            self.scene.graph.pause()

    def adopt(self, path):
        self.file = path
        self.library_chip = bool(path and FilePath(path).resolve().is_relative_to(CHIPS.resolve()))
        self.setWindowTitle(f"{FilePath(path).name} - LabDAG" if path else "LabDAG")

    def replace_scene(self, scene, path):
        self.scene.edited.disconnect(self.schedule_save)
        self.player.setChecked(False)
        self.view.display(scene)
        self.view.resetTransform()
        frame = scene.itemsBoundingRect()
        viewport = QRectF(self.view.viewport().rect())
        viewport.moveCenter(frame.center())
        scene.setSceneRect(scene.sceneRect() | frame | viewport)
        if frame.width() > viewport.width() or frame.height() > viewport.height():
            self.view.fitInView(frame, Qt.AspectRatioMode.KeepAspectRatio)
        self.view.centerOn(frame.center())
        self.scene.deleteLater()
        self.scene = scene
        self.scene.edited.connect(self.schedule_save)
        self.view.message.hide()
        self.adopt(path)

    def new_canvas(self):
        self.commit_fields()
        if not self.autosave():
            return
        self.replace_scene(Scene(self.scene.plugins), None)

    def open(self):
        folder = str(FilePath(self.file).parent) if self.file else ""
        path, _ = QFileDialog.getOpenFileName(self, "Open", folder, FILES)
        if not path:
            return
        self.commit_fields()
        if not self.autosave():
            return
        try:
            data = json.loads(FilePath(path).read_text(encoding="utf-8"))
            replacement = Scene.from_data(self.scene.plugins, data)
        except Exception as error:
            log.exception("%s failed to open", path)
            self.scene.failed.emit(f"{FilePath(path).name} did not open: {error}")
        else:
            self.replace_scene(replacement, path)

    def save(self):
        if self.scene.level is not None:
            self.view.keep(self.scene.level)
        elif self.file:
            self.commit_fields()
            self.write(self.file)
        else:
            self.save_as()

    def save_as(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save As", self.file or "", FILES)
        if path:
            self.commit_fields()
            self.write(path)

    def commit_fields(self):
        self.view.pill.finish()
        self.scene.setFocusItem(None)

    def schedule_save(self):
        if self.file and not self.library_chip:
            self.modified = True
            self.saver.start()

    def autosave(self):
        return not self.modified or self.write(self.file)

    def write(self, path):
        self.scene.graph.flush(through_current=True)
        try:
            data = self.scene.dump()
            if (
                self.library_chip
                and path == self.file
                and (style := self.scene.chip_styles.get(FilePath(path).stem))
            ):
                data["appearance"] = style
            store(path, data)
        except Exception as error:
            name = FilePath(path).name
            log.exception("%s failed to save", name)
            self.scene.failed.emit(f"{name} did not save: {error}")
            return False
        self.adopt(path)
        self.saver.stop()
        self.modified = False
        return True

    def closeEvent(self, event):
        self.commit_fields()
        if not self.autosave():
            event.ignore()
            return
        super().closeEvent(event)
