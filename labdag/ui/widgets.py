"""The widgets that show and edit the values of ports."""

from pathlib import Path as FilePath

import numpy as np
from PyQt6.QtCore import (
    QAbstractListModel,
    QRect,
    QSize,
    Qt,
)
from PyQt6.QtGui import (
    QColor,
    QIcon,
)
from PyQt6.QtWidgets import (
    QApplication,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from labdag.graph import (
    Array,
    Bool,
    Color,
    FileInput,
    In,
    Out,
    Path,
)
from labdag.preview import FIGURE, PREVIEWS, form

ICONS = FilePath(__file__).parent.with_name("icons")
# The size of the list that shows the items of an array.
LIST = QSize(160, 220)
# The number of steps of a slider.
SLIDER = 1000
# The color of the outline of a node whose latest work failed.
FAILED = "#e0556a"
BUTTON = """
QToolButton { border: none; border-radius: 4px; padding: 6px; background: #dcdcdc; }
QToolButton:hover { background: #cacaca; }
QToolButton:disabled { background: transparent; color: palette(text); font-weight: bold; }
QToolButton::menu-indicator { image: none; }
"""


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


def items_preview():
    """Builds a list of the items of an array or a list."""
    view, items = QListView(), Items()
    view.setModel(items)

    def show(value):
        items.beginResetModel()
        if isinstance(value, np.ndarray):
            value = value.ravel()
        items.rows = value if isinstance(value, np.ndarray | list) else ()
        items.endResetModel()

    return view, show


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

    def activate(label):
        send(box.currentData() if isinstance(port.choices, dict) else label)

    box.textActivated.connect(activate)
    choices = ()

    def show(value):
        nonlocal choices
        if choices != port.choices:
            choices = port.choices
            box.clear()
            items = (
                choices.items() if isinstance(choices, dict) else ((key, key) for key in choices)
            )
            if port.sort_choices:
                items = sorted(items, key=lambda item: item[1].casefold())
            for key, label in items:
                box.addItem(label, key)
        index = box.findData(value)
        if index < 0:
            box.setPlaceholderText(f"{value} (unavailable)")
        box.setCurrentIndex(index)

    return box, show


class TextBox(QPlainTextEdit):
    """A text field of several lines. It sends its content when it loses the focus."""

    def __init__(self, send):
        super().__init__()
        self.send = send
        self.setTabChangesFocus(True)
        self.setMinimumWidth(220)
        self.setFixedHeight(5 * self.fontMetrics().lineSpacing() + 12)

    def display(self, value):
        if not self.document().isModified():
            self.setPlainText(form(value))

    def focusOutEvent(self, event):
        if self.document().isModified():
            self.document().setModified(False)
            self.send(self.toPlainText())
        super().focusOutEvent(event)


def text_editor(send):
    box = TextBox(send)
    return box, box.display


def slider_editor(port, send):
    """A slider across the bounds of a number, beside a field for the exact value."""
    edit, display = line_editor(port.type.parse, send)
    edit.setMinimumWidth(50)
    slider = QSlider(Qt.Orientation.Horizontal, minimum=0, maximum=SLIDER)
    slider.setMinimumWidth(110)
    span = port.high - port.low
    slider.valueChanged.connect(lambda step: send(port.low + span * step / SLIDER))

    def show(value):
        display(value)
        if value is not None and not slider.isSliderDown():
            slider.blockSignals(True)
            slider.setValue(round((value - port.low) / span * SLIDER))
            slider.blockSignals(False)

    return beside(slider, edit), show


def color_editor(send):
    """A swatch that opens the color dialog, beside the color as text."""
    edit, display = line_editor(Color.parse, send)
    swatch = QToolButton(toolTip="Choose color", accessibleName="Choose color")

    def show(value):
        display(value)
        swatch.setStyleSheet(f"border: 1px solid palette(mid); background: {value};")

    def pick():
        color = QColorDialog.getColor(QColor(edit.text()), QApplication.activeWindow(), "Color")
        if color.isValid():
            send(color.name())

    swatch.clicked.connect(pick)
    return beside(swatch, edit), show


# The editor of each built-in type that has one of its own. A type from a plugin names its
# editor itself.
EDITORS = {Bool: bool_editor, Path: path_editor, Color: color_editor}


def editor(port: In | Out, send):
    """Builds the editor that shows the values of a port."""
    if isinstance(port, FileInput):
        return path_editor(
            send,
            QFileDialog.FileMode.Directory if port.directory else QFileDialog.FileMode.ExistingFile,
        )
    if getattr(port, "choices", ()):
        return choice_editor(port, send)
    if isinstance(port, In):
        if port.type.editor:
            return port.type.editor(port, send)
        if port.slider:
            return slider_editor(port, send)
        if port.multiline:
            return text_editor(send)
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


class Inspector(QFrame):
    """A popup that shows the latest value of a port: its type, its text, and its preview.

    It follows the value while it stays open. A press outside closes it.
    """

    def __init__(self, view):
        super().__init__(view, Qt.WindowType.Popup)
        self.setStyleSheet(
            "Inspector { background: palette(base); border: 1px solid palette(mid); }"
        )
        self.caption = QLabel()
        self.caption.setMaximumWidth(FIGURE.width())
        self.column = QVBoxLayout(self)
        self.column.addWidget(self.caption)
        self.body = None
        self.preview = None
        self.display = None

    def open(self, scene, node, port, position):
        self.scene, self.node, self.port = scene, node, port
        self.refresh()
        self.move(position)
        self.show()

    def closeEvent(self, event):
        self.setAttribute(Qt.WidgetAttribute.WA_NoMouseReplay)
        super().closeEvent(event)

    def refresh(self):
        value = self.scene.latest(self.node, self.port)
        kind = self.scene.carried(self.node, self.port)
        preview = kind.preview or PREVIEWS.get(kind)
        if kind == Array and isinstance(value, np.ndarray) and value.dtype.kind not in "biuf":
            preview = items_preview
        if self.preview is not preview:
            if self.body is not None:
                self.column.removeWidget(self.body)
                self.body.hide()
                self.body.deleteLater()
            self.preview = preview
            self.body, self.display = preview() if preview else (None, None)
            if self.body is not None:
                self.body.setFixedSize(FIGURE)
                self.column.addWidget(self.body)
        text = kind.name if value is None else f"{kind.name}: {form(value)}"
        metrics = self.caption.fontMetrics()
        self.caption.setText(metrics.elidedText(text, Qt.TextElideMode.ElideRight, FIGURE.width()))
        if self.display is not None:
            self.scene.graph.call(self.display, value, node=self.node)
        self.adjustSize()
