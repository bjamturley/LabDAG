"""The widgets that show and edit the values of ports."""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar

import numpy as np
from PyQt6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QPoint,
    QRect,
    QSignalBlocker,
    QSize,
    Qt,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QCloseEvent,
    QColor,
    QFocusEvent,
    QIcon,
    QMouseEvent,
)
from PyQt6.QtWidgets import (
    QApplication,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QFrame,
    QGraphicsView,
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

import labdag as ld
from labdag.previews import FIGURE, format_value
from labdag.types import NUMERIC_DTYPE_KINDS, parse_color

if TYPE_CHECKING:
    from labdag.ui import PreviewFactory
    from labdag.ui.scene import Scene

ValueT = TypeVar("ValueT")

# The folder of the SVG icons.
ICONS = pathlib.Path(__file__).parent.with_name("icons")
# The size of the list that shows the values of an array.
LIST = QSize(160, 220)
# The number of steps of a slider.
SLIDER = 1000
# The narrowest width of a one-line field and of a slider, in pixels.
FIELD_WIDTH = 110
SLIDER_WIDTH = 110
# The narrowest width of the field beside a slider, in pixels.
SLIDER_FIELD_WIDTH = 50
# The narrowest width of a text box of several lines, its height in lines, and the height that it
# adds around the lines, in pixels.
TEXT_BOX_WIDTH = 220
TEXT_BOX_LINES = 5
TEXT_BOX_FRAME = 12
# The color of the outline of a node whose latest work failed.
FAILED = "#e0556a"
# The style sheet of the tool buttons.
BUTTON = """
QToolButton { border: none; border-radius: 4px; padding: 6px; background: #dcdcdc; }
QToolButton:hover { background: #cacaca; }
QToolButton:disabled { background: transparent; color: palette(text); font-weight: bold; }
QToolButton::menu-indicator { image: none; }
"""


def place_side_by_side(*widgets: QWidget) -> QWidget:
    """Puts widgets side by side in one widget."""
    box = QWidget()
    layout = QHBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    return box


def load_icon(name: str) -> QIcon:
    return QIcon(str(ICONS / f"{name}.svg"))


def make_icon_button(
    name: str,
    label: str,
    parent: QWidget | None = None,
    *,
    is_checkable: bool = False,
    is_checked: bool = False,
    should_auto_raise: bool = False,
) -> QToolButton:
    button = QToolButton(parent)
    button.setCheckable(is_checkable)
    button.setChecked(is_checked)
    button.setAutoRaise(should_auto_raise)
    button.setIcon(load_icon(name))
    button.setToolTip(label)
    button.setAccessibleName(label)
    return button


# An editor factory takes a function that sends a value to the port. It returns the editor
# widget and a function that shows a value in it.


class PortLineEdit(QLineEdit):
    rejected = pyqtSignal(str, arguments=["reason"])


def make_line_editor(
    parse: Callable[[str], ValueT], send: Callable[[ValueT], object]
) -> tuple[QLineEdit, Callable[[object], None]]:
    """A text field that sends its content on Enter, or when it loses focus after an edit.

    The field restores the last value and reports the reason when an edit fails.
    """
    edit = PortLineEdit()
    edit.setMinimumWidth(FIELD_WIDTH)
    latest = None

    def show(value: object):
        nonlocal latest
        latest = value
        if not edit.isModified():
            edit.setText(format_value(value))
            edit.setCursorPosition(0)

    def commit():
        edit.setModified(False)
        try:
            send(parse(edit.text()))
        except ValueError as error:
            show(latest)
            edit.rejected.emit(str(error))

    edit.returnPressed.connect(commit)
    edit.editingFinished.connect(lambda: edit.isModified() and commit())
    return edit, show


class ValueList(QAbstractListModel):
    """The values of an array or a list, one to a row."""

    rows: np.ndarray | list | tuple = ()

    def show(self, value: object):
        self.beginResetModel()
        if isinstance(value, np.ndarray):
            value = value.ravel()
        self.rows = value if isinstance(value, np.ndarray | list) else ()
        self.endResetModel()

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> str | None:
        if role == Qt.ItemDataRole.DisplayRole and index.isValid():
            return str(self.rows[index.row()])
        return None


class Viewer(QLineEdit):
    """A read-only field for values. A click on an array or a list opens a list of its values."""

    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setMinimumWidth(FIELD_WIDTH)
        self.values = ValueList()
        self.list = QListView()
        self.list.setModel(self.values)
        # A popup window closes on a press outside it, so a plain widget around the list serves as the popup.
        self.popup = place_side_by_side(self.list)
        self.popup.setParent(self, Qt.WindowType.Popup)

    def display(self, value: object):
        self.setText(format_value(value))
        self.setCursorPosition(0)
        # A number fills one line, so the first row gives the height of every row.
        self.list.setUniformItemSizes(isinstance(value, np.ndarray) and value.dtype.kind in NUMERIC_DTYPE_KINDS)
        self.values.show(value)

    def mousePressEvent(self, _event: QMouseEvent | None):
        if len(self.values.rows):
            self.popup.setGeometry(QRect(self.mapToGlobal(self.rect().bottomLeft()), LIST))
            self.popup.show()


def make_list_preview() -> tuple[QListView, Callable[[object], None]]:
    """Builds a list of the values of an array or a list."""
    view, values = QListView(), ValueList()
    view.setModel(values)
    return view, values.show


def make_path_editor(
    send: Callable[[str], object],
    mode: QFileDialog.FileMode = QFileDialog.FileMode.AnyFile,
    file_filter: str = "",
) -> tuple[QWidget, Callable[[object], None]]:
    """A text field for a path, with a button that picks a file or folder."""
    edit, show = make_line_editor(str, send)
    is_folder = mode == QFileDialog.FileMode.Directory
    browse = make_icon_button("open", "Browse for a folder" if is_folder else "Browse for a file")

    def pick():
        window = QApplication.activeWindow()
        if is_folder:
            path = QFileDialog.getExistingDirectory(window, "Choose Folder", edit.text())
        elif mode == QFileDialog.FileMode.ExistingFile:
            path, _ = QFileDialog.getOpenFileName(window, "Open File", edit.text(), file_filter)
        else:
            options = QFileDialog.Option.DontConfirmOverwrite
            path, _ = QFileDialog.getSaveFileName(window, "Choose File", edit.text(), file_filter, options=options)
        if path:
            send(path)

    browse.clicked.connect(pick)
    return place_side_by_side(edit, browse), show


def make_bool_editor(send: Callable) -> tuple[QWidget, Callable[[object], None]]:
    """Two buttons. The button of the current value stays down."""
    buttons = {value: QPushButton(format_value(value)) for value in (True, False)}
    for value, button in buttons.items():
        button.setCheckable(True)
        button.setProperty("choice", True)
        button.setAutoExclusive(True)
        button.clicked.connect(lambda _, value=value: send(value))
    return place_side_by_side(*buttons.values()), lambda value: buttons[bool(value)].setChecked(True)


def make_choice_editor(port: ld.In, send: Callable) -> tuple[QComboBox, Callable[[object], None]]:
    box = QComboBox()

    def activate(label: str):
        send(box.currentData() if isinstance(port.choices, dict) else label)

    box.textActivated.connect(activate)
    choices = ()

    def show(value: object):
        nonlocal choices
        if choices != port.choices:
            choices = port.choices
            box.clear()
            options = choices.items() if isinstance(choices, dict) else ((key, key) for key in choices)
            if port.should_sort_choices:
                options = sorted(options, key=lambda option: option[1].casefold())
            for key, label in options:
                box.addItem(label, key)
        index = box.findData(value)
        if index < 0:
            box.setPlaceholderText(f"{value} (unavailable)")
        box.setCurrentIndex(index)

    return box, show


class TextBox(QPlainTextEdit):
    """A text field of several lines. It sends its content when it loses the focus."""

    def __init__(self, send: Callable):
        super().__init__()
        self.send = send
        self.setTabChangesFocus(True)
        self.setMinimumWidth(TEXT_BOX_WIDTH)
        self.setFixedHeight(TEXT_BOX_LINES * self.fontMetrics().lineSpacing() + TEXT_BOX_FRAME)

    def display(self, value: object):
        document = self.document()
        if document is not None and not document.isModified():
            self.setPlainText(format_value(value))

    def focusOutEvent(self, event: QFocusEvent | None):
        document = self.document()
        if document is not None and document.isModified():
            document.setModified(False)
            self.send(self.toPlainText())
        super().focusOutEvent(event)


def make_slider_editor(
    port: ld.In[float | None], send: Callable[[float], object]
) -> tuple[QWidget, Callable[[object], None]]:
    """A slider across the bounds of a number, beside a field for the exact value."""
    edit, display = make_line_editor(port.type.parse or float, send)
    edit.setMinimumWidth(SLIDER_FIELD_WIDTH)
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, SLIDER)
    slider.setMinimumWidth(SLIDER_WIDTH)
    span = port.high - port.low
    slider.valueChanged.connect(lambda step: send(port.low + span * step / SLIDER))

    def show(value: object):
        display(value)
        if isinstance(value, int | float) and not slider.isSliderDown():
            with QSignalBlocker(slider):
                slider.setValue(round((value - port.low) / span * SLIDER))

    return place_side_by_side(slider, edit), show


def make_color_editor(send: Callable) -> tuple[QWidget, Callable[[object], None]]:
    """A swatch that opens the color dialog, beside the color as text."""
    edit, display = make_line_editor(parse_color, send)
    swatch = QToolButton()
    swatch.setToolTip("Choose color")
    swatch.setAccessibleName("Choose color")

    def show(value: object):
        display(value)
        swatch.setStyleSheet(f"border: 1px solid palette(mid); background: {value};")

    def pick():
        color = QColorDialog.getColor(QColor(edit.text()), QApplication.activeWindow(), "Color")
        if color.isValid():
            send(color.name())

    swatch.clicked.connect(pick)
    return place_side_by_side(swatch, edit), show


def make_port_editor(port: ld.In | ld.Out, send: Callable) -> tuple[QWidget, Callable[[object], None]]:
    """Builds the editor that shows the values of a port."""
    if make_editor := getattr(port, "make_editor", None):
        return make_editor(send)
    if isinstance(port, ld.FileInput):
        return make_path_editor(
            send,
            QFileDialog.FileMode.Directory if port.is_directory else QFileDialog.FileMode.ExistingFile,
        )
    if isinstance(port, ld.In):
        if port.choices:
            return make_choice_editor(port, send)
        if port.has_slider:
            return make_slider_editor(port, send)
        if port.is_multiline:
            box = TextBox(send)
            return box, box.display
    if factory := ld.ui.find_editor(port):
        return factory(send)
    if parse := port.type.parse:
        if isinstance(port, ld.In) and port.default is None:
            return make_line_editor(lambda text: parse(text) if text else None, send)
        return make_line_editor(parse, send)
    viewer = Viewer()
    return viewer, viewer.display


class Inspector(QFrame):
    """A popup that shows the latest value of a port: its type, its text, and its preview.

    It follows the value while it stays open. A press outside closes it.
    """

    def __init__(self, view: QGraphicsView):
        super().__init__(view, Qt.WindowType.Popup)
        self.setStyleSheet("Inspector { background: palette(base); border: 1px solid palette(mid); }")
        self.caption = QLabel()
        self.caption.setMaximumWidth(FIGURE.width())
        self.column = QVBoxLayout(self)
        self.column.addWidget(self.caption)
        self.body: QWidget | None = None
        self.preview: PreviewFactory | None = None
        self.display: Callable | None = None

    def open(self, scene: Scene, node: ld.Node, port: str, position: QPoint):
        self.scene, self.node, self.port = scene, node, port
        self.refresh()
        self.move(position)
        self.show()

    def closeEvent(self, event: QCloseEvent | None):
        self.setAttribute(Qt.WidgetAttribute.WA_NoMouseReplay)
        super().closeEvent(event)

    def refresh(self):
        value = self.scene.read_latest_value(self.node, self.port)
        wire_type = self.scene.resolve_carried_type(self.node, self.port)
        preview = ld.ui.find_preview(wire_type, value)
        if wire_type == ld.Array and isinstance(value, np.ndarray) and value.dtype.kind not in NUMERIC_DTYPE_KINDS:
            preview = make_list_preview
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
        text = wire_type.name if value is None else f"{wire_type.name}: {format_value(value)}"
        metrics = self.caption.fontMetrics()
        self.caption.setText(metrics.elidedText(text, Qt.TextElideMode.ElideRight, FIGURE.width()))
        if self.display is not None:
            self.scene.graph.call(self.display, value, node=self.node)
        self.adjustSize()
