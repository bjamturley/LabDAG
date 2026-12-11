"""The view of the canvas, with its search, its message box, and its chip shelf."""

from __future__ import annotations

import ctypes
import logging
import sys
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from html import escape

from PyQt6.QtCore import (
    QEvent,
    QLineF,
    QModelIndex,
    QPoint,
    QPointF,
    QRectF,
    QSize,
    Qt,
    QTime,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QColor,
    QCursor,
    QFocusEvent,
    QFont,
    QFontInfo,
    QFontMetrics,
    QHideEvent,
    QIcon,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QRegion,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QAbstractScrollArea,
    QApplication,
    QColorDialog,
    QFrame,
    QGraphicsProxyWidget,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from labdag.node import Link
from labdag.ui.canvas_style import LIGHTNESS_MIDPOINT
from labdag.ui.chips import Chip, Element, configurations
from labdag.ui.items import Note, Port
from labdag.ui.scene import Scene, partner
from labdag.ui.widgets import BUTTON, FAILED, ICONS, icon, icon_button

log = logging.getLogger(__name__)

# Windows can suppress touchpad drags during a letter keypress in the foreground app.
set_max_touchpad_sensitivity = (
    getattr(ctypes.WinDLL("user32", use_last_error=True), "SetMaxTouchpadSensitivity", None)
    if sys.platform == "win32"
    else None
)
# The number of messages that the message box keeps.
HISTORY = 50
# The smallest and the largest scale of the view.
ZOOM = (0.1, 4.0)
# The key that adds a note at the pointer.
ADD_NOTE = QKeySequence("N")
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


class Message(QFrame):
    """A message that stays until the user dismisses it. The clock lists the earlier messages."""

    def __init__(self):
        super().__init__()
        self.setStyleSheet(f"Message {{ background: palette(base); border-radius: 6px; border: 1px solid {FAILED}; }}")
        self.text = QLabel()
        # The time and the text of each message, the latest last.
        self.history: list[tuple[str, str]] = []
        earlier = icon_button("clock", "Earlier messages", should_auto_raise=True)
        earlier.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        earlier.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        self.earlier = QMenu(earlier)
        self.earlier.aboutToShow.connect(self.list_history)
        earlier.setMenu(self.earlier)
        dismiss = icon_button("close", "Dismiss message", should_auto_raise=True)
        dismiss.clicked.connect(self.hide)
        layout = QHBoxLayout(self)
        layout.addWidget(self.text)
        layout.addWidget(earlier)
        layout.addWidget(dismiss)
        self.hide()

    def post(self, text: str):
        time = QTime.currentTime().toString("HH:mm:ss")
        self.history = [*self.history[1 - HISTORY :], (time, text)]
        self.text.setText(text)
        self.show()

    def list_history(self):
        self.earlier.clear()
        for time, text in reversed(self.history):
            self.earlier.addAction(f"{time}  {text}")


class ChipPill(QLineEdit):
    """Shows the chip path and edits its last title on a double-click."""

    leave = pyqtSignal(arguments=[])
    renamed = pyqtSignal(str, arguments=["title"])

    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setAccessibleName("Current chip")
        self.setToolTip("Click to return to the top level. Double-click to edit the title.")
        self.setFixedHeight(28)
        self.breadcrumb = QLabel(self)
        self.breadcrumb.setTextFormat(Qt.TextFormat.RichText)
        self.breadcrumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.breadcrumb.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.path: list[str] = []
        self.selectionChanged.connect(self.show_breadcrumb)
        self.click_timer = QTimer(self)
        self.click_timer.setSingleShot(True)
        self.click_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.click_timer.timeout.connect(self.leave)
        self.returnPressed.connect(self.finish)

    def display(self, path: list[str], color: QColor):
        self.click_timer.stop()
        self.path = path
        self.setReadOnly(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setText(" / ".join(path))
        ink = "white" if color.lightness() < LIGHTNESS_MIDPOINT else "black"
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
        self.breadcrumb.setVisible(self.isReadOnly() and len(self.path) > 1 and not self.hasSelectedText())

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
        if self.isReadOnly() and event.button() == Qt.MouseButton.LeftButton:
            if self.rect().contains(event.position().toPoint()):
                self.click_timer.start(QApplication.doubleClickInterval())
        else:
            super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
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

    def focusOutEvent(self, event: QFocusEvent | None) -> None:
        if event is None:
            return
        if event.reason() != Qt.FocusReason.PopupFocusReason:
            self.finish()
        super().focusOutEvent(event)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if event is None:
            return
        if event.key() == Qt.Key.Key_Escape and not self.isReadOnly():
            self.renamed.emit(self.path[-1])
        elif self.isReadOnly() and event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Return):
            self.leave.emit()
        else:
            super().keyPressEvent(event)


class NodeResult(QStyledItemDelegate):
    """Draws the component name above its menu path."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.name_font = QFont(parent.font())
        self.name_font.setPointSizeF(QFontInfo(self.name_font).pointSizeF() + 3)
        self.name_font.setBold(True)
        self.name_metrics = QFontMetrics(self.name_font, parent)

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        if not index.data(Qt.ItemDataRole.AccessibleDescriptionRole):
            return super().sizeHint(option, index)
        return QSize(0, 14 + self.name_metrics.height() + 2 + option.fontMetrics.height())

    def paint(self, painter: QPainter | None, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        path = index.data(Qt.ItemDataRole.AccessibleDescriptionRole)
        if not path or painter is None:
            super().paint(painter, option, index)
            return
        style = QStyleOptionViewItem(option)
        self.initStyleOption(style, index)
        name = style.text
        style.text = ""
        widget_style = style.widget.style() if style.widget is not None else None
        if widget_style is None:
            return
        widget_style.drawControl(QStyle.ControlElement.CE_ItemViewItem, style, painter, style.widget)

        selected = style.state & QStyle.StateFlag.State_Selected
        ink = style.palette.highlightedText() if selected else style.palette.text()
        rect = style.rect.adjusted(12, 7, -12, -7)
        painter.save()
        painter.setPen(ink.color())
        painter.setFont(self.name_font)
        elide = Qt.TextElideMode.ElideRight
        painter.drawText(
            rect.left(),
            rect.top() + self.name_metrics.ascent(),
            self.name_metrics.elidedText(name, elide, rect.width()),
        )
        painter.setFont(style.font)
        if not selected:
            painter.setOpacity(0.72)
        painter.drawText(
            rect.left(),
            rect.top() + self.name_metrics.height() + 2 + style.fontMetrics.ascent(),
            style.fontMetrics.elidedText(path, elide, rect.width()),
        )
        painter.restore()


class NodeSearch(QWidget):
    """Finds a node to add, or a node on the canvas to show.

    Opened for a wire that the user let go on the background, it lists the nodes that take the
    wire, adds the chosen one at that place, and links it.
    """

    def __init__(self, view: View, menus: Iterable[QWidget]):
        flags = Qt.WindowType
        super().__init__(view, flags.Popup | flags.FramelessWindowHint | flags.NoDropShadowWindowHint)
        self.view = view

        def entries(menu: QWidget, path: tuple = ()) -> Iterator[tuple[str, str, QAction]]:
            for action in menu.actions():
                if submenu := action.menu():
                    yield from entries(submenu, (*path, action.text()))
                elif action.isEnabled():
                    yield action.text(), " / ".join(path), action

        self.entries = [entry for menu in menus for entry in entries(menu)]
        # The port and the place of the wire that the search serves, if any.
        self.wire: tuple[Port, QPointF] | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.panel = QFrame()
        self.panel.setObjectName("nodeSearchPanel")
        self.setStyleSheet("""
            #nodeSearchPanel { background: palette(base); border: 1px solid palette(mid);
                border-radius: 12px; }
            QLineEdit { background: transparent; border: none; padding: 6px; font-size: 16pt; }
            QListWidget { background: transparent; border: none; }
            QListWidget::item { padding: 5px 8px; }
            QListWidget::item:selected { background: palette(highlight);
                color: palette(highlighted-text); border-radius: 5px; }
        """)
        self.query = QLineEdit()
        self.query.setPlaceholderText("Search nodes to add…")
        self.query.setAccessibleName("Add a node")
        self.query.addAction(icon("find"), QLineEdit.ActionPosition.LeadingPosition)
        self.results = QListWidget()
        self.results.setAccessibleName("Matching nodes")
        self.results.setItemDelegate(NodeResult(self.results))
        self.results.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.results.hide()
        self.popup = QVBoxLayout(self)
        self.popup.setContentsMargins(0, 0, 0, 0)
        self.popup.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        self.popup.addWidget(self.panel)
        self.column = QVBoxLayout(self.panel)
        self.column.setContentsMargins(8, 5, 8, 5)
        self.column.setSpacing(2)
        self.column.addWidget(self.query)
        self.column.addWidget(self.results)
        self.query.textChanged.connect(self.match)
        self.query.returnPressed.connect(lambda: self.choose(self.results.currentItem()))
        self.results.itemClicked.connect(self.choose)

    def open(self, wire: tuple[Port, QPointF] | None = None):
        """Opens the search. Given the port and the place of a wire that the user let go, it
        lists the nodes that take the wire.
        """
        viewport = self.view.viewport_widget
        self.wire = wire
        self.query.clear()
        self.panel.setFixedWidth(min(480, viewport.width()))
        self.match("")
        self.move(viewport.mapToGlobal(viewport.rect().center()) - self.rect().center())
        self.show()
        self.query.setFocus()

    def candidates(self, query: str) -> Iterator[tuple[str, str, Callable[[], object]]]:
        """Lists the name, the path, and the action of each entry that matches a query."""
        scene = self.view.canvas
        if self.wire:
            port, place = self.wire
            for name, path, action in self.entries:
                cls = action.data()
                if query in name.casefold() and partner(cls, port, scene.offered(port)):
                    yield name, path, partial(scene.add, cls, place, port=port)
            return
        for name, path, action in self.entries:
            if (
                query in name.casefold()
                or query in path.casefold()
                or query == getattr(action.data(), "ABBREVIATION", "").casefold()
            ):
                yield name, path, action.trigger
        for element in scene.styles:
            if query in scene.title(element).casefold():
                yield scene.title(element), "On the canvas", partial(self.view.reveal, element)

    def match(self, text: str):
        self.results.clear()
        query = text.strip().casefold()
        listed = bool(query or self.wire)
        if listed:
            matches = sorted(
                self.candidates(query),
                key=lambda hit: (not hit[0].casefold().startswith(query), hit[0].casefold()),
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
            space = self.view.viewport_widget.height() // 2 - self.query.height() // 2 - 12
            self.results.setFixedHeight(min(row_height * min(6, self.results.count()), max(row_height, space)))
        self.results.setVisible(listed)
        self.fit_panel()

    def fit_panel(self):
        self.column.activate()
        self.popup.activate()

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if event is None:
            return
        if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down) and self.results.currentItem():
            step = 1 if event.key() == Qt.Key.Key_Down else -1
            row = max(0, min(self.results.count() - 1, self.results.currentRow() + step))
            self.results.setCurrentRow(row)
        else:
            super().keyPressEvent(event)

    def choose(self, row: QListWidgetItem | None):
        if row is None or (action := row.data(Qt.ItemDataRole.UserRole)) is None:
            return
        self.hide()
        self.view.setFocus()
        action()

    def hideEvent(self, event: QHideEvent | None) -> None:
        """Releases the canvas that the results and the wire refer to."""
        super().hideEvent(event)
        self.results.clear()
        self.wire = None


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
    right holds the note, zip tie, and grid buttons.
    Hold Z or click the zip tie, then drag across wires to tie them together.
    Press N to add a note at the pointer, or click the note button and then the canvas.
    """

    def __init__(self, scene: Scene):
        super().__init__()
        # The widget that shows the scene.
        self.viewport_widget = QWidget()
        self.setViewport(self.viewport_widget)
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
        painter.drawLines([QLineF(*line) for at in (2, 8, 14) for line in ((at, 0, at, 16), (0, at, 16, at))])
        painter.end()
        self.snap = QToolButton()
        self.snap.setIcon(QIcon(mesh))
        self.snap.setCheckable(True)
        self.snap.setToolTip("Snap to grid")
        self.snap.setChecked(scene.snap)
        self.snap.setStyleSheet(BUTTON + "QToolButton:checked { background: #9db8d8; }")
        self.snap.toggled.connect(lambda on: setattr(self.canvas, "snap", on))
        strap = QPixmap(16, 16)
        strap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(strap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#404040"), 1.5))
        painter.setBrush(QColor("#afc0ce"))
        painter.drawRoundedRect(QRectF(6, 2, 4, 12), 1, 1)
        painter.end()
        self.tie_button = QToolButton()
        self.tie_button.setIcon(QIcon(strap))
        self.tie_button.setCheckable(True)
        self.tie_button.setAccessibleName("Zip tie")
        self.tie_button.setToolTip("Zip tie: drag across two or more wires (hold Z)")
        self.tie_button.setStyleSheet(self.snap.styleSheet())
        self.tie_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tie_button.clicked.connect(self.click_tie)
        self.tie_button.toggled.connect(self.allow_touchpad_drag)
        self.tie_clicked = False
        lines = QPixmap(16, 16)
        lines.fill(Qt.GlobalColor.transparent)
        painter = QPainter(lines)
        painter.setPen(QPen(QColor("#404040"), 1.5))
        painter.drawLines([QLineF(3, y, right, y) for y, right in ((4, 13), (8, 13), (12, 9))])
        painter.end()
        self.note_button = QToolButton()
        self.note_button.setIcon(QIcon(lines))
        self.note_button.setCheckable(True)
        self.note_button.setAccessibleName("Note")
        self.note_button.setToolTip("Note: click the canvas to add a label (N)")
        self.note_button.setStyleSheet(self.snap.styleSheet())
        self.note_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.note_button.clicked.connect(self.click_note)
        self.note_button.toggled.connect(self.sync_tools)
        self.z_held = False
        self.typing_z = False
        self.stroke: QLineF | None = None
        self.hits: dict[Link, tuple[int, QPointF]] = {}
        # The search that the window gives the view, for a wire let go on the background.
        self.search: NodeSearch | None = None
        self.chips = QPushButton("Chips")
        self.chips.setCheckable(True)
        self.chips.setChecked(True)
        self.chips.toggled.connect(self.refresh_chip_shelf)
        # The rows of the chip configurations. refresh_chip_shelf() replaces the frame.
        self.shelf = QFrame()
        self.saver = QToolButton()
        self.saver.setText("Save Chip")
        self.saver.clicked.connect(self.save_chosen_chip)
        self.shelf_header = QWidget()
        header = QHBoxLayout(self.shelf_header)
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(self.chips, 1)
        header.addWidget(self.saver)
        panel = QFrame()
        panel.setObjectName("chipPanel")
        panel.setStyleSheet(SHELF)
        self.chip_column = QVBoxLayout(panel)
        self.chip_column.setSpacing(4)
        self.chip_column.setContentsMargins(6, 6, 6, 6)
        self.chip_column.addWidget(self.shelf_header)
        self.chip_column.addWidget(self.shelf)
        self.pill = ChipPill()
        self.pill.leave.connect(lambda: self.canvas.enter(None))
        self.pill.renamed.connect(self.rename_current_chip)
        self.creator = QToolButton()
        self.creator.setText("Create Chip")
        self.creator.clicked.connect(lambda: self.canvas.chip())  # noqa: PLW0108 - Displaying another scene replaces the canvas.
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
        tools.addWidget(self.note_button)
        tools.addWidget(self.tie_button)
        tools.addWidget(self.snap)
        corner.addLayout(tools, 0, 0, bottom | Qt.AlignmentFlag.AlignRight)
        self.display(scene)

    def display(self, scene: Scene):
        """Shows a scene, and follows its messages, its selection, and its level."""
        self.cancel_stroke()
        self.setScene(scene)
        # The scene that the view shows.
        self.canvas = scene
        scene.snap = self.snap.isChecked()
        scene.failed.connect(self.message.post)
        scene.selectionChanged.connect(self.offer)
        scene.entered.connect(self.arrive)
        scene.released.connect(self.seek)
        # The level that the view showed last.
        self.level = scene.level
        self.refresh_chip_shelf(self.chips.isChecked())
        self.arrive()

    def seek(self, port: Port, place: QPointF):
        """Opens the search for a node that takes a wire."""
        if self.search is not None:
            self.search.open((port, place))

    def reveal(self, element: Element):
        """Shows a node or a chip: enters the chip that holds it, selects it, and centers it."""
        scene = self.canvas
        if scene.chips.get(element) is not scene.level:
            scene.enter(scene.chips.get(element))
        scene.clearSelection()
        scene.node_items[element].setSelected(True)
        self.centerOn(scene.node_items[element])

    def refresh_chip_shelf(self, on: bool):  # noqa: FBT001 - Qt emits the toggle state by position.
        """Opens or closes the list of the chip configurations, and renews its rows."""
        self.chips.setIcon(icon("chevron-down" if on else "chevron-right"))
        shelf = QFrame()
        shelf.setObjectName("chipRows")
        rows = QVBoxLayout(shelf)
        rows.setContentsMargins(0, 4, 0, 0)
        rows.setSpacing(2)
        scene = self.canvas
        for name in sorted(configurations(), key=lambda key: scene.chip_title(key).casefold()):
            title = scene.chip_title(name)
            add = QToolButton()
            add.setText(title)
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
                lambda _, name=name: self.canvas.insert_chip(
                    name, self.mapToScene(self.viewport_widget.rect().center())
                )
            )
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(add)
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
        self.chip_column.replaceWidget(self.shelf, shelf)
        self.shelf.hide()
        self.shelf.deleteLater()
        self.shelf = shelf
        shelf.setVisible(on)
        self.shelf_header.setMinimumWidth(max(170, shelf.sizeHint().width()))

    def rename_current_chip(self, title: str):
        scene, level = self.canvas, self.canvas.level
        if level is not None and title != scene.title(level):
            scene.rename(level, title)
        self.arrive()

    def rename_chip(self, name: str):
        scene = self.canvas
        current = scene.chip_title(name)
        title, ok = QInputDialog.getText(self, "Rename Chip", "Name:", text=current)
        title = title.strip()
        if not ok or not title or title == current:
            return
        if any(scene.chip_title(key).casefold() == title.casefold() for key in configurations() if key != name):
            scene.failed.emit(f"A chip named {title} already exists.")
            return
        scene.style_chip(name, title=title)
        self.refresh_chip_shelf(on=True)
        self.arrive()

    def color_chip(self, name: str):
        scene = self.canvas
        start = scene.chip_styles.get(name, {}).get("color", "#d0d0d0")
        color = QColorDialog.getColor(QColor(start), self, "Chip Color")
        if color.isValid():
            scene.style_chip(name, color=color.name())
            self.refresh_chip_shelf(on=True)
            self.arrive()

    def discard(self, name: str):
        """Deletes the configuration of a name, once the user agrees."""
        title = self.canvas.chip_title(name)
        answer = QMessageBox.question(self, "Delete Chip", f"Delete the chip {title} for good?")
        if answer == QMessageBox.StandardButton.Yes:
            self.canvas.delete_chip(name)
            self.refresh_chip_shelf(on=True)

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
        scene, level = self.canvas, self.canvas.level
        self.cancel_stroke()
        around = [*scene.path(level)[::-1], level] if level else []
        color = scene.appearance(level).get("color") if level else None
        self.pill.display(
            list(map(scene.title, around)),
            QColor(color) if color else self.palette().window().color().darker(110),
        )
        if level is not self.level:
            left = [self.level, *scene.path(self.level)] if self.level else []
            left = [chip for chip in left if scene.chips.get(chip) is level]
            frame = QRectF()
            for element, item in scene.node_items.items():
                if item.isVisible() and element in (left or [element]):
                    frame |= item.sceneBoundingRect()
            self.centerOn(frame.center())
        self.level = level
        self.offer()

    def save_chosen_chip(self):
        """Saves the selected chip, or else the open chip."""
        chip = self.canvas.chosen()
        if chip is not None:
            self.save_chip(chip)

    def save_chip(self, chip: Chip):
        """Saves the open chip in place or asks for a name for a chip configuration."""
        scene = self.canvas
        self.pill.finish()
        scene.setFocusItem(None)
        if chip is scene.level and chip.name:
            scene.save_chip(chip, chip.name)
            return
        name, named = QInputDialog.getText(self, "Save Chip", "Name:", text=scene.title(chip))
        name = name.strip()
        if not named or not name:
            return
        files = configurations()
        key = next((key for key in files if scene.chip_title(key).casefold() == name.casefold()), None)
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
        scene.save_chip(chip, key, name)
        self.refresh_chip_shelf(self.chips.isChecked())
        self.arrive()

    def click_tie(self, checked: bool):  # noqa: FBT001 - Qt emits the toggle state by position.
        self.tie_clicked = checked
        self.note_button.setChecked(False)
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.sync_tools()

    def click_note(self):
        self.tie_clicked = False
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.sync_tools()

    def allow_touchpad_drag(self, active: bool):  # noqa: FBT001 - Qt emits the toggle state by position.
        if set_max_touchpad_sensitivity is not None and not set_max_touchpad_sensitivity(active):
            error = ctypes.WinError(ctypes.get_last_error())
            log.warning("Windows could not update touchpad input for zip ties: %s", error)

    def tie_key(self, event: QKeyEvent) -> bool:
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
            self.sync_tools()
            return consumed
        if event.modifiers() != Qt.KeyboardModifier.NoModifier:
            return False
        focus = self.canvas.focusItem()
        root = focus.widget() if isinstance(focus, QGraphicsProxyWidget) else None
        field = root.focusWidget() if root is not None else None
        self.z_held = True
        spot = self.viewport_widget.mapFromGlobal(QCursor.pos())
        over_canvas = self.viewport_widget.rect().contains(spot) and self.itemAt(spot) is not focus
        # A note has the focus while the user edits its text.
        self.typing_z = self.hasFocus() and (
            isinstance(focus, Note)
            or (isinstance(field, QLineEdit | QPlainTextEdit) and not field.isReadOnly() and not over_canvas)
        )
        self.sync_tools()
        return not self.typing_z

    def sync_tools(self):
        """Checks the zip tie button while its tool works. Shows the cursor of the armed tool."""
        active = self.tie_clicked or (self.z_held and not self.typing_z) or self.stroke is not None
        self.tie_button.setChecked(active)
        if active:
            self.viewport_widget.setCursor(Qt.CursorShape.CrossCursor)
        elif self.note_button.isChecked():
            self.viewport_widget.setCursor(Qt.CursorShape.IBeamCursor)
        else:
            self.viewport_widget.unsetCursor()

    def cancel_stroke(self):
        self.stroke = None
        self.hits.clear()
        self.z_held = self.typing_z = False
        self.tie_clicked = False
        self.note_button.setChecked(False)
        self.sync_tools()
        self.viewport_widget.update()

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        """Adds a note at the pointer on N, once the scene left the key alone.

        With the pointer away from the canvas, N checks the note button instead.
        """
        if event is None:
            return
        armed = self.tie_button.isChecked() or self.note_button.isChecked()
        if event.key() == Qt.Key.Key_Escape and armed:
            self.cancel_stroke()
            return
        super().keyPressEvent(event)
        if event.isAccepted() or event.isAutoRepeat() or event.keyCombination() != ADD_NOTE[0]:
            return
        event.accept()
        self.setFocus()
        spot = self.viewport_widget.mapFromGlobal(QCursor.pos())
        if self.childAt(self.viewport_widget.mapTo(self, spot)) is self.viewport_widget:
            self.canvas.note(self.mapToScene(spot))
        else:
            self.note_button.setChecked(True)

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
        spot = event.position().toPoint()
        tie_held = self.z_held and not (self.typing_z and isinstance(self.itemAt(spot), QGraphicsProxyWidget))
        if event.button() == Qt.MouseButton.LeftButton and (self.tie_clicked or tie_held):
            point = self.mapToScene(spot)
            self.stroke = QLineF(point, point)
            self.typing_z = False
            self.canvas.setFocusItem(None)
            self.sync_tools()
            self.viewport_widget.update()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.note_button.isChecked():
            self.note_button.setChecked(False)
            self.canvas.note(self.mapToScene(spot))
            return
        held = event.modifiers() & Qt.KeyboardModifier.ControlModifier
        modes = QGraphicsView.DragMode
        if self.wheel_target_at(spot):
            self.setDragMode(modes.NoDrag)
        else:
            self.setDragMode(modes.RubberBandDrag if held else modes.ScrollHandDrag)
        super().mousePressEvent(event)

    def aim(self, event: QMouseEvent):
        stroke = self.stroke
        if stroke is None:
            return
        stroke.setP2(self.mapToScene(event.position().toPoint()))
        self.hits = {
            link: hit for link, wire in self.canvas.wires.items() if (hit := wire.crossing(stroke)) is not None
        }
        self.viewport_widget.update()

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
        if self.stroke is None:
            super().mouseMoveEvent(event)
        else:
            self.aim(event)

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
        if self.stroke is not None and event.button() == Qt.MouseButton.LeftButton:
            self.aim(event)
            self.canvas.tie_wires(self.hits)
            self.stroke = None
            self.hits.clear()
            self.tie_clicked = False
            self.sync_tools()
            self.viewport_widget.update()
        else:
            super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent | None) -> None:
        if event is None:
            return
        # The area to paint, in the viewport, for the panels of the nodes.
        self.exposed = QRegion(event.region())
        super().paintEvent(event)

    def drawForeground(self, painter: QPainter | None, rect: QRectF) -> None:
        super().drawForeground(painter, rect)
        if painter is None or self.stroke is None:
            return
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#2379ae"), 3))
        for link in self.hits.keys() & self.canvas.wires.keys():
            painter.drawPath(self.canvas.wires[link].path())
        painter.setPen(QPen(QColor("#384756"), 0, Qt.PenStyle.DashLine))
        painter.drawLine(self.stroke)

    def wheel_target_at(self, spot: QPoint) -> tuple[QWidget, QPointF] | None:
        """Finds the widget of a panel under a point of the viewport that takes the wheel, and
        the point in that widget.
        """
        item = self.itemAt(spot)
        if not isinstance(item, QGraphicsProxyWidget) or (root := item.widget()) is None:
            return None
        local = item.mapFromScene(self.mapToScene(spot))
        under = root.childAt(local.toPoint()) or root
        child = under
        while under:
            if under.property("canvasInput"):
                return under, under.mapFrom(root, local)
            if isinstance(under, QAbstractScrollArea):
                bars = (under.horizontalScrollBar(), under.verticalScrollBar())
                target = child if child in bars else under.viewport()
                return None if target is None else (target, target.mapFrom(root, local))
            under = under.parentWidget()
        return None

    def wheelEvent(self, event: QWheelEvent | None) -> None:
        if event is None:
            return
        aimed = self.wheel_target_at(event.position().toPoint())
        if aimed is not None:
            target, position = aimed
            wheel = QWheelEvent(
                position,
                event.globalPosition(),
                event.pixelDelta(),
                event.angleDelta(),
                event.buttons(),
                event.modifiers(),
                event.phase(),
                event.inverted(),
                device=event.pointingDevice(),
            )
            QApplication.sendEvent(target, wheel)
            event.accept()
        else:
            zoom = self.transform().m11()
            factor = 1.15 ** (event.angleDelta().y() / 120)
            factor = min(max(factor, ZOOM[0] / zoom), ZOOM[1] / zoom)
            self.scale(factor, factor)
