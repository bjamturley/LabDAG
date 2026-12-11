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
    QMargins,
    QModelIndex,
    QPoint,
    QPointF,
    QRectF,
    QSize,
    QSizeF,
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

from labdag.node import Wire
from labdag.ui.canvas_style import WHEEL_NOTCH, ZOOM_STEP, choose_ink
from labdag.ui.chips import Chip, Element, list_configurations
from labdag.ui.editors import BUTTON, FAILED, ICONS, load_icon, make_icon_button
from labdag.ui.items import HEADER_DARKNESS, NODE_COLOR, Note, Port
from labdag.ui.scene import Scene, find_partner_port
from labdag.ui.wires import TIE_COLOR, TIE_EDGE_COLOR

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
# The height of the chip pill, in pixels.
PILL_HEIGHT = 28
# The space between the edge of the chip pill and its breadcrumb: the padding and the border, in pixels.
PILL_INSET = QMargins(12, 1, 12, 1)
# The narrowest width of the chip pill, and the width that the pill adds to its breadcrumb, in pixels.
PILL_WIDTH = 72
PILL_ROOM = 32
# The narrowest width of the chip pill while the user edits the title, in pixels.
PILL_EDIT_WIDTH = 150
# The points that the name of a search result adds to the font size.
RESULT_NAME_GROWTH = 3
# The padding around the name and the path of a search result, in pixels.
RESULT_PADDING = QMargins(12, 7, 12, 7)
# The gap between the name and the path of a search result, in pixels.
RESULT_GAP = 2
# The opacity of the path of an unselected search result.
RESULT_PATH_OPACITY = 0.72
# The widest that the node search grows, in pixels.
SEARCH_WIDTH = 480
# The space around the search field and the results, and between them, in pixels.
SEARCH_MARGINS = QMargins(8, 5, 8, 5)
SEARCH_SPACING = 2
# The most results that the search shows before it scrolls.
SEARCH_ROWS = 6
# The space between the search results and the bottom of the view, in pixels.
SEARCH_CLEARANCE = 12
# The side of the icons that the view draws for its tool buttons, in pixels.
TOOL_ICON = 16
# The color and the width of the lines in the tool icons.
TOOL_INK = "#404040"
TOOL_STROKE = 1.5
# The offsets of the lines in the grid icon, in pixels.
GRID_ICON_LINES = (2, 8, 14)
# The strap in the zip tie icon and its corner radius, in pixels.
STRAP = QRectF(6, 2, 4, 12)
STRAP_RADIUS = 1
# The left end of the lines in the note icon, and the height and the right end of each line, in pixels.
NOTE_ICON_LEFT = 3
NOTE_ICON_LINES = ((4, 13), (8, 13), (12, 9))
# The space inside the chip panel and between its parts, in pixels.
SHELF_MARGINS = QMargins(6, 6, 6, 6)
SHELF_SPACING = 4
# The space above the chip rows, in pixels.
SHELF_TOP = 4
# The space between the chip rows, and between the buttons of a row, in pixels.
CHIP_ROW_SPACING = 2
# The space after the name in a chip row, in pixels.
CHIP_NAME_GAP = 8
# The size of the buttons in a chip row, and of their icons, in pixels.
CHIP_BUTTON = QSize(28, 28)
CHIP_ICON = QSize(18, 18)
# The narrowest width of the header of the chip panel, in pixels.
SHELF_WIDTH = 170
# The color swatch of a chip row: its icon size, its dot, and the width of the outline, in pixels.
SWATCH = QSize(14, 14)
SWATCH_DOT = QRectF(1, 3, 8, 8)
SWATCH_OUTLINE = 0.75
# The number of the second chip that takes a name, as in "Name (2)".
FIRST_DUPLICATE = 2
# The color and the width of the wires that a zip tie stroke crosses.
CROSSED_WIRE = "#2379ae"
CROSSED_WIRE_WIDTH = 3
# The style sheet of the chip panel.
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
        # The time and the text of each message. The latest message comes last.
        self.history: list[tuple[str, str]] = []
        earlier = make_icon_button("clock", "Earlier messages", should_auto_raise=True)
        earlier.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        earlier.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        self.earlier = QMenu(earlier)
        self.earlier.aboutToShow.connect(self.list_history)
        earlier.setMenu(self.earlier)
        dismiss = make_icon_button("close", "Dismiss message", should_auto_raise=True)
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
        self.setFixedHeight(PILL_HEIGHT)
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
        ink = choose_ink(color)
        self.setStyleSheet(
            f"QLineEdit, QLabel {{ font-weight: bold; color: {ink}; background: {color.name()}; }}"
            "QLineEdit { border: 1px solid transparent; border-radius: 14px; padding: 0 12px; }"
            f"QLineEdit:!read-only {{ border-color: {ink}; }}"
        )
        url = QUrl.fromLocalFile(str(ICONS / "chevron-right.svg")).toString()
        arrow = f' <img src="{escape(url)}" width="12" height="12" style="vertical-align: middle"> '
        trail = arrow.join(map(escape, path))
        self.breadcrumb.setText(f'<span style="white-space: pre">{trail}</span>')
        self.setFixedWidth(max(PILL_WIDTH, self.breadcrumb.sizeHint().width() + PILL_ROOM))
        self.breadcrumb.setGeometry(self.rect().marginsRemoved(PILL_INSET))
        self.show_breadcrumb()
        self.setVisible(bool(path))

    def show_breadcrumb(self):
        self.breadcrumb.setVisible(self.isReadOnly() and len(self.path) > 1 and not self.hasSelectedText())

    def mouseReleaseEvent(self, event: QMouseEvent | None):
        if event is None:
            return
        if self.isReadOnly() and event.button() == Qt.MouseButton.LeftButton:
            if self.rect().contains(event.position().toPoint()):
                self.click_timer.start(QApplication.doubleClickInterval())
        else:
            super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent | None):
        if event is None:
            return
        if self.isReadOnly() and event.button() == Qt.MouseButton.LeftButton:
            self.click_timer.stop()
            self.setReadOnly(False)
            self.breadcrumb.hide()
            self.setCursor(Qt.CursorShape.IBeamCursor)
            self.setFixedWidth(max(PILL_EDIT_WIDTH, self.width()))
            self.setText(self.path[-1])
            self.setFocus()
            self.selectAll()
        else:
            super().mouseDoubleClickEvent(event)

    def finish(self):
        if not self.isReadOnly():
            self.renamed.emit(self.text().strip())

    def focusOutEvent(self, event: QFocusEvent | None):
        if event is None:
            return
        if event.reason() != Qt.FocusReason.PopupFocusReason:
            self.finish()
        super().focusOutEvent(event)

    def keyPressEvent(self, event: QKeyEvent | None):
        if event is None:
            return
        if event.key() == Qt.Key.Key_Escape and not self.isReadOnly():
            self.renamed.emit(self.path[-1])
        elif self.isReadOnly() and event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Return):
            self.leave.emit()
        else:
            super().keyPressEvent(event)


class NodeResult(QStyledItemDelegate):
    """Draws the name of a node above its menu path."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.name_font = QFont(parent.font())
        self.name_font.setPointSizeF(QFontInfo(self.name_font).pointSizeF() + RESULT_NAME_GROWTH)
        self.name_font.setBold(True)
        self.name_metrics = QFontMetrics(self.name_font, parent)

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        if not index.data(Qt.ItemDataRole.AccessibleDescriptionRole):
            return super().sizeHint(option, index)
        padding = RESULT_PADDING.top() + RESULT_PADDING.bottom()
        return QSize(0, padding + self.name_metrics.height() + RESULT_GAP + option.fontMetrics.height())

    def paint(self, painter: QPainter | None, option: QStyleOptionViewItem, index: QModelIndex):
        path = index.data(Qt.ItemDataRole.AccessibleDescriptionRole)
        if not path or painter is None:
            super().paint(painter, option, index)
            return
        item_option = QStyleOptionViewItem(option)
        self.initStyleOption(item_option, index)
        name = item_option.text
        item_option.text = ""
        widget_style = item_option.widget.style() if item_option.widget is not None else None
        if widget_style is None:
            return
        widget_style.drawControl(QStyle.ControlElement.CE_ItemViewItem, item_option, painter, item_option.widget)

        is_selected = bool(item_option.state & QStyle.StateFlag.State_Selected)
        ink = item_option.palette.highlightedText() if is_selected else item_option.palette.text()
        rect = item_option.rect.marginsRemoved(RESULT_PADDING)
        painter.save()
        painter.setPen(ink.color())
        painter.setFont(self.name_font)
        elide = Qt.TextElideMode.ElideRight
        painter.drawText(
            rect.left(),
            rect.top() + self.name_metrics.ascent(),
            self.name_metrics.elidedText(name, elide, rect.width()),
        )
        painter.setFont(item_option.font)
        if not is_selected:
            painter.setOpacity(RESULT_PATH_OPACITY)
        painter.drawText(
            rect.left(),
            rect.top() + self.name_metrics.height() + RESULT_GAP + item_option.fontMetrics.ascent(),
            item_option.fontMetrics.elidedText(path, elide, rect.width()),
        )
        painter.restore()


class NodeSearch(QWidget):
    """Finds a node to add, or a node on the canvas to show.

    For a wire that the user lets go on the background, the search lists the nodes that take
    the wire, adds the chosen one at that place, and wires it.
    """

    def __init__(self, view: View, menus: Iterable[QWidget]):
        flags = Qt.WindowType
        super().__init__(view, flags.Popup | flags.FramelessWindowHint | flags.NoDropShadowWindowHint)
        self.view = view
        # The name, the menu path, and the action of each enabled action, in menu order.
        self.menu_actions: list[tuple[str, str, QAction]] = []
        # Each frame holds the path of a menu and the actions of that menu that remain to visit.
        frames: list[tuple[tuple[str, ...], Iterator[QAction]]] = [
            ((), iter(menu.actions())) for menu in reversed(list(menus))
        ]
        while frames:
            path, actions = frames[-1]
            action = next(actions, None)
            if action is None:
                frames.pop()
            elif submenu := action.menu():
                frames.append(((*path, action.text()), iter(submenu.actions())))
            elif action.isEnabled():
                self.menu_actions.append((action.text(), " / ".join(path), action))
        # The port and the place of the wire that the search serves, if any.
        self.loose_wire: tuple[Port, QPointF] | None = None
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
        self.query.addAction(load_icon("find"), QLineEdit.ActionPosition.LeadingPosition)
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
        self.column.setContentsMargins(SEARCH_MARGINS)
        self.column.setSpacing(SEARCH_SPACING)
        self.column.addWidget(self.query)
        self.column.addWidget(self.results)
        self.query.textChanged.connect(self.match)
        self.query.returnPressed.connect(lambda: self.choose(self.results.currentItem()))
        self.results.itemClicked.connect(self.choose)

    def open(self, loose_wire: tuple[Port, QPointF] | None = None):
        """Opens the search. For the port and the place of a wire that the user let go, the search
        lists the nodes that take the wire.
        """
        viewport = self.view.viewport_widget
        self.loose_wire = loose_wire
        self.query.clear()
        self.panel.setFixedWidth(min(SEARCH_WIDTH, viewport.width()))
        self.match("")
        self.move(viewport.mapToGlobal(viewport.rect().center()) - self.rect().center())
        self.show()
        self.query.setFocus()

    def list_candidates(self, query: str) -> Iterator[tuple[str, str, Callable[[], object]]]:
        """Lists the name, the path, and the action of each menu action and canvas node that matches a query."""
        scene = self.view.canvas
        if self.loose_wire:
            port, place = self.loose_wire
            for name, path, action in self.menu_actions:
                cls = action.data()
                if query in name.casefold() and find_partner_port(cls, port, scene.resolve_handle_type(port)):
                    yield name, path, partial(scene.add, cls, place, port=port)
            return
        for name, path, action in self.menu_actions:
            if (
                query in name.casefold()
                or query in path.casefold()
                or query == getattr(action.data(), "ABBREVIATION", "").casefold()
            ):
                yield name, path, action.trigger
        for element in scene.styles:
            if query in scene.read_title(element).casefold():
                yield scene.read_title(element), "On the canvas", partial(self.view.reveal, element)

    def match(self, text: str):
        self.results.clear()
        query = text.strip().casefold()
        is_listed = bool(query or self.loose_wire)
        if is_listed:
            matches = sorted(
                self.list_candidates(query),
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
            space = self.view.viewport_widget.height() // 2 - self.query.height() // 2 - SEARCH_CLEARANCE
            shown = min(SEARCH_ROWS, self.results.count())
            self.results.setFixedHeight(min(row_height * shown, max(row_height, space)))
        self.results.setVisible(is_listed)
        self.column.activate()
        self.popup.activate()

    def keyPressEvent(self, event: QKeyEvent | None):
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

    def hideEvent(self, event: QHideEvent | None):
        """Releases the canvas that the results and the wire refer to."""
        super().hideEvent(event)
        self.results.clear()
        self.loose_wire = None


class View(QGraphicsView):
    """A window onto a scene. A drag on the background pans. The wheel zooms.

    While Ctrl is down, a click adds a node to the selection, and a drag on the background
    selects the nodes in a box.

    Over a list or a table, the wheel scrolls it.

    The top left corner holds the Chips button, which opens and closes the list of the chip
    configurations below it. A click on a name adds a chip from that configuration at the
    center of the view. The icons beside each name rename, recolor, or delete the chip. Save Chip
    follows the Chips button while the selection holds one chip or the canvas shows the inside
    of a chip.

    While the canvas shows the inside of a chip, the top center holds a pill with the title of
    the chip, after the titles of the chips around it. A click on the pill returns to the top
    level, as Escape does. A double-click edits the current chip's title.
    Create Chip comes below while the selection holds two items or more
    that wires join into one group.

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
        grid_icon = QPixmap(TOOL_ICON, TOOL_ICON)
        grid_icon.fill(Qt.GlobalColor.transparent)
        painter = QPainter(grid_icon)
        painter.setPen(QColor(TOOL_INK))
        painter.drawLines(
            [QLineF(*line) for at in GRID_ICON_LINES for line in ((at, 0, at, TOOL_ICON), (0, at, TOOL_ICON, at))]
        )
        painter.end()
        self.snap_button = QToolButton()
        self.snap_button.setIcon(QIcon(grid_icon))
        self.snap_button.setCheckable(True)
        self.snap_button.setToolTip("Snap to grid")
        self.snap_button.setChecked(scene.should_snap)
        self.snap_button.setStyleSheet(BUTTON + "QToolButton:checked { background: #9db8d8; }")
        self.snap_button.toggled.connect(lambda is_on: setattr(self.canvas, "should_snap", is_on))
        tie_icon = QPixmap(TOOL_ICON, TOOL_ICON)
        tie_icon.fill(Qt.GlobalColor.transparent)
        painter = QPainter(tie_icon)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(TOOL_INK), TOOL_STROKE))
        painter.setBrush(QColor(TIE_COLOR))
        painter.drawRoundedRect(STRAP, STRAP_RADIUS, STRAP_RADIUS)
        painter.end()
        self.tie_button = QToolButton()
        self.tie_button.setIcon(QIcon(tie_icon))
        self.tie_button.setCheckable(True)
        self.tie_button.setAccessibleName("Zip tie")
        self.tie_button.setToolTip("Zip tie: drag across two or more wires (hold Z)")
        self.tie_button.setStyleSheet(self.snap_button.styleSheet())
        self.tie_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tie_button.clicked.connect(self.click_tie)
        self.tie_button.toggled.connect(self.allow_touchpad_drag)
        self.is_tie_clicked = False
        note_icon = QPixmap(TOOL_ICON, TOOL_ICON)
        note_icon.fill(Qt.GlobalColor.transparent)
        painter = QPainter(note_icon)
        painter.setPen(QPen(QColor(TOOL_INK), TOOL_STROKE))
        painter.drawLines([QLineF(NOTE_ICON_LEFT, y, right, y) for y, right in NOTE_ICON_LINES])
        painter.end()
        self.note_button = QToolButton()
        self.note_button.setIcon(QIcon(note_icon))
        self.note_button.setCheckable(True)
        self.note_button.setAccessibleName("Note")
        self.note_button.setToolTip("Note: click the canvas to add a label (N)")
        self.note_button.setStyleSheet(self.snap_button.styleSheet())
        self.note_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.note_button.clicked.connect(self.click_note)
        self.note_button.toggled.connect(self.sync_tools)
        self.is_z_held = False
        self.is_typing_z = False
        self.stroke: QLineF | None = None
        self.hits: dict[Wire, tuple[int, QPointF]] = {}
        # The search that the window gives the view, for a wire let go on the background.
        self.search: NodeSearch | None = None
        self.chips_button = QPushButton("Chips")
        self.chips_button.setCheckable(True)
        self.chips_button.setChecked(True)
        self.chips_button.toggled.connect(self.refresh_chip_shelf)
        # The rows of the chip configurations. refresh_chip_shelf() replaces the frame.
        self.shelf = QFrame()
        self.save_button = QToolButton()
        self.save_button.setText("Save Chip")
        self.save_button.clicked.connect(self.save_chosen_chip)
        self.shelf_header = QWidget()
        header = QHBoxLayout(self.shelf_header)
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(self.chips_button, 1)
        header.addWidget(self.save_button)
        panel = QFrame()
        panel.setObjectName("chipPanel")
        panel.setStyleSheet(SHELF)
        self.chip_column = QVBoxLayout(panel)
        self.chip_column.setSpacing(SHELF_SPACING)
        self.chip_column.setContentsMargins(SHELF_MARGINS)
        self.chip_column.addWidget(self.shelf_header)
        self.chip_column.addWidget(self.shelf)
        self.pill = ChipPill()
        self.pill.leave.connect(lambda: self.canvas.enter(None))
        self.pill.renamed.connect(self.rename_current_chip)
        self.create_button = QToolButton()
        self.create_button.setText("Create Chip")
        self.create_button.clicked.connect(lambda: self.canvas.chip_selection())  # noqa: PLW0108 - Displaying another scene replaces the canvas.
        self.create_button.setStyleSheet(BUTTON)
        middle = QVBoxLayout()
        middle.addWidget(self.pill, 0, Qt.AlignmentFlag.AlignHCenter)
        middle.addWidget(self.create_button, 0, Qt.AlignmentFlag.AlignHCenter)
        top, bottom = Qt.AlignmentFlag.AlignTop, Qt.AlignmentFlag.AlignBottom
        corner = QGridLayout(self)
        corner.addWidget(panel, 0, 0, top | Qt.AlignmentFlag.AlignLeft)
        corner.addLayout(middle, 0, 0, top | Qt.AlignmentFlag.AlignHCenter)
        corner.addWidget(self.message, 0, 0, top | Qt.AlignmentFlag.AlignRight)
        tools = QVBoxLayout()
        tools.addWidget(self.note_button)
        tools.addWidget(self.tie_button)
        tools.addWidget(self.snap_button)
        corner.addLayout(tools, 0, 0, bottom | Qt.AlignmentFlag.AlignRight)
        self.display(scene)

    def display(self, scene: Scene):
        """Shows a scene, and follows its messages, its selection, and its level."""
        self.cancel_stroke()
        self.setScene(scene)
        # The scene that the view shows.
        self.canvas = scene
        scene.should_snap = self.snap_button.isChecked()
        scene.failed.connect(self.message.post)
        scene.selectionChanged.connect(self.show_chip_buttons)
        scene.entered.connect(self.show_level)
        scene.released.connect(self.open_wire_search)
        # The level that the view showed last.
        self.last_level = scene.level
        self.refresh_chip_shelf(self.chips_button.isChecked())
        self.show_level()

    def open_wire_search(self, port: Port, place: QPointF):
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

    def refresh_chip_shelf(self, is_open: bool):  # noqa: FBT001 - Qt emits the toggle state by position.
        """Opens or closes the list of the chip configurations, and renews its rows."""
        self.chips_button.setIcon(load_icon("chevron-down" if is_open else "chevron-right"))
        shelf = QFrame()
        shelf.setObjectName("chipRows")
        rows = QVBoxLayout(shelf)
        rows.setContentsMargins(0, SHELF_TOP, 0, 0)
        rows.setSpacing(CHIP_ROW_SPACING)
        scene = self.canvas
        # The swatches render at the pixel ratio of the screen that shows the view.
        ratio = self.devicePixelRatioF()
        for name in sorted(list_configurations(), key=lambda key: scene.read_chip_title(key).casefold()):
            title = scene.read_chip_title(name)
            add_button = QToolButton()
            add_button.setText(title)
            color = scene.chip_styles.get(name, {}).get("color")
            swatch = QPixmap((QSizeF(SWATCH) * ratio).toSize())
            swatch.setDevicePixelRatio(ratio)
            swatch.fill(Qt.GlobalColor.transparent)
            painter = QPainter(swatch)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(add_button.palette().mid().color(), SWATCH_OUTLINE))
            painter.setBrush(QColor(color) if color else add_button.palette().window().color().darker(HEADER_DARKNESS))
            painter.drawEllipse(SWATCH_DOT)
            painter.end()
            add_button.setIcon(QIcon(swatch))
            add_button.setIconSize(SWATCH)
            add_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            add_button.clicked.connect(
                lambda _, name=name: self.canvas.insert_chip(
                    name, self.mapToScene(self.viewport_widget.rect().center())
                )
            )
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(add_button)
            layout.setSpacing(CHIP_ROW_SPACING)
            layout.addSpacing(CHIP_NAME_GAP)
            layout.addStretch()
            for icon_name, label, callback in (
                ("rename", "Rename", self.rename_chip),
                ("color", "Change color of", self.color_chip),
                ("delete", "Delete", self.delete_chip),
            ):
                hint = f"{label} {title}"
                button = make_icon_button(icon_name, hint)
                button.setIconSize(CHIP_ICON)
                button.setFixedSize(CHIP_BUTTON)
                button.clicked.connect(partial(callback, name))
                layout.addWidget(button)
            rows.addWidget(row)
        if not rows.count():
            rows.addWidget(QLabel("No chips"))
        self.chip_column.replaceWidget(self.shelf, shelf)
        self.shelf.hide()
        self.shelf.deleteLater()
        self.shelf = shelf
        shelf.setVisible(is_open)
        self.shelf_header.setMinimumWidth(max(SHELF_WIDTH, shelf.sizeHint().width()))

    def rename_current_chip(self, title: str):
        scene, level = self.canvas, self.canvas.level
        if level is not None and title != scene.read_title(level):
            scene.rename(level, title)
        self.show_level()

    def rename_chip(self, name: str):
        scene = self.canvas
        current = scene.read_chip_title(name)
        title, is_accepted = QInputDialog.getText(self, "Rename Chip", "Name:", text=current)
        title = title.strip()
        if not is_accepted or not title or title == current:
            return
        if any(
            scene.read_chip_title(key).casefold() == title.casefold() for key in list_configurations() if key != name
        ):
            scene.failed.emit(f"A chip named {title} already exists.")
            return
        scene.style_chip(name, title=title)
        self.refresh_chip_shelf(is_open=True)
        self.show_level()

    def color_chip(self, name: str):
        scene = self.canvas
        start = scene.chip_styles.get(name, {}).get("color", NODE_COLOR)
        color = QColorDialog.getColor(QColor(start), self, "Chip Color")
        if color.isValid():
            scene.style_chip(name, color=color.name())
            self.refresh_chip_shelf(is_open=True)
            self.show_level()

    def delete_chip(self, name: str):
        """Deletes the configuration of a name, once the user agrees."""
        title = self.canvas.read_chip_title(name)
        answer = QMessageBox.question(self, "Delete Chip", f"Delete the chip {title} for good?")
        if answer == QMessageBox.StandardButton.Yes:
            self.canvas.delete_chip(name)
            self.refresh_chip_shelf(is_open=True)

    def show_chip_buttons(self):
        """Shows the buttons that fit the selection and the level."""
        scene = self.scene()
        # A scene that Qt destroys reports the loss of its selection, as a plain scene by then.
        if isinstance(scene, Scene):
            self.create_button.setVisible(scene.is_selection_joined())
            self.save_button.setVisible(scene.find_chip_to_save() is not None)

    def show_level(self):
        """Names the chip around the canvas, and centers a new level in the view.

        The view centers on the chip that the user left, or else on what the level holds.
        """
        scene, level = self.canvas, self.canvas.level
        self.cancel_stroke()
        around = [*scene.list_outer_chips(level)[::-1], level] if level else []
        color = scene.resolve_style(level).get("color") if level else None
        self.pill.display(
            list(map(scene.read_title, around)),
            QColor(color) if color else self.palette().window().color().darker(HEADER_DARKNESS),
        )
        if level is not self.last_level:
            left = [self.last_level, *scene.list_outer_chips(self.last_level)] if self.last_level else []
            left = [chip for chip in left if scene.chips.get(chip) is level]
            frame = QRectF()
            for element, item in scene.node_items.items():
                if item.isVisible() and element in (left or [element]):
                    frame |= item.sceneBoundingRect()
            self.centerOn(frame.center())
        self.last_level = level
        self.show_chip_buttons()

    def save_chosen_chip(self):
        """Saves the selected chip, or else the open chip."""
        chip = self.canvas.find_chip_to_save()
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
        name, is_accepted = QInputDialog.getText(self, "Save Chip", "Name:", text=scene.read_title(chip))
        name = name.strip()
        if not is_accepted or not name:
            return
        files = list_configurations()
        key = next((key for key in files if scene.read_chip_title(key).casefold() == name.casefold()), None)
        if key is not None and key != chip.name:
            answer = QMessageBox.question(self, "Save Chip", f"Replace the chip {name}?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        if key is None:
            key = name
            suffix = FIRST_DUPLICATE
            stems = {stem.casefold() for stem in files}
            while key.casefold() in stems:
                key = f"{name} ({suffix})"
                suffix += 1
        scene.save_chip(chip, key, name)
        self.refresh_chip_shelf(self.chips_button.isChecked())
        self.show_level()

    def click_tie(self, is_checked: bool):  # noqa: FBT001 - Qt emits the toggle state by position.
        self.is_tie_clicked = is_checked
        self.note_button.setChecked(False)
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.sync_tools()

    def click_note(self):
        self.is_tie_clicked = False
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.sync_tools()

    def allow_touchpad_drag(self, is_active: bool):  # noqa: FBT001 - Qt emits the toggle state by position.
        if set_max_touchpad_sensitivity is not None and not set_max_touchpad_sensitivity(is_active):
            error = ctypes.WinError(ctypes.get_last_error())
            log.warning("Windows could not update touchpad input for zip ties: %s", error)

    def track_tie_key(self, event: QKeyEvent) -> bool:
        """Tracks a physical Z press through repeats and changes of widget focus.

        Returns True when the zip tie takes the key.
        """
        if self.pill.hasFocus() and not self.pill.isReadOnly():
            return False
        if event.isAutoRepeat():
            return self.is_z_held and not self.is_typing_z
        if event.type() == QEvent.Type.KeyRelease:
            if not self.is_z_held:
                return False
            is_taken = not self.is_typing_z
            self.is_z_held = self.is_typing_z = False
            self.sync_tools()
            return is_taken
        if event.modifiers() != Qt.KeyboardModifier.NoModifier:
            return False
        focus = self.canvas.focusItem()
        root = focus.widget() if isinstance(focus, QGraphicsProxyWidget) else None
        field = root.focusWidget() if root is not None else None
        self.is_z_held = True
        spot = self.viewport_widget.mapFromGlobal(QCursor.pos())
        is_over_canvas = self.viewport_widget.rect().contains(spot) and self.itemAt(spot) is not focus
        # A note has the focus while the user edits its text.
        self.is_typing_z = self.hasFocus() and (
            isinstance(focus, Note)
            or (isinstance(field, QLineEdit | QPlainTextEdit) and not field.isReadOnly() and not is_over_canvas)
        )
        self.sync_tools()
        return not self.is_typing_z

    def sync_tools(self):
        """Checks the zip tie button while its tool works. Shows the cursor of the armed tool."""
        is_active = self.is_tie_clicked or (self.is_z_held and not self.is_typing_z) or self.stroke is not None
        self.tie_button.setChecked(is_active)
        if is_active:
            self.viewport_widget.setCursor(Qt.CursorShape.CrossCursor)
        elif self.note_button.isChecked():
            self.viewport_widget.setCursor(Qt.CursorShape.IBeamCursor)
        else:
            self.viewport_widget.unsetCursor()

    def cancel_stroke(self):
        self.stroke = None
        self.hits.clear()
        self.is_z_held = self.is_typing_z = False
        self.is_tie_clicked = False
        self.note_button.setChecked(False)
        self.sync_tools()
        self.viewport_widget.update()

    def keyPressEvent(self, event: QKeyEvent | None):
        """Adds a note at the pointer on N, once the scene left the key alone.

        With the pointer away from the canvas, N checks the note button instead.
        """
        if event is None:
            return
        is_armed = self.tie_button.isChecked() or self.note_button.isChecked()
        if event.key() == Qt.Key.Key_Escape and is_armed:
            self.cancel_stroke()
            return
        super().keyPressEvent(event)
        if event.isAccepted() or event.isAutoRepeat() or event.keyCombination() != ADD_NOTE[0]:
            return
        event.accept()
        self.setFocus()
        spot = self.viewport_widget.mapFromGlobal(QCursor.pos())
        if self.childAt(self.viewport_widget.mapTo(self, spot)) is self.viewport_widget:
            self.canvas.add_note(self.mapToScene(spot))
        else:
            self.note_button.setChecked(True)

    def mousePressEvent(self, event: QMouseEvent | None):
        if event is None:
            return
        spot = event.position().toPoint()
        is_tie_held = self.is_z_held and not (self.is_typing_z and isinstance(self.itemAt(spot), QGraphicsProxyWidget))
        if event.button() == Qt.MouseButton.LeftButton and (self.is_tie_clicked or is_tie_held):
            point = self.mapToScene(spot)
            self.stroke = QLineF(point, point)
            self.is_typing_z = False
            self.canvas.setFocusItem(None)
            self.sync_tools()
            self.viewport_widget.update()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.note_button.isChecked():
            self.note_button.setChecked(False)
            self.canvas.add_note(self.mapToScene(spot))
            return
        is_ctrl_held = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        modes = QGraphicsView.DragMode
        if self.find_wheel_target(spot):
            self.setDragMode(modes.NoDrag)
        else:
            self.setDragMode(modes.RubberBandDrag if is_ctrl_held else modes.ScrollHandDrag)
        super().mousePressEvent(event)

    def extend_stroke(self, event: QMouseEvent):
        """Moves the end of the zip tie stroke to the pointer, and finds the wires it crosses."""
        stroke = self.stroke
        if stroke is None:
            return
        stroke.setP2(self.mapToScene(event.position().toPoint()))
        self.hits = {}
        for wire, wire_item in self.canvas.wire_items.items():
            hit = wire_item.find_crossing(stroke)
            if hit is not None:
                self.hits[wire] = hit
        self.viewport_widget.update()

    def mouseMoveEvent(self, event: QMouseEvent | None):
        if event is None:
            return
        if self.stroke is None:
            super().mouseMoveEvent(event)
        else:
            self.extend_stroke(event)

    def mouseReleaseEvent(self, event: QMouseEvent | None):
        if event is None:
            return
        if self.stroke is not None and event.button() == Qt.MouseButton.LeftButton:
            self.extend_stroke(event)
            self.canvas.tie_wires(self.hits)
            self.stroke = None
            self.hits.clear()
            self.is_tie_clicked = False
            self.sync_tools()
            self.viewport_widget.update()
        else:
            super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent | None):
        if event is None:
            return
        # The area to paint, in the viewport, for the panels of the nodes.
        self.paint_region = QRegion(event.region())
        super().paintEvent(event)

    def event(self, event: QEvent | None) -> bool:
        """Draws the chip swatches again when the view moves to a screen of another pixel ratio."""
        if event is not None and event.type() == QEvent.Type.DevicePixelRatioChange:
            self.refresh_chip_shelf(self.chips_button.isChecked())
        return super().event(event)

    def drawForeground(self, painter: QPainter | None, rect: QRectF):
        super().drawForeground(painter, rect)
        if painter is None or self.stroke is None:
            return
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(CROSSED_WIRE), CROSSED_WIRE_WIDTH))
        for wire in self.hits.keys() & self.canvas.wire_items.keys():
            painter.drawPath(self.canvas.wire_items[wire].path())
        painter.setPen(QPen(QColor(TIE_EDGE_COLOR), 0, Qt.PenStyle.DashLine))
        painter.drawLine(self.stroke)

    def find_wheel_target(self, spot: QPoint) -> tuple[QWidget, QPointF] | None:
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

    def wheelEvent(self, event: QWheelEvent | None):
        if event is None:
            return
        aimed = self.find_wheel_target(event.position().toPoint())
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
            factor = ZOOM_STEP ** (event.angleDelta().y() / WHEEL_NOTCH)
            factor = min(max(factor, ZOOM[0] / zoom), ZOOM[1] / zoom)
            self.scale(factor, factor)
