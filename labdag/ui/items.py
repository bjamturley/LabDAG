"""The canvas items that show a node or a chip with its ports, and the notes."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Iterator
from functools import partial
from typing import TYPE_CHECKING

from PyQt6.QtCore import (
    QLineF,
    QPoint,
    QPointF,
    QRectF,
    QSize,
    QSizeF,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QColor,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRegion,
    QTextCursor,
)
from PyQt6.QtWidgets import (
    QApplication,
    QColorDialog,
    QFileDialog,
    QFrame,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsProxyWidget,
    QGraphicsSceneContextMenuEvent,
    QGraphicsSceneMouseEvent,
    QGraphicsTextItem,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QStackedWidget,
    QStyle,
    QStyleOptionGraphicsItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import labdag as ld
from labdag.previews import FIGURE, SMALLEST_FIGURE
from labdag.ui.canvas_style import EDITED_NOTE_LAYER, NOTE_LAYER, choose_ink
from labdag.ui.chips import Chip
from labdag.ui.editors import (
    FAILED,
    PortLineEdit,
    Viewer,
    load_icon,
    make_icon_button,
    make_path_editor,
    make_port_editor,
    place_side_by_side,
)
from labdag.ui.wires import WireItem

if TYPE_CHECKING:
    from labdag.ui.scene import Scene

# The radius of the handle of a port, in scene units.
PORT_RADIUS = 7
# The lines of the arrow on the handle of an open output, around the center of the handle.
ARROW = (QLineF(-3.5, 0, 3.5, 0), QLineF(1, -2.5, 3.5, 0), QLineF(1, 2.5, 3.5, 0))
# The shackle and the body of the padlock on the handle of a locked port, around its center.
PADLOCK_SHACKLE = QRectF(-2, -4, 4, 5)
PADLOCK_BODY = QRectF(-3, -1, 6, 4.5)
# The corner radius of the body of the padlock.
PADLOCK_CORNER = 0.7
# The width of the lines of the arrow and the padlock.
GLYPH_WIDTH = 1.5
# Qt measures the angles of an arc in sixteenths of a degree.
ARC_UNITS_PER_DEGREE = 16
# The size of the grip icon of a stack entry, in pixels.
GRIP_ICON = QSize(14, 16)
# The width that the title of a node takes beyond its text, in pixels.
TITLE_PADDING = 24
# The distances from the corner that a resize handle marks to the edges and to the tips of its
# triangle.
CORNER_INSET = 3
CORNER_REACH = 14
# The color of a resize handle.
CORNER_COLOR = "#b0b0b0"
# The space between the sides of a node and its rows, and below its last row, in pixels.
PANEL_SIDE_MARGIN = 16
PANEL_BOTTOM_MARGIN = 10
# The space above and below the title of a node, in pixels.
HEADER_MARGIN = 8
# The space between the buttons at the right of the title, in pixels.
HEADER_BUTTON_SPACING = 2
# The thickness of the line that shows where a dragged entry lands, and its gap above the row
# below it, in pixels.
DROP_LINE_WIDTH = 2
DROP_LINE_GAP = 4
# The color of the point where the wires of a minimized node meet.
STUB_COLOR = "#9e9e9e"
# The corner radius and the line width of the outline of a node.
OUTLINE_RADIUS = 6
OUTLINE_WIDTH = 2
# The factor, in percent, by which the header of an uncolored node or chip darkens the window color.
HEADER_DARKNESS = 110
# The factor, in percent, by which the outline of a selected node darkens the color of the node.
SELECTED_DARKNESS = 130
# The color that the color dialog of an uncolored node or chip starts at.
NODE_COLOR = "#d0d0d0"
# The style of a new note: its text, the color of the text, and its point size.
NOTE = {"text": "", "color": "#404040", "size": 14}
# The smallest and the largest point size of the text of a note.
NOTE_SIZES = (6, 400)
# The decimal places that a scaled note keeps of its point size.
NOTE_SIZE_DECIMALS = 1
# The style sheet of the panel of a node.
PANEL = """
QLineEdit:disabled, QComboBox:disabled { color: palette(text); }
QLineEdit:read-only { background: palette(window); }
QPushButton[choice] { border: 1px solid palette(mid); padding: 2px 8px; background: palette(base); }
QPushButton[choice]:checked { background: palette(highlight); color: palette(highlighted-text); }
QToolButton { border: none; }
QLineEdit[title] { background: transparent; border: none; font-weight: bold; }
"""


def format_title(cls: type) -> str:
    """Returns the `TITLE` of a node class, or else its class name with spaces between words."""
    if label := getattr(cls, "TITLE", None):
        return label
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", cls.__name__)


class Port(QGraphicsEllipseItem):
    """The handle of a port of a node, on the item of the node or on the item of a chip that
    holds the node. A drag from one port to another wires them.

    A right click toggles the lock. A locked handle shows a padlock. An open output shows an arrow.
    During the drag, the handles that cannot connect to this one dim. A wire that the user lets go
    on the background opens the search for a node that takes it. A double click opens the
    inspector.
    """

    def __init__(self, item: NodeItem, node: ld.Node, name: str):
        super().__init__(-PORT_RADIUS, -PORT_RADIUS, 2 * PORT_RADIUS, 2 * PORT_RADIUS, item)
        # The item that holds the handle.
        self.item = item
        self.node, self.name, self.is_output = node, name, name in node.outputs
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)

    @property
    def direction(self) -> int:
        """Horizontal direction away from the node at this port."""
        return 1 if self.is_output != self.item.style.get("flipped", False) else -1

    def paint(self, painter: QPainter | None, option: QStyleOptionGraphicsItem | None, widget: QWidget | None = None):
        super().paint(painter, option, widget)
        if painter is None:
            return
        painter.setPen(QPen(Qt.GlobalColor.white, GLYPH_WIDTH))
        if self.name in self.node.locked:
            painter.drawArc(PADLOCK_SHACKLE, 0, 180 * ARC_UNITS_PER_DEGREE)
            painter.setBrush(Qt.GlobalColor.white)
            painter.drawRoundedRect(PADLOCK_BODY, PADLOCK_CORNER, PADLOCK_CORNER)
        elif self.is_output:
            painter.scale(self.direction, 1)
            painter.drawLines(ARROW)

    def mousePressEvent(self, _event: QGraphicsSceneMouseEvent | None):
        """Starts a wire here. A wired input picks up its latest wire from the far end."""
        scene = self.item.editor
        wire_items = reversed(scene.wire_items.values())
        self.picked_item = next((wire_item for wire_item in wire_items if wire_item.target is self), None)
        if self.picked_item:
            self.picked_item.hide()
        self.origin = self.picked_item.source if self.picked_item else self
        self.wire_item = WireItem(self.origin)
        scene.addItem(self.wire_item)
        scene.highlight(self.origin)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent | None):
        if event is None:
            return
        self.wire_item.draw(event.scenePos())

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent | None):
        if event is None:
            return
        scene = self.item.editor
        scene.removeItem(self.wire_item)
        scene.highlight(None)
        under = scene.items(event.scenePos())
        target = next((item for item in under if isinstance(item, Port)), None)
        if target is None and not self.picked_item and not any(isinstance(item, NodeItem) for item in under):
            scene.released.emit(self, event.scenePos())
        elif target is not self:
            previous = (self.origin.node, self.origin.name, self.node, self.name) if self.picked_item else None
            scene.wire(self.origin, target, replace=previous)
        # The canvas renews the item of a chip whose ports changed, once this event ends.
        QTimer.singleShot(0, scene.sync_canvas)


class Grip(QLabel):
    """The handle of a stack entry.

    A drag calls `hover` with the height of the pointer as it moves, and `drop` with the height
    where it lets go.
    """

    def __init__(self, hover: Callable, drop: Callable):
        super().__init__()
        self.setToolTip("Drag to reorder")
        self.setAccessibleName("Reorder entry")
        self.setPixmap(load_icon("grip").pixmap(GRIP_ICON, self.devicePixelRatioF()))
        self.hover, self.drop = hover, drop
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def find_pointer_height(self, event: QMouseEvent) -> int:
        return self.mapTo(self.window(), event.position().toPoint()).y()

    def mousePressEvent(self, _event: QMouseEvent | None):
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent | None):
        if event is None:
            return
        self.hover(self.find_pointer_height(event))

    def mouseReleaseEvent(self, event: QMouseEvent | None):
        if event is None:
            return
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.drop(self.find_pointer_height(event))


class Title(QLineEdit):
    """The title of a node. It takes text during an edit, which Enter or a click elsewhere ends."""

    # Carries the text when an edit ends.
    renamed = pyqtSignal(str, arguments=["text"])

    def __init__(self, text: str):
        super().__init__(text)
        self.setReadOnly(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setProperty("title", True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setMinimumWidth(self.fontMetrics().horizontalAdvance(text) + TITLE_PADDING)
        self.editingFinished.connect(self.finish)

    def edit(self):
        self.setReadOnly(False)
        self.selectAll()
        proxy = self.window().graphicsProxyWidget()
        if proxy is None:
            return
        proxy.setFocus()
        self.setFocus()

    def finish(self):
        if not self.isReadOnly():
            self.setReadOnly(True)
            self.renamed.emit(self.text())

    def mousePressEvent(self, event: QMouseEvent | None):
        if event is None:
            return
        if self.isReadOnly():
            event.ignore()
        else:
            super().mousePressEvent(event)


class Corner(QGraphicsPathItem):
    """Drag this handle to resize the node's figure or field, or the text of a note."""

    def __init__(self, item: QGraphicsItem, measure: Callable[[], QSize], resize: Callable[[QSize], None]):
        super().__init__(item)
        # Return the size where a drag starts, and take the size that the drag reaches.
        self.measure, self.resize = measure, resize
        mark = QPainterPath()
        mark.addPolygon(
            QPolygonF(
                [
                    QPointF(-CORNER_INSET, -CORNER_REACH),
                    QPointF(-CORNER_INSET, -CORNER_INSET),
                    QPointF(-CORNER_REACH, -CORNER_INSET),
                ]
            )
        )
        self.setPath(mark)
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setBrush(QColor(CORNER_COLOR))
        self.setCursor(Qt.CursorShape.SizeFDiagCursor)

    def mousePressEvent(self, _event: QGraphicsSceneMouseEvent | None):
        self.start_size = self.measure()

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent | None):
        if event is None:
            return
        moved = event.scenePos() - event.buttonDownScenePos(Qt.MouseButton.LeftButton)
        self.resize(self.start_size + QSize(int(moved.x()), int(moved.y())))


class Panel(QGraphicsProxyWidget):
    """Shows the panel of a node on the canvas."""

    def paint(self, painter: QPainter | None, option: QStyleOptionGraphicsItem | None, widget: QWidget | None):
        """Renders the part of the panel inside the area that the view paints again.

        Qt offers the bounds of that whole area, so one figure that changes on another node
        would render every widget of the panel.
        """
        paint_region = getattr(widget.parent(), "paint_region", None) if widget is not None else None
        panel = self.widget()
        if paint_region is None or painter is None or panel is None:
            super().paint(painter, option, widget)
            return
        rect = self.rect()
        to_view = painter.worldTransform()
        area = paint_region.intersected(to_view.mapRect(rect).toAlignedRect())
        rect &= to_view.inverted()[0].mapRect(QRectF(area.boundingRect()))
        rect = rect.toAlignedRect()
        if not rect.isEmpty():
            panel.render(painter, rect.topLeft(), QRegion(rect))


def list_scopes(owner: ld.Node) -> Iterator[tuple[dict[str, ld.In | ld.Out], ld.Entry | None]]:
    """Lists the ports of a node outside its stacks, then those of each stack entry.

    Each scope includes its Entry, or None for fixed ports.
    """
    yield {name: port for name, port in owner.port_specs.items() if not isinstance(port, ld.Stack)}, None
    for stack, declared in owner.port_specs.items():
        if isinstance(declared, ld.Stack):
            for entry in getattr(owner, stack):
                yield declared.ports, entry


class NodeItem(QGraphicsItem):
    """A node or a chip on the canvas.

    Below the title, each input has a row that shows its value: in an editor while the input has
    no wire. An output that passes an input on has its handle on that input's row. Each other
    output has a row of its own. A Trigger input has a button that fires it, and the Trigger
    input that the node places in its header has its handle beside the title. Each stack entry
    has a grip that reorders it and a button that removes it, and each stack ends in a button
    that adds an entry. A line shows where a dragged entry lands. The figure of a node that has
    one comes below the rows, with a corner that resizes it.

    A double click on the header edits the title. The flip button swaps the sides of the inputs
    and outputs. The collapse button hides the body and brings the wires together at one point
    on each side.

    A chip has the rows of the ports it shows: the inputs of every node, then the outputs. Each
    label starts with the title of the node. The button at the left of the header enters the
    chip, as a double click below the header does.

    The item keeps its handles, its rows, and its fields by port: a node and the name of a port
    of the node.
    """

    def __init__(self, node: ld.Node | Chip, scene: Scene, style: dict):
        super().__init__()
        self.node, self.style = node, style
        # The scene that edits the node. The item joins it once it is complete.
        self.editor = scene
        self.is_chip = isinstance(node, Chip)
        self.is_minimized = style.get("minimized", False)
        self.figure = (
            scene.graph.call(node.make_figure) if isinstance(node, ld.Node) and not self.is_minimized else None
        )
        self.has_editable_figure = hasattr(self.figure, "bind_editor")
        # The ports that each node with conditional ports hides.
        self.hidden_ports: dict[ld.Node, frozenset[str]] = {
            owner: scene.graph.expand_hidden_ports(owner)
            for owner in (scene.list_members(node) if isinstance(node, Chip) else [node])
            if type(owner).find_hidden_ports is not ld.Node.find_hidden_ports
        }
        # The ports that a chip shows.
        self.exposed_ports = scene.list_exposed_ports(node) if isinstance(node, Chip) else []
        color = scene.resolve_style(node).get("color")
        self.color = QColor(color) if color else None
        # The widget that shows the value of each port, and the function that shows a value in it.
        self.fields: dict[tuple[ld.Node, str], tuple[QWidget, Callable[[object], None]]] = {}
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
            | QGraphicsItem.GraphicsItemFlag.ItemSendsScenePositionChanges
        )
        self.panel_widget = QFrame()
        self.panel_widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.panel_widget.setStyleSheet(PANEL)
        self.column = QVBoxLayout(self.panel_widget)
        self.column.setContentsMargins(PANEL_SIDE_MARGIN, 0, PANEL_SIDE_MARGIN, PANEL_BOTTOM_MARGIN)
        # The ports of the node itself. The ports on a chip belong to the nodes inside it.
        own: dict[str, ld.In | ld.Out | ld.Stack] = {}
        hidden: Collection[str] = ()
        if isinstance(node, ld.Node):
            own, hidden = node.port_specs, self.hidden_ports.get(node, ())
        # The Trigger input whose handle sits beside the title.
        self.header_trigger = next(
            (
                name
                for name, port in own.items()
                if isinstance(port, ld.In) and port.place == "header" and port.type == ld.Trigger
                if name not in hidden
            ),
            None,
        )
        self.build_header()
        # The row of each port that has a handle.
        self.anchors: dict[tuple[ld.Node, str], QWidget] = {}
        if self.header_trigger and isinstance(node, ld.Node):
            self.anchors[node, self.header_trigger] = self.top
        if self.is_minimized:
            self.column.setContentsMargins(PANEL_SIDE_MARGIN, 0, PANEL_SIDE_MARGIN, 0)
            handles = (
                self.exposed_ports
                if isinstance(node, Chip)
                else (
                    (node, name)
                    for name, port in (node.inputs | node.outputs).items()
                    if (isinstance(port, ld.Out) or not port.beside) and name not in hidden
                )
            )
            self.anchors.update(dict.fromkeys(handles, self.top))
        elif isinstance(node, Chip):
            for is_output in (False, True):
                for owner in dict.fromkeys(owner for owner, _ in self.exposed_ports):
                    for ports, entry in list_scopes(owner):
                        self.add_rows(owner, self.build_rows(owner, ports, entry, is_output=is_output), entry)
                    if not is_output:
                        self.place_bottom_rows(owner)
        else:
            self.build_body(node, own, hidden)
        self.resize_target = self.figure
        if (
            isinstance(node, ld.Node)
            and (field := getattr(node, "resizable_field", None))
            and (node, field) in self.fields
        ):
            self.resize_target = self.fields[node, field][0]
            if "size" in style:
                self.resize_target.setFixedSize(QSize(*style["size"]))
        for line in self.panel_widget.findChildren(PortLineEdit):
            line.rejected.connect(scene.failed)
        self.panel_widget.ensurePolished()
        self.fit_panel()
        self.proxy = Panel(self)
        self.proxy.setWidget(self.panel_widget)
        self.ports = {port: Port(self, *port) for port in self.anchors}
        # The point on each side where the wires of a minimized node meet.
        self.stubs = {}
        for side in {port.is_output for port in self.ports.values()} if self.is_minimized else ():
            self.stubs[side] = QGraphicsEllipseItem(-PORT_RADIUS, -PORT_RADIUS, 2 * PORT_RADIUS, 2 * PORT_RADIUS, self)
            self.stubs[side].setBrush(QColor(STUB_COLOR))
        target = self.resize_target
        self.corner = Corner(self, target.size, self.resize) if target is not None else None
        self.arrange()

    def build_header(self):
        """Builds the row of the title, with the buttons at its sides."""
        node, scene = self.node, self.editor
        self.title = Title(scene.read_title(node))
        if not self.is_chip:
            self.title.setToolTip(type(node).__doc__ or "")
        if self.color:
            self.title.setStyleSheet(f"color: {choose_ink(self.color)};")
        self.title.renamed.connect(partial(scene.rename, node))
        self.top = QWidget()
        top = QGridLayout(self.top)
        top.setContentsMargins(0, HEADER_MARGIN, 0, HEADER_MARGIN)
        top.addWidget(self.title, 0, 1)
        top.setColumnStretch(1, 1)
        # The button that fires the trigger whose handle sits beside the title.
        self.starter = (
            self.build_fire_button(node, self.header_trigger)
            if self.header_trigger and isinstance(node, ld.Node)
            else None
        )
        if self.starter:
            top.addWidget(self.starter, 0, 0, Qt.AlignmentFlag.AlignLeft)
        # The button that enters a chip.
        self.opener = None
        if isinstance(node, Chip):
            self.opener = make_icon_button("enter", "Enter chip", self.top)
            top.addWidget(self.opener, 0, 0, Qt.AlignmentFlag.AlignLeft)
            enter = partial(scene.enter, node)
            self.opener.clicked.connect(lambda: QTimer.singleShot(0, enter))
        self.flipper = make_icon_button(
            "flip",
            "Flip port sides",
            self.top,
            is_checkable=True,
            is_checked=self.style.get("flipped", False),
        )
        self.flipper.toggled.connect(self.flip)
        self.minimizer = make_icon_button(
            "plus" if self.is_minimized else "minus",
            "Expand" if self.is_minimized else "Collapse",
            self.top,
        )
        self.minimizer.clicked.connect(self.toggle_minimized)
        buttons = QHBoxLayout()
        buttons.setSpacing(HEADER_BUTTON_SPACING)
        buttons.addWidget(self.flipper)
        buttons.addWidget(self.minimizer)
        top.addLayout(buttons, 0, 2)
        top.setColumnMinimumWidth(0, buttons.sizeHint().width())
        self.column.addWidget(self.top)

    def build_body(self, node: ld.Node, own: dict[str, ld.In | ld.Out | ld.Stack], hidden: Collection[str]):
        """Builds the rows of a node: its inputs, its stacks, its outputs, and its figure.

        A figure that edits the node comes above the stacks, below the outputs.
        """
        figure = self.figure
        fixed = next(list_scopes(node))[0]
        self.add_rows(node, self.build_rows(node, fixed, None, is_output=False))
        if figure is not None and self.has_editable_figure:
            self.add_rows(node, self.build_rows(node, fixed, None, is_output=True))
            self.editor.graph.call(figure.bind_editor, self.editor, node=node)
            self.add_figure(node, figure)
        for stack, declared in own.items():
            if isinstance(declared, ld.Stack) and stack not in hidden:
                self.build_stack(node, stack, declared)
        self.place_bottom_rows(node)
        if not self.has_editable_figure:
            self.add_rows(node, self.build_rows(node, fixed, None, is_output=True))
            if figure is not None:
                self.add_figure(node, figure)
        for name, port in reversed(own.items()):
            if isinstance(port, ld.Out) and port.place == "top" and (node, name) in self.anchors:
                self.column.insertWidget(1, self.anchors[node, name])

    def build_stack(self, node: ld.Node, stack: str, declared: ld.Stack):
        """Builds the rows of each entry of a stack, then the button that adds an entry."""
        scene = self.editor
        # The key and first row of each entry, for the grips to find where they land.
        entries = []
        add_button = make_icon_button("plus", "Add entry")
        add_button.clicked.connect(lambda: scene.push(node, stack))
        # The line that shows where a dragged entry lands.
        marker = QFrame(self.panel_widget)
        marker.setStyleSheet("background: palette(highlight);")
        marker.hide()

        def land(key: int, height: float) -> tuple[int, list[QWidget]]:
            """Finds where an entry lands, and the rows of the other entries."""
            others = [row for other, row in entries if other != key]
            return sum(row.y() < height for row in others), others

        def hover(key: int, height: float):
            place, others = land(key, height)
            edge = others[place].y() if place < len(others) else add_button.y()
            marker.setGeometry(
                PANEL_SIDE_MARGIN,
                edge - DROP_LINE_GAP,
                self.panel_widget.width() - 2 * PANEL_SIDE_MARGIN,
                DROP_LINE_WIDTH,
            )
            marker.raise_()
            marker.show()

        def drop(key: int, height: float):
            scene.move(node, stack, key, land(key, height)[0])

        for entry in getattr(node, stack):
            key = entry.key
            remove_button = make_icon_button("delete", "Remove entry")
            remove_button.setEnabled(len(node.stacks[stack]) > declared.minimum)
            remove_button.clicked.connect(lambda _, key=key: scene.pop(node, stack, key))
            listed = [
                *self.build_rows(node, declared.ports, entry, is_output=False),
                *self.build_rows(node, declared.ports, entry, is_output=True),
            ] or [([], [])]
            listed[0][0].insert(0, Grip(partial(hover, key), partial(drop, key)))
            listed[0][0].append(remove_button)
            entries.append((key, self.add_rows(node, listed, entry)[0]))
        self.column.addWidget(add_button, alignment=Qt.AlignmentFlag.AlignHCenter)

    def build_fire_button(self, owner: ld.Node, name: str) -> QToolButton:
        """Builds the button that fires a Trigger input."""
        graph = self.editor.graph
        button = make_icon_button("trigger", f"Fire {name}")
        button.clicked.connect(lambda: graph.fire(owner, name))
        return button

    def build_field(self, owner: ld.Node, name: str) -> QWidget | None:
        """Builds the widget that shows the value of a port, and keeps it by the port."""
        scene = self.editor
        port = owner.inputs.get(name) or owner.outputs[name]
        if port.type == ld.Trigger:
            return self.build_fire_button(owner, name) if name in owner.inputs else None
        if isinstance(port, ld.In) and port.type.load_file:
            if ld.ui.find_editor(port) or (
                port.type.is_union and port.type.parse and not port.type.members[0].load_file
            ):
                field, show = make_port_editor(port, partial(scene.send, owner, name))

                def pick():
                    path, _ = QFileDialog.getOpenFileName(
                        field, "Open file", owner.files.get(name, ""), port.type.file_filter
                    )
                    if path:
                        scene.select_file(owner, name, path)

                if isinstance(field, QLineEdit):
                    action = QAction(load_icon("open"), "Open file", field)
                    action.setToolTip("Open file")
                    action.triggered.connect(pick)
                    field.addAction(action, QLineEdit.ActionPosition.TrailingPosition)
                else:
                    browse = make_icon_button("open", "Open file")
                    browse.clicked.connect(pick)
                    field = place_side_by_side(field, browse)
                self.fields[owner, name] = field, show
                show(owner.values[name])
                return field
            picker, display = make_path_editor(
                partial(scene.select_file, owner, name),
                mode=QFileDialog.FileMode.ExistingFile,
                file_filter=port.type.file_filter,
            )
            viewer = Viewer()
            widget = QStackedWidget()
            widget.addWidget(picker)
            widget.addWidget(viewer)

            def show(value: object):
                if scene.graph.find_sources(owner, name):
                    widget.setCurrentWidget(viewer)
                    viewer.display(value)
                else:
                    if widget.currentWidget() is viewer:
                        viewer.display(None)
                    widget.setCurrentWidget(picker)
                    display(owner.files.get(name, value))

            made = widget, show
        else:
            made = make_port_editor(port, partial(scene.send, owner, name))
        self.fields[owner, name] = made
        made[1](scene.read_latest_value(owner, name))
        return made[0]

    def build_label(self, owner: ld.Node, name: str, *, is_named: bool) -> QLabel | None:
        """Builds the label of a port. On a chip, it starts with the title of the node."""
        name = name.replace("_", " ")
        if self.is_chip:
            title = self.editor.read_title(owner)
            return QLabel(f"{title} {name}" if is_named else title)
        return QLabel(name) if is_named else None

    def build_rows(
        self, owner: ld.Node, ports: dict[str, ld.In | ld.Out], entry: ld.Entry | None, *, is_output: bool
    ) -> list[tuple[list[QWidget | None], list[str]]]:
        """Builds the rows for the inputs, or for the outputs that pass no input on.

        The ports are those of a node or those of one stack entry. Each row is the list
        of its widgets and the list of the ports whose handles sit on it. An input has a
        label if its scope has more inputs and it has no choices to show. So does a Trigger
        input that no output passes on. The button of a Trigger input comes before its label.
        A chip has the rows of the ports it shows. An output has a row of its own there if
        the chip shows it without the input it passes on.
        """

        port_name = entry.format_port if entry else str

        def is_shown(name: str) -> bool:
            return not self.is_chip or (owner, port_name(name)) in self.exposed_ports

        if owner in self.hidden_ports:
            ports = {name: port for name, port in ports.items() if port_name(name) not in self.hidden_ports[owner]}
        in_ports = {name: port for name, port in ports.items() if isinstance(port, ld.In)}
        out_ports = {name: port for name, port in ports.items() if isinstance(port, ld.Out)}
        inputs = [name for name, port in in_ports.items() if not port.beside]
        passed = {
            port.beside: name
            for name, port in out_ports.items()
            if port.beside is not None and port.beside in inputs and is_shown(port.beside)
        }
        if is_output:
            alone = [name for name in out_ports if name not in passed.values()]
            return [
                (
                    [
                        self.build_label(owner, name, is_named=out_ports[name].should_show_label or len(alone) > 1),
                        self.build_field(owner, port_name(name)),
                    ],
                    [name],
                )
                for name in alone
                if is_shown(name)
            ]
        if self.header_trigger and not entry and not self.is_chip:
            inputs.remove(self.header_trigger)
            if self.header_trigger in passed:
                self.anchors[owner, passed[self.header_trigger]] = self.top
        listed: list[tuple[list[QWidget | None], list[str]]] = []
        has_stack_outputs = entry is not None and bool(out_ports)
        for name in filter(is_shown, inputs):
            port = in_ports[name]
            side: list[QWidget | None] = [
                self.build_field(owner, port_name(other))
                for other, other_port in in_ports.items()
                if other_port.beside == name
            ]
            handles = [name]
            display = name
            out = passed.get(name)
            if out and is_shown(out):
                handles.append(out)
                if out_ports[out].should_show_value:
                    display = out
            is_named = (
                len(inputs) > 1
                or (self.has_editable_figure and not entry)
                or (has_stack_outputs and name not in passed and not side)
                or (port.type == ld.Trigger and name not in passed)
            )
            if display != name and name == "value":
                is_named = False
            if entry and port.row_label:
                tag = self.build_label(owner, port.row_label(entry.index), is_named=True)
            else:
                tag = self.build_label(owner, name, is_named=is_named and not port.choices)
            widgets = [tag, *side, self.build_field(owner, port_name(display))]
            listed.append((widgets[::-1] if port.type == ld.Trigger else widgets, handles))
        return listed

    def add_rows(
        self,
        owner: ld.Node,
        listed: Iterable[tuple[list[QWidget | None], list[str]]],
        entry: ld.Entry | None = None,
    ) -> list[QWidget]:
        """Adds rows to the panel and returns them."""
        rows = []
        port_name = entry.format_port if entry else str
        for widgets, names in listed:
            row = place_side_by_side(*(widget for widget in widgets if widget is not None))
            row.setMinimumHeight(2 * PORT_RADIUS)
            self.column.addWidget(row)
            self.anchors.update({(owner, port_name(name)): row for name in names})
            rows.append(row)
        return rows

    def place_bottom_rows(self, owner: ld.Node):
        """Places the rows of the bottom inputs below the other rows."""
        for name, port in owner.port_specs.items():
            if isinstance(port, ld.In) and port.place == "bottom" and (owner, name) in self.anchors:
                self.column.addWidget(self.anchors[owner, name])

    def add_figure(self, node: ld.Node, figure: QWidget):
        figure.setFixedSize(QSize(*self.style["size"]) if "size" in self.style else FIGURE)
        self.column.addWidget(figure)
        self.editor.graph.call(node.draw, figure)

    def flip(self, is_flipped: bool):  # noqa: FBT001 - Qt emits the toggle state by position.
        with self.editor.edit():
            self.style["flipped"] = is_flipped
        self.arrange()
        self.editor.retrace(self)

    def toggle_minimized(self):
        with self.editor.edit():
            self.style["minimized"] = not self.is_minimized
        self.editor.rebuild_later(self.node)

    def has_stale_hidden_ports(self) -> bool:
        """Returns whether the graph hides other ports of a node than the item shows."""
        graph = self.editor.graph
        return any(graph.expand_hidden_ports(owner) != hidden for owner, hidden in self.hidden_ports.items())

    def fit_panel(self):
        """Resizes the panel to its preferred size, which keeps each row at its preferred height
        when a stack grows taller than the screen.
        """
        self.column.activate()
        self.panel_widget.resize(self.panel_widget.sizeHint())

    def arrange(self):
        """Fits the outline, the handles, and the corner to the panel."""
        self.prepareGeometryChange()
        frame = self.proxy.rect()
        self.outline = QPainterPath()
        self.outline.addRoundedRect(frame, OUTLINE_RADIUS, OUTLINE_RADIUS)
        self.header = QRectF(0, 0, frame.width(), self.top.geometry().bottom() + 1)
        for key, port in self.ports.items():
            row = self.top if self.is_minimized else self.anchors[key]
            port.setPos(frame.width() if port.direction > 0 else 0, row.geometry().center().y())
            port.setVisible(not self.is_minimized)
            if self.is_minimized:
                self.stubs[port.is_output].setPos(port.pos())
        if self.corner:
            self.corner.setPos(frame.bottomRight())

    def resize(self, size: QSize):
        """Fits the node around the resized widget."""
        target = self.resize_target
        if target is None:
            return
        minimum = SMALLEST_FIGURE if target is self.figure else target.minimumSizeHint()
        target.setFixedSize(size.expandedTo(minimum))
        self.style["size"] = [target.width(), target.height()]
        self.fit_panel()
        self.arrange()
        self.editor.retrace(self)

    def boundingRect(self) -> QRectF:
        """Returns the bounds of the outline with the half of its line that falls outside it."""
        margin = OUTLINE_WIDTH / 2
        return self.outline.boundingRect().adjusted(-margin, -margin, margin, margin)

    def paint(
        self,
        painter: QPainter | None,
        option: QStyleOptionGraphicsItem | None,
        widget: QWidget | None = None,  # noqa: ARG002 - Qt passes the widget that the item paints on.
    ):
        if painter is None or option is None:
            return
        palette = option.palette
        painter.fillPath(self.outline, palette.base())
        painter.setClipPath(self.outline)
        painter.fillRect(self.header, self.color or palette.window().color().darker(HEADER_DARKNESS))
        painter.setClipping(False)
        selected_color = self.color.darker(SELECTED_DARKNESS) if self.color else palette.highlight().color()
        edge = selected_color if self.isSelected() else palette.mid().color()
        if self.node in self.editor.failed_elements:
            edge = QColor(FAILED)
        painter.strokePath(self.outline, QPen(edge, OUTLINE_WIDTH))

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent | None):
        """Takes the focus from the editors on a press outside them."""
        self.editor.setFocusItem(None)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QGraphicsSceneMouseEvent | None):
        """Opens the title for an edit on a double click in the header.

        Enters a chip on a double click below its header.
        """
        if event is None:
            return
        if self.header.contains(event.pos()):
            self.title.edit()
        elif self.opener:
            self.opener.click()

    def offer(self, position: QPoint):
        """Shows the menu of the node at a position on the screen."""
        menu = QMenu()
        menu.addAction("Color…", self.recolor)
        if self.opener:
            menu.addAction("Enter", self.opener.click)
        menu.addAction("Rename", self.title.edit)
        menu.exec(position)

    def recolor(self):
        """Asks the user for the color of the node."""
        start = self.color or QColor(NODE_COLOR)
        color = QColorDialog.getColor(start, QApplication.activeWindow(), "Node Color")
        if color.isValid():
            with self.editor.edit():
                self.style["color"] = color.name()
            self.editor.rebuild_later(self.node)

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: object) -> object:
        """Moves the node in steps of the grid while the scene snaps, and keeps its wires on."""
        changes = QGraphicsItem.GraphicsItemChange
        if change == changes.ItemPositionChange and isinstance(value, QPointF) and self.scene() is not None:
            return self.editor.snap_to_grid(value)
        if change == changes.ItemScenePositionHasChanged and self.editor.node_items.get(self.node) is self:
            self.editor.retrace(self)
        return super().itemChange(change, value)


class Note(QGraphicsTextItem):
    """A text that labels the canvas, behind the nodes and the wires.

    A drag moves the note. A double click opens the text for an edit, which Escape or a click
    elsewhere ends. A right click offers the color of the text. While the note is selected, a
    drag of its corner scales the text.
    """

    def __init__(self, editor: Scene, position: QPointF, level: Chip | None, style: dict):
        super().__init__(style["text"])
        # The scene that edits the note.
        self.editor = editor
        # The chip whose inside holds the note, if any.
        self.level, self.style = level, style
        self.setPos(position)
        self.setZValue(NOTE_LAYER)
        flags = QGraphicsItem.GraphicsItemFlag
        self.setFlags(flags.ItemIsSelectable | flags.ItemIsMovable | flags.ItemSendsGeometryChanges)
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.corner = Corner(self, self.measure_size, self.resize)
        self.corner.hide()
        document = self.document()
        layout = document.documentLayout() if document is not None else None
        if layout is not None:
            layout.documentSizeChanged.connect(self.place_corner)
        self.apply_style()

    def measure_size(self) -> QSize:
        return self.boundingRect().size().toSize()

    def resize(self, size: QSize):
        """Scales the text until the note reaches a size."""
        box = self.boundingRect()
        scale = max(size.width() / box.width(), size.height() / box.height())
        smallest, largest = NOTE_SIZES
        self.style["size"] = round(min(max(self.style["size"] * scale, smallest), largest), NOTE_SIZE_DECIMALS)
        self.apply_style()
        self.editor.edited.emit()

    def apply_style(self):
        """Gives the text the color and the point size of the style."""
        font = self.font()
        font.setPointSizeF(self.style["size"])
        self.setFont(font)
        self.setDefaultTextColor(QColor(self.style["color"]))

    def place_corner(self, size: QSizeF):
        """Keeps the corner outside the text as the text grows."""
        self.corner.setPos(size.width() + CORNER_REACH, size.height() + CORNER_REACH)

    def edit(self):
        """Opens the text for an edit, selects it all, and brings the note above the nodes."""
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextEditorInteraction)
        self.setCursor(Qt.CursorShape.IBeamCursor)
        self.setZValue(EDITED_NOTE_LAYER)
        self.setFocus()
        cursor = self.textCursor()
        cursor.select(QTextCursor.SelectionType.Document)
        self.setTextCursor(cursor)

    def finish(self) -> str:
        """Ends the edit, and returns the text without the space around it."""
        text = self.toPlainText().strip()
        self.setPlainText(text)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setZValue(NOTE_LAYER)
        return text

    def recolor(self):
        """Asks the user for the color of the text."""
        start = QColor(self.style["color"])
        color = QColorDialog.getColor(start, QApplication.activeWindow(), "Note Color")
        if color.isValid():
            with self.editor.edit():
                self.style["color"] = color.name()
            self.apply_style()
            self.editor.edited.emit()

    def paint(self, painter: QPainter | None, option: QStyleOptionGraphicsItem | None, widget: QWidget | None):
        if painter is None or option is None:
            return
        is_highlighted = self.isSelected() or self.hasFocus()
        option.state &= ~(QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_HasFocus)
        super().paint(painter, option, widget)
        if is_highlighted:
            painter.setPen(QPen(option.palette.highlight().color(), 0))
            painter.drawRect(self.boundingRect())

    def keyPressEvent(self, event: QKeyEvent | None):
        if event is None:
            return
        if event.key() == Qt.Key.Key_Escape:
            self.clearFocus()
        # The key that added the note repeats while the user holds it.
        elif self.toPlainText() or not event.isAutoRepeat():
            super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event: QGraphicsSceneMouseEvent | None):
        if self.hasFocus():
            super().mouseDoubleClickEvent(event)
        else:
            self.edit()

    def contextMenuEvent(self, event: QGraphicsSceneContextMenuEvent | None):
        """Shows the menu of the note. An open text shows the menu of its editor."""
        if event is None:
            return
        if self.hasFocus():
            super().contextMenuEvent(event)
            return
        menu = QMenu()
        menu.addAction("Color…", self.recolor)
        menu.addAction("Edit", self.edit)
        menu.exec(event.screenPos())

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: object) -> object:
        """Moves the note in steps of the grid while the scene snaps."""
        changes = QGraphicsItem.GraphicsItemChange
        if change == changes.ItemPositionChange and isinstance(value, QPointF) and self.scene() is not None:
            return self.editor.snap_to_grid(value)
        if change == changes.ItemPositionHasChanged and self.scene() is not None:
            self.editor.edited.emit()
        elif change == changes.ItemSelectedHasChanged:
            self.corner.setVisible(self.isSelected())
        return super().itemChange(change, value)
