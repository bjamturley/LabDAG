"""The canvas: the items of a graph, the edits of the user, and undo."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from functools import partial
from graphlib import TopologicalSorter
from itertools import chain
from math import isfinite
from typing import Self

from PyQt6.QtCore import (
    QCoreApplication,
    QEvent,
    QLineF,
    QObject,
    QPoint,
    QPointF,
    QRectF,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QColor,
    QKeyEvent,
    QKeySequence,
    QPainter,
    QPen,
    QRegion,
    QTransform,
)
from PyQt6.QtWidgets import (
    QApplication,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsSceneContextMenuEvent,
    QGraphicsSceneHelpEvent,
    QGraphicsSceneMouseEvent,
    QGraphicsView,
    QLineEdit,
    QMenu,
    QMenuBar,
    QStackedWidget,
    QToolTip,
)

import labdag as ld
from labdag.graph import NodeT
from labdag.loader import ORDER, format_menu_title
from labdag.media.video import MILLISECONDS_PER_SECOND
from labdag.node import Failure, Wire
from labdag.previews import format_value
from labdag.types import read_record
from labdag.ui.canvas_style import FRONT_NODE_LAYER, GRID, NODE_LAYER, STYLE_FIELDS
from labdag.ui.chip_ops import ChipOperations
from labdag.ui.chips import Chip, Element, list_configurations
from labdag.ui.editors import Inspector, Viewer
from labdag.ui.file_drop import FileDrop
from labdag.ui.history import History
from labdag.ui.items import NOTE, PORT_RADIUS, NodeItem, Note, Port, format_title
from labdag.ui.wires import WIRE_WIDTH, WireItem, ZipTie

log = logging.getLogger(__name__)

# The distance from the origin to each edge of the canvas, in scene units.
EXTENT = 10000
# The length of the wire that leads from a port inside a chip to a node outside the chip.
LEAD = 50
# The longest that the graph runs before the window handles its own events again, in seconds.
SLICE = 0.02
# The shortest time between two refreshes of the values on the canvas, in milliseconds.
REFRESH = 33
# The shortest time between two steps of the dashes on the wires, in milliseconds.
FLOW = 33
# The largest share of the time of the window that the dashes take.
FLOW_SHARE = 0.1
# The opacity of a handle that cannot take the wire that the user drags.
DIM = 0.25
# The keys that add a copy of the selected nodes.
DUPLICATE = QKeySequence("Ctrl+D")
# The seconds within which a new value of one input joins the edit before it.
MERGE = 1
# Qt paints an item when the area to paint comes within this many pixels of the item.
PAINT_MARGIN = 2
# The largest share of the distance from a port to its first tie that the fan of its wires takes.
FAN_SHARE = 1 / 3
# The colors of the canvas and of its grid lines.
BACKGROUND_COLOR = "#e9e9e9"
GRID_COLOR = "#d9d9d9"


class WakeSignal(QObject):
    """Carries worker notifications until the last worker releases the graph."""

    requested = pyqtSignal(arguments=[])


class Scene(FileDrop, ChipOperations, History, QGraphicsScene):
    """Shows a graph as node items and wires, and edits it.

    A right click on the background adds a node. A right click on the header of a node renames
    or colors it. Delete or Backspace removes the selected nodes. Ctrl+Z takes back the latest
    edit, and Ctrl+Shift+Z makes it again. Ctrl+C copies the selected nodes, with the wires
    between them, to the clipboard, Ctrl+X cuts them, Ctrl+V adds the copies, and Ctrl+D adds
    copies at once. Ctrl+A selects everything at the level.

    A chip holds nodes and chips, and has an item as a node has. The canvas shows one level:
    the nodes and the chips that no chip holds, or those that one chip holds. The graph itself
    has no levels, so a wire joins two nodes at any level. What the scene does to a node, it
    does to a chip with everything inside it.
    Escape returns from the inside of a chip to the top level.

    A note is a text that labels one level of the canvas. The selected notes copy, leave,
    and move into a new chip with the selected nodes.
    """

    edited = pyqtSignal(arguments=[])
    # Carries the reason when the scene refuses what the user asks.
    failed = pyqtSignal(str, arguments=["reason"])
    # Tells that the canvas shows another level.
    entered = pyqtSignal(arguments=[])
    # Carries the port and the place of a new wire that the user let go on the background.
    released = pyqtSignal(object, QPointF, arguments=["port", "position"])

    def __init__(self, plugins: Mapping[str, Sequence[type[ld.Node]]]):
        super().__init__(-EXTENT, -EXTENT, 2 * EXTENT, 2 * EXTENT)
        self.file_previews: list[NodeItem] = []
        self.set_plugins(plugins)
        self.graph = ld.Graph(
            self.wake,
            lambda node, port: self.notice(self.stale_ports, (node, port)),
            lambda wire: self.notice(self.active_wires, wire),
            lambda node: self.notice(self.nodes_to_draw, node),
            failed=self.report,
        )
        self.destroyed.connect(self.graph.close)
        self.wake_signal = WakeSignal()
        self.wake_signal.requested.connect(self.run, Qt.ConnectionType.QueuedConnection)
        # `wake` sets the event while a call of `run` waits in the event queue.
        self.waking = threading.Event()
        # Whether a node moves in steps of the grid.
        self.should_snap = True
        # Items on visited levels and positions inside unopened chips.
        self.node_items: dict[Element, NodeItem] = {}
        self.unplaced: dict[Element, QPointF] = {}
        self.front_item: QGraphicsItem | None = None
        # The style of each node and of each chip: the fields of `STYLE_FIELDS` that the user chose.
        self.styles: dict[Element, dict] = {}
        # The filename identifies a saved chip even when its display name changes.
        self.chip_styles: dict[str, dict] = {}
        for name, path in list_configurations().items():
            try:
                self.chip_styles[name] = read_record(path).get("style", {})
            except (OSError, ValueError) as error:
                log.warning("Could not read the style of chip %s: %s", name, error)
        # The chip that holds each node and each chip that has one.
        self.chips: dict[Element, Chip] = {}
        # The chip whose inside the canvas shows, if any.
        self.level: Chip | None = None
        # The item that draws each wire between two items on the canvas.
        self.wire_items: dict[Wire, WireItem] = {}
        self.ties: list[ZipTie] = []
        # The notes that have text, at every level.
        self.notes: list[Note] = []
        self.focusItemChanged.connect(self.finish_note)
        # The wires that lead from the ports on the canvas to nodes outside the level.
        self.leads: list[WireItem] = []
        # The ports whose values changed since the canvas last showed them.
        self.stale_ports: set[tuple[ld.Node, str]] = set()
        # The wires that carried a value since the canvas last showed them.
        self.active_wires: set[Wire] = set()
        # The nodes that updated since the canvas last drew their figures.
        self.nodes_to_draw: set[ld.Node] = set()
        # The nodes whose latest work failed, and the chips around them.
        self.failed_elements: set[Element] = set()
        # The popup that shows the value of a port, once the user opened it.
        self.inspector: Inspector | None = None
        # The parts that each edit changed, with the value of each before and after. The latest
        # edit comes last. `redos` holds the same for each edit that `undo` took back.
        self.undos: list[dict] = []
        self.redos: list[dict] = []
        # The state at the start of the edit in progress.
        self.edit_start_state: dict | None = None
        # Whether a press of the mouse started that edit, which its release ends.
        self.is_dragging = False
        # The time of the latest value that the user gave an input.
        self.sent_at = 0.0
        # The time of the latest refresh, and the timer that runs the next one.
        self.refreshed_at = 0.0
        self.refresh_timer = QTimer(self)
        self.refresh_timer.setSingleShot(True)
        self.refresh_timer.timeout.connect(self.refresh)
        # The wires whose dashes run, and the timer that moves the dashes.
        self.flowing: set[WireItem] = set()
        self.flow_timer = QTimer(self)
        self.flow_timer.setSingleShot(True)
        self.flow_timer.timeout.connect(self.flow)
        # The seconds that the dashes took to paint since their latest step.
        self.dash_paint_seconds = 0.0
        # The part of each viewport that the nodes and their handles cover, with its transform.
        self.covered_regions: dict[QGraphicsView, tuple[QTransform, QRegion]] = {}
        # The nodes and ties that the current mouse move drags, until Qt moves them all.
        self.moving: set[NodeItem | ZipTie] | None = None

    def wake(self):
        """Asks for one call of `run`, from any thread."""
        if not self.waking.is_set():
            self.waking.set()
            self.wake_signal.requested.emit()

    def run(self):
        """Runs the graph for a slice of time, then lets the window handle its own events."""
        self.waking.clear()
        self.graph.flush(SLICE)

    def notice(self, changes: set, change: object):
        """Keeps a change that the graph reports for the refresh that shows it."""
        changes.add(change)
        self.refresh_soon()

    def refresh_soon(self):
        """Asks for a refresh, at once or `REFRESH` milliseconds after the latest one."""
        if not self.refresh_timer.isActive():
            since = (time.perf_counter() - self.refreshed_at) * MILLISECONDS_PER_SECOND
            self.refresh_timer.start(max(0, round(REFRESH - since)))

    def report(self, message: str | Failure):
        """Shows a failure. The message of a node's failure starts with the title of the node."""
        text = str(message)
        if isinstance(message, Failure):
            text = self.read_title(message.node) + message.detail
            self.refresh_soon()
        self.failed.emit(text)

    def read_latest_value(self, node: ld.Node, port: str) -> object:
        """Returns the value of an input, or the latest value that an output sent."""
        return node.values.get(port, node.sent.get(port))

    def resolve_carried_type(self, node: ld.Node, port: str) -> ld.DataType:
        """Names the type of the latest value of a port, or the type that the port carries."""
        wire_type = self.graph.resolve(node, port)
        if wire_type == ld.Any or wire_type.is_union:
            carried = node.sent_types.get(port) if port in node.outputs else self.graph.resolve_input_type(node, port)
            if carried is not None and carried is not ld.Any and not carried.is_union:
                return carried
            return ld.find_value_type(self.read_latest_value(node, port), wire_type)
        return wire_type

    def inspect(self, node: ld.Node, port: str, position: QPoint):
        """Opens the popup that shows the latest value of a port, at a place on the screen."""
        if self.inspector is None:
            self.inspector = Inspector(self.views()[0])
            self.destroyed.connect(self.inspector.deleteLater)
        self.inspector.open(self, node, port, position)

    def resolve_handle_type(self, port: Port) -> ld.DataType:
        """Names the type that a handle sends, or the type that it takes."""
        if port.is_output:
            return self.graph.resolve(port.node, port.name)
        return port.node.inputs[port.name].type

    def can_connect_ports(self, first_port: Port, second_port: Port) -> bool:
        """Returns whether a wire can connect the two port handles."""
        if first_port.is_output == second_port.is_output or first_port.node is second_port.node:
            return False
        source, target = (first_port, second_port) if first_port.is_output else (second_port, first_port)
        return self.resolve_handle_type(target).can_accept(self.resolve_handle_type(source))

    def highlight(self, origin: Port | None):
        """Dims the handles that cannot connect to a handle. Without one, shows them all."""
        for item in self.node_items.values():
            for port in item.ports.values():
                can_wire = origin is None or port is origin or self.can_connect_ports(origin, port)
                port.setOpacity(1 if can_wire else DIM)

    def find_port_at(self, position: QPointF) -> Port | None:
        """Returns the port under the pointer or the source of the wire there."""
        item = self.itemAt(position, QTransform())
        port = item.source if isinstance(item, WireItem) else item
        return port if isinstance(port, Port) else None

    def helpEvent(self, event: QGraphicsSceneHelpEvent | None):
        """Names the type and the latest value of the port or the wire under the pointer."""
        if event is None:
            return
        port = self.find_port_at(event.scenePos())
        if port is None:
            super().helpEvent(event)
            return
        value = self.read_latest_value(port.node, port.name)
        type_name = self.resolve_carried_type(port.node, port.name).name
        hint = "Double-click to inspect"
        QToolTip.showText(
            event.screenPos(),
            f"{type_name}\n{hint}" if value is None else f"{type_name}: {format_value(value)}\n{hint}",
        )

    def snap_to_grid(self, point: QPointF) -> QPointF:
        """Moves a point to the grid while the scene snaps."""
        if not self.should_snap:
            return point
        return QPointF(round(point.x() / GRID) * GRID, round(point.y() / GRID) * GRID)

    def add(
        self, cls: type[NodeT], position: QPointF, *, is_centered: bool = False, port: Port | None = None
    ) -> NodeT | None:
        """Adds a node at a position. Given the port of a loose wire, wires the node to it."""
        node = self.graph.create(cls)
        wires: list[Wire] = []
        if port is not None:
            name = find_partner_port(node, port, self.resolve_handle_type(port), self.graph.expand_hidden_ports(node))
            if name is None:
                self.failed.emit(f"{format_title(cls)} has no visible port that takes this wire.")
                return None
            wires.append((port.node, port.name, node, name) if port.is_output else (node, name, port.node, port.name))
        with self.edit():
            try:
                self.graph.readmit([node], wires)
            except ValueError as error:
                self.failed.emit(str(error))
                return None
            self.hold(node)
            self.place(node, self.snap_to_grid(position))
            if is_centered:
                item = self.node_items[node]
                item.setPos(position - item.boundingRect().center())
        self.sync_canvas()
        self.edited.emit()
        return node

    def hold(self, element: Element):
        """Puts a node or a chip at the level that the canvas shows."""
        if self.level:
            self.chips[element] = self.level

    def place(self, node: Element, position: QPointF):
        """Puts a new item for a node in front on the canvas, in place of any item it has.

        The new item keeps the selection of the item it replaces.
        """
        item = NodeItem(node, self, self.styles.setdefault(node, {}))
        previous = self.node_items.get(node)
        is_selected = previous is not None and previous.isSelected()
        if previous is not None:
            self.removeItem(previous)
        self.node_items[node] = item
        item.setPos(position)
        self.addItem(item)
        item.setVisible(self.chips.get(node) is self.level)
        item.setSelected(is_selected)
        self.bring_to_front(item)

    def arrange(self, level: Chip | None):
        """Builds the items at this level that the canvas has yet to show."""
        for element, position in self.unplaced.copy().items():
            if self.chips.get(element) is level:
                self.place(element, position)
                del self.unplaced[element]

    def find_position(self, element: Element) -> QPointF:
        """Returns the position of the item of a node or a chip, or its saved position until the
        canvas builds the item.
        """
        if element in self.unplaced:
            return self.unplaced[element]
        return self.node_items[element].pos()

    def bring_to_front(self, item: QGraphicsItem):
        """Puts a node item in front of the others."""
        if self.front_item is not None:
            self.front_item.setZValue(NODE_LAYER)
        item.setZValue(FRONT_NODE_LAYER)
        self.front_item = item

    def resolve_style(self, element: Element) -> dict:
        """Combines a saved chip's defaults with the style of the item on the canvas."""
        if isinstance(element, Chip):
            return self.chip_styles.get(element.name, {}) | self.styles[element]
        return self.styles.get(element, {})

    def send(self, node: ld.Node, port: str, value: object):
        """Gives an input the value that the user chose.

        A value that follows another of the same input within a moment joins its edit.
        """
        key = node, "value", port
        now = time.monotonic()
        latest_edit = self.undos[-1] if self.undos and not self.redos else {}
        if port in node.files and not node.is_wired(port):
            with self.edit():
                self.graph.set_file(node, port, "")
                self.graph.deliver(node, port, value)
            self.edited.emit()
            return
        if self.edit_start_state is not None:
            # The mouse release records the value that the control committed.
            if not self.graph.deliver(node, port, value):
                return
        else:
            if latest_edit.keys() == {key} and now - self.sent_at < MERGE:
                latest_edit[key] = latest_edit[key][0], value
            else:
                self.record({key: (node.values[port], value)})
            self.graph.send(node, port, value)
        self.sent_at = now
        self.edited.emit()

    def select_file(self, node: ld.Node, port: str, path: str):
        """Loads the selected file and reports a read error in the editor."""
        try:
            with self.edit():
                self.graph.set_file(node, port, path)
        except ValueError as error:
            self.failed.emit(str(error))
            self.notice(self.stale_ports, (node, port))
        else:
            if node.inputs[port].type.is_union:
                self.sync_canvas()
            self.edited.emit()

    def discard(self, elements: Collection[Element]):
        """Takes nodes and chips off the canvas, with the wires of the nodes.

        The notes inside the chips leave with them.
        """
        self.graph.remove(*(element for element in elements if isinstance(element, ld.Node)))
        for element in elements:
            del self.styles[element]
            self.chips.pop(element, None)
            self.unplaced.pop(element, None)
            if item := self.node_items.pop(element, None):
                if item is self.front_item:
                    self.front_item = None
                self.removeItem(item)
        for note in [note for note in self.notes if note.level in elements]:
            self.remove_note(note)

    def delete(self):
        """Removes the selected nodes, their wires, and the selected ties and notes."""
        elements = self.expand_chips(self.list_selected_nodes())
        ties = [item for item in self.selectedItems() if isinstance(item, ZipTie)]
        notes = self.list_selected_notes()
        if not elements and not ties and not notes:
            return
        with self.edit():
            try:
                self.discard(elements)
            except ValueError as error:
                self.failed.emit(str(error))
                return
            for tie in ties:
                self.remove_tie(tie)
            for note in notes:
                self.remove_note(note)
        self.sync_canvas()
        self.edited.emit()

    def push(self, node: ld.Node, stack: str):
        with self.edit():
            self.graph.push(node, stack)
        self.rebuild_later(node)

    def pop(self, node: ld.Node, stack: str, key: int):
        """Removes a stack entry with its wires."""
        with self.edit():
            self.graph.pop(node, stack, key)
        self.rebuild_later(node)

    def move(self, node: ld.Node, stack: str, key: int, place: int):
        with self.edit():
            self.graph.move(node, stack, key, place)
        self.rebuild_later(node)

    def rebuild_later(self, node: Element):
        """Emits `edited` at once, and renews the item of a node once the widget that made the
        edit yields to the canvas.
        """
        self.edited.emit()
        QTimer.singleShot(0, partial(self.rebuild, node))

    def rebuild(self, node: Element):
        """Renews the item of a node whose stacks or style changed.

        A widget of the item calls it once its own click or edit ends.
        """
        if node in self.node_items:
            self.place(node, self.node_items[node].pos())
        self.sync_canvas()

    def fill(self, menu: QMenu | QMenuBar, *, is_default: bool):
        """Fills a menu with one submenu per package of the built-in categories or of the optional plugins."""
        submenus: dict[tuple[QMenu | QMenuBar, str], QMenu] = {}
        for plugin, classes in self.plugins.items():
            names = plugin.split(".")
            if (names[0] in ORDER) != is_default:
                continue
            parent = menu
            for name in names:
                key = parent, name
                if key not in submenus:
                    submenus[key] = QMenu(format_menu_title(name), parent)
                    parent.addMenu(submenus[key])
                parent = submenus[key]
            for cls in classes:
                action = QAction(format_title(cls), parent)
                action.setData(cls)
                parent.addAction(action)
        for submenu in submenus.values():
            for action in sorted(submenu.actions(), key=lambda action: action.text().casefold()):
                submenu.addAction(action)

    def wire(self, first_port: Port, second_port: Port | None, *, replace: Wire | None = None):
        """Connects a pair of ports. Without a second port, removes the wire that the user drags off its input."""
        try:
            with self.edit():
                if second_port is None and replace:
                    self.graph.disconnect(*replace)
                elif second_port is not None and first_port.is_output != second_port.is_output:
                    source, target = (first_port, second_port) if first_port.is_output else (second_port, first_port)
                    self.graph.connect(source.node, source.name, target.node, target.name, replace=replace)
                else:
                    return
        except ValueError as error:
            self.failed.emit(str(error))
        else:
            self.edited.emit()

    def update_ports(self, item: NodeItem):
        for (node, name), port in item.ports.items():
            carried_type = self.graph.resolve(node, name)
            port.setBrush(QColor(carried_type.color))
            port.setToolTip(carried_type.name)
        for (node, name), (field, show) in item.fields.items():
            is_free = name in node.inputs and not self.graph.find_sources(node, name)
            if name in node.inputs and node.inputs[name].type.load_file:
                show(node.values[name])
                if not isinstance(field, QStackedWidget):
                    field.setEnabled(is_free)
            else:
                field.setEnabled(is_free or isinstance(field, Viewer))
            row = (name in node.inputs and node.inputs[name].beside) or name
            for line in [field, *field.findChildren(QLineEdit)]:
                if isinstance(line, QLineEdit):
                    line.setPlaceholderText(self.graph.resolve(node, row).name)

    def sync_canvas(self):
        """Matches the level that the canvas shows to the wires of the graph.

        Renews the item of each chip that shows other ports than before. Colors and names each
        port by the type it carries, and enables the editor of each input that has no wire. An
        empty text field names the type that its row carries. Draws each wire
        between two items, and a short dotted wire from a port to a node outside the level.
        Shows the notes of the level.
        """
        here = [item for item in self.node_items.values() if item.isVisible()]
        for item in here:
            if item.has_stale_hidden_ports() or (
                isinstance(item.node, Chip) and item.exposed_ports != self.list_exposed_ports(item.node)
            ):
                self.place(item.node, item.pos())
        for item in [item for item in self.node_items.values() if item.isVisible()]:
            self.update_ports(item)
        for wire_item in [*self.wire_items.values(), *self.leads]:
            self.removeItem(wire_item)
        self.wire_items, self.leads = {}, []
        self.flowing.clear()
        for wire in self.graph.wires:
            source, target = self.find_handle(*wire[:2]), self.find_handle(*wire[2:])
            if source and target and source.parentItem() is not target.parentItem():
                self.wire_items[wire] = WireItem(source, target)
            for port, far in ((source, wire[2]), (target, wire[0])):
                if port and self.level and self.level not in self.list_outer_chips(far):
                    self.leads.append(WireItem(port))
                    self.leads[-1].setPen(QPen(port.brush().color(), WIRE_WIDTH, Qt.PenStyle.DotLine))
        for wire_item in [*self.wire_items.values(), *self.leads]:
            self.addItem(wire_item)
        self.prune_ties()
        for tie in self.ties:
            tie.setVisible(tie.level is self.level and not self.wire_items.keys().isdisjoint(tie.wires))
        for note in self.notes:
            note.setVisible(note.level is self.level)
        self.trace()

    def prune_ties(self):
        """Takes the wires that the graph lost off each tie. A tie needs two wires to stay."""
        live = set(self.graph.wires)
        for tie in self.ties.copy():
            if not live.issuperset(tie.wires):
                tie.wires = {wire: order for wire, order in tie.wires.items() if wire in live}
                if len(tie.wires) <= 1:
                    self.remove_tie(tie)
                else:
                    tie.resize()

    def remove_tie(self, tie: ZipTie):
        self.ties.remove(tie)
        self.removeItem(tie)

    def tie_wires(self, hits: dict[Wire, tuple[int, QPointF]]):
        if len(hits) <= 1:
            return
        lanes = sorted(hits, key=lambda wire: (hits[wire][1].y(), hits[wire][1].x()))
        position = (hits[lanes[0]][1] + hits[lanes[-1]][1]) / 2
        wires = {wire: hits[wire][0] for wire in lanes}
        with self.edit():
            for tie in self.ties:
                if tie.level is self.level:
                    for wire in wires.keys() & tie.wires.keys():
                        if tie.wires[wire] >= wires[wire]:
                            tie.wires[wire] += 1
            tie = ZipTie(self, position, self.level, wires)
            self.ties.append(tie)
            self.addItem(tie)
        self.clearSelection()
        tie.setSelected(True)
        self.trace()
        self.edited.emit()

    def trace(self, moved: Collection[QGraphicsItem] | None = None):
        """Draws wires that touch the moved items, or all wires when their routes change."""
        self.covered_regions.clear()

        def should_draw(wire_item: WireItem) -> bool:
            return (
                moved is None
                or wire_item.source.parentItem() in moved
                or (wire_item.target is not None and wire_item.target.parentItem() in moved)
            )

        routes = defaultdict(list)
        for tie in self.ties:
            if tie.isVisible():
                for wire, (order, point) in tie.list_guides():
                    routes[wire].append((order, point, tie))
        bundles = defaultdict(list)
        for wire, wire_item in self.wire_items.items():
            if guides := routes.get(wire):
                guides.sort(key=lambda guide: guide[0])
                first_tie = guides[0][2]
                points = [(order, point) for order, point, _ in guides]
                bundles[wire_item.source, first_tie].append((wire_item, points))
            elif should_draw(wire_item):
                wire_item.draw()
        for (source, tie), bundle in bundles.items():
            lanes = [guides[0][1].y() for _, guides in bundle]
            half = (max(lanes) - min(lanes)) / 2
            center = min(lanes) + half
            width = max(PORT_RADIUS, half)
            gap = (tie.x() - source.scenePos().x()) * source.direction
            if gap > 0:
                width = min(width, gap * FAN_SHARE)
            width *= source.direction
            for wire_item, guides in bundle:
                if should_draw(wire_item):
                    fan = QPointF(width, guides[0][1].y() - center) if half else None
                    wire_item.draw(guides=guides, fan=fan)
        for wire_item in self.leads:
            if not should_draw(wire_item):
                continue
            wire_item.draw(wire_item.source.scenePos() + QPointF(LEAD * wire_item.source.direction, 0))

    def retrace(self, *items: NodeItem | ZipTie):
        """Draws the wires that nodes or ties bend after they move or change shape.

        During a mouse move, waits until Qt moves each dragged item.
        """
        if self.moving is not None:
            self.moving.update(items)
            return
        self.trace(None if any(isinstance(item, ZipTie) for item in items) else items)
        self.edited.emit()

    def add_note(self, position: QPointF):
        """Adds a note at a place, and opens it for its text."""
        self.clearSelection()
        note = Note(self, self.snap_to_grid(position), self.level, dict(NOTE))
        self.addItem(note)
        note.edit()

    def finish_note(self, _: QGraphicsItem | None, left: QGraphicsItem | None, reason: Qt.FocusReason):
        """Ends the edit of the note that lost the focus, and keeps its text.

        A note joins the canvas with its first text, and leaves the canvas without text.
        """
        if not isinstance(left, Note) or reason == Qt.FocusReason.PopupFocusReason:
            return
        text = left.finish()
        if text == left.style["text"]:
            if not text:
                self.removeItem(left)
            return
        with self.edit():
            left.style["text"] = text
            if not text:
                self.remove_note(left)
            elif left not in self.notes:
                self.notes.append(left)
        self.edited.emit()

    def remove_note(self, note: Note):
        self.notes.remove(note)
        self.removeItem(note)

    def refresh(self):
        """Shows what changed: values in their fields, pulses on wires, and figures."""
        self.refreshed_at = time.perf_counter()
        stale_ports, self.stale_ports = self.stale_ports, set()
        conditional_items = set()
        changed_items = set()
        for node, port in stale_ports:
            item = self.node_items.get(node)
            has_canvas_input = item and item.figure and item.figure.property("canvasInput")
            if port in node.outputs or (item and item.has_editable_figure) or has_canvas_input:
                self.nodes_to_draw.add(node)
            for element in [node, *self.list_outer_chips(node)]:
                item = self.node_items.get(element)
                if item and node in item.hidden_ports and item.isVisible():
                    conditional_items.add(item)
                if item and (node, port) in item.fields:
                    item.fields[node, port][1](self.read_latest_value(node, port))
                    changed_items.add(item)
        if any(item.has_stale_hidden_ports() for item in conditional_items):
            self.sync_canvas()
        active_wires, self.active_wires = self.active_wires, set()
        for wire in active_wires & self.wire_items.keys():
            self.wire_items[wire].pulse(self.refreshed_at)
            self.flowing.add(self.wire_items[wire])
        nodes_to_draw, self.nodes_to_draw = self.nodes_to_draw, set()
        for node in nodes_to_draw & self.node_items.keys():
            item = self.node_items[node]
            if item.figure:
                self.graph.call(node.draw, item.figure)
                changed_items.add(item)
        failed_elements = {
            element for node, _ in self.graph.copy_failures() for element in (node, *self.list_outer_chips(node))
        }
        for element in failed_elements ^ self.failed_elements:
            if item := self.node_items.get(element):
                item.update()
        self.failed_elements = failed_elements
        if (
            self.inspector is not None
            and self.inspector.isVisible()
            and (self.inspector.node, self.inspector.port) in stale_ports
        ):
            self.inspector.refresh()
        # Each panel hands its changes to the canvas here, so that one paint shows them all.
        for item in changed_items:
            QCoreApplication.sendPostedEvents(item.proxy.widget(), QEvent.Type.UpdateRequest)
        # The dashes step with this refresh when their next step falls before the next refresh.
        if self.flowing and self.flow_timer.remainingTime() <= REFRESH:
            self.flow()

    def flow(self):
        """Moves the dashes on the wires that carry values, and paints those wires again.

        The nodes and their handles keep their paint, as the wires run behind them. The wires
        take a paint of their own, as their many small areas slow the paint of a panel. The
        next step waits longer after dashes that took long to paint.
        """
        now = time.perf_counter()
        wire_items, self.flowing = self.flowing, set()
        for wire_item in wire_items:
            if wire_item.flow(now):
                self.flowing.add(wire_item)
        # A wire whose dashes stop takes a whole paint, with its ends beside the nodes.
        for wire_item in wire_items - self.flowing:
            wire_item.update()
        # The canvas paints its changed items first. Qt loses the place that a moved item left
        # when another paint comes before that one.
        QCoreApplication.sendPostedEvents(self, QEvent.Type.MetaCall)
        for view in self.views():
            viewport = view.viewport()
            if viewport is None:
                continue
            to_view = view.viewportTransform()
            region = QRegion()
            for wire_item in self.flowing:
                bounds = to_view.mapRect(wire_item.sceneBoundingRect()).toAlignedRect()
                region += bounds.adjusted(-PAINT_MARGIN, -PAINT_MARGIN, PAINT_MARGIN, PAINT_MARGIN)
            viewport.repaint(region - self.find_covered_region(view, to_view))
        if self.flowing:
            delay = round(self.dash_paint_seconds * MILLISECONDS_PER_SECOND / FLOW_SHARE)
            self.flow_timer.start(max(FLOW, delay))
        else:
            self.flow_timer.stop()
        self.dash_paint_seconds = 0.0

    def clear(self):
        """Drops references to canvas items before Qt deletes them."""
        self.clearFocus()
        self.flow_timer.stop()
        self.refresh_timer.stop()
        self.flowing.clear()
        self.covered_regions.clear()
        self.wire_items.clear()
        self.leads.clear()
        self.ties.clear()
        self.notes.clear()
        self.unplaced.update((node, item.pos()) for node, item in self.node_items.items())
        self.node_items.clear()
        self.file_previews.clear()
        self.front_item = None
        super().clear()

    def find_covered_region(self, view: QGraphicsView, to_view: QTransform) -> QRegion:
        """Finds the part of a viewport that the nodes and their handles cover.

        The part reaches `PAINT_MARGIN` pixels past each item, as Qt paints an item when the area
        to paint comes that close to it.
        """
        cached = self.covered_regions.get(view)
        if cached is not None and cached[0] == to_view:
            return cached[1]
        region = QRegion()
        for item in self.node_items.values():
            for part in (item, *item.ports.values()):
                if part.isVisible():
                    bounds = to_view.mapRect(part.sceneBoundingRect()).toAlignedRect()
                    region += bounds.adjusted(-PAINT_MARGIN, -PAINT_MARGIN, PAINT_MARGIN, PAINT_MARGIN)
        self.covered_regions[view] = to_view, region
        return region

    def dump(
        self,
        elements: Collection[Element | Note] | None = None,
        level: Chip | None = None,
        folder: str | os.PathLike[str] | None = None,
    ) -> dict:
        """Describes the graph, the chips, and the position and the style of each node and of
        each chip, in a saved graph of JSON data.

        Given nodes, chips, and notes, describes those, everything inside those chips, and the
        wires between the nodes. Each named chip keeps the name of its library configuration.
        Each node, chip, and note inside a described chip has the number of that chip. Given the
        folder of its file, the saved graph names each file below that folder from there.
        """
        kept = self.styles if elements is None else dict.fromkeys(self.expand_chips(elements))
        nodes = [node for node in self.graph.nodes if node in kept]
        chips = [element for element in kept if isinstance(element, Chip)]
        chip_index = {chip: index for index, chip in enumerate(chips)}
        saved_graph = self.graph.dump(nodes, folder)
        named: list[dict[str, object]] = [{"name": chip.name} for chip in chips]
        saved_graph["chips"] = named
        wire_indices = {
            (nodes[source_index], out, nodes[target_index], port): index
            for index, (source_index, out, target_index, port) in enumerate(saved_graph["wires"])
        }
        for tie in self.ties:
            if elements is not None and tie.level not in chip_index and tie.level is not level:
                continue
            if wire_indices.keys() >= tie.wires.keys():
                saved: dict[str, object] = {
                    "position": [tie.x(), tie.y()],
                    "wires": [[wire_indices[wire], order] for wire, order in tie.wires.items()],
                }
                if tie.level in chip_index:
                    saved["chip"] = chip_index[tie.level]
                saved_graph.setdefault("ties", []).append(saved)
        for note in self.notes:
            if elements is None or note in elements or note.level in chip_index:
                saved = {**note.style, "position": [note.x(), note.y()]}
                if note.level in chip_index:
                    saved["chip"] = chip_index[note.level]
                saved_graph.setdefault("notes", []).append(saved)
        described = zip([*nodes, *chips], [*saved_graph["nodes"], *saved_graph["chips"]], strict=True)
        for element, saved in described:
            position = self.find_position(element)
            saved.update(self.styles[element], position=[position.x(), position.y()])
            if self.chips.get(element) in chip_index:
                saved["chip"] = chip_index[self.chips[element]]
        return saved_graph

    def insert(
        self,
        saved_graph: dict,
        shift: QPointF,
        *,
        chip_name: str | None = None,
        folder: str | os.PathLike[str] | None = None,
    ) -> list[Element]:
        """Adds the nodes, the chips, the wires, and the notes that a saved graph holds.

        Each node, chip, and note that the saved graph puts in no chip lands at the level that
        the canvas shows, at its saved position, moved by `shift`. Returns those nodes and chips.
        Given the folder of the file that holds the saved graph, finds the files that the saved
        graph names from there.
        """
        chips = [Chip(saved["name"]) for saved in saved_graph["chips"]]
        offset = QPointF() if chip_name is not None else shift

        def locate(saved: dict) -> tuple[Chip | None, QPointF]:
            x, y = saved["position"]
            if not all(isinstance(coordinate, int | float) and isfinite(coordinate) for coordinate in (x, y)):
                raise ValueError("Canvas positions require two finite coordinates.")
            point = QPointF(x, y)
            if "chip" not in saved:
                return self.level, point + offset
            index = saved["chip"]
            if type(index) is not int or not 0 <= index < len(chips):
                raise ValueError("Invalid chip index.")
            return chips[index], point

        records = [*saved_graph["nodes"], *saved_graph["chips"]]
        places = [locate(saved) for saved in records]
        parents = places[len(saved_graph["nodes"]) :]
        hierarchy = {chip: (parent,) for chip, (parent, _) in zip(chips, parents, strict=True)}
        TopologicalSorter(hierarchy).prepare()
        ties = []
        for saved in saved_graph.get("ties", []):
            level, position = locate(saved)
            lanes = {}
            for wire_index, order in saved["wires"]:
                if type(wire_index) is not int or not 0 <= wire_index < len(saved_graph["wires"]):
                    raise ValueError("Invalid wire index in zip tie.")
                if type(order) is not int or order < 0:
                    raise ValueError("Invalid zip tie order.")
                lanes[wire_index] = order
            if len(lanes) <= 1:
                raise ValueError("A zip tie requires at least two wires.")
            ties.append((level, position, lanes))
        notes = []
        for saved in saved_graph.get("notes", []):
            if not saved["text"]:
                raise ValueError("A note requires text.")
            notes.append((*locate(saved), {key: saved[key] for key in NOTE}))
        first_node = len(self.graph.nodes)
        existing = set(self.styles)
        first_tie = len(self.ties)
        first_note = len(self.notes)
        front = self.front_item
        selected = self.selectedItems()
        is_outermost = self.begin()
        try:
            nodes = self.graph.load(saved_graph, chain.from_iterable(self.plugins.values()), folder)
            elements = [*nodes, *chips]
            roots = []
            for element, saved, (parent, position) in zip(elements, records, places, strict=True):
                self.styles[element] = {key: saved[key] for key in STYLE_FIELDS if key in saved}
                if parent is not None:
                    self.chips[element] = parent
                self.unplaced[element] = position
                if "chip" not in saved:
                    roots.append(element)
            self.arrange(self.level)
            wires = [
                (nodes[source_index], out, nodes[target_index], port)
                for source_index, out, target_index, port in saved_graph["wires"]
            ]
            for level, position, lanes in ties:
                tie = ZipTie(self, position, level, {wires[wire_index]: order for wire_index, order in lanes.items()})
                self.ties.append(tie)
                self.addItem(tie)
            for level, position, style in notes:
                note = Note(self, position, level, style)
                self.notes.append(note)
                self.addItem(note)
            if chip_name is not None:
                loose = [note for note in self.notes[first_note:] if note.level is self.level]
                chip = self.create_chip(roots, chip_name, loose)
                self.node_items[chip].setPos(shift)
                return [chip]
            self.sync_canvas()
        except Exception:
            self.graph.remove(*self.graph.nodes[first_node:])
            for tie in self.ties[first_tie:]:
                self.remove_tie(tie)
            for note in self.notes[first_note:]:
                self.remove_note(note)
            for element in self.styles.keys() - existing:
                if item := self.node_items.pop(element, None):
                    self.removeItem(item)
                self.unplaced.pop(element, None)
                self.chips.pop(element, None)
                del self.styles[element]
            self.front_item = front
            if front is not None:
                front.setZValue(FRONT_NODE_LAYER)
            for item in selected:
                item.setSelected(True)
            self.sync_canvas()
            raise
        finally:
            if is_outermost:
                self.commit()
        self.edited.emit()
        return roots

    @classmethod
    def load(
        cls,
        plugins: Mapping[str, Sequence[type[ld.Node]]],
        saved_graph: dict,
        folder: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Builds a complete scene before the window adopts it. The scene has no edit to undo."""
        scene = cls(plugins)
        try:
            scene.insert(saved_graph, QPointF(), folder=folder)
        except Exception:
            scene.deleteLater()
            raise
        scene.undos.clear()
        return scene

    def copy(self):
        """Puts the saved graph of the selected nodes and notes, and of the wires between the
        nodes, on the clipboard, as JSON text.
        """
        picked = [*self.list_selected_nodes(), *self.list_selected_notes()]
        text = json.dumps(self.dump(picked, self.level))
        clipboard = QApplication.clipboard()
        if clipboard is None:
            return
        clipboard.setText(text)

    def cut(self):
        self.copy()
        self.delete()

    def duplicate(self):
        """Adds a copy of the selected nodes and notes, and leaves the clipboard as it is."""
        picked = [*self.list_selected_nodes(), *self.list_selected_notes()]
        self.paste(json.dumps(self.dump(picked, self.level)))

    def select_all(self):
        for item in [*self.node_items.values(), *self.notes]:
            item.setSelected(item.isVisible())

    def paste(self, text: str | None = None):
        """Adds the nodes and the notes that the clipboard describes, two grid steps down and
        right, and selects them. Given the JSON text of a saved graph, adds what it holds.
        """
        if text is None:
            clipboard = QApplication.clipboard()
            if clipboard is None:
                return
            text = clipboard.text()
        try:
            saved_graph = json.loads(text)
        except ValueError:
            return
        if not isinstance(saved_graph, dict) or "nodes" not in saved_graph:
            return
        first_note = len(self.notes)
        try:
            copies = self.insert(saved_graph, QPointF(2 * GRID, 2 * GRID))
        except Exception as error:
            log.exception("Could not paste the selection")
            self.failed.emit(f"Could not paste the selection: {error}")
            return
        self.clearSelection()
        for node in copies:
            self.node_items[node].setSelected(True)
        for note in self.notes[first_note:]:
            note.setSelected(True)

    def drawBackground(self, painter: QPainter | None, rect: QRectF):
        if painter is None:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, on=False)
        painter.fillRect(rect, QColor(BACKGROUND_COLOR))
        painter.setPen(QPen(QColor(GRID_COLOR), 0))
        left, top = int(rect.left()) // GRID * GRID, int(rect.top()) // GRID * GRID
        across = range(left, int(rect.right()) + 1, GRID)
        down = range(top, int(rect.bottom()) + 1, GRID)
        painter.drawLines(
            [QLineF(x, rect.top(), x, rect.bottom()) for x in across]
            + [QLineF(rect.left(), y, rect.right(), y) for y in down]
        )

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent | None):
        """Puts the node under the press in front of the other nodes.

        What the user drags until the release moves or resizes as one edit.
        """
        if event is None:
            return
        hits = (item for item in self.items(event.scenePos()) if isinstance(item, NodeItem))
        if hit := next(hits, None):
            self.bring_to_front(hit)
        if event.button() == Qt.MouseButton.LeftButton:
            # A press whose release went elsewhere left its edit open.
            if self.is_dragging:
                self.commit()
            self.is_dragging = self.begin()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent | None):
        """Draws the wires of the dragged items once, after Qt moves each of them."""
        if event is None:
            return
        self.moving = set()
        try:
            super().mouseMoveEvent(event)
        finally:
            moved, self.moving = self.moving, None
        if moved:
            self.retrace(*moved)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent | None):
        if event is None:
            return
        super().mouseReleaseEvent(event)
        if self.is_dragging and event.button() == Qt.MouseButton.LeftButton:
            self.is_dragging = False
            self.commit()

    def mouseDoubleClickEvent(self, event: QGraphicsSceneMouseEvent | None):
        if event is None:
            return
        if event.button() == Qt.MouseButton.LeftButton and (port := self.find_port_at(event.scenePos())):
            event.accept()
            self.inspect(port.node, port.name, event.screenPos())
        else:
            super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event: QGraphicsSceneContextMenuEvent | None):
        """Toggles the lock of the port whose handle is under the pointer.

        On the header of a node, shows the menu of the node. On the background, shows the menu
        that adds a node.
        """
        if event is None:
            return
        position = event.scenePos()
        top = self.itemAt(position, QTransform())
        if isinstance(top, Port):
            with self.edit():
                top.node.locked = top.node.locked ^ {top.name}
            self.sync_canvas()
            self.update()
            self.edited.emit()
            event.accept()
            return
        hits = (item for item in self.items(position) if isinstance(item, NodeItem))
        hit = next(hits, None)
        if hit and hit.header.contains(hit.mapFromScene(position)):
            hit.offer(event.screenPos())
        elif top:
            super().contextMenuEvent(event)
        else:
            menu = QMenu()
            self.fill(menu, is_default=True)
            menu.addSeparator()
            self.fill(menu, is_default=False)
            if action := menu.exec(event.screenPos()):
                self.add(action.data(), position)

    def keyPressEvent(self, event: QKeyEvent | None):
        if event is None:
            return
        super().keyPressEvent(event)
        if event.isAccepted():
            return
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete()
        elif event.keyCombination() == DUPLICATE[0]:
            self.duplicate()
        elif event.key() == Qt.Key.Key_Escape and self.level:
            self.enter(None)
        else:
            keys = QKeySequence.StandardKey
            actions = {
                keys.Undo: self.undo,
                keys.Redo: self.redo,
                keys.Copy: self.copy,
                keys.Cut: self.cut,
                keys.Paste: self.paste,
                keys.SelectAll: self.select_all,
            }
            for key, action in actions.items():
                if event.matches(key):
                    action()
                    break


def find_partner_port(
    candidate: ld.Node | type[ld.Node], port: Port, wire_type: ld.DataType, hidden: Collection[str] = ()
) -> str | None:
    """Names the first available port of a node or class that agrees with a wire.

    `wire_type` is the type that the port sends, or the type that it takes.
    """
    if isinstance(candidate, ld.Node):
        ports = candidate.inputs if port.is_output else candidate.outputs
    else:
        ports = {}
        for name, declared in candidate.ports.items():
            if isinstance(declared, ld.Stack):
                ports.update(
                    (ld.Graph.format_stack_port(name, 0, inner), inner_port)
                    for inner, inner_port in declared.ports.items()
                )
            else:
                ports[name] = declared
    for name, other in ports.items():
        if name in hidden:
            continue
        if port.is_output and isinstance(other, ld.In) and not other.beside and other.type.can_accept(wire_type):
            return name
        if not port.is_output and isinstance(other, ld.Out):
            carried_type = candidate.graph.resolve(candidate, name) if isinstance(candidate, ld.Node) else other.type
            if wire_type.can_accept(carried_type):
                return name
    return None
