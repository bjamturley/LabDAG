"""The canvas: the items of a graph, the edits of the user, and undo."""

import json
import logging
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
from graphlib import TopologicalSorter
from itertools import chain
from math import isfinite
from pathlib import Path as FilePath

from PyQt6.QtCore import (
    QCoreApplication,
    QEvent,
    QLineF,
    QMimeDatabase,
    QObject,
    QPointF,
    QRectF,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QKeySequence,
    QPainter,
    QPen,
    QRegion,
    QTransform,
)
from PyQt6.QtWidgets import (
    QApplication,
    QGraphicsScene,
    QLineEdit,
    QMenu,
    QToolTip,
)

from labdag.graph import (
    Any,
    Failure,
    FileInput,
    Graph,
    In,
    Node,
    Out,
    Stack,
    value_type,
)
from labdag.loader import ORDER
from labdag.preview import form
from labdag.ui.chips import Chip, chip_file, configurations, store
from labdag.ui.items import NOTE, PORT_RADIUS, NodeItem, Note, Port, title
from labdag.ui.widgets import Inspector, Viewer
from labdag.wires import Wire, ZipTie

log = logging.getLogger(__name__)

GRID = 25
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
# The number of edits that the canvas takes back.
UNDOS = 100
# The opacity of a handle that takes no link with the wire that the user drags.
DIM = 0.25
# The keys that add a copy of the selected nodes.
DUPLICATE = QKeySequence("Ctrl+D")
# The seconds within which a new value of one input joins the edit before it.
MERGE = 1
# The value of a part of the canvas on the side of an edit that lacks the part.
ABSENT = object()
# The parts of the look of a node or a chip that a saved graph keeps.
LOOK = ("title", "color", "size", "minimized", "flipped")


def differences(before: dict, after: dict) -> dict:
    """Lists the parts that differ between two states of the canvas, with both values of each."""
    changes = {}
    for key in before | after:
        old, new = before.get(key, ABSENT), after.get(key, ABSENT)
        # An input holds the same object while its value stays.
        if (old is not new) if key[1] == "value" else (old != new):
            changes[key] = old, new
    return changes


class WakeSignal(QObject):
    """Carries worker notifications until the last worker releases the graph."""

    requested = pyqtSignal()


class Scene(QGraphicsScene):
    """Shows a graph as node items and wires, and edits it.

    A right click on the background adds a node. A right click on the header of a node renames
    or colors it. Delete or Backspace removes the selected nodes. Ctrl+Z takes back the latest
    edit, and Ctrl+Shift+Z makes it again. Ctrl+C copies the selected nodes, with the links
    between them, to the clipboard, Ctrl+X cuts them, Ctrl+V adds the copies, and Ctrl+D adds
    copies at once. Ctrl+A selects everything at the level.

    A chip holds nodes and chips, and has an item as a node has. The canvas shows one level:
    the nodes and the chips that no chip holds, or those that one chip holds. The graph itself
    has no levels, so a link joins two nodes at any level. What the scene does to a node, it
    does to a chip with everything inside it.
    Escape returns from the inside of a chip to the top level.

    A note is a text that labels one level of the canvas. The selected notes copy, leave,
    and move into a new chip with the selected nodes.
    """

    edited = pyqtSignal()
    # Carries the reason when the scene refuses what the user asks.
    failed = pyqtSignal(str)
    # Tells that the canvas shows another level.
    entered = pyqtSignal()
    # Carries the port and the place of a new wire that the user let go on the background.
    released = pyqtSignal(object, QPointF)

    def __init__(self, plugins):
        super().__init__(-10000, -10000, 20000, 20000)
        self.plugins = plugins
        # The node and the input that take a dropped file, by its suffix or its media category,
        # or by the file that a folder holds. A test of the path comes before those.
        self.file_nodes = {}
        self.folder_nodes = {}
        self.file_tests = []
        for cls in chain.from_iterable(plugins.values()):
            for name, port in cls.ports.items():
                if isinstance(port, In) and port.drop_files:
                    folders = isinstance(port, FileInput) and port.directory
                    targets = self.folder_nodes if folders else self.file_nodes
                    for match in port.drop_files:
                        if callable(match):
                            self.file_tests.append((match, (cls, name)))
                        else:
                            targets[match] = cls, name
        self.file_previews = []
        self.graph = Graph(
            self.wake,
            lambda node, port: self.notice(self.stale, (node, port)),
            lambda link: self.notice(self.lit, link),
            lambda node: self.notice(self.drawn, node),
            self.report,
            edited=self.edited.emit,
        )
        self.destroyed.connect(self.graph.close)
        self.wake_signal = WakeSignal()
        self.wake_signal.requested.connect(self.run, Qt.ConnectionType.QueuedConnection)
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
        # The notes that have text, at every level.
        self.notes = []
        self.focusItemChanged.connect(self.finish_note)
        # The wires that lead from the ports on the canvas to nodes outside the level.
        self.leads = []
        # The ports whose values changed since the canvas last showed them.
        self.stale = set()
        # The links that carried a value since the canvas last showed them.
        self.lit = set()
        # The nodes that updated since the canvas last drew their figures.
        self.drawn = set()
        # The nodes whose latest work failed, and the chips around them.
        self.troubled = set()
        # The popup that shows the value of a port, once the user opened it.
        self.inspector = None
        # The parts that each edit changed, with the value of each before and after, latest
        # last, and the same for each edit that `undo` took back.
        self.undos = []
        self.redos = []
        # The state at the start of the edit in progress.
        self.before = None
        # Whether a press of the mouse started that edit, which its release ends.
        self.dragging = False
        # The time of the latest value that the user gave an input.
        self.sent_at = 0.0
        # The time of the latest refresh, and the timer that runs the next one.
        self.refreshed = 0.0
        self.refresher = QTimer(self, singleShot=True, timeout=self.refresh)
        # The wires whose dashes run, and the timer that moves the dashes.
        self.flowing = set()
        self.flows = QTimer(self, singleShot=True, timeout=self.flow)
        # The seconds that the dashes took to paint since their latest step.
        self.stroked = 0.0
        # The part of each viewport that the nodes and their handles cover, with its transform.
        self.covers = {}

    def wake(self):
        """Asks for one call of `run`, from any thread."""
        if not self.waking.is_set():
            self.waking.set()
            self.wake_signal.requested.emit()

    def run(self):
        """Runs the graph for a slice of time, then lets the window handle its own events."""
        self.waking.clear()
        self.graph.flush(SLICE)

    def notice(self, changes, change):
        """Keeps a change that the graph reports for the refresh that shows it."""
        changes.add(change)
        self.refresh_soon()

    def refresh_soon(self):
        """Asks for a refresh, at once or `REFRESH` milliseconds after the latest one."""
        if not self.refresher.isActive():
            since = (time.perf_counter() - self.refreshed) * 1000
            self.refresher.start(max(0, round(REFRESH - since)))

    def report(self, message):
        """Shows a failure. The message of a node's failure starts with the title of the node."""
        text = str(message)
        if isinstance(message, Failure):
            text = self.title(message.node) + text.removeprefix(type(message.node).__name__)
            self.refresh_soon()
        self.failed.emit(text)

    def latest(self, node, port):
        """Gives the value that the tooltip and inspector may show for a port."""
        return node.values.get(port, node.sent.get(port))

    def carried(self, node, port):
        """Names the type of the latest value of a port, or the type that the port carries."""
        kind = self.graph.resolve(node, port)
        if kind == Any or kind.is_union:
            return value_type(self.latest(node, port), kind)
        return kind

    def inspect(self, node, port, position):
        """Opens the popup that shows the latest value of a port, at a place on the screen."""
        if self.inspector is None:
            self.inspector = Inspector(self.views()[0])
        self.inspector.open(self, node, port, position)

    def offered(self, port):
        """Names the type that a handle sends, or the type that it takes."""
        if port.is_output:
            return self.graph.resolve(port.node, port.name)
        return port.node.inputs[port.name].type

    def fits(self, a, b) -> bool:
        """Tells whether two handles of different nodes agree for a link."""
        if a.is_output == b.is_output or a.node is b.node:
            return False
        source, target = (a, b) if a.is_output else (b, a)
        return self.offered(target).accepts(self.offered(source))

    def highlight(self, origin):
        """Dims the handles that take no link with a handle. Without one, shows them all."""
        for item in self.node_items.values():
            for port in item.ports.values():
                clear = origin is None or port is origin or self.fits(origin, port)
                port.setOpacity(1 if clear else DIM)

    def port_at(self, position):
        """Returns the port under the pointer or the source of the wire there."""
        item = self.itemAt(position, QTransform())
        port = item.source if isinstance(item, Wire) else item
        return port if isinstance(port, Port) else None

    def helpEvent(self, event):
        """Names the type and the latest value of the port or the wire under the pointer."""
        port = self.port_at(event.scenePos())
        if port is None:
            super().helpEvent(event)
            return
        value = self.latest(port.node, port.name)
        kind = self.carried(port.node, port.name).name
        hint = "Double-click to inspect"
        QToolTip.showText(
            event.screenPos(),
            f"{kind}\n{hint}" if value is None else f"{kind}: {form(value)}\n{hint}",
        )

    def grid(self, point):
        """Moves a point to the grid while the scene snaps."""
        if not self.snap:
            return point
        return QPointF(round(point.x() / GRID) * GRID, round(point.y() / GRID) * GRID)

    def add(self, cls, position, *, centered=False, wire=None):
        node = self.graph.create(cls)
        links = []
        if wire is not None:
            name = partner(node, wire, self.offered(wire), self.hidden(node))
            if name is None:
                self.failed.emit(f"{title(cls)} has no visible port that takes this wire.")
                return None
            origin, target = (wire.node, wire.name), (node, name)
            links.append((*origin, *target) if wire.is_output else (*target, *origin))
        with self.edit():
            try:
                self.graph.readmit([node], links)
            except ValueError as error:
                self.failed.emit(str(error))
                return None
            self.hold(node)
            self.place(node, self.grid(position))
            if centered:
                item = self.node_items[node]
                item.setPos(position - item.boundingRect().center())
        self.rewire()
        self.edited.emit()
        return node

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
        if isinstance(thing, Chip):
            named = thing.name or "Chip"
        else:
            named = getattr(thing, "TITLE", None) or title(type(thing))
        return self.appearance(thing).get("title", named)

    def rename(self, thing, text):
        with self.edit():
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

    def hidden(self, node) -> frozenset[str]:
        """Names the ports that a node hides. A node whose answer fails hides none."""
        return frozenset(self.graph.call(node.hidden_ports) or ())

    def exposed(self, chip) -> list[tuple[Node, str]]:
        """Lists the ports that a chip shows, in the order of the nodes inside it.

        A chip shows each port that has a handle on its node, and that has no link or has a
        link to a node outside the chip.
        """
        inside = self.members(chip)
        members = set(inside)
        exposed = []
        for node in inside:
            hidden = self.hidden(node)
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

    def selected_notes(self):
        return [item for item in self.selectedItems() if isinstance(item, Note)]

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
        """Moves the selected nodes, chips, and notes into a new chip, which takes their place."""
        nodes = self.selected_nodes()
        frame = QRectF()
        for node in nodes:
            frame |= self.node_items[node].sceneBoundingRect()
        with self.edit():
            chip = self.pack(nodes, None, self.selected_notes())
            size = self.node_items[chip].boundingRect().size()
            self.node_items[chip].setPos(frame.center() - QPointF(size.width(), size.height()) / 2)

    def pack(self, things, name, notes=()) -> Chip:
        """Moves nodes, chips, and notes on the canvas into a new chip of a name.

        Selects the chip.
        """
        chip = Chip(name)
        with self.edit():
            self.hold(chip)
            contents = set(self.within(things))
            for tie in self.ties:
                if tie.level is self.level and all(
                    s in contents and t in contents for s, _, t, _ in tie.links
                ):
                    tie.level = chip
            for note in notes:
                note.level = chip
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
        """Gives an input the value that the user chose.

        A value that follows another of the same input within a moment joins its edit.
        """
        key = node, "value", port
        now = time.monotonic()
        latest = self.undos[-1] if self.undos and not self.redos else {}
        if self.before is not None:
            # The mouse release records the value that the control committed.
            if not self.graph.deliver(node, port, value):
                return
        else:
            if latest.keys() == {key} and now - self.sent_at < MERGE:
                latest[key] = latest[key][0], value
            else:
                self.record({key: (node.values[port], value)})
            self.graph.send(node, port, value)
        self.sent_at = now
        self.edited.emit()

    def select_file(self, node, port, path):
        """Loads the selected file and reports a read error in the editor."""
        try:
            with self.edit():
                self.graph.set_file(node, port, path)
        except ValueError as error:
            self.failed.emit(str(error))
            self.notice(self.stale, (node, port))
        else:
            if node.inputs[port].type.is_union:
                self.rewire()
            self.edited.emit()

    def save(self, chip, name, display_name=None):
        """Save this chip's contents to the library under the given name."""
        self.graph.flush(through_current=True)
        held = [thing for thing, holder in self.chips.items() if holder is chip]
        held += [note for note in self.notes if note.level is chip]
        style = self.chip_styles.get(name, {}).copy()
        if display_name is not None and display_name != name:
            style["title"] = display_name
        if name not in self.chip_styles and (color := self.appearance(chip).get("color")):
            style["color"] = color
        try:
            path = chip_file(name)
            data = self.dump(held, chip, folder=path.parent)
            if style:
                data["appearance"] = style
            store(path, data)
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
            path = chip_file(name)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.insert(data, position, chip_name=name, folder=path.parent)
        except Exception as error:
            log.exception("Chip %s failed to load", name)
            self.failed.emit(f"{name} did not load: {error}")

    def state(self) -> dict:
        """Describes each part of the canvas that an edit changes.

        The parts are the look, the place, and the chip of each node and of each chip, the
        stacks, the files, the locks, and the own value of each unwired input of each node,
        the links, the ties, and the notes.
        """
        ties = {tie: (dict(tie.links), tie.x(), tie.y(), tie.level) for tie in self.ties}
        notes = {note: (dict(note.look), note.x(), note.y(), note.level) for note in self.notes}
        state = {
            (None, "links"): tuple(self.graph.links),
            (None, "ties"): ties,
            (None, "notes"): notes,
        }
        for thing, look in self.looks.items():
            position = self.position(thing)
            state[thing, "look"] = dict(look)
            state[thing, "place"] = position.x(), position.y()
            state[thing, "chip"] = self.chips.get(thing)
            if isinstance(thing, Chip):
                state[thing, "name"] = thing.name
                continue
            state[thing, "stacks"] = {name: tuple(keys) for name, keys in thing.stacks.items()}
            state[thing, "files"] = dict(thing.files)
            state[thing, "locked"] = frozenset(thing.locked)
            for port, value in thing.values.items():
                if port not in thing.files and not self.graph.sources(thing, port):
                    state[thing, "value", port] = value
        return state

    def begin(self) -> bool:
        """Starts an edit that `commit` ends. Returns False inside another edit, which it joins."""
        if self.before is not None:
            return False
        self.before = self.state()
        return True

    def commit(self):
        """Ends an edit and keeps what it changed, for `undo`."""
        self.prune_ties()
        before, self.before = self.before, None
        self.record(differences(before, self.state()))

    @contextmanager
    def edit(self):
        """Keeps what the edit inside changes, for `undo`."""
        outermost = self.begin()
        try:
            yield
        finally:
            if outermost:
                self.commit()

    def record(self, changes):
        """Keeps the parts that an edit changed, with the value of each before and after."""
        if changes:
            self.undos.append(changes)
            del self.undos[:-UNDOS]
            self.redos.clear()

    def undo(self):
        """Takes back the latest edit."""
        if self.undos and self.before is None:
            self.redos.append(self.undos.pop())
            self.restore(self.redos[-1], 0)

    def redo(self):
        """Makes the edit that `undo` took back last."""
        if self.redos and self.before is None:
            self.undos.append(self.redos.pop())
            self.restore(self.undos[-1], 1)

    def restore(self, changes, side):
        """Gives each part that an edit changed the value it had before or after the edit.

        A node or a chip that this side lacks leaves the canvas, and one that it has returns,
        selected. The links stay as they are, with a message, if those of this side close a
        loop or join ports whose types disagree by now.
        """
        target = {key: values[side] for key, values in changes.items()}
        looks = {key[0]: look for key, look in target.items() if key[1] == "look"}
        self.discard([thing for thing, look in looks.items() if look is ABSENT])
        returned = [
            thing for thing, look in looks.items() if look is not ABSENT and thing not in self.looks
        ]
        self.graph.readmit([thing for thing in returned if isinstance(thing, Node)], [])
        for thing in returned:
            self.looks[thing] = {}
        # A node that returns kept its stacks, its files, its locks, and its values.
        kept = {
            key: value
            for key, value in target.items()
            if value is not ABSENT and key[0] in self.looks
        }
        # The things whose items no longer show them.
        rebuilt = set(returned)
        for (node, part, *_), stacks in kept.items():
            if part == "stacks" and node not in returned:
                self.restack(node, stacks)
                rebuilt.add(node)
        if (None, "links") in target:
            links, others = list(target[None, "links"]), changes[None, "links"][1 - side]
            if tuple(self.graph.links) != others:
                # Links changed since the edit. They stay, but for those that the edit made.
                links = [link for link in self.graph.links if link in links or link not in others]
                links += [link for link in target[None, "links"] if link not in links]
            try:
                self.graph.adopt(links)
            except ValueError as error:
                self.failed.emit(str(error))
        for (thing, part, *port), value in kept.items():
            if part == "place":
                if thing in self.node_items:
                    self.node_items[thing].setPos(*value)
                else:
                    self.unplaced[thing] = QPointF(*value)
            elif part == "look":
                self.looks[thing] = dict(value)
                rebuilt.add(thing)
            elif part == "name":
                thing.name = value
                rebuilt.add(thing)
            elif part == "chip":
                self.chips.pop(thing, None)
                if value is not None:
                    self.chips[thing] = value
            elif thing in returned:
                continue
            elif part == "files":
                self.refile(thing, value)
            elif part == "locked":
                thing.locked = set(value)
            elif part == "value" and port[0] in thing.inputs and not thing.wired(port[0]):
                self.graph.send(thing, port[0], value)
        if (None, "ties") in target:
            ties = target[None, "ties"]
            for tie in self.ties:
                if tie not in ties:
                    self.removeItem(tie)
            for tie, (links, x, y, level) in ties.items():
                tie.links, tie.level = dict(links), level
                tie.setPos(x, y)
                tie.resize()
                if tie.scene() is not self:
                    self.addItem(tie)
            self.ties = list(ties)
        if (None, "notes") in target:
            notes = target[None, "notes"]
            for note in self.notes:
                if note not in notes:
                    self.removeItem(note)
            for note, (look, x, y, level) in notes.items():
                note.look, note.level = dict(look), level
                note.setPlainText(look["text"])
                note.dress()
                note.setPos(x, y)
                if note.scene() is not self:
                    self.addItem(note)
            self.notes = list(notes)
        if self.level is not None and self.level not in self.looks:
            self.enter(None)
        for thing in rebuilt:
            if item := self.node_items.pop(thing, None):
                self.unplaced[thing] = item.pos()
                self.removeItem(item)
        self.front_item = None
        self.arrange(self.level)
        self.clearSelection()
        for thing, item in self.node_items.items():
            item.setVisible(self.chips.get(thing) is self.level)
            item.setSelected(thing in returned and item.isVisible())
        self.rewire()
        self.edited.emit()

    def restack(self, node, stacks):
        """Gives the stacks of a node the entries of a state, in order."""
        for stack, keys in stacks.items():
            for key in keys:
                if key not in node.stacks[stack]:
                    self.graph.push(node, stack, key)
            for key in [key for key in node.stacks[stack] if key not in keys]:
                self.graph.pop(node, stack, key)
            for place, key in enumerate(keys):
                self.graph.move(node, stack, key, place)

    def refile(self, node, files):
        """Gives the inputs of a node the file selections of a state."""
        for port in node.files.keys() - files.keys():
            if node.wired(port):
                del node.files[port]
            else:
                self.graph.set_file(node, port, "")
        for port, path in files.items():
            if node.files.get(port) != path:
                node.files[port] = path
                if not node.wired(port):
                    self.graph.restore_file(node, port)

    def discard(self, things):
        """Takes nodes and chips off the canvas, with the links of the nodes.

        The notes inside the chips leave with them.
        """
        self.graph.remove(*(thing for thing in things if isinstance(thing, Node)))
        for thing in things:
            del self.looks[thing]
            self.chips.pop(thing, None)
            self.unplaced.pop(thing, None)
            if item := self.node_items.pop(thing, None):
                if item is self.front_item:
                    self.front_item = None
                self.removeItem(item)
        for note in [note for note in self.notes if note.level in things]:
            self.remove_note(note)

    def delete(self):
        """Removes the selected nodes, their links, and the selected ties and notes."""
        things = self.within(self.selected_nodes())
        ties = [item for item in self.selectedItems() if isinstance(item, ZipTie)]
        notes = self.selected_notes()
        if not things and not ties and not notes:
            return
        with self.edit():
            try:
                self.discard(things)
            except ValueError as error:
                self.failed.emit(str(error))
                return
            for tie in ties:
                self.remove_tie(tie)
            for note in notes:
                self.remove_note(note)
        self.rewire()
        self.edited.emit()

    def push(self, node, stack):
        with self.edit():
            self.graph.push(node, stack)
        self.rebuild_later(node)

    def pop(self, node, stack, key):
        """Removes a stack entry with its links."""
        with self.edit():
            self.graph.pop(node, stack, key)
        self.rebuild_later(node)

    def move(self, node, stack, key, place):
        with self.edit():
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
                    label = name.capitalize() if name.islower() else name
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
            with self.edit():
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
        Shows the notes of the level.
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
        self.flowing.clear()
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
        self.prune_ties()
        for tie in self.ties:
            tie.setVisible(tie.level is self.level and not self.wires.keys().isdisjoint(tie.links))
        for note in self.notes:
            note.setVisible(note.level is self.level)
        self.trace()

    def prune_ties(self):
        """Takes the links that the graph lost off each tie. A tie needs two links to stay."""
        live = set(self.graph.links)
        for tie in self.ties.copy():
            if not live.issuperset(tie.links):
                tie.links = {link: order for link, order in tie.links.items() if link in live}
                if len(tie.links) < 2:
                    self.remove_tie(tie)
                else:
                    tie.resize()

    def remove_tie(self, tie):
        self.ties.remove(tie)
        self.removeItem(tie)

    def tie_wires(self, hits):
        if len(hits) < 2:
            return
        lanes = sorted(hits, key=lambda link: (hits[link][1].y(), hits[link][1].x()))
        position = (hits[lanes[0]][1] + hits[lanes[-1]][1]) / 2
        links = {link: hits[link][0] for link in lanes}
        with self.edit():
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
        self.covers.clear()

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

    def note(self, position):
        """Adds a note at a place, and opens it for its text."""
        self.clearSelection()
        note = Note(self.grid(position), self.level, dict(NOTE))
        self.addItem(note)
        note.edit()

    def finish_note(self, _, left, reason):
        """Ends the edit of the note that lost the focus, and keeps its text.

        A note joins the canvas with its first text, and leaves the canvas without text.
        """
        if not isinstance(left, Note) or reason == Qt.FocusReason.PopupFocusReason:
            return
        text = left.finish()
        if text == left.look["text"]:
            if not text:
                self.removeItem(left)
            return
        with self.edit():
            left.look["text"] = text
            if not text:
                self.remove_note(left)
            elif left not in self.notes:
                self.notes.append(left)
        self.edited.emit()

    def remove_note(self, note):
        self.notes.remove(note)
        self.removeItem(note)

    def refresh(self):
        """Shows what changed: values in their fields, pulses on wires, and figures."""
        self.refreshed = time.perf_counter()
        stale, self.stale = self.stale, set()
        conditional = set()
        shown = set()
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
                    shown.add(item)
        if any(item.visibility_changed() for item in conditional):
            self.rewire()
        lit, self.lit = self.lit, set()
        for link in lit & self.wires.keys():
            self.wires[link].pulse(self.refreshed)
            self.flowing.add(self.wires[link])
        drawn, self.drawn = self.drawn, set()
        for node in drawn & self.node_items.keys():
            item = self.node_items[node]
            if item.figure:
                self.graph.call(node.draw, item.figure)
                shown.add(item)
        troubled = {thing for node, _ in self.graph.failing for thing in (node, *self.path(node))}
        for thing in troubled ^ self.troubled:
            if item := self.node_items.get(thing):
                item.update()
        self.troubled = troubled
        if (
            self.inspector is not None
            and self.inspector.isVisible()
            and (self.inspector.node, self.inspector.port) in stale
        ):
            self.inspector.refresh()
        # Each panel hands its changes to the canvas now, so that one paint shows them all.
        for item in shown:
            QCoreApplication.sendPostedEvents(item.proxy.widget(), QEvent.Type.UpdateRequest)
        # The dashes step with this refresh when their next step falls before the next refresh.
        if self.flowing and self.flows.remainingTime() <= REFRESH:
            self.flow()

    def flow(self):
        """Moves the dashes on the wires that carry values, and paints those wires again.

        The nodes and their handles keep their paint, as the wires run behind them. The wires
        take a paint of their own, as their many small areas slow the paint of a panel. The
        next step waits longer after dashes that took long to paint.
        """
        now = time.perf_counter()
        wires = self.flowing
        self.flowing = {wire for wire in wires if wire.flow(now)}
        # A wire whose dashes stop takes a whole paint, with its ends beside the nodes.
        for wire in wires - self.flowing:
            wire.update()
        # The canvas paints its changed items first. Qt loses the place that a moved item left
        # when another paint comes before that one.
        QCoreApplication.sendPostedEvents(self, QEvent.Type.MetaCall)
        for view in self.views():
            to_view = view.viewportTransform()
            region = QRegion()
            for wire in self.flowing:
                bounds = to_view.mapRect(wire.sceneBoundingRect()).toAlignedRect()
                region += bounds.adjusted(-2, -2, 2, 2)
            view.viewport().repaint(region - self.cover(view, to_view))
        if self.flowing:
            self.flows.start(max(FLOW, round(self.stroked * 1000 / FLOW_SHARE)))
        else:
            self.flows.stop()
        self.stroked = 0.0

    def clear(self):
        """Drops references to canvas items before Qt deletes them."""
        self.clearFocus()
        self.flows.stop()
        self.refresher.stop()
        self.flowing.clear()
        self.covers.clear()
        self.wires.clear()
        self.leads.clear()
        self.ties.clear()
        self.notes.clear()
        self.unplaced.update((node, item.pos()) for node, item in self.node_items.items())
        self.node_items.clear()
        self.file_previews.clear()
        self.front_item = None
        super().clear()

    def cover(self, view, to_view):
        """Finds the part of a viewport that the nodes and their handles cover.

        Qt paints an item when the area to paint comes within two pixels of it, so the part
        reaches two pixels past each item.
        """
        transform, region = self.covers.get(view, (None, None))
        if transform != to_view:
            region = QRegion()
            for item in self.node_items.values():
                for part in (item, *item.ports.values()):
                    if part.isVisible():
                        bounds = to_view.mapRect(part.sceneBoundingRect()).toAlignedRect()
                        region += bounds.adjusted(-2, -2, 2, 2)
            self.covers[view] = to_view, region
        return region

    def dump(self, things=None, level=None, folder=None) -> dict:
        """Describes the graph, the chips, and the position and the look of each node and of
        each chip, as JSON data.

        Given nodes, chips, and notes, describes those, everything inside those chips, and the
        links between the nodes. Each named chip keeps the name of its library configuration.
        Each node, chip, and note inside a described chip has the number of that chip. Given the
        folder of its file, the description names each file below that folder from there.
        """
        kept = self.looks if things is None else dict.fromkeys(self.within(things))
        nodes = [node for node in self.graph.nodes if node in kept]
        chips = [thing for thing in kept if isinstance(thing, Chip)]
        chip_index = {chip: index for index, chip in enumerate(chips)}
        data = self.graph.dump(nodes, folder)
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
        for note in self.notes:
            if things is None or note in things or note.level in chip_index:
                saved = {**note.look, "position": [note.x(), note.y()]}
                if note.level in chip_index:
                    saved["chip"] = chip_index[note.level]
                data.setdefault("notes", []).append(saved)
        described = zip([*nodes, *chips], [*data["nodes"], *data["chips"]], strict=True)
        for thing, saved in described:
            position = self.position(thing)
            saved.update(self.looks[thing], position=[position.x(), position.y()])
            if self.chips.get(thing) in chip_index:
                saved["chip"] = chip_index[self.chips[thing]]
        return data

    def insert(self, data: dict, shift: QPointF, *, chip_name=None, folder=None) -> list:
        """Adds the nodes, the chips, the links, and the notes that data describes.

        Each node, chip, and note that the data puts in no chip lands at the level that the
        canvas shows, at its position in the data, moved by `shift`. Returns those nodes and
        chips. Given the folder of the file that holds the data, finds the files that the data
        names from there.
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
        notes = []
        for saved in data.get("notes", []):
            if not saved["text"]:
                raise ValueError("A note requires text.")
            notes.append((*layout(saved), {key: saved[key] for key in NOTE}))
        first_node = len(self.graph.nodes)
        existing = set(self.looks)
        first_tie = len(self.ties)
        first_note = len(self.notes)
        front = self.front_item
        selected = self.selectedItems()
        outermost = self.begin()
        try:
            nodes = self.graph.load(data, chain.from_iterable(self.plugins.values()), folder)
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
            for level, pos, look in notes:
                note = Note(pos, level, look)
                self.notes.append(note)
                self.addItem(note)
            if chip_name is not None:
                loose = [note for note in self.notes[first_note:] if note.level is self.level]
                chip = self.pack(roots, chip_name, loose)
                self.node_items[chip].setPos(shift)
                return [chip]
            self.rewire()
        except Exception:
            self.graph.remove(*self.graph.nodes[first_node:])
            for tie in self.ties[first_tie:]:
                self.remove_tie(tie)
            for note in self.notes[first_note:]:
                self.remove_note(note)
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
        finally:
            if outermost:
                self.commit()
        self.edited.emit()
        return roots

    @classmethod
    def from_data(cls, plugins, data: dict, folder=None):
        """Builds a complete scene before the window adopts it. The scene has no edit to undo."""
        scene = cls(plugins)
        try:
            scene.insert(data, QPointF(), folder=folder)
        except Exception:
            scene.deleteLater()
            raise
        scene.undos.clear()
        return scene

    def copy(self):
        """Puts a description of the selected nodes and notes, and of the links between the
        nodes, on the clipboard, as JSON text.
        """
        picked = [*self.selected_nodes(), *self.selected_notes()]
        text = json.dumps(self.dump(picked, self.level))
        QApplication.clipboard().setText(text)

    def cut(self):
        self.copy()
        self.delete()

    def duplicate(self):
        """Adds a copy of the selected nodes and notes, and leaves the clipboard as it is."""
        picked = [*self.selected_nodes(), *self.selected_notes()]
        self.paste(json.dumps(self.dump(picked, self.level)))

    def select_all(self):
        for item in [*self.node_items.values(), *self.notes]:
            item.setSelected(item.isVisible())

    def paste(self, text=None):
        """Adds the nodes and the notes that the clipboard describes, two grid steps down and
        right, and selects them. Given a description, adds what it describes.
        """
        try:
            data = json.loads(QApplication.clipboard().text() if text is None else text)
        except ValueError:
            return
        if not isinstance(data, dict) or "nodes" not in data:
            return
        first_note = len(self.notes)
        try:
            copies = self.insert(data, QPointF(2 * GRID, 2 * GRID))
        except Exception as error:
            log.exception("Could not paste the selection")
            self.failed.emit(f"Could not paste the selection: {error}")
            return
        self.clearSelection()
        for node in copies:
            self.node_items[node].setSelected(True)
        for note in self.notes[first_note:]:
            note.setSelected(True)

    def file_node(self, path):
        """Match a folder by its contents or a file by a test, its suffix, or its media type."""
        if path.is_dir():
            return next(
                (node for marker, node in self.folder_nodes.items() if (path / marker).is_file()),
                None,
            )
        for test, node in self.file_tests:
            if test(path):
                return node
        suffixes = path.suffixes
        for index in range(len(suffixes)):
            if match := self.file_nodes.get("".join(suffixes[index:]).lower()):
                return match
        mime = QMimeDatabase().mimeTypeForFile(str(path), QMimeDatabase.MatchMode.MatchExtension)
        category = mime.name().partition("/")[0]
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
        self.clearSelection()
        with self.edit():
            self.graph.attach([item.node for item in items])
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
        """Puts the node under the press in front of the other nodes.

        What the user drags until the release moves or resizes as one edit.
        """
        hits = (item for item in self.items(event.scenePos()) if isinstance(item, NodeItem))
        if hit := next(hits, None):
            self.front(hit)
        if event.button() == Qt.MouseButton.LeftButton:
            # A press whose release went elsewhere left its edit open.
            if self.dragging:
                self.commit()
            self.dragging = self.begin()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self.dragging and event.button() == Qt.MouseButton.LeftButton:
            self.dragging = False
            self.commit()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and (port := self.port_at(event.scenePos())):
            event.accept()
            self.inspect(port.node, port.name, event.screenPos())
        else:
            super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event):
        """Shows the menu of the node whose header is under the pointer.

        On the background, shows the menu that adds a node.
        """
        position = event.scenePos()
        port = self.itemAt(position, QTransform())
        if isinstance(port, Port):
            with self.edit():
                port.node.locked.symmetric_difference_update([port.name])
            self.rewire()
            self.update()
            self.edited.emit()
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
        keys = QKeySequence.StandardKey
        actions = {
            keys.Undo: self.undo,
            keys.Redo: self.redo,
            keys.Copy: self.copy,
            keys.Cut: self.cut,
            keys.Paste: self.paste,
            keys.SelectAll: self.select_all,
        }
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete()
        elif event.keyCombination() == DUPLICATE[0]:
            self.duplicate()
        elif event.key() == Qt.Key.Key_Escape and self.level:
            self.enter(None)
        else:
            for key, action in actions.items():
                if event.matches(key):
                    action()
                    break


def partner(candidate, port, kind, hidden=()):
    """Names the first available port of a node or class that agrees with a wire.

    `kind` is the type that the port sends, or the type that it takes.
    """
    if isinstance(candidate, Node):
        ports = candidate.inputs if port.is_output else candidate.outputs
    else:
        ports = {}
        for name, declared in candidate.ports.items():
            if isinstance(declared, Stack):
                ports.update((f"{name}.0.{inner}", p) for inner, p in declared.ports.items())
            else:
                ports[name] = declared
    for name, other in ports.items():
        if name in hidden or name.partition(".")[0] in hidden:
            continue
        if (
            port.is_output
            and isinstance(other, In)
            and not other.beside
            and other.type.accepts(kind)
        ):
            return name
        if not port.is_output and isinstance(other, Out):
            carries = (
                candidate.graph.resolve(candidate, name)
                if isinstance(candidate, Node)
                else other.type
            )
            if kind.accepts(carries):
                return name
    return None
