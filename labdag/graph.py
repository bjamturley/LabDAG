"""The dataflow core: data types, ports, nodes, and the graph that moves values between them."""

import copy
import json
import logging
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import partial
from graphlib import CycleError, TopologicalSorter
from queue import SimpleQueue
from typing import ClassVar

import numpy as np

log = logging.getLogger(__name__)

# The number of queued values at which a thread that sends one waits for the graph to catch up.
BACKLOG = 1000


@dataclass(frozen=True)
class DataType:
    """A kind of data that a port carries, identified by its name.

    A type can supply a default value or read a file that the user selects for an unwired input.
    """

    name: str
    default: object = field(default=None, compare=False)
    # The color of the type's ports and wires in the editor.
    color: str = field(default="#9e9e9e", compare=False)
    # The other types that an input of this type takes.
    takes: tuple["DataType", ...] = field(default=(), compare=False)
    # Reads a value of the type from text. Raises ValueError for text that does not fit.
    parse: Callable[[str], object] | None = field(default=None, compare=False)

    # Converts between input values and their representation in a saved graph.
    encode: Callable[[object], object] | None = field(default=None, compare=False)
    decode: Callable[[object], object] | None = field(default=None, compare=False)
    # Reads a file selected on an unwired input. The picker uses Qt's name filter syntax.
    load_file: Callable[[str], object] | None = field(default=None, compare=False)
    file_filter: str = field(default="", compare=False)
    is_union: bool = field(default=False, compare=False)
    # A field that a wire can deliver to an input that takes only that part of the value.
    component: tuple["DataType", str] | None = field(default=None, compare=False)

    def __or__(self, other: "DataType") -> "DataType":
        """A type for inputs that take either type. It reads text as the first that fits."""
        readers = [kind.parse for kind in (self, other) if kind.parse]

        def parse(text):
            for read in readers[:-1]:
                try:
                    return read(text)
                except ValueError:
                    pass
            return readers[-1](text)

        return DataType(
            f"{self.name} or {other.name}",
            self.default,
            takes=(self, *self.takes, other, *other.takes),
            parse=parse if readers else None,
            is_union=True,
        )

    def received_type(self, source: "DataType") -> "DataType | None":
        if Any in (self, source, *self.takes) or source == self or source in self.takes:
            return source
        if source.component:
            kind, _ = source.component
            if kind == self or kind in self.takes:
                return kind
        return None

    def accepts(self, other: "DataType") -> bool:
        return self.received_type(other) is not None


# Agrees with every type.
Any = DataType("Any")
Number = DataType("Number", 0.0, "#4c9be8", parse=float)
Text = DataType("Text", "", "#e8a23c", parse=str)
# Takes Trigger. A type of that name stands for the one defined below.
Bool = DataType("Bool", False, "#5fb760", takes=(DataType("Trigger"),))
# The location of a file or folder, as text. An input of this type also takes Text.
Path = DataType("Path", "", "#a1887f", parse=str, takes=(Text,))
# A NumPy array.
Array = DataType("Array", color="#b07ce8")
# A Python list of values of any type.
List = DataType("List", color="#c9b037", takes=(Array,))
# An input of this type updates its node when a value it receives turns true. Each value from an
# output of this type counts as such a turn. The input takes any number of links. A Bool input
# linked to such an output turns true at each value, and false once the nodes it feeds updated.
Trigger = DataType("Trigger", color="#e0556a", takes=(Bool,))

# Python classes whose values carry a built-in type on an Any wire.
VALUE_TYPES = {
    (bool, np.bool_): Bool,
    (int, float, np.integer, np.floating): Number,
    str: Text,
    np.ndarray: Array,
    list: List,
}


def value_type(value, default=Any):
    """Returns a value's declared wire type or the type of its Python class."""
    kind = getattr(type(value), "wire_type", None)
    if isinstance(kind, DataType):
        return kind
    return next((kind for cls, kind in VALUE_TYPES.items() if isinstance(value, cls)), default)


class In:
    """An input port. Reading it on a node gives the latest value it received.

    Assigning to it on a node delivers the value to it. An omitted default uses the type's
    default. An explicit None starts the input empty. An input with choices takes one of those
    values. An input `beside` another shares that input's row in the editor and takes values by
    hand only. Set persist=False for a selection that belongs to the current run.
    Set masked=True to hide the characters in a text field.
    Set sort_choices=False to display choices in their declared order.
    Set python_types to accept additional Python classes without a wire type from Any outputs.
    """

    def __init__(
        self,
        type: DataType,
        default: object = ...,
        choices: tuple = (),
        beside: str | None = None,
        *,
        persist: bool = True,
        masked: bool = False,
        sort_choices: bool = True,
        drop_files: tuple[str, ...] = (),
        python_types: tuple[type, ...] = (),
    ):
        self.type = type
        self.default = type.default if default is ... else default
        self.choices = choices
        self.sort_choices = sort_choices
        self.beside = beside
        self.persist = persist
        self.masked = masked
        # File suffixes, media categories, or "*" that create this node on a desktop drop.
        self.drop_files = drop_files
        self.python_types = python_types

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, node, owner=None):
        return self if node is None else node.values[self.name]

    def __set__(self, node, value):
        node.graph.send(node, self.name, value)

    def check(self, value):
        if self.choices and value not in self.choices:
            raise ValueError(f"{self.name} expects one of {self.choices}, received {value!r}.")

    def receive(self, value):
        """Returns the value to store for this input."""
        self.check(value)
        return value

    def restore(self, value):
        """Reads the saved value of this input."""
        if self.type.decode:
            value = self.type.decode(value)
        elif isinstance(value, str) and self.type.parse:
            value = self.type.parse(value)
        return self.receive(value)


class FileInput(In):
    """Pick a path. Match dropped files by suffix or folders by a file inside them."""

    def __init__(self, *drop_files: str, directory: bool = False):
        super().__init__(Path, drop_files=drop_files)
        self.directory = directory


class Out:
    """An output port. Assigning to it on a node sends the value to every linked input.

    Any thread may assign. An output that is `like` an input passes that input on: it shares the
    input's row in the editor, and an output of type Any sends the type that the input receives.
    Use `beside` to share a row while keeping the declared output type. For a wire-only input,
    set `show_value` to use the output as the shared row's display.
    """

    def __init__(
        self,
        type: DataType,
        like: str | None = None,
        *,
        beside: str | None = None,
        show_value: bool = False,
    ):
        self.type = type
        self.like = like
        self.beside = beside or like
        self.show_value = show_value

    def __set_name__(self, owner, name):
        self.name = name

    def __set__(self, node, value):
        node.graph.emit(node, self.name, value)

    def carried_type(self, source: DataType, value: object) -> DataType:
        """Returns the type an Any output sends for a source type or local value."""
        return source


class Stack:
    """A list of entries that the user grows, shrinks, and reorders on the node.

    Each entry has its own copy of the ports that the stack declares. Reading the stack on a node
    gives its entries in order. Set `minimum` to require a number of rows.
    """

    def __init__(self, *, minimum: int = 0, **ports: In | Out):
        self.minimum = minimum
        self.ports = ports

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, node, owner=None):
        if node is None:
            return self
        return [Entry(node, f"{self.name}.{key}") for key in node.stacks[self.name]]


class Entry:
    """One entry of a stack on a node. Its ports read and assign as the ports of a node do.

    The name of each of its ports on the node starts with `prefix`.
    """

    def __init__(self, node: "Node", prefix: str):
        vars(self).update(node=node, prefix=prefix)

    def __getattr__(self, name):
        return self.node.values[f"{self.prefix}.{name}"]

    def __setattr__(self, name, value):
        port = f"{self.prefix}.{name}"
        descriptor = self.node.inputs.get(port) or self.node.outputs[port]
        descriptor.__set__(self.node, value)


class Node:
    """A component on the graph. A subclass declares its ports and stacks as class attributes."""

    ports: ClassVar[dict[str, In | Out | Stack]] = {}
    # The names that a node uses itself. A port takes another name.
    USED: ClassVar[set[str]] = {
        *("graph", "inputs", "outputs", "stacks", "fresh", "values", "sent", "sent_types"),
        *("ports", "files", "locked"),
        *("start", "update", "stop", "figure", "draw", "relinked", "hidden_ports"),
    }

    def __init_subclass__(cls):
        declared = {
            name: port for name, port in vars(cls).items() if isinstance(port, In | Out | Stack)
        }
        for name in cls.USED & declared.keys():
            raise TypeError(f"{cls.__name__} has a port named {name}, which a node uses itself.")
        cls.ports = cls.ports | declared

    def __init__(self, graph: "Graph"):
        self.graph = graph
        self.locked: set[str] = set()
        self.inputs = {name: port for name, port in self.ports.items() if isinstance(port, In)}
        self.outputs = {name: port for name, port in self.ports.items() if isinstance(port, Out)}
        # The keys of the entries of each stack, in order. The ports of an entry carry the names
        # "<stack>.<key>.<port>".
        self.stacks = {name: [] for name, port in self.ports.items() if isinstance(port, Stack)}
        # The key that the next new entry of each stack takes.
        self.fresh = dict.fromkeys(self.stacks, 0)
        # The latest value of each input.
        self.values = {name: port.default for name, port in self.inputs.items()}
        # The file selected for each input that accepts one.
        self.files: dict[str, str] = {}
        # The latest value of each output.
        self.sent = {}
        # The type of the last value each Any output sent.
        self.sent_types = {}

    def start(self):
        """Runs when the graph starts to play, or when the node joins a graph that plays.

        The place to open what `stop` closes. The node keeps its values through a pause.
        """

    def update(self, ports: set[str]):
        """Runs when inputs receive values or a stack changes. `ports` names them.

        Also runs once for a new node.
        """

    def stop(self):
        """Runs when the graph pauses, or when the node leaves a graph that plays."""

    def relinked(self):
        """Updates port settings after the graph adopts its links, even while paused."""

    def hidden_ports(self) -> set[str]:
        """Names the ports or whole stacks the editor should hide for the current inputs."""
        return set()

    def figure(self):
        """Builds the widget that shows the node in the editor, for a node that has one.

        An interactive figure can implement bind_editor(scene) to edit inputs and stack entries.
        It appears above the stack and redraws on input edits even while the graph pauses.
        """

    def draw(self, figure):
        """Shows the state of the node in its figure. The editor calls it after `update`."""


class ObjectNode(Node):
    """Uses a whole value while its input has a wire or holds a local value."""

    value_wired = False

    def relinked(self):
        wired = bool(self.graph.sources(self, "value"))
        if wired != self.value_wired:
            self.value_wired = wired
            self.graph.touch(self, "value")

    @property
    def uses_value(self):
        return self.value_wired or self.value is not None


# An output of a node and an input of a node that receives its values.
Link = tuple[Node, str, Node, str]


class Graph:
    """Nodes, the links between their ports, and the scheduler that moves values along the links.

    A graph plays or pauses. While it plays, its nodes run and values move along the links. While
    it pauses, inputs still take values, but no output sends, and the updates of the nodes wait
    for the next play.

    One thread owns the graph and calls its methods. Other threads may call `send`, `emit`, and
    `queue`, which queue their work and call `wake`. The owner answers `wake` with a call to
    `flush`.
    """

    def __init__(
        self,
        wake: Callable[[], None] = lambda: None,
        changed: Callable[[Node, str], None] = lambda node, port: None,
        carried: Callable[[Link], None] = lambda link: None,
        updated: Callable[[Node], None] = lambda node: None,
        failed: Callable[[str], None] = lambda message: None,
        edited: Callable[[], None] = lambda: None,
    ):
        self.wake = wake
        # Called when the latest value of a port changes.
        self.changed = changed
        # Called when a link carries a value from its output to its input.
        self.carried = carried
        # Called after a node updates.
        self.updated = updated
        self.failed = failed
        # A node calls this when it edits its saved configuration during execution.
        self.edited = edited
        self.playing = False
        self.generation = 0
        self.nodes: list[Node] = []
        self.links: list[Link] = []
        self._incoming: dict[tuple[Node, str], list[tuple[Node, str]]] = {}
        self.outgoing: dict[tuple[Node, str], list[Link]] = {}
        # The position of each node in an order that puts sources before the nodes they feed.
        self.rank: dict[Node, int] = {}
        self.owner = threading.get_ident()
        self.pending = SimpleQueue()
        self.deferred = SimpleQueue()
        # Traversals within the current delivery share a stack of continuations.
        self._iterations = None
        # Remaining values from a Merge update, each due on its own downstream turn.
        self.forwarded = deque()
        # The Bool inputs that a Trigger output turned true and that turn false next.
        self.falls: deque[tuple[Node, str]] = deque()
        # Additional pulses that reached a Trigger input before its node updated.
        self.triggers: Counter[tuple[Node, str]] = Counter()
        self.replays: dict[tuple[Node, str], Link] = {}
        # The nodes that wait for an update, mapped to the names that `update` receives.
        self.dirty: dict[Node, set[str]] = {}
        # The thread inside `flush`.
        self.flushing = None
        # The message of each plugin method whose latest call failed.
        self.failing = {}

    def play(self):
        """Starts every node, then runs the updates that waited."""
        if self.playing:
            return
        self.flush()
        self.playing = True
        for node in self.nodes:
            self.call(node.start)
        self.wake()

    def pause(self):
        """Stops every node. Each keeps its values."""
        if not self.playing:
            return
        self.playing = False
        self.generation += 1
        self.forwarded.clear()
        self.triggers.clear()
        for node in self.nodes:
            self.call(node.stop)

    def add(self, cls: type[Node], stacks: dict[str, list[int]] | None = None) -> Node:
        """Creates a node with the given stack entries. New stacks start with at least one."""
        node = self.create(cls, stacks)
        self.attach([node])
        return node

    def create(self, cls: type[Node], stacks: dict[str, list[int]] | None = None) -> Node:
        """Builds a detached node with its initial stack entries."""
        node = cls(self)
        for stack in node.stacks:
            keys = [0] if stacks is None else stacks[stack]
            for key in keys:
                self.push(node, stack, key)
            for _ in range(node.ports[stack].minimum - len(keys)):
                self.push(node, stack)
        return node

    def attach(self, nodes, links=()):
        """Adds a complete group to the graph before its nodes start."""
        self.relink([*self.links, *links], nodes)
        self.nodes.extend(nodes)
        for node in nodes:
            self.dirty[node] = {name for name, keys in node.stacks.items() if keys}
            for port in node.files:
                if not self.sources(node, port):
                    self.restore_file(node, port)
        if self.playing:
            for node in nodes:
                self.call(node.start)
        self.wake()

    def remove(self, *nodes: Node) -> list[Link]:
        """Removes nodes together and returns their links in order for undo."""
        removed = dict.fromkeys(nodes)
        if not removed:
            return []
        incident, kept = [], []
        for link in self.links:
            if link[0] in removed or link[2] in removed:
                incident.append(link)
            else:
                kept.append(link)
        self.relink(kept, removed=removed)
        for key in list(self.triggers):
            if key[0] in removed:
                del self.triggers[key]
        for target, port in dict.fromkeys(link[2:] for link in incident):
            self._unwire(target, port, restore_file=target not in removed)
        for node in removed:
            self.dirty.pop(node, None)
            if self.playing:
                self.call(node.stop)
        return incident

    def readmit(self, nodes: list[Node], links: list[Link]):
        """Takes removed nodes and removed links back into the graph.

        The links deliver as new links do. Raises ValueError, and leaves the nodes and the
        links out, if the links close a loop or join ports whose types disagree.
        """
        self.attach(nodes, links)
        for link in links:
            self.settle(link)

    def push(self, node: Node, stack: str, key: int | None = None):
        """Adds an entry to a stack on a node: a copy of each port that the stack declares.

        Without a key, the entry takes one that the stack never used.
        """
        key = node.fresh[stack] if key is None else key
        node.fresh[stack] = max(node.fresh[stack], key + 1)
        node.stacks[stack].append(key)
        for name, declared in node.ports[stack].ports.items():
            port = copy.copy(declared)
            port.name = f"{stack}.{key}.{name}"
            port.beside = port.beside and f"{stack}.{key}.{port.beside}"
            if isinstance(port, In):
                node.inputs[port.name] = port
                node.values[port.name] = port.default
            else:
                port.like = port.like and f"{stack}.{key}.{port.like}"
                node.outputs[port.name] = port
        self.touch(node, stack)

    def pop(self, node: Node, stack: str, key: int):
        """Removes an entry from a stack on a node, with its ports and their links."""
        minimum = node.ports[stack].minimum
        if len(node.stacks[stack]) <= minimum:
            raise ValueError(f"{type(node).__name__}.{stack} requires at least {minimum} entries.")
        prefix = f"{stack}.{key}."
        for source, out, target, port in list(self.links):
            into = target is node and port.startswith(prefix)
            out_of = source is node and out.startswith(prefix)
            if into or out_of:
                self.disconnect(source, out, target, port, restore_file=not into)
        node.stacks[stack].remove(key)
        node.locked = {name for name in node.locked if not name.startswith(prefix)}
        for name in node.inputs:
            if name.startswith(prefix):
                self.triggers.pop((node, name), None)
                if node in self.dirty:
                    self.dirty[node].discard(name)
        for table in (
            node.inputs,
            node.outputs,
            node.values,
            node.sent,
            node.sent_types,
            node.files,
        ):
            for name in [name for name in table if name.startswith(prefix)]:
                del table[name]
        self.touch(node, stack)

    def move(self, node: Node, stack: str, key: int, place: int):
        """Moves an entry of a stack on a node to a place in the stack's order."""
        node.stacks[stack].remove(key)
        node.stacks[stack].insert(place, key)
        self.touch(node, stack)

    def connect(
        self, source: Node, out: str, target: Node, port: str, *, replace: Link | None = None
    ):
        """Links an output to an input. A Trigger input keeps its other links.

        A link into any other input takes the place of the link the input has, and delivers the
        latest value of the output. A Bool input takes no past value of a Trigger output. An
        input without a value of its own forgets the value it has. Raises ValueError if the link
        closes a loop or joins ports whose types disagree. When moving a wire, replace its
        previous link only after the proposed links pass these checks.
        """
        link = (source, out, target, port)
        links = [old for old in self.links if old != replace]
        links.append(link)
        self.relink(links)
        if replace is not None:
            self._unwire(*replace[2:], restore_file=True)
        self.settle(link)

    def settle(self, link: Link):
        """Gives the input of a new link the value that `connect` describes."""
        source, out, target, port = link
        shares = target.inputs[port].type == Trigger
        self.replays.pop((target, port), None)
        pulse = self.pulse_input(target, port)
        if pulse or (not shares and out in source.sent):
            self.replays[target, port] = link
            self.queue(partial(self.replay, link, False if pulse else source.sent[out]))
        elif target.values[port] is not None and (
            port in target.files or target.inputs[port].default is None
        ):
            target.values[port] = None
            self.changed(target, port)
            self.touch(target)

    def disconnect(self, source: Node, out: str, target: Node, port: str, *, restore_file=True):
        """Removes a link. An input without a value of its own forgets the value it has."""
        self.relink([link for link in self.links if link != (source, out, target, port)])
        self._unwire(target, port, restore_file=restore_file)

    def _unwire(self, target, port, *, restore_file):
        self.replays.pop((target, port), None)
        if restore_file and port in target.files:
            self.restore_file(target, port)
        elif target.inputs[port].default is None and target.values[port] is not None:
            target.values[port] = None
            self.changed(target, port)
            self.touch(target)

    def set_file(self, node: Node, port: str, path: str):
        """Selects a file for an unwired input. An empty path clears the selection."""
        kind = node.inputs[port].type
        label = f"{type(node).__name__}.{port}"
        if kind.load_file is None or self.sources(node, port):
            raise ValueError(f"{label} accepts files only as an unwired file input.")
        try:
            value = kind.load_file(path) if path else node.inputs[port].default
        except Exception as error:
            raise ValueError(f"{label}: Cannot open {path}: {error}") from error
        if kind.is_union:
            previous, node.values[port] = node.values[port], value
            try:
                self.relink(self.links)
            finally:
                node.values[port] = previous
        if path:
            node.files[port] = path
        else:
            node.files.pop(port, None)
        self.deliver(node, port, value)

    def restore_file(self, node: Node, port: str):
        """Restores a file selection when the port becomes unwired or its graph opens."""
        try:
            self.set_file(node, port, node.files[port])
        except ValueError as error:
            node.values[port] = node.inputs[port].default
            self.changed(node, port)
            self.touch(node)
            # A new scene attaches its message display after the graph loads.
            self.queue(partial(self.failed, str(error)))

    def sources(self, node: Node, port: str, links: list[Link] | None = None):
        """Lists the node and output name for each data source of an input."""
        if links is None:
            return list(self._incoming.get((node, port), ()))
        return [link[:2] for link in links if link[2:] == (node, port)]

    def resolve(self, node: Node, port: str, links: list[Link] | None = None) -> DataType:
        """Finds the type that a port carries.

        An output of type Any that is like an input carries what that input carries. An input
        carries the type that its links send, or its own type without links.
        """
        incoming = self._incoming
        if links is not None:
            incoming = {}
            for link in links:
                incoming.setdefault(link[2:], []).append(link[:2])
        return self._resolve(node, port, incoming)

    def _resolve(self, node, port, incoming):
        declared = node.outputs.get(port)
        if declared:
            if declared.type != Any or not declared.like:
                return declared.type
            port = declared.like
            kind = self._resolve(node, port, incoming)
            if (node, port) in incoming:
                return declared.carried_type(kind, None)
            # A proposed disconnection still has the value from the old wire.
            local = node.values[port] if (node, port) not in self._incoming else None
            return declared.carried_type(Any if kind.is_union else kind, local)
        takes = node.inputs[port].type
        sends = {self._resolve(*source, incoming) for source in incoming.get((node, port), ())}
        if len(sends) == 1:
            source = sends.pop()
            return takes.received_type(source) or source
        return takes

    def send(self, node: Node, port: str, value: object):
        """Delivers a value to an input."""
        if threading.get_ident() == self.flushing:
            self.deliver(node, port, value)
        else:
            self.queue(partial(self.deliver, node, port, value), node)

    def input_type(self, node: Node, port: str) -> DataType:
        """Returns the wire type, or the latest value's type on an Any wire."""
        kind = self.resolve(node, port)
        if kind == Any or kind.is_union:
            for source, out in self.sources(node, port):
                sent = source.sent_types.get(out, Any)
                return node.inputs[port].type.received_type(sent) or sent
            return Any
        return kind

    def forward(self, node: Node, out: str, inputs: Iterable[str]):
        """Forwards the inputs in order, with a downstream update for each value."""
        events = [
            (node, out, node.values[port], self.generation, self.input_type(node, port))
            for port in inputs
        ]
        if events:
            self.forwarded.extendleft(reversed(events[1:]))
            self.spread(*events[0])

    def emit(self, node: Node, port: str, value: object):
        """Sends a value from an output to every input linked to it."""
        generation = self.generation
        if not self.playing:
            return
        if threading.get_ident() == self.flushing:
            self.spread(node, port, value, generation)
        else:
            self.queue(partial(self.spread, node, port, value, generation), node)

    def queue(
        self,
        action: Callable[[], None],
        node: Node | None = None,
        *,
        active: Callable[[], bool] | None = None,
        next_flush: bool = False,
        depth_first: bool = False,
        block: bool = True,
    ) -> bool:
        """Queues work for the graph. With block=False, a full backlog returns False.

        Use depth_first to finish a nested traversal before its enclosing traversal advances.
        Use next_flush to yield between passes.
        """
        if not block or threading.get_ident() != self.owner:
            while (
                self.playing
                and node in self.rank
                and self.pending.qsize() + self.deferred.qsize() >= BACKLOG
            ):
                if not block or (active is not None and not active()):
                    return False
                time.sleep(0.001)
        work = action if active is None else lambda: active() and action()
        if depth_first and threading.get_ident() == self.flushing:
            if self._iterations is None:
                self._iterations = []
            if next_flush:
                # Finish the last item's nested loops before scheduling another pass.
                work = partial(self.queue, work, next_flush=True)
            self._iterations.append(work)
            self.pending.put(partial(self._advance_iteration, self._iterations))
        else:
            queue = self.deferred if next_flush else self.pending
            queue.put(work)
        self.wake()
        return True

    def _advance_iteration(self, iterations):
        self._iterations = iterations
        advance = iterations.pop()
        advance()

    def flush(self, seconds: float | None = None, *, through_current: bool = False):
        """Runs queued values through the graph, for at most a number of seconds if given.

        While the graph plays, a node updates once per queued value, after every node upstream
        of it. With `through_current`, later arrivals wait for the next flush.
        Calls `wake` if work remains.
        """
        deadline = None if seconds is None else time.monotonic() + seconds
        for _ in range(self.deferred.qsize()):
            self.pending.put(self.deferred.get())
        remaining = self.pending.qsize() if through_current else None
        self.flushing = threading.get_ident()
        while deadline is None or time.monotonic() < deadline:
            if self.playing and self.dirty:
                node = min(self.dirty, key=self.rank.__getitem__)
                self.call(node.update, self.dirty.pop(node))
                self.updated(node)
            elif self.falls:
                while self.falls:
                    self.deliver(*self.falls.popleft(), False)
            elif self.playing and self.triggers:
                for key, count in list(self.triggers.items()):
                    self.touch(*key)
                    if count == 1:
                        del self.triggers[key]
                    else:
                        self.triggers[key] -= 1
            elif self.forwarded:
                self.spread(*self.forwarded.popleft())
            elif remaining != 0 and not self.pending.empty():
                self._iterations = None
                self.pending.get()()
                if remaining is not None:
                    remaining -= 1
            else:
                break
        self.flushing = None
        if (
            self.falls
            or self.forwarded
            or not self.pending.empty()
            or not self.deferred.empty()
            or (self.playing and (self.dirty or self.triggers))
        ):
            self.wake()

    def dump(self, nodes: list[Node] | None = None) -> dict:
        """Describes the nodes, their stacks, the own value of each input, and the links.

        Given nodes, describes those and the links between them. The description holds JSON
        data. It keeps a value that its type encodes as a number, a truth value, text, or a
        mapping.
        """
        nodes = self.nodes if nodes is None else nodes
        index = {node: number for number, node in enumerate(nodes)}

        def encoded(node):
            for name, port in node.inputs.items():
                if not port.persist or node.values[name] is None or name in node.files:
                    continue
                if port.type.default is None and (
                    port.type.encode is None
                    or any(source in index for source, _ in self.sources(node, name))
                ):
                    continue
                value = node.values[name]
                if port.type.encode is not None:
                    value = port.type.encode(value)
                elif isinstance(value, dict):
                    try:
                        json.dumps(value)
                    except (TypeError, ValueError):
                        continue
                if isinstance(value, bool | int | float | str | dict):
                    yield name, value

        return {
            "nodes": [
                {
                    "kind": f"{type(node).__module__}.{type(node).__name__}",
                    "stacks": {name: keys.copy() for name, keys in node.stacks.items()},
                    "values": dict(encoded(node)),
                    **({"locked": sorted(node.locked)} if node.locked else {}),
                    **({"files": dict(node.files)} if node.files else {}),
                }
                for node in nodes
            ],
            "links": [
                [index[source], out, index[target], port]
                for source, out, target, port in self.links
                if source in index and target in index
            ],
        }

    def load(self, data: dict, classes: Iterable[type[Node]]) -> list[Node]:
        """Adds the nodes and the links of a description, and returns the nodes.

        Builds the nodes from the classes that the caller makes available.
        """
        kinds = {f"{cls.__module__}.{cls.__name__}": cls for cls in classes}
        nodes = []
        for saved in data["nodes"]:
            kind = saved["kind"]
            if kind not in kinds:
                raise ValueError(f"Unknown node kind: {kind}")
            cls = kinds[kind]
            node = self.create(cls, saved["stacks"])
            nodes.append(node)
            node.locked.update(saved.get("locked", ()))
            for port, path in saved.get("files", {}).items():
                if (
                    node.inputs[port].type.load_file is None
                    or not isinstance(path, str)
                    or not path
                ):
                    raise ValueError(f"Invalid file selection for {kind}.{port}.")
                node.files[port] = path
            for port, value in saved["values"].items():
                node.values[port] = node.inputs[port].restore(value)
        links = [(nodes[s], out, nodes[t], port) for s, out, t, port in data["links"]]
        self.attach(nodes, links)
        for node, saved in zip(nodes, data["nodes"], strict=True):
            for port in saved["values"]:
                self.changed(node, port)
        return nodes

    def replay(self, link: Link, value: object):
        """Delivers the value from link creation until a newer delivery or link supersedes it."""
        target, port = link[2:]
        if self.replays.get((target, port)) is link:
            del self.replays[target, port]
            source, out = link[:2]
            kind = source.sent_types.get(out, source.outputs[out].type)
            if self.pulse_input(target, port):
                if target.values[port] is not False:
                    self.deliver(target, port, False)
            elif self.accepts_delivery(link, kind, value):
                self.deliver(target, port, value, kind)

    def pulse_input(self, node, port):
        """A Bool input follows pulses when its source carries Trigger values."""
        return node.inputs[port].type == Bool and self.input_type(node, port) == Trigger

    def accepts_delivery(self, link, kind, value):
        """Checks the value on a dynamic wire against its receiving input."""
        target, port = link[2:]
        descriptor = target.inputs[port]
        takes = descriptor.type
        if kind == Any and value is not None:
            if Any in (takes, *takes.takes) or isinstance(value, descriptor.python_types):
                return True
            name = type(value).__name__
        else:
            if takes.accepts(kind):
                return True
            name = kind.name
        self.failed(f"{type(target).__name__}.{port}: {name} -> {takes.name} input mismatch")
        return False

    def touch(self, node: Node, name: str | None = None):
        """Marks a node for an update, which receives the name."""
        if node in self.rank:
            ports = self.dirty.setdefault(node, set())
            if name in ports and name in node.inputs and node.inputs[name].type == Trigger:
                self.triggers[node, name] += 1
            elif name is not None:
                ports.add(name)
            if self.flushing is None:
                self.wake()

    def deliver(self, node: Node, port: str, value: object, kind: DataType = Any) -> bool:
        """Gives an input a value. A Trigger input fires if the value turns true."""
        if node not in self.rank or port not in node.inputs:
            return False
        if kind.component and value is not None:
            part, name = kind.component
            if node.inputs[port].type.received_type(kind) == part:
                value = getattr(value, name)
        try:
            value = node.inputs[port].receive(value)
        except ValueError as error:
            message = f"{type(node).__name__}.{error}"
            log.warning("%s", message)
            self.failed(message)
            return False
        previous, node.values[port] = node.values[port], value
        self.changed(node, port)
        if node.inputs[port].type != Trigger or (value and not previous):
            self.touch(node, port)
        return True

    def spread(self, node: Node, port: str, value: object, generation: int, kind=None):
        """Sends a value along the links of an output.

        A link into a Trigger input carries the value only if it fires the input. A Bool input
        that takes a value of a Trigger output turns false after the updates that follow.
        """
        if generation != self.generation or node not in self.rank or port not in node.outputs:
            return
        previous, node.sent[port] = node.sent.get(port), value
        output = node.outputs[port]
        if output.type == Any:
            previous_kind = node.sent_types.get(port)
            if kind is None:
                source = self.input_type(node, output.like) if output.like else Any
                kind = output.carried_type(source, value)
            if kind == Any or kind.is_union:
                kind = value_type(value)
            node.sent_types[port] = kind
            if previous_kind != Bool:
                previous = False
        else:
            kind = kind or output.type
        self.changed(node, port)
        pulse = kind == Trigger
        for link in self.outgoing.get((node, port), ()):
            target, name = link[2:]
            if output.type == Any and not self.accepts_delivery(link, kind, value):
                self.replays.pop((target, name), None)
                continue
            if target.inputs[name].type != Trigger:
                if self.deliver(target, name, value, kind):
                    self.replays.pop((target, name), None)
                    if pulse and target.inputs[name].type == Bool:
                        self.falls.append((target, name))
                self.carried(link)
            elif pulse or (value and not previous):
                self.touch(target, name)
                self.carried(link)

    def relink(self, links: list[Link], added: Iterable[Node] = (), *, removed=()):
        """Adopts a list of links and ranks the nodes.

        Raises ValueError, and keeps the links it has, if the new links form a loop or join
        ports whose types disagree.
        """
        # Keep the last link into each input, or each distinct link into a Trigger.
        kept = {}
        for link in links:
            target, port = link[2:]
            key = link if target.inputs[port].type == Trigger else (target, port)
            kept.pop(key, None)
            kept[key] = link
        links = list(kept.values())
        nodes = dict.fromkeys([*self.nodes, *added], ())
        for node in removed:
            if node not in nodes:
                raise ValueError("Cannot remove a node outside the graph.")
            del nodes[node]
        sorter = TopologicalSorter(nodes)
        incoming, outgoing = {}, {}
        for link in links:
            incoming.setdefault(link[2:], []).append(link[:2])
            outgoing.setdefault(link[:2], []).append(link)
            sorter.add(link[2], link[0])
        try:
            rank = {node: rank for rank, node in enumerate(sorter.static_order())}
        except CycleError:
            raise ValueError("The link closes a loop.") from None
        for source, out, target, port in links:
            sends, takes = self._resolve(source, out, incoming), target.inputs[port].type
            if not takes.accepts(sends):
                raise ValueError(f"{sends.name} -> {takes.name} input mismatch")
        self.rank, self.links = rank, links
        self._incoming, self.outgoing = incoming, outgoing
        for target, port in incoming:
            if (
                target.values[port] is not False
                and self.pulse_input(target, port)
                and (target, port) not in self.falls
            ):
                self.deliver(target, port, False)
        if removed:
            self.nodes[:] = [node for node in self.nodes if node not in removed]
        for node in rank:
            if type(node).relinked is not Node.relinked:
                self.call(node.relinked)

    def call(self, method: Callable, *args):
        """Runs plugin code and lets the graph carry on if it fails.

        Reports a failure, unless the previous call of the same method failed the same way.
        """
        try:
            method(*args)
        except Exception as error:
            message = f"{type(method.__self__).__name__}: {error}"
            if self.failing.get(method) != message:
                log.exception("%s.%s failed", type(method.__self__).__name__, method.__name__)
                self.failed(message)
            self.failing[method] = message
        else:
            self.failing.pop(method, None)
