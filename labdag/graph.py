"""The dataflow core: data types, ports, nodes, and the graph that moves values between them."""

import copy
import json
import logging
import os
import pathlib
import re
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from graphlib import CycleError, TopologicalSorter
from math import inf
from numbers import Real
from queue import SimpleQueue
from typing import ClassVar

import numpy as np

log = logging.getLogger(__name__)

# The number of queued values at which a thread that sends one waits for the graph to catch up.
BACKLOG = 1000
# The format of a saved graph. A graph of a later format does not load.
VERSION = 2
# The types that the Convert node makes through their `convert`, by name.
CONVERTIBLE = {}


def ignore(*args):
    pass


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
    # The types that a wire turns a value of this type into, each with the function that turns
    # it. An input that takes one of them, and not this type, receives the result.
    casts: dict["DataType", Callable[[object], object]] = field(default_factory=dict, compare=False)
    # Makes a value of the type from a value of another type. The Convert node offers a type
    # that has one. Raises ValueError or TypeError for a value that does not fit.
    convert: Callable[[object], object] | None = field(default=None, compare=False)
    # Builds the editor of an unwired input of the type. It takes the port and a function that
    # sends a value to the port. It returns a widget and a function that shows a value in it.
    editor: Callable | None = field(default=None, compare=False)
    # Builds the widget that shows a value of the type in the inspector of a port or a wire.
    # It returns the widget and a function that shows a value in it.
    preview: Callable | None = field(default=None, compare=False)

    def __post_init__(self):
        if self.convert is not None:
            CONVERTIBLE[self.name] = self

    def __or__(self, other: "DataType") -> "DataType":
        """A type for inputs that take either type. It reads text as the first that fits.

        It keeps the default and the color of the first type.
        """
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
            self.color,
            takes=(self, *self.takes, other, *other.takes),
            parse=parse if readers else None,
            is_union=True,
        )

    def received_type(self, source: "DataType") -> "DataType | None":
        """Names the type that an input of this type holds for a source type, if it takes one."""
        if Any in (self, source, *self.takes) or source == self or source in self.takes:
            return source
        return next((kind for kind in source.casts if kind == self or kind in self.takes), None)

    def accepts(self, other: "DataType") -> bool:
        return self.received_type(other) is not None


def number_text(value) -> str:
    """Writes a number as text. A whole number has no fraction."""
    return str(value).removesuffix(".0")


def color_text(text: str) -> str:
    """Reads a color as #rrggbb in lower case."""
    digits = text.strip().removeprefix("#").lower()
    if len(digits) != 6 or set(digits) - set("0123456789abcdef"):
        raise ValueError(f"{text!r} is no color of the form #rrggbb.")
    return "#" + digits


def read_json(path):
    with open(path, "rb") as file:
        return json.load(file)


def read_record(path):
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError("A record requires a JSON object with named fields.")
    return value


# Agrees with every type.
Any = DataType("Any")
# Takes Path. A type of that name stands for the one defined below.
Text = DataType("Text", "", "#e8a23c", takes=(DataType("Path"),), parse=str)
# A wire into a Text input writes the number as text.
Number = DataType("Number", 0.0, "#4c9be8", parse=float, casts={Text: number_text})
# Takes Trigger. A type of that name stands for the one defined below.
Bool = DataType("Bool", False, "#5fb760", takes=(DataType("Trigger"),))
# The location of a file or folder, as text. An input of this type also takes Text.
Path = DataType("Path", "", "#a1887f", parse=str, takes=(Text,))
# A NumPy array.
Array = DataType("Array", color="#b07ce8")
# A Python list of values of any type.
List = DataType("List", color="#c9b037", takes=(Array,))
# A Python dict of named values.
Record = DataType(
    "Record",
    color="#a2b84e",
    encode=dict,
    load_file=read_record,
    file_filter="JSON objects (*.json);;All files (*)",
)
# A color as text of the form #rrggbb.
Color = DataType("Color", "#000000", "#d98cb3", parse=color_text)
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
    dict: Record,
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
    values. A choice dictionary maps each stored value to its display label. An input `beside`
    another shares that input's row in the editor and takes values by
    hand only. Set persist=False for a selection that belongs to the current run.
    Set multiline=True for a field of several lines.
    Set row_label on a stack input to name it from its zero-based row index.
    Set sort_choices=False to display choices in their declared order.
    Set python_types to accept additional Python classes without a wire type from Any outputs.
    Set low or high to bound a number, and slider=True to edit a number with both bounds on a
    slider.
    Set place="header" to put a Trigger input beside the title, or place="bottom" to put the
    row below the stacks.

    Each node has its own copy of its inputs.
    """

    def __init__(
        self,
        type: DataType,
        default: object = ...,
        choices: tuple | dict[str, str] = (),
        beside: str | None = None,
        *,
        persist: bool = True,
        multiline: bool = False,
        row_label: Callable[[int], str] | None = None,
        sort_choices: bool = True,
        drop_files: tuple = (),
        python_types: tuple[type, ...] = (),
        low: float = -inf,
        high: float = inf,
        slider: bool = False,
        place: str | None = None,
    ):
        self.type = type
        self.default = type.default if default is ... else default
        self.choices = choices
        self.sort_choices = sort_choices
        self.beside = beside
        self.persist = persist
        self.multiline = multiline
        self.row_label = row_label
        # File suffixes, media categories, "*", or tests of a path that create this node on a
        # desktop drop.
        self.drop_files = drop_files
        self.python_types = python_types
        if slider and inf in (-low, high):
            raise ValueError("A slider needs a low and a high bound.")
        self.low, self.high = low, high
        self.bounded = low > -inf or high < inf
        self.slider = slider
        self.place = place

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, node, owner=None):
        return self if node is None else node.values[self.name]

    def __set__(self, node, value):
        node.graph.send(node, self.name, value)

    def check(self, value):
        if self.choices and value not in self.choices:
            raise ValueError(f"{self.name} expects one of {self.choices}, received {value!r}.")
        if self.bounded and isinstance(value, Real) and not self.low <= value <= self.high:
            raise ValueError(
                f"{self.name} expects a number from {self.low:g} to {self.high:g}, "
                f"received {value:g}."
            )

    def receive(self, value):
        """Returns the value to store for this input. Raises ValueError to refuse the value."""
        self.check(value)
        return value

    def read_file(self, node, path):
        """Read the selected file. An input can use its node's settings to select the data."""
        return self.type.load_file(path)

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

    Any thread may assign. Each value that a node assigns in one update reaches the nodes
    downstream on a turn of its own: a second value waits until they updated on the first.

    An output that is `like` an input passes that input on: it shares the input's row in the
    editor, and an output of type Any sends the type that the input receives.
    Use `beside` to share a row while keeping the declared output type. For a wire-only input,
    set `show_value` to use the output as the shared row's display.
    Set show_label=True to show the port name on a lone output row.
    Set latest=True on a stream whose newest value replaces one that still waits for the graph.
    Set place="top" to put the row first.
    """

    def __init__(
        self,
        type: DataType,
        like: str | None = None,
        *,
        beside: str | None = None,
        show_value: bool = False,
        show_label: bool = False,
        latest: bool = False,
        place: str | None = None,
    ):
        self.type = type
        self.like = like
        self.beside = beside or like
        self.show_value = show_value
        self.show_label = show_label
        self.latest = latest
        self.place = place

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

    KIND: ClassVar[str]
    ports: ClassVar[dict[str, In | Out | Stack]] = {}
    # The names that a node sets on itself. A port takes another name, and not that of a method.
    USED: ClassVar[set[str]] = {
        *("graph", "inputs", "outputs", "stacks", "fresh", "values", "sent", "sent_types"),
        *("files", "locked"),
    }
    # The run of the node, from its start to its stop.
    _run = None
    # The thread that runs the background work of the node.
    _worker = None

    def __init_subclass__(cls):
        declared = {
            name: port for name, port in vars(cls).items() if isinstance(port, In | Out | Stack)
        }
        for name in declared:
            if name in cls.USED or name in vars(Node):
                raise TypeError(
                    f"{cls.__name__} has a port named {name}, which a node uses itself."
                )
        ports = cls.ports | declared
        last = {
            name: port for name, port in ports.items() if getattr(port, "place", "") == "bottom"
        }
        cls.ports = {name: port for name, port in ports.items() if name not in last} | last

    def __init__(self, graph: "Graph"):
        self.graph = graph
        self.locked: set[str] = set()
        self.inputs = {
            name: copy.copy(port) for name, port in self.ports.items() if isinstance(port, In)
        }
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
        # Each job of background work whose result has yet to reach the thread of the graph, by
        # a token of the job.
        self._jobs = {}

    def start(self):
        """Runs when the graph starts to play, or when the node joins a graph that plays.

        The place to open what `stop` closes. The node keeps its values through a pause.
        """

    def update(self, ports: set[str]):
        """Runs when inputs receive values or a stack changes. `ports` names them.

        Also runs once for a new node. An update that yields continues after the graph handled
        what it sent, after the work that waited in the queue, and after the background work of
        the nodes downstream handed over its results. It ends at the yield if the node stops or
        its inputs change first, and those inputs start a new update.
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

    def touch(self, name: str | None = None):
        """Asks for an update of the node, which receives the name."""
        self.graph.touch(self, name)

    def wired(self, port: str) -> bool:
        """Tells whether an input has a link."""
        return bool(self.graph.sources(self, port))

    def emit(self, port: str, value: object, kind: DataType | None = None):
        """Sends a value from the output of a name. `kind` names its type on an Any output."""
        self.graph.emit(self, port, value, kind)

    def set_choices(self, port: str, choices: tuple | dict[str, str], value: object = ...):
        """Gives a dropdown its choices. Given a value, the input takes it without an update."""
        changed = self.inputs[port].choices != choices
        self.inputs[port].choices = choices
        if value is not ... and value != self.values[port]:
            self.values[port] = value
            changed = True
        if changed:
            self.graph.changed(self, port)

    def report(self, message: object):
        """Shows a message about the node in the editor. Any thread may call it."""
        failure = Failure(f"{type(self).__name__}: {message}", self)
        if threading.get_ident() == self.graph.owner:
            self.graph.failed(failure)
        else:
            self.graph.queue(partial(self.graph.failed, failure))

    def post(self, action: Callable, *args, active: Callable[[], bool] | None = None, block=True):
        """Runs `action(*args)` on the thread of the graph. Any thread may call it.

        Drops the work if the node stops first, or if `active` returns false by then. Waits
        while the graph has a backlog. With block=False, returns False at once in that case.
        A failure of the work reports as a failure of the node.
        """
        run = self._run

        def current():
            return run is not None and self._run is run and (active is None or active())

        return self.graph.queue(partial(action, *args), self, active=current, block=block)

    def background(
        self,
        work: Callable,
        done: Callable | None = None,
        *,
        latest: bool = False,
        active: Callable[[], bool] | None = None,
    ):
        """Runs `work()` on a worker thread of the node, one job after another.

        Call it on the thread of the graph. `done` then takes the result on that thread. A
        failure of the work reports as a failure of the node. With `latest`, the job replaces the
        jobs that wait. A node that stops drops the jobs that wait and the results on their way.
        An update upstream that yields waits until the result of each job reached the graph.
        If `active` returns false at completion, discard both the result and any error.
        """
        if self._worker is None:
            self._worker = ThreadPoolExecutor(1, thread_name_prefix=type(self).__name__)
        if latest:
            for token, job in list(self._jobs.items()):
                if job.cancel():
                    del self._jobs[token]
        elif len(self._jobs) >= BACKLOG:
            raise ValueError("The job queue is full.")
        run, token = self._run, object()

        def settle(result, failed):
            """Hands the result to the node, or raises the failure of the work."""
            self._jobs.pop(token, None)
            self.graph.release()
            if active is not None and not active():
                return
            if failed:
                raise result
            if done is not None:
                done(result)

        def job():
            try:
                result, failed = work(), False
            except Exception as error:
                result, failed = error, True
            self.post(settle, result, failed, active=lambda: self._run is run)

        self._jobs[token] = self._worker.submit(job)


class ObjectNode(Node):
    """Uses a whole value while its input has a wire or holds a local value."""

    value_wired = False

    def relinked(self):
        wired = self.wired("value")
        if wired != self.value_wired:
            self.value_wired = wired
            self.touch("value")

    @property
    def uses_value(self):
        return self.value_wired or self.value is not None


class Missing(Node):
    """Stands in for a node whose plugin did not load, and keeps what a saved graph says of it.

    It has the ports that the links of the graph name.
    """

    def __init__(self, graph: "Graph", saved: dict, inputs: Iterable[str], outputs: Iterable[str]):
        self.saved = {key: saved[key] for key in SAVED if key in saved}
        self.TITLE = f"{saved['kind'].rpartition('.')[2]} (missing)"
        self.ports = {
            name: In(Trigger if count > 1 else Any, None) for name, count in Counter(inputs).items()
        }
        self.ports |= {name: Out(Any) for name in outputs}
        for name, port in self.ports.items():
            port.name = name
        super().__init__(graph)


# An output of a node and an input of a node that receives its values.
Link = tuple[Node, str, Node, str]
# The parts of a saved node that belong to the graph.
SAVED = ("kind", "stacks", "values", "locked", "files")


def node_kinds(classes: Iterable[type[Node]], known: dict[str, type[Node]] | None = None):
    """Index concrete classes by the plugin-qualified names they declare for saved graphs."""
    kinds = {} if known is None else known.copy()
    for cls in classes:
        kind = vars(cls).get("KIND")
        if not isinstance(kind, str) or not re.fullmatch(r"[\w-]+(?:\.[\w-]+)+", kind):
            raise ValueError(
                f"{cls.__module__}.{cls.__name__} must declare a plugin-qualified KIND."
            )
        owner = kinds.setdefault(kind, cls)
        if owner is not cls:
            raise ValueError(
                f"{owner.__module__}.{owner.__name__} and {cls.__module__}.{cls.__name__} "
                f"both declare KIND {kind!r}."
            )
    return kinds


def below(path: str, folder) -> str:
    """Names a file below a folder from that folder, with forward slashes."""
    if not path:
        return path
    absolute = pathlib.PurePath(os.path.abspath(path))
    try:
        return absolute.relative_to(os.path.abspath(folder)).as_posix()
    except ValueError:
        return str(absolute)


def located(path: str, folder) -> str:
    """Finds a file that a saved graph names from its folder."""
    if not path or pathlib.PurePath(path).is_absolute():
        return path
    return str(pathlib.PurePath(folder, path))


class Failure(str):
    """The message of a failure, with the node that failed."""

    def __new__(cls, text: str, node: Node):
        message = super().__new__(cls, text)
        message.node = node
        return message


class Graph:
    """Nodes, the links between their ports, and the scheduler that moves values along the links.

    A graph plays or pauses. While it plays, its nodes run and values move along the links. While
    it pauses, inputs still take values, but no output sends, and the updates of the nodes wait
    for the next play.

    One thread owns the graph and calls its methods. Other threads may call `send`, `emit`, and
    `queue`, which queue their work and call `wake`. The owner answers `wake` with a call to
    `flush`.

    `failed` takes the message of each failure. The message of a failure of a node is a
    `Failure`, which names the node.
    """

    def __init__(
        self,
        wake: Callable[[], None] = ignore,
        changed: Callable[[Node, str], None] = ignore,
        carried: Callable[[Link], None] = ignore,
        updated: Callable[[Node], None] = ignore,
        failed: Callable[[str], None] = ignore,
        edited: Callable[[], None] = ignore,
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
        self.closed = False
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
        # The update of each node that waits at a yield.
        self.turns: dict[Node, Generator] = {}
        # Within one delivery, downstream updates and emissions finish before upstream ones.
        self.stack: list[tuple[Node, Generator] | Callable] = []
        # The stacks whose latest update waits for background work downstream of its node.
        self.held: list[list] = []
        # Nodes that compute an update asynchronously, and the descendants that wait for them.
        self.unfinished: set[Node] = set()
        self.blocked: set[Node] = set()
        # The outputs that already sent a value this turn, and their later emissions in order.
        self.sent_now: set[tuple[Node, str]] = set()
        self.forwarded = []
        # The newest value of each output that sends only its latest, until the graph takes it.
        self.newest = {}
        self.lock = threading.Lock()
        # The Bool inputs that a Trigger output turned true and that turn false next.
        self.falls: deque[tuple[Node, str]] = deque()
        # Additional pulses that reached a Trigger input before its node updated.
        self.triggers: Counter[tuple[Node, str]] = Counter()
        self.replays: dict[tuple[Node, str], Link] = {}
        # The nodes that wait for an update, mapped to the names that `update` receives.
        self.dirty: dict[Node, set[str]] = {}
        # The thread inside `flush`.
        self.flushing = None
        # The message of each failure that lasts, by its node and the name of the work or of the
        # input that fails.
        self.failing: dict[tuple[Node, str], str] = {}

    def play(self):
        """Starts every node, then runs the updates that waited."""
        if self.playing or self.closed:
            return
        self.flush()
        self.playing = True
        for node in self.nodes:
            self.begin(node)
        self.wake()

    def close(self):
        """Detaches the editor and stops the graph, including callbacks from its workers."""
        self.closed = True
        self.wake = self.changed = self.carried = self.updated = self.failed = self.edited = ignore
        self.pause()

    def pause(self):
        """Stops every node. Each keeps its values."""
        if not self.playing:
            return
        self.playing = False
        self.generation += 1
        self.stack.clear()
        self.held.clear()
        self.forwarded.clear()
        self.triggers.clear()
        with self.lock:
            self.newest.clear()
        for node in self.nodes:
            self.end(node)

    def begin(self, node: Node):
        """Starts a run of a node."""
        node._run = object()
        node._jobs.clear()
        self.call(node.start)

    def end(self, node: Node):
        """Ends the run of a node, with the work that it posted and the jobs that wait."""
        node._run = None
        if node._worker is not None:
            node._worker.shutdown(wait=False, cancel_futures=True)
            node._worker = None
        if node._jobs:
            node._jobs.clear()
            self.release()
        if node in self.turns:
            self.call(self.turns.pop(node).close, node=node)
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
                self.begin(node)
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
                self.end(node)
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

    def adopt(self, links: list[Link]):
        """Takes a list of links in place of the links of the graph.

        Each new link delivers as `connect` describes, and each input that loses a link
        forgets as `disconnect` describes. Raises ValueError, and keeps the links it has, if
        the links close a loop or join ports whose types disagree.
        """
        old = self.links
        self.relink(links)
        kept = set(self.links)
        for target, port in dict.fromkeys(link[2:] for link in old if link not in kept):
            if port in target.inputs:
                self._unwire(target, port, restore_file=True)
        old = set(old)
        for link in self.links:
            if link not in old:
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
        if self.sources(target, port):
            return
        self.replays.pop((target, port), None)
        if restore_file and port in target.files:
            self.restore_file(target, port)
        elif target.inputs[port].default is None and target.values[port] is not None:
            target.values[port] = None
            self.changed(target, port)
            self.touch(target)

    def set_file(self, node: Node, port: str, path: str):
        """Selects a file for an unwired input. An empty path clears the selection."""
        descriptor = node.inputs[port]
        kind = descriptor.type
        label = f"{type(node).__name__}.{port}"
        if kind.load_file is None or self.sources(node, port):
            raise ValueError(f"{label} accepts files only as an unwired file input.")
        try:
            value = descriptor.read_file(node, path) if path else descriptor.default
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

    def emit(self, node: Node, port: str, value: object, kind: DataType | None = None):
        """Sends a value from an output to every input linked to it.

        A second value from the output in one turn of its node waits until the nodes downstream
        updated on the first. `kind` names the type that an output of type Any carries.
        """
        generation = self.generation
        if not self.playing:
            return
        if threading.get_ident() == self.flushing:
            if (node, port) in self.sent_now:
                self.forwarded.append(partial(self.spread, node, port, value, generation, kind))
            else:
                self.sent_now.add((node, port))
                self.spread(node, port, value, generation, kind)
        elif port in node.outputs and node.outputs[port].latest:
            with self.lock:
                waits = (node, port) in self.newest
                self.newest[node, port] = value, generation, kind
            if not waits:
                self.queue(partial(self.spread_newest, node, port), node)
        else:
            self.queue(partial(self.spread, node, port, value, generation, kind), node)

    def spread_newest(self, node: Node, port: str):
        """Sends the newest value of an output that sends only its latest."""
        with self.lock:
            value = self.newest.pop((node, port), None)
        if value is not None:
            self.spread(node, port, *value)

    def queue(
        self,
        action: Callable[[], None],
        node: Node | None = None,
        *,
        active: Callable[[], bool] | None = None,
        next_flush: bool = False,
        block: bool = True,
    ) -> bool:
        """Queues work for the graph. With block=False, a full backlog returns False.

        Work of a node runs as `call` runs plugin code. Use next_flush to let a flush end first.
        """
        if not block or threading.get_ident() != self.owner:
            while (
                self.playing
                and not self.closed
                and node in self.rank
                and self.pending.qsize() + self.deferred.qsize() >= BACKLOG
            ):
                if not block or (active is not None and not active()):
                    return False
                time.sleep(0.001)
        if self.closed:
            return False
        if node is not None:
            action = partial(self.call, action, node=node)
        work = action if active is None else lambda: active() and action()
        queue = self.deferred if next_flush else self.pending
        queue.put(work)
        self.wake()
        return True

    def advance(self, node: Node, turn: Generator):
        """Runs the update of a node up to its next yield, and queues the turn after that.

        The turn comes after the work that waits in the queue. Updates that yield within one
        delivery continue from the latest back, so one inside another finishes first.
        """
        self.sent_now.clear()
        self.call(next, turn, None, node=node)
        self.updated(node)
        if turn.gi_frame is None:
            del self.turns[node]
        else:
            self.stack.append((node, turn))

    def resume(self, stack: list):
        """Continues the latest update that waits in a stack, unless it ended since.

        An update whose node received inputs since ends here, and those inputs start a new one.
        The stack waits while a node downstream of the update has background work under way.
        """
        self.stack = stack
        node, turn = stack[-1]
        if self.turns.get(node) is not turn:
            stack.pop()
        elif node in self.dirty:
            stack.pop()
            del self.turns[node]
            self.call(turn.close, node=node)
        elif self.working_below(node):
            self.held.append(stack)
            self.stack = []
        else:
            stack.pop()
            self.advance(node, turn)

    def working_below(self, node: Node) -> bool:
        """Tells whether a node downstream of a node has background work under way."""
        if not any(other._jobs for other in self.rank):
            return False
        return any(target._jobs for target in self.descendants([node]))

    def descendants(self, nodes):
        """Yields each node that an output of the given nodes reaches."""
        seen, sources = set(), list(nodes)
        while sources:
            source = sources.pop()
            for out in source.outputs:
                for link in self.outgoing.get((source, out), ()):
                    target = link[2]
                    if target not in seen:
                        seen.add(target)
                        sources.append(target)
                        yield target

    def release(self):
        """Has each stack that waits for background work check that work again."""
        held, self.held = self.held, []
        for stack in held:
            self.queue(partial(self.resume, stack))

    def wait_for_update(self, node, waiting):
        """Holds a node's descendants until its asynchronous update supplies its outputs."""
        if waiting == (node in self.unfinished):
            return
        if waiting:
            self.unfinished.add(node)
        else:
            self.unfinished.remove(node)
        self.update_blocked()

    def update_blocked(self):
        blocked = set(self.descendants(self.unfinished))
        released = self.blocked - blocked
        self.blocked = blocked
        if self.playing and self.flushing is None and not self.dirty.keys().isdisjoint(released):
            self.wake()

    def flush(self, seconds: float | None = None, *, through_current: bool = False):
        """Runs queued values through the graph, for at most a number of seconds if given.

        While the graph plays, a node updates once per queued value, after every node upstream
        of it. With `through_current`, later arrivals wait for the next flush.
        Calls `wake` if work remains.
        """
        if self.closed:
            return
        deadline = None if seconds is None else time.monotonic() + seconds
        for _ in range(self.deferred.qsize()):
            self.pending.put(self.deferred.get())
        remaining = self.pending.qsize() if through_current else None
        self.flushing = threading.get_ident()
        idle = False
        try:
            while deadline is None or time.monotonic() < deadline:
                # A node whose update waits at a yield takes its next inputs at its next turn.
                available = self.dirty.keys() - self.blocked if self.blocked else self.dirty.keys()
                ready = available - self.turns.keys() if self.turns else available
                if self.playing and ready:
                    node = min(ready, key=self.rank.__getitem__)
                    self.sent_now.clear()
                    turn = self.call(node.update, self.dirty.pop(node))
                    if isinstance(turn, Generator):
                        self.turns[node] = turn
                        self.advance(node, turn)
                    else:
                        self.updated(node)
                elif self.falls and any(node not in self.blocked for node, _ in self.falls):
                    falls, self.falls = self.falls, deque()
                    for node, port in falls:
                        if node in self.blocked:
                            self.falls.append((node, port))
                        else:
                            self.deliver(node, port, False)
                elif (
                    self.playing
                    and self.triggers
                    and not available
                    and (pulses := [key for key in self.triggers if key[0] not in self.blocked])
                ):
                    for key in pulses:
                        count = self.triggers[key]
                        self.touch(*key)
                        if count == 1:
                            del self.triggers[key]
                        else:
                            self.triggers[key] -= 1
                elif self.stack:
                    if callable(self.stack[-1]):
                        self.stack.pop()()
                    else:
                        self.pending.put(partial(self.resume, self.stack))
                        self.stack = []
                elif remaining != 0 and not self.pending.empty():
                    self.sent_now.clear()
                    self.pending.get()()
                    if remaining is not None:
                        remaining -= 1
                else:
                    idle = True
                    break
                if self.forwarded:
                    self.stack.extend(reversed(self.forwarded))
                    self.forwarded.clear()
        finally:
            self.flushing = None
            scheduled = self.falls or self.stack or (self.playing and (self.dirty or self.triggers))
            if (not idle and scheduled) or not self.pending.empty() or not self.deferred.empty():
                self.wake()

    def dump(self, nodes: list[Node] | None = None, folder=None) -> dict:
        """Describes the nodes, their stacks, the own value of each input, and the links.

        Given nodes, describes those and the links between them. The description holds JSON
        data. It keeps a value that its type encodes as a number, a truth value, text, or a
        mapping. It leaves out the value of an input that a described link feeds. Given the
        folder of its file, it names each file below that folder from there.
        """
        nodes = self.nodes if nodes is None else nodes
        node_kinds(dict.fromkeys(type(node) for node in nodes if not isinstance(node, Missing)))
        index = {node: number for number, node in enumerate(nodes)}

        def place(path):
            return path if folder is None else below(path, folder)

        def encoded(node):
            for name, port in node.inputs.items():
                if not port.persist or node.values[name] is None or name in node.files:
                    continue
                if any(source in index for source, _ in self.sources(node, name)):
                    continue
                if port.type.default is None and port.type.encode is None:
                    continue
                value = node.values[name]
                if port.type.encode is not None:
                    value = port.type.encode(value)
                elif isinstance(value, dict):
                    try:
                        json.dumps(value)
                    except (TypeError, ValueError):
                        continue
                if port.type == Path and isinstance(value, str):
                    value = place(value)
                if isinstance(value, bool | int | float | str | dict):
                    yield name, value

        def described(node):
            if isinstance(node, Missing):
                return copy.deepcopy(node.saved)
            files = {port: place(path) for port, path in node.files.items()}
            return {
                "kind": type(node).KIND,
                "stacks": {name: keys.copy() for name, keys in node.stacks.items()},
                "values": dict(encoded(node)),
                **({"locked": sorted(node.locked)} if node.locked else {}),
                **({"files": files} if files else {}),
            }

        return {
            "version": VERSION,
            "nodes": [described(node) for node in nodes],
            "links": [
                [index[source], out, index[target], port]
                for source, out, target, port in self.links
                if source in index and target in index
            ],
        }

    def load(self, data: dict, classes: Iterable[type[Node]], folder=None) -> list[Node]:
        """Adds the nodes and the links of a description, and returns the nodes.

        Builds the nodes from the classes that the caller makes available. A `Missing` node
        stands in for each node of another class. Given the folder of the file, finds the
        files that the description names from there.
        """
        version = data.get("version")
        if type(version) is not int or version != VERSION:
            raise ValueError(f"Expected graph format {VERSION}, received {version!r}.")
        kinds = node_kinds(classes)
        ends = {}
        for source, out, target, port in data["links"]:
            ends.setdefault((target, In), []).append(port)
            ends.setdefault((source, Out), []).append(out)

        def place(path):
            return path if folder is None else located(path, folder)

        nodes = []
        absent = {}
        for number, saved in enumerate(data["nodes"]):
            kind = saved["kind"]
            if kind not in kinds:
                absent[kind] = None
                inputs, outputs = ends.get((number, In), ()), ends.get((number, Out), ())
                nodes.append(Missing(self, saved, inputs, outputs))
                continue
            node = self.create(kinds[kind], saved["stacks"])
            nodes.append(node)
            node.locked.update(saved.get("locked", ()))
            for port, path in saved.get("files", {}).items():
                if (
                    node.inputs[port].type.load_file is None
                    or not isinstance(path, str)
                    or not path
                ):
                    raise ValueError(f"Invalid file selection for {kind}.{port}.")
                node.files[port] = place(path)
            for port, value in saved["values"].items():
                if node.inputs[port].type == Path and isinstance(value, str):
                    value = place(value)
                node.values[port] = node.inputs[port].restore(value)
        links = [(nodes[s], out, nodes[t], port) for s, out, t, port in data["links"]]
        self.attach(nodes, links)
        for node, saved in zip(nodes, data["nodes"], strict=True):
            if not isinstance(node, Missing):
                for port in saved["values"]:
                    self.changed(node, port)
        if absent:
            # A new scene attaches its message display after the graph loads.
            self.queue(partial(self.failed, f"No plugin provides {', '.join(absent)}."))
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
                self.deliver(target, port, value, kind, wired=True)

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
        error = ValueError(f"{port}: {name} -> {takes.name} input mismatch")
        return self.refuse(target, port, error)

    def refuse(self, node, port, error, *, wired=True):
        """Reports a rejected value. A wire repeats a message only after the failure changes."""
        key = node, f"{port} input"
        detail = error if isinstance(error, ValueError) else f"{port}: {error}"
        message = f"{type(node).__name__}.{detail}"
        if wired:
            if self.failing.get(key) == message:
                return False
            self.failing[key] = message
        if isinstance(error, ValueError):
            log.warning("%s", message)
        else:
            log.exception("%s.%s failed to take a value", type(node).__name__, port)
        self.failed(Failure(message, node))
        return False

    def clear_input_failure(self, node, port):
        if self.failing.pop((node, f"{port} input"), None) is not None:
            self.updated(node)

    def touch(self, node: Node, name: str | None = None):
        """Marks a node for an update, which receives the name."""
        if node in self.rank:
            ports = self.dirty.setdefault(node, set())
            if name in ports and name in node.inputs and node.inputs[name].type == Trigger:
                self.triggers[node, name] += 1
            elif name is not None:
                ports.add(name)
            # An update that waits for background work ends at once on new inputs.
            if any(stack[-1][0] is node for stack in self.held):
                self.release()
            if self.flushing is None:
                self.wake()

    def deliver(
        self, node: Node, port: str, value: object, kind: DataType = Any, *, wired=False
    ) -> bool:
        """Gives an input a value. A Trigger input fires if the value turns true.

        A wire reports a failure of its input once, until the input takes a value or fails
        another way.
        """
        if node not in self.rank or port not in node.inputs:
            return False
        if value is not None:
            source = value_type(value) if kind == Any else kind
            if source.casts and (takes := node.inputs[port].type) != source:
                received = takes.received_type(source)
                if received != source and received in source.casts:
                    value = source.casts[received](value)
        try:
            value = node.inputs[port].receive(value)
        except Exception as error:
            return self.refuse(node, port, error, wired=wired)
        if self.failing:
            self.failing.pop((node, f"{port} input"), None)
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
                if self.deliver(target, name, value, kind, wired=True):
                    self.replays.pop((target, name), None)
                    if pulse and target.inputs[name].type == Bool:
                        self.falls.append((target, name))
                self.carried(link)
            else:
                if self.failing:
                    self.clear_input_failure(target, name)
                if pulse or (value and not previous):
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
        previous = self._incoming
        self._incoming, self.outgoing = incoming, outgoing
        # An input whose wires change reports its next failure.
        for target, port in previous.keys() | incoming.keys():
            if previous.get((target, port)) != incoming.get((target, port)):
                self.clear_input_failure(target, port)
        if self.unfinished:
            self.unfinished.difference_update(removed)
            self.update_blocked()
        for target, port in incoming:
            if (
                target.values[port] is not False
                and self.pulse_input(target, port)
                and (target, port) not in self.falls
            ):
                self.deliver(target, port, False)
        if removed:
            self.nodes[:] = [node for node in self.nodes if node not in removed]
        # The work that a held update waits for may no longer lie downstream of it.
        self.release()
        for node in rank:
            if type(node).relinked is not Node.relinked:
                self.call(node.relinked)

    def call(self, method: Callable, *args, node: Node | None = None):
        """Runs plugin code, returns its result, and lets the graph carry on if it fails.

        Blames the node of the method, or the given node for other work. Reports a failure,
        unless the previous call of the same work failed the same way.
        """
        owner = method.__self__ if node is None else node
        key = owner, getattr(getattr(method, "func", method), "__name__", "work")
        try:
            result = method(*args)
        except Exception as error:
            message = f"{type(owner).__name__}: {error}"
            if self.failing.get(key) != message:
                log.exception("%s.%s failed", type(owner).__name__, key[1])
                self.failed(Failure(message, owner))
            self.failing[key] = message
            return None
        if self.failing:
            self.failing.pop(key, None)
        return result
