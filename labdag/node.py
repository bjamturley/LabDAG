"""Node lifecycle, plugin callbacks, and background work."""

from __future__ import annotations

import copy
import re
import threading
from collections import Counter, deque
from collections.abc import Callable, Generator, Hashable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Generic, Self, TypeVar, cast

from labdag import types
from labdag.ports import In, Out, Stack
from labdag.types import DataType, Trigger

if TYPE_CHECKING:
    from labdag.graph import Graph

Returned = TypeVar("Returned")
# The editor widget that a node builds in figure().
FigureT = TypeVar("FigureT")

# The most items that a work queue holds before senders wait or fail.
BACKLOG = 1000


class Node(Generic[FigureT]):
    """A component on the graph. A subclass declares its ports and stacks as class attributes.

    A node with a figure names the figure's type: `class Plot(ld.Node[Chart])`.
    """

    KIND: ClassVar[str]
    ports: ClassVar[dict[str, In | Out | Stack]] = {}
    # The names that a node sets on itself. __init_subclass__ raises TypeError for a port that takes
    # one of these names or the name of a Node class attribute.
    USED: ClassVar[set[str]] = {
        "graph",
        "port_specs",
        "inputs",
        "outputs",
        "stacks",
        "next_keys",
        "values",
        "sent",
        "sent_types",
        "files",
        "locked",
    }

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        declared = {name: port for name, port in vars(cls).items() if isinstance(port, In | Out | Stack)}
        for name in declared:
            if name in cls.USED or name in vars(Node):
                raise TypeError(f"{cls.__name__} has a port named {name}, which a node uses itself.")
        ports = cls.ports | declared
        last = {name: port for name, port in ports.items() if getattr(port, "place", "") == "bottom"}
        cls.ports = {name: port for name, port in ports.items() if name not in last} | last

    def __init__(self, graph: Graph, *, port_specs: dict[str, In | Out | Stack] | None = None) -> None:
        self.graph = graph
        self.port_specs = self.ports if port_specs is None else port_specs
        self.run_token: object | None = None
        self.background_executor: ThreadPoolExecutor | None = None
        self.stack_choices: dict[tuple[str, str], tuple[tuple | dict[str, str], object]] = {}
        self.locked: set[str] = set()
        self.inputs = {name: copy.copy(port) for name, port in self.port_specs.items() if isinstance(port, In)}
        self.outputs = {name: port for name, port in self.port_specs.items() if isinstance(port, Out)}
        # Stable row keys in display order.
        self.stacks: dict[str, list[int]] = {
            name: [] for name, port in self.port_specs.items() if isinstance(port, Stack)
        }
        # The key that the next new entry of each stack takes.
        self.next_keys = dict.fromkeys(self.stacks, 0)
        # The latest value of each input.
        self.values = {name: port.initial_value() for name, port in self.inputs.items()}
        # The file selected for each input that accepts one.
        self.files: dict[str, str] = {}
        # The latest value of each output.
        self.sent: dict[str, object] = {}
        # The type of the last value each Any output sent.
        self.sent_types: dict[str, DataType] = {}
        # The future of each background job, by job token, until its result reaches the graph thread.
        self.background_jobs: dict[object, Future[None]] = {}

    def start(self) -> None:
        """Acquire resources for this run. The graph calls stop() on pause or removal."""

    def update(self, ports: set[str], /) -> Generator[None, None, None] | None:
        """Compute outputs from changed inputs, stack rows, or explicit dirty flags.

        The first update can receive an empty set. A generator can yield to let queued work
        and downstream nodes finish. New input or a stopped node cancels the generator.
        """

    def stop(self) -> None:
        """Release resources for this run when the graph pauses or removes the node."""

    def relinked(self) -> None:
        """Update port settings after a topology change, even while the graph pauses."""

    def hidden_ports(self) -> set[str]:
        """Return the names of ports or stacks to hide for the current inputs."""
        return set()

    def figure(self) -> FigureT | None:
        """Build an optional widget for the node in the editor.

        An interactive figure can implement bind_editor(scene) to edit inputs and stack entries.
        It appears above the stack and redraws on input edits even while the graph pauses.
        """

    def draw(self, figure: FigureT, /) -> None:
        """Refresh the figure that figure() built with the node's state.

        The editor calls this after update().
        """

    def touch(self, name: str | None = None) -> None:
        """Mark the node dirty. The next update receives the optional name in its ports set."""
        self.graph.mark_dirty(self, name)

    def fire(self, port: str) -> None:
        """Fire a Trigger port once."""
        self.graph.fire(self, port)

    def has_required_values(self) -> bool:
        """Return whether all required inputs hold a value."""
        return all(self.values[name] is not None for name, port in self.inputs.items() if port.is_required)

    def set_local(self, port: str, value: object) -> None:
        """Set an input's displayed and saved value without scheduling an update."""
        self.values[port] = self.inputs[port].receive(value)
        self.graph.changed(self, port)

    def set_stack_choices(self, stack: str, port: str, choices: tuple | dict[str, str], default: object) -> None:
        """Configure a choice input for current and future rows of this instance."""
        self.stack_choices[stack, port] = choices, default
        for entry in getattr(self, stack):
            name = entry.port(port)
            self.inputs[name].default = default
            self.set_choices(name, choices, self.values[name] if self.values[name] in choices else default)

    def is_wired(self, port: str) -> bool:
        """Return whether a link feeds this input."""
        return bool(self.graph.sources(self, port))

    def emit(self, port: str, value: object, kind: DataType | None = None) -> None:
        """Send a value through the named output. For an Any output, kind sets the wire type."""
        self.graph.emit(self, port, value, kind)

    def set_choices(self, port: str, choices: tuple | dict[str, str], value: object = ...) -> None:
        """Set the input's choices and optional current value without scheduling an update."""
        is_changed = self.inputs[port].choices != choices
        self.inputs[port].choices = choices
        if value is not ... and value != self.values[port]:
            self.values[port] = value
            is_changed = True
        if is_changed:
            self.graph.changed(self, port)

    def report(self, message: object) -> None:
        """Send a node failure to the graph's failure callback. Any thread may call this method."""
        failure = Failure(f": {message}", self)
        if threading.get_ident() == self.graph.owner:
            self.graph.failed(failure)
        else:
            self.graph.queue(partial(self.graph.failed, failure))

    def post(
        self,
        action: Callable,
        *args: object,
        active: Callable[[], bool] | None = None,
        should_block: bool = True,
    ) -> bool:
        """Queue action(*args) for the graph thread. Any thread may call this method.

        The graph skips the action if the node stops first or active() returns false. When the
        queue is full, a worker waits for space unless should_block=False requests an immediate
        False. The graph handles exceptions from the action as node failures.
        """
        run_token = self.run_token

        def is_current() -> bool:
            return run_token is not None and self.run_token is run_token and (active is None or active())

        return self.graph.queue(partial(action, *args), self, active=is_current, should_block=should_block)

    def background(
        self,
        work: Callable[[], Returned],
        done: Callable[[Returned], object] | None = None,
        *,
        should_keep_latest: bool = False,
        active: Callable[[], bool] | None = None,
        on_error: Callable[[], None] | None = None,
    ) -> None:
        """Run work() on the node's worker thread, one job at a time.

        Call this method on the graph thread. That thread calls done(result) or handles
        the exception as a node failure. Set should_keep_latest=True to replace queued jobs.
        When the node stops, it cancels queued jobs and discards outstanding results. An upstream
        generator that yields waits for these jobs. If active() returns false when a job
        finishes, the graph discards its result or exception. If work or done raises,
        the graph calls on_error() before it reports the exception.
        """
        if self.background_executor is None:
            self.background_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=type(self).__name__)
        if should_keep_latest:
            for token, future in list(self.background_jobs.items()):
                if future.cancel():
                    del self.background_jobs[token]
        elif len(self.background_jobs) >= BACKLOG:
            raise ValueError("The job queue is full.")
        run_token, token = self.run_token, object()

        def settle(outcome: Returned | Exception, /, *, has_failed: bool) -> None:
            """Deliver the outcome or raise the worker exception on the graph thread."""
            self.background_jobs.pop(token, None)
            self.graph.release_suspended()
            if active is not None and not active():
                return
            try:
                if has_failed:
                    raise cast("Exception", outcome)
                if done is not None:
                    done(cast("Returned", outcome))
            except Exception:
                if on_error is not None:
                    on_error()
                raise

        def job() -> None:
            try:
                outcome, has_failed = work(), False
            except Exception as error:  # noqa: BLE001 - Deliver worker failures on the graph thread.
                outcome, has_failed = error, True
            self.post(partial(settle, has_failed=has_failed), outcome, active=lambda: self.run_token is run_token)

        self.background_jobs[token] = self.background_executor.submit(job)


class SaveQueue:
    """Runs the saves of a node on its worker thread, one at a time, in the order they arrive.

    A new save takes the place of the last waiting save when both have the same target. Call
    finish() in the node's stop(), so that a pause waits until every save is on disk.
    """

    def __init__(self, node: Node) -> None:
        self.node = node
        # The target and the work of each save. The worker thread runs the first one.
        self.saves: deque[tuple[Hashable, Callable[[], object]]] = deque()
        # Whether a job of the worker thread holds the first save.
        self.is_running = False
        # The thread that runs a save holds this lock.
        self.lock = threading.Lock()

    def add(self, target: Hashable, save: Callable[[], object]) -> None:
        """Queue a save. Call this method on the graph thread."""
        if len(self.saves) > 1 and self.saves[-1][0] == target:
            self.saves[-1] = target, save
        else:
            self.saves.append((target, save))
            self.start()

    def start(self) -> None:
        """Hand the first save to the worker thread unless a job already holds it."""
        if self.saves and not self.is_running:
            self.is_running = True
            self.node.background(partial(self.run, self.saves), lambda _: self.wrote(), on_error=self.drop)

    def run(self, saves: deque[tuple[Hashable, Callable[[], object]]]) -> None:
        """Run the first save on the worker thread. A failed save stays first until drop() runs."""
        with self.lock:
            if saves:
                saves[0][1]()
                saves.popleft()

    def wrote(self) -> None:
        """Start the next save once the worker thread ends one."""
        self.is_running = False
        self.start()

    def drop(self) -> None:
        """Discard the save that failed on the worker thread, then start the next one."""
        self.saves.popleft()
        self.wrote()

    def finish(self) -> None:
        """Wait for the save on the worker thread, then run the waiting saves on this thread."""
        with self.lock:
            try:
                for _, save in self.saves:
                    save()
            finally:
                # A job that starts late on the worker thread finds no work.
                self.saves.clear()
                self.saves = deque()
                self.is_running = False


class ObjectNode(Node[FigureT]):
    """Uses a whole value while its input has a wire or holds a local value."""

    def __init__(self, graph: Graph) -> None:
        super().__init__(graph)
        self.is_value_wired = False

    def relinked(self) -> None:
        is_wired = self.is_wired("value")
        if is_wired != self.is_value_wired:
            self.is_value_wired = is_wired
            self.touch("value")

    @property
    def uses_value(self) -> bool:
        return self.is_value_wired or self.values["value"] is not None


class Missing(Node):
    """Preserve a saved node when its plugin is unavailable.

    The saved links supply the input and output port names.
    """

    def __init__(self, graph: Graph, saved: dict, inputs: Iterable[str], outputs: Iterable[str]) -> None:
        self.saved = {key: saved[key] for key in SAVED if key in saved}
        self.TITLE = f"{saved['kind'].rpartition('.')[2]} (missing)"
        ports: dict[str, In | Out | Stack] = {
            name: In(Trigger, None) if count > 1 else In(types.Any, None) for name, count in Counter(inputs).items()
        }
        ports |= {name: Out(types.Any) for name in outputs}
        for name, port in ports.items():
            port.name = name
        super().__init__(graph, port_specs=ports)


# An output of a node and an input of a node that receives its values.
Link = tuple[Node, str, Node, str]
# The parts of a saved node that belong to the graph.
SAVED = ("kind", "stacks", "values", "locked", "files")


def node_kinds(classes: Iterable[type[Node]], known: dict[str, type[Node]] | None = None) -> dict[str, type[Node]]:
    """Index concrete classes by the plugin-qualified names they declare for saved graphs."""
    kinds = {} if known is None else known.copy()
    for cls in classes:
        kind = vars(cls).get("KIND")
        if not isinstance(kind, str) or not re.fullmatch(r"[\w-]+(?:\.[\w-]+)+", kind):
            raise ValueError(f"{cls.__module__}.{cls.__name__} must declare a plugin-qualified KIND.")
        owner = kinds.setdefault(kind, cls)
        if owner is not cls:
            raise ValueError(
                f"{owner.__module__}.{owner.__name__} and {cls.__module__}.{cls.__name__} both declare KIND {kind!r}."
            )
    return kinds


class Failure(str):
    """The message of a failure: the class name of the node that failed, then the detail."""

    __slots__ = ("detail", "node")

    detail: str
    node: Node

    def __new__(cls, detail: str, node: Node) -> Self:
        message = super().__new__(cls, type(node).__name__ + detail)
        message.detail = detail
        message.node = node
        return message


def raise_failure(message: str) -> None:
    raise RuntimeError(message)
