"""Graph topology, input delivery, and the topological scheduler."""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Generator, Iterable
from functools import partial
from graphlib import CycleError, TopologicalSorter
from queue import SimpleQueue
from typing import TypeVar, cast

from labdag import serialization, types
from labdag.node import BACKLOG, Failure, Node, Wire, raise_failure
from labdag.ports import In, Out, Stack
from labdag.types import Bool, DataType, Trigger, find_value_type

NodeT = TypeVar("NodeT", bound=Node)
ReturnedT = TypeVar("ReturnedT")

# Seconds that a thread sleeps between checks of a full backlog before it queues work.
BACKLOG_POLL_SECONDS = 0.001

log = logging.getLogger(__name__)


def ignore(*args: object):
    pass


def _cast_for_input(descriptor: In, value: object, wire_type: DataType) -> object:
    """Apply an implicit wire cast before the input processes its value."""
    if value is not None:
        source = find_value_type(value) if wire_type == types.Any else wire_type
        received = descriptor.type.resolve_received_type(source)
        if received is not None and received is not source:
            value = types.cast(source, received, value)
    return descriptor.receive(value)


class Graph:
    """Schedule node updates in topological order and propagate values along wires.

    The thread that creates the graph owns its topology and calls flush(). Other threads can
    queue input or output delivery with send(), emit(), and fire(). The wake callback tells
    the owner that work waits in the queue.

    A paused graph accepts input edits. A running graph also executes node updates and sends
    outputs. Node exceptions propagate to the caller unless failed handles them.
    """

    def __init__(
        self,
        wake: Callable[[], None] = ignore,
        changed: Callable[[Node, str], None] = ignore,
        carried: Callable[[Wire], None] = ignore,
        updated: Callable[[Node], None] = ignore,
        failed: Callable[[str], None] = raise_failure,
    ):
        self.wake = wake
        # Receives each node and port whose latest value changes.
        self.changed = changed
        # Receives each wire that carries a value from its output to its input.
        self.carried = carried
        # Receives each node after it updates.
        self.updated = updated
        self.failed = failed
        self.is_playing = False
        self.is_closed = False
        self.generation = 0
        self.nodes: list[Node] = []
        self.wires: list[Wire] = []
        self._incoming: dict[tuple[Node, str], list[tuple[Node, str]]] = {}
        self._outgoing: dict[tuple[Node, str], list[Wire]] = {}
        # The position of each node in an order that puts sources before the nodes they feed.
        self.rank: dict[Node, int] = {}
        self.owner = threading.get_ident()
        self.pending = SimpleQueue()
        self.deferred = SimpleQueue()
        # The update of each node that waits at a yield.
        self.active_generators: dict[Node, Generator] = {}
        # The last-in, first-out stack of suspended updates and forwarded emissions in one delivery.
        # Downstream work finishes before upstream work.
        self.continuations: list[tuple[Node, Generator] | Callable] = []
        # The continuation stacks whose top update waits for background work downstream of its node.
        self.suspended_generators: list[list] = []
        # Nodes that compute an update asynchronously, and the descendants that wait for them.
        self.unfinished: set[Node] = set()
        self.blocked: set[Node] = set()
        # The outputs that already sent a value this turn, and their later emissions in order.
        self.sent_now: set[tuple[Node, str]] = set()
        self.forwarded = []
        # The newest value of each output that sends only its latest, until the graph takes it.
        self.newest = {}
        self.lock = threading.Lock()
        # Inputs that return to false after their pulse reaches downstream nodes.
        self.pending_pulse_resets: deque[tuple[Node, str]] = deque()
        # Additional pulses that reached a Trigger input before its node updated.
        self.queued_pulses: Counter[tuple[Node, str]] = Counter()
        # Previous Boolean levels on trigger wires after implicit casts.
        self._trigger_levels: dict[Wire, bool] = {}
        self.replays: dict[tuple[Node, str], Wire] = {}
        # The nodes that wait for an update, mapped to the names that `update` receives.
        self.dirty: dict[Node, set[str]] = {}
        # The thread inside `flush`.
        self.flush_thread = None
        # The message of each failure that lasts, by its node and the name of the work or of the
        # input that fails.
        self._failures: dict[tuple[Node, str], str] = {}

    def play(self):
        """Apply queued edits, start each node, and wake the scheduler."""
        if self.is_playing or self.is_closed:
            return
        self.flush()
        self.is_playing = True
        try:
            for node in self.nodes:
                self.start_node(node)
        except Exception:
            self.pause()
            raise
        self.wake()

    def close(self):
        """Detaches the editor and stops the graph, including callbacks from its workers."""
        self.is_closed = True
        self.wake = self.changed = self.carried = self.updated = ignore
        if self.failed is not raise_failure:
            self.failed = ignore
        try:
            self.pause()
        finally:
            self.failed = ignore

    def pause(self):
        """Stops every node. Each keeps its values."""
        if not self.is_playing:
            return
        self.is_playing = False
        self.generation += 1
        self.continuations.clear()
        self.suspended_generators.clear()
        self.forwarded.clear()
        self.queued_pulses.clear()
        with self.lock:
            self.newest.clear()
        self._stop_nodes(self.nodes)

    def _stop_nodes(self, nodes: Iterable[Node]):
        errors = []
        for node in nodes:
            if node.run_token is not None:
                try:
                    self.stop_node(node)
                except Exception as error:  # noqa: BLE001 - Stop every node before reporting shutdown failures.
                    errors.append(error)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup("Nodes failed to stop", errors)

    def start_node(self, node: Node):
        """Starts a run of a node."""
        node.run_token = object()
        node.background_jobs.clear()
        self.call(node.start)

    def stop_node(self, node: Node):
        """Ends the run of a node, with the work that it posted and the jobs that wait."""
        node.run_token = None
        if node.background_executor is not None:
            node.background_executor.shutdown(wait=False, cancel_futures=True)
            node.background_executor = None
        if node.background_jobs:
            node.background_jobs.clear()
            self.release_suspended()
        try:
            if node in self.active_generators:
                self.call(self.active_generators.pop(node).close, node=node)
        finally:
            self.call(node.stop)

    def add(self, cls: type[NodeT], stacks: dict[str, list[int]] | None = None) -> NodeT:
        """Create and attach a node. Without explicit entry keys, each stack starts with one entry."""
        node = self.create(cls, stacks)
        self.attach([node])
        return node

    def create(self, cls: type[NodeT], stacks: dict[str, list[int]] | None = None) -> NodeT:
        """Builds a detached node with its initial stack entries."""
        node = cls(self)
        for stack in node.stacks:
            keys = [0] if stacks is None else stacks[stack]
            for key in keys:
                self.push(node, stack, key)
            for _ in range(cast("Stack", node.port_specs[stack]).minimum - len(keys)):
                self.push(node, stack)
        return node

    def attach(self, nodes: Iterable[Node], wires: Iterable[Wire] = ()):
        """Adds a complete group to the graph before its nodes start."""
        nodes = list(nodes)
        previous_wires = self.wires
        self.rewire([*previous_wires, *wires], nodes)
        self.nodes.extend(nodes)
        try:
            for node in nodes:
                self.dirty.setdefault(node, set()).update(name for name, keys in node.stacks.items() if keys)
                for port in node.files:
                    if self.find_sources(node, port):
                        continue
                    if self.failed is raise_failure:
                        self.set_file(node, port, node.files[port])
                    else:
                        self.restore_file(node, port)
            if self.is_playing:
                for node in nodes:
                    self.start_node(node)
        except Exception:
            self._detach(nodes, previous_wires)
            raise
        self.wake()

    def remove(self, *nodes: Node) -> list[Wire]:
        """Removes nodes together and returns their wires in order for undo."""
        removed = dict.fromkeys(nodes)
        if not removed:
            return []
        kept = [wire for wire in self.wires if wire[0] not in removed and wire[2] not in removed]
        return self._detach(removed, kept)

    def _detach(self, nodes: Iterable[Node], wires: list[Wire]) -> list[Wire]:
        removed = dict.fromkeys(nodes)
        incident = [wire for wire in self.wires if wire[0] in removed or wire[2] in removed]
        self.rewire(wires, removed=removed)
        for key in list(self.queued_pulses):
            if key[0] in removed:
                del self.queued_pulses[key]
        self.pending_pulse_resets = deque(key for key in self.pending_pulse_resets if key[0] not in removed)
        for target, port in dict.fromkeys(wire[2:] for wire in incident):
            self._unwire(target, port, should_restore_file=target not in removed)
        for node in removed:
            self.dirty.pop(node, None)
        self._stop_nodes(removed)
        return incident

    def readmit(self, nodes: list[Node], wires: list[Wire]):
        """Takes removed nodes and removed wires back into the graph.

        The wires deliver as new wires do. Raises ValueError, and leaves the nodes and the
        wires out, if the wires close a loop or join ports whose types disagree.
        """
        self.attach(nodes, wires)
        for wire in wires:
            self.initialize_input(wire)

    @staticmethod
    def format_stack_port(stack: str, key: int, name: str) -> str:
        """Return the internal identifier of a port of a stack entry."""
        return f"{stack}.{key}.{name}"

    def push(self, node: Node, stack: str, key: int | None = None):
        """Adds an entry to a stack on a node: a copy of each port that the stack declares.

        Without a key, the entry takes one that the stack never used.
        """
        key = node.next_keys[stack] if key is None else key
        node.next_keys[stack] = max(node.next_keys[stack], key + 1)
        node.stacks[stack].append(key)
        for name, declared in cast("Stack", node.port_specs[stack]).ports.items():
            port = copy.copy(declared)
            port.name = self.format_stack_port(stack, key, name)
            port.beside = port.beside and self.format_stack_port(stack, key, port.beside)
            if isinstance(port, In):
                if (stack, name) in node.stack_choices:
                    port.choices, port.default = node.stack_choices[stack, name]
                node.inputs[port.name] = port
                node.values[port.name] = port.copy_default()
            else:
                port.like = port.like and self.format_stack_port(stack, key, port.like)
                node.outputs[port.name] = port
        self.mark_dirty(node, stack)

    def pop(self, node: Node, stack: str, key: int):
        """Removes an entry from a stack on a node, with its ports and their wires."""
        minimum = cast("Stack", node.port_specs[stack]).minimum
        if len(node.stacks[stack]) <= minimum:
            raise ValueError(f"{type(node).__name__}.{stack} requires at least {minimum} entries.")
        prefix = f"{stack}.{key}."
        for source, out, target, port in list(self.wires):
            is_inbound = target is node and port.startswith(prefix)
            is_outbound = source is node and out.startswith(prefix)
            if is_inbound or is_outbound:
                self.disconnect(source, out, target, port, should_restore_file=not is_inbound)
        node.stacks[stack].remove(key)
        node.locked = {name for name in node.locked if not name.startswith(prefix)}
        self.pending_pulse_resets = deque(
            (target, name)
            for target, name in self.pending_pulse_resets
            if target is not node or not name.startswith(prefix)
        )
        for name in node.inputs:
            if name.startswith(prefix):
                self.queued_pulses.pop((node, name), None)
                if node in self.dirty:
                    self.dirty[node].discard(name)
        for ports in (
            node.inputs,
            node.outputs,
            node.values,
            node.sent,
            node.sent_types,
            node.files,
        ):
            for name in [name for name in ports if name.startswith(prefix)]:
                del ports[name]
        self.mark_dirty(node, stack)

    def move(self, node: Node, stack: str, key: int, place: int):
        """Moves an entry of a stack on a node to a place in the stack's order."""
        node.stacks[stack].remove(key)
        node.stacks[stack].insert(place, key)
        self.mark_dirty(node, stack)

    def connect(self, source: Node, out: str, target: Node, port: str, *, replace: Wire | None = None):
        """Wires an output to an input. A Trigger input keeps its other wires.

        A wire into any other input takes the place of the wire the input has, and delivers the
        latest value of the output. A Bool input takes no past value of a Trigger output. An
        input without a value of its own forgets the value it has. Raises ValueError if the wire
        closes a loop or joins ports whose types disagree. To move a wire, pass its previous wire
        as `replace`. The graph drops that wire only after the proposed wires pass these checks.
        """
        wire = (source, out, target, port)
        wires = [old for old in self.wires if old != replace]
        wires.append(wire)
        self.rewire(wires)
        if replace is not None:
            self._unwire(*replace[2:], should_restore_file=True)
        self.initialize_input(wire)

    def adopt(self, wires: list[Wire]):
        """Replace the graph's wires with the supplied list.

        Each new wire delivers as `connect` describes, and each input that loses a wire
        forgets as `disconnect` describes. Raises ValueError, and keeps the wires it has, if
        the wires close a loop or join ports whose types disagree.
        """
        old = self.wires
        self.rewire(wires)
        kept = set(self.wires)
        for target, port in dict.fromkeys(wire[2:] for wire in old if wire not in kept):
            if port in target.inputs:
                self._unwire(target, port, should_restore_file=True)
        old = set(old)
        for wire in self.wires:
            if wire not in old:
                self.initialize_input(wire)

    def initialize_input(self, wire: Wire):
        """Initialize the target input after a new connection."""
        source, out, target, port = wire
        is_trigger = target.inputs[port].type == Trigger
        self.replays.pop((target, port), None)
        is_pulse = self.is_pulse_input(target, port)
        if is_pulse or (not is_trigger and out in source.sent):
            self.replays[target, port] = wire
            self.queue(partial(self.replay, wire, False if is_pulse else source.sent[out]))
        elif target.values[port] is not None and (port in target.files or target.inputs[port].default is None):
            target.values[port] = None
            self.changed(target, port)
            self.mark_dirty(target)

    def disconnect(self, source: Node, out: str, target: Node, port: str, *, should_restore_file: bool = True):
        """Removes a wire. An input without a value of its own forgets the value it has."""
        self.rewire([wire for wire in self.wires if wire != (source, out, target, port)])
        self._unwire(target, port, should_restore_file=should_restore_file)

    def _unwire(self, target: Node, port: str, *, should_restore_file: bool):
        if self.find_sources(target, port):
            return
        self.replays.pop((target, port), None)
        if should_restore_file and port in target.files:
            self.restore_file(target, port)
        elif target.inputs[port].default is None and target.values[port] is not None:
            target.values[port] = None
            self.changed(target, port)
            self.mark_dirty(target)

    def set_file(self, node: Node, port: str, path: str):
        """Selects a file for an unwired input. An empty path clears the selection."""
        descriptor = node.inputs[port]
        wire_type = descriptor.type
        label = f"{type(node).__name__}.{port}"
        if wire_type.load_file is None or self.find_sources(node, port):
            raise ValueError(f"{label} accepts files only as an unwired file input.")
        try:
            value = descriptor.read_file(node, path) if path else descriptor.copy_default()
        except Exception as error:
            raise ValueError(f"{label}: Cannot open {path}: {error}") from error
        if wire_type.is_union:
            previous, node.values[port] = node.values[port], value
            try:
                self.rewire(self.wires)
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
            node.values[port] = node.inputs[port].copy_default()
            self.changed(node, port)
            self.mark_dirty(node)
            # A new scene attaches its message display after the graph loads.
            self.queue(partial(self.failed, str(error)))

    def expand_hidden_ports(self, node: Node) -> frozenset[str]:
        """Expand hidden stack names to include every port in those stacks."""
        hidden = frozenset(self.call(node.find_hidden_ports) or ())
        if not hidden.intersection(node.stacks):
            return hidden
        return hidden.union(name for name in (*node.inputs, *node.outputs) if name.partition(".")[0] in hidden)

    def copy_failures(self) -> dict[tuple[Node, str], str]:
        """Return a snapshot of current node and input failures."""
        return self._failures.copy()

    def find_outgoing_wires(self, node: Node, port: str) -> tuple[Wire, ...]:
        return tuple(self._outgoing.get((node, port), ()))

    def restore_files(self, node: Node, files: dict[str, str]):
        """Restore file selections from history, including selections behind wires."""
        for port in node.files.keys() - files.keys():
            if node.is_wired(port):
                del node.files[port]
            else:
                self.set_file(node, port, "")
        for port, path in files.items():
            if node.files.get(port) != path:
                node.files[port] = path
                if not node.is_wired(port):
                    self.restore_file(node, port)

    def create_for_file(self, cls: type[Node], port: str, path: str) -> Node:
        """Prepare a detached node for a file drop. Attachment loads selected files."""
        node = self.create(cls)
        if node.inputs[port].type.load_file:
            node.files[port] = path
        else:
            node.values[port] = path
        return node

    def fire(self, node: Node, port: str):
        """Send one pulse through a Trigger output or deliver one to a Trigger input."""
        descriptor = node.outputs.get(port) or node.inputs[port]
        if descriptor.type != Trigger:
            raise ValueError(f"{port} requires a Trigger port.")
        if isinstance(descriptor, Out):
            self.emit(node, port, value=True)
        elif threading.get_ident() == self.flush_thread:
            self._pulse(node, port, descriptor)
        else:
            self.queue(partial(self._pulse, node, port, descriptor), node)

    def _pulse(self, node: Node, port: str, descriptor: In):
        if node in self.rank and node.inputs.get(port) is descriptor:
            node.values[port] = True
            self.changed(node, port)
            self.mark_dirty(node, port)
            self.pending_pulse_resets.append((node, port))

    def find_sources(self, node: Node, port: str) -> list[tuple[Node, str]]:
        """Lists the node and output name for each data source of an input."""
        return list(self._incoming.get((node, port), ()))

    def resolve(self, node: Node, port: str) -> DataType:
        """Finds the type that a port carries.

        An output of type Any that is like an input carries what that input carries. An input
        carries the type that its wires send, or its own type without wires.
        """
        return self._resolve(node, port, self._incoming)

    def _resolve(self, node: Node, port: str, incoming: dict[tuple[Node, str], list[tuple[Node, str]]]) -> DataType:
        declared = node.outputs.get(port)
        if declared:
            if declared.type != types.Any or not declared.like:
                return declared.type
            port = declared.like
            wire_type = self._resolve(node, port, incoming)
            if (node, port) in incoming:
                return declared.resolve_carried_type(wire_type, None)
            # A proposed disconnection still has the value from the old wire.
            local = node.values[port] if (node, port) not in self._incoming else None
            return declared.resolve_carried_type(types.Any if wire_type.is_union else wire_type, local)
        takes = node.inputs[port].type
        sends = {self._resolve(*source, incoming) for source in incoming.get((node, port), ())}
        if len(sends) == 1:
            source = sends.pop()
            return takes.resolve_received_type(source) or source
        return takes

    def send(self, node: Node, port: str, value: object):
        """Delivers a value to an input."""
        if threading.get_ident() == self.flush_thread:
            self.deliver(node, port, value)
        else:
            self.queue(partial(self.deliver, node, port, value), node)

    def resolve_input_type(self, node: Node, port: str) -> DataType:
        """Returns the wire type, or the latest value's type on an Any wire."""
        wire_type = self.resolve(node, port)
        if wire_type == types.Any or wire_type.is_union:
            for source, out in self.find_sources(node, port):
                sent = source.sent_types.get(out, types.Any)
                return node.inputs[port].type.resolve_received_type(sent) or sent
            return types.Any
        return wire_type

    def emit(self, node: Node, port: str, value: object, wire_type: DataType | None = None):
        """Sends a value from an output to every input wired to it.

        A second value from the output in one turn of its node waits until the nodes downstream
        update on the first. `wire_type` names the type that an output of type Any carries.
        """
        generation = self.generation
        if not self.is_playing:
            return
        if threading.get_ident() == self.flush_thread:
            if (node, port) in self.sent_now:
                self.forwarded.append(partial(self.propagate, node, port, value, generation, wire_type))
            else:
                self.sent_now.add((node, port))
                self.propagate(node, port, value, generation, wire_type)
        elif port in node.outputs and node.outputs[port].should_keep_latest:
            with self.lock:
                is_queued = (node, port) in self.newest
                self.newest[node, port] = value, generation, wire_type
            if not is_queued:
                self.queue(partial(self.propagate_newest, node, port), node)
        else:
            self.queue(partial(self.propagate, node, port, value, generation, wire_type), node)

    def propagate_newest(self, node: Node, port: str):
        """Sends the newest value of an output that sends only its latest."""
        with self.lock:
            newest = self.newest.pop((node, port), None)
        if newest is not None:
            self.propagate(node, port, *newest)

    def queue(
        self,
        action: Callable[[], object],
        node: Node | None = None,
        *,
        is_active: Callable[[], bool] | None = None,
        should_defer: bool = False,
        should_block: bool = True,
    ) -> bool:
        """Queues work for the graph. With should_block=False, a full backlog returns False.

        Work of a node runs as `call` runs plugin code. Use should_defer to let a flush end first.
        """
        if not should_block or threading.get_ident() != self.owner:
            while (
                self.is_playing
                and not self.is_closed
                and node in self.rank
                and self.pending.qsize() + self.deferred.qsize() >= BACKLOG
            ):
                if not should_block or (is_active is not None and not is_active()):
                    return False
                time.sleep(BACKLOG_POLL_SECONDS)
        if self.is_closed:
            return False
        if node is not None:
            action = partial(self.call, action, node=node)
        work = action if is_active is None else lambda: is_active() and action()
        queue = self.deferred if should_defer else self.pending
        queue.put(work)
        self.wake()
        return True

    def advance(self, node: Node, turn: Generator):
        """Advance an update generator to its next yield or return.

        Queued work runs before the generator resumes. If several generators yield during
        one delivery, the scheduler resumes the innermost one first.
        """
        self.sent_now.clear()
        exhausted = object()

        def advance_once() -> bool:
            return next(turn, exhausted) is not exhausted

        has_yielded = False
        try:
            has_yielded = self.call(advance_once, node=node)
        finally:
            if has_yielded:
                self.continuations.append((node, turn))
            else:
                del self.active_generators[node]
        self.updated(node)

    def resume(self, continuations: list):
        """Resume the generator at the top of the continuation stack once downstream jobs finish.

        New input marks the node dirty and cancels its suspended generator. The scheduler
        then starts a new update for that input.
        """
        self.continuations = continuations
        node, turn = continuations[-1]
        if self.active_generators.get(node) is not turn:
            continuations.pop()
        elif node in self.dirty:
            continuations.pop()
            del self.active_generators[node]
            self.call(turn.close, node=node)
        elif self.has_downstream_jobs(node):
            self.suspended_generators.append(continuations)
            self.continuations = []
        else:
            continuations.pop()
            self.advance(node, turn)

    def has_downstream_jobs(self, node: Node) -> bool:
        """Return whether any downstream node has an outstanding background job."""
        if not any(other.background_jobs for other in self.rank):
            return False
        return any(target.background_jobs for target in self.walk_descendants([node]))

    def walk_descendants(self, nodes: Iterable[Node]) -> Iterable[Node]:
        """Yields each node that an output of the given nodes reaches."""
        seen, sources = set(), list(nodes)
        while sources:
            source = sources.pop()
            for out in source.outputs:
                for wire in self._outgoing.get((source, out), ()):
                    target = wire[2]
                    if target not in seen:
                        seen.add(target)
                        sources.append(target)
                        yield target

    def release_suspended(self):
        """Queue a resume attempt for each continuation stack that awaits downstream jobs."""
        suspended_generators, self.suspended_generators = self.suspended_generators, []
        for continuations in suspended_generators:
            self.queue(partial(self.resume, continuations))

    def wait_for_update(self, node: Node, *, is_waiting: bool):
        """Holds a node's descendants until its asynchronous update supplies its outputs."""
        if is_waiting == (node in self.unfinished):
            return
        if is_waiting:
            self.unfinished.add(node)
        else:
            self.unfinished.remove(node)
        self.update_blocked()

    def update_blocked(self):
        blocked = set(self.walk_descendants(self.unfinished))
        released = self.blocked - blocked
        self.blocked = blocked
        if self.is_playing and self.flush_thread is None and not self.dirty.keys().isdisjoint(released):
            self.wake()

    def flush(self, seconds: float | None = None, *, should_limit_to_pending: bool = False):
        """Runs queued values through the graph, for at most a number of seconds if given.

        While the graph plays, a node updates once per queued value, after every node upstream
        of it. With `should_limit_to_pending`, later arrivals wait for the next flush.
        Calls `wake` if work remains.
        """
        if self.is_closed:
            return
        deadline = None if seconds is None else time.monotonic() + seconds
        for _ in range(self.deferred.qsize()):
            self.pending.put(self.deferred.get())
        remaining = self.pending.qsize() if should_limit_to_pending else None
        self.flush_thread = threading.get_ident()
        is_idle = False
        try:
            while deadline is None or time.monotonic() < deadline:
                # A node whose update waits at a yield takes its next inputs at its next turn.
                available = self.dirty.keys() - self.blocked if self.blocked else self.dirty.keys()
                ready = available - self.active_generators.keys() if self.active_generators else available
                if self.is_playing and ready:
                    node = min(ready, key=self.rank.__getitem__)
                    self.sent_now.clear()
                    ports = self.dirty.pop(node)
                    turn = self.call(node.update, ports) if node.has_required_values() else None
                    if isinstance(turn, Generator):
                        self.active_generators[node] = turn
                        self.advance(node, turn)
                    else:
                        self.updated(node)
                elif (
                    self.is_playing
                    and self.pending_pulse_resets
                    and any(
                        node not in self.blocked and port not in self.dirty.get(node, ())
                        for node, port in self.pending_pulse_resets
                    )
                ):
                    pending_pulse_resets, self.pending_pulse_resets = (
                        self.pending_pulse_resets,
                        deque(),
                    )
                    for node, port in pending_pulse_resets:
                        if node in self.blocked or port in self.dirty.get(node, ()):
                            self.pending_pulse_resets.append((node, port))
                        else:
                            self.deliver(node, port, value=False)
                elif (
                    self.is_playing
                    and self.queued_pulses
                    and not available
                    and (pulses := [key for key in self.queued_pulses if key[0] not in self.blocked])
                ):
                    for key in pulses:
                        count = self.queued_pulses[key]
                        node, port = key
                        if node.values[port] is True:
                            self.mark_dirty(node, port)
                        else:
                            self._pulse(node, port, node.inputs[port])
                        if count == 1:
                            del self.queued_pulses[key]
                        else:
                            self.queued_pulses[key] -= 1
                elif self.continuations:
                    action = self.continuations[-1]
                    if callable(action):
                        self.continuations.pop()
                        action()
                    else:
                        self.pending.put(partial(self.resume, self.continuations))
                        self.continuations = []
                elif remaining != 0 and not self.pending.empty():
                    self.sent_now.clear()
                    self.pending.get()()
                    if remaining is not None:
                        remaining -= 1
                else:
                    is_idle = True
                    break
                if self.forwarded:
                    self.continuations.extend(reversed(self.forwarded))
                    self.forwarded.clear()
        finally:
            self.flush_thread = None
            has_scheduled_work = bool(
                self.pending_pulse_resets
                or self.continuations
                or (self.is_playing and (self.dirty or self.queued_pulses))
            )
            if (not is_idle and has_scheduled_work) or not self.pending.empty() or not self.deferred.empty():
                self.wake()

    def dump(self, nodes: list[Node] | None = None, folder: str | os.PathLike[str] | None = None) -> dict:
        """Serialize the selected nodes and their wires."""
        return serialization.dump(self, nodes, folder)

    def load(
        self,
        saved_graph: dict,
        classes: Iterable[type[Node]],
        folder: str | os.PathLike[str] | None = None,
    ) -> list[Node]:
        """Restore nodes and wires from a serialized graph."""
        return serialization.load(self, saved_graph, classes, folder)

    def replay(self, wire: Wire, value: object):
        """Delivers the value that a new wire carries unless a newer delivery or wire supersedes it."""
        target, port = wire[2:]
        if self.replays.get((target, port)) is wire:
            del self.replays[target, port]
            source, out = wire[:2]
            wire_type = source.sent_types.get(out, source.outputs[out].type)
            if self.is_pulse_input(target, port):
                if target.values[port] is not False:
                    self.deliver(target, port, value=False)
            elif self.can_deliver(wire, wire_type, value):
                self.deliver(target, port, value, wire_type, is_wired=True)

    def is_pulse_input(self, node: Node, port: str) -> bool:
        """A Bool input follows pulses when its source carries Trigger values."""
        return node.inputs[port].type == Bool and self.resolve_input_type(node, port) == Trigger

    def can_deliver(self, wire: Wire, wire_type: DataType, value: object) -> bool:
        """Checks the value on a dynamic wire against its receiving input."""
        target, port = wire[2:]
        takes = target.inputs[port].type
        if wire_type == types.Any and value is not None:
            if types.Any in (takes, *takes.takes):
                return True
            name = type(value).__name__
        else:
            if takes.can_accept(wire_type):
                return True
            name = wire_type.name
        error = ValueError(f"{port}: {name} -> {takes.name} input mismatch")
        return self.refuse(target, port, error)

    def refuse(self, node: Node, port: str, error: Exception, *, is_wired: bool = True) -> bool:
        """Reports a rejected value. A wire repeats a message only after the failure changes."""
        if self.failed is raise_failure:
            raise error
        key = node, f"{port} input"
        detail = error if isinstance(error, ValueError) else f"{port}: {error}"
        message = Failure(f".{detail}", node)
        if is_wired:
            if self._failures.get(key) == message:
                return False
            self._failures[key] = message
        if isinstance(error, ValueError):
            log.warning("%s", message)
        else:
            log.error("%s.%s failed to take a value", type(node).__name__, port, exc_info=error)
        self.failed(message)
        return False

    def clear_input_failure(self, node: Node, port: str):
        if self._failures.pop((node, f"{port} input"), None) is not None:
            self.updated(node)

    def mark_dirty(self, node: Node, name: str | None = None):
        """Schedule a node update and add the optional name to its set of changed ports."""
        if node in self.rank:
            ports = self.dirty.setdefault(node, set())
            if name in ports and name in node.inputs and node.inputs[name].type == Trigger:
                self.queued_pulses[node, name] += 1
            elif name is not None:
                ports.add(name)
            # An update that waits for background work ends at once on new inputs.
            if any(continuations[-1][0] is node for continuations in self.suspended_generators):
                self.release_suspended()
            if self.flush_thread is None:
                self.wake()

    def deliver(
        self,
        node: Node,
        port: str,
        value: object,
        wire_type: DataType = types.Any,
        *,
        is_wired: bool = False,
    ) -> bool:
        """Gives an input a value. A Trigger input fires if the value changes to true.

        A wire reports a failure of its input once, until the input takes a value or fails
        another way.
        """
        if node not in self.rank or port not in node.inputs:
            return False
        try:
            value = _cast_for_input(node.inputs[port], value, wire_type)
        except Exception as error:  # noqa: BLE001 - Report failures from plugin callbacks.
            return self.refuse(node, port, error, is_wired=is_wired)
        if self._failures:
            self._failures.pop((node, f"{port} input"), None)
        previous, node.values[port] = node.values[port], value
        self.changed(node, port)
        if node.inputs[port].type != Trigger or (value and not previous):
            self.mark_dirty(node, port)
        return True

    def propagate(self, node: Node, port: str, value: object, generation: int, wire_type: DataType | None = None):
        """Sends a value along the wires of an output.

        A wire into a Trigger input carries the value only if it fires the input. A Bool input
        that takes a value of a Trigger output returns to false after the updates that follow.
        """
        if generation != self.generation or node not in self.rank or port not in node.outputs:
            return
        previous, node.sent[port] = node.sent.get(port), value
        output = node.outputs[port]
        is_dynamic = output.type == types.Any or output.type.is_union
        previous_kind = node.sent_types.get(port) if is_dynamic else output.type
        if is_dynamic:
            if wire_type is None:
                source = self.resolve_input_type(node, output.like) if output.like else types.Any
                wire_type = output.resolve_carried_type(source, value)
            if wire_type == types.Any or wire_type.is_union:
                wire_type = find_value_type(value)
            node.sent_types[port] = wire_type
        else:
            wire_type = wire_type or output.type
        self.changed(node, port)
        is_pulse = wire_type == Trigger
        for wire in self._outgoing.get((node, port), ()):
            target, name = wire[2:]
            if is_dynamic and not self.can_deliver(wire, wire_type, value):
                self._trigger_levels.pop(wire, None)
                self.replays.pop((target, name), None)
                continue
            if target.inputs[name].type != Trigger:
                if self.deliver(target, name, value, wire_type, is_wired=True):
                    self.replays.pop((target, name), None)
                    if is_pulse and target.inputs[name].type == Bool:
                        self.pending_pulse_resets.append((target, name))
                self.carried(wire)
            else:
                is_rising = is_pulse
                if is_pulse:
                    self._trigger_levels.pop(wire, None)
                else:
                    try:
                        is_high = bool(_cast_for_input(target.inputs[name], value, wire_type))
                    except Exception as error:  # noqa: BLE001 - Report failures from plugin callbacks.
                        self.refuse(target, name, error)
                        continue
                    was_high = self._trigger_levels.get(wire, previous_kind is Bool and bool(previous))
                    self._trigger_levels[wire] = is_high
                    is_rising = is_high and not was_high
                if self._failures:
                    self.clear_input_failure(target, name)
                if is_rising:
                    self._pulse(target, name, target.inputs[name])
                    self.carried(wire)

    def rewire(self, wires: list[Wire], added: Iterable[Node] = (), *, removed: Iterable[Node] = ()):
        """Replace the wires and rank the nodes in topological order.

        Raises ValueError, and keeps the wires it has, if the new wires form a loop or join
        ports whose types disagree.
        """
        # Keep the last wire into each input, or each distinct wire into a Trigger.
        kept = {}
        for wire in wires:
            source, out, target, port = wire
            if out not in source.outputs:
                raise ValueError(f"{type(source).__name__}.{out} is not an output port.")
            if port not in target.inputs:
                raise ValueError(f"{type(target).__name__}.{port} is not an input port.")
            key = wire if target.inputs[port].type == Trigger else (target, port)
            kept.pop(key, None)
            kept[key] = wire
        wires = list(kept.values())
        nodes = dict.fromkeys(self.nodes, ())
        for node in added:
            if node.graph is not self or node in nodes:
                raise ValueError("The graph attaches only detached nodes that it created.")
            nodes[node] = ()
        removed = tuple(removed)
        for node in removed:
            if node not in nodes:
                raise ValueError("Cannot remove a node outside the graph.")
            del nodes[node]
        sorter = TopologicalSorter(nodes)
        incoming, outgoing = {}, {}
        for wire in wires:
            if wire[0] not in nodes or wire[2] not in nodes:
                raise ValueError("Both ends of a wire must belong to the graph.")
            incoming.setdefault(wire[2:], []).append(wire[:2])
            outgoing.setdefault(wire[:2], []).append(wire)
            sorter.add(wire[2], wire[0])
        try:
            rank = {node: position for position, node in enumerate(sorter.static_order())}
        except CycleError:
            raise ValueError("The wire closes a loop.") from None
        for source, out, target, port in wires:
            sends, takes = self._resolve(source, out, incoming), target.inputs[port].type
            if not takes.can_accept(sends):
                raise ValueError(f"{sends.name} -> {takes.name} input mismatch")
        previous_rank, previous_wires = self.rank, self.wires
        previous_incoming, previous_outgoing = self._incoming, self._outgoing
        self.rank, self.wires = rank, wires
        self._incoming, self._outgoing = incoming, outgoing
        try:
            for node in rank:
                if type(node).rewired is not Node.rewired:
                    self.call(node.rewired)
        except Exception:
            self.rank, self.wires = previous_rank, previous_wires
            self._incoming, self._outgoing = previous_incoming, previous_outgoing
            for node in rank.keys() - previous_rank.keys():
                self.dirty.pop(node, None)
            for node in previous_rank:
                if type(node).rewired is not Node.rewired:
                    self.call(node.rewired)
            raise
        for wire in self._trigger_levels.keys() - set(wires):
            del self._trigger_levels[wire]
        # An input whose wires change reports its next failure.
        for target, port in previous_incoming.keys() | incoming.keys():
            if previous_incoming.get((target, port)) != incoming.get((target, port)):
                self.clear_input_failure(target, port)
        if self.unfinished:
            self.unfinished.difference_update(removed)
            self.update_blocked()
        for target, port in incoming:
            if (
                target.values[port] is not False
                and self.is_pulse_input(target, port)
                and (target, port) not in self.pending_pulse_resets
            ):
                self.deliver(target, port, value=False)
        if removed:
            self.nodes[:] = [node for node in self.nodes if node not in removed]
        # A topology change can move the work that a suspended update waits for out of its downstream.
        self.release_suspended()

    def call(self, method: Callable[..., ReturnedT], *args: object, node: Node | None = None) -> ReturnedT | None:
        """Invoke plugin code and propagate exceptions unless the graph has a failure callback.

        With a callback, record each failure by node and method and report changes to it.
        A successful call clears that method's failure.
        """
        if node is None:
            node = getattr(method, "__self__", None)
        if not isinstance(node, Node):
            raise TypeError("Graph.call requires a node method or an explicit node.")
        key = node, getattr(getattr(method, "func", method), "__name__", "work")
        try:
            returned = method(*args)
        except Exception as error:
            if self.failed is raise_failure:
                raise
            message = Failure(f": {error}", node)
            if self._failures.get(key) != message:
                log.exception("%s.%s failed", type(node).__name__, key[1])
                self.failed(message)
            self._failures[key] = message
            return None
        if self._failures:
            self._failures.pop(key, None)
        return returned
