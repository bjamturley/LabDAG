"""Descriptors for node ports and stack entries."""

from __future__ import annotations

import copy
import typing
from collections.abc import Callable
from math import inf
from numbers import Real
from typing import TYPE_CHECKING, Generic, Literal, Self, TypeVar, overload

from labdag import types
from labdag.types import DataType

if TYPE_CHECKING:
    from labdag.node import Node

# The choices of a choice input that has nothing to offer yet: one blank choice.
EMPTY_CHOICES = ("",)

ValueT = TypeVar("ValueT")
# The type of the values that an input stores, for its constructor.
StoredT = TypeVar("StoredT")


class In(Generic[ValueT]):
    """Input descriptor. Read it on a node for the current value or on the class for the port.

    Assigning to it on a node delivers the value to it. An omitted default uses the type's
    default. An explicit None starts the input empty. An input with choices takes one of those
    values. A choice dictionary maps each stored value to its display label. An input `beside`
    another shares that input's row in the editor and takes values by hand only. Trigger pulses
    belong to the current run. Set should_persist=False for other inputs that hold run-specific
    values.
    Set is_required=True to hold the node's updates while the input is empty. A required input
    reads as its type, and any other input as its type or None.
    Set is_multiline=True for a field of several lines.
    Set row_label on a stack input to name it from the zero-based index of its entry.
    Set should_sort_choices=False to display choices in their declared order.
    Set low or high to bound a number, and has_slider=True to edit a number with both bounds on a
    slider.
    Set place="header" to put a Trigger input beside the title, or place="bottom" to put the
    row below the stacks.

    Each node and stack entry receives a deep copy of the default. Override copy_default()
    on an In subclass for native values that lack Python's deepcopy protocol.
    """

    @overload
    def __init__(
        self: In[StoredT],
        dtype: DataType[StoredT],
        default: object = ...,
        choices: tuple | dict[str, str] = (),
        beside: str | None = None,
        *,
        is_required: Literal[True],
        should_persist: bool = True,
        is_multiline: bool = False,
        row_label: Callable[[int], str] | None = None,
        should_sort_choices: bool = True,
        drop_files: tuple = (),
        low: float = -inf,
        high: float = inf,
        has_slider: bool = False,
        place: str | None = None,
    ): ...

    @overload
    def __init__(
        self: In[StoredT | None],
        dtype: DataType[StoredT],
        default: object = ...,
        choices: tuple | dict[str, str] = (),
        beside: str | None = None,
        *,
        is_required: bool = False,
        should_persist: bool = True,
        is_multiline: bool = False,
        row_label: Callable[[int], str] | None = None,
        should_sort_choices: bool = True,
        drop_files: tuple = (),
        low: float = -inf,
        high: float = inf,
        has_slider: bool = False,
        place: str | None = None,
    ): ...

    def __init__(
        self,
        dtype: DataType,
        default: object = ...,
        choices: tuple | dict[str, str] = (),
        beside: str | None = None,
        *,
        is_required: bool = False,
        should_persist: bool = True,
        is_multiline: bool = False,
        row_label: Callable[[int], str] | None = None,
        should_sort_choices: bool = True,
        drop_files: tuple = (),
        low: float = -inf,
        high: float = inf,
        has_slider: bool = False,
        place: str | None = None,
    ):
        self.type = dtype
        self.default = dtype.default if default is ... else default
        self.is_required = is_required
        self.choices = choices
        self.should_sort_choices = should_sort_choices
        self.beside = beside
        self.should_persist = should_persist and dtype is not types.Trigger
        self.is_multiline = is_multiline
        self.row_label = row_label
        # File suffixes, media categories, "*", or tests of a path that create this node on a
        # desktop drop.
        self.drop_files = drop_files
        if has_slider and inf in (-low, high):
            raise ValueError("A slider needs a low and a high bound.")
        self.low, self.high = low, high
        self.is_bounded = low > -inf or high < inf
        self.has_slider = has_slider
        self.place = place

    def __set_name__(self, owner: type, name: str):
        self.name = name

    @overload
    def __get__(self, node: None, owner: type) -> Self: ...

    @overload
    def __get__(self, node: Node, owner: type | None = None) -> ValueT: ...

    def __get__(self, node: Node | None, owner: type | None = None) -> typing.Any:
        return self if node is None else node.values[self.name]

    def __set__(self, node: Node, value: object):
        node.graph.send(node, self.name, value)

    def copy_default(self) -> object:
        """Copy the default for a new node or stack entry."""
        return copy.deepcopy(self.default)

    def check(self, value: object):
        if self.choices and value not in self.choices:
            raise ValueError(f"{self.name} expects one of {self.choices}, received {value!r}.")
        if self.is_bounded and isinstance(value, Real) and not typing.cast("Real", self.low) <= value <= self.high:
            raise ValueError(f"{self.name} expects a number from {self.low:g} to {self.high:g}, received {value:g}.")

    def receive(self, value: object) -> object:
        """Returns the value to store for this input. Raises ValueError to refuse the value."""
        self.check(value)
        return value

    def read_file(self, _node: Node, path: str, /) -> object:
        """Read the selected file. An input can use its node's settings to select the data."""
        if self.type.load_file is None:
            raise ValueError(f"{self.type.name} has no file loader.")
        return self.type.load_file(path)

    def encode(self, value: ValueT) -> object:
        """Serialize a local input with its wire type's encoder."""
        return self.type.encode(value) if self.type.encode else value

    def restore(self, value: object) -> object:
        """Reads the saved value of this input."""
        if self.type.decode:
            value = self.type.decode(value)
        elif isinstance(value, str) and self.type.parse:
            value = self.type.parse(value)
        return self.receive(value)


class FileInput(In[str | None]):
    """Pick a path. Match dropped files by suffix or folders by a file inside them."""

    def __init__(self, *drop_files: str, is_directory: bool = False):
        super().__init__(types.Path, drop_files=drop_files)
        self.is_directory = is_directory


class Out(Generic[ValueT]):
    """Output descriptor. Read it on a node to get the last value it sent, or None before it sends.

    Read it on the class to get the port. Assign a value from any thread to send it to wired
    inputs. If an update sends several values on this port, downstream nodes process each value
    before the scheduler sends the next.

    Set `like` to an input name to share its editor row. An Any output also forwards that
    input's wire type.
    Use `beside` to share a row while keeping the declared output type. For a wire-only input,
    set `should_show_value` to use the output as the shared row's display.
    Set should_show_label=True to show the port name on a lone output row.
    Set should_keep_latest=True to replace a stream's pending value with its newest value.
    Set place="top" to put the row first.
    """

    def __init__(
        self,
        dtype: DataType[ValueT],
        like: str | None = None,
        *,
        beside: str | None = None,
        should_show_value: bool = False,
        should_show_label: bool = False,
        should_keep_latest: bool = False,
        place: str | None = None,
    ):
        self.type = dtype
        self.like = like
        self.beside = beside or like
        self.should_show_value = should_show_value
        self.should_show_label = should_show_label
        self.should_keep_latest = should_keep_latest
        self.place = place

    def __set_name__(self, owner: type, name: str):
        self.name = name

    @overload
    def __get__(self, node: None, owner: type) -> Self: ...

    @overload
    def __get__(self, node: Node, owner: type | None = None) -> ValueT | None: ...

    def __get__(self, node: Node | None, owner: type | None = None) -> typing.Any:
        return self if node is None else node.sent.get(self.name)

    def __set__(self, node: Node, value: ValueT | None):
        node.graph.emit(node, self.name, value)

    def resolve_carried_type(self, source: DataType, _value: object, /) -> DataType:
        """Returns the type an Any output sends for a source type or local value."""
        return source


class Stack:
    """A list of entries that the user grows, shrinks, and reorders on the node.

    Each entry has its own copy of the ports that the stack declares. Reading the stack on a node
    gives its entries in order. Set `minimum` to require a number of entries.
    """

    def __init__(self, *, minimum: int = 0, **ports: In | Out):
        for name in ports:
            if hasattr(Entry, name) or name in Entry.__annotations__:
                raise TypeError(f"A stack entry uses the port name {name!r}.")
        self.minimum = minimum
        self.ports = ports

    def __set_name__(self, owner: type, name: str):
        self.name = name

    @overload
    def __get__(self, node: None, owner: type) -> Self: ...

    @overload
    def __get__(self, node: Node, owner: type | None = None) -> list[Entry]: ...

    def __get__(self, node: Node | None, owner: type | None = None) -> Self | list[Entry]:
        if node is None:
            return self
        return [Entry(node, self.name, key) for key in node.stacks[self.name]]


class Entry:
    """Access a stack entry by its stable key. The key stays the same when the entry moves."""

    node: Node
    stack: str
    key: int

    def __init__(self, node: Node, stack: str, key: int):
        object.__setattr__(self, "node", node)
        object.__setattr__(self, "stack", stack)
        object.__setattr__(self, "key", key)

    @property
    def index(self) -> int:
        return self.node.stacks[self.stack].index(self.key)

    def format_port(self, name: str) -> str:
        """Return the graph port name for a connection or an editor action."""
        return self.node.graph.format_stack_port(self.stack, self.key, name)

    def has_changed(self, ports: set[str], name: str) -> bool:
        return self.format_port(name) in ports

    def is_wired(self, name: str) -> bool:
        return self.node.is_wired(self.format_port(name))

    def resolve_input_type(self, name: str) -> DataType:
        return self.node.graph.resolve_input_type(self.node, self.format_port(name))

    def __getattr__(self, name: str) -> object:
        port = self.format_port(name)
        if port in self.node.outputs:
            return self.node.sent.get(port)
        if port not in self.node.values:
            raise AttributeError(f"Stack {self.stack} has no port named {name}.")
        return self.node.values[port]

    def __setattr__(self, name: str, value: object):
        port = self.format_port(name)
        descriptor = self.node.inputs.get(port) or self.node.outputs[port]
        descriptor.__set__(self.node, value)
