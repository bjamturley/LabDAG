"""Wire types, compatibility rules, and explicit plugin registrations."""

from __future__ import annotations

import json
import os
import pathlib
import re
import typing
from collections.abc import Callable, Generator, Iterable
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import PurePath
from typing import Generic, TypeVar, overload

import numpy as np

# The hex digits of a #rrggbb color.
RGB_HEX_DIGITS = 6
# The dimensions of a matrix: rows and columns.
MATRIX_DIMENSIONS = 2
# The NumPy dtype kinds of numeric arrays: bool, signed integer, unsigned integer, and float.
NUMERIC_DTYPE_KINDS = "biuf"

ValueT = TypeVar("ValueT")
OtherT = TypeVar("OtherT")
Conversion = Callable[[typing.Any], typing.Any]


def parse_file_patterns(file_filter: str) -> list[str]:
    """Returns the name patterns of a file dialog filter and drops the all-files pattern `*`."""
    groups = re.findall(r"\(([^)]*)\)", file_filter)
    return [pattern for group in groups for pattern in group.split() if pattern != "*"]


@dataclass(eq=False, frozen=True)
class DataType(Generic[ValueT]):
    """Describe a port value, its file format, and its graph representation."""

    name: str
    default: ValueT | None = None
    color: str = "#9e9e9e"
    takes: tuple[DataType, ...] = ()
    parse: Callable[[str], ValueT] | None = None
    encode: Callable[[ValueT], object] | None = None
    decode: Callable[[typing.Any], ValueT] | None = None
    load_file: Callable[[str], ValueT] | None = None
    file_filter: str = ""
    members: tuple[DataType, ...] = ()

    @property
    def is_union(self) -> bool:
        return bool(self.members)

    def __or__(self, other: DataType[OtherT]) -> DataType[ValueT | OtherT]:
        """Combine accepted types and dispatch parsing, file loading, and serialization."""
        return self.combine(other)

    def combine(self, *others: DataType, takes: tuple[DataType, ...] | None = None) -> DataType:
        """Combine member formats. Supply takes to restrict additional accepted wire types."""
        operands = (self, *others)
        members = tuple(dict.fromkeys(member for wire_type in operands for member in wire_type.members or (wire_type,)))
        if takes is None:
            takes = tuple(source for wire_type in operands for source in wire_type.takes)
        accepted = tuple(dict.fromkeys((*members, *takes)))
        readers = [wire_type.parse for wire_type in members if wire_type.parse]
        loaders = [(wire_type.file_filter, wire_type.load_file) for wire_type in members if wire_type.load_file]

        def parse(text: str) -> object:
            for read in readers[:-1]:
                try:
                    return read(text)
                except ValueError:
                    pass
            return readers[-1](text)

        def load(path: str) -> object:
            name = PurePath(path).name.lower()
            for file_filter, read in loaders:
                if any(fnmatch(name, pattern.lower()) for pattern in parse_file_patterns(file_filter)):
                    return read(path)
            return loaders[0][1](path)

        def encode(value: object) -> object:
            wire_type = find_value_type(value)
            if (wire_type in accepted or Any in accepted) and (
                wire_type.encode
                or wire_type.decode
                or (isinstance(value, str) and type(value) is not str and wire_type.parse)
            ):
                return {"type": wire_type.name, "value": wire_type.encode(value) if wire_type.encode else value}
            if isinstance(value, dict) and value.keys() == {"type", "value"}:
                return {"type": None, "value": value}
            return value

        def decode(stored: object) -> object:
            if isinstance(stored, dict) and stored.keys() == {"type", "value"}:
                value = stored["value"]
                if stored["type"] is None:
                    return value
                candidates = _types.values() if Any in accepted else accepted
                for wire_type in candidates:
                    if wire_type.name == stored["type"]:
                        read = wire_type.decode or (wire_type.parse if isinstance(value, str) else None)
                        return read(value) if read else value
            return stored

        filters = dict.fromkeys(
            part for file_filter, _ in loaders for part in file_filter.split(";;") if part and part != "All files (*)"
        )
        return DataType(
            " or ".join(wire_type.name for wire_type in members),
            self.default,
            self.color,
            takes=accepted,
            parse=parse if readers else None,
            encode=encode,
            decode=decode,
            load_file=load if loaders else None,
            file_filter=";;".join((*filters, "All files (*)")) if loaders else "",
            members=members,
        )

    def resolve_received_type(self, source: DataType) -> DataType | None:
        """Return the wire type after an implicit cast, or None for incompatible ports."""
        accepted = (self, *self.takes)
        if Any in (source, *accepted) or source in accepted:
            return source
        if source.members and all(self.can_accept(member) for member in source.members):
            return source
        return next((target for target in accepted if (source, target) in _casts), None)

    def can_accept(self, other: DataType) -> bool:
        return self.resolve_received_type(other) is not None


_types: dict[str, DataType] = {}
_casts: dict[tuple[DataType, DataType], Conversion] = {}
_converters: dict[tuple[DataType, DataType], Conversion] = {}
_python_types: dict[type, DataType] = {}


class TypeNameConflictError(ValueError):
    def __init__(self, name: str):
        super().__init__(f"Another type named {name} already exists.")
        self.name = name


def register_type(dtype: DataType[ValueT]) -> DataType[ValueT]:
    """Register a unique wire type and return it for use in port declarations."""
    if _types.setdefault(dtype.name, dtype) is not dtype:
        raise TypeNameConflictError(dtype.name)
    return dtype


def register_cast(source: DataType[ValueT], target: DataType[OtherT], func: Callable[[ValueT], OtherT]):
    """Use func for implicit wire casts and explicit Convert operations."""
    register_type(source)
    register_type(target)
    _casts[source, target] = func


def register_converter(target: DataType[OtherT], func: Callable[[ValueT], OtherT], sources: Iterable[DataType] = ()):
    """Offer an explicit conversion for the listed sources, or all sources when omitted."""
    register_type(target)
    for source in tuple(sources) or (Any,):
        register_type(source)
        _converters[source, target] = func


def register_python_type(cls: type, dtype: DataType):
    """Associate a Python class and its subclasses with a wire type."""
    _python_types[cls] = register_type(dtype)


def cast(source: DataType, target: DataType, value: object) -> object:
    return _casts[source, target](value)


def find_converters(source: DataType | None = None) -> dict[str, Conversion]:
    """Return available Convert operations. A source-specific conversion takes precedence."""
    choices = {}
    for (origin, target), func in _converters.items():
        if source is None or origin is source or origin is Any:
            choices[target.name] = _converters.get((source, target), func)
    for (origin, target), func in _casts.items():
        if (source is None or origin is source) and (source, target) not in _converters:
            choices[target.name] = func
    return choices


def find_registered_type(name: str) -> DataType:
    return _types[name]


@contextmanager
def rollback(*registries: dict[typing.Any, typing.Any]) -> Generator[None, None, None]:
    """Restore the registries if the block raises."""
    snapshots = [registry.copy() for registry in registries]
    try:
        yield
    except Exception:
        for registry, snapshot in zip(registries, snapshots, strict=True):
            registry.clear()
            registry.update(snapshot)
        raise


def guard_registrations() -> AbstractContextManager[None]:
    """Roll back registrations if plugin discovery rejects a module."""
    return rollback(_types, _casts, _converters, _python_types)


def format_number(value: object) -> str:
    """Writes a number as text. A whole number has no fraction."""
    return str(value).removesuffix(".0")


def parse_color(text: str) -> str:
    """Reads a color as #rrggbb in lower case."""
    digits = text.strip().removeprefix("#").lower()
    if len(digits) != RGB_HEX_DIGITS or set(digits) - set("0123456789abcdef"):
        raise ValueError(f"{text!r} is no color of the form #rrggbb.")
    return "#" + digits


def read_json(path: str | os.PathLike[str]) -> object:
    with pathlib.Path(path).open("rb") as file:
        return json.load(file)


def read_record(path: str | os.PathLike[str]) -> dict:
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError("A record requires a JSON object with named fields.")  # noqa: TRY004 - A valid JSON document can hold a non-record value.
    return value


Any: DataType[typing.Any] = register_type(DataType("Any"))
Text: DataType[str] = register_type(DataType("Text", "", "#e8a23c", parse=str))
Number: DataType[float] = register_type(DataType("Number", 0.0, "#4c9be8", parse=float))
Bool: DataType[bool] = register_type(DataType("Bool", default=False, color="#5fb760"))
Path: DataType[str] = register_type(DataType("Path", "", "#a1887f", parse=str))
Array: DataType[np.ndarray] = register_type(DataType("Array", color="#b07ce8"))
List: DataType[list] = register_type(DataType("List", color="#c9b037"))
Record: DataType[dict[str, typing.Any]] = register_type(
    DataType(
        "Record",
        color="#a2b84e",
        encode=dict,
        load_file=read_record,
        file_filter="JSON objects (*.json);;All files (*)",
    )
)
Color: DataType[str] = register_type(DataType("Color", "#000000", "#d98cb3", parse=parse_color))
Trigger: DataType[bool] = register_type(DataType("Trigger", color="#e0556a"))


def _register_takes(target: DataType, *sources: DataType):
    object.__setattr__(target, "takes", sources)


_register_takes(Text, Path)
_register_takes(Path, Text)
_register_takes(Bool, Trigger)
_register_takes(Trigger, Bool)
_register_takes(List, Array)
register_cast(Number, Text, format_number)
register_python_type(bool, Bool)
register_python_type(np.bool_, Bool)
register_python_type(int, Number)
register_python_type(float, Number)
register_python_type(np.integer, Number)
register_python_type(np.floating, Number)
register_python_type(str, Text)
register_python_type(np.ndarray, Array)
register_python_type(list, List)
register_python_type(dict, Record)


@overload
def find_value_type(value: object, default: DataType = ...) -> DataType: ...


@overload
def find_value_type(value: object, default: OtherT) -> DataType | OtherT: ...


def find_value_type(value: object, default: OtherT | DataType = Any) -> DataType | OtherT:
    """Resolve a wire type by declaration or the closest registered Python base class."""
    for cls in type(value).__mro__:
        wire_type = _python_types.get(cls) or vars(cls).get("wire_type")
        if isinstance(wire_type, DataType):
            return wire_type
    return next((wire_type for cls, wire_type in _python_types.items() if isinstance(value, cls)), default)
