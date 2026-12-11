"""Register port editors and previews without importing Qt."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from functools import partial
from typing import TYPE_CHECKING

from labdag import types
from labdag.ports import In, Out
from labdag.types import DataType, find_value_type

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QWidget

EditorFactory = Callable[[In, Callable], tuple["QWidget", Callable]]
PreviewFactory = Callable[[], tuple["QWidget", Callable]]
_editors: dict[DataType, EditorFactory] = {}
_previews: dict[DataType, PreviewFactory] = {}


def register_editor(dtype: DataType, factory: EditorFactory):
    """Registers a factory that returns a port editor and its display callback."""
    _editors[dtype] = factory


def register_preview(dtype: DataType, factory: PreviewFactory):
    """Registers a factory that returns a preview widget and its display callback."""
    _previews[dtype] = factory


def find_editor(port: In | Out) -> Callable[[Callable], tuple[QWidget, Callable]] | None:
    """Finds the editor of a port and binds it to the port.

    An output shows only the editor of a built-in type.
    """
    if isinstance(port, In) and port.type in _editors:
        return partial(_editors[port.type], port)
    from labdag.ui.factories import EDITORS  # noqa: PLC0415 - Factories depend on the editor registry.

    return partial(EDITORS[port.type], port) if port.type in EDITORS else None


def find_preview(dtype: DataType, value: object = None) -> PreviewFactory | None:
    """Finds the preview of a type, or of the member of a union that a value has.

    Without a value, a union takes the preview of its first member that has one.
    """
    from labdag.ui.factories import PREVIEWS  # noqa: PLC0415 - Factories depend on the editor registry.

    candidates: tuple[DataType, ...] = (dtype,)
    if dtype.members and dtype not in _previews:
        candidates = dtype.members
        if value is not None:
            actual = find_value_type(value, None)
            if actual is None or (actual not in dtype.takes and types.Any not in dtype.takes):
                return None
            candidates = (actual,)
    for candidate in candidates:
        factory = _previews.get(candidate) or PREVIEWS.get(candidate)
        if factory is not None:
            return factory
    return None


def guard_ui_registrations() -> AbstractContextManager[None]:
    """Returns a context that discards the widget factories of a plugin that the loader rejects."""
    return types.rollback(_editors, _previews)
