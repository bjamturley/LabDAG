"""Register port editors and previews without importing Qt."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from functools import partial
from typing import TYPE_CHECKING

from labdag import types
from labdag.ports import In, Out
from labdag.types import DataType, value_type

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QWidget

EditorFactory = Callable[[In, Callable], tuple["QWidget", Callable]]
PreviewFactory = Callable[[], tuple["QWidget", Callable]]
_editors: dict[DataType, EditorFactory] = {}
_previews: dict[DataType, PreviewFactory] = {}


def register_editor(dtype: DataType, factory: EditorFactory) -> None:
    """Registers a factory that returns a port editor and its display callback."""
    _editors[dtype] = factory


def register_preview(dtype: DataType, factory: PreviewFactory) -> None:
    """Registers a factory that returns a preview widget and its display callback."""
    _previews[dtype] = factory


def editor_for(port: In | Out) -> Callable[[Callable], tuple[QWidget, Callable]] | None:
    """Selects the editor of a port and binds it to the port.

    An output shows only the editor of a built-in type.
    """
    if isinstance(port, In) and port.type in _editors:
        return partial(_editors[port.type], port)
    from labdag.ui.factories import EDITORS  # noqa: PLC0415 - Factories depend on the editor registry.

    return partial(EDITORS[port.type], port) if port.type in EDITORS else None


def preview_for(dtype: DataType, value: object = None) -> PreviewFactory | None:
    """Selects the preview of a type, or of the member of a union that a value has."""
    if dtype in _previews:
        return _previews[dtype]
    if dtype.members:
        if value is not None:
            actual = value_type(value, None)
            if actual and (actual in dtype.takes or types.Any in dtype.takes):
                return preview_for(actual)
            return None
        return next((factory for kind in dtype.members if (factory := preview_for(kind))), None)
    from labdag.ui.factories import PREVIEWS  # noqa: PLC0415 - Factories depend on the editor registry.

    return PREVIEWS.get(dtype)


def ui_registration_scope() -> AbstractContextManager[None]:
    """Returns a context that discards the widget factories of a plugin that the loader rejects."""
    return types.rollback(_editors, _previews)
