"""Register port editors and previews without importing Qt."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from typing import TYPE_CHECKING

from labdag import types
from labdag.types import DataType, value_type

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QWidget

    from labdag.ports import In

EditorFactory = Callable[["In", Callable], tuple["QWidget", Callable]]
PreviewFactory = Callable[[], tuple["QWidget", Callable]]
_editors: dict[DataType, EditorFactory] = {}
_previews: dict[DataType, PreviewFactory] = {}


def register_editor(dtype: DataType, factory: EditorFactory) -> None:
    """Register a factory that returns a port editor and its display callback."""
    _editors[dtype] = factory


def register_preview(dtype: DataType, factory: PreviewFactory) -> None:
    """Register a factory that returns a preview widget and its display callback."""
    _previews[dtype] = factory


def editor_for(dtype: DataType, *, output: bool = False) -> EditorFactory | None:
    """Select the editor of a port. An output shows the editor of a built-in type only."""
    if not output and dtype in _editors:
        return _editors[dtype]
    from labdag.ui.factories import EDITORS

    return EDITORS.get(dtype)


def preview_for(dtype: DataType, value: object = None) -> PreviewFactory | None:
    """Select a preview for the current member of a union."""
    if dtype in _previews:
        return _previews[dtype]
    if dtype.members:
        if value is not None:
            actual = value_type(value, None)
            if actual and (actual in dtype.takes or types.Any in dtype.takes):
                return preview_for(actual)
            return None
        return next((factory for kind in dtype.members if (factory := preview_for(kind))), None)
    from labdag.ui.factories import PREVIEWS

    return PREVIEWS.get(dtype)


@contextmanager
def ui_registration_scope():
    """Discard widget factories from a rejected plugin."""
    editors, previews = _editors.copy(), _previews.copy()
    try:
        yield
    except Exception:
        _editors.clear()
        _editors.update(editors)
        _previews.clear()
        _previews.update(previews)
        raise
