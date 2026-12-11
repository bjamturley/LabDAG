"""Value formatting, the record view, and figure sizes for node previews."""

from collections.abc import Callable, Sequence
from typing import TypeVar

import numpy as np
from PyQt6.QtCore import QSize
from PyQt6.QtWidgets import QHeaderView, QTreeWidget, QTreeWidgetItem

PREVIEW_END_ITEMS = 3
# A field of a record or an item of a list.
Part = TypeVar("Part")

FIGURE = QSize(320, 220)
SMALLEST = QSize(160, 100)


def item_text(item: object) -> str:
    """Formats a value that a list or a record holds.

    A value with a wire type takes parentheses if its text has a comma.
    """
    if isinstance(item, float | np.floating):
        return f"{item:.3g}"
    text = form(item)
    typed = hasattr(type(item), "wire_type")
    return f"({text})" if typed and "," in text else text


def joined(items: Sequence[Part] | np.ndarray, count: int, text: Callable[[Part], str]) -> str:
    """Joins the text of each item. Of more than six items, it keeps the first and last three."""
    if count > 2 * PREVIEW_END_ITEMS:
        return ", ".join([*map(text, items[:PREVIEW_END_ITEMS]), "…", *map(text, items[-PREVIEW_END_ITEMS:])])
    return ", ".join(map(text, items))


def form(value: object) -> str:
    """Format a value for display in a field, table, or chart.

    A value of a class reads as its `str`. A list reads as `[1, 2]` and a record as
    `{name: 1}`.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).upper()
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, dict):
        fields = list(value.items())
        return "{" + joined(fields, len(fields), lambda f: f"{f[0]}: {item_text(f[1])}") + "}"
    if isinstance(value, np.ndarray):
        return "[" + joined(value.ravel(), value.size, item_text) + "]"
    if isinstance(value, list):
        return "[" + joined(value, len(value), item_text) + "]"
    return str(value)


def holds_parts(value: object) -> bool:
    """Tells a record or a list that has a part to show."""
    return isinstance(value, dict | list) and bool(value)


class RecordView(QTreeWidget):
    """A tree of the fields of a record, each beside its value.

    A field that holds a record or a list opens to show its parts. A list numbers its items
    from zero. The rows that are open stay open as new records arrive.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setColumnCount(2)
        self.setHeaderLabels(["Field", "Value"])
        if (header := self.header()) is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.setAlternatingRowColors(True)
        self.setUniformRowHeights(True)
        self.record: dict | None = None
        self.itemExpanded.connect(lambda: self.display(self.record))

    def display(self, record: dict | None) -> None:
        self.record = record
        fields = record or {}
        self.setRootIsDecorated(any(map(holds_parts, fields.values())))
        root = self.invisibleRootItem()
        if root is None:
            return
        self.fill(root, fields)

    def fill(self, item: QTreeWidgetItem, value: dict | list | np.ndarray) -> None:
        """Gives an item one row for each part of its value, and keeps the rows it has.

        A closed row receives its rows when it opens.
        """
        parts = list(value.items() if isinstance(value, dict) else enumerate(value))
        for row in reversed(range(len(parts), item.childCount())):
            item.removeChild(item.child(row))
        policy = QTreeWidgetItem.ChildIndicatorPolicy
        for row, (name, part) in enumerate(parts):
            child = item.child(row) or QTreeWidgetItem(item)
            child.setText(0, str(name))
            child.setText(1, form(part))
            nested = holds_parts(part)
            child.setChildIndicatorPolicy(policy.ShowIndicator if nested else policy.DontShowIndicator)
            if not nested:
                child.takeChildren()
            elif child.isExpanded():
                self.fill(child, part)


def record_preview() -> tuple[RecordView, Callable[[dict | None], None]]:
    """Builds a view of a record, and returns it with the function that shows a record in it."""
    view = RecordView()
    return view, view.display
