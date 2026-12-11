"""Value formatting, the record view, and figure sizes for node previews."""

from collections.abc import Callable, Sequence
from typing import TypeVar

import numpy as np
from PyQt6.QtCore import QSize
from PyQt6.QtWidgets import QHeaderView, QTreeWidget, QTreeWidgetItem

# The parts that a long list or record shows at each end.
PREVIEW_END_PARTS = 3
# The significant digits of a number inside a list or record.
PART_DIGITS = 3
# A field of a record or an item of a list.
Part = TypeVar("Part")

# The default size of a node figure, in pixels.
FIGURE = QSize(320, 220)
# The smallest size of a node figure, in pixels.
SMALLEST_FIGURE = QSize(160, 100)


def format_part(part: object) -> str:
    """Formats a value that a list or a record holds.

    A value with a wire type takes parentheses if its text has a comma.
    """
    if isinstance(part, float | np.floating):
        return f"{part:.{PART_DIGITS}g}"
    text = format_value(part)
    has_wire_type = hasattr(type(part), "wire_type")
    return f"({text})" if has_wire_type and "," in text else text


def join_parts(parts: Sequence[Part] | np.flatiter, count: int, text: Callable[[Part], str]) -> str:
    """Joins the text of each part.

    Of more than twice PREVIEW_END_PARTS parts, it keeps PREVIEW_END_PARTS at each end.
    """
    if count > 2 * PREVIEW_END_PARTS:
        return ", ".join([*map(text, parts[:PREVIEW_END_PARTS]), "…", *map(text, parts[-PREVIEW_END_PARTS:])])
    return ", ".join(map(text, parts))


def format_value(value: object) -> str:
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
        return "{" + join_parts(fields, len(fields), lambda field: f"{field[0]}: {format_part(field[1])}") + "}"
    if isinstance(value, np.ndarray):
        return "[" + join_parts(value.flat, value.size, format_part) + "]"
    if isinstance(value, list):
        return "[" + join_parts(value, len(value), format_part) + "]"
    return str(value)


def has_parts(value: object) -> bool:
    """Returns whether a value is a record or a list with a part to show."""
    return isinstance(value, dict | list) and bool(value)


class RecordView(QTreeWidget):
    """A tree of the fields of a record, each beside its value.

    A field that holds a record or a list opens to show its parts. A list numbers its items
    from zero. The rows that are open stay open as new records arrive.
    """

    def __init__(self) -> None:
        super().__init__()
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
        self.setRootIsDecorated(any(map(has_parts, fields.values())))
        root = self.invisibleRootItem()
        if root is None:
            return
        self.fill(root, fields)

    def fill(self, item: QTreeWidgetItem, value: dict | list | np.ndarray) -> None:
        """Gives an item one row for each part of its value, and keeps the rows it has.

        A closed row receives its rows when it opens.
        """
        pending = [(item, value)]
        policy = QTreeWidgetItem.ChildIndicatorPolicy
        while pending:
            parent, parent_value = pending.pop()
            parts = list(parent_value.items() if isinstance(parent_value, dict) else enumerate(parent_value))
            for row in reversed(range(len(parts), parent.childCount())):
                parent.removeChild(parent.child(row))
            for row, (name, part) in enumerate(parts):
                child = parent.child(row) or QTreeWidgetItem(parent)
                child.setText(0, str(name))
                child.setText(1, format_value(part))
                is_nested = has_parts(part)
                child.setChildIndicatorPolicy(policy.ShowIndicator if is_nested else policy.DontShowIndicator)
                if not is_nested:
                    child.takeChildren()
                elif child.isExpanded():
                    pending.append((child, part))


def record_preview() -> tuple[RecordView, Callable[[dict | None], None]]:
    """Builds a view of a record, and returns it with the function that shows a record in it."""
    view = RecordView()
    return view, view.display
