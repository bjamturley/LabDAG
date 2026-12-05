"""Value formatting and figure sizes for node previews."""

import numpy as np
from PyQt6.QtCore import QSize

FIGURE = QSize(320, 220)
SMALLEST = QSize(160, 100)
# The preview of each type that names none itself: a function that builds a widget and returns
# it with a function that shows a value in it.
PREVIEWS = {}


def form(value) -> str:
    """Format a value for display in a field, table, or chart.

    A value of a class reads as its `str`. In a list, such a value with a wire type takes
    parentheses if its text has a comma.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).upper()
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, np.ndarray):
        items, count = value.flat, value.size
    elif isinstance(value, list):
        items, count = value, len(value)
    else:
        return str(value)

    if count > 6:
        items = (*items[:3], "…", *items[-3:])
    parts = []
    for item in items:
        if isinstance(item, float | np.floating):
            parts.append(f"{item:.3g}")
        else:
            text = form(item)
            typed = hasattr(type(item), "wire_type")
            parts.append(f"({text})" if typed and "," in text else text)
    return "[" + ", ".join(parts) + "]"
