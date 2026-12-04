"""Value formatting and figure sizes for node previews."""

import numpy as np
from PyQt6.QtCore import QSize

from labdag.geometry import Point

FIGURE = QSize(320, 220)
SMALLEST = QSize(160, 100)


def form(value) -> str:
    """Format a value for display in a field, table, or chart."""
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
        if isinstance(item, Point):
            parts.append(f"({item})")
        elif isinstance(item, float | np.floating):
            parts.append(f"{item:.3g}")
        else:
            parts.append(form(item))
    return "[" + ", ".join(parts) + "]"
