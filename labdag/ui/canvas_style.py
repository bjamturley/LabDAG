"""Canvas spacing, stacking order, wheel zoom, text contrast, and saved style fields."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PyQt6.QtGui import QColor

# The fields of the style that a node or a chip saves.
STYLE_FIELDS = ("title", "color", "size", "minimized", "flipped")
# The spacing of the canvas grid, in scene units.
GRID = 25
# The middle of the 0 to 255 scale of QColor.lightness(). A darker color takes white text.
LIGHTNESS_MIDPOINT = 128
# The angle delta of one wheel notch. Qt counts eighths of a degree, and a notch turns 15 degrees.
WHEEL_NOTCH = 120
# The factor by which one wheel notch scales the canvas or a 3D preview.
ZOOM_STEP = 1.15
# The stacking order of the canvas items, back to front. A note rises above the nodes for an edit,
# and the node that previews a dropped file sits above the front node.
NOTE_LAYER = -2
WIRE_LAYER = -1
TIE_LAYER = -0.5
NODE_LAYER = 0
FRONT_NODE_LAYER = 1
FILE_PREVIEW_LAYER = 2
EDITED_NOTE_LAYER = 3


def choose_ink(background: QColor) -> str:
    """Returns the text color that reads on a background: white on a dark one, black on a light one."""
    return "white" if background.lightness() < LIGHTNESS_MIDPOINT else "black"
