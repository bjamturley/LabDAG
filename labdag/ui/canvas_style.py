"""Canvas spacing, stacking order, and saved appearance fields."""

# The fields of the look that a node or a chip saves.
LOOK = ("title", "color", "size", "minimized", "flipped")
# The spacing of the canvas grid, in scene units.
GRID = 25
# The middle of the 0 to 255 scale of QColor.lightness(). A darker color takes white text.
LIGHTNESS_MIDPOINT = 128
# The stacking order of the canvas items, back to front. A note rises above the nodes for an edit,
# and the node that previews a dropped file sits above the front node.
NOTE_LAYER = -2
WIRE_LAYER = -1
TIE_LAYER = -0.5
NODE_LAYER = 0
FRONT_NODE_LAYER = 1
FILE_PREVIEW_LAYER = 2
EDITED_NOTE_LAYER = 3
