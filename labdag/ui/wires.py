"""Canvas items for wires and the zip ties that guide their paths."""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPainterPathStroker, QPen
from PyQt6.QtWidgets import QGraphicsItem, QGraphicsPathItem, QStyleOptionGraphicsItem, QWidget

from labdag.ui.canvas_style import TIE_LAYER, WIRE_LAYER

if TYPE_CHECKING:
    from labdag.node import Link
    from labdag.ui.chips import Chip
    from labdag.ui.items import Port
    from labdag.ui.scene import Scene

# The width of a wire, in scene units.
WIRE_WIDTH = 2
# The lengths of a dash and of a gap on a wire that carries a value, in widths of the wire.
DASHES = (5, 2)
# The seconds that the dashes run after a value.
LAP = 0.45
# The number of dash patterns that pass a point of the wire during one lap.
LAP_PATTERNS = 3
# The widths of the wire that the dashes move in a second.
SPEED = LAP_PATTERNS * sum(DASHES) / LAP
# The widest wire, in device pixels, that takes a line of one pixel. Qt draws that line fast.
THIN = 1.5
# The shortest horizontal distance from an end of a curve to its control point, in scene units.
CURVE_REACH = 40
# The longest straight run of a wire into the lane of a tie, in scene units.
LANE_RUN = 24
# The largest share of the distance to a tie that the straight run into its lane takes.
LANE_RUN_SHARE = 1 / 3
# The margin that keeps the bounds of a straight stroke or curve from being empty, in scene units.
BOUNDS_MARGIN = 1
# The distance between two lanes of a zip tie, in scene units.
SPACING = 5
# The width of the band along a wire that takes the pointer.
REACH = 8
# The width of the strap of a zip tie, its length past the outer lanes, and its corner radius.
STRAP_WIDTH = 5
STRAP_OVERHANG = 5
STRAP_CORNER = 1.5
# The color and the width of the edge of a zip tie, and the color of its strap.
TIE_EDGE_COLOR = "#384756"
TIE_EDGE_WIDTH = 1
TIE_COLOR = "#afc0ce"


class Wire(QGraphicsPathItem):
    """A curve from an output port through its ties to an input port."""

    def __init__(self, source: Port, target: Port | None = None):
        super().__init__()
        self.source, self.target = source, target
        self.setPen(QPen(source.brush().color(), WIRE_WIDTH))
        self.setZValue(WIRE_LAYER)
        self.sections: list[tuple[int, QPainterPath]] = []
        # The time at which the dashes stop, and their offset while they run.
        self.flow_end = 0.0
        self.dash: float | None = None

    def paint(
        self,
        painter: QPainter | None,
        _option: QStyleOptionGraphicsItem | None,
        widget: QWidget | None = None,  # noqa: ARG002 - Qt passes the widget that the item paints on.
    ) -> None:
        if painter is None:
            return
        start = time.perf_counter()
        pen = self.pen()
        width = pen.widthF() * painter.deviceTransform().m11()
        # The dashes of a line of one pixel count pixels.
        unit = 1.0
        if width <= THIN:
            pen.setWidth(0)
            unit = width
        if self.dash is not None:
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            pen.setDashPattern([length * unit for length in DASHES])
            pen.setDashOffset(self.dash * unit)
        painter.setPen(pen)
        painter.drawPath(self.path())
        if self.dash is not None:
            self.source.item.editor.dash_paint_seconds += time.perf_counter() - start

    def shape(self) -> QPainterPath:
        band = QPainterPathStroker()
        band.setWidth(REACH)
        return band.createStroke(self.path())

    def draw(
        self, loose_end: QPointF | None = None, guides: Iterable[tuple[int, QPointF]] = (), fan: QPointF | None = None
    ):
        start = self.source.scenePos()
        end = self.target.scenePos() if self.target else loose_end
        if end is None:
            return
        direction = self.source.direction
        if not self.source.is_output:
            start, end = end, start
            direction = -direction
        arrival = -self.target.direction if self.target else direction
        path = QPainterPath(start)
        self.sections.clear()
        order = 0
        for next_order, point in [*guides, (None, end)]:
            curve = QPainterPath(start)
            if fan is not None:
                # Spread wires from a shared port into the same lanes they take through the tie.
                handle = QPointF(fan.x() / 2, 0)
                curve.cubicTo(start + handle, start + fan - handle, start + fan)
                start = start + fan
                fan = None
            bend = point
            reach = max(abs(point.x() - start.x()) / 2, CURVE_REACH)
            if next_order is not None:
                # Finish the approach with a straight run through each lane.
                span = (point.x() - start.x()) * direction
                lead = min(LANE_RUN, span * LANE_RUN_SHARE) if span > 0 else LANE_RUN
                bend = point - QPointF(lead * direction, 0)
                if span > 0:
                    reach = (span - lead) / 2
            approach = direction if next_order is not None else arrival
            curve.cubicTo(start + QPointF(reach * direction, 0), bend - QPointF(reach * approach, 0), bend)
            curve.lineTo(point)
            path.connectPath(curve)
            self.sections.append((order, curve))
            if next_order is not None:
                order = next_order + 1
            start = point
        self.setPath(path)

    def crossing(self, stroke: QLineF) -> tuple[int, QPointF] | None:
        """Finds the point where a stroke crosses a curve and the tie's place on the wire."""
        margin = BOUNDS_MARGIN
        bounds = QRectF(stroke.p1(), stroke.p2()).normalized().adjusted(-margin, -margin, margin, margin)
        for order, curve in self.sections:
            if not bounds.intersects(curve.controlPointRect().adjusted(-margin, -margin, margin, margin)):
                continue
            for polyline in curve.toSubpathPolygons():
                for index in range(1, len(polyline)):
                    hit, point = stroke.intersects(QLineF(polyline[index - 1], polyline[index]))
                    if hit == QLineF.IntersectionType.BoundedIntersection:
                        return order, point
        return None

    def pulse(self, now: float):
        """Runs dashes along the wire for a lap from a time, to show that it carries a value."""
        self.flow_end = now + LAP

    def flow(self, now: float) -> bool:
        """Moves the dashes to their place at a time. Returns False once their lap ended."""
        is_running = now < self.flow_end
        self.dash = -now * SPEED % sum(DASHES) if is_running else None
        return is_running


class ZipTie(QGraphicsPathItem):
    """A movable strap. Each link has a lane across the strap and an order along its wire."""

    def __init__(self, editor: Scene, position: QPointF, level: Chip | None, links: dict[Link, int]):
        super().__init__()
        # The scene that edits the tie.
        self.editor = editor
        self.links = links
        self.level = level
        self.setPos(position)
        self.setZValue(TIE_LAYER)
        flags = QGraphicsItem.GraphicsItemFlag
        self.setFlags(flags.ItemIsSelectable | flags.ItemIsMovable | flags.ItemSendsGeometryChanges)
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setToolTip("Zip tie · Drag to move · Delete to remove")
        self.setPen(QPen(QColor(TIE_EDGE_COLOR), TIE_EDGE_WIDTH))
        self.setBrush(QColor(TIE_COLOR))
        self.resize()

    def resize(self):
        """Fits the strap to the lanes of its links."""
        half = (len(self.links) - 1) * SPACING / 2 + STRAP_OVERHANG
        strap = QPainterPath()
        strap.addRoundedRect(QRectF(-STRAP_WIDTH / 2, -half, STRAP_WIDTH, 2 * half), STRAP_CORNER, STRAP_CORNER)
        self.setPath(strap)

    def paint(
        self,
        painter: QPainter | None,
        _option: QStyleOptionGraphicsItem | None,
        widget: QWidget | None = None,  # noqa: ARG002 - Qt passes the widget that the item paints on.
    ) -> None:
        if painter is None:
            return
        pen = self.pen()
        if self.isSelected():
            pen.setColor(Qt.GlobalColor.white)
        painter.setPen(pen)
        painter.setBrush(self.brush())
        painter.drawPath(self.path())

    def guides(self) -> Iterator[tuple[Link, tuple[int, QPointF]]]:
        for lane, (link, order) in enumerate(self.links.items()):
            offset = (lane - (len(self.links) - 1) / 2) * SPACING
            yield link, (order, self.pos() + QPointF(0, offset))

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: object) -> object:
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and self.scene() is not None:
            self.editor.retrace(self)
        return super().itemChange(change, value)
