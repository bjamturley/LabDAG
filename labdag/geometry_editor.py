"""Interactive geometry previews in source coordinates."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING, ClassVar, Generic, TypeVar, cast

import shapely
from PyQt6.QtCore import QEvent, QLineF, QPointF, QRectF, QSizeF, Qt
from PyQt6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPaintEvent, QPen, QTransform
from PyQt6.QtWidgets import QWidget

import labdag as ld
from labdag.geometry import POLYGON_VERTICES, GeometryObject, Point, Shape
from labdag.media.images import ImageType
from labdag.media.video import VideoType, read_still

# The widget pixels within which a press grabs a vertex.
VERTEX_HIT_RADIUS = 8
# The widget pixels within which a click inserts a vertex into an edge.
EDGE_HIT_DISTANCE = 6
# The source rectangle from the origin that an editor without a reference always shows, in coordinate units.
MIN_DOMAIN = QSizeF(320, 180)
# The decimal places of a point placed in Cartesian units. A point placed on a reference rounds to whole pixels.
CARTESIAN_DIGITS = 3
# The widget pixels between the canvas edge and the source domain.
CANVAS_PADDING = 6
# The widget pixels that the footer adds to the height of the hint text.
HINT_PADDING = 6
# The widget pixels between the canvas bottom and the hint text.
HINT_GAP = 4
# The widget pixels between the dots that fill a domain without a reference.
DOT_SPACING = 16
# The widget pixels from the domain corner to the first dot.
DOT_INSET = 12
# The widget pixel width of the shape outline.
OUTLINE_WIDTH = 2
# The widget pixel width of the dark halo behind the shape outline.
HALO_WIDTH = 4
# The widget pixel radius of the dot that draws a single-point shape.
POINT_RADIUS = 4
# The widget pixel radius of a vertex handle.
HANDLE_RADIUS = 4
# The widget pixel radius of a hovered or dragged vertex handle.
ACTIVE_HANDLE_RADIUS = 5
# The widget pixel width of the edge of a vertex handle.
HANDLE_EDGE_WIDTH = 1.5
# The widget pixels that a vertex caption adds to the width and the height of its text.
CAPTION_PADDING = QSizeF(12, 4)
# The widget pixels from a handle right to its caption and up to the caption bottom.
CAPTION_OFFSET = QPointF(9, 5)
# The widget pixels that a vertex caption keeps from the canvas edges.
CAPTION_MARGIN = 2
# The widget pixel radius of the corners of a vertex caption.
CAPTION_CORNER_RADIUS = 3
# The background of a geometry figure.
GEOMETRY_BACKGROUND = "#20282b"
# The color of a domain without a reference, and of the dots that fill it.
DOMAIN_COLOR = "#2b363a"
DOMAIN_DOT_COLOR = "#414e51"
# The color of the shape outline, of a single-point shape, and of a hovered or dragged vertex handle.
SHAPE_COLOR = "#7ce1ce"
# The color of a vertex handle and of its edge.
HANDLE_COLOR = "#f5fffd"
HANDLE_EDGE_COLOR = "#245951"
# The red, green, blue, and alpha of the fill of a closed shape.
SHAPE_FILL = (44, 194, 172, 49)
# The red, green, blue, and alpha of the dark halo behind the shape outline.
HALO_COLOR = (16, 43, 41, 185)
# The red, green, blue, and alpha of the backing of a vertex caption.
CAPTION_FILL = (27, 43, 44, 235)

if TYPE_CHECKING:
    from labdag.ui.scene import Scene

KeyT = TypeVar("KeyT", int, str)


class GeometryNode(GeometryObject["GeometryEditor"]):
    """Edits planar geometry over an optional image or video."""

    reference = ld.In(ImageType | VideoType, place="bottom")
    editor_type: ClassVar[type[GeometryEditor]]

    def find_hidden_ports(self) -> set[str]:
        return super().find_hidden_ports() - {"reference"}

    def update(self, ports: set[str]):
        if ports != {"reference"} or "out" not in self.sent:
            super().update(ports)

    def make_figure(self) -> GeometryEditor:
        return self.editor_type(self)

    def draw(self, figure: GeometryEditor):
        figure.update()


class GeometryEditor(QWidget, Generic[KeyT]):
    """Displays planar geometry. Subclasses expose editable vertices by key."""

    instructions = "Geometry preview"

    def __init__(self, node: GeometryNode):
        super().__init__()
        self.node = node
        self.editor: Scene | None = None
        self.drag_offset = QPointF()
        self.last_position = QPointF()
        self.dragged_key: KeyT | None = None
        self.drag_domain: QRectF | None = None
        self.hovered_key: KeyT | None = None
        self.setMouseTracking(True)
        self.setAccessibleName(f"{type(node).__name__} editor")
        self.setAccessibleDescription(self.instructions)
        self.setToolTip(self.hint)

    def bind_editor(self, scene: Scene):
        self.editor = scene

    @property
    def hint(self) -> str:
        if self.node.is_value_supplied:
            return "Preview of the value input"
        return self.instructions

    def read_shape(self) -> Shape | None:
        value = self.node.resolve_value()
        if isinstance(value, Point):
            return Shape((value,))
        return value if isinstance(value, Shape) else None

    def list_vertices(self) -> dict[KeyT, Point]:
        """Returns the editable vertices by key in source coordinates."""
        return {}

    def place_point(self, _position: QPointF, _transform: QTransform, /) -> KeyT | None:
        """Places a vertex and returns its key to start a drag."""
        return None

    def lay_out_canvas(self) -> tuple[QRectF, QTransform, QRectF, QImage | None]:
        reference = read_still(self.node.reference)
        metrics = self.fontMetrics()
        hint_height = metrics.boundingRect(0, 0, self.width(), 0, Qt.TextFlag.TextWordWrap, self.hint).height()
        canvas = QRectF(self.rect()).adjusted(0, 0, 0, -(hint_height + HINT_PADDING))
        area = canvas.adjusted(CANVAS_PADDING, CANVAS_PADDING, -CANVAS_PADDING, -CANVAS_PADDING)
        if not isinstance(reference, QImage) or reference.isNull():
            reference = None
        if reference is not None:
            domain = QRectF(0, 0, reference.width(), reference.height())
        elif self.drag_domain is not None:
            domain = self.drag_domain
        else:
            shape = self.read_shape()
            if shape is None and not self.node.is_value_supplied:
                shape = Shape(tuple(self.list_vertices().values()))
            bounds = shape.bounds if shape is not None else QRectF()
            left = min(0, bounds.left())
            top = min(0, bounds.top())
            right = max(MIN_DOMAIN.width(), bounds.right())
            bottom = max(MIN_DOMAIN.height(), bounds.bottom())
            domain = QRectF(left, top, right - left, bottom - top)
        scale = min(area.width() / domain.width(), area.height() / domain.height())
        transform = QTransform()
        transform.translate(area.center().x(), area.center().y())
        transform.scale(scale, scale)
        transform.translate(-domain.center().x(), -domain.center().y())
        return canvas, transform, transform.mapRect(domain), reference

    def paintEvent(self, _event: QPaintEvent | None):
        canvas, transform, target, image = self.lay_out_canvas()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(canvas, QColor(GEOMETRY_BACKGROUND))
        if image is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(target, image)
        else:
            painter.fillRect(target, QColor(DOMAIN_COLOR))
            painter.setPen(QColor(DOMAIN_DOT_COLOR))
            for x in range(round(target.left()) + DOT_INSET, round(target.right()), DOT_SPACING):
                for y in range(round(target.top()) + DOT_INSET, round(target.bottom()), DOT_SPACING):
                    painter.drawPoint(x, y)

        shape = self.read_shape()
        vertices = {} if self.node.is_value_supplied else self.list_vertices()
        points = {key: transform.map(QPointF(vertex.x, vertex.y)) for key, vertex in vertices.items()}
        painter.save()
        painter.setClipRect(canvas)
        if shape is not None and shape.points:
            path = transform.map(shape.build_path())
            if shape.is_closed:
                painter.fillPath(path, QColor(*SHAPE_FILL))
            painter.strokePath(path, QPen(QColor(*HALO_COLOR), HALO_WIDTH))
            painter.strokePath(path, QPen(QColor(SHAPE_COLOR), OUTLINE_WIDTH))
            if not points and shape.bounds.size().isNull():
                painter.setBrush(QColor(SHAPE_COLOR))
                painter.drawEllipse(transform.map(shape.bounds.center()), POINT_RADIUS, POINT_RADIUS)
        if points:
            for key, point in points.items():
                is_active = key in (self.dragged_key, self.hovered_key)
                painter.setPen(QPen(QColor(HANDLE_EDGE_COLOR), HANDLE_EDGE_WIDTH))
                painter.setBrush(QColor(SHAPE_COLOR if is_active else HANDLE_COLOR))
                radius = ACTIVE_HANDLE_RADIUS if is_active else HANDLE_RADIUS
                painter.drawEllipse(point, radius, radius)
            key = self.dragged_key if self.dragged_key is not None else self.hovered_key
            if key in points:
                point = points[key]
                label = list(points).index(key) + 1 if isinstance(key, int) else key
                caption = f"{label} · {vertices[key]}"
                metrics = self.fontMetrics()
                width = metrics.horizontalAdvance(caption) + CAPTION_PADDING.width()
                height = metrics.height() + CAPTION_PADDING.height()
                x = max(CAPTION_MARGIN, min(point.x() + CAPTION_OFFSET.x(), canvas.width() - width - CAPTION_MARGIN))
                y = max(
                    CAPTION_MARGIN,
                    min(point.y() - height - CAPTION_OFFSET.y(), canvas.height() - height - CAPTION_MARGIN),
                )
                tag = QRectF(x, y, width, height)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(*CAPTION_FILL))
                painter.drawRoundedRect(tag, CAPTION_CORNER_RADIUS, CAPTION_CORNER_RADIUS)
                painter.setPen(Qt.GlobalColor.white)
                painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, caption)
        painter.restore()
        painter.setPen(self.palette().text().color())
        painter.drawText(
            QRectF(0, canvas.bottom() + HINT_GAP, self.width(), self.height() - canvas.height() - HINT_GAP),
            Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft,
            self.hint,
        )

    def find_vertex(self, position: QPointF, transform: QTransform) -> KeyT | None:
        """Returns the key of the nearest vertex in reach of the position. A movable vertex wins a tie."""
        candidates = []
        for key, point in self.list_vertices().items():
            distance = QLineF(position, transform.map(QPointF(point.x, point.y))).length()
            if distance <= VERTEX_HIT_RADIUS:
                candidates.append((distance, not self.can_move(key), key))
        return min(candidates)[-1] if candidates else None

    def mousePressEvent(self, event: QMouseEvent | None):
        if (
            event is None
            or self.editor is None
            or self.node.is_value_supplied
            or event.button() != Qt.MouseButton.LeftButton
        ):
            return
        _, transform, target, _ = self.lay_out_canvas()
        position = event.position()
        key = self.find_vertex(position, transform)
        if key is not None:
            if not self.can_move(key):
                return
            point = self.list_vertices()[key]
            self.drag_offset = transform.map(QPointF(point.x, point.y)) - position
        elif target.contains(position):
            key = self.place_point(position, transform)
            if key is None:
                return
            self.drag_offset = QPointF()
        else:
            return
        self.dragged_key = key
        self.drag_domain = transform.inverted()[0].mapRect(target)
        self.last_position = position
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def map_to_source(self, position: QPointF, transform: QTransform) -> Point:
        point = transform.inverted()[0].map(position)
        digits = 0 if self.node.reference is not None else CARTESIAN_DIGITS
        return Point(round(point.x(), digits), round(point.y(), digits))

    def find_port(self, key: KeyT) -> str:
        return str(key)

    def can_move(self, key: KeyT, /) -> bool:
        return not self.node.is_wired(self.find_port(key))

    def set_point(self, key: KeyT, point: Point, /):
        if self.editor is not None:
            self.editor.send(self.node, self.find_port(key), point)

    def send_together(self, values: dict[str, object]):
        """Queues one action that sends both coordinates or corners before the graph runs downstream nodes."""
        editor = self.editor
        if editor is None:
            return

        def apply():
            for port, value in values.items():
                if not self.node.is_wired(port):
                    editor.send(self.node, port, value)

        self.node.graph.queue(apply, self.node)

    def mouseMoveEvent(self, event: QMouseEvent | None):
        if event is None:
            return
        if self.node.is_value_supplied:
            self.dragged_key = self.drag_domain = self.hovered_key = None
            self.unsetCursor()
            return
        _, transform, target, _ = self.lay_out_canvas()
        position = event.position()
        if self.dragged_key is not None:
            if position == self.last_position:
                return
            self.last_position = position
            position = position + self.drag_offset
            position = QPointF(
                max(target.left(), min(position.x(), target.right())),
                max(target.top(), min(position.y(), target.bottom())),
            )
            if self.can_move(self.dragged_key):
                self.set_point(self.dragged_key, self.map_to_source(position, transform))
            return
        self.hovered_key = self.find_vertex(position, transform)
        cursor = Qt.CursorShape.ArrowCursor
        if self.hovered_key is not None:
            is_movable = self.can_move(self.hovered_key)
            cursor = Qt.CursorShape.OpenHandCursor if is_movable else Qt.CursorShape.ForbiddenCursor
        elif target.contains(position):
            cursor = Qt.CursorShape.CrossCursor
        self.setCursor(cursor)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent | None):
        if self.dragged_key is not None:
            self.mouseMoveEvent(event)
        self.dragged_key = None
        self.drag_domain = None
        self.mouseMoveEvent(event)

    def leaveEvent(self, _event: QEvent | None):
        self.hovered_key = None
        self.update()


class VertexEditor(GeometryEditor[int]):
    instructions = "Click to add · Click an edge to insert · Drag to move · Right-click to remove"

    def find_port(self, key: int) -> str:
        return ld.Entry(self.node, "vertices", key).format_port("point")

    def list_vertices(self) -> dict[int, Point]:
        points = {key: ld.Entry(self.node, "vertices", key).point for key in self.node.stacks["vertices"]}
        return {key: point for key, point in points.items() if isinstance(point, Point)}

    def mousePressEvent(self, event: QMouseEvent | None):
        if event is None or self.editor is None:
            return
        if not self.node.is_value_supplied and event.button() == Qt.MouseButton.RightButton:
            _, transform, _, _ = self.lay_out_canvas()
            key = self.find_vertex(event.position(), transform)
            if key is not None:
                self.editor.pop(self.node, "vertices", key)
        else:
            super().mousePressEvent(event)

    def place_point(self, position: QPointF, transform: QTransform):
        if self.editor is None:
            return
        vertices = self.list_vertices()
        outline_keys = list(vertices)
        shape = self.read_shape()
        if len(outline_keys) >= POLYGON_VERTICES and shape is not None and shape.is_closed:
            outline_keys.append(outline_keys[0])
        pointer = shapely.Point(position.x(), position.y())
        nearest = EDGE_HIT_DISTANCE
        before = None
        for start_key, end_key in pairwise(outline_keys):
            start = transform.map(QPointF(vertices[start_key].x, vertices[start_key].y))
            end = transform.map(QPointF(vertices[end_key].x, vertices[end_key].y))
            distance = shapely.LineString([(start.x(), start.y()), (end.x(), end.y())]).distance(pointer)
            if distance < nearest:
                nearest = distance
                before = end_key if end_key != outline_keys[0] else None

        keys = self.node.stacks["vertices"]
        if not keys or keys[-1] in vertices or not self.can_move(keys[-1]):
            self.editor.push(self.node, "vertices")
        key = keys[-1]
        if before is not None:
            self.editor.move(self.node, "vertices", key, keys.index(before))
        self.set_point(key, self.map_to_source(position, transform))


class BoundsEditor(GeometryEditor[str]):
    instructions = "Drag to draw · Drag either corner to resize"
    corners = ("top_corner", "bottom_corner")

    def list_vertices(self) -> dict[str, Point]:
        points = {key: self.node.values[key] for key in self.corners}
        return {key: cast("Point", point) for key, point in points.items() if point is not None}

    def place_point(self, position: QPointF, transform: QTransform) -> str | None:
        point = self.map_to_source(position, transform)
        free_corners = [key for key in self.corners if self.can_move(key)]
        if not free_corners:
            return None
        if len(free_corners) == len(self.corners):
            top, bottom = (self.node.values[key] for key in self.corners)
            if top is None and bottom is not None:
                free_corners = ["top_corner"]
            elif top is not None and bottom in (None, top):
                free_corners = ["bottom_corner"]
        self.send_together(dict.fromkeys(free_corners, point))
        return free_corners[-1]


class PointEditor(GeometryEditor[str]):
    instructions = "Click to place the point · Drag to move it"

    def read_shape(self) -> Shape | None:
        try:
            return super().read_shape()
        except (ValueError, OverflowError):
            # The Point node reports invalid numeric inputs when the graph runs.
            return None

    def list_vertices(self) -> dict[str, Point]:
        shape = self.read_shape()
        return {"point": shape.points[0]} if shape is not None else {}

    def can_move(self, _key: str) -> bool:
        return any(not self.node.is_wired(axis) for axis in ("x", "y"))

    def set_point(self, _key: str, point: Point):
        self.send_together({"x": point.x, "y": point.y})

    def place_point(self, position: QPointF, transform: QTransform) -> str | None:
        if self.can_move("point"):
            self.set_point("point", self.map_to_source(position, transform))
            return "point"
        return None
