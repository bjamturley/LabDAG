"""Interactive geometry previews in source coordinates."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING, ClassVar, Generic, TypeVar, cast

from PyQt6.QtCore import QEvent, QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPaintEvent, QPen, QTransform
from PyQt6.QtWidgets import QWidget

import labdag as ld
from labdag.geometry import GeometryObject, Point, Shape, closest_point
from labdag.media.images import ImageType
from labdag.media.video import ImageBuffer, Video, VideoType

if TYPE_CHECKING:
    from labdag.ui.scene import Scene

Key = TypeVar("Key", int, str)


class GeometryNode(GeometryObject):
    """Edits planar geometry over an optional image or video."""

    reference = ld.In(ImageType | VideoType, place="bottom")
    editor_type: ClassVar[type[GeometryEditor]]

    def hidden_ports(self):
        return super().hidden_ports() - {"reference"}

    def update(self, ports):
        if ports != {"reference"} or "out" not in self.sent:
            super().update(ports)

    def figure(self):
        return self.editor_type(self)

    def draw(self, figure):
        figure.update()


class GeometryEditor(QWidget, Generic[Key]):
    """Display planar geometry. Subclasses expose editable points by key."""

    instructions = "Geometry preview"

    def __init__(self, node: GeometryNode) -> None:
        super().__init__()
        self.node = node
        self.editor: Scene | None = None
        self.drag_offset = QPointF()
        self.last_position = QPointF()
        self.drag: Key | None = None
        self.drag_domain: QRectF | None = None
        self.hover: Key | None = None
        self.setMouseTracking(True)
        self.setAccessibleName(f"{type(node).__name__} editor")
        self.setAccessibleDescription(self.instructions)
        self.setToolTip(self.hint)

    def bind_editor(self, scene: Scene) -> None:
        self.editor = scene

    @property
    def hint(self) -> str:
        if self.node.uses_value:
            return "Preview of the value input"
        return self.instructions

    def preview(self) -> Shape | None:
        value = self.node.current_value()
        return Shape((value,)) if isinstance(value, Point) else value

    def vertices(self) -> dict[Key, Point]:
        """Return the handles for this editor in source coordinates."""
        return {}

    def place_point(self, position: QPointF, transform: QTransform) -> Key | None:
        """Place a handle and return its key to start a drag."""
        return None

    def layout_canvas(self) -> tuple[QRectF, QTransform, QRectF, QImage | None]:
        reference = self.node.reference
        if isinstance(reference, Video):
            reference = reference.image
        elif isinstance(reference, ImageBuffer):
            reference = reference.frames[-1] if reference.frames else None
        metrics = self.fontMetrics()
        footer = (
            metrics.boundingRect(
                0, 0, self.width(), 100, Qt.TextFlag.TextWordWrap, self.hint
            ).height()
            + 6
        )
        canvas = QRectF(self.rect()).adjusted(0, 0, 0, -footer)
        area = canvas.adjusted(6, 6, -6, -6)
        if not isinstance(reference, QImage) or reference.isNull():
            reference = None
        if reference is not None:
            domain = QRectF(0, 0, reference.width(), reference.height())
        elif self.drag_domain is not None:
            domain = self.drag_domain
        else:
            shape = self.preview()
            if shape is None and not self.node.uses_value:
                shape = Shape(tuple(self.vertices().values()))
            bounds = shape.bounds if shape is not None else QRectF()
            left = min(0, bounds.left())
            top = min(0, bounds.top())
            right = max(320, bounds.right())
            bottom = max(180, bounds.bottom())
            domain = QRectF(left, top, right - left, bottom - top)
        scale = min(area.width() / domain.width(), area.height() / domain.height())
        transform = QTransform()
        transform.translate(area.center().x(), area.center().y())
        transform.scale(scale, scale)
        transform.translate(-domain.center().x(), -domain.center().y())
        return canvas, transform, transform.mapRect(domain), reference

    def paintEvent(self, event: QPaintEvent) -> None:
        canvas, transform, target, image = self.layout_canvas()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(canvas, QColor("#20282b"))
        if image is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(target, image)
        else:
            painter.fillRect(target, QColor("#2b363a"))
            painter.setPen(QColor("#414e51"))
            for x in range(round(target.left()) + 12, round(target.right()), 16):
                for y in range(round(target.top()) + 12, round(target.bottom()), 16):
                    painter.drawPoint(x, y)

        shape = self.preview()
        vertices = {} if self.node.uses_value else self.vertices()
        points = {key: transform.map(QPointF(p.x, p.y)) for key, p in vertices.items()}
        painter.save()
        painter.setClipRect(canvas)
        if shape is not None and shape.points:
            path = transform.map(shape.path())
            if shape.closed:
                painter.fillPath(path, QColor(44, 194, 172, 49))
            painter.strokePath(path, QPen(QColor(16, 43, 41, 185), 4))
            painter.strokePath(path, QPen(QColor("#7ce1ce"), 2))
            if not points and shape.bounds.size().isNull():
                painter.setBrush(QColor("#7ce1ce"))
                painter.drawEllipse(transform.map(shape.bounds.center()), 4, 4)
        if points:
            for key, point in points.items():
                active = key in (self.drag, self.hover)
                painter.setPen(QPen(QColor("#245951"), 1.5))
                painter.setBrush(QColor("#7ce1ce" if active else "#f5fffd"))
                radius = 5 if active else 4
                painter.drawEllipse(point, radius, radius)
            key = self.drag if self.drag is not None else self.hover
            if key in points:
                point = points[key]
                label = list(points).index(key) + 1 if isinstance(key, int) else key
                caption = f"{label} · {vertices[key]}"
                metrics = self.fontMetrics()
                width = metrics.horizontalAdvance(caption) + 12
                height = metrics.height() + 4
                x = max(2, min(point.x() + 9, canvas.width() - width - 2))
                y = max(2, min(point.y() - height - 5, canvas.height() - height - 2))
                tag = QRectF(x, y, width, height)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(27, 43, 44, 235))
                painter.drawRoundedRect(tag, 3, 3)
                painter.setPen(Qt.GlobalColor.white)
                painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, caption)
        painter.restore()
        painter.setPen(self.palette().text().color())
        painter.drawText(
            QRectF(0, canvas.bottom() + 4, self.width(), self.height() - canvas.height() - 4),
            Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft,
            self.hint,
        )

    def hit(self, position: QPointF, transform: QTransform) -> Key | None:
        hits = []
        for key, point in self.vertices().items():
            distance = QLineF(position, transform.map(QPointF(point.x, point.y))).length()
            if distance <= 8:
                hits.append((distance, not self.can_move(key), key))
        return min(hits)[2] if hits else None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            self.editor is None
            or self.node.uses_value
            or event.button() != Qt.MouseButton.LeftButton
        ):
            return
        _, transform, target, _ = self.layout_canvas()
        pos = event.position()
        key = self.hit(pos, transform)
        if key is not None:
            if not self.can_move(key):
                return
            point = self.vertices()[key]
            self.drag_offset = transform.map(QPointF(point.x, point.y)) - pos
        elif target.contains(pos):
            key = self.place_point(pos, transform)
            if key is None:
                return
            self.drag_offset = QPointF()
        else:
            return
        self.drag = key
        self.drag_domain = transform.inverted()[0].mapRect(target)
        self.last_position = pos
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def coordinate(self, position: QPointF, transform: QTransform) -> Point:
        point = transform.inverted()[0].map(position)
        digits = 0 if self.node.reference is not None else 3
        return Point(round(point.x(), digits), round(point.y(), digits))

    def port(self, key: Key) -> str:
        return str(key)

    def can_move(self, key: Key) -> bool:
        return not self.node.wired(self.port(key))

    def set_point(self, key: Key, point: Point) -> None:
        if self.editor is not None:
            self.editor.send(self.node, self.port(key), point)

    def send_together(self, values: dict[str, object]) -> None:
        """Apply both coordinates or corners before the graph runs downstream nodes."""
        editor = self.editor
        if editor is None:
            return

        def apply():
            for port, value in values.items():
                if not self.node.wired(port):
                    editor.send(self.node, port, value)

        self.node.graph.queue(apply, self.node)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.node.uses_value:
            self.drag = self.drag_domain = self.hover = None
            self.unsetCursor()
            return
        _, transform, target, _ = self.layout_canvas()
        pos = event.position()
        if self.drag is not None:
            if pos == self.last_position:
                return
            self.last_position = pos
            pos = pos + self.drag_offset
            pos = QPointF(
                max(target.left(), min(pos.x(), target.right())),
                max(target.top(), min(pos.y(), target.bottom())),
            )
            if self.can_move(self.drag):
                self.set_point(self.drag, self.coordinate(pos, transform))
            return
        self.hover = self.hit(pos, transform)
        cursor = Qt.CursorShape.ArrowCursor
        if self.hover is not None:
            cursor = (
                Qt.CursorShape.OpenHandCursor
                if self.can_move(self.hover)
                else Qt.CursorShape.ForbiddenCursor
            )
        elif target.contains(pos):
            cursor = Qt.CursorShape.CrossCursor
        self.setCursor(cursor)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self.drag is not None:
            self.mouseMoveEvent(event)
        self.drag = None
        self.drag_domain = None
        self.mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self.hover = None
        self.update()


class VertexEditor(GeometryEditor[int]):
    instructions = "Click to add · Click an edge to insert · Drag to move · Right-click to remove"

    def port(self, key: int) -> str:
        return ld.Entry(self.node, "vertices", key).port("point")

    def vertices(self) -> dict[int, Point]:
        return {
            key: point
            for key in self.node.stacks["vertices"]
            if isinstance(point := ld.Entry(self.node, "vertices", key).point, Point)
        }

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.editor is None:
            return
        if not self.node.uses_value and event.button() == Qt.MouseButton.RightButton:
            _, transform, _, _ = self.layout_canvas()
            key = self.hit(event.position(), transform)
            if key is not None:
                self.editor.pop(self.node, "vertices", key)
        else:
            super().mousePressEvent(event)

    def place_point(self, position: QPointF, transform: QTransform) -> None:
        if self.editor is None:
            return
        vertices = self.vertices()
        keys = list(vertices)
        shape = self.preview()
        if len(keys) >= 3 and shape is not None and shape.closed:
            keys.append(keys[0])
        nearest = 6
        before = None
        for a, b in pairwise(keys):
            start = transform.map(QPointF(vertices[a].x, vertices[a].y))
            end = transform.map(QPointF(vertices[b].x, vertices[b].y))
            distance = QLineF(position, closest_point(position, start, end)).length()
            if distance < nearest:
                nearest = distance
                before = b if b != keys[0] else None

        keys = self.node.stacks["vertices"]
        if not keys or keys[-1] in vertices or not self.can_move(keys[-1]):
            self.editor.push(self.node, "vertices")
        key = keys[-1]
        if before is not None:
            self.editor.move(self.node, "vertices", key, keys.index(before))
        self.set_point(key, self.coordinate(position, transform))


class BoundsEditor(GeometryEditor[str]):
    instructions = "Drag to draw · Drag either corner to resize"
    corners = ("top_corner", "bottom_corner")

    def vertices(self) -> dict[str, Point]:
        return {
            key: cast(Point, point)
            for key in self.corners
            if (point := self.node.values[key]) is not None
        }

    def place_point(self, position: QPointF, transform: QTransform) -> str | None:
        point = self.coordinate(position, transform)
        free = [key for key in self.corners if self.can_move(key)]
        if not free:
            return None
        if len(free) == 2:
            top, bottom = (self.node.values[key] for key in self.corners)
            if top is None and bottom is not None:
                free = ["top_corner"]
            elif top is not None and bottom in (None, top):
                free = ["bottom_corner"]
        self.send_together(dict.fromkeys(free, point))
        return free[-1]


class PointEditor(GeometryEditor[str]):
    instructions = "Click to place the point · Drag to move it"

    def preview(self) -> Shape | None:
        try:
            return super().preview()
        except (ValueError, OverflowError):
            # The Point node reports invalid numeric inputs when the graph runs.
            return None

    def vertices(self) -> dict[str, Point]:
        shape = self.preview()
        return {"point": shape.points[0]} if shape is not None else {}

    def can_move(self, key: str) -> bool:
        return any(not self.node.wired(axis) for axis in ("x", "y"))

    def set_point(self, key: str, point: Point) -> None:
        self.send_together({"x": point.x, "y": point.y})

    def place_point(self, position: QPointF, transform: QTransform) -> str | None:
        if self.can_move("point"):
            self.set_point("point", self.coordinate(position, transform))
            return "point"
        return None
