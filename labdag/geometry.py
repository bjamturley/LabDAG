"""Planar geometry in Cartesian units, or pixels when a shape has a reference."""

from dataclasses import dataclass
from functools import cached_property
from math import cos, hypot, isfinite, pi, sin
from numbers import Real

import shapely
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QPainterPath, QPolygonF
from shapely import affinity

from labdag.graph import DataType, In, List, ObjectNode
from labdag.images import ImageType
from labdag.video import VideoType

# Straight segments per quarter turn in a polygonal offset.
ARC_SEGMENTS = 64
ORIGIN = shapely.Point(0, 0)


def closest_point(point, a, b):
    """Projects a QPointF onto the closed segment from a to b."""
    delta = b - a
    squared = QPointF.dotProduct(delta, delta)
    if not squared:
        return a
    position = QPointF.dotProduct(point - a, delta) / squared
    return a + max(0, min(1, position)) * delta


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def __post_init__(self):
        if not all(
            isinstance(n, Real) and not isinstance(n, bool) and isfinite(n)
            for n in (self.x, self.y)
        ):
            raise ValueError("A point requires two finite numbers.")

    def __str__(self):
        return f"{self.x:g}, {self.y:g}"

    @classmethod
    def parse(cls, text):
        x, y = text.split(",")
        return cls(float(x), float(y))

    def distance(self, other):
        return hypot(self.x - other.x, self.y - other.y)

    def center(self):
        return self

    def to_list(self):
        return [self]

    @cached_property
    def geometry(self):
        return shapely.Point(self.x, self.y)


PointType = Point.wire_type = DataType(
    "Point",
    Point(0, 0),
    "#27847d",
    parse=Point.parse,
    encode=lambda p: {"x": float(p.x), "y": float(p.y)},
    decode=lambda data: Point(**data),
)
BoxType = DataType("Box", color="#4c9791")
EllipseType = DataType("Ellipse", color="#52968c")
LineType = DataType("Line", color="#438a88")
ShapeType = DataType("Shape", color="#34877e", takes=(BoxType, EllipseType, LineType, PointType))


class GeometryInput(In):
    def check(self, value):
        super().check(value)
        if value is not None and getattr(type(value), "wire_type", None) not in (
            self.type,
            *self.type.takes,
        ):
            raise ValueError(f"{self.name} expects a {self.type.name}.")


class VertexInput(GeometryInput):
    """Accepts geometry directly or constructs it from a List wire."""

    def __init__(self, geometry):
        kind = geometry.wire_type
        super().__init__(
            DataType(f"{kind.name} or List", color=kind.color, takes=(kind, *kind.takes, List))
        )
        self.from_list = geometry.from_list

    def receive(self, value):
        if isinstance(value, list):
            try:
                value = self.from_list(value)
            except (ValueError, OverflowError) as error:
                raise ValueError(f"{self.name}: {error}") from error
        return super().receive(value)


class GeometryObject(ObjectNode):
    """Passes through supplied geometry or constructs it from the local inputs."""

    def hidden_ports(self):
        if self.uses_value:
            return self.ports.keys() - self.outputs.keys() - {"value"}
        return set()

    def current_value(self):
        return self.value if self.uses_value else self.construct()

    def update(self, ports):
        if self.uses_value and "value" not in ports and "out" in self.sent:
            return
        value = self.current_value()
        self.out = value
        self.send_components(value)


class GeometryNode(GeometryObject):
    """Edits planar geometry over an optional image or video."""

    reference = In(ImageType | VideoType)

    def __init_subclass__(cls):
        super().__init_subclass__()
        cls.ports["reference"] = cls.ports.pop("reference")

    def hidden_ports(self):
        return super().hidden_ports() - {"reference"}

    def update(self, ports):
        if ports != {"reference"} or "out" not in self.sent:
            super().update(ports)

    def figure(self):
        return self.editor_type(self)

    def draw(self, figure):
        figure.update()


def read_vertices(values):
    if not isinstance(values, (list, tuple)):
        raise ValueError("Expected a list of points.")
    points = []
    for value in values:
        if isinstance(value, Point):
            points.append(value)
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            points.append(Point(*value))
        else:
            raise ValueError("Each vertex must be a Point or numeric x, y pair.")
    return tuple(points)


@dataclass(frozen=True)
class Shape:
    points: tuple[Point, ...]
    # Further closed contours hold holes or disconnected parts of an offset.
    other_rings: tuple[tuple[Point, ...], ...] = ()
    wire_type = ShapeType
    closed = True

    def __str__(self):
        if self.wire_type in (ShapeType, LineType):
            count = len(self.points) + sum(map(len, self.other_rings))
            return f"{count} {'vertex' if count == 1 else 'vertices'}"
        return f"{self.points[0]}  →  {self.points[-1]}"

    @property
    def bounds(self):
        return self.path().boundingRect() if self.other_rings else self.vertices().boundingRect()

    def vertices(self):
        return QPolygonF([QPointF(p.x, p.y) for p in self.points])

    def path(self):
        path = QPainterPath()
        path.addPolygon(self.vertices())
        if self.closed:
            path.closeSubpath()
        for ring in self.other_rings:
            path.addPolygon(QPolygonF([QPointF(p.x, p.y) for p in ring]))
            path.closeSubpath()
        return path

    def to_list(self):
        """Lists the boundary points in order, with one list per contour for a compound shape."""
        points = [Point(p.x(), p.y()) for p in self.vertices()]
        if self.other_rings:
            return [points, *map(list, self.other_rings)]
        return points

    @classmethod
    def from_list(cls, items):
        """Reads an ordered series of points or a list of contours."""
        if not isinstance(items, list):
            raise ValueError("Shape conversion requires a list of points.")

        first = items[0] if items else None
        if (
            isinstance(first, (list, tuple))
            and first
            and isinstance(first[0], (Point, list, tuple))
        ):
            rings = [read_vertices(ring) for ring in items]
            if len(rings) > 1 and any(len(set(ring)) < 3 for ring in rings):
                raise ValueError("Each contour of a compound shape needs three distinct points.")
            return cls(rings[0], tuple(rings[1:]))
        return cls(read_vertices(items))

    @classmethod
    def from_area(cls, area):
        rings = [
            tuple(Point(x, y) for x, y in ring.coords[:-1])
            for polygon in shapely.get_parts(area)
            for ring in shapely.get_rings(polygon)
            if not ring.is_empty
        ]
        return cls(rings[0], tuple(rings[1:])) if rings else cls(())

    @cached_property
    def geometry(self):
        points = [(p.x(), p.y()) for p in self.vertices()]
        if not points:
            return shapely.Polygon()
        if len(set(points)) == 1:
            return shapely.Point(points[0])
        if len(points) == 2:
            return shapely.LineString(points)
        polygon = shapely.Polygon(points)
        if self.other_rings:
            loops = [
                polygon.exterior,
                *(shapely.LinearRing([(p.x, p.y) for p in ring]) for ring in self.other_rings),
            ]
            return shapely.build_area(shapely.MultiLineString(loops))
        if polygon.is_valid:
            return polygon
        # Keep the editor's odd-even fill and any edges outside the filled area.
        rings = [
            [(p.x(), p.y()) for p in ring] for ring in self.path().simplified().toSubpathPolygons()
        ]
        return shapely.build_area(shapely.MultiLineString(rings)).union(polygon.exterior)

    def center(self):
        if not self.points:
            return None
        if len(self.points) > 2 and self.geometry.area:
            middle = self.geometry.centroid
            return Point(middle.x, middle.y)
        middle = self.bounds.center()
        return Point(middle.x(), middle.y())


class Line(Shape):
    wire_type = LineType
    closed = False

    @classmethod
    def from_list(cls, items):
        return cls(read_vertices(items))

    @cached_property
    def geometry(self):
        if len(set(self.points)) == 1:
            return self.points[0].geometry
        return shapely.LineString([(p.x, p.y) for p in self.points])

    def center(self):
        if not self.geometry.length:
            return self.points[0] if self.points else None
        middle = self.geometry.interpolate(0.5, normalized=True)
        return Point(middle.x, middle.y)


class Box(Shape):
    wire_type = BoxType

    def vertices(self):
        a, b = self.points
        return QPolygonF(
            [QPointF(a.x, a.y), QPointF(b.x, a.y), QPointF(b.x, b.y), QPointF(a.x, b.y)]
        )


class Ellipse(Shape):
    wire_type = EllipseType

    def to_list(self):
        if self.bounds.isEmpty():
            return super().to_list()
        return [Point(x, y) for x, y in self.geometry.exterior.coords[:-1]]

    @cached_property
    def geometry(self):
        rect = self.bounds
        if rect.isEmpty():
            return super().geometry
        center = rect.center()
        disk = ORIGIN.buffer(1, quad_segs=ARC_SEGMENTS)
        return affinity.affine_transform(
            disk, [rect.width() / 2, 0, 0, rect.height() / 2, center.x(), center.y()]
        )

    def in_unit_circle(self, geometry):
        rect = self.bounds
        center = rect.center()
        shifted = affinity.translate(geometry, -center.x(), -center.y())
        return affinity.scale(shifted, 2 / rect.width(), 2 / rect.height(), origin=(0, 0))

    def path(self):
        path = QPainterPath()
        path.addEllipse(self.bounds)
        return path

    def covers_ellipse(self, inner):
        # In unit-circle space, symmetry puts the farthest point in the first quadrant.
        # The derivative of its squared distance changes from positive to negative at the peak.
        outer = self.bounds
        offset = inner.center() - outer.center()
        x, y = 2 * abs(offset.x()) / outer.width(), 2 * abs(offset.y()) / outer.height()
        a, b = inner.width() / outer.width(), inner.height() / outer.height()
        low, high = 0.0, pi / 2
        for _ in range(52):
            angle = (low + high) / 2
            c, s = cos(angle), sin(angle)
            if b * c * (y + b * s) > a * s * (x + a * c):
                low = angle
            else:
                high = angle
        return hypot(x + a * c, y + b * s) <= 1 + 1e-12


def is_oval(shape):
    return isinstance(shape, Ellipse) and not shape.bounds.isEmpty()


def boundary_tolerance(geometry):
    """Allows for rounding when a computed point lands on a segment."""
    if geometry.is_empty:
        return 0.0
    left, bottom, right, top = geometry.bounds
    return 1e-12 * hypot(right - left, top - bottom)


def contains(outer, inner):
    """Checks the entire inner geometry, including the boundary of the outer geometry."""
    if outer is None or inner is None:
        return False
    if is_oval(outer):
        if is_oval(inner):
            return outer.covers_ellipse(inner.bounds)
        points = shapely.get_coordinates(outer.in_unit_circle(inner.geometry))
        return bool(len(points)) and all(hypot(x, y) <= 1 + 1e-12 for x, y in points)
    if is_oval(inner):
        # Only the filled area can enclose a disk. Its nearest boundary must clear the radius.
        area = inner.in_unit_circle(outer.geometry).buffer(0)
        return area.contains(ORIGIN) and area.boundary.distance(ORIGIN) >= 1 - 1e-12
    a, b = outer.geometry, inner.geometry
    if a.covers(b):
        return True
    if isinstance(b, shapely.Point):
        return a.dwithin(b, boundary_tolerance(a))
    if shapely.get_dimensions(b) == 1:
        return a.buffer(boundary_tolerance(a)).covers(b)
    return False


def intersects(a, b):
    """Returns true when any point belongs to both shapes, including their boundaries."""
    if a is None or b is None:
        return False
    if is_oval(b):
        a, b = b, a
    if not is_oval(a):
        first, second = a.geometry, b.geometry
        return first.dwithin(second, max(boundary_tolerance(first), boundary_tolerance(second)))
    if not is_oval(b):
        return a.in_unit_circle(b.geometry).distance(ORIGIN) <= 1 + 1e-12

    # Map a to the unit circle and find the nearest point of b to its center.
    first, second = a.bounds, b.bounds
    delta = second.center() - first.center()
    x, y = 2 * abs(delta.x()) / first.width(), 2 * abs(delta.y()) / first.height()
    rx, ry = second.width() / first.width(), second.height() / first.height()
    if hypot(x / rx, y / ry) <= 1:
        return True
    # The projected point (rx² x / (t + rx²), ry² y / (t + ry²)) lies on b's rim.
    low, high = 0.0, hypot(rx * x, ry * y)
    for _ in range(64):
        t = (low + high) / 2
        if hypot(rx * x / (t + rx * rx), ry * y / (t + ry * ry)) > 1:
            low = t
        else:
            high = t
    return hypot(x * t / (t + rx * rx), y * t / (t + ry * ry)) <= 1 + 1e-12


def offset(shape, distance):
    """Moves the boundary outward by a signed distance in coordinate units."""
    if shape is None or distance == 0:
        return shape
    if isinstance(shape, Ellipse) and shape.bounds.width() == shape.bounds.height():
        center = shape.bounds.center()
        x, y = center.x(), center.y()
        radius = shape.bounds.width() / 2 + distance
    elif isinstance(shape.geometry, shapely.Point):
        x, y = shape.geometry.x, shape.geometry.y
        radius = distance
    else:
        return Shape.from_area(shape.geometry.buffer(distance, quad_segs=ARC_SEGMENTS))
    if radius <= 0:
        return Shape(())
    return Ellipse((Point(x - radius, y - radius), Point(x + radius, y + radius)))
