"""Planar geometry in Cartesian units, or pixels when a shape has a reference."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from math import cos, hypot, isfinite, pi, sin
from numbers import Real
from typing import TYPE_CHECKING, ClassVar, Self, TypeGuard

import numpy as np
import shapely
from shapely import affinity

import labdag as ld
from labdag.node import FigureT
from labdag.ports import Value

if TYPE_CHECKING:
    from PyQt6.QtCore import QPointF, QRectF
    from PyQt6.QtGui import QPainterPath, QPolygonF

POINT_DIMENSIONS = 2
SEGMENT_VERTICES = 2
POLYGON_VERTICES = 3

# Straight segments per quarter turn in a polygonal offset.
ARC_SEGMENTS = 64
# Allow roundoff relative to the unit radius or the bounding-box diagonal.
RELATIVE_BOUNDARY_TOLERANCE = 1e-12
ORIGIN = shapely.Point(0, 0)


def closest_point(point: QPointF, a: QPointF, b: QPointF) -> QPointF:
    """Projects a QPointF onto the closed segment from a to b."""

    from PyQt6.QtCore import QPointF  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

    delta = b - a
    squared = QPointF.dotProduct(delta, delta)
    if not squared:
        return a
    position = QPointF.dotProduct(point - a, delta) / squared
    return a + max(0, min(1, position)) * delta


@dataclass(frozen=True)
class Point:
    wire_type: ClassVar[ld.DataType[Point]]
    x: float
    y: float

    def __post_init__(self) -> None:
        if not all(isinstance(n, Real) and not isinstance(n, bool) and isfinite(n) for n in (self.x, self.y)):
            raise ValueError("A point requires two finite numbers.")

    def __str__(self) -> str:
        return f"{self.x:g}, {self.y:g}"

    @classmethod
    def parse(cls, text: str) -> Self:
        x, y = text.split(",")
        return cls(float(x), float(y))

    def distance(self, other: Point) -> float:
        return hypot(self.x - other.x, self.y - other.y)

    def center(self) -> Point | None:
        return self

    def to_list(self) -> list[Point] | list[list[Point]]:
        return [self]

    @cached_property
    def geometry(self) -> shapely.Geometry:
        return shapely.Point(self.x, self.y)


PointType = Point.wire_type = ld.register_type(
    ld.DataType(
        "Point",
        Point(0, 0),
        "#27847d",
        parse=Point.parse,
        encode=lambda p: {"x": float(p.x), "y": float(p.y)},
        decode=lambda data: Point(**data),
    )
)
BoxType: ld.DataType[Box] = ld.register_type(ld.DataType("Box", color="#4c9791"))
EllipseType: ld.DataType[Ellipse] = ld.register_type(ld.DataType("Ellipse", color="#52968c"))
LineType: ld.DataType[Line] = ld.register_type(ld.DataType("Line", color="#438a88"))
# A Shape input takes a Point as it arrives.
ShapeType: ld.DataType[Shape | Point] = ld.register_type(
    ld.DataType("Shape", color="#34877e", takes=(BoxType, EllipseType, LineType, PointType))
)


class GeometryInput(ld.In[Value]):
    def check(self, value: object):
        super().check(value)
        if value is not None and getattr(type(value), "wire_type", None) not in (
            self.type,
            *self.type.takes,
        ):
            raise ValueError(f"{self.name} expects a {self.type.name}.")


class VertexInput(GeometryInput):
    """Accepts geometry directly or constructs it from a List or Array wire."""

    def __init__(self, geometry: type[Shape]):
        super().__init__(geometry.wire_type | ld.List)
        self.from_list = geometry.from_list

    def receive(self, value: object) -> object:
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, list):
            try:
                value = self.from_list(value)
            except (ValueError, OverflowError) as error:
                raise ValueError(f"{self.name}: {error}") from error
        return super().receive(value)


class GeometryObject(ld.ObjectNode[FigureT], ABC):
    """Passes through supplied geometry or constructs it from the local inputs."""

    value: ld.In
    out: ld.Out

    @abstractmethod
    def construct(self) -> object:
        """Build the geometry from the component inputs, or return None while one is missing."""

    @abstractmethod
    def send_components(self, value: object):
        """Send the component outputs for the current geometry."""

    def hidden_ports(self) -> set[str]:
        if self.uses_value:
            return self.ports.keys() - self.outputs.keys() - {"value"}
        return set()

    def current_value(self) -> object:
        return self.value if self.uses_value else self.construct()

    def update(self, ports: set[str]):
        if self.uses_value and "value" not in ports and "out" in self.sent:
            return
        value = self.current_value()
        self.out = value
        self.send_components(value)


def read_vertices(values: object) -> tuple[Point, ...]:
    if not isinstance(values, (list, tuple)):
        raise ValueError("Expected a list of points.")  # noqa: TRY004 - Port conversion reports invalid input with ValueError.
    points = []
    for value in values:
        if isinstance(value, Point):
            points.append(value)
        elif isinstance(value, (list, tuple)) and len(value) == POINT_DIMENSIONS:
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

    def __str__(self) -> str:
        if self.wire_type in (ShapeType, LineType):
            count = len(self.points) + sum(map(len, self.other_rings))
            return f"{count} {'vertex' if count == 1 else 'vertices'}"
        return f"{self.points[0]}  →  {self.points[-1]}"

    @property
    def bounds(self) -> QRectF:
        return self.path().boundingRect() if self.other_rings else self.vertices().boundingRect()

    def boundary_points(self) -> tuple[Point, ...]:
        return self.points

    def vertices(self) -> QPolygonF:

        from PyQt6.QtCore import QPointF  # noqa: PLC0415 - Load the Qt preview or editor only when requested.
        from PyQt6.QtGui import QPolygonF  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

        return QPolygonF([QPointF(p.x, p.y) for p in self.boundary_points()])

    def path(self) -> QPainterPath:

        from PyQt6.QtCore import QPointF  # noqa: PLC0415 - Load the Qt preview or editor only when requested.
        from PyQt6.QtGui import QPainterPath, QPolygonF  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

        path = QPainterPath()
        path.addPolygon(self.vertices())
        if self.closed:
            path.closeSubpath()
        for ring in self.other_rings:
            path.addPolygon(QPolygonF([QPointF(p.x, p.y) for p in ring]))
            path.closeSubpath()
        return path

    def outline(self) -> list[Point]:
        """Lists the points of the first contour in order."""
        return list(self.boundary_points())

    def to_list(self) -> list[Point] | list[list[Point]]:
        """Lists the boundary points in order, with one list per contour for a compound shape."""
        points = self.outline()
        if self.other_rings:
            return [points, *map(list, self.other_rings)]
        return points

    @classmethod
    def from_list(cls, items: object) -> Self:
        """Reads an ordered series of points or a list of contours."""
        if not isinstance(items, list):
            raise ValueError("Shape conversion requires a list of points.")  # noqa: TRY004 - Port conversion reports invalid input with ValueError.

        first = items[0] if items else None
        if isinstance(first, (list, tuple)) and first and isinstance(first[0], (Point, list, tuple)):
            rings = [read_vertices(ring) for ring in items]
            if len(rings) > 1 and any(len(set(ring)) < POLYGON_VERTICES for ring in rings):
                raise ValueError("Each contour of a compound shape needs three distinct points.")
            return cls(rings[0], tuple(rings[1:]))
        return cls(read_vertices(items))

    @classmethod
    def from_area(cls, area: shapely.Geometry) -> Self:
        rings = [
            tuple(Point(x, y) for x, y in ring.coords[:-1])
            for polygon in shapely.get_parts(area)
            for ring in shapely.get_rings(polygon)
            if not ring.is_empty
        ]
        return cls(rings[0], tuple(rings[1:])) if rings else cls(())

    @cached_property
    def geometry(self) -> shapely.Geometry:
        points = [(p.x, p.y) for p in self.boundary_points()]
        if not points:
            return shapely.Polygon()
        if len(set(points)) == 1:
            return shapely.Point(points[0])
        if len(points) == SEGMENT_VERTICES:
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
        return shapely.make_valid(polygon)

    def center(self) -> Point | None:
        if not self.points:
            return None
        if len(self.points) >= POLYGON_VERTICES and self.geometry.area:
            middle = self.geometry.centroid
            return Point(middle.x, middle.y)
        x0, y0, x1, y1 = self.geometry.bounds
        return Point((x0 + x1) / 2, (y0 + y1) / 2)


class Line(Shape):
    wire_type = LineType
    closed = False

    @classmethod
    def from_list(cls, items: object) -> Self:
        return cls(read_vertices(items))

    @cached_property
    def geometry(self) -> shapely.Geometry:
        if len(set(self.points)) == 1:
            return self.points[0].geometry
        return shapely.LineString([(p.x, p.y) for p in self.points])

    def center(self) -> Point | None:
        if not self.geometry.length:
            return self.points[0] if self.points else None
        middle = self.geometry.interpolate(0.5, normalized=True)
        return Point(middle.x, middle.y)


class Box(Shape):
    wire_type = BoxType

    def boundary_points(self) -> tuple[Point, ...]:
        a, b = self.points
        return a, Point(b.x, a.y), b, Point(a.x, b.y)


class Ellipse(Shape):
    wire_type = EllipseType

    def outline(self) -> list[Point]:
        if self.geometry.geom_type != "Polygon":
            return super().outline()
        return [Point(x, y) for x, y in self.geometry.exterior.coords[:-1]]

    @cached_property
    def geometry(self) -> shapely.Geometry:
        a, b = self.points
        width, height = abs(a.x - b.x), abs(a.y - b.y)
        if not width or not height:
            return super().geometry
        disk = ORIGIN.buffer(1, quad_segs=ARC_SEGMENTS)
        return affinity.affine_transform(disk, [width / 2, 0, 0, height / 2, (a.x + b.x) / 2, (a.y + b.y) / 2])

    def in_unit_circle(self, geometry: shapely.Geometry) -> shapely.Geometry:
        x0, y0, x1, y1 = self.geometry.bounds
        shifted = affinity.translate(geometry, -(x0 + x1) / 2, -(y0 + y1) / 2)
        return affinity.scale(shifted, 2 / (x1 - x0), 2 / (y1 - y0), origin=(0, 0))

    def path(self) -> QPainterPath:

        from PyQt6.QtGui import QPainterPath  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

        path = QPainterPath()
        path.addEllipse(self.bounds)
        return path

    def relative_axes(self, other: Ellipse) -> tuple[float, float, float, float]:
        """Return the center offset and radii of the other ellipse in unit-circle coordinates."""
        left, bottom, right, top = self.geometry.bounds
        x0, y0, x1, y1 = other.geometry.bounds
        width, height = right - left, top - bottom
        return (
            abs(x0 + x1 - left - right) / width,
            abs(y0 + y1 - bottom - top) / height,
            (x1 - x0) / width,
            (y1 - y0) / height,
        )

    def covers_ellipse(self, inner: Ellipse) -> bool:
        # In unit-circle space, symmetry puts the farthest point in the first quadrant.
        # The derivative of its squared distance changes from positive to negative at the peak.
        x, y, a, b = self.relative_axes(inner)
        low, high = 0.0, pi / 2
        for _ in range(52):
            angle = (low + high) / 2
            c, s = cos(angle), sin(angle)
            if b * c * (y + b * s) > a * s * (x + a * c):
                low = angle
            else:
                high = angle
        return hypot(x + a * c, y + b * s) <= 1 + RELATIVE_BOUNDARY_TOLERANCE


def is_oval(shape: Point | Shape | None) -> TypeGuard[Ellipse]:
    return isinstance(shape, Ellipse) and shape.geometry.geom_type == "Polygon"


def boundary_tolerance(geometry: shapely.Geometry) -> float:
    """Allows for rounding when a computed point lands on a segment."""
    if geometry.is_empty:
        return 0.0
    left, bottom, right, top = geometry.bounds
    return RELATIVE_BOUNDARY_TOLERANCE * hypot(right - left, top - bottom)


def contains(outer: Point | Shape | None, inner: Point | Shape | None) -> bool:
    """Checks the entire inner geometry, including the boundary of the outer geometry."""
    if outer is None or inner is None:
        return False
    if is_oval(outer):
        if is_oval(inner):
            return outer.covers_ellipse(inner)
        points = shapely.get_coordinates(outer.in_unit_circle(inner.geometry))
        return bool(len(points)) and all(hypot(x, y) <= 1 + RELATIVE_BOUNDARY_TOLERANCE for x, y in points)
    if is_oval(inner):
        # Only the filled area can enclose a disk. Its nearest boundary must clear the radius.
        area = inner.in_unit_circle(outer.geometry).buffer(0)
        return area.contains(ORIGIN) and area.boundary.distance(ORIGIN) >= 1 - RELATIVE_BOUNDARY_TOLERANCE
    a, b = outer.geometry, inner.geometry
    if a.covers(b):
        return True
    if isinstance(b, shapely.Point):
        return a.dwithin(b, boundary_tolerance(a))
    if shapely.get_dimensions(b) == 1:
        return a.buffer(boundary_tolerance(a)).covers(b)
    return False


def intersects(a: Point | Shape | None, b: Point | Shape | None) -> bool:
    """Returns true when any point belongs to both shapes, including their boundaries."""
    if a is None or b is None:
        return False
    if is_oval(b):
        a, b = b, a
    if not is_oval(a):
        first, second = a.geometry, b.geometry
        return first.dwithin(second, max(boundary_tolerance(first), boundary_tolerance(second)))
    if not is_oval(b):
        return a.in_unit_circle(b.geometry).distance(ORIGIN) <= 1 + RELATIVE_BOUNDARY_TOLERANCE

    # Map a to the unit circle and find the nearest point of b to its center.
    x, y, rx, ry = a.relative_axes(b)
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
    return hypot(x * t / (t + rx * rx), y * t / (t + ry * ry)) <= 1 + RELATIVE_BOUNDARY_TOLERANCE


def offset(shape: Point | Shape | None, distance: float) -> Point | Shape | None:
    """Moves the boundary outward by a signed distance in coordinate units."""
    if shape is None or distance == 0:
        return shape
    geometry = shape.geometry
    if isinstance(geometry, shapely.Point):
        x, y = geometry.x, geometry.y
        radius = distance
    else:
        x0, y0, x1, y1 = geometry.bounds
        if not isinstance(shape, Ellipse) or x1 - x0 != y1 - y0:
            return Shape.from_area(geometry.buffer(distance, quad_segs=ARC_SEGMENTS))
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        radius = (x1 - x0) / 2 + distance
    if radius <= 0:
        return Shape(())
    return Ellipse((Point(x - radius, y - radius), Point(x + radius, y + radius)))
