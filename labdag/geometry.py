"""Planar geometry in Cartesian units, or pixels when a shape has a reference."""

from __future__ import annotations

import sys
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
from labdag.ports import ValueT

if TYPE_CHECKING:
    from PyQt6.QtCore import QRectF
    from PyQt6.QtGui import QPainterPath, QPolygonF

# The coordinates of a planar point.
POINT_DIMENSIONS = 2
# The vertices of a line segment.
SEGMENT_VERTICES = 2
# The fewest vertices that enclose an area.
POLYGON_VERTICES = 3

# The straight segments per quarter turn of a polygon that approximates a curve.
ARC_SEGMENTS = 64
# The roundoff allowance relative to the unit radius or the bounding-box diagonal.
RELATIVE_BOUNDARY_TOLERANCE = 1e-12
# The bisection steps that narrow the angle of the farthest point of an inner ellipse. One step per
# significand bit of a float64 narrows the quarter turn below the float spacing near 1.
COVER_BISECTION_STEPS = sys.float_info.mant_dig
# The bisection steps that narrow the multiplier of the nearest point between two ellipses.
INTERSECTION_BISECTION_STEPS = 64
ORIGIN = shapely.Point(0, 0)


@dataclass(frozen=True)
class Point:
    wire_type: ClassVar[ld.DataType[Point]]
    x: float
    y: float

    def __post_init__(self):
        if not all(
            isinstance(coordinate, Real) and not isinstance(coordinate, bool) and isfinite(coordinate)
            for coordinate in (self.x, self.y)
        ):
            raise ValueError("A point requires two finite numbers.")

    def __str__(self) -> str:
        return f"{self.x:g}, {self.y:g}"

    @classmethod
    def parse(cls, text: str) -> Self:
        x, y = text.split(",")
        return cls(float(x), float(y))

    def measure_distance(self, other: Point) -> float:
        return hypot(self.x - other.x, self.y - other.y)

    def find_center(self) -> Point | None:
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
        encode=lambda point: {"x": float(point.x), "y": float(point.y)},
        decode=lambda coordinates: Point(**coordinates),
    )
)
BoxType: ld.DataType[Box] = ld.register_type(ld.DataType("Box", color="#4c9791"))
EllipseType: ld.DataType[Ellipse] = ld.register_type(ld.DataType("Ellipse", color="#52968c"))
LineType: ld.DataType[Line] = ld.register_type(ld.DataType("Line", color="#438a88"))
# A Shape input takes a Point as it arrives.
ShapeType: ld.DataType[Shape | Point] = ld.register_type(
    ld.DataType("Shape", color="#34877e", takes=(BoxType, EllipseType, LineType, PointType))
)


class GeometryInput(ld.In[ValueT]):
    def check(self, value: object):
        super().check(value)
        if value is not None and getattr(type(value), "wire_type", None) not in (
            self.type,
            *self.type.takes,
        ):
            raise ValueError(f"{self.name} expects a {self.type.name}.")


class VertexInput(GeometryInput):
    """Accepts geometry directly or constructs it from a List or Array wire."""

    def __init__(self, shape_class: type[Shape]):
        super().__init__(shape_class.wire_type | ld.List)
        self.from_list = shape_class.from_list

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
        """Returns the geometry built from the component inputs, or None while one is missing."""

    @abstractmethod
    def send_components(self, value: object):
        """Sends the component outputs of the current geometry."""

    def find_hidden_ports(self) -> set[str]:
        if self.is_value_supplied:
            return self.ports.keys() - self.outputs.keys() - {"value"}
        return set()

    def resolve_value(self) -> object:
        return self.value if self.is_value_supplied else self.construct()

    def update(self, ports: set[str]):
        if self.is_value_supplied and "value" not in ports and "out" in self.sent:
            return
        value = self.resolve_value()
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
    is_closed = True

    def __str__(self) -> str:
        if self.wire_type in (ShapeType, LineType):
            count = len(self.points) + sum(map(len, self.other_rings))
            return f"{count} {'vertex' if count == 1 else 'vertices'}"
        return f"{self.points[0]}  →  {self.points[-1]}"

    @property
    def bounds(self) -> QRectF:
        return self.build_path().boundingRect() if self.other_rings else self.list_vertices().boundingRect()

    def list_boundary_points(self) -> tuple[Point, ...]:
        return self.points

    def list_vertices(self) -> QPolygonF:
        from PyQt6.QtCore import QPointF  # noqa: PLC0415 - Load the Qt preview or editor only when requested.
        from PyQt6.QtGui import QPolygonF  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

        return QPolygonF([QPointF(point.x, point.y) for point in self.list_boundary_points()])

    def build_path(self) -> QPainterPath:
        from PyQt6.QtCore import QPointF  # noqa: PLC0415 - Load the Qt preview or editor only when requested.
        from PyQt6.QtGui import QPainterPath, QPolygonF  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

        path = QPainterPath()
        path.addPolygon(self.list_vertices())
        if self.is_closed:
            path.closeSubpath()
        for ring in self.other_rings:
            path.addPolygon(QPolygonF([QPointF(point.x, point.y) for point in ring]))
            path.closeSubpath()
        return path

    def trace_outline(self) -> list[Point]:
        """Lists the points of the first contour in order."""
        return list(self.list_boundary_points())

    def to_list(self) -> list[Point] | list[list[Point]]:
        """Lists the boundary points in order, with one list per contour for a compound shape."""
        points = self.trace_outline()
        if self.other_rings:
            return [points, *map(list, self.other_rings)]
        return points

    @classmethod
    def from_list(cls, values: object) -> Self:
        """Reads an ordered series of points or a list of contours."""
        if not isinstance(values, list):
            raise ValueError("Shape conversion requires a list of points.")  # noqa: TRY004 - Port conversion reports invalid input with ValueError.

        first = values[0] if values else None
        if isinstance(first, (list, tuple)) and first and isinstance(first[0], (Point, list, tuple)):
            rings = [read_vertices(ring) for ring in values]
            if len(rings) > 1 and any(len(set(ring)) < POLYGON_VERTICES for ring in rings):
                raise ValueError("Each contour of a compound shape needs three distinct points.")
            return cls(rings[0], tuple(rings[1:]))
        return cls(read_vertices(values))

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
        points = [(point.x, point.y) for point in self.list_boundary_points()]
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
                *(shapely.LinearRing([(point.x, point.y) for point in ring]) for ring in self.other_rings),
            ]
            return shapely.build_area(shapely.MultiLineString(loops))
        if polygon.is_valid:
            return polygon
        return shapely.make_valid(polygon)

    def find_center(self) -> Point | None:
        if not self.points:
            return None
        if len(self.points) >= POLYGON_VERTICES and self.geometry.area:
            middle = self.geometry.centroid
            return Point(middle.x, middle.y)
        x0, y0, x1, y1 = self.geometry.bounds
        return Point((x0 + x1) / 2, (y0 + y1) / 2)


class Line(Shape):
    wire_type = LineType
    is_closed = False

    @classmethod
    def from_list(cls, values: object) -> Self:
        return cls(read_vertices(values))

    @cached_property
    def geometry(self) -> shapely.Geometry:
        if len(set(self.points)) == 1:
            return self.points[0].geometry
        return shapely.LineString([(point.x, point.y) for point in self.points])

    def find_center(self) -> Point | None:
        if not self.geometry.length:
            return self.points[0] if self.points else None
        middle = self.geometry.interpolate(0.5, normalized=True)
        return Point(middle.x, middle.y)


class Box(Shape):
    wire_type = BoxType

    def list_boundary_points(self) -> tuple[Point, ...]:
        corner, opposite = self.points
        return corner, Point(opposite.x, corner.y), opposite, Point(corner.x, opposite.y)


class Ellipse(Shape):
    wire_type = EllipseType

    def trace_outline(self) -> list[Point]:
        if self.geometry.geom_type != "Polygon":
            return super().trace_outline()
        return [Point(x, y) for x, y in self.geometry.exterior.coords[:-1]]

    @cached_property
    def geometry(self) -> shapely.Geometry:
        corner, opposite = self.points
        width, height = abs(corner.x - opposite.x), abs(corner.y - opposite.y)
        if not width or not height:
            return super().geometry
        disk = ORIGIN.buffer(1, quad_segs=ARC_SEGMENTS)
        center_x, center_y = (corner.x + opposite.x) / 2, (corner.y + opposite.y) / 2
        return affinity.affine_transform(disk, [width / 2, 0, 0, height / 2, center_x, center_y])

    def map_to_unit_circle(self, geometry: shapely.Geometry) -> shapely.Geometry:
        x0, y0, x1, y1 = self.geometry.bounds
        shifted = affinity.translate(geometry, -(x0 + x1) / 2, -(y0 + y1) / 2)
        return affinity.scale(shifted, 2 / (x1 - x0), 2 / (y1 - y0), origin=(0, 0))

    def build_path(self) -> QPainterPath:
        from PyQt6.QtGui import QPainterPath  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

        path = QPainterPath()
        path.addEllipse(self.bounds)
        return path

    def measure_relative_axes(self, other: Ellipse) -> tuple[float, float, float, float]:
        """Returns the center offset and radii of the other ellipse in unit-circle coordinates."""
        left, bottom, right, top = self.geometry.bounds
        x0, y0, x1, y1 = other.geometry.bounds
        width, height = right - left, top - bottom
        return (
            abs(x0 + x1 - left - right) / width,
            abs(y0 + y1 - bottom - top) / height,
            (x1 - x0) / width,
            (y1 - y0) / height,
        )

    def is_covering_ellipse(self, inner: Ellipse) -> bool:
        # In unit-circle space, symmetry puts the farthest point in the first quadrant.
        # The derivative of its squared distance changes from positive to negative at the peak.
        x, y, radius_x, radius_y = self.measure_relative_axes(inner)
        low, high = 0.0, pi / 2
        for _ in range(COVER_BISECTION_STEPS):
            angle = (low + high) / 2
            cosine, sine = cos(angle), sin(angle)
            if radius_y * cosine * (y + radius_y * sine) > radius_x * sine * (x + radius_x * cosine):
                low = angle
            else:
                high = angle
        return hypot(x + radius_x * cosine, y + radius_y * sine) <= 1 + RELATIVE_BOUNDARY_TOLERANCE


def is_oval(shape: Point | Shape | None) -> TypeGuard[Ellipse]:
    return isinstance(shape, Ellipse) and shape.geometry.geom_type == "Polygon"


def measure_boundary_tolerance(geometry: shapely.Geometry) -> float:
    """Returns the roundoff allowance for a computed point on the boundary, scaled to the geometry."""
    if geometry.is_empty:
        return 0.0
    left, bottom, right, top = geometry.bounds
    return RELATIVE_BOUNDARY_TOLERANCE * hypot(right - left, top - bottom)


def is_covering(outer: Point | Shape | None, inner: Point | Shape | None) -> bool:
    """Returns true when the outer geometry covers the entire inner geometry, including the outer boundary."""
    if outer is None or inner is None:
        return False
    if is_oval(outer):
        if is_oval(inner):
            return outer.is_covering_ellipse(inner)
        points = shapely.get_coordinates(outer.map_to_unit_circle(inner.geometry))
        return bool(len(points)) and all(hypot(x, y) <= 1 + RELATIVE_BOUNDARY_TOLERANCE for x, y in points)
    if is_oval(inner):
        # Only the filled area can enclose a disk. Its nearest boundary must clear the radius.
        area = inner.map_to_unit_circle(outer.geometry).buffer(0)
        return area.contains(ORIGIN) and area.boundary.distance(ORIGIN) >= 1 - RELATIVE_BOUNDARY_TOLERANCE
    outer_geometry, inner_geometry = outer.geometry, inner.geometry
    if outer_geometry.covers(inner_geometry):
        return True
    if isinstance(inner_geometry, shapely.Point):
        return outer_geometry.dwithin(inner_geometry, measure_boundary_tolerance(outer_geometry))
    if shapely.get_dimensions(inner_geometry) == 1:
        return outer_geometry.buffer(measure_boundary_tolerance(outer_geometry)).covers(inner_geometry)
    return False


def is_intersecting(first: Point | Shape | None, second: Point | Shape | None) -> bool:
    """Returns true when any point belongs to both shapes, including their boundaries."""
    if first is None or second is None:
        return False
    if is_oval(second):
        first, second = second, first
    if not is_oval(first):
        tolerance = max(measure_boundary_tolerance(first.geometry), measure_boundary_tolerance(second.geometry))
        return first.geometry.dwithin(second.geometry, tolerance)
    if not is_oval(second):
        return first.map_to_unit_circle(second.geometry).distance(ORIGIN) <= 1 + RELATIVE_BOUNDARY_TOLERANCE

    # Map the first ellipse to the unit circle and find the nearest point of the second to its center.
    x, y, radius_x, radius_y = first.measure_relative_axes(second)
    if hypot(x / radius_x, y / radius_y) <= 1:
        return True
    # For a Lagrange multiplier m, the offset (rx² x / (m + rx²), ry² y / (m + ry²)) from the center
    # of the second ellipse lies on its rim, with rx and ry as its radii.
    squared_x, squared_y = radius_x * radius_x, radius_y * radius_y
    low, high = 0.0, hypot(radius_x * x, radius_y * y)
    for _ in range(INTERSECTION_BISECTION_STEPS):
        multiplier = (low + high) / 2
        if hypot(radius_x * x / (multiplier + squared_x), radius_y * y / (multiplier + squared_y)) > 1:
            low = multiplier
        else:
            high = multiplier
    nearest_x, nearest_y = x * multiplier / (multiplier + squared_x), y * multiplier / (multiplier + squared_y)
    return hypot(nearest_x, nearest_y) <= 1 + RELATIVE_BOUNDARY_TOLERANCE


def offset(shape: Point | Shape | None, distance: float) -> Point | Shape | None:
    """Returns the shape with its boundary moved outward by a signed distance in coordinate units."""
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
