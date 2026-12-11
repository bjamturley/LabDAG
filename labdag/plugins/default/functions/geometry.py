"""Functions on points and shapes."""

from __future__ import annotations

from math import isfinite

import labdag as ld
from labdag.geometry import (
    GeometryInput,
    Point,
    PointType,
    ShapeType,
    is_covering,
    is_intersecting,
    offset,
)
from labdag.mesh import CubeType, MeshType, Point3D, Point3DType, SphereType

POINT = PointType | Point3DType


class Distance(ld.Node):
    """Measures the straight-line distance between two points in their coordinate units."""

    KIND = "labdag.distance"
    first = GeometryInput(POINT)
    second = GeometryInput(POINT)
    out = ld.Out(ld.Number)

    def update(self, _ports: set[str]):
        match self.first, self.second:
            case (None, _) | (_, None):
                self.out = None
            case Point() as first, Point() as second:
                self.out = first.measure_distance(second)
            case Point3D() as first, Point3D() as second:
                self.out = first.measure_distance(second)
            case _:
                raise ValueError("Distance requires two points of the same dimension.")


class CenterOutput(ld.Out):
    def resolve_carried_type(self, source: ld.DataType, _value: object) -> ld.DataType:
        if source == ld.Any:
            return ld.Any
        return Point3DType if source == Point3DType or MeshType.can_accept(source) else PointType


class Center(ld.Node):
    """Finds the area centroid of a polygon or mesh, or the point halfway along a line.

    A zero-area polygon uses the center of its bounds. An empty shape clears the output.
    Each mesh face contributes in proportion to its area. A mesh without faces clears the output.
    """

    KIND = "labdag.center"
    shape = ld.In(ShapeType | MeshType | CubeType | SphereType | Point3DType)
    out = CenterOutput(ld.Any, like="shape", should_show_value=True)

    def update(self, _ports: set[str]):
        self.out = self.shape.find_center() if self.shape is not None else None


class Contains(ld.Node):
    """Reports whether the outer shape covers the entire inner shape, including its boundary."""

    KIND = "labdag.contains"
    outer = ld.In(ShapeType)
    inner = ld.In(ShapeType)
    out = ld.Out(ld.Bool)

    def update(self, _ports: set[str]):
        self.out = is_covering(self.outer, self.inner)


class Intersects(ld.Node):
    """Reports whether two shapes share any point, including an edge or corner."""

    KIND = "labdag.intersects"
    first = ld.In(ShapeType)
    second = ld.In(ShapeType)
    out = ld.Out(ld.Bool)

    def update(self, _ports: set[str]):
        self.out = is_intersecting(self.first, self.second)


class Project(ld.Node):
    """Projects mesh faces onto XY, XZ, or YZ and returns their filled 2D silhouette."""

    KIND = "labdag.project"
    mesh = GeometryInput(MeshType)
    plane = ld.In(ld.Text, "XY", choices=("XY", "XZ", "YZ"), is_required=True)
    out = ld.Out(ShapeType)

    def update(self, _ports: set[str]):
        self.out = self.mesh.project(self.plane) if self.mesh is not None else None


def make_offset(kind: str, name: str, sign: float) -> type[ld.Node]:
    """Returns a node class that moves a shape boundary outward, or inward for a negative sign."""

    class Offset(ld.Node):
        KIND = kind
        shape = ld.In(ShapeType)
        distance = ld.In(ld.Number, 1)
        out = ld.Out(ShapeType, like="shape", should_show_value=True)

        def update(self, _ports: set[str]):
            if self.distance is None:
                self.out = None
                return
            if not isfinite(self.distance) or self.distance < 0:
                raise ValueError("Distance must be a finite, nonnegative number.")
            self.out = offset(self.shape, sign * self.distance)

    Offset.__name__ = name
    direction = "outward" if sign > 0 else "inward"
    Offset.__doc__ = f"Moves the shape boundary {direction} by distance in coordinate units."
    return Offset


Grow = make_offset("labdag.grow", "Grow", 1)
Shrink = make_offset("labdag.shrink", "Shrink", -1)
