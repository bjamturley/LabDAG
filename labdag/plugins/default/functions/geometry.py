"""Functions on points and shapes."""

from dataclasses import replace
from math import isfinite

import labdag as ld
from labdag.geometry import (
    GeometryInput,
    PointType,
    ShapeType,
    contains,
    intersects,
    offset,
)
from labdag.mesh import CubeType, MeshType, Point3DType, SphereType

POINT = replace(
    PointType | Point3DType,
    encode=lambda p: p.wire_type.encode(p),
    decode=lambda data: (Point3DType if "z" in data else PointType).decode(data),
)


class Distance(ld.Node):
    """Measures the straight-line distance between two points in their coordinate units."""

    KIND = "labdag.distance"
    a = GeometryInput(POINT)
    b = GeometryInput(POINT)
    out = ld.Out(ld.Number)

    def update(self, ports):
        if self.a is None or self.b is None:
            self.out = None
        elif self.a.wire_type != self.b.wire_type:
            raise ValueError("Distance requires two points of the same dimension.")
        else:
            self.out = self.a.distance(self.b)


class CenterOutput(ld.Out):
    def carried_type(self, source, value):
        if source == ld.Any:
            return ld.Any
        return Point3DType if source == Point3DType or MeshType.accepts(source) else PointType


class Center(ld.Node):
    """Finds the area centroid of a polygon or mesh, or the point halfway along a line.

    A zero-area polygon uses the center of its bounds. An empty shape clears the output.
    Each mesh face contributes in proportion to its area. A mesh without faces clears the output.
    """

    KIND = "labdag.center"
    shape = ld.In(ShapeType | MeshType | CubeType | SphereType | Point3DType)
    out = CenterOutput(ld.Any, like="shape", show_value=True)

    def update(self, ports):
        self.out = self.shape.center() if self.shape is not None else None


class Contains(ld.Node):
    """Reports whether the outer shape covers the entire inner shape, including its boundary."""

    KIND = "labdag.contains"
    outer = ld.In(ShapeType)
    inner = ld.In(ShapeType)
    out = ld.Out(ld.Bool)

    def update(self, ports):
        self.out = contains(self.outer, self.inner)


class Intersects(ld.Node):
    """Reports whether two shapes share any point, including an edge or corner."""

    KIND = "labdag.intersects"
    a = ld.In(ShapeType)
    b = ld.In(ShapeType)
    out = ld.Out(ld.Bool)

    def update(self, ports):
        self.out = intersects(self.a, self.b)


class Project(ld.Node):
    """Projects mesh faces onto XY, XZ, or YZ and returns their filled 2D silhouette."""

    KIND = "labdag.project"
    mesh = GeometryInput(MeshType)
    plane = ld.In(ld.Text, "XY", choices=("XY", "XZ", "YZ"))
    out = ld.Out(ShapeType)

    def update(self, ports):
        self.out = self.mesh.project(self.plane) if self.mesh is not None else None


def boundary_offset(kind_id, name, sign):
    class Offset(ld.Node):
        KIND = kind_id
        shape = ld.In(ShapeType)
        distance = ld.In(ld.Number, 1)
        out = ld.Out(ShapeType, like="shape", show_value=True)

        def update(self, ports):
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


Grow = boundary_offset("labdag.grow", "Grow", 1)
Shrink = boundary_offset("labdag.shrink", "Shrink", -1)
