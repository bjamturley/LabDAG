"""Functions on points and shapes."""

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


class Distance(ld.Node):
    """Measures the straight-line distance between two points in their coordinate units."""

    a = GeometryInput(PointType)
    b = GeometryInput(PointType)
    out = ld.Out(ld.Number)

    def update(self, ports):
        self.out = self.a.distance(self.b) if None not in (self.a, self.b) else None


class Center(ld.Node):
    """Finds the area centroid of a polygon or the point halfway along a line.

    A zero-area polygon uses the center of its bounds. An empty shape clears the output.
    """

    shape = ld.In(ShapeType)
    out = ld.Out(PointType)

    def update(self, ports):
        self.out = self.shape.center() if self.shape is not None else None


class Contains(ld.Node):
    """Reports whether the outer shape covers the entire inner shape, including its boundary."""

    outer = ld.In(ShapeType)
    inner = ld.In(ShapeType)
    out = ld.Out(ld.Bool)

    def update(self, ports):
        self.out = contains(self.outer, self.inner)


class Intersects(ld.Node):
    """Reports whether two shapes share any point, including an edge or corner."""

    a = ld.In(ShapeType)
    b = ld.In(ShapeType)
    out = ld.Out(ld.Bool)

    def update(self, ports):
        self.out = intersects(self.a, self.b)


def boundary_offset(name, sign):
    class Offset(ld.Node):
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


Grow = boundary_offset("Grow", 1)
Shrink = boundary_offset("Shrink", -1)
