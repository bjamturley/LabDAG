"""Nodes that accept geometry or construct it from points and numbers."""

import labdag as ld
from labdag import geometry as geo
from labdag.geometry_editor import BoundsEditor, PointEditor, VertexEditor


class Shape(geo.GeometryNode):
    """Accepts a shape or a list of points on value. A list sets the vertices in order.

    For local vertices, enter x, y or connect a Point in each row. Shape closes the last edge.
    Wire an Image or Video to reference to place the vertices in source pixels.
    """

    geometry_class = geo.Shape
    editor_type = VertexEditor
    value = geo.VertexInput(geo.Shape)
    vertices = ld.Stack(point=geo.GeometryInput(geo.PointType, None))
    out = ld.Out(geo.ShapeType, like="value")
    points = ld.Out(ld.List)

    def construct(self):
        points = tuple(row.point for row in self.vertices if row.point is not None)
        return self.geometry_class(points)

    def send_components(self, value):
        self.points = value.to_list() if value is not None else None


def bounded(shape):
    """Constructs a shape from opposite corners of its bounding box."""

    class Bounded(geo.GeometryNode):
        editor_type = BoundsEditor
        value = geo.GeometryInput(shape.wire_type)
        top_corner = geo.GeometryInput(geo.PointType)
        bottom_corner = geo.GeometryInput(geo.PointType, geo.Point(100, 100))
        out = ld.Out(shape.wire_type, like="value")
        top_corner_out = ld.Out(geo.PointType, beside="top_corner")
        bottom_corner_out = ld.Out(geo.PointType, beside="bottom_corner")

        def construct(self):
            corners = (self.top_corner, self.bottom_corner)
            return shape(corners) if None not in corners else None

        def send_components(self, value):
            self.top_corner_out, self.bottom_corner_out = (
                value.points if value is not None else (None, None)
            )

    Bounded.__name__ = shape.__name__
    Bounded.__doc__ = f"Accepts {shape.__name__} values or constructs one from opposite corners."
    return Bounded


Box = bounded(geo.Box)
Ellipse = bounded(geo.Ellipse)


class Line(Shape):
    """Connects successive vertices as an open line. Supply a Line or a List on value,
    enter or wire Points in row order, or place vertices in the preview.
    """

    geometry_class = geo.Line
    value = geo.VertexInput(geo.Line)
    out = ld.Out(geo.LineType, like="value")


class Point(geo.GeometryNode):
    """Accepts a Point or constructs one from numeric x and y inputs."""

    editor_type = PointEditor
    value = geo.GeometryInput(geo.PointType, None)
    x = ld.In(ld.Number)
    y = ld.In(ld.Number)
    out = ld.Out(geo.PointType, like="value")
    x_out = ld.Out(ld.Number, beside="x")
    y_out = ld.Out(ld.Number, beside="y")

    def construct(self):
        return geo.Point(self.x, self.y) if None not in (self.x, self.y) else None

    def send_components(self, value):
        self.x_out = value.x if value is not None else None
        self.y_out = value.y if value is not None else None
