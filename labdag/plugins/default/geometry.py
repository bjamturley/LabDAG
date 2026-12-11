"""Nodes that accept geometry or construct it from points and numbers."""

from __future__ import annotations

import labdag as ld
from labdag import geometry as geo
from labdag import mesh as spatial
from labdag.geometry_editor import BoundsEditor, GeometryNode, PointEditor, VertexEditor
from labdag.mesh_preview import MeshObject


class Shape(GeometryNode):
    """Accepts a shape or a list of points on value. A list sets the vertices in order.

    For local vertices, enter x, y or connect a Point in each row. Shape closes the last edge.
    Wire an Image or Video to reference to place the vertices in source pixels.
    """

    KIND = "labdag.shape"
    shape_class = geo.Shape
    editor_type = VertexEditor
    value = geo.VertexInput(geo.Shape)
    vertices = ld.Stack(point=geo.GeometryInput(geo.PointType, None))
    out = ld.Out(geo.ShapeType, like="value")
    points = ld.Out(ld.List)

    def construct(self) -> geo.Shape:
        entered = (entry.point for entry in self.vertices)
        return self.shape_class(tuple(point for point in entered if isinstance(point, geo.Point)))

    def send_components(self, value: object):
        self.points = value.to_list() if isinstance(value, geo.Point | geo.Shape) else None


def make_bounded_shape(kind: str, shape_class: type[geo.Shape]) -> type[GeometryNode]:
    """Returns a node class that accepts the shape or constructs it from opposite corners of its bounding box."""

    class Bounded(GeometryNode):
        KIND = kind
        editor_type = BoundsEditor
        value = geo.GeometryInput(shape_class.wire_type)
        top_corner = geo.GeometryInput(geo.PointType)
        bottom_corner = geo.GeometryInput(geo.PointType, geo.Point(100, 100))
        out = ld.Out(shape_class.wire_type, like="value")
        top_corner_out = ld.Out(geo.PointType, beside="top_corner")
        bottom_corner_out = ld.Out(geo.PointType, beside="bottom_corner")

        def construct(self) -> geo.Shape | None:
            if self.top_corner is None or self.bottom_corner is None:
                return None
            return shape_class((self.top_corner, self.bottom_corner))

        def send_components(self, value: object):
            self.top_corner_out, self.bottom_corner_out = value.points if isinstance(value, geo.Shape) else (None, None)

    Bounded.__name__ = shape_class.__name__
    Bounded.__doc__ = f"Accepts {shape_class.__name__} values or constructs one from opposite corners."
    return Bounded


Box = make_bounded_shape("labdag.box", geo.Box)
Ellipse = make_bounded_shape("labdag.ellipse", geo.Ellipse)


class Line(Shape):
    """Connects successive vertices as an open line. Supply a Line or a List on value,
    enter or wire Points in row order, or place vertices in the preview.
    """

    KIND = "labdag.line"
    shape_class = geo.Line
    value = geo.VertexInput(geo.Line)
    out = ld.Out(geo.LineType, like="value")


class Point(GeometryNode):
    """Accepts a Point or constructs one from numeric x and y inputs."""

    KIND = "labdag.point"
    editor_type = PointEditor
    value = geo.GeometryInput(geo.PointType, None)
    x = ld.In(ld.Number)
    y = ld.In(ld.Number)
    out = ld.Out(geo.PointType, like="value")
    x_out = ld.Out(ld.Number, beside="x")
    y_out = ld.Out(ld.Number, beside="y")

    def construct(self) -> geo.Point | None:
        if self.x is None or self.y is None:
            return None
        return geo.Point(self.x, self.y)

    def send_components(self, value: object):
        self.x_out = value.x if isinstance(value, geo.Point) else None
        self.y_out = value.y if isinstance(value, geo.Point) else None


class Point3D(geo.GeometryObject):
    """Constructs a Cartesian point from x, y, and z, or reads the axes from a 3D point."""

    KIND = "labdag.point3d"
    value = geo.GeometryInput(spatial.Point3DType, None)
    x = ld.In(ld.Number)
    y = ld.In(ld.Number)
    z = ld.In(ld.Number)
    out = ld.Out(spatial.Point3DType, like="value")
    x_out = ld.Out(ld.Number, beside="x")
    y_out = ld.Out(ld.Number, beside="y")
    z_out = ld.Out(ld.Number, beside="z")

    def construct(self) -> spatial.Point3D | None:
        if self.x is None or self.y is None or self.z is None:
            return None
        return spatial.Point3D(self.x, self.y, self.z)

    def send_components(self, value: object):
        self.x_out, self.y_out, self.z_out = value.xyz if isinstance(value, spatial.Point3D) else (None, None, None)


class Cube(MeshObject):
    """Constructs an axis-aligned cube from its center and positive side length."""

    KIND = "labdag.cube"
    value = geo.GeometryInput(spatial.CubeType)
    center = geo.GeometryInput(spatial.Point3DType)
    side = ld.In(ld.Number, 1)
    out = ld.Out(spatial.CubeType, like="value")
    center_out = ld.Out(spatial.Point3DType, beside="center")
    side_out = ld.Out(ld.Number, beside="side")

    def construct(self) -> spatial.Cube | None:
        if self.center is None or self.side is None:
            return None
        return spatial.Cube(self.center, self.side)

    def send_components(self, value: object):
        self.center_out = value.find_center() if isinstance(value, spatial.Cube) else None
        self.side_out = value.side if isinstance(value, spatial.Cube) else None


class Sphere(MeshObject):
    """Constructs a sphere from its center and radius. Resolution sets the longitude segments."""

    KIND = "labdag.sphere"
    value = geo.GeometryInput(spatial.SphereType)
    center = geo.GeometryInput(spatial.Point3DType)
    radius = ld.In(ld.Number, 1)
    resolution = ld.In(ld.Number, 24)
    out = ld.Out(spatial.SphereType, like="value")
    center_out = ld.Out(spatial.Point3DType, beside="center")
    radius_out = ld.Out(ld.Number, beside="radius")
    resolution_out = ld.Out(ld.Number, beside="resolution")

    def construct(self) -> spatial.Sphere | None:
        if self.center is None or self.radius is None or self.resolution is None:
            return None
        return spatial.Sphere(self.center, self.radius, self.resolution)

    def send_components(self, value: object):
        self.center_out = value.find_center() if isinstance(value, spatial.Sphere) else None
        self.radius_out = value.radius if isinstance(value, spatial.Sphere) else None
        self.resolution_out = value.resolution if isinstance(value, spatial.Sphere) else None


class Mesh(MeshObject):
    """Enter XYZ vertices and zero-based triangle faces as JSON rows, or wire Lists or Arrays.

    Choose a mesh file on value or drop it on the canvas. A Mesh, Cube, or Sphere wire
    overrides the file. The node exposes vertices and faces as Arrays.
    Drag the preview to orbit and scroll to zoom.
    """

    KIND = "labdag.mesh"
    value = geo.GeometryInput(spatial.MeshType, drop_files=spatial.MESH_SUFFIXES)
    vertices = spatial.MeshRowsInput()
    faces = spatial.MeshRowsInput()
    out = ld.Out(spatial.MeshType, like="value")
    vertices_out = ld.Out(ld.Array, beside="vertices")
    faces_out = ld.Out(ld.Array, beside="faces")

    def construct(self) -> spatial.Mesh | None:
        if self.vertices is None or self.faces is None:
            return None
        return spatial.Mesh(self.vertices, self.faces)

    def send_components(self, value: object):
        self.vertices_out = value.vertices if isinstance(value, spatial.Mesh) else None
        self.faces_out = value.faces if isinstance(value, spatial.Mesh) else None
