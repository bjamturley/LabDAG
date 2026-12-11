from __future__ import annotations

import json
from math import sqrt

import pytest
from PyQt6.QtCore import QPoint, QPointF, QSize, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QComboBox, QLineEdit

from labdag import geometry as geo
from labdag.geometry_editor import GeometryNode, VertexEditor
from labdag.graph import Graph
from labdag.media.images import Image
from labdag.media.video import ImageBuffer
from labdag.plugins.default import geometry
from labdag.plugins.default.functions import Convert
from labdag.plugins.default.functions.geometry import (
    Center,
    Contains,
    Distance,
    Grow,
    Intersects,
    Shrink,
)
from labdag.plugins.default.media import Image as ImageNode
from labdag.plugins.default.media import Video
from labdag.plugins.default.objects import List
from labdag.plugins.default.values import Number
from labdag.plugins.mouselite import MouseLite
from labdag.ui.scene import Scene
from labdag.ui.window import Window
from labdag.widgets import GeometryEditor


def make_shape(kind: type[geo.Shape], *coordinates: tuple[float, float]) -> geo.Shape:
    return kind(tuple(geo.Point(*pair) for pair in coordinates))


@pytest.mark.usefixtures("app")
def test_public_geometry_editor_displays_a_point_before_binding_a_scene():
    graph = Graph()
    point = graph.add(geometry.Point)
    point.x, point.y = 3, 4
    graph.flush()
    editor = GeometryEditor(point)
    assert editor.read_shape() == geo.Shape((geo.Point(3, 4),))
    assert editor.grab().size() == editor.size()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (geo.Shape(()), []),
        (geo.Point(-2, 3), [(-2, 3)]),
        (make_shape(geo.Line, (4, 1), (1, 8)), [(4, 1), (1, 8)]),
        (make_shape(geo.Box, (6, 4), (1, 2)), [(6, 4), (1, 4), (1, 2), (6, 2)]),
        (make_shape(geo.Shape, (1, 1), (3, 4), (2, 6)), [(1, 1), (3, 4), (2, 6)]),
        (make_shape(geo.Ellipse, (0, 2), (4, 2)), [(0, 2), (4, 2)]),
    ],
)
def test_convert_shape_to_ordered_points_and_back(source: geo.Point | geo.Shape, expected: list):
    graph = Graph(failed=pytest.fail)
    as_list, as_shape = graph.add(Convert), graph.add(Convert)
    graph.connect(as_list, "out", as_shape, "value")
    as_list.to, as_shape.to = "List", "Shape"
    as_list.value = source
    graph.play()
    graph.flush()
    assert as_list.sent["out"] == [geo.Point(x, y) for x, y in expected]
    assert as_shape.sent["out"] == make_shape(geo.Shape, *expected)


def test_convert_lists_preserve_ellipse_boundaries_and_compound_contours():
    oval = make_shape(geo.Ellipse, (-4, -2), (4, 2))
    points = oval.to_list()
    assert len(points) == 4 * geo.ARC_SEGMENTS
    assert points[0] != points[-1]
    for point in points:
        assert isinstance(point, geo.Point)
        assert (point.x / 4) ** 2 + (point.y / 2) ** 2 == pytest.approx(1)
    assert geo.Shape.from_list(points).geometry.equals(oval.geometry)

    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    hole = [(2, 2), (8, 2), (8, 8), (2, 8)]
    island = [(12, 0), (15, 0), (12, 3)]
    compound = geo.Shape.from_list([square, hole, island])
    contours = compound.to_list()
    assert contours == [[geo.Point(x, y) for x, y in ring] for ring in (square, hole, island)]
    restored = geo.Shape.from_list(contours)
    assert restored == compound
    assert geo.is_covering(restored, geo.Point(1, 1))
    assert not geo.is_covering(restored, geo.Point(5, 5))
    assert not geo.is_covering(restored, geo.Point(11, 1))
    assert geo.is_covering(restored, geo.Point(13, 1))


def test_convert_reports_bad_point_lists_and_recovers():
    errors = []
    graph = Graph(failed=errors.append)
    convert = graph.add(Convert)
    convert.to = "Shape"
    graph.play()
    for invalid in ([(1, 2), (3,)], [(0, float("inf"))], [True, "point"]):
        convert.value = invalid
        graph.flush()
        assert errors.pop().startswith("Convert:")
        assert convert.to == "Shape"
        assert not convert.sent
    convert.value = [geo.Point(1, 2), [4, 5], [0.5, -2], (3, 0)]
    graph.flush()
    assert convert.sent["out"] == make_shape(geo.Shape, (1, 2), (4, 5), (0.5, -2), (3, 0))
    assert not errors


@pytest.mark.usefixtures("app")
def test_convert_point_list_in_the_editor_and_reopen():
    plugins = {"geometry": [geometry.Box], "functions": [Convert, Center], "objects": [List]}
    scene = Scene(plugins)
    for cls in (geometry.Box, Convert, Convert, Center, List):
        scene.add(cls, QPointF())
    box, to_list, to_shape, center, collection = scene.graph.nodes
    scene.graph.connect(collection, "out", to_shape, "value")
    scene.graph.connect(box, "out", to_list, "value")
    scene.graph.connect(to_shape, "out", center, "shape")
    for node, target in ((to_list, "List"), (to_shape, "Shape")):
        scene.refresh()
        selector = scene.node_items[node].fields[node, "to"][0]
        assert isinstance(selector, QComboBox)
        assert selector.findText(target) >= 0
        selector.textActivated.emit(target)
    scene.graph.flush()
    scene.graph.connect(to_list, "out", to_shape, "value")
    saved_graph = json.loads(json.dumps(scene.dump()))
    restored = Scene.load(plugins, saved_graph)
    restored.graph.play()
    restored.graph.flush()
    restored.refresh()
    _, to_list, to_shape, center, _ = restored.graph.nodes
    assert isinstance(to_list, Convert)
    assert isinstance(to_shape, Convert)
    field = restored.node_items[to_list].fields[to_list, "out"][0]
    assert isinstance(field, QLineEdit)
    assert field.text() == "[(0, 0), (100, 0), (100, 100), (0, 100)]"
    assert to_list.to == "List"
    assert to_shape.to == "Shape"
    assert center.sent["out"] == geo.Point(50, 50)
    restored.graph.pause()
    restored.deleteLater()
    scene.deleteLater()


def test_shape_graph_connections_and_round_trip():
    graph = Graph(failed=pytest.fail)
    classes = [Number, geometry.Shape, geometry.Point, Center, Distance, Contains]
    x, polygon, point = graph.add(Number), graph.add(geometry.Shape), graph.add(geometry.Point)
    center, distance, contains = graph.add(Center), graph.add(Distance), graph.add(Contains)
    x.value = 12
    graph.push(polygon, "vertices")
    graph.push(polygon, "vertices")
    polygon.vertices[0].point = geo.Point(0, 0)
    polygon.vertices[2].point = geo.Point(0, 9)
    graph.connect(x, "out", point, "x")
    graph.connect(point, "out", polygon, "vertices.1.point")
    graph.connect(polygon, "out", center, "shape")
    graph.connect(point, "out", distance, "first")
    graph.connect(center, "out", distance, "second")
    graph.connect(polygon, "out", contains, "outer")
    graph.connect(center, "out", contains, "inner")
    graph.play()
    graph.flush()
    assert center.sent["out"] == geo.Point(4, 3)
    assert distance.sent["out"] == pytest.approx(73**0.5)
    assert contains.sent["out"]

    saved_graph = json.loads(json.dumps(graph.dump()))
    loaded = Graph(failed=pytest.fail)
    nodes = loaded.load(saved_graph, classes)
    loaded.play()
    loaded.flush()
    assert [node.sent for node in nodes] == [node.sent for node in graph.nodes]
    for key in polygon.stacks["vertices"].copy():
        graph.pop(polygon, "vertices", key)
    graph.flush()
    assert center.sent["out"] is None
    assert distance.sent["out"] is None
    assert contains.sent["out"] is False


@pytest.mark.usefixtures("app")
def test_shape_accepts_point_lists_on_its_value_wire():
    errors = []
    graph = Graph(failed=errors.append)
    source, polygon = graph.add(List), graph.add(geometry.Shape)
    polygon.vertices[0].point = geo.Point(9, 7)
    graph.connect(source, "out", polygon, "value")
    preview = polygon.make_figure()
    graph.play()
    graph.flush()
    assert polygon.sent == {"out": geo.Shape(()), "points": []}

    vertices = [geo.Point(0, 0), [12, 0], (0, 9)]
    graph.send(source, "value", vertices)
    graph.flush()
    triangle = make_shape(geo.Shape, (0, 0), (12, 0), (0, 9))
    assert polygon.sent == {"out": triangle, "points": list(triangle.points)}
    assert preview.read_shape() is polygon.sent["out"]

    graph.send(source, "value", [geo.Point(1, 2), "invalid"])
    graph.flush()
    assert errors.pop().startswith("Shape.value:")
    assert preview.read_shape() == polygon.sent["out"] == triangle

    hole = [geo.Point(1, 1), geo.Point(2, 1), geo.Point(1, 2)]
    graph.send(source, "value", [vertices, hole])
    graph.flush()
    assert polygon.sent["out"] == geo.Shape(triangle.points, (tuple(hole),))
    assert polygon.sent["points"] == [list(triangle.points), hole]
    assert not errors

    graph.disconnect(source, "out", polygon, "value")
    graph.flush()
    assert polygon.sent["out"] == preview.read_shape() == geo.Shape((geo.Point(9, 7),))


@pytest.mark.parametrize(
    ("kind", "port", "local", "output", "expected"),
    [
        (geometry.Shape, "vertices.0.point", geo.Point(1, 3), "points", [geo.Point(1, 3)]),
        (geometry.Box, "top_corner", geo.Point(-4, 3), "top_corner_out", geo.Point(-4, 3)),
        (geometry.Ellipse, "bottom_corner", geo.Point(3, 8), "bottom_corner_out", geo.Point(3, 8)),
        (geometry.Line, "vertices.0.point", geo.Point(2, -5), "points", [geo.Point(2, -5)]),
        (geometry.Point, "x", -3.5, "x_out", -3.5),
    ],
)
def test_geometry_components_follow_the_value_wire_and_reload(
    kind: type[GeometryNode], port: str, local: float | geo.Point, output: str, expected: float | list | geo.Point
):
    graph = Graph(failed=pytest.fail)
    source, target = graph.add(kind), graph.add(kind)
    graph.send(target, port, local)
    graph.play()
    graph.flush()
    constructed = target.sent["out"]
    assert constructed != source.sent["out"]
    assert target.sent[output] == expected
    graph.connect(source, "out", target, "value")
    graph.flush()
    assert target.sent["out"] is source.sent["out"]
    assert target.sent[output] == source.sent[output] != expected

    loaded = Graph(failed=pytest.fail)
    source, target = loaded.load(json.loads(json.dumps(graph.dump())), [kind])
    loaded.play()
    loaded.flush()
    assert target.sent["out"] is source.sent["out"]
    loaded.disconnect(source, "out", target, "value")
    loaded.flush()
    assert target.sent["out"] == constructed
    assert target.sent[output] == expected


def test_point_wires_numeric_axes_and_propagates_empty_values():
    graph = Graph(failed=pytest.fail)
    x, y = graph.add(Number), graph.add(Number)
    source, target = graph.add(geometry.Point), graph.add(geometry.Point)
    graph.connect(x, "out", source, "x")
    graph.connect(y, "out", source, "y")
    graph.connect(source, "out", target, "value")
    target.x, target.y = 20, 30
    x.value, y.value = -2.5, 6.75
    graph.play()
    graph.flush()
    assert target.sent["out"] == geo.Point(-2.5, 6.75)
    y.value = None
    graph.flush()
    assert target.sent["out"] is None
    graph.disconnect(source, "out", target, "value")
    graph.flush()
    assert target.sent["out"] == geo.Point(20, 30)


@pytest.mark.usefixtures("app")
def test_mouse_center_updates_visible_point_axes_and_their_wires():
    plugins = {"mouselite": [MouseLite], "geometry": [geometry.Point], "values": [Number]}
    scene = Scene(plugins)
    for cls in (MouseLite, geometry.Point, Number, Number):
        scene.add(cls, QPointF())
    graph = scene.graph
    mouse, point, x, y = graph.nodes
    assert isinstance(mouse, MouseLite)
    assert isinstance(point, geometry.Point)
    point.x, point.y = 10, 20
    graph.connect(mouse, "mice.0.center", point, "value")
    graph.connect(point, "x_out", x, "value")
    graph.connect(point, "y_out", y, "value")
    scene.sync_canvas()
    graph.play()
    graph.flush()

    for center in (geo.Point(572.526, 347.41), None, geo.Point(-4.5, 0)):
        mouse.mice[0].center = center
        graph.flush()
        scene.refresh()
        fields = scene.node_items[point].fields
        for axis, sink in (("x", x), ("y", y)):
            expected = getattr(center, axis) if center is not None else None
            assert sink.sent["out"] == expected
            assert (point, axis) not in fields
            field = fields[point, f"{axis}_out"][0]
            assert isinstance(field, QLineEdit)
            assert field.text() == (f"{expected:g}" if center is not None else "")

    graph.disconnect(mouse, "mice.0.center", point, "value")
    graph.flush()
    scene.sync_canvas()
    assert (x.sent["out"], y.sent["out"]) == (10, 20)
    for axis in ("x", "y"):
        item = scene.node_items[point]
        assert item.fields[point, axis][0].isEnabled()
        assert item.anchors[point, axis] is item.anchors[point, f"{axis}_out"]
    graph.pause()
    scene.deleteLater()


@pytest.mark.usefixtures("app")
def test_shape_preview_follows_a_wired_ellipse():
    scene = Scene({"geometry": [geometry.Shape, geometry.Ellipse, geometry.Box]})
    for cls in (geometry.Shape, geometry.Ellipse, geometry.Box):
        scene.add(cls, QPointF())
    polygon, ellipse, box = scene.graph.nodes
    assert isinstance(polygon, geometry.Shape)
    polygon.vertices[0].point = geo.Point(3, 4)
    scene.graph.send(ellipse, "top_corner", geo.Point(-50, -60))
    scene.graph.connect(ellipse, "out", polygon, "value")
    with pytest.raises(ValueError, match="input mismatch"):
        scene.graph.connect(ellipse, "out", box, "value")
    scene.graph.play()
    scene.graph.flush()
    scene.sync_canvas()
    item = scene.node_items[polygon]
    figure = item.figure
    assert isinstance(figure, VertexEditor)
    oval = ellipse.sent["out"]
    assert isinstance(oval, geo.Ellipse)
    assert (polygon, "vertices.0.point") not in item.ports
    assert polygon.sent["out"] is oval
    assert polygon.sent["points"] == oval.to_list()
    assert figure.read_shape() is oval
    _, transform, target, _ = figure.lay_out_canvas()
    assert transform.inverted()[0].mapRect(target).left() == pytest.approx(-50)
    QTest.mouseClick(figure, Qt.MouseButton.LeftButton, pos=target.center().toPoint())
    assert polygon.stacks["vertices"] == [0]
    scene.graph.disconnect(ellipse, "out", polygon, "value")
    scene.graph.flush()
    scene.sync_canvas()
    item = scene.node_items[polygon]
    figure = item.figure
    assert isinstance(figure, VertexEditor)
    assert (polygon, "vertices.0.point") in item.ports
    assert figure.read_shape() == geo.Shape((geo.Point(3, 4),))
    scene.graph.pause()
    scene.deleteLater()


def test_primitive_bounds_and_containment():
    graph = Graph(failed=pytest.fail)
    box, ellipse, line = graph.add(geometry.Box), graph.add(geometry.Ellipse), graph.add(geometry.Line)
    for node in (box, ellipse):
        graph.send(node, "top_corner", geo.Point(8, 4))
        graph.send(node, "bottom_corner", geo.Point(-8, -4))
    graph.push(line, "vertices")
    line.vertices[0].point, line.vertices[1].point = geo.Point(-8, 0), geo.Point(8, 0)
    graph.play()
    graph.flush()
    box, oval, line = box.sent["out"], ellipse.sent["out"], line.sent["out"]
    assert isinstance(box, geo.Box)
    assert isinstance(oval, geo.Ellipse)
    assert isinstance(line, geo.Line)
    assert all(primitive.find_center() == geo.Point(0, 0) for primitive in (box, oval, line))
    assert geo.is_covering(box, oval)
    assert geo.is_covering(oval, oval)
    assert geo.is_covering(oval, line)
    assert geo.is_covering(line, line)
    assert geo.is_covering(line, geo.Point(8, 0))
    assert not geo.is_covering(oval, box)
    assert not geo.is_covering(line, geo.Point(0, 1))
    assert not geo.is_covering(geo.Point(0, 0), line)
    assert geo.is_covering(geo.Point(0, 0), geo.Point(0, 0))
    thin = make_shape(geo.Ellipse, (0, 3), (2, 3))
    assert geo.is_covering(thin, geo.Point(1, 3))
    assert not geo.is_covering(thin, geo.Point(1, 4))


def test_concave_shape_checks_edges_and_interior():
    outer = make_shape(geo.Shape, (0, 0), (6, 0), (6, 6), (4, 6), (4, 2), (2, 2), (2, 6), (0, 6))
    assert geo.is_covering(outer, outer)
    assert geo.is_covering(outer, make_shape(geo.Line, (1, 2), (5, 2)))
    assert not geo.is_covering(outer, make_shape(geo.Line, (1, 4), (5, 4)))
    assert not geo.is_covering(outer, make_shape(geo.Box, (1, 1), (5, 5)))
    assert not geo.is_covering(outer, make_shape(geo.Ellipse, (1, 1), (5, 5)))
    assert geo.is_covering(outer, make_shape(geo.Ellipse, (0, 0), (2, 2)))
    assert geo.is_covering(outer, geo.Point(0, 3))
    assert not geo.is_covering(outer, geo.Point(3, 3))


def test_center_uses_the_same_fill_as_the_preview():
    bow = make_shape(geo.Shape, (0, 0), (4, 4), (0, 4), (2, 0))
    # The two triangles meet at (4/3, 4/3). Their areas have a 4:1 ratio.
    center = bow.find_center()
    assert center is not None
    assert (center.x, center.y) == pytest.approx((74 / 45, 116 / 45))
    ring = make_shape(
        geo.Shape,
        (0, 0),
        (8, 0),
        (8, 8),
        (0, 8),
        (0, 0),
        (1, 1),
        (3, 1),
        (3, 3),
        (1, 3),
        (1, 1),
        (0, 0),
    )
    assert ring.find_center() == geo.Point(248 / 60, 248 / 60)
    assert not geo.is_covering(ring, make_shape(geo.Box, (0, 0), (4, 4)))
    assert not geo.is_covering(ring, make_shape(geo.Ellipse, (0, 0), (6, 6)))


def test_ellipses_touch_away_from_axis():
    outer = make_shape(geo.Ellipse, (-2, -2), (2, 2))
    for delta, is_covered in ((0, True), (0.00001, False)):
        offset = 0.5**0.5 + delta
        inner = make_shape(geo.Ellipse, (offset - 1, offset - 1), (offset + 1, offset + 1))
        assert geo.is_covering(outer, inner) == is_covered


@pytest.mark.parametrize(
    ("first", "second", "should_intersect"),
    [
        (make_shape(geo.Line, (0, 0), (2, 2)), make_shape(geo.Line, (0, 2), (2, 0)), True),
        (make_shape(geo.Line, (0, 0), (2, 0)), make_shape(geo.Line, (1, 0), (3, 0)), True),
        (make_shape(geo.Box, (0, 0), (2, 2)), make_shape(geo.Box, (2, 2), (3, 3)), True),
        (make_shape(geo.Box, (0, 0), (2, 2)), geo.Point(1, 1), True),
        (geo.Point(0, 0), geo.Point(1, 1), False),
        (make_shape(geo.Ellipse, (-2, -1), (2, 1)), make_shape(geo.Line, (-5, 1), (5, 1)), True),
        (make_shape(geo.Ellipse, (-2, -1), (2, 1)), make_shape(geo.Line, (-5, 1.01), (5, 1.01)), False),
        (make_shape(geo.Ellipse, (1, 3), (4, 3)), geo.Point(2, 3), True),
        (geo.Shape(()), make_shape(geo.Ellipse, (0, 0), (2, 2)), False),
    ],
)
def test_intersects_in_both_orders(
    *, first: geo.Point | geo.Shape, second: geo.Box | geo.Ellipse | geo.Line | geo.Point, should_intersect: bool
):
    assert geo.is_intersecting(first, second) == should_intersect
    assert geo.is_intersecting(second, first) == should_intersect


def test_ellipse_intersection_includes_tangency_between_axes():
    first = make_shape(geo.Ellipse, (-3, -2), (3, 2))
    # The two ellipses meet where their outward normals point along (1, 1) and (-1, -1).
    x = 9 / sqrt(13) + 1 / sqrt(17)
    y = 4 / sqrt(13) + 16 / sqrt(17)
    for gap, expected in ((0, True), (0.001, False), (-0.001, True)):
        second = make_shape(geo.Ellipse, (x - 1 + gap, y - 4), (x + 1 + gap, y + 4))
        assert geo.is_intersecting(first, second) == geo.is_intersecting(second, first) == expected


def test_line_meets_its_computed_midpoint():
    line = make_shape(geo.Line, (0.2, 0.3), (3.7, 0.4))
    assert geo.is_covering(line, line.find_center())
    assert geo.is_intersecting(line, line.find_center())


@pytest.mark.usefixtures("app")
def test_line_list_updates_follow_the_open_path():
    errors = []
    graph = Graph(failed=errors.append)
    source, line, relay = graph.add(List), graph.add(geometry.Line), graph.add(geometry.Shape)
    line.vertices[0].point = geo.Point(-1, -2)
    graph.connect(source, "out", line, "value")
    graph.connect(line, "out", relay, "value")
    graph.play()
    graph.flush()
    empty = line.sent["out"]
    assert isinstance(empty, geo.Line)
    assert empty.geometry.is_empty
    assert empty.find_center() is None
    for pairs in ([[1, 2]], [[1, 2], [1, 2]]):
        graph.send(source, "value", pairs)
        graph.flush()
        repeated = line.sent["out"]
        assert isinstance(repeated, geo.Line)
        assert repeated.find_center() == geo.Point(1, 2)
    graph.send(source, "value", [geo.Point(0, 0), [9, 0], (9, 3), [9, 7]])
    graph.flush()
    path = line.sent["out"]
    assert isinstance(path, geo.Line)
    assert path == make_shape(geo.Line, (0, 0), (9, 0), (9, 3), (9, 7))
    reference = Image(12, 12, Image.Format.Format_RGB32)
    reference.fill(Qt.GlobalColor.black)
    relay.reference = reference
    graph.flush()
    preview = relay.make_figure()
    preview.resize(240, 300)
    assert preview.read_shape() is path
    _, transform, _, _ = preview.lay_out_canvas()
    rendered = preview.grab().toImage()
    assert rendered.pixelColor(transform.map(QPointF(9, 5)).toPoint()) != Qt.GlobalColor.black
    assert rendered.pixelColor(transform.map(QPointF(6, 2)).toPoint()) == Qt.GlobalColor.black
    assert line.sent["points"] == relay.sent["points"] == list(path.points)
    assert path.find_center() == geo.Point(8, 0)
    assert path.build_path().currentPosition() == QPointF(9, 7)
    assert geo.is_covering(path, geo.Point(9, 5))
    assert not geo.is_covering(path, geo.Point(6, 2))
    assert not geo.is_intersecting(path, geo.Point(4.5, 3.5))
    graph.send(source, "value", [path.to_list(), path.to_list()])
    graph.flush()
    assert errors.pop().startswith("Line.value:")
    assert line.sent["out"] is path
    graph.send(source, "value", [])
    graph.flush()
    assert line.sent == {"out": geo.Line(()), "points": []}
    graph.disconnect(source, "out", line, "value")
    graph.flush()
    assert line.sent["out"] == make_shape(geo.Line, (-1, -2))
    assert not errors


def test_offsets_preserve_holes_and_disconnected_parts():
    neck = make_shape(
        geo.Shape,
        (0, 0),
        (4, 0),
        (4, 1.5),
        (8, 1.5),
        (8, 0),
        (12, 0),
        (12, 4),
        (8, 4),
        (8, 2.5),
        (4, 2.5),
        (4, 4),
        (0, 4),
    )
    parts = geo.offset(neck, -1)
    assert isinstance(parts, geo.Shape)
    center = parts.find_center()
    assert center is not None
    assert len(parts.other_rings) == 1
    assert (center.x, center.y) == pytest.approx((6, 2))
    assert geo.is_covering(parts, geo.Point(2, 2))
    assert geo.is_covering(parts, geo.Point(10, 2))
    assert not geo.is_intersecting(parts, make_shape(geo.Line, (6, 0), (6, 4)))
    assert geo.offset(parts, -10) == geo.Shape(())

    ring = make_shape(
        geo.Shape,
        (0, 0),
        (10, 0),
        (10, 10),
        (0, 10),
        (0, 0),
        (3, 3),
        (3, 7),
        (7, 7),
        (7, 3),
        (3, 3),
        (0, 0),
    )
    grown = geo.offset(ring, 1)
    assert isinstance(grown, geo.Shape)
    assert len(grown.other_rings) == 1
    assert geo.is_intersecting(grown, geo.Point(4, 5))
    assert not geo.is_intersecting(grown, geo.Point(5, 5))
    assert geo.is_covering(geo.offset(grown, 1.1), geo.Point(5, 5))


def test_offsets_measure_perpendicular_distance():
    line = make_shape(geo.Line, (0, 0), (10, 0))
    band = geo.offset(line, 2)
    assert geo.is_covering(band, geo.Point(5, 2))
    assert geo.is_covering(band, geo.Point(-2, 0))
    assert not geo.is_covering(band, geo.Point(-2, 1))
    assert geo.offset(line, -1) == geo.Shape(())
    assert geo.offset(line, 0) is line
    oval = make_shape(geo.Ellipse, (-10, -2), (10, 2))
    band = geo.offset(oval, 1)
    for distance, is_covered in ((0.99, True), (1.01, False)):
        point = geo.Point(10 / sqrt(2) + distance / sqrt(26), 2 / sqrt(2) + 5 * distance / sqrt(26))
        assert geo.is_covering(band, point) == is_covered


def test_offset_nodes_propagate_changes_and_reload():
    errors = []
    graph = Graph(failed=errors.append)
    classes = [geometry.Point, Grow, Shrink, Intersects]
    point, grow, shrink, hit = graph.add(geometry.Point), graph.add(Grow), graph.add(Shrink), graph.add(Intersects)
    graph.connect(point, "out", grow, "shape")
    graph.connect(grow, "out", shrink, "shape")
    graph.connect(shrink, "out", hit, "first")
    graph.connect(point, "out", hit, "second")
    graph.send(grow, "distance", 5)
    graph.send(shrink, "distance", 2)
    graph.play()
    graph.flush()
    assert shrink.sent["out"] == make_shape(geo.Ellipse, (-3, -3), (3, 3))
    assert hit.sent["out"]
    saved_graph = json.loads(json.dumps(graph.dump()))
    loaded = Graph(failed=pytest.fail)
    nodes = loaded.load(saved_graph, classes)
    loaded.play()
    loaded.flush()
    assert [node.sent for node in nodes] == [node.sent for node in graph.nodes]
    graph.send(shrink, "distance", 6)
    graph.flush()
    assert shrink.sent["out"] == geo.Shape(())
    assert not hit.sent["out"]
    for invalid in (-1, float("inf"), float("nan")):
        graph.send(grow, "distance", invalid)
        graph.flush()
        assert any("finite, nonnegative" in message for message in errors)
    graph.send(grow, "distance", 8)
    graph.flush()
    assert hit.sent["out"]
    graph.disconnect(point, "out", grow, "shape")
    graph.flush()
    assert grow.sent["out"] is None
    assert shrink.sent["out"] is None
    assert not hit.sent["out"]


def test_large_vertex_stack_keeps_rows_and_preview_at_full_size(app: QApplication):
    scene = Scene({"geometry": [geometry.Shape]})
    node = scene.graph.add(geometry.Shape, {"vertices": list(range(40))})
    scene.place(node, QPointF())
    item = scene.node_items[node]
    figure = item.figure
    assert isinstance(figure, VertexEditor)
    top = figure.y()
    for key in node.stacks["vertices"]:
        field = item.fields[node, f"vertices.{key}.point"][0]
        assert field.height() >= field.sizeHint().height()
    scene.push(node, "vertices")
    app.processEvents()
    replaced = scene.node_items[node].figure
    assert isinstance(replaced, VertexEditor)
    assert replaced.y() == top


@pytest.mark.parametrize("kind", [geometry.Point, geometry.Box, geometry.Ellipse])
@pytest.mark.usefixtures("app")
def test_primitive_editor_places_and_drags_over_an_image(kind: type[GeometryNode]):
    scene = Scene({"geometry": [kind, geometry.Point], "objects": [ImageNode], "values": [Number]})
    for cls in (kind, ImageNode, Number if kind is geometry.Point else geometry.Point, kind):
        scene.add(cls, QPointF())
    graph = scene.graph
    node, image, source, supplied = graph.nodes
    assert isinstance(node, kind)
    assert isinstance(image, ImageNode)
    graph.connect(image, "out", node, "reference")
    frame = Image(160, 100, Image.Format.Format_RGB32)
    frame.fill(Qt.GlobalColor.darkBlue)
    image.value = frame
    graph.play()
    graph.flush()
    graph.pause()
    figure = scene.node_items[node].figure
    assert isinstance(figure, GeometryEditor)
    figure.setFixedSize(500, 320)
    _, transform, _, reference = figure.lay_out_canvas()
    assert reference == frame

    def position(x: int, y: int) -> QPoint:
        return transform.map(QPointF(x, y)).toPoint()

    def drag(start: tuple, end: tuple):
        QTest.mousePress(figure, Qt.MouseButton.LeftButton, pos=position(*start))
        QTest.mouseMove(figure, position(*end))
        QTest.mouseRelease(figure, Qt.MouseButton.LeftButton, pos=position(*end))
        graph.flush()

    drag((30, 20), (95, 80))
    item = scene.node_items[node]
    for name in node.inputs.keys() - {"reference"}:
        assert item.anchors[node, name].y() < item.anchors[node, "reference"].y()
    if kind is geometry.Point:
        assert node.construct() == geo.Point(95, 80)
        drag((95, 80), (40, 55))
        assert node.construct() == geo.Point(40, 55)
        assert isinstance(source, Number)
        source.value = 15
        graph.connect(source, "out", node, "x")
    else:
        corners = node.values["top_corner"], node.values["bottom_corner"]
        assert corners == (geo.Point(30, 20), geo.Point(95, 80))
        drag((30, 20), (10, 45))
        corners = node.values["top_corner"], node.values["bottom_corner"]
        assert corners == (geo.Point(10, 45), geo.Point(95, 80))
        assert isinstance(source, geometry.Point)
        source.x, source.y = 15, 25
        graph.connect(source, "out", node, "top_corner")
    graph.play()
    graph.flush()
    QTest.mouseClick(figure, Qt.MouseButton.LeftButton, pos=position(110, 60))
    graph.flush()
    if kind is geometry.Point:
        assert node.sent["out"] == geo.Point(15, 60)
    else:
        bounds = node.sent["out"]
        assert isinstance(bounds, geo.Shape)
        assert bounds.points == (geo.Point(15, 25), geo.Point(110, 60))

    original = node.construct()
    graph.connect(supplied, "out", node, "value")
    graph.flush()
    scene.sync_canvas()
    figure = scene.node_items[node].figure
    assert isinstance(figure, GeometryEditor)
    assert (node, "reference") in scene.node_items[node].ports
    assert figure.lay_out_canvas()[3] == frame
    QTest.mouseClick(figure, Qt.MouseButton.LeftButton, pos=figure.rect().center())
    graph.flush()
    assert node.construct() == original
    assert node.sent["out"] is supplied.sent["out"]
    graph.disconnect(supplied, "out", node, "value")
    graph.flush()
    assert node.sent["out"] == original
    graph.pause()
    scene.deleteLater()


@pytest.mark.parametrize("kind", [geometry.Shape, geometry.Line])
def test_editor_over_video_uses_source_pixels_while_paused(app: QApplication, kind: type[geometry.Shape]):
    window = Window({"geometry": [kind, geometry.Point], "objects": [Video]})
    window.resize(1050, 720)
    window.show()
    scene = window.scene
    for cls, x in ((kind, 0), (Video, -450), (geometry.Point, 450)):
        scene.add(cls, QPointF(x, 0))
    node, video, source = scene.graph.nodes
    assert isinstance(node, kind)
    assert isinstance(video, Video)
    scene.graph.connect(video, "out", node, "reference")
    scene.sync_canvas()
    frame = Image(640, 240, Image.Format.Format_RGB32)
    frame.fill(Qt.GlobalColor.darkBlue)
    second = Image(frame)
    second.fill(Qt.GlobalColor.darkRed)
    video.value = ImageBuffer((frame,), 30)
    window.play_button.click()
    scene.graph.flush()
    video.value = ImageBuffer((second,), 30)
    scene.graph.flush()
    window.play_button.click()
    window.view.centerOn(170, 230)

    def refresh() -> VertexEditor:
        app.processEvents()
        scene.graph.flush()
        scene.refresh()
        app.processEvents()
        figure = scene.node_items[node].figure
        assert isinstance(figure, VertexEditor)
        return figure

    def position(x: float, y: float) -> QPoint:
        figure = refresh()
        _, transform, _, _ = figure.lay_out_canvas()
        item = scene.node_items[node]
        offset = item.proxy.subWidgetRect(figure).topLeft()
        return window.view.mapFromScene(item.mapToScene(offset + transform.map(QPointF(x, y))))

    surface = window.view.viewport_widget
    left = Qt.MouseButton.LeftButton
    figure = refresh()
    _, _, target, image = figure.lay_out_canvas()
    assert image == second
    assert figure.grab().toImage().pixelColor(target.center().toPoint()) == Qt.GlobalColor.darkRed
    for x, y in ((80, 40), (560, 40), (320, 200)):
        QTest.mouseClick(surface, left, pos=position(x, y))
    figure = refresh()
    assert len(figure.list_vertices()) == 3
    item = scene.node_items[node]
    for key in node.stacks["vertices"]:
        assert item.anchors[node, f"vertices.{key}.point"].y() < item.anchors[node, "reference"].y()
    first = node.vertices[0].point
    assert isinstance(first, geo.Point)
    assert abs(first.x - 80) < 2
    assert abs(first.y - 40) < 2

    QTest.mouseClick(surface, left, pos=position(320, 40))
    refresh()
    assert node.stacks["vertices"] == [0, 3, 1, 2]
    old = position(320, 40)
    new = position(300, 65)
    QTest.mousePress(surface, left, pos=old)
    QTest.mouseMove(surface, new)
    QTest.mouseRelease(surface, left, pos=new)
    refresh()
    moved = node.vertices[1].point
    assert isinstance(moved, geo.Point)
    assert abs(moved.x - 300) < 2
    assert abs(moved.y - 65) < 2
    QTest.mouseClick(surface, Qt.MouseButton.RightButton, pos=position(300, 65))
    refresh()
    assert node.stacks["vertices"] == [0, 1, 2]
    scene.undo()
    refresh()
    assert node.stacks["vertices"] == [0, 3, 1, 2]
    scene.graph.connect(source, "out", node, "vertices.0.point")
    scene.sync_canvas()
    window.play_button.click()
    scene.graph.flush()
    window.play_button.click()
    locked = node.vertices[0].point
    assert isinstance(locked, geo.Point)
    old = position(locked.x, locked.y)
    new = position(80, 80)
    QTest.mousePress(surface, left, pos=old)
    QTest.mouseMove(surface, new)
    QTest.mouseRelease(surface, left, pos=new)
    figure = refresh()
    assert node.vertices[0].point == locked
    points = figure.list_vertices()
    scene.node_items[node].resize(QSize(480, 280))
    assert refresh().list_vertices() == points
    window.close()
