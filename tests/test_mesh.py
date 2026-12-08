from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest
import trimesh
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QToolButton, QWidget

import labdag as ld
from labdag import geometry as planar
from labdag import mesh as spatial
from labdag.graph import Graph
from labdag.media.images import Image
from labdag.plugins.default import geometry as nodes
from labdag.plugins.default.functions.geometry import Center, Distance, Project
from labdag.plugins.default.functions.graphics import Mask
from labdag.ui.scene import Scene
from labdag.ui.window import Window


@pytest.mark.usefixtures("app")
def test_mesh_file_picker_reloads_the_file_and_keeps_it_after_a_failed_import(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    scene = Scene({"geometry": [nodes.Mesh, nodes.Cube]})
    scene.add(nodes.Mesh, QPointF())
    scene.add(nodes.Cube, QPointF(400, 0))
    graph = scene.graph
    mesh, cube = graph.nodes
    path = tmp_path / "four corners.obj"
    path.write_text("v 0 0 2\nv 2 0 2\nv 2 2 2\nv 0 2 2\nf 1 2 3 4\n", encoding="ascii")

    def choose(_parent: QWidget | None, _title: str, _directory: str, filters: str) -> tuple:
        assert all(f"*{ext}" in filters for ext in spatial.MESH_SUFFIXES)
        return str(path), filters

    monkeypatch.setattr(QFileDialog, "getOpenFileName", choose)
    field = scene.node_items[mesh].fields[mesh, "value"][0]
    field.findChild(QToolButton).click()
    scene.refresh()
    assert mesh.files == {"value": str(path)}
    assert mesh.value.faces.shape == (2, 3)
    assert scene.node_items[mesh].figure.mesh is mesh.value
    assert mesh.value.project("XY").geometry.area == pytest.approx(4)
    bad = tmp_path / "no faces.obj"
    bad.write_text("v 0 0 0\n", encoding="ascii")
    with pytest.raises(ValueError, match="no mesh faces"):
        graph.set_file(mesh, "value", str(bad))
    assert mesh.files == {"value": str(path)}
    assert len(mesh.value.faces) == 2

    graph.connect(cube, "out", mesh, "value")
    graph.play()
    graph.flush()
    assert len(mesh.sent["out"].faces) == 12
    saved = json.loads(json.dumps(graph.dump()))
    assert saved["nodes"][0]["files"] == {"value": str(path)}
    assert "value" not in saved["nodes"][0]["values"]
    path.write_text("v 0 0 8\nv 6 0 8\nv 0 4 8\nf 1 2 3\n", encoding="ascii")
    restored = Graph(failed=pytest.fail)
    mesh, cube = restored.load(saved, [nodes.Mesh, nodes.Cube])
    restored.play()
    restored.flush()
    restored.disconnect(cube, "out", mesh, "value")
    restored.flush()
    assert mesh.sent["out"].center().z == pytest.approx(8)
    restored.set_file(mesh, "value", "")
    restored.flush()
    assert not mesh.files
    assert len(mesh.sent["out"].faces) == 0
    graph.pause()


@pytest.mark.parametrize("suffix", [".stl", ".ply", ".off", ".glb", ".gltf"])
def test_read_mesh_files_in_scene_coordinates(tmp_path: pathlib.Path, suffix: str):

    path = tmp_path / f"model{suffix}"
    surface = trimesh.creation.box(extents=[2, 4, 6])
    if suffix in (".glb", ".gltf"):
        scene = trimesh.Scene()
        scene.add_geometry(surface, geom_name="box", node_name="first")
        scene.graph.update(
            frame_to="second",
            geometry="box",
            matrix=trimesh.transformations.translation_matrix([8, 0, 0]),
        )
        scene.export(path)
        expected_max, count = [9, 2, 3], 24
    else:
        surface.export(path)
        expected_max, count = [1, 2, 3], 12
    mesh = spatial.MeshType.load_file(str(path))
    assert mesh.faces.shape == (count, 3)
    np.testing.assert_allclose(mesh.vertices.min(axis=0), [-1, -2, -3])
    np.testing.assert_allclose(mesh.vertices.max(axis=0), expected_max)


def test_cube_to_mesh_to_mask_and_graph_reload():
    graph = Graph(failed=pytest.fail)
    classes = [nodes.Point3D, nodes.Cube, nodes.Mesh, Project, Mask]
    point, cube, mesh, rebuilt, project, mask = [
        graph.add(cls) for cls in (nodes.Point3D, nodes.Cube, nodes.Mesh, nodes.Mesh, Project, Mask)
    ]
    point.x, point.y, point.z = 10, 20, 30
    cube.side = 6
    graph.connect(point, "out", cube, "center")
    graph.connect(cube, "out", mesh, "value")
    graph.connect(mesh, "vertices_out", rebuilt, "vertices")
    graph.connect(mesh, "faces_out", rebuilt, "faces")
    graph.connect(rebuilt, "out", project, "mesh")
    graph.connect(project, "out", mask, "shape")
    for primitive in (cube, mesh):
        with pytest.raises(ValueError, match="input mismatch"):
            graph.connect(primitive, "out", mask, "shape")
    graph.play()
    graph.flush()
    surface = mesh.sent["out"]
    assert surface is cube.sent["out"].mesh
    assert surface.vertices.shape == (8, 3)
    assert surface.faces.shape == (12, 3)
    np.testing.assert_equal(rebuilt.sent["out"].faces, surface.faces)
    assert surface.face_areas.sum() == pytest.approx(216)
    for plane, bounds in (
        ("XY", (7, 17, 13, 23)),
        ("YZ", (17, 27, 23, 33)),
        ("XZ", (7, 27, 13, 33)),
    ):
        project.plane = plane
        graph.flush()
        assert mask.shape.geometry.area == pytest.approx(36)
        assert mask.shape.geometry.bounds == bounds

    saved = json.loads(json.dumps(graph.dump()))
    assert not saved["nodes"][3]["values"]
    loaded = Graph(failed=pytest.fail)
    _, _, _, rebuilt, _, mask = loaded.load(saved, classes)
    loaded.play()
    loaded.flush()
    np.testing.assert_equal(rebuilt.sent["out"].vertices, surface.vertices)
    np.testing.assert_equal(rebuilt.sent["out"].faces, surface.faces)
    image = mask.transform(Image.from_array(np.full((40, 40, 3), 255, dtype=np.uint8)))
    assert image.pixelColor(10, 30).alpha() == 255
    assert image.pixelColor(10, 20).alpha() == 0


def test_mesh_component_and_local_geometry_values_survive_copy_and_reload():
    class Consumer(ld.Node):
        KIND = "test.consumer"
        mesh = ld.In(spatial.MeshType)

    graph = Graph(failed=pytest.fail)
    classes = [nodes.Cube, nodes.Sphere, nodes.Mesh, Consumer, Center]
    cube, sphere, mesh, receiver, center = [graph.add(cls) for cls in classes]
    point = spatial.Point3D(-1, 2, 3)
    cube.value = spatial.Cube(point, 4)
    sphere.value = spatial.Sphere(point, 5, 7)
    mesh.value = spatial.Mesh([[0, 0, 3], [2, 0, 3], [0, 4, 3]], [[2, 1, 0]])
    graph.connect(sphere, "out", receiver, "mesh")
    graph.connect(sphere, "out", center, "shape")
    graph.play()
    graph.flush()
    assert receiver.mesh is sphere.value.mesh
    assert center.shape is sphere.value
    assert center.sent["out"] == point
    copied = Graph().load(json.loads(json.dumps(graph.dump([receiver]))), classes)
    np.testing.assert_equal(copied[0].mesh.faces, receiver.mesh.faces)
    loaded = Graph(failed=pytest.fail)
    a, b, c, d, _ = loaded.load(json.loads(json.dumps(graph.dump())), classes)
    loaded.play()
    loaded.flush()
    assert a.sent["out"] == cube.value
    assert b.sent["out"] == sphere.value
    np.testing.assert_equal(c.sent["vertices_out"], mesh.value.vertices)
    np.testing.assert_equal(c.sent["faces_out"], mesh.value.faces)
    assert d.mesh is b.value.mesh


@pytest.mark.parametrize("resolution", [3, 8, 31])
def test_sphere_tessellation_is_closed_with_outward_normals(resolution: int):
    center = spatial.Point3D(3, 1, -4)
    sphere = spatial.Sphere(center, 2.5, resolution)
    mesh = sphere.mesh
    assert sphere.center() is center
    assert sphere.radius == 2.5
    np.testing.assert_allclose(np.linalg.norm(mesh.vertices - center.xyz, axis=1), sphere.radius)
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    assert ((np.cross(b - a, c - a) * (a - center.xyz)).sum(axis=1) > 0).all()
    edges = mesh.faces[:, [(0, 1), (1, 2), (2, 0)]].reshape(-1, 2)
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert np.all(counts == 2)
    for plane in ("XY", "XZ", "YZ"):
        assert mesh.project(plane).other_rings == ()


def test_mesh_surface_centroid_and_projection_preserve_hole_and_separate_part():
    # Eight triangles surround a square hole. One triangle sits above a separate XY region.
    xy = [(0, 0), (6, 0), (6, 6), (0, 6), (2, 2), (4, 2), (4, 4), (2, 4)]
    vertices = [(x, y, 0) for x, y in xy] + [(8, 0, 9), (10, 0, 9), (8, 2, 9)]
    faces = [
        (0, 1, 5),
        (0, 5, 4),
        (1, 2, 6),
        (1, 6, 5),
        (2, 3, 7),
        (2, 7, 6),
        (3, 0, 4),
        (3, 4, 7),
        (8, 9, 10),
    ]
    mesh = spatial.Mesh(vertices, faces)
    silhouette = mesh.project("XY")
    assert silhouette.geometry.area == pytest.approx(34)
    assert len(silhouette.other_rings) == 2
    assert not planar.contains(silhouette, planar.Point(3, 3))
    assert planar.contains(silhouette, planar.Point(8.5, 0.5))
    assert mesh.project("XZ").points == ()
    assert mesh.center().z == pytest.approx(18 / 34)
    assert spatial.Mesh([], []).center() is None


def test_local_mesh_and_point_distance_survive_reload_and_recover_after_bad_face():
    errors = []
    graph = Graph(failed=errors.append)
    mesh, center, distance = [graph.add(cls) for cls in (nodes.Mesh, Center, Distance)]
    mesh.vertices = [spatial.Point3D(0, 0, 5), [3, 0, 5], [0, 3, 5]]
    mesh.faces = "[[0, 1, 2]]"
    graph.connect(mesh, "out", center, "shape")
    assert graph.resolve(center, "out") == spatial.Point3DType
    distance.a = spatial.Point3D(1, 1, 1)
    graph.connect(center, "out", distance, "b")
    graph.play()
    graph.flush()
    assert distance.sent["out"] == 4
    mesh.faces = "[[0, 1, 3]]"
    graph.flush()
    assert "outside the vertex list" in errors.pop()
    mesh.faces = np.array([[2, 1, 0]])
    graph.flush()

    loaded = Graph(failed=pytest.fail)
    mesh, center, distance = loaded.load(json.loads(json.dumps(graph.dump())), [nodes.Mesh, Center, Distance])
    loaded.play()
    loaded.flush()
    np.testing.assert_equal(mesh.sent["faces_out"], [[2, 1, 0]])
    assert distance.sent["out"] == 4
    mesh.faces = "[]"
    loaded.flush()
    assert center.sent["out"] is None
    assert distance.sent["out"] is None
    assert not errors


@pytest.mark.parametrize(
    ("vertices", "faces", "error"),
    [
        ([[1, 2]], [], "rows of three"),
        ([[0, 1, float("inf")]], [], "finite"),
        ([(0, 0, 0)] * 3, [[0, 1, 2]], "span a triangle"),
        ([(0, 0, 0)] * 3, [[0, 1, 1.5]], "whole numbers"),
        ([(0, 0, 0)] * 3, [[0, 1, -1]], "outside"),
    ],
)
def test_invalid_mesh_inputs(vertices: list, faces: list, error: str):
    with pytest.raises(ValueError, match=error):
        spatial.Mesh(vertices, faces)


def test_mesh_preview_in_the_canvas_orbits_zooms_and_tracks_paused_edits(app: QApplication):
    window = Window({"geometry": [nodes.Sphere, nodes.Mesh]})
    window.show()
    scene, view = window.scene, window.view
    scene.add(nodes.Sphere, QPointF())
    sphere = scene.graph.nodes[0]
    item = scene.node_items[sphere]
    preview = item.figure
    count = len(preview.mesh.faces)
    scene.send(sphere, "resolution", 8)
    scene.graph.flush()
    scene.refresh()
    assert len(preview.mesh.faces) < count
    view.centerOn(item)
    app.processEvents()
    spot = preview.rect().center()
    before = preview.grab().toImage()
    QTest.mousePress(preview, Qt.MouseButton.LeftButton, pos=spot)
    QTest.mouseMove(preview, spot + QPoint(35, 12))
    QTest.mouseRelease(preview, Qt.MouseButton.LeftButton, pos=spot + QPoint(35, 12))
    assert preview.grab().toImage() != before

    location = view.viewport().mapFromGlobal(preview.mapToGlobal(spot))
    assert view.wheel_target_at(location) is preview
    transform = view.transform()
    wheel = QWheelEvent(
        QPointF(location),
        QPointF(preview.mapToGlobal(spot)),
        QPoint(),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
    )
    app.sendEvent(view.viewport(), wheel)
    assert preview.zoom > 1
    assert view.transform() == transform
    scene.graph.play()
    scene.graph.flush()
    scene.refresh()
    assert preview.mesh is sphere.sent["out"].mesh
    window.deleteLater()
