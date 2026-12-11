"""Orbitable wireframe previews for 3D geometry nodes."""

from __future__ import annotations

from math import cos, pi, sin

import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen, QWheelEvent
from PyQt6.QtWidgets import QWidget

from labdag.geometry import GeometryObject
from labdag.geometry_editor import GEOMETRY_BACKGROUND
from labdag.mesh import Cube, Mesh, Sphere
from labdag.ui.canvas_style import WHEEL_NOTCH, ZOOM_STEP

# The orbit angles of a new preview, in radians.
INITIAL_YAW = pi / 6
INITIAL_PITCH = pi / 8
# The share of the shorter widget side that the unit radius of the mesh spans at zoom 1.
FIT_SHARE = 0.45
# The color and the widget pixel width of the wireframe.
WIREFRAME_COLOR = "#9cd9d0"
WIREFRAME_WIDTH = 1
# The radians of orbit per pixel of drag.
ORBIT_SPEED = 0.01
# The most wheel notches that one event applies.
MAX_WHEEL_NOTCHES = 20
# The smallest and the largest zoom of the preview.
ZOOM = (0.1, 10)


class MeshObject(GeometryObject["MeshPreview"]):
    def make_figure(self) -> MeshPreview:
        return MeshPreview()

    def draw(self, figure: MeshPreview):
        value = self.out if self.graph.is_playing else self.resolve_value()
        mesh = value.mesh if isinstance(value, Cube | Sphere) else value
        figure.set_mesh(mesh if isinstance(mesh, Mesh) else None)


class MeshPreview(QWidget):
    def __init__(self):
        super().__init__()
        self.mesh: Mesh | None = None
        self.yaw = INITIAL_YAW
        self.pitch = INITIAL_PITCH
        self.zoom = 1.0
        self.last_position: QPointF | None = None
        self.setProperty("canvasInput", True)
        self.setAccessibleName("Mesh preview")
        self.setToolTip("Drag to orbit · Scroll to zoom")
        self.setAccessibleDescription(self.toolTip())

    def set_mesh(self, mesh: Mesh | None):
        if mesh is self.mesh:
            return
        self.mesh = mesh
        if mesh is not None and len(mesh.vertices):
            low, high = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
            centered = mesh.vertices - (low / 2 + high / 2)
            radius = np.linalg.norm(centered, axis=1).max()
            self.unit_vertices = centered / radius if radius else centered
            # The two vertex indexes of each edge, one edge after another.
            self.edge_indexes = mesh.edges.ravel().tolist()
        self.update()

    def paintEvent(self, _event: QPaintEvent | None):
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor(GEOMETRY_BACKGROUND))
            if self.mesh is None or not len(self.mesh.vertices):
                return
            right = (cos(self.yaw), sin(self.yaw), 0)
            down = (
                sin(self.yaw) * sin(self.pitch),
                -cos(self.yaw) * sin(self.pitch),
                -cos(self.pitch),
            )
            scale = FIT_SHARE * min(self.width(), self.height()) * self.zoom
            xy = self.unit_vertices @ np.array((right, down)).T * scale
            xy += (self.width() / 2, self.height() / 2)
            points = [QPointF(x, y) for x, y in xy.tolist()]
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor(WIREFRAME_COLOR), WIREFRAME_WIDTH))
            painter.drawLines([points[index] for index in self.edge_indexes])
            painter.drawPoints(points)

    def mousePressEvent(self, event: QMouseEvent | None):
        if event is None:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.last_position = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent | None):
        if event is not None and self.last_position is not None:
            delta = event.position() - self.last_position
            self.last_position = event.position()
            self.yaw += delta.x() * ORBIT_SPEED
            self.pitch = max(-pi / 2, min(pi / 2, self.pitch + delta.y() * ORBIT_SPEED))
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent | None):
        if event is not None and event.button() == Qt.MouseButton.LeftButton:
            self.last_position = None
            self.unsetCursor()

    def wheelEvent(self, event: QWheelEvent | None):
        if event is None:
            return
        # A touchpad reports pixel deltas, which the preview counts as angle units.
        notches = event.angleDelta().y() / WHEEL_NOTCH or event.pixelDelta().y() / WHEEL_NOTCH
        notches = max(-MAX_WHEEL_NOTCHES, min(MAX_WHEEL_NOTCHES, notches))
        self.zoom = max(ZOOM[0], min(ZOOM[1], self.zoom * ZOOM_STEP**notches))
        self.update()
        event.accept()
