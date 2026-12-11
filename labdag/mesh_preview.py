"""Orbitable wireframe previews for 3D geometry nodes."""

from __future__ import annotations

from math import cos, pi, sin

import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen, QWheelEvent
from PyQt6.QtWidgets import QWidget

from labdag.geometry import GeometryObject
from labdag.mesh import Mesh


class MeshObject(GeometryObject["MeshPreview"]):
    def figure(self) -> MeshPreview:
        return MeshPreview()

    def draw(self, figure: MeshPreview):
        value = self.out if self.graph.is_playing else self.current_value()
        mesh = getattr(value, "mesh", value)
        figure.set_mesh(mesh if isinstance(mesh, Mesh) else None)


class MeshPreview(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.mesh: Mesh | None = None
        self.yaw = pi / 6
        self.pitch = pi / 8
        self.zoom = 1.0
        self.drag: QPointF | None = None
        self.setProperty("canvasInput", True)
        self.setAccessibleName("Mesh preview")
        self.setToolTip("Drag to orbit · Scroll to zoom")
        self.setAccessibleDescription(self.toolTip())

    def set_mesh(self, mesh: Mesh | None) -> None:
        if mesh is self.mesh:
            return
        self.mesh = mesh
        if mesh is not None and len(mesh.vertices):
            low, high = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
            centered = mesh.vertices - (low / 2 + high / 2)
            radius = np.hypot.reduce(centered, axis=1, keepdims=True).max()
            self.positions = centered / radius if radius else centered
            # The two vertex indexes of each edge, one edge after another.
            self.pairs = mesh.edges.ravel().tolist()
        self.update()

    def paintEvent(self, _event: QPaintEvent | None) -> None:
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor("#20282b"))
            if self.mesh is None or not len(self.mesh.vertices):
                return
            right = (cos(self.yaw), sin(self.yaw), 0)
            down = (
                sin(self.yaw) * sin(self.pitch),
                -cos(self.yaw) * sin(self.pitch),
                -cos(self.pitch),
            )
            scale = 0.45 * min(self.width(), self.height()) * self.zoom
            xy = self.positions @ np.array((right, down)).T * scale
            xy += (self.width() / 2, self.height() / 2)
            points = [QPointF(x, y) for x, y in xy.tolist()]
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor("#9cd9d0"), 1))
            painter.drawLines([points[index] for index in self.pairs])
            painter.drawPoints(points)

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:
        if event is not None and self.drag is not None:
            delta = event.position() - self.drag
            self.drag = event.position()
            self.yaw += delta.x() * 0.01
            self.pitch = max(-pi / 2, min(pi / 2, self.pitch + delta.y() * 0.01))
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        if event is not None and event.button() == Qt.MouseButton.LeftButton:
            self.drag = None
            self.unsetCursor()

    def wheelEvent(self, event: QWheelEvent | None) -> None:
        if event is None:
            return
        steps = event.angleDelta().y() / 120 or event.pixelDelta().y() / 120
        self.zoom = max(0.1, min(10, self.zoom * 1.15 ** max(-20, min(20, steps))))
        self.update()
        event.accept()
