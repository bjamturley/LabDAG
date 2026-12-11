"""Match local files to input ports and preview drops on the canvas."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from itertools import chain
from typing import TYPE_CHECKING

from PyQt6.QtCore import (
    QMimeDatabase,
    QPointF,
    Qt,
)
from PyQt6.QtWidgets import QGraphicsSceneDragDropEvent

import labdag as ld
from labdag.ui.canvas_style import FILE_PREVIEW_LAYER, GRID
from labdag.ui.items import NodeItem

# The opacity of a node that previews a dropped file.
PREVIEW_OPACITY = 0.7

if TYPE_CHECKING:
    from labdag.ui.scene import Scene


class FileDrop:
    def set_plugins(self: Scene, plugins: Mapping[str, Sequence[type[ld.Node]]]):
        """Sets the plugins that the node menus and the file drops on the canvas offer."""
        self.clear_file_previews()
        self.plugins = plugins
        # The node and the input that take a dropped file, by its suffix or its media category,
        # or by the file that a folder holds. A test of the path comes before those.
        self.file_nodes = {}
        self.folder_nodes = {}
        self.file_tests = []
        for cls in chain.from_iterable(plugins.values()):
            for name, port in cls.ports.items():
                if isinstance(port, ld.In) and port.drop_files:
                    is_folder = isinstance(port, ld.FileInput) and port.is_directory
                    targets = self.folder_nodes if is_folder else self.file_nodes
                    for match in port.drop_files:
                        if callable(match):
                            self.file_tests.append((match, (cls, name)))
                        else:
                            targets[match] = cls, name

    def file_node(self: Scene, path: pathlib.Path) -> tuple[type[ld.Node], str] | None:
        """Finds the node and the input that take a path.

        A folder matches by its contents. A file matches by a test, its suffix, or its media type.
        """
        if path.is_dir():
            return next(
                (target for marker, target in self.folder_nodes.items() if (path / marker).is_file()),
                None,
            )
        for test, target in self.file_tests:
            if test(path):
                return target
        suffixes = path.suffixes
        for index in range(len(suffixes)):
            if match := self.file_nodes.get("".join(suffixes[index:]).lower()):
                return match
        mime = QMimeDatabase().mimeTypeForFile(str(path), QMimeDatabase.MatchMode.MatchExtension)
        category = mime.name().partition("/")[0]
        return self.file_nodes.get(category, self.file_nodes.get("*"))

    def clear_file_previews(self: Scene):
        for item in self.file_previews:
            self.removeItem(item)
        self.file_previews.clear()

    def move_file_previews(self: Scene, event: QGraphicsSceneDragDropEvent):
        position = event.scenePos() - self.file_previews[0].header.center()
        for item in self.file_previews:
            item.setPos(position)
            position = item.pos() + QPointF(0, item.boundingRect().height() + GRID)
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def dragEnterEvent(self: Scene, event: QGraphicsSceneDragDropEvent | None) -> None:
        if event is None:
            return
        self.clear_file_previews()
        mime = event.mimeData()
        if mime is None or not mime.hasUrls():
            super().dragEnterEvent(event)
            return
        event.ignore()
        if not event.possibleActions() & Qt.DropAction.CopyAction:
            return
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = pathlib.Path(url.toLocalFile())
            if not (path.is_file() or path.is_dir()) or not (target := self.file_node(path)):
                continue
            cls, port = target
            node = self.graph.create_for_file(cls, port, str(path))
            item = NodeItem(node, self, {})
            self.update_ports(item)
            item.setOpacity(PREVIEW_OPACITY)
            item.setZValue(FILE_PREVIEW_LAYER)
            self.addItem(item)
            self.file_previews.append(item)
        if self.file_previews:
            self.move_file_previews(event)

    def dragMoveEvent(self: Scene, event: QGraphicsSceneDragDropEvent | None) -> None:
        if event is None:
            return
        if self.file_previews:
            self.move_file_previews(event)
        else:
            super().dragMoveEvent(event)

    def dragLeaveEvent(self: Scene, event: QGraphicsSceneDragDropEvent | None) -> None:
        if event is None:
            return
        if self.file_previews:
            self.clear_file_previews()
            event.accept()
        else:
            super().dragLeaveEvent(event)

    def dropEvent(self: Scene, event: QGraphicsSceneDragDropEvent | None) -> None:
        if event is None:
            return
        if not self.file_previews:
            super().dropEvent(event)
            return
        self.move_file_previews(event)
        items, self.file_previews = self.file_previews, []
        self.clearSelection()
        with self.edit():
            self.graph.attach([item.node for item in items if isinstance(item.node, ld.Node)])
            for item in items:
                self.hold(item.node)
                self.styles[item.node] = item.look
                self.node_items[item.node] = item
                item.setOpacity(1)
                item.setSelected(True)
                self.bring_to_front(item)
        self.rewire()
        self.edited.emit()
