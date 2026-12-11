"""The main window: the menus, the files, and the autosave."""

from __future__ import annotations

import logging
import pathlib
from collections.abc import Mapping, Sequence
from functools import partial
from types import TracebackType

from PyQt6.QtCore import (
    QEvent,
    QObject,
    QSettings,
    Qt,
    QTimer,
)
from PyQt6.QtGui import (
    QAction,
    QCloseEvent,
    QKeyEvent,
    QKeySequence,
    QShowEvent,
)
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QMenu,
    QMenuBar,
    QMessageBox,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from labdag.loader import ORDER, load
from labdag.node import Node
from labdag.types import read_record
from labdag.ui.chips import BUNDLED, in_library, store
from labdag.ui.plugins import PluginDialog, enabled_plugins
from labdag.ui.scene import Scene
from labdag.ui.view import NodeSearch, View
from labdag.ui.widgets import BUTTON, beside, icon, icon_button

log = logging.getLogger(__name__)

FILES = "LabDAG (*.dag)"
# The delay after a graph edit before autosave, in milliseconds.
SETTLE = 300
# The number of files that the window lists as recent.
RECENT = 8


class Window(QWidget):
    """The editor window: a bar above a view of the scene.

    From left to right, the bar holds the button that plays and pauses the graph, the menu of
    components, which adds a component at the center of the view, the file menu, Open, and
    New Canvas. The component menu shows the default categories on one line and the other plugins
    below a rule, beside the button that opens the plugin dialog. A plugin that failed to load
    has a menu that holds the reason. The graph starts paused, and pauses when a file opens.
    """

    def __init__(self, plugins: Mapping[str, Sequence[type[Node]]], failed: dict[str, str] | None = None):
        super().__init__()
        self.failed = failed or {}
        self.plugin_dialog: PluginDialog | None = None
        self.scene = Scene(plugins)
        self.saver = QTimer(self)
        self.saver.setInterval(SETTLE)
        self.saver.setSingleShot(True)
        self.saver.timeout.connect(self.autosave)
        self.scene.edited.connect(self.schedule_save)
        self.modified = False
        self.adopt(None)
        self.view = View(self.scene)

        self.player = QToolButton()
        self.player.setCheckable(True)
        self.player.toggled.connect(self.play)
        self.play(on=False)
        self.defaults, self.others = QMenuBar(), QMenuBar()
        plus = icon_button("plus", "Manage plugins")
        plus.clicked.connect(self.manage_plugins)
        components = QVBoxLayout()
        components.setSpacing(2)
        components.addWidget(self.defaults, 0, Qt.AlignmentFlag.AlignHCenter)
        rule = QFrame()
        rule.setFixedHeight(1)
        rule.setStyleSheet("background: #d0d0d0;")
        components.addWidget(rule)
        components.addWidget(beside(self.others, plus), 0, Qt.AlignmentFlag.AlignHCenter)
        for line in (self.defaults, self.others):
            line.triggered.connect(
                lambda action: self.scene.add(
                    action.data(),
                    self.view.mapToScene(self.view.viewport_widget.rect().center()),
                    centered=True,
                )
            )
        self.search = self.view.search = self.fill_menus()
        find = QAction("Find a node…", self)
        find.triggered.connect(lambda: self.search.open())  # noqa: PLW0108 - Reloading plugins replaces the search widget.
        find.setShortcut(QKeySequence.StandardKey.Find)
        self.addAction(find)
        files = QMenu(self)
        open_action = QAction(icon("open"), "Open…", self)
        open_action.triggered.connect(self.open)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.setToolTip("Open")
        files.addAction(open_action)
        self.addAction(open_action)
        self.recents = QMenu("Open Recent", files)
        files.addMenu(self.recents)
        self.recents.aboutToShow.connect(self.list_recent)
        opener = QToolButton()
        opener.setAccessibleName("Open")
        opener.setDefaultAction(open_action)
        for text, keys, act in (
            ("Save", QKeySequence.StandardKey.Save, self.save),
            ("Save As…", QKeySequence.StandardKey.SaveAs, self.save_as),
        ):
            action = QAction(text, self)
            action.triggered.connect(act)
            action.setShortcut(keys)
            files.addAction(action)
            self.addAction(action)
        disk = icon_button("save", "Save")
        disk.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        disk.setMenu(files)
        new = icon_button("plus", "New canvas")
        new.clicked.connect(self.new_canvas)
        for button in (self.player, disk, opener, new, plus):
            button.setStyleSheet(BUTTON)

        bar = QGridLayout()
        bar.setContentsMargins(16, 14, 16, 6)
        bar.addWidget(self.player, 0, 0, Qt.AlignmentFlag.AlignLeft)
        bar.addLayout(components, 0, 0, Qt.AlignmentFlag.AlignHCenter)
        bar.addWidget(beside(disk, opener, new), 0, 0, Qt.AlignmentFlag.AlignRight)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(self.view)

    def fill_menus(self) -> NodeSearch:
        """Lists the plugins of the scene in the component menus, and returns a node search over them."""
        for line in (self.defaults, self.others):
            line.clear()
        self.scene.fill(self.defaults, default=True)
        self.scene.fill(self.others, default=False)
        for place, reason in self.failed.items():
            names = [name.capitalize() if name.islower() else name for name in place.split(".")]
            line = self.defaults if place.partition(".")[0] in ORDER else self.others
            menu = QMenu(" / ".join(names), line)
            line.addMenu(menu)
            action = QAction(reason, menu)
            action.setEnabled(False)
            menu.addAction(action)
        return NodeSearch(self.view, (self.defaults, self.others))

    def manage_plugins(self):
        """Opens the plugin dialog, which loads the plugins again after a change."""
        if self.plugin_dialog is None:
            self.plugin_dialog = PluginDialog(self, self.failed)
            self.plugin_dialog.changed.connect(self.reload_plugins)
            self.plugin_dialog.finished.connect(self.plugin_dialog.deleteLater)
            self.plugin_dialog.destroyed.connect(lambda: setattr(self, "plugin_dialog", None))
        self.plugin_dialog.show()
        self.plugin_dialog.raise_()
        self.plugin_dialog.activateWindow()

    def reload_plugins(self):
        """Loads the enabled plugins again and lists them in the menus."""
        self.failed.clear()
        self.scene.set_plugins(load(failed=self.failed, enabled=enabled_plugins()))
        self.search.deleteLater()
        self.search = self.view.search = self.fill_menus()

    def report(self, kind: type[BaseException], error: BaseException, trace: TracebackType | None):
        """Logs and shows an error that no other code handled."""
        log.error("Unhandled %s", kind.__name__, exc_info=(kind, error, trace))
        self.view.message.post(f"{kind.__name__}: {error}")

    def showEvent(self, event: QShowEvent | None) -> None:
        super().showEvent(event)
        handle = self.windowHandle()
        if handle is None:
            return
        handle.installEventFilter(self)

    def eventFilter(self, watched: QObject | None, event: QEvent | None) -> bool:
        """Takes Z for the zip tie from the native window, and passes the other events on."""
        if event is not None and watched is self.windowHandle():
            kind = event.type()
            is_key = kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
            if is_key and isinstance(event, QKeyEvent) and event.key() == Qt.Key.Key_Z:
                return self.view.tie_key(event)
            if kind == QEvent.Type.FocusOut:
                self.view.cancel_stroke()
        return False

    def play(self, on: bool):  # noqa: FBT001 - Qt emits the toggle state by position.
        """Plays or pauses the graph. The button shows what a click does next."""
        icon = QStyle.StandardPixmap.SP_MediaPause if on else QStyle.StandardPixmap.SP_MediaPlay
        if (style := self.style()) is not None:
            self.player.setIcon(style.standardIcon(icon))
        self.player.setToolTip("Pause" if on else "Play")
        if on:
            self.scene.graph.play()
        else:
            self.scene.graph.pause()

    def adopt(self, path: str | None):
        """Takes a path as the file of the canvas, and lists it first among the recent files."""
        self.file = path
        self.library_chip = bool(path) and in_library(path)
        self.setWindowTitle(f"{pathlib.Path(path).name} - LabDAG" if path else "LabDAG")
        if path:
            settings = QSettings()
            others = [old for old in settings.value("recent", [], list) if old != path]
            settings.setValue("recent", [path, *others][:RECENT])

    def list_recent(self):
        self.recents.clear()
        for path in QSettings().value("recent", [], list):
            self.recents.addAction(path, partial(self.load, path))

    def replace_scene(self, scene: Scene, path: str | None):
        self.scene.edited.disconnect(self.schedule_save)
        self.player.setChecked(False)
        self.view.resetTransform()
        self.view.display(scene)
        self.scene.deleteLater()
        self.scene = scene
        self.scene.edited.connect(self.schedule_save)
        self.view.message.hide()
        self.saver.stop()
        self.modified = False
        self.adopt(path)

    def leave(self) -> bool:
        """Saves the edits before the canvas goes, and asks about a canvas that has no file.

        Returns False if the canvas stays: a save failed, or the user chose to cancel.
        """
        if not self.modified:
            return True
        if self.file:
            return self.write(self.file)
        if not self.scene.graph.nodes and not self.scene.notes:
            return True
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self, "LabDAG", "Save this canvas?", buttons.Save | buttons.Discard | buttons.Cancel
        )
        if answer == buttons.Save:
            self.save_as()
            return not self.modified
        return answer == buttons.Discard

    def new_canvas(self):
        self.commit_fields()
        if self.leave():
            self.replace_scene(Scene(self.scene.plugins), None)

    def open(self):
        folder = str(pathlib.Path(self.file).parent) if self.file else ""
        path, _ = QFileDialog.getOpenFileName(self, "Open", folder, FILES)
        if path:
            self.load(path)

    def load(self, path: str):
        """Opens a file in place of the canvas."""
        self.commit_fields()
        if not self.leave():
            return
        try:
            data = read_record(path)
            replacement = Scene.from_data(self.scene.plugins, data, pathlib.Path(path).parent)
        except Exception as error:
            log.exception("%s failed to open", path)
            self.scene.failed.emit(f"{pathlib.Path(path).name} did not open: {error}")
        else:
            bundled = pathlib.Path(path).resolve().is_relative_to(BUNDLED.resolve())
            self.replace_scene(replacement, None if bundled else path)

    def save(self):
        if self.scene.level is not None:
            self.view.save_chip(self.scene.level)
        elif self.file:
            self.commit_fields()
            self.write(self.file)
        else:
            self.save_as()

    def save_as(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save As", self.file or "", FILES)
        if path:
            self.commit_fields()
            self.write(path)

    def commit_fields(self):
        self.view.pill.finish()
        self.scene.setFocusItem(None)

    def schedule_save(self):
        """Notes an edit. The file of the canvas takes it once the edits pause."""
        if not self.library_chip:
            self.modified = True
            if self.file:
                self.saver.start()

    def autosave(self):
        if self.file:
            self.write(self.file)

    def write(self, path: str) -> bool:
        self.scene.graph.flush(should_limit_to_pending=True)
        try:
            data = self.scene.dump(folder=pathlib.Path(path).parent)
            if (
                self.library_chip
                and path == self.file
                and (style := self.scene.chip_styles.get(pathlib.Path(path).stem))
            ):
                data["appearance"] = style
            store(path, data)
        except Exception as error:
            name = pathlib.Path(path).name
            log.exception("%s failed to save", name)
            self.scene.failed.emit(f"{name} did not save: {error}")
            return False
        self.adopt(path)
        self.saver.stop()
        self.modified = False
        return True

    def closeEvent(self, event: QCloseEvent | None) -> None:
        if event is None:
            return
        self.commit_fields()
        if not self.leave():
            event.ignore()
            return
        super().closeEvent(event)
