"""The main window: the menus, the files, and the autosave."""

from __future__ import annotations

import logging
import pathlib
from collections.abc import Mapping, Sequence
from functools import partial
from types import TracebackType

from PyQt6.QtCore import (
    QEvent,
    QMargins,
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

from labdag.loader import ORDER, format_menu_title, load
from labdag.node import Node
from labdag.types import read_record
from labdag.ui.chips import BUNDLED, is_in_library, store
from labdag.ui.editors import BUTTON, load_icon, make_icon_button, place_side_by_side
from labdag.ui.plugin_dialog import PluginDialog, read_enabled_plugins
from labdag.ui.scene import Scene
from labdag.ui.view import NodeSearch, View

log = logging.getLogger(__name__)

# The filter of the file dialogs for canvas files.
FILES = "LabDAG (*.dag)"
# The delay after a graph edit before autosave, in milliseconds.
SETTLE = 300
# The number of files that the window lists as recent.
RECENT = 8
# The space around the bar above the view: left, top, right, and bottom, in pixels.
BAR_MARGINS = QMargins(16, 14, 16, 6)
# The space between the two lines of the component menu, and the thickness of the rule between them, in pixels.
MENU_SPACING = 2
RULE_HEIGHT = 1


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
        self.failed = failed if failed is not None else {}
        self.plugin_dialog: PluginDialog | None = None
        self.scene = Scene(plugins)
        self.autosave_timer = QTimer(self)
        self.autosave_timer.setInterval(SETTLE)
        self.autosave_timer.setSingleShot(True)
        self.autosave_timer.timeout.connect(self.autosave)
        self.scene.edited.connect(self.schedule_save)
        self.is_modified = False
        self.adopt(None)
        self.view = View(self.scene)

        self.play_button = QToolButton()
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(self.play)
        self.play(is_playing=False)
        self.defaults, self.others = QMenuBar(), QMenuBar()
        plugins_button = make_icon_button("plus", "Manage plugins")
        plugins_button.clicked.connect(self.manage_plugins)
        components = QVBoxLayout()
        components.setSpacing(MENU_SPACING)
        components.addWidget(self.defaults, 0, Qt.AlignmentFlag.AlignHCenter)
        rule = QFrame()
        rule.setFixedHeight(RULE_HEIGHT)
        rule.setStyleSheet("background: #d0d0d0;")
        components.addWidget(rule)
        components.addWidget(place_side_by_side(self.others, plugins_button), 0, Qt.AlignmentFlag.AlignHCenter)
        for line in (self.defaults, self.others):
            line.triggered.connect(
                lambda action: self.scene.add(
                    action.data(),
                    self.view.mapToScene(self.view.viewport_widget.rect().center()),
                    is_centered=True,
                )
            )
        self.search = self.view.search = self.fill_menus()
        find = QAction("Find a node…", self)
        find.triggered.connect(lambda: self.search.open())  # noqa: PLW0108 - Reloading plugins replaces the search widget.
        find.setShortcut(QKeySequence.StandardKey.Find)
        self.addAction(find)
        files = QMenu(self)
        open_action = QAction(load_icon("open"), "Open…", self)
        open_action.triggered.connect(self.open)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.setToolTip("Open")
        files.addAction(open_action)
        self.addAction(open_action)
        self.recents = QMenu("Open Recent", files)
        files.addMenu(self.recents)
        self.recents.aboutToShow.connect(self.list_recent)
        open_button = QToolButton()
        open_button.setAccessibleName("Open")
        open_button.setDefaultAction(open_action)
        for text, keys, callback in (
            ("Save", QKeySequence.StandardKey.Save, self.save),
            ("Save As…", QKeySequence.StandardKey.SaveAs, self.save_as),
        ):
            action = QAction(text, self)
            action.triggered.connect(callback)
            action.setShortcut(keys)
            files.addAction(action)
            self.addAction(action)
        save_button = make_icon_button("save", "Save")
        save_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        save_button.setMenu(files)
        new_button = make_icon_button("plus", "New canvas")
        new_button.clicked.connect(self.create_canvas)
        for button in (self.play_button, save_button, open_button, new_button, plugins_button):
            button.setStyleSheet(BUTTON)

        bar = QGridLayout()
        bar.setContentsMargins(BAR_MARGINS)
        bar.addWidget(self.play_button, 0, 0, Qt.AlignmentFlag.AlignLeft)
        bar.addLayout(components, 0, 0, Qt.AlignmentFlag.AlignHCenter)
        bar.addWidget(place_side_by_side(save_button, open_button, new_button), 0, 0, Qt.AlignmentFlag.AlignRight)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(self.view)

    def fill_menus(self) -> NodeSearch:
        """Lists the plugins of the scene in the component menus, and returns a node search over them."""
        for line in (self.defaults, self.others):
            line.clear()
        self.scene.fill(self.defaults, is_default=True)
        self.scene.fill(self.others, is_default=False)
        for place, reason in self.failed.items():
            line = self.defaults if place.partition(".")[0] in ORDER else self.others
            menu = QMenu(" / ".join(map(format_menu_title, place.split("."))), line)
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
        self.scene.set_plugins(load(failed=self.failed, enabled=read_enabled_plugins()))
        self.search.deleteLater()
        self.search = self.view.search = self.fill_menus()

    def report(self, error_type: type[BaseException], error: BaseException, trace: TracebackType | None):
        """Logs and shows an error that no other code handled."""
        log.error("Unhandled %s", error_type.__name__, exc_info=(error_type, error, trace))
        self.view.message.post(f"{error_type.__name__}: {error}")

    def showEvent(self, event: QShowEvent | None):
        super().showEvent(event)
        handle = self.windowHandle()
        if handle is None:
            return
        handle.installEventFilter(self)

    def eventFilter(self, watched: QObject | None, event: QEvent | None) -> bool:
        """Takes Z for the zip tie from the native window, and passes the other events on."""
        if event is not None and watched is self.windowHandle():
            event_type = event.type()
            is_key = event_type in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
            if is_key and isinstance(event, QKeyEvent) and event.key() == Qt.Key.Key_Z:
                return self.view.track_tie_key(event)
            if event_type == QEvent.Type.FocusOut:
                self.view.cancel_stroke()
        return False

    def play(self, is_playing: bool):  # noqa: FBT001 - Qt emits the toggle state by position.
        """Plays or pauses the graph. The button shows what a click does next."""
        symbol = QStyle.StandardPixmap.SP_MediaPause if is_playing else QStyle.StandardPixmap.SP_MediaPlay
        if (widget_style := self.style()) is not None:
            self.play_button.setIcon(widget_style.standardIcon(symbol))
        self.play_button.setToolTip("Pause" if is_playing else "Play")
        if is_playing:
            self.scene.graph.play()
        else:
            self.scene.graph.pause()

    def adopt(self, path: str | None):
        """Takes a path as the file of the canvas, and lists it first among the recent files."""
        self.file = path
        self.is_library_chip = bool(path) and is_in_library(path)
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
        self.play_button.setChecked(False)
        self.view.resetTransform()
        self.view.display(scene)
        self.scene.deleteLater()
        self.scene = scene
        self.scene.edited.connect(self.schedule_save)
        self.view.message.hide()
        self.autosave_timer.stop()
        self.is_modified = False
        self.adopt(path)

    def leave(self) -> bool:
        """Saves the edits before the canvas goes, and asks about a canvas that has no file.

        Returns False if the canvas stays: a save failed, or the user chose to cancel.
        """
        if not self.is_modified:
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
            return not self.is_modified
        return answer == buttons.Discard

    def create_canvas(self):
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
            saved_graph = read_record(path)
            replacement = Scene.load(self.scene.plugins, saved_graph, pathlib.Path(path).parent)
        except Exception as error:
            log.exception("%s failed to open", path)
            self.scene.failed.emit(f"{pathlib.Path(path).name} did not open: {error}")
        else:
            is_bundled = pathlib.Path(path).resolve().is_relative_to(BUNDLED.resolve())
            self.replace_scene(replacement, None if is_bundled else path)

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
        if not self.is_library_chip:
            self.is_modified = True
            if self.file:
                self.autosave_timer.start()

    def autosave(self):
        if self.file:
            self.write(self.file)

    def write(self, path: str) -> bool:
        self.scene.graph.flush(should_limit_to_pending=True)
        try:
            saved_graph = self.scene.dump(folder=pathlib.Path(path).parent)
            if (
                self.is_library_chip
                and path == self.file
                and (style := self.scene.chip_styles.get(pathlib.Path(path).stem))
            ):
                saved_graph["style"] = style
            store(path, saved_graph)
        except Exception as error:
            name = pathlib.Path(path).name
            log.exception("%s failed to save", name)
            self.scene.failed.emit(f"{name} did not save: {error}")
            return False
        self.adopt(path)
        self.autosave_timer.stop()
        self.is_modified = False
        return True

    def closeEvent(self, event: QCloseEvent | None):
        if event is None:
            return
        self.commit_fields()
        if not self.leave():
            event.ignore()
            return
        super().closeEvent(event)
