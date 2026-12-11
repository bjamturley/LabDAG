"""Choose which optional plugins the editor loads."""

import importlib
import logging
from typing import NamedTuple

from PyQt6.QtCore import QProcess, QSettings, QSize, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from labdag.loader import BUNDLED, Plugin, build_install_command, list_optional_plugins
from labdag.ui.editors import load_icon

log = logging.getLogger(__name__)

# QSettings stores the names of enabled plugins under this key.
SETTING = "plugins"
# The size of the dialog when it opens, in pixels.
DIALOG_SIZE = QSize(720, 420)
# The narrowest width of the column of plugin names and summaries, and the space between columns and
# between rows, in pixels.
TEXT_WIDTH = 260
COLUMN_SPACING = 12
ROW_SPACING = 8
# The width of the column of check marks, and the size of a check mark, in pixels.
CHECK_WIDTH = 20
CHECK_SIZE = 18
# The width of the column of states, in pixels.
STATUS_WIDTH = 150
# The most lines and the height of the install output, in pixels.
OUTPUT_LINES = 500
OUTPUT_HEIGHT = 120
# The exit code that the dialog records when the install process fails to run.
PROCESS_ERROR = -1


def read_enabled_plugins() -> set[str]:
    """Returns the names of the optional plugins that the editor loads."""
    return set(QSettings().value(SETTING, [], list))


def set_enabled_plugins(names: set[str]):
    QSettings().setValue(SETTING, sorted(names))


class PluginRow(NamedTuple):
    """The widgets of a plugin in the dialog."""

    check: QLabel
    text: QLabel
    status: QLabel
    button: QPushButton


class PluginDialog(QDialog):
    """A dialog that enables and disables optional plugins, and installs their missing dependencies."""

    changed = pyqtSignal(arguments=[])

    def __init__(self, parent: QWidget, failed: dict[str, str]):
        super().__init__(parent)
        self.setWindowTitle("Plugins")
        # The reason that each enabled plugin failed to load, which the window shares.
        self.failed = failed
        self.process: QProcess | None = None
        self.rows: dict[str, PluginRow] = {}
        layout = QVBoxLayout(self)
        self.grid = QGridLayout()
        self.grid.setColumnStretch(1, 1)
        self.grid.setColumnMinimumWidth(1, TEXT_WIDTH)
        self.grid.setHorizontalSpacing(COLUMN_SPACING)
        self.grid.setVerticalSpacing(ROW_SPACING)
        page = QWidget()
        page.setLayout(self.grid)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(page)
        layout.addWidget(scroll)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(OUTPUT_LINES)
        self.output.setFixedHeight(OUTPUT_HEIGHT)
        self.output.hide()
        layout.addWidget(self.output)
        folder = QPushButton(load_icon("open"), "Plugins Folder")
        folder.setAccessibleName("Plugins Folder")
        folder.setToolTip(str(BUNDLED))
        folder.clicked.connect(self.open_folder)
        footer = QHBoxLayout()
        footer.addStretch()
        footer.addWidget(folder)
        layout.addLayout(footer)
        self.resize(DIALOG_SIZE)
        self.refresh()

    def open_folder(self):
        """Shows the folder of the bundled plugins in the file browser of the system."""
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(BUNDLED)))

    def refresh(self):
        """Lists the plugins again, with the state of each."""
        while (item := self.grid.takeAt(0)) is not None:
            if widget := item.widget():
                widget.deleteLater()
        self.rows.clear()
        enabled = read_enabled_plugins()
        for row, plugin in enumerate(list_optional_plugins()):
            is_enabled = plugin.name in enabled
            missing = plugin.missing
            check = QLabel()
            check.setFixedWidth(CHECK_WIDTH)
            check.setAccessibleName(f"{plugin.title} {'enabled' if is_enabled else 'disabled'}")
            if is_enabled:
                check.setPixmap(load_icon("check").pixmap(CHECK_SIZE, CHECK_SIZE))
            text = QLabel(f"<b>{plugin.title}</b><br>{plugin.summary}")
            text.setWordWrap(True)
            text.setTextFormat(Qt.TextFormat.RichText)
            if is_enabled and plugin.name in self.failed:
                detail = f"Did not load: {self.failed[plugin.name]}"
            elif missing:
                detail = "Needs " + ", ".join(missing)
            else:
                detail = "" if is_enabled else "Ready"
            status = QLabel(detail)
            status.setStyleSheet("color: palette(mid);")
            status.setWordWrap(True)
            status.setFixedWidth(STATUS_WIDTH)
            action = "Install" if missing and plugin.extra else "Enable"
            button = QPushButton("Disable" if is_enabled else action)
            button.setAccessibleName(f"{plugin.title} {button.text().lower()}")
            button.setEnabled(self.process is None)
            if is_enabled:
                button.clicked.connect(lambda _, plugin=plugin: self.set_plugin_enabled(plugin, is_enabled=False))
            else:
                button.clicked.connect(lambda _, plugin=plugin: self.install(plugin))
            plugin_row = PluginRow(check, text, status, button)
            for column, widget in enumerate(plugin_row):
                self.grid.addWidget(widget, row, column, Qt.AlignmentFlag.AlignTop)
            self.rows[plugin.name] = plugin_row
        self.grid.setRowStretch(len(self.rows), 1)

    def install(self, plugin: Plugin):
        """Fetches the libraries that a plugin lacks, then turns it on."""
        if plugin.missing and plugin.extra and self.process is None:
            command, folder = build_install_command(plugin.extra)
            self.output.clear()
            self.output.show()
            self.output.appendPlainText(" ".join(command))
            self.process = QProcess(self)
            self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            self.process.readyReadStandardOutput.connect(self.read)
            self.process.finished.connect(lambda code, _: self.finish_install(plugin, code))
            self.process.errorOccurred.connect(lambda error: self.finish_install(plugin, PROCESS_ERROR, str(error)))
            if folder:
                self.process.setWorkingDirectory(folder)
            for row in self.rows.values():
                row.button.setEnabled(False)
            self.process.start(command[0], command[1:])
            return
        self.set_plugin_enabled(plugin, is_enabled=True)

    def read(self):
        if self.process is None:
            return
        output = bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        if output:
            self.output.appendPlainText(output.rstrip("\n"))

    def finish_install(self, plugin: Plugin, code: int, error: str = ""):
        """Turns the plugin on after its libraries install, or shows why the install failed."""
        if self.process is None:
            return
        self.read()
        self.process.deleteLater()
        self.process = None
        if code == 0:
            importlib.invalidate_caches()
            self.set_plugin_enabled(plugin, is_enabled=True)
        else:
            reason = error or f"exit code {code}"
            log.error("Installing %s failed: %s", plugin.name, reason)
            self.refresh()
            self.rows[plugin.name].status.setText(f"Install failed: {reason}")

    def set_plugin_enabled(self, plugin: Plugin, *, is_enabled: bool):
        names = read_enabled_plugins()
        if is_enabled:
            names.add(plugin.name)
        else:
            names.discard(plugin.name)
        set_enabled_plugins(names)
        self.changed.emit()
        self.refresh()
