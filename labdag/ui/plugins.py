"""The window that installs and uninstalls the optional plugins."""

import importlib
import logging

from PyQt6.QtCore import QProcess, QSettings, Qt, QUrl, pyqtSignal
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

from labdag.loader import BUNDLED, Plugin, install_command, optional
from labdag.ui.widgets import icon

log = logging.getLogger(__name__)

# The setting that lists the names of the installed plugins.
SETTING = "plugins"


def installed() -> set[str]:
    """The names of the optional plugins that the user installed."""
    return set(QSettings().value(SETTING, [], list))


def set_installed(names: set[str]):
    QSettings().setValue(SETTING, sorted(names))


class PluginManager(QDialog):
    """Lists the optional plugins, each with a check when it is installed.

    Install fetches the libraries of a plugin that lacks them, then turns the plugin on.
    Uninstall turns a plugin off and leaves its libraries in place. `changed` fires after
    either, for the window to load the plugins again. `failed` holds why a plugin did not
    load, by name, as the loader records it.
    """

    changed = pyqtSignal()

    def __init__(self, parent=None, failed: dict[str, str] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Plugins")
        self.failed = failed if failed is not None else {}
        self.process = None
        self.rows = {}
        layout = QVBoxLayout(self)
        self.grid = QGridLayout()
        self.grid.setColumnStretch(1, 1)
        self.grid.setColumnMinimumWidth(1, 260)
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(8)
        page = QWidget()
        page.setLayout(self.grid)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(page)
        layout.addWidget(scroll)
        self.output = QPlainTextEdit(readOnly=True, maximumBlockCount=500)
        self.output.setFixedHeight(120)
        self.output.hide()
        layout.addWidget(self.output)
        folder = QPushButton(icon("open"), "Plugins Folder")
        folder.setAccessibleName("Plugins Folder")
        folder.setToolTip(str(BUNDLED))
        folder.clicked.connect(self.open_folder)
        footer = QHBoxLayout()
        footer.addStretch()
        footer.addWidget(folder)
        layout.addLayout(footer)
        self.resize(720, 420)
        self.refresh()

    def open_folder(self):
        """Shows the folder of the bundled plugins in the file browser of the system."""
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(BUNDLED)))

    def refresh(self):
        """Lists the plugins again, with the state of each."""
        while self.grid.count():
            item = self.grid.takeAt(0)
            if widget := item.widget():
                widget.deleteLater()
        self.rows.clear()
        on = installed()
        for row, plugin in enumerate(optional()):
            check = QLabel()
            check.setFixedWidth(20)
            check.setAccessibleName(f"{plugin.title} installed")
            if plugin.name in on:
                check.setPixmap(icon("check").pixmap(18, 18))
            text = QLabel(f"<b>{plugin.title}</b><br>{plugin.summary}")
            text.setWordWrap(True)
            text.setTextFormat(Qt.TextFormat.RichText)
            status = QLabel(self.status(plugin, plugin.name in on))
            status.setStyleSheet("color: palette(mid);")
            status.setWordWrap(True)
            status.setFixedWidth(150)
            button = QPushButton("Uninstall" if plugin.name in on else "Install")
            button.setAccessibleName(f"{plugin.title} {button.text().lower()}")
            button.setEnabled(self.process is None)
            if plugin.name in on:
                button.clicked.connect(lambda _, plugin=plugin: self.uninstall(plugin))
            else:
                button.clicked.connect(lambda _, plugin=plugin: self.install(plugin))
            for column, widget in enumerate((check, text, status, button)):
                self.grid.addWidget(widget, row, column, Qt.AlignmentFlag.AlignTop)
            self.rows[plugin.name] = check, text, status, button
        self.grid.setRowStretch(len(self.rows), 1)

    def status(self, plugin: Plugin, on: bool) -> str:
        if on and plugin.name in self.failed:
            return f"Did not load: {self.failed[plugin.name]}"
        if missing := plugin.missing:
            return "Needs " + ", ".join(missing)
        return "Ready" if not on else ""

    def install(self, plugin: Plugin):
        """Fetches the libraries that a plugin lacks, then turns it on."""
        if plugin.missing and plugin.extra and self.process is None:
            command, folder = install_command(plugin.extra)
            self.output.clear()
            self.output.show()
            self.output.appendPlainText(" ".join(command))
            self.process = QProcess(self)
            self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            self.process.readyReadStandardOutput.connect(self.read)
            self.process.finished.connect(lambda code, _: self.installed_libraries(plugin, code))
            self.process.errorOccurred.connect(
                lambda error: self.installed_libraries(plugin, -1, str(error))
            )
            if folder:
                self.process.setWorkingDirectory(folder)
            for row in self.rows.values():
                row[3].setEnabled(False)
            self.process.start(command[0], command[1:])
            return
        self.turn(plugin, True)

    def read(self):
        data = bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        if data:
            self.output.appendPlainText(data.rstrip("\n"))

    def installed_libraries(self, plugin: Plugin, code: int, error: str = ""):
        """Turns the plugin on once its libraries installed, or shows why they did not."""
        if self.process is None:
            return
        self.read()
        self.process.deleteLater()
        self.process = None
        if code == 0:
            importlib.invalidate_caches()
            self.turn(plugin, True)
        else:
            reason = error or f"exit code {code}"
            log.error("Installing %s failed: %s", plugin.name, reason)
            self.refresh()
            self.rows[plugin.name][2].setText(f"Install failed: {reason}")

    def uninstall(self, plugin: Plugin):
        self.turn(plugin, False)

    def turn(self, plugin: Plugin, on: bool):
        names = installed()
        if on:
            names.add(plugin.name)
        else:
            names.discard(plugin.name)
        set_installed(names)
        self.changed.emit()
        self.refresh()
