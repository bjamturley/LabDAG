"""Choose which optional plugins the editor loads."""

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

# QSettings stores the names of enabled plugins under this key.
SETTING = "plugins"


def enabled_plugins() -> set[str]:
    """Return the names of the optional plugins the editor loads."""
    return set(QSettings().value(SETTING, [], list))


def set_enabled_plugins(names: set[str]):
    QSettings().setValue(SETTING, sorted(names))


class PluginDialog(QDialog):
    """Enable or disable optional plugins and install their missing dependencies."""

    changed = pyqtSignal(arguments=[])

    def __init__(self, parent: QWidget | None = None, failed: dict[str, str] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Plugins")
        self.failed = failed if failed is not None else {}
        self.process: QProcess | None = None
        self.rows: dict[str, tuple[QLabel, QLabel, QLabel, QPushButton]] = {}
        layout = QVBoxLayout(self)
        self.grid = QGridLayout()
        self.grid.setColumnStretch(1, 1)
        self.grid.setColumnMinimumWidth(1, 260)
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(8)
        page = QWidget()
        page.setLayout(self.grid)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(page)
        layout.addWidget(scroll)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(500)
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
        while (item := self.grid.takeAt(0)) is not None:
            if widget := item.widget():
                widget.deleteLater()
        self.rows.clear()
        enabled = enabled_plugins()
        for row, plugin in enumerate(optional()):
            is_enabled = plugin.name in enabled
            missing = plugin.missing
            check = QLabel()
            check.setFixedWidth(20)
            check.setAccessibleName(f"{plugin.title} {'enabled' if is_enabled else 'disabled'}")
            if is_enabled:
                check.setPixmap(icon("check").pixmap(18, 18))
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
            status.setFixedWidth(150)
            action = "Install" if missing and plugin.extra else "Enable"
            button = QPushButton("Disable" if is_enabled else action)
            button.setAccessibleName(f"{plugin.title} {button.text().lower()}")
            button.setEnabled(self.process is None)
            if is_enabled:
                button.clicked.connect(lambda _, plugin=plugin: self.set_plugin_enabled(plugin, is_enabled=False))
            else:
                button.clicked.connect(lambda _, plugin=plugin: self.install(plugin))
            for column, widget in enumerate((check, text, status, button)):
                self.grid.addWidget(widget, row, column, Qt.AlignmentFlag.AlignTop)
            self.rows[plugin.name] = check, text, status, button
        self.grid.setRowStretch(len(self.rows), 1)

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
            self.process.errorOccurred.connect(lambda error: self.installed_libraries(plugin, -1, str(error)))
            if folder:
                self.process.setWorkingDirectory(folder)
            for row in self.rows.values():
                row[3].setEnabled(False)
            self.process.start(command[0], command[1:])
            return
        self.set_plugin_enabled(plugin, is_enabled=True)

    def read(self):
        if self.process is None:
            return
        output = bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        if output:
            self.output.appendPlainText(output.rstrip("\n"))

    def installed_libraries(self, plugin: Plugin, code: int, error: str = ""):
        """Turns the plugin on once its libraries installed, or shows why they did not."""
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
            self.rows[plugin.name][2].setText(f"Install failed: {reason}")

    def set_plugin_enabled(self, plugin: Plugin, *, is_enabled: bool):
        names = enabled_plugins()
        if is_enabled:
            names.add(plugin.name)
        else:
            names.discard(plugin.name)
        set_enabled_plugins(names)
        self.changed.emit()
        self.refresh()
