"""Starts the LabDAG editor."""

import ctypes
import gc
import logging
import sys

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from labdag.loader import load
from labdag.ui.plugins import enabled_plugins
from labdag.ui.widgets import icon
from labdag.ui.window import Window

# The time between two collections of unreachable objects, in milliseconds.
COLLECT = 2000


def main():
    logging.basicConfig(level=logging.INFO)
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LabDAG.Editor")
    app = QApplication(sys.argv)
    app.setOrganizationName("LabDAG")
    app.setApplicationName("LabDAG")
    app.setWindowIcon(icon("app/node-dog"))
    failed = {}
    window = Window(load(failed=failed, enabled=enabled_plugins()), failed)
    # Qt ends the process on an error that reaches it from a slot, unless a hook takes the error.
    sys.excepthook = window.report
    # Python starts a collection on the thread that allocates next. One that finalizes a canvas
    # item on a plugin thread never returns, so this thread runs them all.
    gc.disable()
    gc.freeze()
    collector = QTimer(app)
    collector.setInterval(COLLECT)
    collector.timeout.connect(gc.collect)
    collector.start()
    app.aboutToQuit.connect(lambda: window.scene.graph.pause())  # noqa: PLW0108 - Resolve the current graph at shutdown.
    window.resize(1200, 800)
    window.showMaximized()
    for path in app.arguments()[1:2]:
        window.load(path)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
