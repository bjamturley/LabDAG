"""Starts the LabDAG editor."""

import ctypes
import gc
import logging
import sys

from PyQt6.QtCore import QSize, QTimer
from PyQt6.QtWidgets import QApplication

from labdag.loader import load
from labdag.ui.editors import load_icon
from labdag.ui.plugin_dialog import read_enabled_plugins
from labdag.ui.window import Window

# The time between two collections of unreachable objects, in milliseconds.
COLLECTION_INTERVAL = 2000
# The size of the window when the user restores it from maximized, in pixels.
RESTORED_SIZE = QSize(1200, 800)


def main():
    logging.basicConfig(level=logging.INFO)
    if sys.platform == "win32":
        # Windows groups the taskbar button of the editor under this ID and shows the LabDAG icon.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LabDAG.Editor")
    app = QApplication(sys.argv)
    app.setOrganizationName("LabDAG")
    app.setApplicationName("LabDAG")
    app.setWindowIcon(load_icon("app/node-dog"))
    failed = {}
    window = Window(load(failed=failed, enabled=read_enabled_plugins()), failed)
    # Qt ends the process on an error that reaches it from a slot, unless a hook takes the error.
    sys.excepthook = window.report
    # Python starts a collection on the thread that allocates next. One that finalizes a canvas
    # item on a plugin thread never returns, so this thread runs them all.
    gc.disable()
    gc.freeze()
    collector = QTimer(app)
    collector.setInterval(COLLECTION_INTERVAL)
    collector.timeout.connect(gc.collect)
    collector.start()
    app.aboutToQuit.connect(lambda: window.scene.graph.pause())  # noqa: PLW0108 - Resolve the current graph at shutdown.
    window.resize(RESTORED_SIZE)
    window.showMaximized()
    for path in app.arguments()[1:2]:
        window.load(path)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
