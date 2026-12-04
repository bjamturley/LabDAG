"""Starts the LabDAG editor."""

import logging
import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication

from labdag.loader import load
from labdag.ui import Window, icon

PLUGINS = Path(__file__).parent.parent / "plugins"


def main():
    logging.basicConfig(level=logging.INFO)
    if sys.platform == "win32":
        from ctypes import windll

        windll.shell32.SetCurrentProcessExplicitAppUserModelID("LabDAG.Editor")
    app = QApplication(sys.argv)
    app.setWindowIcon(icon("app/node-dog"))
    window = Window(load(PLUGINS))
    app.aboutToQuit.connect(lambda: window.scene.graph.pause())
    window.resize(1200, 800)
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
