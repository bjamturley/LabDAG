import gc
import pathlib
import sys

import pytest
from PyQt6.QtCore import QCoreApplication, QSettings
from PyQt6.QtWidgets import QApplication, QMessageBox

from labdag import types, ui
from labdag.ui import chips


@pytest.fixture(autouse=True)
def chip_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    folder = tmp_path / "chips"
    folder.mkdir()
    monkeypatch.setattr(chips, "CHIPS", folder)


@pytest.fixture(scope="session")
def app() -> QCoreApplication:
    return QApplication.instance() or QApplication(["pytest", "-platform", "offscreen"])


@pytest.fixture(scope="session", autouse=True)
def settings(tmp_path_factory: pytest.TempPathFactory):
    """Keeps the editor's settings in a folder of the test run."""
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    folder = str(tmp_path_factory.mktemp("settings"))
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, folder)


@pytest.fixture(scope="session", autouse=True)
def collection():
    """Keeps collections on the main thread, as the editor does.

    A collection on a worker thread that finalizes a canvas item never returns.
    """
    gc.disable()


@pytest.fixture(autouse=True)
def collect():
    """Frees what a test leaves unreachable. The next collection skips what it keeps alive."""
    yield
    gc.collect()
    gc.freeze()


@pytest.fixture(autouse=True)
def discard_canvas(monkeypatch: pytest.MonkeyPatch):
    """Answers each question of a test window with Discard, unless the test gives its own."""
    answer = QMessageBox.StandardButton.Discard
    monkeypatch.setattr(QMessageBox, "question", lambda *_args, **_options: answer)


@pytest.fixture(autouse=True)
def slot_errors(monkeypatch: pytest.MonkeyPatch):
    """Fails a test for an error that reaches Qt from a slot. Qt ends the process otherwise."""
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda _kind, error, _trace: errors.append(error))
    yield
    if errors:
        raise errors[0]


@pytest.fixture
def isolated_types(monkeypatch: pytest.MonkeyPatch):

    for module, names in (
        (types, ("_types", "_casts", "_converters", "_python_types")),
        (ui, ("_editors", "_previews")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name).copy())
