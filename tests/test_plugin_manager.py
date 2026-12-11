"""Enable optional plugins and install missing dependencies through the plugin dialog."""

from __future__ import annotations

import pathlib
import sys
import time

import pytest
from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QApplication, QMenuBar, QPushButton, QToolButton

from labdag import loader
from labdag.loader import load
from labdag.node import Node
from labdag.plugins.default.values import Path
from labdag.plugins.matlab import MATLABFunction
from labdag.ui.plugin_dialog import PluginDialog, read_enabled_plugins, set_enabled_plugins
from labdag.ui.window import Window


@pytest.fixture
def window(app: QApplication):
    set_enabled_plugins(set())
    window = Window(load(enabled=set()), {})
    window.show()
    app.processEvents()
    yield window
    window.close()
    set_enabled_plugins(set())


def list_plugin_menus(window: Window) -> list[str]:
    _, bar = window.findChildren(QMenuBar)
    return [action.text() for action in bar.actions()]


def wait_for_install(app: QApplication, dialog: PluginDialog):
    deadline = time.monotonic() + 30
    while dialog.process is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert dialog.process is None, "The install did not finish."


@pytest.mark.usefixtures("app")
def test_plus_button_opens_the_dialog_with_a_check_for_each_enabled_plugin(
    window: Window, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(loader, "is_installed", lambda package: package != "pypylon")
    set_enabled_plugins({"ponemah"})
    (plus,) = [button for button in window.findChildren(QToolButton) if button.accessibleName() == "Manage plugins"]
    plus.click()
    dialog = window.plugin_dialog
    assert dialog is not None
    assert dialog.isVisible()
    assert dialog.windowTitle() == "Plugins"
    assert list(dialog.rows) == ["basler", "matlab", "mne", "mouselite", "ponemah"]
    checked = {name for name, (check, *_) in dialog.rows.items() if check.pixmap().isNull() is False}
    assert checked == {"ponemah"}
    assert dialog.rows["ponemah"][3].text() == "Disable"
    assert dialog.rows["basler"][3].text() == "Install"
    assert dialog.rows["basler"][2].text() == "Needs pypylon"
    assert dialog.rows["matlab"][3].text() == "Enable"
    plus.click()
    assert window.plugin_dialog is dialog


@pytest.mark.usefixtures("app")
def test_enable_and_disable_update_the_plugin_menu(window: Window):
    assert list_plugin_menus(window) == []
    window.manage_plugins()
    dialog = window.plugin_dialog
    assert dialog is not None
    dialog.rows["ponemah"][3].click()
    assert read_enabled_plugins() == {"ponemah"}
    assert list_plugin_menus(window) == ["Ponemah"]
    assert not dialog.rows["ponemah"][0].pixmap().isNull()
    window.search.open()
    assert any(entry[1] == "Ponemah" for entry in window.search.menu_actions)
    window.search.close()
    dialog.rows["ponemah"][3].click()
    assert read_enabled_plugins() == set()
    assert list_plugin_menus(window) == []
    assert dialog.rows["ponemah"][0].pixmap().isNull()


def test_file_drops_follow_plugin_changes_on_the_open_canvas(window: Window, tmp_path: pathlib.Path):
    path = tmp_path / "measure.m"
    path.touch()
    scene = window.scene
    window.manage_plugins()
    dialog = window.plugin_dialog
    assert dialog is not None
    assert scene.find_file_node(path) == (Path, "value")
    dialog.rows["matlab"][3].click()
    assert scene.find_file_node(path) == (MATLABFunction, "file")
    dialog.rows["matlab"][3].click()
    assert scene.find_file_node(path) == (Path, "value")


def test_install_fetches_missing_libraries_before_turning_the_plugin_on(
    app: QApplication, window: Window, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(loader, "is_installed", lambda package: package != "mne")
    commands = []

    def record_install(extra: str) -> tuple:
        commands.append(extra)
        return [sys.executable, "-c", "print('fetched', end='')"], None

    monkeypatch.setattr("labdag.ui.plugin_dialog.build_install_command", record_install)
    window.manage_plugins()
    dialog = window.plugin_dialog
    assert dialog is not None
    dialog.rows["mne"][3].click()
    assert commands == ["mne"]
    assert dialog.process is not None
    assert not dialog.rows["ponemah"][3].isEnabled()
    wait_for_install(app, dialog)
    assert dialog.output.isVisible()
    assert dialog.output.toPlainText().endswith("fetched")
    assert read_enabled_plugins() == {"mne"}
    assert "MNE" in list_plugin_menus(window)
    assert dialog.rows["ponemah"][3].isEnabled()


def test_failed_install_leaves_the_plugin_off_and_shows_why(
    app: QApplication, window: Window, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(loader, "is_installed", lambda _package: False)
    monkeypatch.setattr(
        "labdag.ui.plugin_dialog.build_install_command",
        lambda _extra: ([sys.executable, "-c", "import sys; sys.exit(3)"], None),
    )
    window.manage_plugins()
    dialog = window.plugin_dialog
    assert dialog is not None
    dialog.rows["basler"][3].click()
    wait_for_install(app, dialog)
    assert read_enabled_plugins() == set()
    assert list_plugin_menus(window) == []
    assert dialog.rows["basler"][2].text() == "Install failed: exit code 3"
    assert dialog.rows["basler"][3].text() == "Install"


@pytest.mark.usefixtures("app")
def test_dialog_shows_why_an_enabled_plugin_did_not_load():
    set_enabled_plugins({"mne"})
    try:
        window = Window(load(enabled=set()), {"mne": "No module named 'mne'"})
        window.manage_plugins()
        dialog = window.plugin_dialog
        assert dialog is not None
        assert dialog.rows["mne"][2].text() == "Did not load: No module named 'mne'"
        window.close()
    finally:
        set_enabled_plugins(set())


@pytest.mark.usefixtures("app")
def test_window_records_reload_failures_in_the_dict_of_its_caller(monkeypatch: pytest.MonkeyPatch):
    failed: dict[str, str] = {}
    window = Window(load(enabled=set()), failed)

    def load_with_failure(*, failed: dict[str, str], enabled: set[str]) -> dict[str, list[type[Node]]]:
        failed["mne"] = "No module named 'mne'"
        return load(enabled=enabled)

    monkeypatch.setattr("labdag.ui.window.load", load_with_failure)
    window.reload_plugins()
    assert failed == {"mne": "No module named 'mne'"}
    window.manage_plugins()
    assert window.plugin_dialog is not None
    assert window.plugin_dialog.failed is failed
    window.close()


@pytest.mark.usefixtures("app")
def test_plugins_folder_button_opens_the_bundled_plugins_folder(window: Window, monkeypatch: pytest.MonkeyPatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    window.manage_plugins()
    dialog = window.plugin_dialog
    assert dialog is not None
    (button,) = [button for button in dialog.findChildren(QPushButton) if button.text() == "Plugins Folder"]
    assert not button.icon().isNull()
    button.click()
    assert opened == [QUrl.fromLocalFile(str(loader.BUNDLED))]
