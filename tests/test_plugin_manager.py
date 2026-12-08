"""Enable optional plugins and install missing dependencies through the plugin dialog."""

import sys
import time

import pytest
from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QMenuBar, QPushButton, QToolButton

from labdag import loader
from labdag.loader import load, optional
from labdag.plugins.default.values import Path
from labdag.plugins.matlab import MATLABFunction
from labdag.ui.plugins import enabled_plugins, set_enabled_plugins
from labdag.ui.window import Window


@pytest.fixture
def window(app):
    set_enabled_plugins(set())
    window = Window(load(enabled=set()), {})
    window.show()
    app.processEvents()
    yield window
    window.close()
    set_enabled_plugins(set())


def plugin(name):
    return next(plugin for plugin in optional() if plugin.name == name)


def others(window):
    _, bar = window.findChildren(QMenuBar)
    return [action.text() for action in bar.actions()]


def wait_for_install(app, dialog):
    deadline = time.monotonic() + 30
    while dialog.process is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert dialog.process is None, "The install did not finish."


def test_plus_button_opens_the_dialog_with_a_check_for_each_enabled_plugin(
    app, window, monkeypatch
):
    monkeypatch.setattr(loader, "is_installed", lambda package: package != "pypylon")
    set_enabled_plugins({"ponemah"})
    (plus,) = [
        b for b in window.findChildren(QToolButton) if b.accessibleName() == "Manage plugins"
    ]
    plus.click()
    dialog = window.plugin_dialog
    assert dialog.isVisible() and dialog.windowTitle() == "Plugins"
    assert list(dialog.rows) == ["basler", "matlab", "mne", "mouselite", "ponemah"]
    checked = {
        name for name, (check, *_) in dialog.rows.items() if check.pixmap().isNull() is False
    }
    assert checked == {"ponemah"}
    assert dialog.rows["ponemah"][3].text() == "Disable"
    assert dialog.rows["basler"][3].text() == "Install and enable"
    assert dialog.rows["basler"][2].text() == "Needs pypylon"
    assert dialog.rows["matlab"][3].text() == "Enable"
    plus.click()
    assert window.plugin_dialog is dialog


def test_enable_and_disable_update_the_plugin_menu(app, window):
    assert others(window) == []
    window.manage_plugins()
    dialog = window.plugin_dialog
    dialog.rows["ponemah"][3].click()
    assert enabled_plugins() == {"ponemah"} and others(window) == ["Ponemah"]
    assert not dialog.rows["ponemah"][0].pixmap().isNull()
    window.search.open()
    assert any(entry[1] == "Ponemah" for entry in window.search.entries)
    window.search.close()
    dialog.rows["ponemah"][3].click()
    assert enabled_plugins() == set() and others(window) == []
    assert dialog.rows["ponemah"][0].pixmap().isNull()


def test_file_drops_follow_plugin_changes_on_the_open_canvas(window, tmp_path):
    path = tmp_path / "measure.m"
    path.touch()
    scene = window.scene
    window.manage_plugins()
    assert scene.file_node(path) == (Path, "value")
    window.plugin_dialog.rows["matlab"][3].click()
    assert scene.file_node(path) == (MATLABFunction, "file")
    window.plugin_dialog.rows["matlab"][3].click()
    assert scene.file_node(path) == (Path, "value")


def test_install_fetches_missing_libraries_before_turning_the_plugin_on(app, window, monkeypatch):
    monkeypatch.setattr(loader, "is_installed", lambda package: package != "mne")
    commands = []

    def command(extra):
        commands.append(extra)
        return [sys.executable, "-c", "print('fetched', end='')"], None

    monkeypatch.setattr("labdag.ui.plugins.install_command", command)
    window.manage_plugins()
    dialog = window.plugin_dialog
    dialog.rows["mne"][3].click()
    assert commands == ["mne"] and dialog.process is not None
    assert not dialog.rows["ponemah"][3].isEnabled()
    wait_for_install(app, dialog)
    assert dialog.output.isVisible() and dialog.output.toPlainText().endswith("fetched")
    assert enabled_plugins() == {"mne"} and "MNE" in others(window)
    assert dialog.rows["ponemah"][3].isEnabled()


def test_failed_install_leaves_the_plugin_off_and_shows_why(app, window, monkeypatch):
    monkeypatch.setattr(loader, "is_installed", lambda package: False)
    monkeypatch.setattr(
        "labdag.ui.plugins.install_command",
        lambda extra: ([sys.executable, "-c", "import sys; sys.exit(3)"], None),
    )
    window.manage_plugins()
    dialog = window.plugin_dialog
    dialog.rows["basler"][3].click()
    wait_for_install(app, dialog)
    assert enabled_plugins() == set() and others(window) == []
    assert dialog.rows["basler"][2].text() == "Install failed: exit code 3"
    assert (
        dialog.rows["basler"][3].text() == "Install and enable"
        and dialog.rows["basler"][3].isEnabled()
    )


def test_dialog_shows_why_an_enabled_plugin_did_not_load(app):
    set_enabled_plugins({"mne"})
    try:
        window = Window(load(enabled=set()), {"mne": "No module named 'mne'"})
        window.manage_plugins()
        assert window.plugin_dialog.rows["mne"][2].text() == "Did not load: No module named 'mne'"
        window.close()
    finally:
        set_enabled_plugins(set())


def test_plugins_folder_button_opens_the_bundled_plugins_folder(app, window, monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    window.manage_plugins()
    (button,) = [
        b for b in window.plugin_dialog.findChildren(QPushButton) if b.text() == "Plugins Folder"
    ]
    assert not button.icon().isNull()
    button.click()
    assert opened == [QUrl.fromLocalFile(str(loader.BUNDLED))]
